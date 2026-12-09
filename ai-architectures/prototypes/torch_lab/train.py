"""Training + evaluation runner for the torch lab.

Usage:
  python3 train.py --model transformer --task mqar --steps 2000
  python3 train.py --all --steps 2000        (every model on every task)
  python3 train.py --model skip_lm --task charlm --steps 1500

Writes one JSON per run to ../../results/torch-<model>-<task>.json:
held-out accuracy (or val loss / perplexity for charlm), final train
loss, parameter count, wall time, and the exact settings used.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from models import build_model
from tasks import VOCAB, CharLM, get_batch
import checkpoint

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"
DATA = ROOT / "data" / "tiny-shakespeare.txt"
WT2_DIR = ROOT / "data" / "wikitext2-raw-v1"
WT103_DIR = ROOT / "data" / "wikitext103-raw-v1"
CODE_DIR = ROOT / "data" / "code-py"
# Union-vocab asserts, computed from the corpora (Matrix 29 build):
# WT2 union train+valid+test = 1153 chars; WT-103 union = 5008
# (WT2's 1153 are a strict subset of WT-103's 5008).
# Code corpus (Dec 1 2026): Python 3.12 stdlib .py files, file-level
# 90/5/5 train/valid/test split, union train+valid+test = 224 chars.
LM_VOCAB = {"wikitext2": 1153, "wikitext103": 5008, "code": 224,
            "mixed": 1207}
LM_CORPUS = {"wikitext2": "wikitext2-raw-v1",
             "wikitext103": "wikitext103-raw-v1",
             "code": "code-py",
             "mixed": "wikitext2-raw-v1+code-py"}
LM_SUFFIX = {"wikitext2": "-wt2", "wikitext103": "-wt103",
             "code": "-code", "mixed": "-mixed"}
# Candidate 188 (Dec 8 2026): mixed WikiText-2 + code vocab
# accounting, measured from the corpora (not estimated):
#   WikiText-2 union (train+val+test) = 1153 chars
#   code union (train+val+test) = 224 chars
#   overlap = 170 chars; code-only = 54 chars; union = 1207.
# The 54 code-only chars include '\t' and '{' — structurally
# load-bearing in code, absent from WikiText-2 entirely — and
# code chars outside the WikiText vocab are 0.038% of code
# train chars by count (275 / 721,808 on valid). The mixed
# trainer uses the UNION vocab, so they are never silently
# dropped (the spec's explicit requirement); a WikiText-only
# model cross-evaluated on code (the (d) arm) drops the ~2.4%
# of seq-64 windows (~9.3% at seq-256) that contain one, and
# records the dropped fraction (see _code_cross_eval in
# train_hnet_charlm.py).
MIXED_VOCAB = 1207
MIXED_OVERLAP = 170
MIXED_CODE_ONLY = 54


class MixedCharLM:
    """Candidate 188: WikiText-2 + Python code mixed corpus.

    Training batches draw `mix_code_frac` of their rows from
    code (`data/code-py/train.txt`) and the rest from WikiText-2
    (`data/wikitext2-raw-v1/train.txt`), at the same total
    tokens per leg as a plain leg — the mixture is a data-path
    change only; no model computation moves. Eval and test
    batches are WikiText whenever WikiText is in the mix (the
    run's bar is WikiText val throughout — the mixed arm (c)
    evals on WikiText); at frac 1 the build is a code-only
    build and evals on code, so frac=1 reproduces a code-only
    build's smoke exactly (train and eval both on code).

    Vocab: the union of the corpora actually drawn from — frac
    0 -> the WikiText vocab only (1153), frac 1 -> the code
    vocab only (224), anything between -> the full union
    (1207). The vocab is fraction-dependent BY DESIGN: it is
    what makes frac=0 reproduce (b) bit-identically (same
    stoi, same ids, same batches, same loss) and frac=1
    reproduce a code-only build's smoke.

    Step-seeded batching (PROTOCOL-174 §2): each sub-draw uses
    a fresh generator seeded by `seed` only — the same step
    draws the same mixed batch across leg seeds, and the
    mixture fraction is fixed per leg (0.5 for arm (c)), never
    annealed or scheduled. WikiText rows come first in the
    batch, code rows after — row order is fixed, so the batch
    is deterministic given the step.
    """

    def __init__(self, seq_len=128, mix_code_frac=0.5):
        if not 0.0 <= mix_code_frac <= 1.0:
            raise ValueError(
                "--mix-code-frac must be in [0, 1] "
                f"(got {mix_code_frac})")
        self.mix_code_frac = float(mix_code_frac)
        _wt_chars = set()
        for _f in ("train.txt", "valid.txt", "test.txt"):
            _wt_chars |= set((WT2_DIR / _f).read_text())
        _code_chars = set()
        for _f in ("train.txt", "valid.txt", "test.txt"):
            _code_chars |= set((CODE_DIR / _f).read_text())
        # Vocab = the union of the corpora actually drawn from
        # — frac 0 -> the WikiText vocab only (1153), frac 1 ->
        # the code vocab only (224), anything between -> the
        # full union (1207). Only the drawn-from corpora are
        # built: at frac 0 the code CharLM is never constructed
        # (its 54 chars outside the WikiText vocab would fail
        # the coverage check — correctly, since a WikiText-only
        # build must not carry them), and at frac 1 the
        # WikiText CharLM is never constructed.
        if self.mix_code_frac == 0.0:
            _active = _wt_chars
        elif self.mix_code_frac == 1.0:
            _active = _code_chars
        else:
            _active = _wt_chars | _code_chars
        self.stoi = {c: i for i, c in enumerate(sorted(_active))}
        self.itos = sorted(_active)
        self.vocab = len(_active)
        self.union_vocab = MIXED_VOCAB
        self.overlap = len(_wt_chars & _code_chars)
        self.code_only_chars = len(_code_chars - _wt_chars)
        self.wt = (CharLM(WT2_DIR / "train.txt",
                          val_path=WT2_DIR / "valid.txt",
                          test_path=WT2_DIR / "test.txt",
                          seq_len=seq_len, stoi=self.stoi)
                   if self.mix_code_frac < 1.0 else None)
        self.code = (CharLM(CODE_DIR / "train.txt",
                            val_path=CODE_DIR / "valid.txt",
                            test_path=CODE_DIR / "test.txt",
                            seq_len=seq_len, stoi=self.stoi)
                     if self.mix_code_frac > 0.0 else None)
        # Eval corpus: WikiText whenever WikiText is in the mix
        # (the run's bar is WikiText val throughout — the mixed
        # arm (c) evals on WikiText); at frac 1 the build IS a
        # code-only build, so it evals on code (that is what
        # "frac=1 reproduces a code-only build's smoke" means —
        # train and eval both on code, as --lm-data code does).
        self.eval_lm = self.wt if self.wt is not None else self.code
        # lm.train / val / test point at the eval corpus's
        # splits (encoded with the active stoi), so _eval_lm,
        # the router bigram table and _SeqStreams all see the
        # eval corpus, exactly as on a plain run of that corpus.
        self.train = self.eval_lm.train
        self.val = self.eval_lm.val
        self.test = self.eval_lm.test
        self.seq_len = seq_len
        self.train_chars = (
            (self.wt.train_chars if self.wt is not None else 0)
            + (self.code.train_chars
               if self.code is not None else 0))
        self.val_chars = self.eval_lm.val_chars
        self.wt_train_chars = (self.wt.train_chars
                               if self.wt is not None else 0)
        self.code_train_chars = (self.code.train_chars
                                 if self.code is not None else 0)
        self.code_val_chars = (self.code.val_chars
                               if self.code is not None else 0)

    def batch(self, batch, seed=0, split="train"):
        if split != "train":
            return self.eval_lm.batch(batch, seed=seed,
                                      split=split)
        if self.mix_code_frac == 0.0:
            return self.wt.batch(batch, seed=seed)
        if self.mix_code_frac == 1.0:
            return self.code.batch(batch, seed=seed)
        n_code = int(round(batch * self.mix_code_frac))
        n_wt = batch - n_code
        x_wt, y_wt, m_wt = self.wt.batch(n_wt, seed=seed)
        x_code, y_code, m_code = self.code.batch(n_code,
                                                 seed=seed)
        return (torch.cat([x_wt, x_code], dim=0),
                torch.cat([y_wt, y_code], dim=0),
                torch.cat([m_wt, m_code], dim=0))

DEFAULT_STEPS = {"mqar": 2000, "copy": 1500, "parity": 1000, "charlm": 1500, "switch": 2000,
                 "mqar16": 2000, "mqar64d": 2000, "multihop": 2000, "modadd": 2000}


def union_stoi():
    """Candidate 190: the union stoi (WikiText-2 ∪ code, sorted)
    — 1207 chars. Identical to MixedCharLM(0.5).stoi by
    construction (the same sorted union of the same two corpora),
    so char ids match across the 188/189 mixed builds and the
    190 curriculum phases. A single-corpus leg run at this stoi
    trains on one corpus only but carries the full union vocab —
    which is what lets phase 2 (--init-from) load phase 1's
    weights: the embedding/head rows are the same size and the
    same chars sit at the same ids in both phases."""
    _wt_chars = set()
    for _f in ("train.txt", "valid.txt", "test.txt"):
        _wt_chars |= set((WT2_DIR / _f).read_text())
    _code_chars = set()
    for _f in ("train.txt", "valid.txt", "test.txt"):
        _code_chars |= set((CODE_DIR / _f).read_text())
    return {c: i for i, c in enumerate(sorted(_wt_chars | _code_chars))}


def _make_lm(task, lm_data, seq_len=128, mix_code_frac=0.5,
             vocab_override=None, lm_data_file=None):
    """CharLM for the task. lm_data 'tiny' = stock Tiny
    Shakespeare (single file, 90/10 split). 'wikitext2' =
    WikiText-2 probe (survey/wikitext2-probe.md): official
    train/valid split, union vocab train+valid+test (1,153
    chars), test held out for confirmation only. seq_len=128 is
    the stock default (bit-identical to the old path); rung 1
    (Nov 23 2026) passes 512. 'mixed' (candidate 188) = the
    WikiText-2 + code mixed corpus (MixedCharLM): half the
    training rows from code at mix_code_frac=0.5, WikiText-only
    eval, union vocab 1207 (1153 at frac 0, 224 at frac 1).
    vocab_override='union' (candidate 190) forces the union
    stoi (1207 chars) on a single-corpus leg — 'wikitext2' or
    'code' only; 'mixed' already manages its own vocab and
    refuses the override. The leg still trains/evals on its own
    corpus only; only the vocab (and therefore the model's
    embedding/head size) changes. The 54 code-only chars'
    embeddings train in a code leg and sit at init through a
    WikiText leg, and vice versa — recorded, not hidden.
    lm_data_file (candidate 192) trains on a single generated
    corpus file instead of a stock corpus: lm_data must be
    'code' (the file is code — train on it, eval on real code
    valid, the phase-1.5 diagnostic) and vocab_override must
    be 'union' (the generated chars are sampled over the union
    vocab, and the leg must stay the identical 1,190,918-param
    build so --init-from loads phase-1 weights into it). The
    file's chars must all be in the union stoi (the generator
    samples over the union vocab by construction, so this
    holds); CharLM raises if one is not. No other caller is
    affected (default None)."""
    if task != "charlm":
        return None
    if lm_data_file is not None:
        # Candidate 192: phase 1.5 trains on the kept
        # self-generated corpus for one leg. The file is code,
        # so the leg is a code leg (eval on real code valid)
        # at the union vocab — the identical build to phases 1
        # and 2, so both --init-from links load by position.
        if lm_data != "code":
            raise ValueError(
                "--lm-data-file is only for --lm-data code "
                f"(got {lm_data!r} — the generated corpus is "
                "code, and phase 1.5 evals on real code valid)")
        if vocab_override != "union":
            raise ValueError(
                "--lm-data-file requires --lm-vocab-override "
                "union (the generated corpus is sampled over "
                "the union vocab, and the leg must stay the "
                "identical 1,190,918-param build)")
        return CharLM(Path(lm_data_file),
                      val_path=CODE_DIR / "valid.txt",
                      test_path=CODE_DIR / "test.txt",
                      seq_len=seq_len, stoi=union_stoi())
    if vocab_override == "union":
        if lm_data not in ("wikitext2", "code"):
            raise ValueError(
                "--lm-vocab-override union is only for --lm-data "
                f"wikitext2/code (got {lm_data!r} — 'mixed' "
                "already manages its own vocab)")
        _dir = WT2_DIR if lm_data == "wikitext2" else CODE_DIR
        return CharLM(_dir / "train.txt",
                      val_path=_dir / "valid.txt",
                      test_path=_dir / "test.txt", seq_len=seq_len,
                      stoi=union_stoi())
    if vocab_override is not None:
        raise ValueError(
            f"unknown vocab_override {vocab_override!r} "
            "(none | union)")
    if lm_data == "wikitext2":
        return CharLM(WT2_DIR / "train.txt",
                      val_path=WT2_DIR / "valid.txt",
                      test_path=WT2_DIR / "test.txt", seq_len=seq_len)
    if lm_data == "wikitext103":
        return CharLM(WT103_DIR / "train.txt",
                      val_path=WT103_DIR / "valid.txt",
                      test_path=WT103_DIR / "test.txt", seq_len=seq_len)
    if lm_data == "code":
        return CharLM(CODE_DIR / "train.txt",
                      val_path=CODE_DIR / "valid.txt",
                      test_path=CODE_DIR / "test.txt", seq_len=seq_len)
    if lm_data == "mixed":
        return MixedCharLM(seq_len=seq_len,
                           mix_code_frac=mix_code_frac)
    return CharLM(DATA)


def masked_ce(logits, y, mask):
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none")
    loss = loss.reshape(y.shape)
    return (loss * mask).sum() / mask.sum().clamp(min=1)


def masked_acc(logits, y, mask):
    pred = logits.argmax(-1)
    correct = ((pred == y).float() * mask).sum()
    return float(correct / mask.sum().clamp(min=1))


def run(model_name, task, steps=None, batch=64, seed=0, d=64, lr=2e-3, chunk=16, eval_r=None,
        ponder_tau=0.0, lm_data="tiny", resume=False, ckpt_interval=500,
        mix_code_frac=0.5):
    torch.manual_seed(seed)
    steps = steps or DEFAULT_STEPS[task]
    lm = _make_lm(task, lm_data, mix_code_frac=mix_code_frac)
    vocab = lm.vocab if lm else VOCAB[task]
    model = build_model(model_name, vocab, d=d, chunk=chunk)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    # Checkpoint/resume (checkpoint.py contract): resume from the
    # latest {prefix}-step*.pt if one exists, else start fresh. The
    # cosine schedule is rebuilt from the restored step, not from 0:
    # by setting last_epoch to S+1 (the loaded lr is already the
    # post-step-S value).
    prefix = f"{model_name}-{task}"
    resumed_from = None
    if resume:
        ckpt_path = checkpoint.latest(prefix, before_step=steps)
        if ckpt_path is not None:
            resumed_from, extra = checkpoint.load(ckpt_path, model, opt)
            # Global RNG state rides in extra: any forward-pass
            # draw (e.g. SCM teacher forcing) must continue the
            # same stream, or the resumed trajectory diverges.
            if extra.get("rng") is not None:
                torch.set_rng_state(extra["rng"])
            # Rebuild the cosine schedule from the restored step: at
            # the start of loop index S+1 the clean run has
            # last_epoch == S+1 and lr == the loaded lr (saved after
            # step S's sched.step()). Do NOT advance by calling
            # step() in a loop: CosineAnnealingLR chains each step
            # from the CURRENT lr, so replaying the early ratios
            # onto the already-annealed lr silently re-anneals it.
            if extra.get("total_steps") is not None and extra["total_steps"] != steps:
                print(f"WARNING: checkpoint was saved by a "
                      f"{extra['total_steps']}-step run, but this run has "
                      f"steps={steps} — the tau/LR schedules will differ "
                      f"from the original run", flush=True)
            sched.last_epoch = resumed_from + 1
            sched._step_count = resumed_from + 2
            print(f"resumed from {ckpt_path} at step {resumed_from}",
                  flush=True)
        else:
            print(f"--resume: no checkpoint for {prefix}, starting fresh",
                  flush=True)
    start_step = (resumed_from + 1) if resumed_from is not None else 0
    t0 = time.time()
    losses = []
    ponder_traj = []
    for step in range(start_step, steps):
        if lm:
            x, y, mask = lm.batch(batch, seed=1000 + step)
        else:
            x, y, mask = get_batch(task, batch, seed=1000 + step)
        logits = model(x)
        loss = masked_ce(logits, y, mask)
        if ponder_tau > 0:
            # Candidate 55 (ACT in TRM): loss += tau * mean ponder.
            for m in model.modules():
                pt = getattr(m, "last_ponder_tensor", None)
                if pt is not None:
                    loss = loss + ponder_tau * pt
                    ponder_traj.append(float(pt.detach()))
                    break
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        checkpoint.periodic_save(prefix, model, opt, step, ckpt_interval,
                                 extra={"rng": torch.get_rng_state(), "total_steps": steps})
        losses.append(loss.item())
    # held-out evaluation, 10 fresh batches
    model.eval()
    if eval_r is not None:
        # test-time recursion dial (TRM): eval with more/fewer steps
        # than training, without retraining.
        for m in model.modules():
            if hasattr(m, "r_eval"):
                m.r_eval = eval_r
    accs, eval_losses = [], []
    ponder_pre, ponder_post, halt1 = [], [], []
    with torch.no_grad():
        for i in range(10):
            if lm:
                x, y, mask = lm.batch(batch, seed=90000 + i, split="val")
            else:
                x, y, mask = get_batch(task, batch, seed=90000 + i)
            logits = model(x)
            eval_losses.append(masked_ce(logits, y, mask).item())
            accs.append(masked_acc(logits, y, mask))
            # Candidate 55: per-position ponder split across the
            # switch point (first half of scored positions = pre,
            # second half = post) + step-1 halt fraction.
            for m in model.modules():
                pm = getattr(m, "last_ponder_map", None)
                if pm is None:
                    continue
                halt1.append(float(getattr(m, "last_halt_frac_step1", 0.0)))
                if task == "switch":
                    qpos = mask[0].nonzero(as_tuple=True)[0]
                    half = len(qpos) // 2
                    ponder_pre.append(float(pm[:, qpos[:half]].mean()))
                    ponder_post.append(float(pm[:, qpos[half:]].mean()))
                break
    # WikiText-2 probe: test split is confirmation only, run after
    # the valid numbers (same 10 fresh batches, seeds 90000+i).
    test_losses, test_accs = [], []
    if lm is not None and lm_data in ("wikitext2", "wikitext103") and lm.test is not None:
        with torch.no_grad():
            for i in range(10):
                x, y, mask = lm.batch(batch, seed=90000 + i, split="test")
                logits = model(x)
                test_losses.append(masked_ce(logits, y, mask).item())
                test_accs.append(masked_acc(logits, y, mask))
    # (plain trm_attn behaviour) on the same trained weights. Only
    # for switch — the falsifier's ablation bar lives there.
    ablation_switch_fixed_r3 = None
    if task == "switch":
        act_layers = [m for m in model.modules()
                      if hasattr(m, "fixed_r")]
        if act_layers:
            for m in act_layers:
                m.fixed_r = 3
            abl_accs = []
            with torch.no_grad():
                for i in range(10):
                    x, y, mask = get_batch(task, batch, seed=90000 + i)
                    logits = model(x)
                    abl_accs.append(masked_acc(logits, y, mask))
            ablation_switch_fixed_r3 = float(sum(abl_accs) / len(abl_accs))
            for m in act_layers:
                m.fixed_r = None
    # Multihop order ablation (phase 7, candidate 23): same trained
    # model, evaluated on chains whose pair order is shuffled. If
    # accuracy does not drop, temporal order is not doing the work.
    if task == "multihop":
        shuf_accs = []
        with torch.no_grad():
            for i in range(10):
                x, y, mask = get_batch(task, batch, seed=90000 + i, shuffle=True)
                logits = model(x)
                shuf_accs.append(masked_acc(logits, y, mask))
        result_shuffled = float(sum(shuf_accs) / len(shuf_accs))
    result = {
        "model": model_name,
        "task": task,
        "steps": steps,
        "batch": batch,
        "seed": seed,
        "d": d,
        "chunk": chunk,
        "resumed_from": resumed_from,
        "params": model.n_params(),
        "final_train_loss": checkpoint.mean_last(losses),
        "eval_loss": float(sum(eval_losses) / len(eval_losses)),
        "heldout_accuracy": float(sum(accs) / len(accs)),
        "seconds": round(time.time() - t0, 1),
        "ponder_tau": ponder_tau,
        "mean_ponder_train": (float(sum(ponder_traj) / len(ponder_traj))
                              if ponder_traj else None),
    }
    if ponder_pre:
        result["ponder_pre_switch"] = float(sum(ponder_pre) / len(ponder_pre))
        result["ponder_post_switch"] = float(sum(ponder_post) / len(ponder_post))
    if halt1:
        result["halt_frac_step1"] = float(sum(halt1) / len(halt1))
    if ablation_switch_fixed_r3 is not None:
        result["ablation_switch_fixed_r3"] = ablation_switch_fixed_r3
    if task == "multihop":
        result["heldout_accuracy_shuffled"] = result_shuffled
    if task == "charlm":
        result["val_perplexity"] = float(math.exp(result["eval_loss"]))
    if lm is not None and lm_data in LM_CORPUS:
        result["lm_corpus"] = LM_CORPUS[lm_data]
        result["lm_vocab"] = lm.vocab
        result["lm_train_chars"] = lm.train_chars
        result["lm_val_chars"] = lm.val_chars
        if test_losses:
            result["test_eval_loss"] = float(sum(test_losses) / len(test_losses))
            result["test_perplexity"] = float(math.exp(result["test_eval_loss"]))
            result["test_accuracy"] = float(sum(test_accs) / len(test_accs))
    if model_name == "skip_lm":
        # re-run one batch to read the skip rate
        with torch.no_grad():
            x, _, _ = lm.batch(8, seed=1) if lm else get_batch(task, 8, seed=1)
            model(x)
        layer = model.layers[1]
        result["skip_rate"] = getattr(layer, "last_skip_rate", None)
    for layer in model.layers:
        # Diagnostics live on the layer itself (TRM/HRM/MemReasoner)
        # or on its mixer (Delta/NSA/ARMT inside a Block) — check both.
        objs = [layer]
        if hasattr(layer, "mixer"):
            objs.append(layer.mixer)
        for obj in objs:
            if hasattr(obj, "last_slow_delta"):
                result["slow_delta"] = obj.last_slow_delta
            if hasattr(obj, "last_fast_delta"):
                result["fast_delta"] = obj.last_fast_delta
            if hasattr(obj, "last_hop_entropy"):
                result["hop_entropy"] = list(obj.last_hop_entropy)
            if hasattr(obj, "last_write_beta"):
                result["write_beta"] = obj.last_write_beta
            if hasattr(obj, "last_ns_resid"):
                result["ns_resid"] = obj.last_ns_resid
            if hasattr(obj, "last_gamma_mean"):
                result["gamma_mean"] = obj.last_gamma_mean
            if hasattr(obj, "last_lambda"):
                result["lambda"] = obj.last_lambda
                result["bucket_norms"] = obj.last_bucket_norms
            if hasattr(obj, "last_sleep_gain"):
                result["sleep_gain"] = obj.last_sleep_gain
                result["slow_norm"] = obj.last_slow_norm
            if hasattr(obj, "last_read_entropy"):
                result["read_entropy"] = obj.last_read_entropy
                result["alloc_gate"] = obj.last_alloc_gate
                result["free_gate"] = obj.last_free_gate
                result["linkage_use"] = obj.last_linkage_use
            if hasattr(obj, "last_anchor_count"):
                # MARCH anchors (candidate 1): routing diagnostics.
                result["anchor_count"] = obj.last_anchor_count
                result["null_rate"] = obj.last_null_rate
                result["route_entropy"] = obj.last_route_entropy
        if hasattr(layer, "last_feedback_scale"):
            result["feedback_scale"] = layer.last_feedback_scale
        if hasattr(layer, "last_z_delta"):
            result["z_delta"] = layer.last_z_delta
        if hasattr(layer, "last_mean_ponder"):
            # ACT (candidate 55): mean ponder on the last eval batch.
            # halt_frac_step1 is NOT re-read here: the eval loop
            # already recorded it as a 10-batch mean.
            result["mean_ponder"] = layer.last_mean_ponder
        if hasattr(layer, "memory") and hasattr(layer.memory, "last_slot_usage"):
            result["slot_usage"] = layer.memory.last_slot_usage
            result["top1_share"] = layer.memory.last_top1_share
        if hasattr(layer, "mixer") and hasattr(layer.mixer, "last_gates"):
            result["nsa_gates"] = layer.mixer.last_gates
    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = "" if chunk == 16 else f"-c{chunk}"
    if d != 64:
        suffix += f"-d{d}"
    if steps != DEFAULT_STEPS[task]:
        suffix += f"-s{steps}"
    if eval_r is not None:
        suffix += f"-er{eval_r}"
    if seed != 0:
        suffix += f"-seed{seed}"
    if ponder_tau != 0.0:
        suffix += f"-tau{ponder_tau}"
    if task == "charlm" and lm_data in LM_SUFFIX:
        suffix += LM_SUFFIX[lm_data]
    path = RESULTS / f"torch-{model_name}-{task}{suffix}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="transformer")
    ap.add_argument("--task", default="mqar")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--eval_r", type=int, default=None)
    ap.add_argument("--ponder-tau", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lm-data", choices=["tiny", "wikitext2", "wikitext103", "code", "mixed"], default="tiny")
    ap.add_argument("--mix-code-frac", type=float, default=0.5,
                    help="candidate 188: fraction of training rows "
                         "drawn from code when --lm-data mixed "
                         "(0.5 = half WikiText, half code; 0 "
                         "reproduces the WikiText build, 1 the "
                         "code build)")
    ap.add_argument("--resume", action="store_true",
                    help="resume from the latest periodic checkpoint if one exists")
    ap.add_argument("--ckpt-interval", type=int, default=500)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if args.all:
        for m in ("transformer", "deltanet", "hybrid31", "surprise_delta", "ttt_fastweight"):
            for t in ("mqar", "copy", "parity"):
                run(m, t, steps=args.steps, batch=args.batch, lr=args.lr,
                    resume=args.resume, ckpt_interval=args.ckpt_interval)
        run("skip_lm", "charlm", steps=args.steps, batch=args.batch, lr=args.lr,
            resume=args.resume, ckpt_interval=args.ckpt_interval)
        for m in ("transformer", "deltanet", "hybrid31"):
            run(m, "charlm", steps=args.steps, batch=args.batch, lr=args.lr,
                resume=args.resume, ckpt_interval=args.ckpt_interval)
    else:
        run(args.model, args.task, steps=args.steps, batch=args.batch, lr=args.lr, d=args.d, chunk=args.chunk, eval_r=args.eval_r, seed=args.seed, ponder_tau=args.ponder_tau, lm_data=args.lm_data, resume=args.resume, ckpt_interval=args.ckpt_interval, mix_code_frac=args.mix_code_frac)

