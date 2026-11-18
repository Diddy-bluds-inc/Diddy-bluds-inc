"""Train + evaluate candidate 74 (matrix 24).

Copied from train_load58.py (the ported 52/53 trainer with the
sweep to 128 and the per-load diagnostics, verified against 52a
to within a point), with the read swapped to
load74.WhitenedReadLayer (hop-1 only, per-store key whitening
before scoring, --whiten {on,off}; the whiten-off control runs
on the identical code path). See
candidates/74-whitened-store-conditioned-read.md for the
falsifier: MQAR >= 90.35% AND sweep >= 61.5% at 64 AND sweep >=
42.1% at 128, hit flat within +/-2 pts of the control, gap
narrowed >= 5 pts, whitened condition number >= 5x smaller than
raw at 64 and 128 pairs.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
torch.set_num_threads(2)  # 1.5 shared CPUs: 4 threads thrash, 2 is ~3x faster
import torch.nn.functional as F

from models import Block, SequenceModel
from load74 import WhitenedReadLayer
from tasks import VOCAB, CharLM, batch_parity, get_batch
from train import _make_lm, masked_acc, masked_ce
import checkpoint

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"
DATA = ROOT / "data" / "tiny-shakespeare.txt"

# Device support (matrix 18 Kaggle note): local runs stay on CPU by
# default; the Kaggle kernel passes device="cuda". All batch fetches
# go through _mv so train + every eval helper land on DEV.
DEV = torch.device("cpu")


def _mv(x, y, mask):
    return x.to(DEV), y.to(DEV), mask.to(DEV)

DEFAULT_STEPS = {"mqar": 2000, "copy": 1500, "rcopy": 1500, "parity": 1000,
                 "charlm": 1500, "switch": 2000}

# Baselines from the run (ai-architectures/results/final-report.md).
BASELINE = {
    "mqar": {"trm_attn": 86.5, "transformer": 46.7},
    "copy": {"trm_attn": 98.0, "transformer": None},
    "rcopy": {"scm": 99.1, "transformer": 71.1},
    "parity": {"trm_attn": 50.0, "transformer": 50.0},  # chance; no counter here
    "switch": {"trm_attn": 82.4, "transformer": 48.6},
    "charlm": {"trm_attn": None, "transformer": 9.96},  # perplexity
}


def build_load74(vocab, d=64, key_dim=16, val_dim=16, top_k=8,
                 beta_fixed=None, alpha_init=0.5, whiten=True):
    # 53: max_pos 512 — 128-pair MQAR sequences are T=385.
    # 74 is hop-1 only, whitened or raw scoring on the same layer.
    layers = [Block(d, WhitenedReadLayer(d, key_dim=key_dim, val_dim=val_dim,
                                         top_k=top_k, beta_fixed=beta_fixed,
                                         alpha_init=alpha_init, max_pos=512,
                                         hops=1, whiten=whiten)),
              Block(d, WhitenedReadLayer(d, key_dim=key_dim, val_dim=val_dim,
                                         top_k=top_k, beta_fixed=beta_fixed,
                                         alpha_init=alpha_init, max_pos=512,
                                         hops=1, whiten=whiten))]
    return SequenceModel(vocab, d, layers, "load74")


def load74_layers(model):
    return [layer.mixer for layer in model.layers]


def _set_whiten(layers, on):
    for l in layers:
        l.set_whiten(on)


def _eval_cond(model, layers, batch, n_pairs, n_batches=5):
    """Mean condition numbers of the store-key covariance (raw vs
    Sigma + eps*I), the whitening shrinkage factor, and the
    inverse-sqrt identity error, on MQAR at n_pairs. Only
    meaningful with whitening on; with whitening off the layer
    still computes the covariance (the geometry is identical)."""
    _set_eval(layers)
    for l in layers:
        l.set_track_cond(True)
    model.eval()
    raw, ridge, shrink, ident = [], [], [], []
    with torch.no_grad():
        for i in range(n_batches):
            x, y, mask = get_batch("mqar", batch, seed=90000 + i,
                                   n_pairs=n_pairs, n_queries=n_pairs)
            x, y, mask = _mv(x, y, mask)
            _ = model(x)
            raw.append(sum(l.last_cond_raw for l in layers) / len(layers))
            ridge.append(sum(l.last_cond_ridge for l in layers) / len(layers))
            shrink.append(sum(l.last_whiten_shrink for l in layers) / len(layers))
            ident.append(sum(l.last_whiten_identity_err for l in layers)
                         / len(layers))
    for l in layers:
        l.set_track_cond(False)
    _set_eval(layers)
    return {
        "cond_raw": float(sum(raw) / len(raw)),
        "cond_ridge": float(sum(ridge) / len(ridge)),
        "cond_ratio_raw_over_ridge": (
            float(sum(raw) / len(raw)) / max(float(sum(ridge) / len(ridge)), 1e-12)),
        "whiten_shrink": float(sum(shrink) / len(shrink)),
        "whiten_identity_err": float(sum(ident) / len(ident)),
    }


def _set_eval(layers, ablate=None, dense=False):
    for l in layers:
        if ablate == "read":
            l.set_ablate(read=True)
        else:
            l.set_ablate()
        l.set_dense(dense)


def _set_eval_hops(layers, h):
    for l in layers:
        l.set_eval_hops(h)


def _positive_entries(x, mask, task):
    """Positive stored-entry index per (batch, query position).

    The write at step s binds key_proj(x_{s-1}), so the stored entry
    for key token at position j is j+1. For a query token x[b,t] the
    positive is the first occurrence of that token among the key
    positions: even positions in the pair block for MQAR, any earlier
    position for copy. Returns (query_positions, pos_idx, valid)
    with pos_idx (B, n_q) Long and valid (B, n_q) bool; entries
    without a match (or with j >= t, i.e. no stored entry yet) are
    invalid and skipped by the loss / margin.
    """
    B, T = x.shape
    qpos = mask[0].nonzero(as_tuple=True)[0]  # same positions every row
    if task == "mqar":
        n_pairs = (T - 1) // 3
        keys = x[:, 0:2 * n_pairs:2]  # (B, P) key tokens
        q_tok = x[:, qpos]            # (B, n_q)
        match = keys.unsqueeze(2) == q_tok.unsqueeze(1)  # (B, P, n_q)
        first = match.float().argmax(dim=1)              # (B, n_q)
        valid = match.any(dim=1)
        pos_idx = first * 2 + 1  # entry j+1 for key at even position j
    elif task in ("copy", "rcopy"):
        q_tok = x[:, qpos]
        match = x.unsqueeze(2) == q_tok.unsqueeze(1)  # (B, T, n_q)
        first = match.float().argmax(dim=1)            # (B, n_q)
        valid = match.any(dim=1) & (first < qpos.unsqueeze(0))
        pos_idx = first + 1
    else:
        return None
    return qpos, pos_idx, valid


def _contrastive_loss(layers, x, mask, task):
    """Mean cross-entropy of the read scores against the positive
    entry, over layers and scored positions. Returns None when the
    task has no well-defined positive (charlm / parity / switch)."""
    found = _positive_entries(x, mask, task)
    if found is None:
        return None
    qpos, pos_idx, valid = found
    losses = []
    for l in layers:
        for qi, t in enumerate(qpos.tolist()):
            scores = l._scores[t]  # (B, N_t), graph intact
            if scores is None:
                continue
            v = valid[:, qi]
            if not v.any():
                continue
            losses.append(F.cross_entropy(scores[v], pos_idx[v, qi]))
    if not losses:
        return None
    return torch.stack(losses).mean()


def _eval_parity(model, layers, batch, length, n_batches=10, ablate=None,
                 dense=None):
    """Held-out parity accuracy at one length, optionally with an
    eval-time ablation on the same weights. No counter in this
    candidate, so parity is expected at chance — reported, never a
    kill."""
    _set_eval(layers, ablate, dense)
    model.eval()
    accs = []
    with torch.no_grad():
        for i in range(n_batches):
            x, y, mask = batch_parity(batch, length=length, seed=90000 + i)
            x, y, mask = _mv(x, y, mask)
            logits = model(x)
            accs.append(masked_acc(logits, y, mask))
    _set_eval(layers)
    return float(sum(accs) / len(accs))


def _eval_generic(model, layers, task, batch, lm, n_batches=10,
                  ablate=None, dense=None, split="val", **kw):
    _set_eval(layers, ablate, dense)
    model.eval()
    accs, eval_losses, spreads = [], [], []
    supports, ents, betas, alphas, beta_effs = [], [], [], [], []
    expected_supports = []
    with torch.no_grad():
        for i in range(n_batches):
            if lm:
                x, y, mask = lm.batch(batch, seed=90000 + i, split=split)
            else:
                x, y, mask = get_batch(task, batch, seed=90000 + i, **kw)
            x, y, mask = _mv(x, y, mask)
            logits = model(x)
            eval_losses.append(masked_ce(logits, y, mask).item())
            accs.append(masked_acc(logits, y, mask))
            spreads.append(sum(l.last_key_spread for l in layers) / len(layers))
            supports.append(sum(l.last_support for l in layers) / len(layers))
            ents.append(sum(l.last_read_entropy for l in layers) / len(layers))
            betas.append(sum(l.last_beta for l in layers) / len(layers))
            alphas.append(sum(l.last_alpha for l in layers) / len(layers))
            beta_effs.append(sum(l.last_beta_eff_mean for l in layers) / len(layers))
            # Expected mean support for a top-k read on a sequence of
            # length T: mean over steps of min(k, t+1) — the store
            # holds t+1 patterns at step t, so the warm-up steps
            # pull the mean below k. Comparing raw support to k
            # flags a measurement artifact, not a mechanism finding.
            k = layers[0].top_k
            T = x.shape[1]
            expected_supports.append(
                sum(min(k, t + 1) for t in range(T)) / T)
    _set_eval(layers)
    return (float(sum(accs) / len(accs)),
            float(sum(eval_losses) / len(eval_losses)),
            float(sum(spreads) / len(spreads)),
            float(sum(supports) / len(supports)),
            float(sum(ents) / len(ents)),
            float(sum(betas) / len(betas)),
            float(sum(expected_supports) / len(expected_supports)),
            float(sum(alphas) / len(alphas)),
            float(sum(beta_effs) / len(beta_effs)))


def _eval_hit_rate(model, layers, batch, n_pairs, n_batches=5, hop=2):
    """Top-1 hit rate on MQAR: for each query position, is the
    argmax read pattern the stored pattern whose key token equals
    the query token? The write at step s binds key_proj(x_{s-1}),
    so the stored pattern for key token at position j is entry
    j+1 in the store. Reported per layer, averaged."""
    _set_eval(layers)
    model.eval()
    hits, total = 0, 0
    with torch.no_grad():
        for i in range(n_batches):
            x, y, mask = get_batch("mqar", batch, seed=90000 + i,
                                   n_pairs=n_pairs, n_queries=n_pairs)
            x, y, mask = _mv(x, y, mask)
            _ = model(x)
            B, T = x.shape
            for l in layers:
                top1 = (l.last_top1_hop1 if hop == 1 else
                        l.last_top1_hop2 if hop == 2 and
                        getattr(l, "last_top1_hop2", None) is not None else
                        l.last_top1)  # (B, T) argmax pattern index
                for b in range(B):
                    for t in range(T):
                        if not mask[b, t]:
                            continue
                        # Keys live at EVEN positions in the pair
                        # block (0..2P-1); values at odd ones can
                        # coincidentally equal the query token, so
                        # only even positions count. Take the first
                        # matching key — duplicate keys make the
                        # query ambiguous anyway. The write at step
                        # s binds key_proj(x_{s-1}), so the stored
                        # entry for key token at position j is j+1.
                        js = [j for j in range(0, 2 * n_pairs, 2)
                              if int(x[b, j].item()) == int(x[b, t].item())]
                        if not js:
                            continue
                        true_idx = js[0] + 1
                        total += 1
                        if int(top1[b, t].item()) == true_idx:
                            hits += 1
    _set_eval(layers)
    return float(hits / total) if total else 0.0


def _eval_margin(model, layers, batch, n_pairs, n_batches=5, hop=2):
    """Mean margin (s_true - best distractor score) on MQAR at the
    scored positions, per layer averaged. Positive margin means the
    true key outranks every distractor; the contrastive loss is
    supposed to push this up at load. Uses the stashed scores."""
    _set_eval(layers)
    model.eval()
    margins = []
    with torch.no_grad():
        for i in range(n_batches):
            x, y, mask = get_batch("mqar", batch, seed=90000 + i,
                                   n_pairs=n_pairs, n_queries=n_pairs)
            x, y, mask = _mv(x, y, mask)
            _ = model(x)
            found = _positive_entries(x, mask, "mqar")
            if found is None:
                continue
            qpos, pos_idx, valid = found
            for l in layers:
                for qi, t in enumerate(qpos.tolist()):
                    # Hop-2 scores exist only on a hops=2 model; a
                    # hops=1 model's _scores_hop2 is all None, so
                    # fall back to the hop-1 scores (== _scores).
                    h2 = getattr(l, "_scores_hop2", None)
                    h2_live = (h2 is not None and
                               any(v is not None for v in h2))
                    if hop == 1:
                        sl = l._scores_hop1
                    elif h2_live:
                        sl = h2
                    else:
                        sl = l._scores
                    scores = sl[t]
                    if scores is None:
                        continue
                    v = valid[:, qi]
                    if not v.any():
                        continue
                    s = scores[v]  # (n_valid, N)
                    p = pos_idx[v, qi]
                    s_pos = s.gather(1, p.unsqueeze(1)).squeeze(1)
                    s_masked = s.clone()
                    s_masked.scatter_(1, p.unsqueeze(1), float("-inf"))
                    s_best = s_masked.max(dim=1).values
                    margins.append(float((s_pos - s_best).mean()))
    _set_eval(layers)
    return float(sum(margins) / len(margins)) if margins else 0.0


def _eval_mqar_sweep(model, layers, batch, n_batches=10, dense=None):
    """MQAR accuracy at 4/8/16/32/64/128 pairs with the same weights."""
    sweep = {}
    for P in (4, 8, 16, 32, 64, 128):
        acc, _, _, _, _, _, _, _, _ = _eval_generic(model, layers, "mqar", batch, None,
                                                    n_batches=n_batches,
                                                    n_pairs=P, n_queries=P,
                                                    dense=dense)
        sweep[str(P)] = acc
    return sweep


def _orth_fro(layer):
    # Candidate 54 diagnostic: ||W_k W_k^T - I||_F on the tied key
    # projection (key_dim x d). A random 16x64 init is already near
    # orthogonal, so the start value is the control, not zero.
    W = layer.key_proj.weight
    G = W @ W.T
    I = torch.eye(G.shape[0], device=W.device)
    return float((G - I).norm().item())


def run(task, steps=None, batch=64, seed=0, d=64, lr=2e-3,
        key_dim=16, val_dim=16, top_k=8, beta_fixed=None,
        alpha_init=0.5, lam=0.0, train_pairs=8,
        train_len=16, eval_lens=(16, 32, 64),
        prefix="load74", lam_orth=0.0, train_pairs_list=None,
        whiten="on", device="cpu", lm_data="tiny",
        resume=False, ckpt_interval=500):
    global DEV
    DEV = torch.device(device)
    torch.manual_seed(seed)
    steps = steps or DEFAULT_STEPS[task]
    lm = _make_lm(task, lm_data)
    vocab = lm.vocab if lm else VOCAB[task]
    model = build_load74(vocab, d=d, key_dim=key_dim, val_dim=val_dim,
                         top_k=top_k, beta_fixed=beta_fixed,
                         alpha_init=alpha_init, whiten=(whiten == "on"))
    model.to(DEV)
    layers = load74_layers(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    # Checkpoint/resume (checkpoint.py contract): resume from the
    # latest {prefix}-step*.pt if one exists, else start fresh. The
    # cosine schedule is rebuilt from the restored step, not from 0:
    # by setting last_epoch to S+1 (the loaded lr is already the
    # post-step-S value).
    ckpt_prefix = f"{prefix}-{task}"
    if whiten == "off":
        ckpt_prefix += "-raw"
    if seed != 0:
        ckpt_prefix += f"-seed{seed}"
    resumed_from = None
    if resume:
        ckpt_path = checkpoint.latest(ckpt_prefix)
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
            print(f"--resume: no checkpoint for {ckpt_prefix}, starting fresh",
                  flush=True)
    start_step = (resumed_from + 1) if resumed_from is not None else 0
    t0 = time.time()
    losses = []
    con_losses = []
    orth_losses = []
    orth_start = _orth_fro(layers[0])
    ent_traj, spread_traj, support_traj, beta_traj = [], [], [], []
    alpha_traj, beta_eff_traj = [], []
    for step in range(start_step, steps):
        if lm:
            x, y, mask = lm.batch(batch, seed=1000 + step)
        elif task == "parity":
            x, y, mask = batch_parity(batch, length=train_len, seed=1000 + step)
        elif task == "mqar":
            # 52: train at load — MQAR batches at train_pairs (64),
            # so the read + contrastive loss see the eval load.
            # 56b: --train-pairs-list cycles the load per batch.
            tp = (train_pairs_list[step % len(train_pairs_list)]
                  if train_pairs_list else train_pairs)
            x, y, mask = get_batch(task, batch, seed=1000 + step,
                                   n_pairs=tp, n_queries=tp)
        else:
            x, y, mask = get_batch(task, batch, seed=1000 + step)
        x, y, mask = _mv(x, y, mask)
        logits = model(x)
        loss = masked_ce(logits, y, mask)
        if lam > 0:
            con = _contrastive_loss(layers, x, mask, task)
            if con is not None:
                loss = loss + lam * con
                con_losses.append(float(con.detach()))
        if lam_orth > 0:
            # Candidate 54: lambda_orth * ||W_k W_k^T - I||^2_F / key_dim
            # on layers[0]'s tied key projection (spec: layers[0] only).
            W = layers[0].key_proj.weight
            G = W @ W.T
            I = torch.eye(G.shape[0], device=W.device)
            orth = ((G - I) ** 2).sum() / key_dim
            loss = loss + lam_orth * orth
            orth_losses.append(float(orth.detach()))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        checkpoint.periodic_save(ckpt_prefix, model, opt, step, ckpt_interval,
                                 extra={"rng": torch.get_rng_state(), "total_steps": steps})
        losses.append(loss.item())
        if step % 50 == 0:
            ent_traj.append(sum(l.last_read_entropy for l in layers) / len(layers))
            spread_traj.append(sum(l.last_key_spread for l in layers) / len(layers))
            support_traj.append(sum(l.last_support for l in layers) / len(layers))
            beta_traj.append(sum(l.last_beta for l in layers) / len(layers))
            alpha_traj.append(sum(l.last_alpha for l in layers) / len(layers))
            beta_eff_traj.append(sum(l.last_beta_eff_mean for l in layers) / len(layers))
    result = {
        "model": prefix,
        "task": task,
        "steps": steps,
        "batch": batch,
        "seed": seed,
        "d": d,
        "key_dim": key_dim,
        "val_dim": val_dim,
        "top_k": top_k,
        "beta_fixed": beta_fixed,
        "alpha_init": alpha_init,
        "lambda_contrastive": lam,
        "hops": 1,
        "whiten": whiten,
        "device": str(DEV),
        "train_pairs": train_pairs if task == "mqar" else None,
        "train_pairs_list": list(train_pairs_list) if train_pairs_list else None,
        "lambda_orth": lam_orth,
        "orth_fro_start": orth_start,
        "orth_fro_end": _orth_fro(layers[0]),
        "mean_orth_loss": (float(sum(orth_losses) / len(orth_losses))
                           if orth_losses else None),
        "train_len": train_len if task == "parity" else None,
        "params": model.n_params(),
        "final_train_loss": float(sum(losses[-50:]) / len(losses[-50:])),
        "seconds": round(time.time() - t0, 1),
        "resumed_from": resumed_from,
        "mean_contrastive_loss": (float(sum(con_losses) / len(con_losses))
                                  if con_losses else None),
        "late_contrastive_loss": float(con_losses[-1]) if con_losses else None,
        "mean_read_entropy": float(sum(ent_traj) / len(ent_traj)) if ent_traj else 0.0,
        "late_read_entropy": float(ent_traj[-1]) if ent_traj else 0.0,
        "read_entropy_traj": [round(v, 3) for v in ent_traj],
        "key_spread_traj": [round(v, 3) for v in spread_traj],
        "mean_key_spread": float(sum(spread_traj) / len(spread_traj)) if spread_traj else 0.0,
        "late_key_spread": float(spread_traj[-1]) if spread_traj else 0.0,
        "support_traj": [round(v, 2) for v in support_traj],
        "mean_support": float(sum(support_traj) / len(support_traj)) if support_traj else 0.0,
        "late_support": float(support_traj[-1]) if support_traj else 0.0,
        "beta_traj": [round(v, 3) for v in beta_traj],
        "late_beta": float(beta_traj[-1]) if beta_traj else 0.0,
        "alpha_traj": [round(v, 3) for v in alpha_traj],
        "late_alpha": float(alpha_traj[-1]) if alpha_traj else 0.0,
        "beta_eff_traj": [round(v, 3) for v in beta_eff_traj],
        "late_beta_eff": float(beta_eff_traj[-1]) if beta_eff_traj else 0.0,
    }
    if task == "parity":
        parity_acc = {}
        for L in eval_lens:
            parity_acc[str(L)] = _eval_parity(model, layers, batch, L)
        result["parity_by_len"] = parity_acc
        result["heldout_accuracy"] = parity_acc.get(str(train_len), parity_acc[str(eval_lens[0])])
        abl = {}
        for L in eval_lens:
            abl[str(L)] = _eval_parity(model, layers, batch, L, ablate="read")
        result["ablation_read"] = abl
        result["key_spread"] = result["late_key_spread"]
    else:
        (acc, ev_loss, spread, support, ent, beta, exp_support,
         alpha, beta_eff) = _eval_generic(model, layers, task, batch, lm)
        result["heldout_accuracy"] = acc
        result["eval_loss"] = ev_loss
        result["key_spread"] = spread
        result["read_support"] = support
        result["expected_support"] = exp_support
        result["read_entropy"] = ent
        result["beta"] = beta
        result["alpha"] = alpha
        result["beta_eff"] = beta_eff
        if task == "charlm":
            result["val_perplexity"] = float(math.exp(ev_loss))
        if task == "charlm" and lm_data == "wikitext2":
            result["lm_corpus"] = "wikitext2-raw-v1"
            result["lm_vocab"] = lm.vocab
            result["lm_train_chars"] = lm.train_chars
            result["lm_val_chars"] = lm.val_chars
            # Test split is confirmation only, after the valid numbers.
            t_acc, t_loss, _, _, _, _, _, _, _ = _eval_generic(
                model, layers, task, batch, lm, split="test")
            result["test_eval_loss"] = t_loss
            result["test_perplexity"] = float(math.exp(t_loss))
            result["test_accuracy"] = t_acc
        # Eval-time ablation on the same trained weights: zero the
        # sparse read. If the task stays solved, the memory is decoration.
        r_acc, _, _, _, _, _, _, _, _ = _eval_generic(model, layers, task, batch, lm,
                                                      ablate="read")
        result["ablation_read"] = r_acc
        # Sparsity ablation: dense softmax over the full store on the
        # same weights (43's read).
        d_acc, _, _, _, _, _, _, _, _ = _eval_generic(model, layers, task, batch, lm,
                                                      dense=True)
        result["accuracy_dense"] = d_acc
        if task == "mqar":
            result["mqar_pair_sweep"] = _eval_mqar_sweep(model, layers, batch)
            sweep_dense = _eval_mqar_sweep(model, layers, batch, dense=True)
            result["mqar_pair_sweep_dense"] = sweep_dense
            result["hit_rate_8_pairs"] = _eval_hit_rate(model, layers, batch, 8)
            result["hit_rate_64_pairs"] = _eval_hit_rate(model, layers, batch, 64)
            result["hit_rate_128_pairs"] = _eval_hit_rate(model, layers, batch, 128)
            result["margin_8_pairs"] = _eval_margin(model, layers, batch, 8)
            result["margin_64_pairs"] = _eval_margin(model, layers, batch, 64)
            result["margin_128_pairs"] = _eval_margin(model, layers, batch, 128)
            # --- Candidate 74 diagnostics (spec, mandatory) ---
            result["gap_hit_minus_acc_128"] = (
                result["hit_rate_128_pairs"]
                - result["mqar_pair_sweep"]["128"])
            result["gap_hit_minus_acc_64"] = (
                result["hit_rate_64_pairs"]
                - result["mqar_pair_sweep"]["64"])
            result["cond_64_pairs"] = _eval_cond(model, layers, batch, 64)
            result["cond_128_pairs"] = _eval_cond(model, layers, batch, 128)
            # 74 falsifier bars, against the in-matrix no-whitening
            # control constants (58 hops=1 headline: MQAR 90.9%,
            # sweep64 61.7%, acc128 34.3%, hit128 62.7%, gap128 28.4
            # pts, margin128 +0.219). The write-up re-checks these
            # against the actual whiten-off control run on this
            # same code path.
            mqar_pct = result["heldout_accuracy"] * 100
            sw64 = result["mqar_pair_sweep"]["64"] * 100
            sw128 = result["mqar_pair_sweep"]["128"] * 100
            hit128 = result["hit_rate_128_pairs"] * 100
            gap128 = result["gap_hit_minus_acc_128"] * 100
            result["falsifier_74_headline"] = (
                "PASS" if (mqar_pct >= 90.35 and sw64 >= 61.5
                           and sw128 >= 42.1) else "KILL")
            result["falsifier_74_ranking"] = (
                "PASS" if (abs(hit128 - 62.7) <= 2.0
                           and (sw128 - 34.3) >= 5.0) else "KILL")
            result["falsifier_74_gap"] = (
                "PASS" if gap128 <= 23.4 else "KILL")
            c64 = result["cond_64_pairs"]
            c128 = result["cond_128_pairs"]
            result["falsifier_74_whitening"] = (
                "PASS" if (c64["cond_ratio_raw_over_ridge"] >= 5.0
                           and c128["cond_ratio_raw_over_ridge"] >= 5.0)
                else "KILL")
    # Falsifier verdicts from the candidate 52 spec (same shape as 48's).
    base = BASELINE.get(task, {})
    final_loss = result["final_train_loss"]
    diverged = (not math.isfinite(final_loss)) or final_loss > 10.0
    result["falsifier_stability"] = "KILL-DIVERGED" if diverged else "OK"
    if result["key_spread"] > 0.9:
        result["falsifier_key_spread"] = "KILL-KEYS-COLLAPSED"
    else:
        result["falsifier_key_spread"] = "OK"
    if task == "mqar":
        acc_pct = result["heldout_accuracy"] * 100
        result["falsifier_mqar"] = (
            "BEAT-TRM-ATTN" if acc_pct >= base["trm_attn"] else
            "PASS-ABOVE-TRANSFORMER" if acc_pct > base["transformer"] else
            "KILL" if acc_pct <= 12.0 else "BELOW-TRANSFORMER")
        sweep64 = result["mqar_pair_sweep"]["64"] * 100
        result["falsifier_pair_sweep"] = (
            "PASS-HOLDS-40-AT-64" if sweep64 >= 40.0 else
            "KILL-COLLAPSES-LIKE-42")
        sweep128 = result["mqar_pair_sweep"]["128"] * 100
        result["falsifier_pair_sweep_128"] = (
            "PASS-HOLDS-40-AT-128" if sweep128 >= 40.0 else
            "KILL-COLLAPSES-AT-128")
        result["falsifier_margin_128"] = (
            "POSITIVE" if result["margin_128_pairs"] > 0 else
            "NEGATIVE-KEYS-NOT-SEPARATED")
        dense64 = result["mqar_pair_sweep_dense"]["64"] * 100
        result["falsifier_sparsity"] = (
            "PASS-SPARSE-BEATS-DENSE" if sweep64 - dense64 >= 5.0 else
            "KILL-SPARSE-DECORATION")
        abl = result["ablation_read"] * 100
        result["falsifier_read_ablation"] = (
            "KILL-DECORATION" if abl > base["transformer"] and acc_pct > base["transformer"]
            else "OK-READ-USED")
        result["falsifier_support"] = (
            "OK-SUPPORT-AT-K"
            if abs(result["read_support"] - result["expected_support"]) <= 0.5
            else "FLAG-SUPPORT-DRIFT")
        # Margin diagnostic: the contrastive loss is supposed to push
        # the 64-pair margin up vs the lambda=0 control. The control
        # comparison itself lives in the spec Result section (needs
        # both runs); here we just record whether the margin is
        # positive at load.
        result["falsifier_margin_64"] = (
            "POSITIVE" if result["margin_64_pairs"] > 0 else
            "NEGATIVE-KEYS-NOT-SEPARATED")
    if task == "rcopy":
        acc_pct = result["heldout_accuracy"] * 100
        result["falsifier_rcopy"] = (
            "PRESERVED" if acc_pct >= 90.0 else
            "TRADEOFF" if acc_pct >= base["transformer"] else "KILL-BROKE-LIFO")
    if task == "charlm":
        result["falsifier_charlm"] = (
            "WORSE-THAN-TRANSFORMER" if result["val_perplexity"] > base["transformer"] else
            "BEATS-TRANSFORMER")
    if task == "copy" and steps == 200:
        # Smoke-test criteria from the spec: finite loss, above chance
        # (6.25%), support at k, sparse accuracy >= dense accuracy on
        # the same weights (the selection must not hurt before it can
        # help).
        support_ok = (abs(result["read_support"] - result["expected_support"])
                      <= 0.5)
        sparse_ok = result["heldout_accuracy"] >= result["accuracy_dense"]
        ok = (math.isfinite(final_loss)
              and result["heldout_accuracy"] > 0.0625
              and support_ok and sparse_ok)
        result["smoke_pass"] = bool(ok)
        result["smoke_support_ok"] = bool(support_ok)
        result["smoke_sparse_ge_dense"] = bool(sparse_ok)
    if task == "mqar" and steps == 200:
        # MQAR smoke criteria (74 spec): finite loss, above chance
        # (1.6%), 8-pair hit rate >= 90%, and the whitened
        # condition number >= 5x smaller than the raw one at eval
        # (the construction check — if the ridge dominates at
        # smoke, stop and fix eps, do not burn the headline).
        # Cond is measured at 64 pairs (the mechanism only bites
        # at load; at 8 pairs the covariance is rank-deficient by
        # construction).
        cond64 = _eval_cond(model, layers, batch, 64)
        result["smoke_cond_64_pairs"] = cond64
        # The cond construction check applies only with whitening
        # on: with whitening off there is no whitening to verify
        # (track_cond never fires, so the ratio reads 0.0 — not a
        # failure of the module).
        cond_ok = (cond64["cond_ratio_raw_over_ridge"] >= 5.0
                   if whiten == "on" else True)
        ok = (math.isfinite(final_loss)
              and result["heldout_accuracy"] > 0.016
              and result["hit_rate_8_pairs"] >= 0.90
              and result["margin_128_pairs"] > -0.5
              and cond_ok)
        result["smoke_pass"] = bool(ok)
        result["smoke_hit_8_ge_90"] = bool(result["hit_rate_8_pairs"] >= 0.90)
        result["smoke_margin_128_above_neg05"] = bool(result["margin_128_pairs"] > -0.5)
        result["smoke_cond_ratio_ge_5"] = bool(cond_ok)
    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = ""
    if d != 64:
        suffix += f"-d{d}"
    if steps != DEFAULT_STEPS[task]:
        suffix += f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    if beta_fixed is not None:
        suffix += f"-b{beta_fixed}"
    if top_k != 8:
        suffix += f"-k{top_k}"
    if lam != 0.1:
        suffix += f"-lam{lam}"
    if lam_orth != 0.0:
        suffix += f"-lo{lam_orth}"
    if key_dim != 16:
        suffix += f"-kd{key_dim}"
    if val_dim != 16:
        suffix += f"-vd{val_dim}"
    if whiten == "off":
        suffix += "-raw"
    if task == "mqar" and train_pairs_list:
        suffix += "-mix" + "-".join(str(v) for v in train_pairs_list)
    elif task == "mqar" and train_pairs != 8:
        suffix += f"-tp{train_pairs}"
    if task == "parity" and train_len != 16:
        suffix += f"-len{train_len}"
    if task == "charlm" and lm_data == "wikitext2":
        suffix += "-wt2"
    path = RESULTS / f"torch-{prefix}-{task}{suffix}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="copy")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--key-dim", type=int, default=16)
    ap.add_argument("--val-dim", type=int, default=16)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--alpha-init", type=float, default=0.5)
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--train-pairs", type=int, default=8)
    ap.add_argument("--train-pairs-list", type=int, nargs="+", default=None)
    ap.add_argument("--lam-orth", type=float, default=0.0)
    ap.add_argument("--whiten", choices=["on", "off"], default="on")
    ap.add_argument("--lm-data", choices=["tiny", "wikitext2"], default="tiny")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--prefix", default="load74")
    ap.add_argument("--train-len", type=int, default=16)
    ap.add_argument("--eval-lens", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true",
                    help="resume from the latest periodic checkpoint if one exists")
    ap.add_argument("--ckpt-interval", type=int, default=500)
    args = ap.parse_args()
    run(args.task, steps=args.steps, batch=args.batch, lr=args.lr, d=args.d,
        key_dim=args.key_dim, val_dim=args.val_dim, top_k=args.top_k,
        beta_fixed=args.beta, alpha_init=args.alpha_init, lam=args.lam,
        train_pairs=args.train_pairs,
        train_pairs_list=args.train_pairs_list,
        lam_orth=args.lam_orth, prefix=args.prefix, whiten=args.whiten,
        device=args.device, lm_data=args.lm_data,
        train_len=args.train_len, eval_lens=tuple(args.eval_lens),
        seed=args.seed, resume=args.resume, ckpt_interval=args.ckpt_interval)
