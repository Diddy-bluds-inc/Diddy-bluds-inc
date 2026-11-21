"""Candidate 85 as a character LM (WikiText-2 probe).

Comp85 has no charlm path: its forward() dispatches by task
(parity/mqar/rcopy) with vocab-64 / 16-way heads. This probe adapts
the EXACT 85 model — Comp85Model, same construction as the joint
run (k=6, key/val 16, max_depth 32, push_dim 16, plus the TTT
block in the recall column), vocab swapped 64 -> 1153 — into the
run's charlm interface (emb -> layers -> ln -> head over vocab):

  h      = emb(x)
  h_r    = recall_layers(h) + TTT block  # 2x TwoHop, then TTT
  h_s    = stack_layers(h)               # 2x Block(SCMLayer)
  logits = mqar_head(ln_recall(h_r) + ln_stack(h_s))

The LM logits come from model.charlm_logits (single source of
truth, shared with the joint trainer's mqar path). Vocab is the
corpus union (WT2 1153, WT-103 5008 — see train.LM_VOCAB).

The counter/parity column is a parity specialist and has no role in
LM, so it is unused; rcopy_head is unused. The LM head is the
model's own mqar_head (Linear(d, vocab)) — no new parameters
beyond the vocab resize every model gets on WikiText-2.

Training is plain LM cross-entropy only: NO teacher forcing (no
gold action schedule exists for text), NO aux action CE, NO entropy
floor — the stack controller must learn its push/pop policy from
the LM loss alone. Tau follows the joint runs' cosine anneal
1.0 -> 0.1 over the run; eval at tau 0.1.

Eval mirrors train_gpu.run_gpu exactly (10 val batches seed
90000+i, 10 test batches, same seeds), so the numbers compare
directly against transformer (val 8.847 / test 8.946) and trm_ttt
(val 2.862 / test 2.935) at 1500 steps, d=128, seed 0.

Extras, in the run's style: stack diagnostics at eval (mean depth,
push/pop/noop rates, action entropy) and a stack-ablation eval
(set_ablate(stack=True) zeroes the stack top read — same semantics
as the joint run's ablate_stack): if val ppl barely moves with the
stack killed, the stack is decoration on real text.

Result: results/torch-comp85-charlm-d128-wt2.json
"""
import json
import math
import time
from pathlib import Path

import torch

from comp85 import Comp85Model
from train import (DEFAULT_STEPS, LM_CORPUS, LM_SUFFIX, LM_VOCAB, RESULTS,
                   _make_lm, masked_acc, masked_ce)

ROOT = Path(__file__).resolve().parent.parent.parent


def _charlm_logits(model, x):
    """Full-85-model LM logits for a char batch."""
    return model.charlm_logits(x)


def _set_tau(model, tau):
    for blk in model.stack_layers:
        blk.mixer.set_tau(tau)


def _eval_lm(model, lm, batch, dev, split):
    """(acc, loss) over 10 fresh batches, plus stack diagnostics."""
    model.eval()
    accs, losses = [], []
    with torch.no_grad():
        for i in range(10):
            x, y, mask = lm.batch(batch, seed=90000 + i, split=split)
            x, y, mask = x.to(dev), y.to(dev), mask.to(dev)
            logits = _charlm_logits(model, x)
            losses.append(masked_ce(logits, y, mask).item())
            accs.append(masked_acc(logits, y, mask))
    diag = {}
    for j, blk in enumerate(model.stack_layers):
        m = blk.mixer
        diag[f"layer{j}_mean_depth"] = round(m.last_mean_depth, 3)
        diag[f"layer{j}_push_rate"] = round(m.last_push_rate, 4)
        diag[f"layer{j}_pop_rate"] = round(m.last_pop_rate, 4)
        diag[f"layer{j}_noop_rate"] = round(m.last_noop_rate, 4)
        diag[f"layer{j}_action_entropy"] = round(m.last_action_entropy, 4)
    return float(sum(accs) / len(accs)), float(sum(losses) / len(losses)), diag


def run_charlm85(steps=None, batch=64, seed=0, d=128, lr=2e-3,
                 lm_data="wikitext2", device="cuda", amp=None,
                 scale_mechanisms=False):
    # scale_mechanisms: candidate 99 (Matrix 31) — dk=dv=max(32,d//4),
    # controller hidden max(32,d//4), push_dim=max(16,d//8). Off = 85
    # exactly. On = model "comp99", result file torch-comp99-*.json.
    # amp: experiment only (mixed-precision A/B, Nov 20 2026). None =
    # amp: experiment only (mixed-precision A/B, Nov 20 2026). None =
    # full precision (the standing rule, TF32 off). "fp16" / "bf16"
    # wrap the TRAINING forward in autocast; eval + ablation eval stay
    # full precision so perplexity numbers stay comparable. Default is
    # None; no trainer default changes. GradScaler only for fp16 on CUDA.
    torch.manual_seed(seed)
    dev = torch.device(device)
    steps = steps or DEFAULT_STEPS["charlm"]
    lm = _make_lm("charlm", lm_data)
    vocab = lm.vocab
    assert vocab == LM_VOCAB[lm_data], \
        f"{lm_data} union vocab expected {LM_VOCAB[lm_data]}, got {vocab}"
    model = Comp85Model(d=d, k=6, vocab=vocab, key_dim=16, val_dim=16,
                        max_depth=32, push_dim=16,
                        scale_mechanisms=scale_mechanisms)
    model.to(dev)
    pdev = next(model.parameters()).device
    print(f"MODEL DEVICE: {pdev} (requested {dev}) params={model.n_params()} "
          f"vocab={vocab}", flush=True)
    # NB: torch.device("cuda") != torch.device("cuda:0") — compare
    # type + index (None index = any index of that type).
    assert pdev.type == dev.type and (dev.index is None
                                      or pdev.index == dev.index), \
        f"model not on {dev} (got {pdev}) — CPU fallback, abort"
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=steps, eta_min=lr * 0.1)
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(amp)
    scaler = None
    if amp == "fp16" and dev.type == "cuda":
        scaler = torch.amp.GradScaler("cuda", enabled=True)
    if amp is not None:
        print(f"AMP: {amp} (scaler={'on' if scaler is not None else 'off'};"
              f" eval stays full precision)", flush=True)
    t0 = time.time()
    losses = []
    for step in range(steps):
        # Joint-run tau anneal, cosine 1.0 -> 0.1 over the run.
        tau = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps))
        _set_tau(model, tau)
        x, y, mask = lm.batch(batch, seed=1000 + step)
        x, y, mask = x.to(dev), y.to(dev), mask.to(dev)
        if step == 0:
            print(f"BATCH DEVICE: {x.device} (requested {dev})", flush=True)
            assert x.device.type == dev.type and (dev.index is None
                                                  or x.device.index == dev.index), \
                "batch not on device — CPU fallback, abort"
        model.train()
        if amp_dtype is not None:
            with torch.autocast(device_type=dev.type, dtype=amp_dtype):
                logits = _charlm_logits(model, x)
                loss = masked_ce(logits, y, mask)
        else:
            logits = _charlm_logits(model, x)
            loss = masked_ce(logits, y, mask)
        opt.zero_grad()
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        losses.append(loss.item())
        if step % 250 == 0:
            print(f"step {step} loss {loss.item():.3f} tau {tau:.2f}",
                  flush=True)
    _set_tau(model, 0.1)  # eval tau, as in the joint runs
    val_acc, val_loss, diag = _eval_lm(model, lm, batch, dev, "val")
    test_acc, test_loss, _ = _eval_lm(model, lm, batch, dev, "test")
    # Stack ablation on the same trained weights: kill the stack top
    # read (set_ablate(stack=True)) and re-eval valid.
    for blk in model.stack_layers:
        blk.mixer.set_ablate(stack=True)
    ab_acc, ab_loss, _ = _eval_lm(model, lm, batch, dev, "val")
    for blk in model.stack_layers:
        blk.mixer.set_ablate(stack=False)
    total_params = model.n_params()
    unused = sum(p.numel() for n, p in model.named_parameters()
                 if n.startswith(("rcopy_head", "counter", "parity_head")))
    ttt_recon = getattr(model.ttt_block.mixer, "last_recon_loss", None)
    model_name = "comp99" if scale_mechanisms else "comp85"
    result = {
        "model": model_name,
        "task": "charlm",
        "steps": steps,
        "batch": batch,
        "seed": seed,
        "d": d,
        "lr": lr,
        "scale_mechanisms": bool(scale_mechanisms),
        "ttt_dk": model.ttt_dk,
        "ttt_dv": model.ttt_dv,
        "ctrl_hidden": model.ctrl_hidden,
        "push_dim": model.stack_layers[0].mixer.push_dim,
        "ttt_recon_loss_val": ttt_recon,
        "adaptation": f"Comp85Model(vocab={vocab}); logits=mqar_head(ln_recall(recall_col incl. TTT block) + ln_stack(stack_col)); counter/parity + rcopy_head unused; plain LM CE only, no teacher forcing / aux CE / entropy floor; tau cosine 1.0->0.1, eval tau 0.1",
        "params": total_params,
        "params_active": total_params - unused,
        "params_unused_rcopy_counter_parity": unused,
        "final_train_loss": float(sum(losses[-50:]) / len(losses[-50:])),
        "eval_loss": val_loss,
        "heldout_accuracy": val_acc,
        "val_perplexity": float(math.exp(val_loss)),
        "test_eval_loss": test_loss,
        "test_perplexity": float(math.exp(test_loss)),
        "test_accuracy": test_acc,
        "ablation_stack_val_perplexity": float(math.exp(ab_loss)),
        "ablation_stack_val_accuracy": ab_acc,
        "stack_diag_val": diag,
        "lm_corpus": LM_CORPUS[lm_data],
        "lm_vocab": lm.vocab,
        "lm_train_chars": lm.train_chars,
        "lm_val_chars": lm.val_chars,
        "seconds": round(time.time() - t0, 1),
        "device": str(dev),
        "device_name": (torch.cuda.get_device_name(0)
                        if dev.type == "cuda" else "cpu"),
        "cuda_available": torch.cuda.is_available(),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "amp": amp or "none",
        "torch_version": torch.__version__,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = ""
    if d != 64:
        suffix += f"-d{d}"
    if steps != DEFAULT_STEPS["charlm"]:
        suffix += f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    if lm_data in LM_SUFFIX:
        suffix += LM_SUFFIX[lm_data]
    if amp:
        suffix += f"-amp{amp}"
    path = RESULTS / f"torch-{model_name}-charlm{suffix}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lm-data", choices=["tiny", "wikitext2", "wikitext103"],
                    default="wikitext2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--amp", choices=["fp16", "bf16"], default=None,
                    help="experiment only: autocast training forward;"
                         " eval stays full precision; default none")
    ap.add_argument("--scale-mechanisms", action="store_true",
                    help="candidate 99: dk=dv=max(32,d//4), controller"
                         " hidden max(32,d//4), push_dim=max(16,d//8);"
                         " off = 85 exactly")
    args = ap.parse_args()
    run_charlm85(steps=args.steps, batch=args.batch, lr=args.lr,
                 d=args.d, seed=args.seed, lm_data=args.lm_data,
                 device=args.device, amp=args.amp,
                 scale_mechanisms=args.scale_mechanisms)
