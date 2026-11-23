"""Device-aware charlm runner for the Kaggle GPU track (job 1: WT2 d=128 LM probe).

Mirrors train.py run() for the charlm path only, but moves the model and
every batch to DEVICE and records device + TF32 state in the result JSON.
The LoL lesson: a bundle that prints cuda=True but never calls .to(DEVICE)
runs on CPU — this module prints the model parameter device and the first
batch device, and asserts the model is on the requested device.

Usage (in-kernel):
  from train_gpu import run_gpu
  run_gpu("trm_ttt", steps=1500, d=128, lm_data="wikitext2", device="cuda")

Result file: ../../results/torch-<model>-charlm[-d128][-sN][-seedN][-wt2].json
(same naming as train.py, plus device/tf32 fields).
"""
import json
import math
import time
from pathlib import Path

import torch

from models import build_model
from tasks import VOCAB
from train import (DEFAULT_STEPS, LM_CORPUS, LM_SUFFIX, RESULTS, _make_lm,
                 masked_acc, masked_ce)

ROOT = Path(__file__).resolve().parent.parent.parent


def run_gpu(model_name, task="charlm", steps=None, batch=64, seed=0, d=64,
            lr=2e-3, chunk=16, lm_data="wikitext2", device="cuda", amp=None,
            causal_ttt=False):
    # causal_ttt (Nov 23 2026 — clean 92 re-run): threaded into
    # build_model -> TTTFastWeightLayer read-before-update. Default
    # False = the old (leaky) behavior exactly; the Nov 20 92 run
    # used it. Recorded in the result JSON + "-causal" suffix.
    # amp: experiment only (mixed-precision A/B, Nov 20 2026). None =
    # full precision (the standing rule, TF32 off). "fp16" / "bf16"
    # wrap the TRAINING forward in autocast; eval stays full precision
    # so perplexity numbers stay comparable. Default is None; no
    # trainer default changes. GradScaler only for fp16 on CUDA.
    torch.manual_seed(seed)
    dev = torch.device(device)
    steps = steps or DEFAULT_STEPS[task]
    lm = _make_lm(task, lm_data)
    vocab = lm.vocab if lm else VOCAB[task]
    model = build_model(model_name, vocab, d=d, chunk=chunk,
                        causal_ttt=causal_ttt)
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
        if lm:
            x, y, mask = lm.batch(batch, seed=1000 + step)
        else:
            raise ValueError("train_gpu is charlm-only")
        x, y, mask = x.to(dev), y.to(dev), mask.to(dev)
        if step == 0:
            print(f"BATCH DEVICE: {x.device} (requested {dev})", flush=True)
            assert x.device.type == dev.type and (dev.index is None
                                                  or x.device.index == dev.index), \
                "batch not on device — CPU fallback, abort"
        if amp_dtype is not None:
            with torch.autocast(device_type=dev.type, dtype=amp_dtype):
                logits = model(x)
                loss = masked_ce(logits, y, mask)
        else:
            logits = model(x)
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
            print(f"step {step} loss {loss.item():.3f}", flush=True)
    model.eval()
    accs, eval_losses = [], []
    with torch.no_grad():
        for i in range(10):
            x, y, mask = lm.batch(batch, seed=90000 + i, split="val")
            x, y, mask = x.to(dev), y.to(dev), mask.to(dev)
            logits = model(x)
            eval_losses.append(masked_ce(logits, y, mask).item())
            accs.append(masked_acc(logits, y, mask))
    test_losses, test_accs = [], []
    if lm is not None and lm_data in ("wikitext2", "wikitext103") and lm.test is not None:
        with torch.no_grad():
            for i in range(10):
                x, y, mask = lm.batch(batch, seed=90000 + i, split="test")
                x, y, mask = x.to(dev), y.to(dev), mask.to(dev)
                logits = model(x)
                test_losses.append(masked_ce(logits, y, mask).item())
                test_accs.append(masked_acc(logits, y, mask))
    result = {
        "model": model_name,
        "task": task,
        "steps": steps,
        "batch": batch,
        "seed": seed,
        "d": d,
        "chunk": chunk,
        "causal_ttt": bool(causal_ttt),
        "params": model.n_params(),
        "final_train_loss": float(sum(losses[-50:]) / len(losses[-50:])),
        "eval_loss": float(sum(eval_losses) / len(eval_losses)),
        "heldout_accuracy": float(sum(accs) / len(accs)),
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
    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = "" if chunk == 16 else f"-c{chunk}"
    if d != 64:
        suffix += f"-d{d}"
    if steps != DEFAULT_STEPS[task]:
        suffix += f"-s{steps}"
    if seed != 0:
        suffix += f"-seed{seed}"
    if task == "charlm" and lm_data in LM_SUFFIX:
        suffix += LM_SUFFIX[lm_data]
    if amp:
        suffix += f"-amp{amp}"
    if causal_ttt:
        suffix += "-causal"
    path = RESULTS / f"torch-{model_name}-{task}{suffix}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="transformer")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lm-data", choices=["tiny", "wikitext2", "wikitext103"],
                    default="wikitext2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--amp", choices=["fp16", "bf16"], default=None,
                    help="experiment only: autocast training forward;"
                         " eval stays full precision; default none")
    ap.add_argument("--causal-ttt", action="store_true",
                    help="TTT read-before-update (the Nov 21 leak fix);"
                         " default off = the old leaky behavior")
    args = ap.parse_args()
    run_gpu(args.model, steps=args.steps, batch=args.batch, lr=args.lr,
            d=args.d, seed=args.seed, lm_data=args.lm_data,
            device=args.device, amp=args.amp, causal_ttt=args.causal_ttt)
