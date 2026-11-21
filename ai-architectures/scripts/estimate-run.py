#!/usr/bin/env python3
"""Estimate CPU wall time for a planned trainer command.

Uses the recorded history in results/*.json (each carries "seconds" and
"steps"): median seconds/step per model, falling back to the global
median when a model has no history. Prints a one-line verdict:

    <model> <steps> steps x <s/step> s/step = ~<minutes> min  ROUTE:CPU|GPU

ROUTE:GPU when the estimate exceeds 90 minutes (the longest CPU headline
on record is ~82 min: load67/load74 at 2000 steps, 2.45 s/step). GPU
routing is a decision, not magic: the trainer still needs a GPU port
(see kaggle/build_comp68_gpu.py pattern) and a kernel push via
kaggle/push-kernel.sh. Smokes (<=200 steps) are always CPU.

Usage:
    estimate-run.py <trainer-command...>
    e.g. estimate-run.py train_load74.py --task mqar --steps 2000 --lam 0.0
"""
import glob
import json
import statistics
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
RESULTS = LAB / "results"
GPU_THRESHOLD_MIN = 90


LONG_RUN_STEPS = 200  # runs of <=200 steps are smokes (see module docstring)


def history():
    """Per (model, task) rates, per-model medians, global median.

    Same-(model, task) uses the MAX recorded rate (conservative: a
    headline must not be estimated from faster smokes/other tasks —
    load74 mqar runs 2.45 s/step but its copy/smoke siblings pull the
    plain model median down to 1.11).

    The MAX is taken over headline runs only (steps > 200). Short runs
    carry startup overhead — a 5-step charlm probe records 22.88 s/step
    while the same model's 2000-step joints run 1.5-2.2 — and used to
    inflate the per-model MAX so a 2000-step joint estimated at 763 min
    (ROUTE:GPU) against a real ~64-73 min (CPU). A key with no headline
    runs falls back to its unfiltered max, so smoke-only models still
    get a (conservative) estimate."""
    per_mt = {}
    per_model = {}
    per_mt_long = {}
    per_model_long = {}
    all_rates = []
    for f in glob.glob(str(RESULTS / "*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        s, st = d.get("seconds"), d.get("steps")
        if not s or not st:
            continue
        rate = s / st
        all_rates.append(rate)
        # Keys: the JSON "model" field AND the filename token
        # (torch-<model>-...). They differ when a trainer's --prefix
        # default is wrong: load67's JSONs record model="load64" but
        # live in torch-load67-*.json; comp68_joint records "comp68".
        # Indexing under both keeps estimates working either way.
        stem = Path(f).stem  # torch-<tok>-...
        tok = stem.split("-")[1] if stem.startswith("torch-") else None
        keys = {str(d.get("model", "?"))}
        if tok:
            keys.add(tok)
        task = str(d.get("task", "?"))
        for k in keys:
            per_model.setdefault(k, []).append(rate)
            per_mt.setdefault((k, task), []).append(rate)
            if st > LONG_RUN_STEPS:
                per_model_long.setdefault(k, []).append(rate)
                per_mt_long.setdefault((k, task), []).append(rate)
    med = {m: statistics.median(v) for m, v in per_model.items()}
    mx = {m: max(per_model_long.get(m, v)) for m, v in per_model.items()}
    mt_max = {k: max(per_mt_long.get(k, v)) for k, v in per_mt.items()}
    glob_med = statistics.median(all_rates) if all_rates else 1.7
    return mt_max, med, mx, glob_med


def parse(argv):
    # argv[0] may be the python interpreter (run-matrix.sh passes the
    # full command, python first). The trainer is the first .py arg.
    trainer = None
    for a in argv:
        if a.endswith(".py"):
            trainer = Path(a).name
            break
    if trainer is None:
        trainer = Path(argv[0]).name if argv else "?"
    steps, prefix, model, task = 2000, None, None, None
    i = 1
    while i < len(argv):
        a = argv[i]
        if a == "--steps" and i + 1 < len(argv):
            try:
                steps = int(argv[i + 1])
            except ValueError:
                pass
            i += 2
        elif a == "--prefix" and i + 1 < len(argv):
            prefix = argv[i + 1]
            i += 2
        elif a == "--model" and i + 1 < len(argv):
            model = argv[i + 1]
            i += 2
        elif a == "--task" and i + 1 < len(argv):
            task = argv[i + 1]
            i += 2
        else:
            i += 1
    # JSON "model" field is the --prefix for load/comp trainers,
    # the --model for train.py.
    key = prefix or model or trainer.replace("train_", "").replace(".py", "")
    return key, task, steps


def main(argv):
    if not argv:
        print("usage: estimate-run.py <trainer-command...>", file=sys.stderr)
        return 2
    mt_max, med, mx, glob_med = history()
    key, task, steps = parse(argv)
    # Key fallbacks: exact, then the base name before the first "_"
    # (train_comp68_joint.py's JSONs record model "comp68").
    candidates = [key]
    if "_" in key:
        candidates.append(key.split("_")[0])
    rate, source = None, None
    if task:
        for c in candidates:
            if (c, task) in mt_max:
                rate, source = mt_max[(c, task)], f"{c}/{task}-max"
                break
    if rate is None and "joint" in key:
        # Joint trainers take no --task, but their history is recorded
        # under task "joint:mqar,rcopy,parity" — use that MAX, not the
        # per-model MAX (which mixes in other tasks' probes, e.g. a
        # 5-step charlm probe at 22.88 s/step for comp85).
        for c in candidates:
            joint_rates = [v for (m, t), v in mt_max.items()
                           if m == c and t.startswith("joint")]
            if joint_rates:
                rate, source = max(joint_rates), f"{c}/joint-max"
                break
    if rate is None:
        # No task known: per-model MAX, not median — medians mix fast
        # gate smokes in and understate headlines (comp70_joint:
        # median 0.35 vs headline 1.52).
        for c in candidates:
            if c in mx:
                rate, source = mx[c], f"{c}-max"
                break
    if rate is None:
        rate, source = glob_med, "global-median"
    minutes = steps * rate / 60
    route = "GPU" if minutes > GPU_THRESHOLD_MIN and steps > 200 else "CPU"
    print(f"{key} {steps} steps x {rate:.2f} s/step ({source}) "
          f"= ~{minutes:.0f} min  ROUTE:{route}")
    return 0 if route == "CPU" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
