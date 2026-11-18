#!/usr/bin/env python3
"""One-line verdict printer for result JSONs. Read-only.

The hub watch and the coordinator kept re-reading result JSONs with ad-hoc
python -c one-liners to answer 'what did this run do?'. This prints the
headline numbers and any gate/falsifier verdict in one line per file.

Usage: summarize-results.py results/torch-comp70-gate-rcopy.json [more ...]
"""
import json
import sys
from pathlib import Path


def pick(d, *keys):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def fmt_pct(v):
    if v is None:
        return "-"
    try:
        return f"{float(v) * 100:.1f}%"
    except (TypeError, ValueError):
        return str(v)


def summarize(path):
    try:
        d = json.loads(Path(path).read_text())
    except Exception as e:  # noqa: BLE001 - report and move on
        return f"{path}: UNREADABLE ({e})"
    model = d.get("model") or d.get("candidate") or Path(path).stem
    bits = [f"{model}"]
    acc = d.get("heldout_accuracy")
    if isinstance(acc, dict):
        for k in ("mqar", "rcopy", "parity"):
            if k in acc:
                bits.append(f"{k} {fmt_pct(acc[k])}")
    elif acc is not None:
        bits.append(f"acc {fmt_pct(acc)}")
    for label, keys in (
        ("mqar", ("mqar", "heldout_accuracy_mqar")),
        ("rcopy", ("heldout_accuracy_rcopy",)),
        ("ppl", ("ppl", "perplexity", "eval_ppl")),
    ):
        v = pick(d, *keys)
        if v is not None and label not in " ".join(bits):
            bits.append(f"{label} {v if label == 'ppl' else fmt_pct(v)}")
    sweep = d.get("mqar_pair_sweep")
    if isinstance(sweep, dict):
        bits.append("sweep64 " + fmt_pct(sweep.get("64")))
    verdict = pick(d, "gate_bar", "falsifier_64_headline", "verdict")
    if verdict:
        bits.append(f"verdict {verdict}")
    if d.get("resumed_from") is not None:
        bits.append(f"resumed_from {d['resumed_from']}")
    bits.append(f"seed {d.get('seed', '?')} steps {d.get('steps', '?')}")
    return " | ".join(bits)


def main():
    files = sys.argv[1:]
    if not files:
        print(__doc__.split("Usage:")[0].strip())
        print("Usage: summarize-results.py <result.json> [more ...]")
        return 2
    for f in files:
        print(summarize(f))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
