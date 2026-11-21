#!/usr/bin/env python3
"""Build results/status-cache.md — a compact verified-facts cache for the
architecture run, regenerated from results/*.json (never hand-edited).

Why: the worker (and future sessions) re-read notes.md (195KB, ~49k tok)
and final-report.md (249KB, ~62k tok) to answer "what's the current state?".
This cache answers that in ~3KB (~750 tok): current leaders, recent
results, and counts, all computed from the JSON record so it cannot drift
from the results. Rebuild after any matrix lands:
    python3 scripts/build-status-cache.py
and read this file FIRST; only open notes.md / final-report.md / full
JSONs when the cache doesn't answer the question.
"""
import glob
import json
import os
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
RES = LAB / "results"


def load():
    out = []
    for f in glob.glob(str(RES / "*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        d["_file"] = os.path.basename(f)
        d["_mtime"] = os.path.getmtime(f)
        out.append(d)
    return out


def acc(d):
    a = d.get("heldout_accuracy")
    if isinstance(a, dict):
        return a.get("mqar")
    return a


def main():
    rows = load()
    mqar = [d for d in rows if d.get("task") == "mqar" and d.get("steps") in (2000, 6000)]
    mqar = [d for d in mqar if isinstance(acc(d), (int, float))]
    mqar.sort(key=lambda d: acc(d), reverse=True)
    parity = [d for d in rows if d.get("task") == "parity"
              and isinstance(d.get("heldout_accuracy"), (int, float))
              and d["heldout_accuracy"] >= 0.999]
    recent = sorted(rows, key=lambda d: d["_mtime"], reverse=True)[:8]
    gates = [d for d in rows if d.get("gate_bar")]
    passes = sum(1 for d in gates if d["gate_bar"] == "PASS")
    lines = []
    lines.append("# Status cache — regenerated from results/*.json")
    lines.append(f"({len(rows)} result files. Do not hand-edit: "
                 f"run `python3 scripts/build-status-cache.py`.)")
    lines.append("")
    lines.append("## Recall leaders (MQAR headline, 2000/6000 steps)")
    for d in mqar[:5]:
        lines.append(f"- {d['_file']}: MQAR {acc(d):.3f} "
                     f"(steps {d.get('steps')}, d={d.get('d')}, "
                     f"train_pairs={d.get('train_pairs')})")
    lines.append("  (compare only within the same train_pairs: 8-pair "
                 "headlines run easier than 64-pair ones.)")
    lines.append("")
    lines.append("## Parity solves (100%)")
    seen = set()
    for d in sorted(parity, key=lambda d: d["_mtime"], reverse=True):
        key = (d.get("model"), d.get("d"))
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"- {d['_file']}: {d.get('model')} d={d.get('d')}")
        if len(seen) >= 5:
            break
    lines.append("")
    lines.append(f"## Gates: {passes} PASS / {len(gates) - passes} FAIL "
                 f"of {len(gates)} gate files")
    lines.append("")
    lines.append("## Most recent results")
    for d in recent:
        a = acc(d)
        a = f"{a:.3f}" if isinstance(a, (int, float)) else str(a)
        lines.append(f"- {d['_file']}: {d.get('task')} "
                     f"steps={d.get('steps')} acc={a}")
    # Write only when the content actually changed (track2, Nov 20):
    # the tick rebuilds this 48x/day; an unconditional rewrite bumps
    # the mtime every time, which makes the repo sync re-copy it (and
    # re-list it as changed) for zero new information. Same bytes on
    # disk, no mtime churn, no pointless rsync.
    new_text = "\n".join(lines) + "\n"
    cache_path = RES / "status-cache.md"
    if cache_path.exists() and cache_path.read_text() == new_text:
        print(f"status-cache.md unchanged ({len(lines)} lines, "
              f"{len(rows)} files indexed)")
        return
    cache_path.write_text(new_text)
    print(f"wrote results/status-cache.md ({len(lines)} lines, "
          f"{len(rows)} files indexed)")
    return


if __name__ == "__main__":
    main()
