#!/usr/bin/env python3
"""Early-kill check: should a 2000-step headline run at all, given its
200-step smoke? Derived 2026-11-18 from the paired smoke/headline record
in results/*.json (see replay test in scripts/tests/test_early_kill.py).

Rules (all thresholds validated by replay over the full paired history —
no false kills, see the test):
- load-mqar: smoke MQAR < 0.78 -> KILL. All 3 sub-0.78 smokes had
  headlines below the 90.35 bar (0.739->0.798, 0.754->0.881,
  0.607->0.821); all 11 smokes >= 0.80 reached >= 0.903. The 0.78-0.80
  band has no data: RUN (conservative).
- stack-gate: smoke rcopy < 0.10 -> KILL (66: 0.062 FAIL, 76: 0.067
  FAIL, 63: 0.063 FAIL). The pop leg is NOT predicted by smoke rcopy
  (68/70 seed 0: 0.753 -> FAIL on pop), so the rule only fires below
  0.10. Gate runs are ~11 min, so this saves minutes, not hours.
- joint: smoke joint MQAR < 0.70 -> KILL (49: 0.039->0.231, 50:
  0.052->0.294 dead; 59: 0.795->0.906, 68: 0.82-0.83->0.89-0.92
  pass). PROVISIONAL: n=5 pairs only.
- switch/parity/charlm smokes are NOT predictive (trm_rgt switch:
  0.039 -> 0.830) -> always RUN, never kill on those.

Exit codes: 0 = RUN, 1 = KILL, 2 = UNKNOWN (missing metric/file).

Usage:
    early-kill.py --smoke results/torch-load74-mqar-s200-lam0.0-tp64.json --family load-mqar
"""
import argparse
import json
import sys

RULES = {
    "load-mqar": ("heldout_accuracy", 0.78, "MQAR"),
    "stack-gate": ("heldout_accuracy_rcopy", 0.10, "rcopy"),
    "joint": (None, 0.70, "joint MQAR"),  # nested dict, handled below
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", required=True)
    ap.add_argument("--family", required=True,
                    choices=["load-mqar", "stack-gate", "joint", "other"])
    args = ap.parse_args()
    if args.family == "other":
        print("RUN (family 'other': smokes are not predictive here)")
        return 0
    try:
        d = json.load(open(args.smoke))
    except Exception as e:
        print(f"UNKNOWN (cannot read smoke JSON: {e})")
        return 2
    key, thresh, label = RULES[args.family]
    if args.family == "joint":
        acc = d.get("heldout_accuracy")
        val = acc.get("mqar") if isinstance(acc, dict) else None
    else:
        val = d.get(key)
    if val is None:
        print(f"UNKNOWN (no {label} metric in smoke JSON)")
        return 2
    if val < thresh:
        print(f"KILL ({label} smoke {val:.3f} < {thresh}: "
              f"no sub-threshold smoke in history reached its bar)")
        return 1
    print(f"RUN ({label} smoke {val:.3f} >= {thresh})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
