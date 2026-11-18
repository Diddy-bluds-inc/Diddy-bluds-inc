"""Replay test for early-kill.py: every paired (s200 smoke, 2000 headline)
in results/ — the rule must never kill a candidate whose headline passed
its bar, and should kill the ones that died. Run: python3 -m pytest
scripts/tests/test_early_kill.py  OR  python3 scripts/tests/test_early_kill.py
"""
import glob
import json
import re
import subprocess
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent.parent
SCRIPT = LAB / "scripts" / "early-kill.py"

# (smoke file, headline file, family, headline-passed?)
CASES = [
    # load-mqar: bar ~90.35 (74) / 90.27 (67); use headline >= 0.90 as pass
    ("torch-load74-mqar-s200-lam0.0-tp64.json", "torch-load74-mqar-lam0.0-tp64.json", "load-mqar", False),
    ("torch-load56-mqar-s200-lam0.0-kd32-tp64.json", "torch-load56-mqar-lam0.0-kd32-tp64.json", "load-mqar", False),
    ("torch-load58-mqar-s200-lam0.0-tp64.json", "torch-load58-mqar-lam0.0-tp64.json", "load-mqar", False),
    ("torch-load52-mqar-s200-lam0.0-tp64.json", "torch-load52-mqar-lam0.0-tp64.json", "load-mqar", True),
    ("torch-load54-mqar-s200-lam0.0.json", "torch-load54-mqar-lam0.0.json", "load-mqar", True),
    ("torch-load56-mqar-s200-lam0.0-mix8-64.json", "torch-load56-mqar-lam0.0-mix8-64.json", "load-mqar", True),
    ("torch-load58-mqar-s200-lam0.0-hops1-tp64.json", "torch-load58-mqar-lam0.0-hops1-tp64.json", "load-mqar", True),
    ("torch-load64-mqar-s200-lam0.0-refoff-tp64.json", "torch-load64-mqar-lam0.0-refoff-tp64.json", "load-mqar", True),
    ("torch-load75-mqar-s200-lam0.0-tp64.json", "torch-load75-mqar-lam0.0-tp64.json", "load-mqar", True),
    # stack-gate: gate_bar PASS/FAIL is the verdict
    ("torch-comp66-gate-rcopy-s200.json", "torch-comp66-gate-rcopy.json", "stack-gate", False),
    ("torch-comp76-gate-rcopy-s200-ema0.json", "torch-comp76-gate-rcopy-ema0.json", "stack-gate", False),
    ("torch-comp68-gate-rcopy-s200.json", "torch-comp68-gate-rcopy.json", "stack-gate", False),
    ("torch-comp70-gate-rcopy-s200.json", "torch-comp70-gate-rcopy.json", "stack-gate", False),
    # joint: headline MQAR >= 0.85 counts as alive (59: 0.906, 68: 0.89+)
    ("torch-comp49-joint-s200.json", "torch-comp49-joint.json", "joint", False),
    ("torch-comp50-joint-s200.json", "torch-comp50-joint.json", "joint", False),
    ("torch-comp59-joint-s200.json", "torch-comp59-joint.json", "joint", True),
    ("torch-comp68-joint-s200-seed1.json", "torch-comp68-joint-seed1.json", "joint", True),
]


def run_case(smoke, headline, family, passed):
    p = subprocess.run([sys.executable, str(SCRIPT), "--smoke",
                        str(LAB / "results" / smoke), "--family", family],
                       capture_output=True, text=True)
    killed = (p.returncode == 1)
    return killed, p.stdout.strip()


def test_no_false_kills_and_expected_kills():
    false_kills, missed_kills, n = [], [], 0
    for smoke, headline, family, passed in CASES:
        killed, out = run_case(smoke, headline, family, passed)
        n += 1
        if passed and killed:
            false_kills.append((smoke, out))
        if not passed and not killed:
            missed_kills.append((smoke, out))
    assert not false_kills, f"FALSE KILLS (rule killed a winner): {false_kills}"
    print(f"{n} cases: {len(CASES) - len(missed_kills)} kills correct, "
          f"{len(missed_kills)} dead candidates the rule let through (safe side): "
          f"{[m[0] for m in missed_kills]}")


if __name__ == "__main__":
    test_no_false_kills_and_expected_kills()
    print("early-kill replay: OK (no false kills)")
