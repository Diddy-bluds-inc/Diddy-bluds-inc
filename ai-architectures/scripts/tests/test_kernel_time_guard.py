"""Tests for prototypes/torch_lab/kernel_time_guard.py.

The guard: total projected kernel time (setup + smoke + headline +
write-out) must fit under Kaggle's 12h cap minus a 20-min margin
(limit 42,000s) — Thomas's call, Nov 20, 2026. A strict 30-min
margin (41,400s) cannot hold at 97's measured speed, so 20 min is
the operative margin. Overheads are 97 v1's measured values (setup
23s, smoke 108s, write-out allowance 60s).

Run: python3 scripts/tests/test_kernel_time_guard.py
     (or: python3 -m pytest scripts/tests/test_kernel_time_guard.py)
"""
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(LAB / "prototypes" / "torch_lab"))

from kernel_time_guard import (  # noqa: E402
    KAGGLE_CAP_S, MARGIN_S, check, project_total_time,
)

SETUP, SMOKE, WRITEOUT = 23, 108, 60


def test_formula_and_measured_cases():
    # Sanity: 94's measured speed (2.459 s/step) at 12,000 steps is
    # the case the run was sized for — must pass with room to spare.
    r = check(2.459, 12000, SETUP, SMOKE, WRITEOUT)
    assert r["total_s"] == 23 + 108 + 2.459 * 12000 + 60
    assert r["ok"], f"94-speed case should pass: {r}"
    assert r["margin_left_s"] > 10000, r  # ~3.7h of margin

    # 3.6 s/step: headline alone is exactly the 12h cap — must FAIL
    # under any margin.
    r36 = check(3.6, 12000, SETUP, SMOKE, WRITEOUT)
    assert r36["headline_s"] == 43200, r36
    assert not r36["ok"], f"3.6 must fail: {r36}"

    # --- The measured conflict (Nov 20, 2026), resolved by Thomas:
    # 20-min margin. At 97's measured 3.47 s/step the total is
    # 41,831s (11h37m), 431s OVER a strict 41,400s limit — the
    # 30-min margin would have blocked v3. The true margin under
    # the 12h cap is only ~23 min, not 30, since the headline alone
    # (41,640s) leaves only 26 min under the cap with zero
    # overhead. The default margin is now 1200s (20 min), so 3.47
    # PASSES by default; the strict 30-min case is kept below as
    # documentation of what Thomas decided against. ---
    r347 = check(3.47, 12000, SETUP, SMOKE, WRITEOUT)
    assert abs(r347["total_s"] - 41831) < 1, r347
    assert abs(r347["margin_left_s"] - 1369) < 1, r347
    assert r347["ok"], f"3.47 must pass at the 20-min margin: {r347}"
    assert r347["limit_s"] == 42000, r347
    r347_30 = check(3.47, 12000, SETUP, SMOKE, WRITEOUT, margin_s=1800)
    assert not r347_30["ok"], (
        "3.47 FAILS a strict 30-min-margin guard (total 41,831s > "
        "limit 41,400s) — Thomas chose 20 min instead, Nov 20, 2026"
    )

    print("kernel_time_guard:")
    print(f"  2.459 s/step (94 speed): total {r['total_s']:.0f}s "
          f"PASS, margin {r['margin_left_s'] / 60:.0f} min")
    print(f"  3.47 s/step (97 v2): total {r347['total_s']:.0f}s, "
          f"20-min margin: PASS (limit 42,000s); strict 30-min "
          f"margin would FAIL (short by "
          f"{r347['total_s'] - 41400:.0f}s)")
    print(f"  3.6 s/step: total {r36['total_s']:.0f}s FAIL "
          f"(headline alone = 12h cap)")
    print("  Margin: 20 min (Thomas, Nov 20, 2026).")


if __name__ == "__main__":
    test_formula_and_measured_cases()
    print("test_kernel_time_guard: OK")
