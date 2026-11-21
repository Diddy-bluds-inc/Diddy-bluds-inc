"""Shared smoke guard for Kaggle kernels: total projected kernel time.

Replaces the old fixed headline-only guard (e.g. "projected 12,000-step
time < 11h"). That guard tripped candidate 97 twice — 3.32 s/step on v1
and 3.47 s/step on v2 — because it left no room for speed variance or
for the setup/smoke/write-out time around the headline run.

Formula (approved Nov 20, 2026):

    total_s    = setup_s + smoke_s + headline_s + writeout_s
    headline_s = s_per_step * steps
    PASS iff total_s <= KAGGLE_CAP_S - MARGIN_S   (43200 - 1200 = 42000)

Kaggle kills any kernel at a 12h hard cap (43200s), and the charlm
trainer has no checkpoint/resume, so a kill mid-run loses the whole
run. The 20-min margin is the safety buffer under that cap —
Thomas's call, Nov 20, 2026 (see the note below: a 30-min margin
cannot hold at 97's measured speed, so 20 min is the operative one).

Measured overheads (97 v1 kernel log, Nov 20, 2026):
  setup_s   ~23s   (kernel start -> smoke header; includes dataset copy)
  smoke_s   ~108s  (30-step smoke)
  writeout_s ~60s   (DONE print + kernel teardown; allowance, not measured)

How a kernel script uses it (after the dataset version that carries
this file — it rides in the dataset bundle via prototypes/torch_lab/,
see kaggle/sync-dataset.sh; kernels only see it once a new dataset
version is pushed):

    from kernel_time_guard import assert_kernel_time
    ...
    assert_kernel_time(s_per_step, steps=12000,
                       setup_s=23, smoke_s=r["seconds"])

NOTE — measured conflict, resolved Nov 20, 2026 by Thomas (20-min
margin): at 97's measured 3.47 s/step, total is 41,831s (11h37m),
which is 431s OVER a 30-min-margin limit of 41,400s — the strict
30-min margin would have blocked v3, the run Thomas approved with
the guard raised to 11h40m (42,000s limit, i.e. a 20-min margin).
At 3.47 s/step the true margin under the 12h cap is only ~23 min,
not 30. So the two requirements (30-min margin AND "3.47 must pass")
cannot both hold: 3.47 * 12000 = 41,640s of headline alone already
leaves only 26 min under the cap with zero overhead. Thomas picked
20 min, so MARGIN_S = 1200 and the limit is 42,000s — 3.47 passes,
3.6 still fails. See test_kernel_time_guard.py for the numbers on
both margins.
"""

KAGGLE_CAP_S = 43200       # 12h — Kaggle kills the kernel, hard stop
MARGIN_S = 1200            # 20 min safety buffer under the cap (Thomas, Nov 20, 2026)
WRITEOUT_S = 60            # allowance for DONE print + teardown

# Overheads measured from 97 v1's kernel log (Nov 20, 2026).
SETUP_S = 23               # kernel start -> smoke header
SMOKE_S = 108              # 30-step smoke run


def project_total_time(s_per_step, steps, setup_s=SETUP_S,
                       smoke_s=SMOKE_S, writeout_s=WRITEOUT_S):
    """Total projected kernel time in seconds (setup + smoke + headline
    + write-out). Pure arithmetic — no torch, no Kaggle calls."""
    return setup_s + smoke_s + s_per_step * steps + writeout_s


def check(s_per_step, steps, setup_s=SETUP_S, smoke_s=SMOKE_S,
          writeout_s=WRITEOUT_S, margin_s=MARGIN_S, cap_s=KAGGLE_CAP_S):
    """Check the guard. Returns a dict with the numbers and `ok`.

    ok is True iff total_s <= cap_s - margin_s. `margin_left_s` is the
    true margin under the hard cap (cap_s - total_s), which is what a
    human should read — a run can pass the guard and still have a
    thinner margin than the nominal one if the margin parameter is
    relaxed.
    """
    total = project_total_time(s_per_step, steps, setup_s, smoke_s,
                               writeout_s)
    limit = cap_s - margin_s
    return {
        "s_per_step": s_per_step,
        "steps": steps,
        "headline_s": s_per_step * steps,
        "total_s": total,
        "limit_s": limit,
        "margin_left_s": cap_s - total,
        "ok": total <= limit,
    }


def assert_kernel_time(s_per_step, steps, setup_s=SETUP_S,
                       smoke_s=SMOKE_S, writeout_s=WRITEOUT_S,
                       margin_s=MARGIN_S, cap_s=KAGGLE_CAP_S):
    """The guard itself: raises AssertionError (kernel stops, headline
    never burns) when the total projected time breaks the limit.
    Returns the check dict on pass, for the SMOKE OK print."""
    r = check(s_per_step, steps, setup_s, smoke_s, writeout_s,
              margin_s, cap_s)
    assert r["ok"], (
        f"smoke projects total kernel time {r['total_s']:.0f}s "
        f"({r['total_s'] / 3600:.2f}h) > limit {r['limit_s']:.0f}s "
        f"(cap {cap_s}s - margin {margin_s}s) — stop, do not burn "
        f"the headline"
    )
    return r
