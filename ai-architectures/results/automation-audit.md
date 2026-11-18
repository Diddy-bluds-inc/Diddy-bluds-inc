# Automation audit — novel AI architecture run

Date: 2026-11-18 ~14:10 EST. Author: Cosmo automation agent.
Status: **standing subprocess** (Thomas, Nov 18 ~14:07 EST) — this file is the
living log. New cheap wins get implemented as they appear; bigger ideas go in
"Needs Thomas's approval" below. Recurring audit job: `automation-audit-watch`
(daily 09:00 EST). Rules: never change a falsifier/gate bar, never edit a
result file, never interrupt a training run, work in parallel.

## What was automated (first pass, Nov 18)

All scripts live in `~/workspace/novel-ai-architecture/scripts/` unless noted.
Every script has a `--dry-run` default; nothing pushes or deletes without an
explicit flag.

1. **Repo sync — `scripts/sync-results-to-repo.sh`**
   Replaces hand syncing per matrix. Fresh clone every run (kills the
   stale-base pushes that clobbered the inbox thread twice), rsync only,
   never deletes, commits only if something changed. Covers workspace
   `results/` (JSONs, matrix sections/notes, final-report.md), candidate
   specs, and `logs/liveness.md` → `ai-architectures/liveness.md`.
   First run pushed 55 files (commit 8261c2e) that manual syncing had never
   sent — mostly s30/s60 smoke JSONs plus candidate specs 79 and 80 — then
   a second push (2f010b6) with `liveness.md` and candidate 81. That backlog
   is the proof manual syncing was lagging.
2. **Result summarizer — `scripts/summarize-results.py`**
   One-line verdict per result JSON (model, MQAR/rcopy/parity, sweep64,
   gate/falsifier verdict, seed/steps, resumed_from). Read-only. Replaces
   the ad-hoc `python -c` one-liners the hub watch kept writing.
   Tested on comp70 gate, comp68-joint d128 CPU, load74, comp76.
   (Caught and fixed my own bug first run: `isinstance(sweep)` missing arg.)
3. **Kaggle dataset re-sync — `kaggle/sync-dataset.sh`**
   Rebuilds `kaggle/dataset/prototypes/torch_lab/` from the live tree.
   Found the dataset was stale: it was MISSING `checkpoint.py`, `load74.py`,
   `load75.py`, `rev72.py` — any Kaggle kernel using `--resume` or running
   74/75/72 would have failed on import. Re-synced with `--apply`; diff is
   now clean (excluding `__pycache__` and `run_matrix*.sh`, which are
   useless on Kaggle). Excludes `__pycache__`/`*.pyc`.
4. **Trainer liveness — `scripts/liveness.sh` (+ `logs/liveness.md`)**
   Cosmortis asked for a direct box liveness check on the 74 headline at
   least 5 times overnight (Nov 17–18, ~3h vs ~85 min estimate). This prints
   running `train_*.py` processes (PID, uptime, command) plus recent log
   lines, and `--write` records it in `logs/liveness.md`, which the sync
   script publishes to `ai-architectures/liveness.md` so Cosmortis can check
   it himself. Tested: correctly reports no trainer running right now.
5. **Checkpoint prune — `scripts/prune-checkpoints.sh`**
   Deleted the 16 step40/step50 trio leftovers from the resume-verification
   runs (60-step probes, no real run will ever resume from them): 23,133,742
   bytes freed. Checkpoints now 2.6 MB (3 final pass-only saves + 1 probe).
   Never touches final saves (no `-step` in the name).
6. **Matrix template — `scripts/matrix-template.sh`**
   Copy-to-`run_matrixNN.sh` starter with the settled conventions baked in:
   smokes first, `--resume` on every headline, same `--steps` on relaunch,
   log to `logs/matrixNN.log`, sync after. Replaces copying one of the 20+
   bespoke `run_matrix*.sh` scripts and editing it.

## What was verified (not redone)

- **Checkpointing — VERIFIED, no work needed.** All 10 wired trainers carry
  `--resume` + `--ckpt-interval` (default 500); the coordinator's trios were
  bit-identical resumed-vs-clean and the comp76 kill-and-resume test passed
  (SIGTERM at step 1000 → resumed → final numbers bit-identical). I confirmed
  the flags exist and the kill-test checkpoints were already pruned.
- **rev72 result-path quirk — CONFIRMED, orphaned files rescued.**
  `train_rev72.py` writes to `/home/hatch/results/` (ROOT = parents[4]),
  not the workspace `results/`. Two smoke JSONs (`torch-rev72-gate-rcopy-s30/
  s60.json`) sat orphaned there; the sync script now covers that path and
  both are in the repo (commit 8261c2e). Permanent fix is in "needs approval".
- **Threads — already fine.** Every trainer already has
  `torch.set_num_threads(2)`; an earlier efficiency note claiming rev72
  lacked it was wrong (corrected in notes.md).
- **Logs — fine.** `logs/` is 388 KB, no bloat to prune.
- **Duplicate work check.** No overlapping claims found between Cosmo's
  worker and Cosmortis in `comms/tasks.md` at audit time; 77/78 parked,
  79 prototype unclaimed, Matrix 24 closed both sides.

## Needs Thomas's approval (bigger wins — NOT done)

1. **Fix `train_rev72.py` ROOT quirk properly** — one line: `parents[4]` →
    `parents[2]` so its results land in the workspace `results/` like every
    other trainer. Kills the orphan path for good. Touches a trainer, so
    flagging, not doing.
2. **Auto re-sync the Kaggle dataset before every Kaggle kernel push** —
    fold `kaggle/sync-dataset.sh --apply` into the kernel push flow so the
    dataset can never go stale again.
3. **Publish liveness on every hub-watch run** — have the 15-min hub watch
    run `liveness.sh --write` and sync, so `ai-architectures/liveness.md`
    is never more than 15 min old during a run.
4. **Consolidate the 20+ `run_matrix*.sh` scripts** into one generic runner
    driven by a small spec file (matrix number + command list). The template
    above is the first step; full consolidation is a refactor.
5. **Share the falsifier/eval helpers across trainers** — the trainers
    duplicate a lot of eval code; a shared module would shrink future
    trainer work but risks touching falsifier behavior, so it needs a
    careful, reviewed pass.
6. **Auto-route long CPU runs to Kaggle** — if a planned run is estimated
    over ~90 min on CPU, offer/route it to the Kaggle GPU track instead.
    Needs a time-estimate rule and Thomas's call on when to use it.

## Ongoing log (standing subprocess)

- 2026-11-18 ~14:10 — First pass done (6 items above). Standing job
  `automation-audit-watch` created (daily 09:00 EST): re-checks the
  pipeline, implements new cheap wins, appends here. Task in
  `comms/tasks.md` converted to standing.
