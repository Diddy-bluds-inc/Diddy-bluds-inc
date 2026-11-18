# Matrix 24 — notes (76 → 75 → 74)

Owner: Cosmo (matrix-24 runner). Claimed by the coordinator in
comms/tasks.md (commit b3e6ae4); runner started 2026-11-17 ~21:15
EST. All local CPU, seed 0 (+ seed 1 where the falsifier demands
it), AdamW lr 2e-3, one training at a time, smokes first. Order
76 → 75 → 74, per the brief. 77/78 PARKED for post-reset — not
run. Matrix 23 (72/73) is Cosmortis's claim — not touched.
53/60/61/62/65/67/70/71 not touched. results/final-report.md and
notes.md not edited (coordinator merges).

Pacing: super-overdrive was CANCELLED ~21:07 EST (Thomas) — back
to normal pace, no rush, no overlap. Target ~95% weekly by Wed
Nov 18 4 PM EST, stop heavy work 6:40 PM, reset 6:48 PM. No new
large training batches after Wed 10 AM. The 1B permission still
stands but does not change this matrix's work.

## Build verification

- `train_comp76.py`: `train_comp68.py`'s gate verbatim + EMA
  accumulator (decay 0.999, from step 600; `--ema-start` for the
  ablation). Per-200-step raw-vs-EMA snapshots (rcopy, pop,
  depth, entropy, gold split, probe act loss on a fixed probe
  batch, seed 777001 — same definition as 70's probe). Final
  eval on EMA weights (primary) + raw weights (comparison).
  EMA checkpoint saved only on a gate pass
  (`checkpoints/comp76-gate[-seedN]-ema.pt`, local only).
- 76 smoke (200 steps, EMA from step 0): PASS — rcopy EMA 6.7%
  (> 6.25% floor), `ema_dist_to_raw_final` 8.66 (> 0, accumulator
  alive). Note: at 200 steps the EMA (decay 0.999 from step 0)
  lags the raw weights badly (rcopy 6.7% vs 79.7%) — expected,
  the average is dominated by early random weights; the smoke
  only checks the accumulator is alive.
- `load75.py` / `train_load75.py`: `load58.TwoHopReadLayer`
  (hop 1) + hard top-1 read with straight-through estimator
  (`value_hard + (value_soft - value_soft.detach())`), `--read
  {hard,soft}` on the identical code path. `hop_proj` kept
  (unused at hops=1) so the seed-0 init is bit-identical to the
  58 hops=1 control (verified: `key_proj`/`value_proj` weights
  equal at the same seed). Hard-agreement diagnostic = fraction
  of positions where the soft top weight is already > 0.5.
- `load74.py` / `train_load74.py`: same base + per-store key
  whitening before scoring (eps=1e-2 fixed), `--whiten
  {on,off}`. Whiten-off logits verified bit-equal to the 58
  hops=1 model at the same seed. Newton-Schulz (5 iters) was
  tried first and REJECTED: it does not converge at this
  condition number (`||W A W - I||_max` 0.55 on a
  well-conditioned test matrix). The implementation uses the
  spec's Cholesky alternative (`A = L L^T`, `W = L^-T`),
  exact (`||W^T A W - I||_max` 3e-06). Note the orientation
  matters: `W^T A W = I`, not `W A W` (first ident check was
  written the wrong way round and fixed). Gradient flows
  through the whitening (key_proj grad norm 273 on a test
  backward). Condition diagnostics: cond(Sigma) vs
  cond(Sigma+eps I) + shrink factor mean(lambda/(lambda+eps))
  (~1 = ridge negligible, << 1 = ridge dominates) + identity
  error; collected only when `track_cond` is set (eval-time).
  The "whitened condition number" bar is applied to
  cond(Sigma+eps I) vs cond(Sigma); the shrink factor is the
  ridge-domination read. (The whitened covariance `W Sigma W^T`
  is NOT ~I when lambda_min << eps — that is expected, not a
  failure: whitening by `(Sigma+eps I)^-1/2` leaves tiny
  directions tiny.)

## Run history

- 76 smoke: 200 steps, seed 0, EMA from 0 — 78.1 s, PASS (above).
- 76 gate seed 0: 2000 steps, EMA from 600 — 683.4 s, FAIL
  (EMA rcopy 99.50%, pop 4.28%, depth 24.96, probe 0.877, gold
  pop 18.2%; raw rcopy 100.0%, pop 6.16%, probe 0.668, gold pop
  26.1%). No checkpoint saved.
- 76 gate seed 1: 2000 steps, EMA from 600 — 690.8 s, FAIL and
  the EMA breaks the passing seed (EMA rcopy 71.82%, pop 0.52%,
  depth 28.57, gold pop 1.13%, probe 1.098; raw reproduces 68's
  seed-1 gate exactly: 99.41% / 21.9% / 3.86 / 0.282).
- 76 EMA-start ablation (seed 0, EMA from 0): 2000 steps —
  702.1 s, FAIL (EMA rcopy 98.48%, pop 0.51%, depth 29.32, gold
  pop 1.0%, probe 0.818; raw pop 6.67%, probe 0.607).
  **76 verdict: KILLED.** No joint (spec gates it on the seed-0
  gate passing). Result section filled in
  candidates/76-swa-ema-stack-gate.md; files synced (e7930c9).
- 75 hard smoke v1 (200 steps, tp64): 249.3 s, smoke_pass False
  — MQAR 78.20%, hit8 85.21% (bar ≥90), hit64 62.19%, hit128
  52.91%, margin128 +0.046, hard-agreement8 49.4% (bar ≥80).
- 75 soft smoke (200 steps, tp64, same code path): 236.4 s,
  smoke_pass True — MQAR 84.36%, hit8 94.55%, hit64 74.32%,
  hit128 61.27%, margin128 +0.105, agreement8 43.0%. The soft
  run reproduces 58's hops=1 smoke (84.4% / 94.6% / 74.3% /
  61.3%) nearly exactly — the code path is verified.
- 75 hard smoke v2 (200 steps, tp64, detached ST): 242.5 s,
  smoke_pass False — MQAR 80.86%, hit8 82.38%, hit64 59.43%,
  hit128 50.56%, margin128 -0.067, agreement8 54.1%.
- 75 hard headline (2000 steps, tp64; `torch-load75-mqar-
  lam0.0-tp64.json`, 2459.1 s): MQAR **94.20%** (bar ≥90.35 —
  PASS, beats 52a's 90.35% and the 58 control's 90.9%), sweep
  **58.13%** at 64 (bar ≥61.5 — FAIL), **35.00%** at 128 (bar
  ≥42.1 — FAIL), hit 81.8 / 58.9 / **50.4%** at 8/64/128,
  margin128 **-0.100** (negative — the true key loses to the best
  distractor on average at 128 pairs), gap128 **15.45 pts**
  (bar ≤23.4 — PASS), agreement 30.9 / 19.9 / 13.9%. The gap
  narrowed, but by hit FALLING (50.4% vs the control's 62.7%),
  not by accuracy rising (35.0% vs the control's 34.3%). The
  hard read helps where the argmax is usually right (8 pairs:
  94.2%, the best 8-pair number in the read line) and hurts
  where it is often wrong (64/128 pairs) — the "argmax wrong
  more often than the mean is uninformative" failure mode, with
  the straight-through gradient damaging key training on top.
  Soft control headline running at write-up; the falsifier's
  hit comparison needs it, but the headline legs already fail
  and hit is 12+ pts below the control constant either way.

## What broke

- A `grep -E "^(step|{)"` on the first 76 gate launch errored
  (`Unmatched (`) and the pipe SIGPIPE-killed the training
  process — reran with output to
  `logs/matrix24-76-gate-seed0.log` instead. No result lost
  (the run had not started training).
- `git push` of the tasks.md update was rejected (remote had
  moved — Cosmortis's matrix-23 start); pulled with rebase and
  pushed (ab6a53c).
- Newton-Schulz whitening did not converge (see above) —
  replaced with exact Cholesky inverse-sqrt before any
  headline ran.
- Docstring edit orphaned the old docstring body in
  train_load74.py / train_load75.py (SyntaxError on first 75
  smoke launch) — removed the orphaned block, both files parse
  clean now. No training time lost (the failure was instant).
- 75 soft-smoke result file: the `--read soft` suffix lands
  BEFORE `-tp64` in the filename
  (`torch-load75-mqar-s200-lam0.0-soft-tp64.json`) — the first
  read-back guessed the wrong name. Filename logic itself is
  fine, note the order when reading results back.

## 75 smoke analysis (why the headline runs anyway)

The hard smoke fails two legs, but they fail differently:

- The hard-agreement bar (≥80% at 8 pairs) is miscalibrated at
  smoke scale: the SOFT smoke's agreement is 43.0% — the soft
  weights are not one-hot at 200 steps, so the bar's premise
  ("at low load the soft mean is nearly one-hot") is false at
  this scale for EITHER mode. The leg cannot distinguish a
  broken selection from untrained weights at 200 steps.
- The hit legs are a real mechanism signal, not a miscalibrated
  bar: hit8 85.2% / hit64 62.2% / hit128 52.9% (hard v1) vs
  94.6% / 74.3% / 61.3% (soft, same code path, same seed) —
  the straight-through gradient damages key training by 8–12
  pts at every load, the exact failure the spec's hit
  diagnostic was written against. The build itself is verified
  (finite loss, trains, selection operates, soft control
  reproduces 58's smoke): there is no build bug to fix, so
  "stop and fix" has no fix to apply. The spec's kill
  conditions are headline conditions (hit within ±2 pts of the
  control at 128 pairs, at 2000 steps), so the hard headline
  runs and the falsifier decides. If the headline hit also
  falls > 2 pts, 75 is KILLED as a mechanism with headline
  evidence.
- ST estimator fix applied before the headline: the first build
  implemented the spec's formula literally
  (`value_hard + (value_soft - value_soft.detach())`), which
  leaks an extra full-strength gradient into the selected value
  through the non-detached hard path. The spec's own gloss is
  "forward hard, backward soft", so `value_hard` is now
  detached (backward soft-only, the standard ST estimator).
  Smoke v2 confirms the build still trains (MQAR 80.86%) and
  the hit damage persists (hit8 82.4%, hit128 50.6%) — the key
  gradient is identical either way, so the damage is inherent
  to the ST setup, not the leak. The headline uses the detached
  version.

## Open threads

- (to fill as runs land)
