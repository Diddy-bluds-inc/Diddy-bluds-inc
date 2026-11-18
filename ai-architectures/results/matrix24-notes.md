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
- 76 gate seed 0: 2000 steps, EMA from 600 — running at write-up
  (step 1600/2000 at last check: EMA rcopy 99.5%, pop 2.5%,
  probe 0.438; raw rcopy 99.9%, pop 5.8%, probe 0.319 —
  both pop legs below the 10% bar, EMA probe above the 0.30 bar).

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

## Open threads

- (to fill as runs land)
