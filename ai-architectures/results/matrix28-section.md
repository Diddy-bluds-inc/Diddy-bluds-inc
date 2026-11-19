# Matrix 28 — 88 (scale) — 89 (second seed) — 90 (param-matched 85)

> Matrix 28 designed Nov 19, 2026 on the 85 findings. This section
> covers candidates 88, 89 and 90. Matrix 28 is DESIGNED, NOT RUN:
> candidate 88 is blocked on an open question (Thomas must pick
> Option A WikiText-103 vs Option B WT2 d=192 / 3000-step scale-up
> — see candidates/88-85-scale.md). 89 and 90 are fully designed
> and launch-ready but must not run out of order ahead of the 88
> decision. No results yet.
>
> Design summary: 88 = 85 at scale (open question, see above);
> 89 = 85 joint seed 0 + WT2 seed 1 (bars: 59 falsifier verbatim,
> WT2 val ≤ 3.50 AND ablation ≥ 2×); 90 = 85 shrunk to d=100
> (693,454 params, 100.05% of transformer 693,121 — computed from
> the param count before running, the unique in-bar width; bars:
> WT2 val < 8.847 AND ablation ≥ 2× AND joint guard PASS).
> Spec: scripts/matrix-specs/matrix28.spec (dry-run validated
> with --force-cpu; the estimator overstates comp85_joint ~11.7×
> here — 18.46 s/step max vs the recorded ~1.58 s/step — so joint
> headlines are CPU-decidable with --force-cpu, as in matrix27).
