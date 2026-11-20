# Matrix 30 — scale 85 to the max

Design: `scripts/matrix-specs/matrix30.spec`. Candidates:
`candidates/94-85-d1536-wt2.md`, `candidates/95-joint-guard-d512.md`,
`candidates/96-85-d1536-wt103.md`. Claimed in `comms/tasks.md`
Nov 20, 2026 ~10:50 EST (Cosmo). Thomas: "train the best model
as large as possible". Supersedes the old Matrix 30 plan (94 = d=256,
specced at the end of matrix29.spec) — the sizing work puts the
ceiling at d=1536 (~99M params) on the free T4s.

## Candidate 94 — 85 at d=1536 on WT2 (98,595,626 params)
**Verdict: LAUNCHED, running.** Kernel `arch-comp85-wt2-d1536`
(charlesblob), pushed Nov 20 ~15:54 UTC, status RUNNING at push.
30-step smoke first (finite loss + peak mem < 12GB + projected
3000-step time < 4h asserts), then 3000 steps seed 0, Kaggle T4,
TF32 off. Bars: val ppl < 1.810 (88) AND stack ablation >= 2x.
Pushed with --no-dataset (prototypes unchanged since the Matrix 29
dataset version — the candidate-91 failure mode cannot occur).
Result file (when it lands):
`results/torch-comp85-charlm-d1536-s3000-wt2.json`.

## Candidate 95 — joint guard at d=512 (the scale guard)
**Verdict: NOT RUN — launches after 93's joint guard finishes.**
Local CPU, --force-cpu, d=512, 2000 steps, seed 1, 59 falsifier
verbatim. Guards at d=512, not the probe's d=1536: the joint
trainer is CPU-only and a d=1536 guard projects ~38h (d=512
~6-7h). The exact-tests-at-full-scale claim stays open; a GPU
joint guard (new train_comp85_joint_gpu.py) is the logged
follow-up if 94 passes.

## Candidate 96 — 85 at d=1536 on WT-103 (gated)
**Verdict: NOT RUN — gated on 94 PASS + GPU budget remaining.**
Kaggle T4, TF32 off, d=1536, 1500 steps, seed 0. Bars: val ppl <
2.764 (TRM+TTT's WT-103 val, from 92) AND stack ablation >= 2x.

## Matrix 30 status
94 running on Kaggle. 95 queued behind 93's joint guard (Matrix
29's last leg, launched Nov 20 ~10:50 EST on the free CPU). 96
gated. Follow-ups (NOT in this matrix): matched ~99M-param
transformer baseline on WT2 (Matrix 31); GPU joint guard at d=1536.
