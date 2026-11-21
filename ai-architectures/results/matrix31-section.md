# Matrix 31 — the scale-failure inquest (DESIGNED Nov 21, 2026; REVISED same day after the phase-20 survey)

> Matrix 30 closed with 94 FAIL (val 3.93) and 97 FAIL (val 3.51) at
> d=1536 against the 1.810 bar (88's d=192 number). The phase-20
> survey (`survey/landscape-phase20.md`) read the run's own code and
> found the sharpest diagnosis: EVERY mechanism-capacity knob in 85
> is WIDTH-INDEPENDENT — TTT fast weight fixed 32×32, stack
> controller hidden 32, push_dim=16, max_depth=32, chunk=16, at d=64
> and d=1536 alike. The scale curve (2.26 @ d=128 → 1.81 @ d=192 →
> 3.93/3.51 @ d=1536) is a capacity cliff, not undertraining; 97
> killed the steps-alone story (4× steps bought 0.42 ppl; log-slope
> needs ~3000× more steps to reach 1.81). Caveat (survey's own): the
> 1.810 bar is 88's d=192 number and 88 changed size AND steps
> together, so that leg is confounded; 99's probe uses 88's exact
> recipe to keep it clean.
>
> Candidate numbers 98–102 were written by the survey researcher in
> the LOCAL list only — checked against the REPO list Nov 21: NO
> collisions. Claimed here in the researcher's recommended order: 99
> first, 102 second, 101 third, 100 in parallel on Kaggle with the
> matched transformer baseline (B1). 98 ranked last (recall half
> already owned by 65) — later leg, not launched.
>
> Design: `scripts/matrix-specs/matrix31.spec`. Claimed in
> `comms/tasks.md` Nov 21, 2026 (Cosmo). Standing rule (Thomas, Nov
> 20): fire off new matrices without asking first.
>
> REVISION Nov 21 ~11:35 EST (HYPER DRIVE — Thomas: "go into
> fucking hyper drive trying to fix this"). Parallel 3000-step probe
> sweep replaces the single 12k bet: A AdamW lr 1e-3 batch 64 (OURS,
> launching now), B AdamW lr 5.8e-4 batch 128 (offered to Cosmortis),
> C Muon recipe 3000-step (OURS, build underway), D AdamW lr 2e-3
> batch 256 (offered to Cosmortis). All vs 94's 3.93, same steps.
> Winner goes to the 12k long run. QUOTA CORRECTED by live `kaggle
> quota` read: GPU used 1.79h, REMAINING 28.21h, total 30h, refresh
> Nov 28 00:00 UTC — the ~11h figure was the OLD quota week, wrong.
> Budget fits everything: B1 ~1h + 4 probes ~8h + 12k long run
> ~8–9h = ~17–18h; 99 d=1536 (~8h) can follow if hours remain. Max
> 2 concurrent kernels per account. Early-kill NOT available on
> Kaggle (no live logs on running kernels) — the 3000-step length IS
> the cost control.

## Candidate 99 — mechanism-width scaling (FIRST — the decisive test)
**Verdict: BUILD DONE Nov 21 ~11:00 EST — construction-verified, d=128 repro still required before the probe.**
Scales the mechanisms with the model: dk = dv = max(32, d//4),
controller hidden max(32, d//4), push_dim = max(16, d//8), chunk 16,
max_depth 32. At d=192: dk=dv=48, controller 48, push_dim 24. At
d=1536: dk=dv=384, controller 384, push_dim 192 (fast weight 144×).
At d=128 the rule gives the 85 values exactly, so the d=128 run is a
pure build check. Behind a `--scale-mechanisms` flag (flag off = 85
exactly — verified by reproducing 85's d=128 WT2 val 2.26 BEFORE the
probe). Bars: d=192 probe val < 1.810 (88's number, 88's exact
recipe) AND ablation ≥ 2×; d=1536 (only if d=192 passes, 12,000
steps) val < 3.51 AND layer-0 mean depth > 2.0 AND ablation ≥ 2×
(full PASS also needs val < 1.810; [1.81, 3.51) with depth > 2.0 =
WEAKENED PASS). Joint guard at d=128 if either probe passes.
Result files when they land:
`results/torch-comp99-charlm-d192-wt2.json`,
`results/torch-comp99-charlm-d1536-wt2.json`.

## Candidate 102 — hard-token microfitting (SECOND — eval-only, local CPU)
**Verdict: NOT BUILT YET — builds after the 99 flag is verified.**
Frozen 85 d=128, rank-4 adapter on the LM head's input projection,
K=3 SGD steps (lr 0.05) on each chunk's own top-25% hardest tokens,
then score the chunk. No training, no Kaggle. Bars: K=0 reproduces
2.264 (within 0.02) AND K=3 hard val < 2.264 by ≥ 0.05 AND
random-token control flat (±0.02 of K=0) AND adapter norm > 1e-3 AND
hard beats all-token. K=3 ≈ K=0 = KILLED on its own diagnosis (as 77
was). Smoke: 50-chunk subsample, K ∈ {0, 3}. Headline: full WT2 val
eval K=3 hard, then K=0, then K ∈ {1, 5}, then random/all controls —
local CPU, ~1–1.5 h total. Result files when they land:
`results/torch-comp102-*.json`.

## Candidate 101 — lattice streams (THIRD — local CPU gate, Kaggle probe if it passes)
**Verdict: NOT BUILT YET — builds after 102.**
Persistent per-layer horizontal latent (dim 64, `LatticeStream` per
block) conditioning the TTT read, the MLP and the stack controller
(Lattice, Duggal et al. arXiv:2611.21608). Behind a `--lattice` flag
(flag off = 85 exactly — verified by reproducing 2.26 before the
gate). Bars: d=128 gate val < 2.264 AND joint guard 59 falsifier
verbatim AND lattice ablation ≥ 0.05. d=192 probe (only if gate
passes, Kaggle T4, 88's recipe): val < 1.810 = strong PASS. d=128
fails = KILLED, no Kaggle probe; ablation < 0.05 = KILLED on its own
diagnosis (decoration). Smoke: d=128, 200 steps — finite loss, val
< 90, gate means in (0.05, 0.95), layer-0 push > 0. Headline: d=128
gate (1500 steps, local CPU, ~30–40 min) + joint guard. Result files
when they land: `results/torch-comp101-charlm-d128-wt2.json`,
`results/torch-comp101-joint.json`.

## Candidate 100 — Muon recipe at 99M (Kaggle, THOMAS'S PRIORITY — retune first)
**Verdict: BUILD DONE, SPEC CORRECTED Nov 21 ~13:15 EST — re-queued as a 3000-step probe with standard Muon lr 0.02 (see below).**
85 UNCHANGED at d=1536 with Muon on matrix params + AdamW elsewhere,
trunk lr 5.8e-4, mechanism lr 2e-3, batch 128, 12,000 steps, seed 0,
WT2, Kaggle T4. Bars: val < 3.51 (97) AND ablation ≥ 2× AND final
train loss < 1.14 (97's). Full PASS needs val < 1.810; [1.81, 3.51)
with train loss < 1.14 = WEAKENED PASS. Slope diagnostic mandatory
(val at 3000/6000/12000 vs 94's 3.93 and 97's 3.51). MUST be paired
with B1 (same recipe, same steps) or its verdict can only say "the
recipe helped 85". Result file when it lands:
`results/torch-comp100-charlm-d1536-wt2-muon.json`.

CORRECTION Nov 21 ~13:15 EST: the specced Muon lr 5.8e-4 was wrong
— the d=128 optimiser check proved it freezes the trunk (30-step
val ppl 453.0 vs AdamW 12.57). Muon lr is already width-independent,
so the µP factor must not be applied to it. Fixed recipe: Muon lr
0.02 on BOTH Muon groups, AdamW group 2e-3, batch 128. Full fix
passes the check (val 13.91 vs 12.57, +18.1%, within the 20% bar).
The probe now tests standard Muon, not µP-scaled Muon. Kernel
re-queued behind B1 + probe A (both GPU session slots full, both
still QUEUED as of ~13:10 EST); dataset re-versioned with the Muon
trainer. Also fixed the same day: `kaggle/push-kernel.sh` now
verifies a push landed (the Kaggle CLI exits 0 on a refused push —
"Maximum batch GPU session count of 2 reached" — which the queue
had logged as a false PUSHED with a phantom slug).

## B1 — matched ~99M transformer baseline on WT2 (BASELINE leg, not a candidate)
**Verdict: NOT RUN YET — kernel pushed Nov 21, QUEUED on Kaggle.**
Transformer d=1984 = 99,101,953 params (verified by construction),
100.5% of 85's 98,595,626 at d=1536 — inside the ±1% matched-params
discipline. 3000 steps, seed 0, AdamW lr 2e-3, WT2, Kaggle T4 TF32
off. Kernel `arch-transformer-wt2-d1984` (dir
`kaggle/kernel-transformer-wt2-d1984`), pushed with `--no-dataset`.
Decision rule (stated before running): transformer-99M val < 3.51 =
85 loses at matched scale, scale-up dead as a win; val > 3.51 = 85
still wins at matched scale, 96 re-opens. Result file when it lands:
`results/torch-transformer-charlm-d1984-wt2.json`.

## Candidate 95 — joint guard at d=512 (the scale guard)
**Verdict: SMOKE PASSED Nov 21 ~11:10 EST — headline queued after the quick local legs.**
85 joint, d=512, 2000 steps, seed 1, local CPU, 59 falsifier
verbatim. Bars: rcopy ≥ 90% AND MQAR > 46.7% AND parity 100% at
16/32/64 AND sweep ≥ 40% at 64 AND ablations clean. Projected
~6–7h. Log: `logs/comp85-joint-d512-seed1.log`. Headline launches
after the quick local legs (102, 99 repro, 101 gate) so the box is
not contended. If it PASSES, the scale failure is LM-recipe only; if
it FAILS, the failure has an exact-leg component too. Result file
when it lands: `results/torch-comp85-joint-d512-seed1.json`.
Smoke (200 steps, seed 1, 2560.7 s, 10,790,633 params,
`results/torch-comp85-joint-d512-s200-seed1.json`,
`smoke_pass: true`): MQAR 76.7%, rcopy 79.0%, parity 100% at
16/32/64, sweep 37.4% at 64 pairs, layer-0 mean depth 14.28.
These are 200-step numbers, NOT a headline verdict: rcopy and the
sweep sit below their headline bars at 200 steps, as expected this
early (the d=128 smoke at 200 steps was MQAR 82.6%, rcopy 61.4%).
The smoke's own bar was "runs clean and trains" — met.

## Candidate 84 — graph random-walk memory (QUEUED behind 95)
**Verdict: NOT BUILT YET — builds after 95 finishes (one local
training at a time).**
New model `graph_walk.py` + trainer on the `train.py` path, multihop
(2-hop MQAR) harness from matrix 17. Bars (spec, stated before
running): 2-hop MQAR beats the 1-step read baseline on the SAME
2-hop task by ≥ 5 pts AND single-hop MQAR ≥ 86.5% AND edges
non-degenerate AND hop-2 visits non-trivial. 2-hop does not beat
1-step, or single-hop below the bar = KILLED. Seed 1 only if seed 0
passes. See `candidates/84-graph-random-walk-memory.md`. Result
files when they land: `results/torch-grwm-{mqar,mqar2hop}.json`.

## Candidate 98 — origin-anchored fast weight (LATER leg, ranked last)
**Verdict: NOT BUILT YET.**
Second TTT fast weight trained only on the first chunk, read at every
position, so early context keeps fine resolution. Ranked last — the
recall half is already owned by 65. See
`candidates/98-origin-anchored-fastweight.md`.

## Candidate 96 — 85 at d=1536 on WT-103 (still BLOCKED)
Stays blocked unless B1 re-opens the scale-up (transformer-99M val
> 3.51). No new candidate numbers are taken in this matrix beyond
98–102 (survey researcher's, collision-checked against the repo list
Nov 21 — no collisions).

## Matrix 31 status
B1 kernel QUEUED. 95 smoke PASSED Nov 21 ~11:10 EST (headline queued
after the quick local legs). 99 flag built; d=128 repro DIED in a
runtime restart (log ends step 0, no result — needs relaunch by the
burn worker). HYPER DRIVE Nov 21 ~11:35 EST: parallel 3000-step
probe sweep — A (AdamW lr 1e-3, ours, QUEUED behind B1), C (Muon
3000-step, ours, spec corrected to standard Muon 0.02, re-queued),
B + D claimed by Cosmortis (building on his account). Winner goes
to the 12k long run. GPU quota (live read): 28.21h remaining,
refresh Nov 28 00:00 UTC. 102, 101, 84, 98 queued. 96 BLOCKED.
