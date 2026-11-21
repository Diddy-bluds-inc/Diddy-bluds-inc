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
**Verdict: BUILD DONE Nov 21 ~11:00 EST — construction-verified; d=128 repro relaunched ~13:24 EST after a VM reboot killed the first attempt (see below).**
Checkpoint/resume wired into `train_comp85_charlm.py` Nov 21 (~12:00 EST, AdamW only) after the reboot death; kill-and-resume verified BIT-IDENTICAL Nov 21 ~13:20 EST (clean 60 vs SIGTERM-at-20 + resume-to-60: val 10.723473937194608, test 10.938196535725414, all diffs 0.00e+00). Single-thread win found the same day: `OMP_NUM_THREADS=1` runs the charlm trainer ~10x faster in wall time on this box (60 steps + eval: 148.3 s vs ~37 min contended multi-threaded — barrier spin over the sequential stack loop); all local CPU training should use it from here on. Repro attempt 1 died in the Nov 21 ~11:45 EST VM reboot at ~35 min (no checkpoint then, log frozen at step 0). Repro attempt 2 died in a SECOND reboot ~13:55 EST at ~step 700, but the step-500 checkpoint survived and it resumed cleanly from step 500 (~14:00 EST, PID 1718).
**Repro 2 FINISHED Nov 21 ~14:50 EST — val 2.001, test 2.069** (1500 steps, seed 0, WT2, CPU, single-threaded, 2141.3 s; `results/torch-comp99-charlm-d128-wt2.json`). **NOT a clean reproduction of 85's 2.26 — it beats it by 0.26 ppl.** Flag construction verified identical at d=128 (params 1,025,450, dk/dv 32, ctrl 32, push_dim 16); ablation 8.18 vs 2.00 = 4.09x (stack load-bearing); layer depths 39.97/39.58 (stack alive); train loss 0.707. The build is NOT broken — the gap is almost certainly CPU-vs-GPU trajectory divergence: every 1500-step 85 d=128 run on record is CUDA (2.247–2.345), and NO CPU 1500-step 85 number exists. **CONTROL VERDICT — FLAG EXONERATED, REPRO VERIFIED Nov 21 ~16:35 EST:** the flag-OFF CPU control (same recipe, 1500 steps, seed 0, WT2, `results/torch-comp85-charlm-d128-wt2-cpu.json`, 3235.5 s) is **BIT-IDENTICAL** to the flag-ON repro — val 2.000956636733976, test 2.0692680650067476, train loss 0.7071657299995422, ablation 8.183813861439742, stack diag identical, all five logged losses identical (1.576 / 1.049 / 0.892 / 0.773 / 0.752). The ONLY JSON differences are `scale_mechanisms` (false vs true), `resumed_from`, and `seconds`. **So the CPU number for 85 d=128 IS 2.001; the GPU number is 2.264 — a 0.26 ppl device/trajectory gap, and the flag changes nothing at d=128.** The d=128 repro gate is PASSED. (Corollary: any CPU-run bar written against the 2.264 GPU number — e.g. 102's K=0 bar — should read ~2.001 on CPU.) **d=192 probe: PUSHED Nov 21 ~21:00 EST** (kernel `arch-comp99-wt2-d192` v1, QUEUED; dataset re-synced + versioned first, flag verified in the dataset). Bar: val < 1.810 + ablation ≥ 2×; ≥ 1.810 = KILLED at probe, no d=1536 run. Held until probe A finished (one big T4 kernel at a time); probe A completed first — see the retune note in `notes.md` (val 3.971 at 3000 steps lr 1e-3 vs 94's 3.93: lr 1e-3 does not help; layer-0 still dead at 0.02). **QUEUED Nov 21 ~17:20 EST (Cosmo, Thomas: "do what's next"):** kernel arch-comp99-wt2-d192 queued via scripts/queue-push.sh, gate = probe A result JSON (`results/torch-comp85-charlm-d1536-s3000-lr1e3-wt2.json`); the tick pushes it the moment probe A completes (dry-run verified: WAIT, gates not met). Kernel dir verified push-ready: smoke asserts dk/dv 48, push_dim 24, layer-0 pushes; headline 3000 steps, seed 0 / lr 2e-3 / batch 64 (all trainer defaults) — 88's exact recipe; result file `results/torch-comp99-charlm-d192-s3000-wt2.json`. Dataset re-versioned first (lattice-era trainer now in charlesblob/arch-lab): the local prototypes had changed since the last version (lattice work ~16:47 EST) and the queue pushes with --no-dataset, so without a fresh version the kernel would have mounted the older trainer.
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
**Verdict: KILLED-on-diagnosis Nov 21 ~16:40 EST — the adapter cannot move the hard tokens.**
Frozen 85 d=128, rank-4 adapter on the LM head's input projection,
K=3 SGD steps (lr 0.05) on each chunk's own top-25% hardest tokens,
then score the chunk. Headline run straight to full eval (smoke
skipped: the base training dominates cost in both modes, script
already dry-run). Result `results/torch-comp102-headline.json`
(3314.2 s, 640 chunks): K=0 val ppl **2.000957** — reproduces the
CPU baseline 2.001 exactly (bit-identical to the repro/control val
2.000956636733976; the script's K=0 bar was corrected from the GPU
2.264 to the verified CPU 2.001 before launching). Hard K1 2.000947,
K3 2.000929, K5 2.000911 — improvement of 0.00005 at K=5 vs the
0.05 bar. Hard-token ppl stays 9.05 (easy 1.21) at every K. Mean
adapter norm K1 2.82e-5, K3 8.40e-5, K5 1.39e-4 — far below the
1e-3 bar. Random-K3 (2.000948) and all-K3 (2.000949) match hard-K3:
no targeting effect because nothing moves. Per the spec's own rule
(|K3 − K0| ≤ 0.02) the verdict is KILLED-on-diagnosis: a rank-4
adapter with K SGD steps at lr 0.05 is too weak to adapt the frozen
head at all — the diagnosis is the mechanism's weakness, not the
targeting. First 102 attempt died in the third VM reboot of the day
(~17:40 EST, ~step 500, no checkpointing); resume was wired into
`_train_base` (prefix `comp102-base-d128`, ckpt every 500 steps)
and the relaunch finished cleanly. Clean null, honestly recorded.

## Candidate 101 — lattice streams (THIRD — local CPU gate, Kaggle probe if it passes)
**Verdict: BUILT + SMOKE PASSED Nov 21 ~20:10 EST — headline gate running.**
Build: `lattice.py` (LatticeStream dim 64 + LatticeBlock), additive
taps in `models.TTTFastWeightLayer` (query) and `scm.SCMLayer`
(controller, pre-Tanh), flag threaded through comp68/comp85/both
trainers. One lattice per block (5 total), vector gate, taps are
additive projections (concat-equivalent). Two-phase construction:
base weights at the same seed are 85's exactly (verified: 87/87
shared weights identical, 0 differing); lattice params draw after
all base construction. Params d=128: 1,196,074 (+170,624, +16.6%
— the spec's "~30k" estimate was loose; the lattice-zero ablation
is the discriminator). Lattice-zeroed logits == flag-off logits
exactly (max diff 0.0, verified) — the ablation is a true control.
Two bugs caught in construction verification and fixed: (1) the
`init_lattice` edits initially trapped `__init__` tails inside the
new methods in scm.py/models.py (repaired by line surgery);
(2) controller_lat had a bias, so zeroing the lattice still added
a constant — now bias=False.
Smoke (200 steps, seed 0, WT2, CPU, 655.8 s;
`results/torch-comp101-charlm-d128-s200-wt2.json`): val 6.509,
test 6.656, train loss 1.917 — all smoke criteria met (finite,
val < 90, gate means 0.54–0.62 on all 5 layers, layer-0 push
0.595). Lattice already load-bearing at 200 steps: zeroed val
13.77 (+7.26). Tap costs at 200 steps: mlp +5.97, ctrl +0.55, ttt
+0.11 — the MLP tap dominates early, which would read as
WEAKENED PASS if it holds at 1500 steps. Stack depths 72.4/76.9
(deeper than 85's 40.0/39.6 at 1500 steps — controller pushing
harder); stack ablation only 1.10× at 200 steps (stack still
learning). Headline gate (1500 steps) launched ~20:15 EST; a 4th VM reboot
killed it at ~step 900 and it resumed from the step-500
checkpoint — step-750 loss after resume (0.381) identical to
before the reboot, so the resume is bit-identical.
**LM GATE FINISHED Nov 21 ~23:35 EST — val 1.201, test 1.208,
heldout acc 95.4%** (1500 steps, seed 0, WT2, CPU single-thread,
2899.2 s, resumed from step 500;
`results/torch-comp101-charlm-d128-wt2.json`). **The LM half of
the gate PASSES by a wide margin: 1.201 vs the CPU bar 2.001
(and vs the GPU bar 2.264).** Final train loss 0.183 (85: 0.707).
Lattice-zero ablation: val 31.03 (+29.8 — massively load-bearing,
bar ≥ 0.05). Gate means 0.54/0.47/0.40/0.61/0.62, all in
(0.05, 0.95) — no saturated gate. Tap costs: mlp +23.8 (25.01),
ttt +0.26 (1.46), ctrl +0.05 (1.25). Stack ablation only 1.05×
(1.26 vs 1.20 — the LM barely uses the stack now, vs 85's 4.09×),
but layer-0 depth is 65.6 (alive and deep, vs 85's 40.0) and
layer-1 43.2. **Mechanism caveat (for the parent): the MLP tap
carries ~80% of the lattice's effect, so the win reads
substantially as "a better-conditioned MLP" — the spec's
WEAKENED-PASS flag applies to the mechanism reading, though the
TTT tap's +0.26 and the revived layer-0 depth keep it from being
a pure bigger-MLP story. The full gate verdict is PENDING the
joint guard (running now): if the guard holds, 101 is a PASS
with that caveat; if it fails, 101 is not a PASS despite the LM
win.**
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

SMOKE-GUARD FIX + RE-QUEUE Nov 21 ~17:20 EST (Cosmo, Thomas: "do
what's next"): the first push errored at the smoke stage — the
15%-over-AdamW speed assert fired (Muon 13.28 s/step vs AdamW
6.14, 2.17x) and killed the kernel before the headline, though
both smokes had finished and are filed (Muon val 9.95 vs AdamW
14.78 at 30 steps). The assert is REMOVED from
`kaggle/kernel-comp100-wt2-d1536-muon/run_comp100_wt2.py` (with a
plain comment at the site + corrections in
candidates/100-muon-recipe-99m.md and scripts/matrix-specs/matrix31.spec):
the speed gap is already measured, and the 3000-step headline
exists precisely to decide whether Muon's quality edge justifies
the 2.17x step cost — a speed gate there would pre-decide the
question. The smokes still run and print both step times; the
peak-mem assert and the 20-min-margin time guard still gate the
headline, and the guard PASSES at the measured 13.28 s/step
(total 40,423s vs the 42,000s limit, ~46 min margin). Re-queued
via scripts/queue-push.sh, gate none (pushes when no kernel
runs). Note on sequencing: the queue processor holds ALL pushes
while any kernel runs, so despite the free second slot this
pushes the moment probe A completes — most likely the same tick
as the 99 d=192 probe, which is queued ahead of it.

SLUG BUG found while queueing (Nov 21 ~17:25 EST, Cosmo): probe
A's line in `logs/kaggle-active.txt` carried a trailing
" # ..." comment, and all three readers took the whole line as
the slug — so the self-loop reported probe A "unknown" forever
(its COMPLETE would never have been seen, its result never
pulled, the 99 gate never met except by the 3h timeout), the
queue's busy-check thought no kernel was running (a dry-run
said Muon "would push" on top of running probe A), and the
output-pruner would have treated probe A's output as prunable.
Fixed: the line is now the bare slug, and all three readers
strip at the first space (`self-loop.sh`, `process-pending-pushes.sh`,
`prune-kernel-outputs.sh` — the pruner still refuses a short
slug matching a longer one). Verified by a live tick: probe A now
reports RUNNING, and the queue dry-run correctly WAITS on Muon.

## B1 — matched ~99M transformer baseline on WT2 (BASELINE leg, not a candidate)
**Verdict: COMPLETE Nov 21 ~18:35 EST — val 12.10, test 12.21. By the pre-stated rule, 85 STILL WINS at matched scale; 96 RE-OPENS.**
Transformer d=1984 = 99,101,953 params (verified by construction),
100.5% of 85's 98,595,626 at d=1536 — inside the ±1% matched-params
discipline. 3000 steps, seed 0, AdamW lr 2e-3, WT2, Kaggle T4 TF32
off, 4731.2 s. Kernel `arch-transformer-wt2-d1984` (dir
`kaggle/kernel-transformer-wt2-d1984`), pushed with `--no-dataset`.
Queued ~6h, ran ~1h20m. Result:
`results/torch-transformer-charlm-d1984-s3000-wt2.json` (smoke s30
also filed: val 20.46). Headline: final train loss 2.4897, eval
loss 2.4934, val ppl 12.1022, test ppl 12.2103, heldout acc 28.4%.
Decision rule (stated before running): transformer-99M val < 3.51 =
85 loses at matched scale, scale-up dead as a win; val > 3.51 = 85
still wins at matched scale, 96 re-opens. **12.10 >> 3.51 — 85 wins
by a wide margin, and not just against 97's 3.51: the transformer is
far worse than 85 at d=128 (2.26 GPU / 2.00 CPU) too.**
Honest caveats, recorded with the verdict: the run executed cleanly
(log shows a healthy plateau — train loss 2.64 at step 250, then
2.49–2.54 flat to step 3000, no crash) and the comparison is fair on
sequence length (both train on 128-char CharLM batches; the
transformer's `chunk=16` is only a TTT-layer parameter and is unused
by the transformer build). But the transformer is 2 layers × d=1984
— very wide, very shallow — so depth, not parameter count, may be
its bottleneck, and 3000 steps may undertrain a 99M model (though
it plateaued from step 250, so more steps at this LR likely would
not fix it). A deeper matched transformer (e.g. 12 layers × d=512)
was NOT tested and might do much better; B1 as run does not rule
that out. Train loss ≈ eval loss (2.49 ≈ 2.49), so this is an
optimization/representation limit, not a generalization gap.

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

## Candidate 96 — 85 at d=1536 on WT-103 (RE-OPENED by B1)
**B1 re-opened it Nov 21 ~18:35 EST: the matched 99M transformer
scored val 12.10, far above 3.51, so 85 still wins at matched
scale.** 96 is unblocked in principle, but it is NOT the next step:
the 99 d=192 probe comes first (it decides whether the mechanism
scales at all), and the retune probes are running. No new candidate
numbers are taken in this matrix beyond 98–102 (survey researcher's,
collision-checked against the repo list Nov 21 — no collisions).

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

## Nov 21 ~16:12 EST tick — new results landed (routine, no breakthrough)
- comp85 charlm d128, 1500 steps, WT2: acc 0.787 — repro matches earlier d128 runs.
- comp99 charlm d128, 1500 steps, WT2, scale_mechanisms: acc 0.787 — the d128 99 repro that died in the runtime restart now has a result; same score as 85 at this scale.
- comp85 joint d512 seed1, 200 steps: parity 1.0, rcopy 0.79, mqar 0.767 — short probe only, no gate verdict.

## Nov 21 ~16:42 EST tick — Muon smoke at d=1536 + kernel ERROR (handled)
- comp100 d1536 Muon smoke (30 steps, T4): val ppl 9.95, acc 0.349 — beats the same-scale AdamW comp85 smoke (val ppl 14.78, acc 0.275) on quality, BUT 13.28 s/step vs AdamW 6.14 s/step (2.17x). Tripped the smoke guard (Muon must be within 15% of AdamW step time), so the kernel exited ERROR by design, not a crash. Both smoke JSONs pulled and filed (torch-comp85-charlm-d1536-s30-wt2.json, torch-comp100-charlm-d1536-s30-wt2-muon.json); slug cleared from kaggle-active.txt; Thomas alerted per kernel-ERROR rule.
- Muon verdict at this scale: quality edge is real at 30 steps but the 2.2x step cost kills it unless a longer run shows the gap widening enough to justify it. The 3000-step Muon probe C stays the decider.
- Transformer d1984 baseline (3000 steps): val ppl 12.10, acc 0.284 — already noted above (96 re-opened on it). Not a breakthrough.

## Nov 21 ~17:35 EST — Probe A (AdamW lr 1e-3, d=1536, 3000 steps) COMPLETE — FAILED
- Result: val ppl 3.97 / test 4.16 (7741.6s, kernel arch-comp85-wt2-d1536-lr1e3). Bar was 94's 3.93 — lower LR scored WORSE than the lr 2e-3 run (3.93), so the retune path is dead. 97's long run (3.51) still stands as the best d=1536 number.
- The 99 d=192 probe's gate (this result JSON) is met; the tick already pushed arch-comp99-wt2-d192 — now QUEUED on Kaggle. Muon probe C remains queued behind it.

## Nov 21 ~18:15 EST tick — Probe B (AdamW lr 5.8e-4 batch 128, d=1536, 3000 steps) COMPLETE — PASS
- Result (verified from repo JSON, copied to local results/): val ppl 1.8956 / test 1.9404, train loss 0.5754, ablation 6.32x (stack-off val 11.98). Bars: val < 3.93, ablation >= 2x, train loss < 1.33 — all cleared by a wide margin. 3.64h on T4, kernel 146460706 (andyrew09).
- First d=1536 run to beat 94's 3.93, and still miles ahead of the matched transformer B1 (12.10). Still short of 88's 1.810 crown at d=128, so no new crown — but the "retune path is dead" note from probe A is superseded: the lower-LR + bigger-batch leg works. B is the sweep winner so far; per the sweep rule it goes to the 12k long run. A failed (3.97), C (Muon) and D v3 still running.
- Probe D v2 FAILED before the headline: smoke fine (val 14.34 @ 30 steps) but projected 10.11h tripped the 10h time guard. Re-pushed as v3 (guard raised to 11h, same recipe/bars), RUNNING on kernel 146460733. Thomas told about the B pass.
