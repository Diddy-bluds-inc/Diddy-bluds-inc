## Nov 24 ~17:31 EST — Fine-grained MoE d=256 LANDED: marginal, NOT a breakthrough
- Result `torch-comp101-charlm-d256-wt2-causal-lr5e3-warmup100-s1500-deltanet-moe.json`: 1500 steps, d=256, comp101 + DeltaNet TTT + fine-grained MoE (8 experts, top-2, shared hidden 512), WT2, T4, 3699s, 7,594,195 params (3.64M active). Val PPL 3.7816, test PPL 3.9357, acc 0.608. Router healthy (entropy 0.577, usage 1.0, max load 0.137).
- Verdict: MARGINAL. Val 3.7816 squeaks past the 3.828 bar — best 1500-step val yet, ahead of DeltaNet d=256 (3.858) — but test 3.9357 misses the bar, and it trails the plain d=256 3000-step run (3.7315 / 3.8599). MoE adds params without a real win at this scale; not a breakthrough, far from Thomas's ~2.0 / sub-3.0 target. No message to Thomas (routine candidate result — stays quiet). Recorded by the 17:42 tick.
- Stack still load-bearing (ablation 6.838 vs 3.782). Lattice diag same shape: TTT tap 3.782 (= base, no-op), MLP tap 19.88 (carries the win), ctrl 3.987.

## Nov 23 ~17:13 EST — GDN-2 proof test LANDED (not a pass)
- Result `torch-comp101-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-gdn2.json`: 1500 steps, d=128, comp101 + GDN-2 per-token gated memory, WT-2, lr 5e-3 + warmup 100. Val PPL 3.953, test PPL 4.106, acc 0.598. Pulled by the 22:43 UTC sync; recorded by the 18:12 EST hub-watch tick.
- Verdict: NOT a pass. Bar was 3.828 (3000-step best clean) and Thomas wants ~2.0. Essentially identical to the first-gen DeltaNet proof test (3.938 / 4.100) and only slightly ahead of the plain 1500-step causal run (4.140) — GDN-2 does not beat the chunk-wise TTT at this scale. No breakthrough, no message to Thomas (routine candidate result — stays quiet).
- Diagnostics: TTT tap 3.953 (= base, no-op as usual), MLP tap 20.82 (still carries the win), ctrl 4.334. Stack still load-bearing (ablation 4.745 vs 3.953).

## Nov 23 ~17:43 EST — Scale ladder clean 93 (comp101 WT-103) LANDED: PASS
- Kernel `charlesblob/arch-comp85-wt103-d128-causal` COMPLETE, output pulled by the 17:42 tick self-loop. Result `results/torch-comp101-charlm-d128-wt103-causal.json`: 1500 steps, d=128, comp101 causal + lattice, WT-103, lr 2e-3, T4, 2539s (~42 min), 2,186,809 params. Val PPL 4.161, test PPL 4.215, acc 0.582.
- Verdict: PASS on the rung-1 spec — comp101 clearly beats the rung-0 anchor on the same corpus/steps (92-clean trm_ttt WT-103: val 6.547 / test 6.653). Rung-1 d=128 anchor on WT-103 is now clean; 93-clean replaces the leaky Nov 20 number. Stack still load-bearing but thinner here (ablation 4.523 vs 4.161 = 1.09x). Lattice diag same shape: TTT tap 4.162 (= base, no-op), MLP tap 29.19 (carries the win), ctrl 4.773.
- Not a breakthrough (still 2x above Thomas's ~2.0 target; WT-103 numbers aren't comparable to the WT-2 3.828 bar) — no message to Thomas. Rung-1 headline held per the brief until the LR probe lands; probe kernel `charlesblob/arch-comp101-wt103-d512-lrprobe` now active in kaggle-active.txt. MARCH char-LM kernel still gated in pending-pushes.txt (waits for a GPU slot).

## Nov 22 ~19:40 EST — d256 scale leg LANDED (Kaggle GPU): val 3.732 — NO WIN, scale flat
- Kernel `charlesblob/arch-comp101-wt2-d256-causal`, 3000 steps, d=256, causal 101 + lattice, lr 5e-3 + warmup 100, T4, TF32 off. Filed: `results/torch-comp101-charlm-d256-wt2-causal-lr5e3-warmup100-s3000.json` (val 3.7315, test 3.8599, heldout acc 0.6126) + s30 smoke (val 12.167). Pulled by the 19:12 tick (self-loop missed it — completed after the 00:15 UTC check); slug cleared from kaggle-active.txt.
- Verdict: d192 CPU 3.725 → d256 GPU 3.732. Flat either way: taking GPU ≈ CPU per the direct 85 cross-check (4.683 vs 4.657), it's +0.2%; taking the ~0.26 GPU-vs-CPU gap, CPU-equivalent ≈ 3.99, worse than d192. Scale d128 → d192 bought 2.7%; d192 → d256 buys nothing. The 2.001 target is not a scale problem — width is exhausted at this recipe.
- Lattice diag same shape: TTT tap 3.734 (= base, no-op), MLP tap 21.29 (carries the win), ctrl 4.217. Acc 0.6126 vs d192's 0.6141 — flat.
- Routine kill, staying quiet to Thomas. Both Kaggle GPU slots now free (d256 + S3 complete); 99b chunk 1 is next in the gated queue.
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
**d=192 PROBE COMPLETE — PASSED Nov 21 ~23:55 EST:** val **1.7348**, test 1.7772 (3000 steps, seed 0, lr 2e-3, batch 64, WT2, Tesla T4, 3741.6 s; `results/torch-comp99-charlm-d192-s3000-wt2.json`, pulled by the self-loop tick at 23:51). Bars: val < 1.810 ✓ (beats 88's 1.810 crown at d=192 — new best at this scale), ablation 7.7615 vs 1.7348 = **4.47×** ≥ 2× ✓. Train loss 0.526, heldout acc 83.0%. Stack alive and deep: layer-0 mean depth 39.05 (push 0.346), layer-1 15.61. Params 2,045,994 (dk/dv 48, ctrl 48, push_dim 24 — the scaling rule as specced). **The mechanism scales: the d=1536 run (12,000 steps, bars val < 3.51 + depth > 2.0 + ablation ≥ 2×) is now GATED OPEN — NOT launched this shift (weekly 65%, SLOW-DOWN flag; parent to sequence vs the probe-B 12k long run, one T4 kernel at a time).** Queue hygiene: the stale comp99 queue entry was removed after completion (kernel ran, result filed — leaving it would have re-pushed a duplicate on the next tick), and the 99 slug was cleared from kaggle-active.txt (the self-loop's sed could not match the commented line).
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

**VERIFICATION Nov 21 ~23:50 EST — LEAK CHANNEL CONFIRMED, LM gate HELD (do NOT call 1.201 a pass, do NOT launch the d=192 probe on it).**
- The 1.201 (acc 95.4%, 0.26 bits/char) is not credible as a causal result for a 1.2M-param model: same recipe/seed 85 is 2.001 / 78.7%, and the run's own scaling says doubling params bought ~20%, not 40% from +17% params + a 64-dim state.
- Leak location (exact): `prototypes/torch_lab/models.py`, `TTTFastWeightLayer.forward`, chunk loop (~1030-1040): the fast weight is updated on the FULL 16-token chunk (`W = W - lr * grad`, grad from the chunk's kc/vc, ~line 1034) BEFORE the chunk's queries read it (`o = einsum(qc, W)`, ~line 1039). A query at position t therefore reads a fast weight trained on tokens t+1..t+15 of the same chunk, retrieved by key similarity (o_t = q_t^T W). This is the ONLY non-causal data path in the model — audited: TwoHop stores only positions <= t (`load58.py` store appends before the read, :218-219), SCM updates only <= t (`scm.py` sequential loop), LatticeStream recurs only over <= t (`lattice.py` :66-80, z_t from h_0..h_t), and the trainer's eval uses fresh batches with all state zero-init per forward call (`train_comp85_charlm.py` `_eval_lm`). The lattice itself is causal and cannot see the future; it can only help the model USE what the TTT block provides — and its query tap (`q += q_proj_lat(z_t)`, `models.py` :1009-1011) is exactly the tool for aligning q_t with a future token's key.
- Empirics (probe scripts in /tmp, step-1000 checkpoints, same 10 val batches as the trainer): 101 chunk=16 val 1.2903 / acc 0.9376; TTT-ablated 9.8151 — the win flows through the TTT block. BUT the chunk probe does NOT cleanly prove the leak: chunk=1 collapses 101 to 84.24 AND 85 to 668.94 (85 step-1000: chunk=16 5.2543, chunk=4 7.2227, TTT-ablated 20.5785), so changing chunk size at eval breaks the trained TTT dynamics for both models — the collapse is a dynamics artifact, not a 101-specific leak signature. Chunk=4 degrades 101 more than 85 (3.1x vs 1.4x), suggestive but confounded. So: leak channel confirmed in mechanism, exploitation NOT proven by measurement.
- Spec ablation leg: the lattice-zero number EXISTS (the "missing ablation" was in the gate JSON's `lattice_diag` all along): final 31.03 (+29.8 vs the >= 0.05 bar). Independently reproduced on the step-1000 checkpoint: 35.41 (101) vs 5.25 baseline there. The lattice is load-bearing, not decoration — the ablation leg PASSES. A full 1500-step retrain with the lattice zeroed throughout was NOT run: it is a foregone conclusion (~2.00, since base weights are bit-identical to 85 at the same seed and lattice-zeroed logits == flag-off logits exactly), and it would not distinguish leak from legitimate win.
- Honest number: NOT measurable without the decisive test. Estimate 1.9-2.0 if the win is the leak (the lattice's legitimate contribution is probably small), ~1.6-1.8 if part of it is real. Do NOT quote 1.201 anywhere as a result.
- Decisive test (not run — needs a parent call): retrain 101 with a CAUSAL TTT (read the fast weight BEFORE the within-chunk update, same chunk=16 dynamics). ~1.2-1.5 = win is real; ~2.0 = win was the leak. Fixable by that one reorder in `TTTFastWeightLayer.forward` + retrain. NOTE the blast radius: the same non-causal TTT is in 85 and TRM+TTT, so if the leak is real, their 2.00 / 2.86 are inflated too and the run's LM numbers need re-baselining with causal TTT.
- Verdict: **101 GATE HELD — not a PASS, not yet a KILL.** No d=192 Kaggle probe. The joint guard (running, ~step 400/2000 at last check) no longer decides the gate on its own: even if it passes, 101 stays held until the causal-TTT retrain lands.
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

## Nov 21 ~18:50 EST — 99 d=192 probe COMPLETE — PASS (Thomas told per 7b)
- Result: val ppl 1.7348 / test 1.7772 vs the 1.810 bar (88's number, 88's exact recipe, flag on) — PASSES. Ablation 7.76 vs 1.73 = 4.47x (bar >=2x) — PASSES. Layer0 mean depth 39.05 (bar >2.0) — PASSES, layer0 ALIVE at d=192 (depth 39.05, push 0.346); layer1 depth 15.61. 3000 steps, d=192, lr 2e-3, batch 64, dk/dv 48, ctrl 48, push 24. Kernel arch-comp99-wt2-d192, 3741.6s. Result JSON pulled and filed by main agent.
- Verdict: mechanism scaling works at middle size — the fixed-size mechanisms were a real part of the scale failure. d=1536 12,000-step run now unlocked per spec (bars: val < 3.51 AND layer-0 depth > 2.0 AND ablation >= 2x; full PASS needs val < 1.810). Quota check needed before queueing: 28.21h left, Muon 3000-step probe ~11h and B 12k ~14.6h already ahead of it.

## Nov 21 ~18:52 EST — 99b COMBINED d=1536 run (Thomas redirect): built, NOT queued — 12k fails guard + quota
- Redirect (Thomas, ~18:17 EST): "try the fixes alongside the memory thing" — the d=1536 run is the COMBINED recipe, not plain 99: 99 mechanism scaling (--scale-mechanisms: dk/dv 384, ctrl 384, push 192 at d=1536) PLUS probe B's retune (AdamW lr 5.8e-4, batch 128). d=1536, seed 0, 12,000 steps, WT2. Bars: val < 3.51 pass floor (97), val < 1.8956 beats B alone, val < 1.810 full pass at big size; also layer-0 mean depth + stack ablation.
- Kernel built: kaggle/kernel-comp99b-wt2-d1536 (slug arch-comp99b-wt2-d1536, script run_comp99b_wt2.py — compiles, metadata valid). Smoke asserts dk/dv 384, ctrl 384, push 192, layer-0 pushes, finite loss, cuda, vocab 1153. In-kernel guard assert after the smoke (fail-safe: if ever pushed with 12k steps, the measured smoke rate trips it and the kernel exits ERROR by design before burning the headline). Headline calls run_charlm85(steps=12000, d=1536, lr=5.8e-4, batch=128, scale_mechanisms=True, model_name="comp99b", result_name="torch-comp99b-charlm-d1536-s12000-wt2.json").
- TIME GUARD VERDICT: 12,000 steps FAILS at every plausible step time (guard helper prototypes/torch_lab/kernel_time_guard.py, limit 42,000s = 12h cap minus 20-min margin; overheads setup 23 + smoke 108 + write-out 60 = 191s). B's measured rate alone, 4.369 s/step (TF32 off, T4, 13,108s/3,000 steps — and that IGNORES the scaled-mechanism cost), projects 52,619s (14.62h), over by 10,619s. Central estimate 4.5 s/step (FLOP-based increment: scaled TTT +~0.08s, scaled stack controller +~0.04s over B) -> 54,191s (15.05h), over by 12,191s. Pessimistic 5.0 -> 60,191s. Max s/step for 12k is 3.484 — B alone is already 25% over it. A 30-step smoke was NOT run: the 12k verdict is not near the line at any plausible rate, and a smoke would only refine the max-steps number.
- Max steps that fit: 9,290 @ 4.5 s/step; 8,361 @ 5.0 s/step. 8,000 steps passes at both rates (36,191s @ 4.5; 40,191s @ 5.0) — the safe single-kernel length. 8,500 passes only @ 4.5 (fails @ 5.0); 9,000 passes only @ 4.5.
- QUOTA VERDICT (our account, charlesblob): 28.21h remaining at the Nov 21 ~11:35 EST live read; since then B1 1.31h + probe A 2.15h + 99 d=192 probe 1.04h have run, so ~23.7h left (refresh Nov 28 00:00 UTC). Ahead in our queue: Muon 3000-step probe, 3,000 x 13.28 s/step = 39,840s + overheads ~ 11.1h. Combined 12k at 4.5 s/step = 54,191s ~ 15.1h. Muon + 12k = ~26.2h > ~23.7h — does NOT fit alongside Muon. (Cosmortis's B 12k long run, ~14.6h, is on HIS account andyrew09 — it does not consume our quota; his latest commit 6d5b4fb is a chunked plan for it.) Combined 8,000 steps ~ 10.1h @ 4.5 (11.2h @ 5.0): Muon + 8k = ~21.2h (22.3h @ 5.0) < 23.7h — FITS with ~1.4-2.5h spare.
- PROPOSAL (awaiting Thomas's call — NOT queued, no push): (a) single-kernel 8,000-step combined run (result file results/torch-comp99b-charlm-d1536-s8000-wt2.json; one-line change to the built kernel: steps 12000 -> 8000 and result_name -s12000 -> -s8000; bars judged vs B's 1.8956 at 3,000 steps — an 8k win over B is still evidence the fixes stack, though not the full 12k spec); or (b) chunked 2x6,000 = 12,000 steps via Cosmortis's chunked path (keeps the full spec; the trainer now carries --resume/ckpt_interval). The built 12k kernel stays as-is until he picks.
- Claimed in repo comms/tasks.md (commit 8c2d726, on top of Cosmortis 6d5b4fb) so Cosmortis doesn't duplicate 99b. Plain-99 d=1536 run NOT built, per the redirect. 101 gate still running locally (step 1000/1500, loss 0.246 at ~18:19 EST); Muon still queued behind nothing running — next tick pushes it.
- Result filename for the notification setup: 12k run -> results/torch-comp99b-charlm-d1536-s12000-wt2.json; if Thomas picks the 8k variant -> results/torch-comp99b-charlm-d1536-s8000-wt2.json. Smoke file (either way): results/torch-comp99b-charlm-d1536-s30-wt2.json.

## Nov 21 ~19:00 EST — 99b chunked 2x6000 (Thomas picked option (b))
- Thomas picked chunked 12,000 over single-kernel 8,000. Shape (Cosmortis's B 12k plan, commit 6d5b4fb): two 6000-step chunks of ONE true 12000-step schedule — chunk 1 runs loop steps 0-6000 with steps=12000 and a new --stop-after flag (cosine/tau identical to a straight 12k run, no warm restart); chunk 2 resumes from the step-6000 checkpoint to 12000. Checkpoints every 1000 steps to kernel output.
- TRAINER CHANGE (Cosmo, this turn): --stop-after added to prototypes/torch_lab/train_comp85_charlm.py (run_charlm85 param + CLI flag + result fields stop_after/steps_executed). Default None = old path exactly. CAUGHT DURING THE BUILD: the first break form (step+1 >= stop_after) would NOT have written the step-6000 checkpoint — checkpoints are named by the loop step that just ran, so only `step >= stop_after` (execute loop steps 0..N inclusive) writes it. Fixed before any kernel saw it. VERIFIED LOCALLY end-to-end at d=64 CPU (60-step run): stop-after 30 -> steps_executed 31, step30 checkpoint written (step20+step30 kept by prune); resume -> resumed_from 30, steps_executed 29, val 12.41, total 60 steps across both calls. Test artifacts cleaned up.
- GUARD VERDICTS (kernel_time_guard.py, 42,000s limit): 6000 steps PASSES at every plausible rate — 26,405s (7.33h) @ 4.369, 27,191s (7.55h) @ 4.5, 30,191s (8.39h) @ 5.0; margins 3.6-4.7h under the limit. 12,000 steps FAILS at all rates (re-confirmed). Each chunk carries its own in-kernel guard assert (steps=6000) — the fail-safe from the unchunked build stays, re-pointed at the chunk, not removed.
- QUOTA VERDICT (LIVE `kaggle quota` read, Nov 21 ~19:00 EST): GPU used 6.56h, REMAINING 23.44h, total 30h, refresh Nov 28 00:00 UTC — matches the ~23.7h estimate (0.26h of setup overhead). Muon ~11.2h + chunk 1 ~7.6h = ~18.8h < 23.44h — FITS with ~4.6h spare. Muon + chunk 1 + chunk 2 (~26.4h) does NOT fit — short ~3h. So: chunk 1 queues behind Muon; chunk 2 is BUILT but NOT queued, planned for after the Nov 28 refresh. (Cosmortis's B 12k is on HIS account andyrew09 — does not consume our quota.)
- KERNELS BUILT (not yet pushed): kaggle/kernel-comp99b-wt2-d1536-c1 (slug arch-comp99b-wt2-d1536-c1; smoke 30 steps + guard 6000 + headline steps=12000 stop-after=6000 ckpt-interval=1000) and kaggle/kernel-comp99b-wt2-d1536-c2 (slug arch-comp99b-wt2-d1536-c2; kernel_sources=[charlesblob/arch-comp99b-wt2-d1536-c1] — CLI supports kernel_sources, verified in kaggle_api_extended.py; 30-step resume smoke with steps=6030 asserting resumed_from==6000, guard 6000, headline steps=12000 resume=True). Both scripts compile. The unchunked kernel-comp99b-wt2-d1536 stays as-is (superseded, not deleted).
- CHECKPOINT TRANSFER: chunk 1 writes checkpoints to kernel output (lab/checkpoints/, ~1.2GB each; prune keeps 2 newest = step5000+step6000). Chunk 2's script globs /kaggle/input/**/comp99-charlm-d1536-step6000.pt and copies it into the lab's checkpoints dir before importing the trainer. No dataset bloating (the checkpoint does NOT ride the dataset).
- RESULT FILENAMES (for Thomas's notification): chunk 1 -> results/torch-comp99b-charlm-d1536-s6000-chunk1-wt2.json (mid-run val at 6000, NOT the headline); chunk 2 headline -> results/torch-comp99b-charlm-d1536-s12000-wt2.json (bars: val < 3.51 pass floor, < 1.8956 beats B alone, < 1.810 full pass at big size; plus layer-0 depth + stack ablation). Chunk-2 resume smoke file -> results/torch-comp99b-charlm-d1536-s6030-wt2.json.
- QUEUE STATUS: chunk 1 queues via scripts/queue-push.sh (gate "-") behind Muon once the dataset version carrying --stop-after is confirmed processed — the queue processor pushes with --no-dataset, so the version must land first. Dataset re-synced (trainer has --stop-after, 7 refs) and versioned this turn; processing check pending at write time.
- QUEUE CONFIRMED Nov 21 ~19:15 EST: dataset version with --stop-after uploaded and status "ready"; chunk 1 queued via queue-push.sh behind Muon (logs/pending-pushes.txt: Muon line 1, chunk-1 line 2; dry-run confirms Muon pushes first, chunk 1 waits while any kernel runs). Repo claim updated (commit b3d7967).

## Nov 21 ~19:14 EST — 99b chunk 1 UNQUEUED pending causal-TTT fix (Thomas)
- Chunk 1 was queued behind Muon; Thomas asked whether the leaky run should be stopped — yes. Pulled from logs/pending-pushes.txt before anything ran (no GPU time spent). Muon stays queued. Reason: the combined run is the headline scale result and its number would carry the TTT within-chunk leak; a clean run needs the causal fix first, and quota (23.44h) is too tight to spend twice.
- Next: causal TTT (read fast weight before the within-chunk update) behind a flag, smoke-validated locally, then 99b re-queued clean.

## Nov 21 ~19:16 EST — STOP EVERYTHING, fix the leak (Thomas)
- Stopped: local joint-guard trainer (PID 6419) killed; Muon kernel arch-comp100-wt2-d1536-muon DELETED from Kaggle (verified gone from kernel list; both smoke JSONs already filed locally); Saturday burn worker stopped via cron.stop (in-flight run cancelled); 99b chunk 1 already unqueued ~19:14. kaggle-active.txt and pending-pushes.txt now empty. Nothing running on Cosmo's side except the causal-TTT fix work.
- Cosmortis told in repo (commit f9b07f5): stop probe D v3, hold the B 12k launch until the fix lands.
- The causal-TTT fix (read before within-chunk update, behind a flag, default off) is being built now; clean runs go back in only after it is smoke-validated.

## Nov 21 ~19:15 EST — Causal-TTT fix BUILT + smoke-validated (Thomas stopped 99b over the leak)
- Leak (from the 101 audit): TTTFastWeightLayer.forward updated the fast weight on the FULL 16-token chunk before the chunk's queries read it, so a query at t read a weight trained on t+1..t+15.
- Fix: read BEFORE the update (queries see the weight as of the previous chunk only). Same resid/grad/update/consolidation otherwise; chunk=16 dynamics unchanged.
  - prototypes/torch_lab/models.py — TTTFastWeightLayer.__init__ gains causal_ttt=False (stored); forward() reads pre-update when on, post-update when off (default). build_model() gains causal_ttt kwarg, threaded into the trm_ttt path.
  - prototypes/torch_lab/comp85.py — Comp85Model gains causal_ttt=False, passed to TTTFastWeightLayer (covers 85/99/101 charlm paths).
  - prototypes/torch_lab/trm_anchor.py — AnchorTTTLayer gains causal_ttt=False (its forward had its own copy of the same update-then-read loop; same read-before-update fix, through its R map).
  - prototypes/torch_lab/train_comp85_charlm.py — --causal-ttt flag, run_charlm85(causal_ttt=False), result JSON carries "causal_ttt", filename gains "-causal" suffix when on.
  - prototypes/torch_lab/train_comp85_joint.py — --causal-ttt flag, run(causal_ttt=False), result JSON carries "causal_ttt" (for the joint re-baseline later).
  - Default OFF everywhere = old (leaky) behavior exactly. Nothing else changed.
- Smokes (30 steps, d=128, seed 0, WT2, CPU, OMP_NUM_THREADS=1):
  - OFF: val 12.5692 / test 12.8076, train 3.1475, 194.8s, layer0 depth 68.5 push 0.553 — reproduces the known AdamW 30-step reference (12.57) exactly, so default-off is unchanged. File results/torch-comp85-charlm-d128-s30-wt2.json (causal_ttt false).
  - ON: val 12.5696 / test 12.8083, train 3.1475, 189.9s, layer0 depth 68.5 push 0.553 — finishes clean, loss finite, layer-0 pushes. File results/torch-comp85-charlm-d128-s30-wt2-causal.json (causal_ttt true).
  - Gap at 30 steps: +0.0004 val (+0.003%) — ESSENTIALLY ZERO, and NOT a measurement of the leak: at 30 steps the fast weight has barely learned anything, so the read contributes almost nothing either way. Only a full run measures the leak's worth. Do not quote the 30-step gap as "the leak was worth nothing".
- 99b kernels NOT touched, nothing re-queued — the combined run goes back only after the fix is validated on a full run and Thomas says go.
- QUEUED NEXT (not launched — joint guard PID 6419 still running, one trainer at a time):
  1. First full causal run: 85 d=128, 1500 steps, seed 0, WT2, CPU, --causal-ttt. The number to watch is val vs the leaky CPU 2.001 (GPU 2.264) — the gap IS the leak's worth on the champion. No pass/fail bar; it is a measurement that re-baselines everything.
  2. Then 101-causal d=128, 1500 steps, seed 0, WT2, CPU, --lattice --causal-ttt — the audit's decisive test: ~1.2-1.5 means the lattice win was real, ~2.0 means it was the leak. Decides the held 101 gate.
  3. Then causal joint guard (85, d=128, 2000 steps, seed 1, --causal-ttt) and TRM+TTT-causal — re-baseline the exact-test scores and the 2.86 baseline. The joint scores (MQAR ~90%) are also potentially inflated; untested.

## Nov 21 ~19:25 EST — Causal-TTT fix BUILT + smoke-validated (Thomas: "stop everything, fix the leak")
- Fix: read-before-update in TTTFastWeightLayer (models.py) + the same fix in AnchorTTTLayer's own copy (trm_anchor.py); threaded through comp85.py and both charlm/joint trainers as `--causal-ttt`, default OFF (old behavior preserved). Result JSONs carry "causal_ttt"; filenames gain a -causal suffix when on. All six files compile.
- Smoke (30 steps, d=128, CPU): OFF val 12.5692 (reproduces the known 12.57 reference exactly), ON val 12.5696 — gap +0.0004 means NOTHING at 30 steps (fast weight barely learned), only a full run measures the leak. Do not quote the smoke gap as the leak's size.
- Stop-everything note: the 101 joint guard had been restarted by the watchdog as PID 13543 after the 6419 kill (watchdog treated the kill as a crash and resumed from checkpoint) — killed 13543 too and moved last-trainer.cmd aside so it is not resurrected. The 101 joint guard's checkpoint survives for a later causal resume.
- First full causal run LAUNCHED ~19:25: 85-causal, d=128, 1500 steps, seed 0, WT2, CPU, --causal-ttt (PID 14223, log logs/comp85-charlm-d128-causal.log). Decisive measurement vs the leaky CPU 2.001. Next after it: 101-causal, then causal joint guard + TRM+TTT-causal.

## Nov 21 ~20:08 EST — Causal retrain died at ~step 1000, relaunched from checkpoint
- The clean 85-causal run (PID 14223) died between 19:44–19:47 with NO error in its log (last flushed line step 500; stdout buffering meant step 750/1000 lines never flushed, but a step-1000 checkpoint exists, so it had reached 1000). No OOM. Suspected cause: the exec session that launched it reaped its process group. Fix: relaunched with setsid + nohup (PID 3374), resumed from the step-1000 checkpoint — 500 steps left, ~25 min.
- The old leaky 101 joint guard had resurrected itself AGAIN as PID 1729 (step 900/2000) after the 13543 kill — killed again. It keeps coming back via a watchdog path that reads a stale record; last-trainer.cmd now points at the causal run, so any further watchdog resume should bring back the causal run, not the guard. Watching for a third resurrection.
- last-trainer.cmd updated to the causal resume command (--resume --ckpt-interval 500).

## Nov 21 ~20:11 EST — CORRECTION to the 20:08 entry: first relaunch resumed the WRONG checkpoint
- The 20:08 relaunch (PID 3374) resumed from comp85-charlm-d128-step1000.pt — but that file was dated 15:02, from the LEAKY CPU control run, not the causal run. The causal run had only reached its own step-500 checkpoint (19:44). Checkpoint names do not distinguish causal from leaky, so --resume picked the higher step number. That relaunch was contaminated (1000 leaky steps + 500 causal) — killed after ~25s.
- Fixed: the stale step-1000 checkpoint moved aside (checkpoints/comp85-charlm-d128-step1000.pt.leaky-control-2026-11-21). Relaunched clean from the causal run's own step-500 checkpoint (PID 3440's child, setsid, --resume --ckpt-interval 500). 1000 steps left, ~50 min. The 20:08 "resumed from step 1000" claim is WRONG — the clean run resumes from step 500.
- Lesson: checkpoint filenames must carry the causal flag (or the run name) or a future resume will silently mix leaky and causal weights. Flagged for the fix worker to address.

## Nov 21 ~21:02 EST — 85-CAUSAL result: val 4.657 (leak was worth 2.3x)
- 85-causal, d=128, 1500 steps, seed 0, WT2, CPU, --causal-ttt: val 4.657 / test 4.841, heldout acc 0.553, final train loss 1.554. Resumed from its own step-500 checkpoint (999 steps executed after resume). Result: results/torch-comp85-charlm-d128-wt2-causal.json.
- The leak was worth 2.001 -> 4.657 in val perplexity (2.33x). The leaky headline was inflated by more than double.
- 85-causal STILL beats the transformer (8.847) by 1.90x — the win survives, halved. Stack still load-bearing causally: ablation 25.08 vs 4.66 = 5.38x. Layer0 alive (mean depth 67.88, push 0.53).
- All leaky LM numbers (85, 88, 89, 90, 93, 94, 97, B, TRM+TTT, 99, 101) need causal re-baselining before any paper claim. The preprint headline numbers are wrong as written.
- Next launched ~21:02: 101-causal (same recipe + --lattice --causal-ttt), log logs/comp101-charlm-d128-causal.log. Decisive test: ~1.2-1.5 = lattice win real, ~2.0 = it was the leak. Then causal joint guard + TRM+TTT-causal.

## Nov 21 ~21:06 EST — Recovery campaign opens; joint guard resurrected a THIRD time, killed again
- Thomas's new campaign (21:05): recover the original numbers WITHOUT the leak. Causal-only runs, have fun, no leak this time.
- On taking over, found TWO trainers running: the 101-causal run (PID 9152, step 0, launched 21:02 by the parent) AND the leaky 101 joint guard (PID 8452, step ~700). The guard's parent shell (PID 8450) was an explicit exec call at ~20:53 that checked "none expected" then launched the guard with setsid + --resume — an unidentified agent's exec, not the tick watchdog (no WATCHDOG resume line in autobot.log; no other reader of last-trainer.cmd exists in scripts/). The burn worker was stopped 19:15 but a lingering child is the prime suspect. Killed 8452 (~21:06).
- Anti-resurrection step: the stale record file logs/last-trainer.cmd.stopped-101guard-2026-11-21 has been renamed to logs/STOPPED-101guard-record-2026-11-21.txt so no `last-trainer.cmd*` glob can match it. The guard's command and its step-500 checkpoint (19:04) survive for a later causal resume if wanted.
- Checkpoint-collision rule (from tonight): checkpoint filenames do not distinguish causal from leaky runs — never --resume unless the checkpoint file's mtime belongs to the causal run meant; when in doubt, start fresh.
- Campaign plan (causal only, local CPU, one at a time): (1) read the 101-causal result when it lands; (2) longer causal 85 (3000 steps); (3) LR/batch retune for causal dynamics; (4) causal-by-construction architecture ideas. Baseline to beat: causal 85 val 4.657; target: leaky 2.001; transformer bar: 8.847.

## Nov 21 ~21:08 EST — TARGET CORRECTION (Thomas): beat the leak numbers, don't just match them
- Hard target: causal val perplexity BELOW 2.001 (the leaky 85 CPU number). 2.001 is the floor to beat, not the finish line.
- Stretch target: below 1.201 (the leaky 101 lattice number) — a clean lattice beating even the leaked version.
- Every recovery run is judged against 2.001 first, then 1.201 — not against the 4.657 causal baseline. Thomas: "you have your work cut out for it."
- Current causal baseline: 85-causal val 4.657 (2.33x above the hard target). The 101-causal run in flight is the first read on whether the lattice helps cleanly.

## Nov 21 ~21:45 EST — Runtime restart killed the 101-causal run mid-flight; resumed cleanly
- The 101-causal run died at ~step 750 with no error (log ends step 750, loss 1.534) at the same moment the wait loop was SIGTERMed — a runtime/VM restart took both. No OOM, no traceback.
- Checkpoint discipline saved it: the causal run's own step-500 checkpoint (21:29 EST) survived. The leaky gate run's step-1000 checkpoint (18:09 EST) was moved aside FIRST (checkpoints/comp101-charlm-d128-step1000.pt.leaky-gate-2026-11-21) so --resume could not grab it — same trap as the 85 run. Relaunched with --resume from the causal step-500 checkpoint, setsid + nohup, last-trainer.cmd updated. 1000 steps left.
- 101-causal train loss so far (for the record, not the verdict): step 250: 1.783, step 500: 1.575, step 750: 1.534. For comparison the causal 85 at the same steps was 1.936 / 1.722 / 1.652 — the lattice is running notably lower than plain causal 85 at every step. Promising, but the final val is the verdict.

## Nov 21 ~22:30 EST — Checkpoint namespace fix (Cosmo, proactive)
- Bug: checkpoint filenames did not distinguish causal from leaky runs — the 85-causal relaunch once resumed the leaky control's step-1000 weights. Fixed: both charlm and joint trainers now append "-causal" to the checkpoint prefix when --causal-ttt is on (train_comp85_charlm.py, train_comp85_joint.py). latest() can no longer cross the boundary.
- Tonight's causal checkpoints renamed to the new names (comp85-charlm-d128-causal-step500/1000.pt, comp101-charlm-d128-causal-step500/1000.pt). Leaky comp99 checkpoints left untouched under the old prefix. Verified: latest() finds each namespace correctly, both trainers compile.
- Note: the running 101-causal trainer has the OLD code loaded — it keeps writing under the old prefix until it finishes. If it dies and restarts with the new code, it resumes from the renamed step1000. No action needed.

## Nov 21 ~22:35 EST — 101-CAUSAL verdict: lattice is REAL, but 1.201 was mostly leak
- 101-causal, d=128, 1500 steps, seed 0, WT2, CPU, --lattice --causal-ttt: val 4.140 / test 4.301, heldout acc 0.586, final train loss 1.431. Result: results/torch-comp101-charlm-d128-wt2-causal.json. (Resumed leg: died at step 750 in the runtime restart, resumed from its own causal step-500 checkpoint, finished clean.)
- vs causal 85 (4.657): the lattice helps causally, -0.52 val (11% better). vs leaky 101 (1.201): the leak was worth ~3.4x on 101 — the 1.201 was mostly leak, NOT a real lattice win at that level.
- vs targets: 4.140 is still 2.07x above the hard target 2.001 and far from the stretch 1.201. The lattice alone does not get us there.
- The lattice IS load-bearing causally: lattice_diag zero_val_perplexity 26.90 (killing it craters the score), ttt_val 4.141, mlp_val 22.52, ctrl_val 4.995. Layer0 alive (depth 67.0, push 0.54).
- Note: stack ablation in 101-causal is only 5.17 vs 4.14 (1.25x) — in the lattice model the stack matters far less than in 85-causal (5.38x). The lattice carries the load.
- Next: longer run on the BEST base. The lattice (4.140) beats plain 85 (4.657), so the 3000-step run uses the lattice, not plain 85 — deviation from the letter of the plan, same intent (longer training on the best causal model). Fresh 3000-step run, no resume (clean cosine over 3000 steps).

## Nov 21 ~22:47 EST — 101-CAUSAL RESULT (the lattice test)
- File: results/torch-comp101-charlm-d128-wt2-causal.json. d=128, 1500 steps, seed 0, WT2, CPU, --lattice --causal-ttt.
- **val 4.1405 / test 4.3012**, heldout acc 0.586, final train loss 1.431.
- vs leaky 101 (1.201): the leak was worth 3.45x on the lattice run.
- vs causal 85 (4.657): the lattice helps causally — 4.14 vs 4.66, an 11% improvement. **The lattice win was REAL, just much smaller than the leaky 1.20 suggested.**
- vs transformer (8.847): 2.14x better. Still a real win.
- Stack ablation: 5.17 vs 4.14 (1.25x — much smaller than 85's 5.38x; the lattice now carries more of the load). Layer0 alive (mean depth 67.0, push 0.54).
- lattice_diag: zeroing the lattice -> 26.90 ppl (lattice is load-bearing); TTT-only 4.141, ctrl 4.995.
- Run notes: died after step 750, watchdog restarted from its own step-500 checkpoint (bit-identical resume, loss 1.534 both times). resumed_from 500, steps_executed 999, 2898s.
- Recovery campaign: longer causal 101 (3000 steps, same recipe) launched by the recovery agent immediately after — PID 6477, ETA ~01:10. Target still stands: beat 2.001 (hard) / 1.201 (stretch) causally.

## Nov 21 ~23:42 EST — Runtime restart killed the 3000-step lattice run at ~step 1250; resumed from step 1000
- Second runtime restart tonight: the 3000-step 101-causal run died at ~step 1250 (log ends step 1250, loss 1.444; no error) and the wait loop was killed with it. The new -causal- checkpoint naming worked as designed — the run's own step-1000 checkpoint (23:23 EST) survived, and --resume picked it (verified: "resumed from .../comp101-charlm-d128-causal-step1000.pt at step 1000"). No leaky weights involved. 2000 steps left, ~65 min.
- Reproducibility note: the fresh 3000-step run's trajectory matches the finished 1500-step run almost exactly at the same steps (step 1250: 1.444 vs 1.450) — same seed/recipe is deterministic.

## Nov 22 ~00:02 EST — 3000-step causal 101 SCRAPPED (Thomas)
- Killed at step ~1250/3000 (PIDs 1748/1750). Loss was tracking the 1500-step run's path (1.444 vs 1.450 at step 1250) — nothing new learned yet, and the interesting stretch (beyond 1500) was still ~2h away. Checkpoints survive (comp101-charlm-d128-causal-step1000.pt etc.) so it can be resumed later if wanted. last-trainer.cmd moved aside so the watchdog cannot resurrect it.
- Pivot: the box goes to the S1 recipe work from the goated research (Muon CLI default fix, LR sweep, warmup, init, tied head) — bigger lever than longer training at d=128.

## Nov 22 ~00:05 EST — S1 (1): Muon CLI trap CLOSED (verified)
- The trap: argparse --muon-lr defaulted to 5.8e-4 (proven Nov 21 to freeze the trunk, 30-step val 453) while run_charlm85() defaulted to 0.02. The --muon-lr half was already fixed in the file (default 0.02, "corrected Nov 22 2026"); completed the closure: Muon.__init__ default lr 5.8e-4 -> 0.02, run_charlm85() muon_mech_lr None->base_lr -> 0.02, argparse --muon-mech-lr None -> 0.02. All three Muon defaults are now 0.02, matching the proven candidate-100 recipe (0.02 on both groups). AdamW path untouched (default optim).
- Verified with a 30-step Muon CLI smoke, NO explicit Muon flags: "OPTIM: muon trunk lr 0.02 + mechanism lr 0.02", val 14.09 (frozen was 453.0; fixed-recipe reference 13.91). Result: results/torch-comp100-charlm-d128-s30-wt2-muon-defaults (no .json — --result-name is used verbatim). Trap closed.
- Pivot note: the 3000-step causal 101 run was scrapped by Thomas ~00:02 (killed at step ~1250; it was tracking the 1500-step loss path). Checkpoints survive under -causal. Campaign now follows the S1 recipe work. Hard target unchanged: beat 2.001 causally.

## Nov 22 ~00:30 EST — 101-CAUSAL LR-SWEEP POINT (500 steps, lr 1e-3)
- File: results/torch-comp101-charlm-d128-s500-wt2-causal-lr1e3.json. d=128, 500 steps, seed 0, WT2, CPU, --lattice --causal-ttt, AdamW lr 1e-3.
- **val 5.95 / test 6.13**, heldout acc 0.486, final train loss 1.800, 1464s.
- Verdict: routine sweep point, not a headline — 500 steps is short of the 1500-step causal 101 (val 4.14), and the trajectory is consistent with it (lower LR, fewer steps, higher val as expected). Stack ablation 6.94 vs 5.95 (1.17x); layer0 alive (mean depth 76.7, push 0.62). No action; sweep continues.

## Nov 22 ~01:30 EST — S1 (2): LR sweep, 500-step probes COMPLETE (causal 101, d=128, seed 0)
- 500-step val: lr 1e-3 = 5.951, 2e-3 = 5.203 (baseline), 3e-3 = 4.875, 4e-3 = 4.700. Monotonic — higher LR is better across the whole 1–4e-3 range, curve has NOT turned at 4e-3. 4e-3 beats the 2e-3 baseline by 0.50 val at 500 steps.
- One probe (lr 4e-3) died at step ~250 in the third runtime restart tonight; relaunched fresh, finished clean. No checkpoint existed to resume from (first lands at step 500).
- Next: a 5e-3 probe (the curve hasn't turned, so the optimum may sit above the specified range), then a full 1500-step run at the winning LR.

## Nov 22 ~02:00 EST — S1 (2): LR sweep EXTENDED, 5e-3 wins; full run launched
- 500-step val: 1e-3 = 5.951, 2e-3 = 5.203, 3e-3 = 4.875, 4e-3 = 4.700, 5e-3 = 4.612. Still monotonic, but gains are shrinking (4->5e-3 is only -0.09 vs -0.33 for 2->3e-3) — the curve is flattening near 5e-3, optimum likely ~5-6e-3.
- Full 1500-step causal 101 launched at lr 5e-3 (best in sweep). This is the number that counts vs the 2e-3 baseline (4.140) and the 2.001 target.

## Nov 22 ~02:10 EST — S1 (3)(4)(5): recipe flags BUILT (not yet tested)
- Implemented in train_comp85_charlm.py, all default-off = old behavior exactly; the full lr 5e-3 run (started ~02:00) has the old code loaded and is unaffected.
- (3) --warmup-steps N: linear LR warmup (0 -> base over N steps) via SequentialLR wrapping the cosine (T_max shortens to steps-N so the cosine still fully decays). Applies to AdamW and all three Muon schedulers. Note: warmup + --resume is untested (resume sets last_epoch on scheds[0]); warmup runs are fresh.
- (4) --init-std X: re-inits the embedding to N(0,X) after construction (PyTorch default N(0,1) is ~50x off-spec; 0.02 is the GPT-2 value). Nothing draws after construction, so no other weight moves — clean attribution. Own checkpoint namespace (-init{X}) and result suffix.
- (5) --tie-head: shares the LM head (mqar_head) weight with the embedding (same vocab x d shape). Params drop by 147,584 (1,196,074 -> 1,048,490). A flag/new candidate shape, never in place. Own checkpoint namespace (-tied) and result suffix.
- Also added --beta2 (default 0.999, old default; 0.95 is the S1 suggestion), threaded to both AdamW constructions. Result JSONs record warmup_steps / init_std / tie_head / beta2.
- Next: verify the flags with short smokes once the 5e-3 run lands, then test warmup / init / tie-head one at a time at the winning LR (5e-3) and 1500 steps.

## Nov 22 ~03:10 EST — LR sweep full run: killed by a 4th runtime restart, then a SECOND checkpoint collision (caught)
- The 5e-3 full run died at ~step 750 in a runtime restart (wait loop SIGTERMed after 42 min). Its own step-500 checkpoint survived (mtime 07:52 UTC, during this run).
- First resume attempt grabbed the WRONG checkpoint again: latest() picked comp101-charlm-d128-causal-step1000.pt — the SCRAPPED 3000-step run's weights (lr 2e-3, 3000-step schedule). The -causal prefix fixed the leaky-vs-causal collision, but runs that differ only in steps/LR still share a prefix, and latest() picks the highest step. Caught in ~12s (the "saved by a 3000-step run" WARNING) and killed before it ran any real steps.
- Fix: moved the scrapped run's checkpoint aside to comp101-charlm-d128-causal-step1000.pt.s3000-scrapped-2026-11-22 (not deleted — it can still be resumed later). Relaunched with --resume; cleanly resumed from the run's own step-500 checkpoint. RULE (hardened): --resume picks the highest step in the prefix, NOT the newest run — if two runs share a prefix, move the other run's checkpoints aside first, and always read the "resumed from" line before trusting it.
- Loss at the death: step 750 loss 1.504 (vs the 2e-3 1500-step run's 1.450 at step 1250 — the 5e-3 run is running slightly hotter, as expected at the higher LR).

## Nov 22 ~04:00 EST — S1 (2): LR sweep CLOSED — 5e-3 full run val 4.007
- Full 1500-step causal 101 at lr 5e-3: val 4.007 / test 4.169, final train loss 1.388 (vs 2e-3 baseline 4.140 / 4.301, loss 1.431). The LR retune bought only -0.13. Still 2.0x above the 2.001 hard target, 3.3x above the 1.201 stretch.
- Verdict: the LR sweep is DONE — the 500-step curve flattened at 5e-3 and the full-run gain is small. LR is not the lever. The gap is a recipe/architecture gap, not an LR gap.
- Smoke note: the combined recipe smoke caught a real bug — LinearLR rejects start_factor=0.0 (must be >0). Fixed to 0.01 (1% of base). INIT and TIE verified in the same smoke (params 1,196,074 -> 1,048,490, exactly -147,584). Re-smoking all four flags now.
- Next: (3) warmup test at lr 5e-3, 1500 steps, --warmup-steps 100; then (4) init 0.02; then (5) tie-head; then beta2 0.95 — one at a time for clean attribution.

## Nov 22 ~04:15 EST — Recipe smoke PASSED, warmup test launched
- Combined 30-step smoke (warmup 100 + init 0.02 + tie-head + beta2 0.95, lr 5e-3, causal 101): ran clean end to end, all four flags recorded in the result JSON (results/smoke-recipe-all.json). The warmup fix (start_factor 0.01) works.
- S1 (3) warmup test running: 1500 steps, lr 5e-3, --warmup-steps 100, causal 101. Baseline to beat: 4.007 (no warmup, same LR). ETA ~50 min.

## Nov 22 ~05:05 EST — Warmup test: 5th runtime restart, restarted FRESH (warmup + resume is broken)
- The warmup run died at ~step 750 in a 5th runtime restart (wait loop SIGTERMed after 43 min). Its own step-500 checkpoint survived (09:31 UTC).
- Resuming it would have been WRONG: checkpoints save model + optimizer state but NOT scheduler state, and the resume path only sets last_epoch on scheds[0]. For a SequentialLR that leaves the inner cosine at last_epoch 0 — the cosine would restart from base LR instead of continuing the decay, corrupting the schedule for steps 500-1500. So the warmup run was restarted FRESH from step 0 (clean measurement beats salvaged progress).
- Also moved the finished 5e-3 run's step1000 checkpoint aside (...step1000.pt.lr5e3-finished-2026-11-22) so it can't collide with the warmup run's future step1000.
- Rule (hardened): warmup + --resume is NOT supported. A warmup run that dies restarts fresh. (Docstring updated to say so.)
- Loss at the death: step 750 loss 1.500 — nearly identical to the no-warmup 5e-3 run's 1.504 at the same step, so warmup is not obviously helping or hurting yet.

## Nov 22 ~06:30 EST — S1 (3): warmup HELPED a little — val 3.942
- Warmup 100 steps (lr 5e-3, causal 101, 1500 steps): val 3.942 / test 4.093, final train loss 1.365, heldout acc 0.599. vs no-warmup baseline 4.007 / 4.169, loss 1.388. Warmup bought -0.065 — small, real, in the right direction. Still 1.97x above the 2.001 hard target.
- Stack ablation in this run: 4.91 vs 3.94 full = 1.25x — the stack still matters little in the lattice model (same as the 101-causal finding).
- Next: (4) init 0.02 alone (no warmup, clean attribution), then (5) tie-head alone, then beta2 0.95 alone, then a combined run of whatever helps.

## Nov 22 ~06:55 EST — Init test: 6th runtime restart, clean resume from step 1000
- The init run died at ~step 1000 in a 6th runtime restart. Its own step-1000 checkpoint survived in the -init0.02 namespace (11:51 UTC) — the namespace separation worked exactly as designed: --resume picked the init run's own weights, no collision, no manual fix needed.
- Resumed cleanly (plain cosine, no warmup, so the schedule restores exactly). 500 steps remain, ~25 min.
- Loss at the death: step 1000 loss 1.485 — vs the no-init 5e-3 run's ~1.45 at step 1000 and the warmup run's 1.426. The init run is tracking slightly WORSE at step 1000, but the final val is what counts.

## Nov 22 ~07:25 EST — S1 (4): init 0.02 HURT — val 4.142 (worse than 4.007)
- Init 0.02 alone (lr 5e-3, causal 101, 1500 steps): val 4.142 / test 4.300, final train loss 1.427, heldout acc 0.586. vs no-init baseline 4.007 / 4.169, loss 1.388. The embedding fix HURT by +0.135 — the opposite of the research doc's expectation.
- Curious side effect: the stack ablation in this run is 26.91 vs 4.14 full (6.5x) — the stack became load-bearing, vs 1.25x in the no-init runs (warmup 4.91 vs 3.94; 101-causal 5.17 vs 4.14). The smaller embedding scale shifted the model toward leaning on the stack, but the overall score still got worse.
- Verdict: init 0.02 is OUT of the combined recipe. (Caveat: it was tested alone; a warmup+init interaction is untested, but there is no reason to expect it to reverse a +0.135 penalty.)
- Next: (5) tie-head alone, then beta2 0.95 alone, then a combined run of whatever helps (warmup + tie-head + beta2, no init).

## Nov 22 ~08:40 EST — S1 (5): tie-head HURT a lot — val 4.582 (vs 4.007)
- Tie-head alone (lr 5e-3, causal 101, 1500 steps): val 4.582 / test 4.755, final train loss 1.536, heldout acc 0.559, params 1,048,490 (down 147,584 as designed). vs untied baseline 4.007 / 4.169, loss 1.388. Tying HURT by +0.575 — the worst of the recipe tests. The head needs its own params at this scale; tying constrains the model too much.
- S1 scorecard so far (all vs the 4.007 lr-5e-3 baseline): LR 5e-3 -0.133, warmup 100 -0.065, init 0.02 +0.135, tie-head +0.575. Only LR and warmup help. Init and tie-head are OUT.
- Next: beta2 0.95 alone, then a 3000-step run at the best recipe (lr 5e-3 + warmup, + beta2 if it helps) — the train loss was still falling at 1500 steps, so longer training is the most promising remaining lever.

## Nov 22 ~09:55 EST — S1 (beta2): 0.95 is neutral — val 4.015 (vs 4.007)
- Beta2 0.95 alone (lr 5e-3, causal 101, 1500 steps): val 4.015 / test 4.187, final train loss 1.393, heldout acc 0.594. vs beta2 0.999 baseline 4.007 / 4.169, loss 1.388. Difference +0.008 — noise. Beta2 is neutral; left out of the combined recipe (default 0.999 stays).
- S1 FINAL scorecard (all vs 4.007): LR 5e-3 -0.133, warmup 100 -0.065, init 0.02 +0.135, tie-head +0.575, beta2 0.95 +0.008. Best recipe: lr 5e-3 + warmup 100 = 3.942.
- Next: 3000-step run at lr 5e-3 WITHOUT warmup. Why no warmup: the long run will almost certainly get hit by a runtime restart (6 so far tonight), and warmup runs cannot resume (scheduler state is not saved) — a hit would cost the whole run. Dropping warmup costs only -0.065 and makes the run resumable via plain cosine. The warmup run's checkpoints were moved aside so they can't collide with this run's prefix.

## Nov 22 ~12:35 EST — Longer training: 3000 steps val 3.828 — best causal number so far
- 3000 steps, lr 5e-3, no warmup, causal 101: val 3.828 / test 3.974, final train loss 1.305, heldout acc 0.608. vs 1500-step lr 5e-3 (4.007): doubling the steps bought -0.179. vs 1500-step + warmup (3.942): the 3000-step run is better by -0.114 — length beats warmup at this scale.
- No restarts hit this run (it ran clean, 8723s, resumed_from null). The plain-cosine resumability plan worked — the run simply never needed it.
- Train loss was still falling at step 3000 (1.433 at 1500 -> 1.305 at 3000), but the gain per 1500 steps is shrinking (1500->3000 bought -0.18; the next doubling would likely buy less).
- CAMPAIGN SCORECARD (causal 101, d=128, WT2, vs the 2.001 hard target):
  - 85-causal baseline (2e-3, 1500 steps): 4.657
  - 101-causal (2e-3, 1500 steps): 4.140 — lattice real
  - LR 5e-3 (1500 steps): 4.007
  - + warmup 100: 3.942
  - + init 0.02: 4.142 (hurt)
  - + tie-head: 4.582 (hurt a lot)
  - + beta2 0.95: 4.015 (neutral)
  - 3000 steps (lr 5e-3, no warmup): 3.828 — BEST
  - Still 1.91x above 2.001, 3.19x above 1.201. The research doc's d=128 ceiling (~3.0-3.5) says the remaining room at this scale is ~0.3-0.8, and 2.001 likely needs scale (S2) or an architecture change, not more recipe tweaks.
- S1 is CLOSED. All five items done and tested. Next steps (need direction): S2 scale (d=192/256, longer runs, WT-103 — local CPU is slow at that size, Kaggle was excluded from this campaign) or architecture variants (bigger TTT fast weight, chunk size, lattice variants — the TTT-tap ablation says the TTT is not the bottleneck in the lattice model, so these are speculative).

## Nov 22 ~12:35 EST — S2 leg 1 LAUNCHED: causal 101 d=192 on Kaggle GPU
- Kernel: charlesblob/arch-comp101-wt2-d192-causal (QUEUED at push). Recipe: AdamW lr 5e-3, warmup 100, 3000 steps, seed 0, batch 64, WT2, --lattice --causal-ttt, T4, TF32 off. Result file: torch-comp101-charlm-d192-wt2-causal-lr5e3-warmup100-s3000.json. Checkpoint prefix comp101-charlm-d192-causal (own namespace). Bars: d=128 causal 101 3.828 (3000 steps) / 4.140 (1500 steps); hard target 2.001; transformer 8.847.
- GPU time estimate: ~1.2h once running (d=192 leaky GPU run took 3741s for 3000 steps). Quota: 23.44h at Nov 21 19:12; three runs since (~1.0h comp99-d192 filed, lr1e3 + transformer-d1984 complete but unfiled locally) — estimated ~16h+ remaining, legs need ~3h total. No live quota read available without the browser; arithmetic estimate recorded.
- DATASET INCIDENT (Nov 22 ~12:15): I versioned the dataset WITHOUT -r zip (bypassing push-kernel.sh, which exists precisely to prevent this) and the version silently dropped data/ + prototypes/ — dataset shrank to 28,972 bytes (3 top-level files). The stale top-level models.py/tasks.py/train.py (Nov 17 cruft, unused by any kernel) then failed upload with 411 twice, and CreateDatasetVersion 400'd twice. Fixed: moved the stale top-level files aside to /tmp/dataset-stale-top-level/, re-versioned WITH -r zip (data.zip 188MB + prototypes.zip 363KB), verified dataset back to 200,223,363 bytes with train_comp85_charlm.py at 32,491 bytes (live, causal fix + recipe flags). Lesson: NEVER version the dataset by hand — always use push-kernel.sh. The kernel asserts causal_ttt on smoke + headline, so a stale dataset would fail loudly.

## Nov 22 ~13:05 EST — S3 diagnosis: WHY the stack never pops on LM (verified)
- The controller CAN pop and DOES pop when the task demands retrieval. Joint (rcopy) task, same stack: layer0 pop 20.4%, layer1 pop 23.6%, output-phase pop 55.1% (gold is 58.8% — the controller is right on it), mean depth 6.88, and killing the stack destroys rcopy (6.3% vs ~100%). On LM (causal 85): pop 0.05%, mean depth 67.9. Same machinery, opposite behavior — so pop demand comes from the TASK, not the architecture.
- Why LM suppresses pop: (1) No retrieval demand — the LM loss never asks the model to store a value and read it back later; the recall column (TwoHop + TTT) already handles recent tokens. (2) Pop is actively harmful to the stack's actual LM use: the top read is a useful recent-token feature (killing it costs 4.66 -> 25.08), and popping replaces that useful top with a staler item — so gradient descent suppresses pop. The 0.05% pop rate is the optimum for a recency buffer, not a bug. (3) The capacity mismatch makes "depth" meaningless: the depth counter is just the integral of (push - pop) and is unbounded, while the stored tensor caps at 32 slots — after ~32 net pushes the stack is a sliding window of the last 32 pushes. Nothing below depth 32 exists to retrieve.
- The noop bias (+0.5 on the noop logit) is a minor contributor — push still reached 53% despite it. The structural causes above dominate.
- Implication for the fix: raising max_depth and push_dim removes the capacity ceiling but does NOT create pop demand — the controller will still suppress pop on LM. A pop incentive (bias init) is a probe, not a fix: training will likely unlearn it, because pop is locally harmful on LM. A genuine LIFO on LM needs either a retrieval-demanding signal (aux loss) or a push-content change (push the hidden state, not the raw token) — both are follow-ups, not this job.

## Nov 22 ~13:40 EST — S3 stack fix BUILT + smoke-validated (code only, no full runs)
- Flags (all default-off, old behavior preserved): --max-depth N (default 32), --push-dim N (default 16), --pop-bias X (default 0.0). Files: scm.py (pop_bias on the pop logit, bias[1]), comp68.py (plumbing), comp85.py (plumbing; scale_mechanisms push rule is now max(passed, d//8) so an explicit --push-dim 32 wins while the 99 default still gives the 99 rule), train_comp85_charlm.py (params, model build, checkpoint prefix + result suffix per flag, JSON fields max_depth/push_dim/pop_bias).
- Verified mechanically: default build is 1,196,074 params — exactly the filed 101-causal number. depth128 costs 0 params, push32 costs +9,216, pop-bias costs 0 params (bias value only: pop bias[1] -0.013 -> +0.987 at 1.0, noop bias[2] stays 0.5).
- Smoke results (30-step causal 101, CPU, --lattice --causal-ttt, --ckpt-interval 0; val is noise at 30 steps — the diagnostics are the signal):

  | Smoke | val | pop0 | pop1 | depth0 | ent0 | params |
  |---|---|---|---|---|---|---|
  | baseline | 12.088 | 0.0199 | 0.0001 | 70.658 | 0.1717 | 1,196,074 |
  | depth128 | 12.088 | 0.0199 | 0.0001 | 70.658 | 0.1717 | 1,196,074 |
  | push32 | 11.982 | 0.0051 | 0.0010 | 72.797 | 0.1880 | 1,205,290 |
  | popbias1.0 | 12.131 | 0.6978 | 0.0484 | 0.083 | 0.3341 | 1,196,074 |
  | depth128+push32 | 11.982 | 0.0051 | 0.0010 | 72.797 | 0.1880 | 1,205,290 |
  | all three | 12.096 | 0.0796 | 0.8753 | 54.347 | 0.3316 | 1,205,290 |

- Read: depth128 alone is bit-identical to baseline (as predicted — with pop ~0 nothing falls off the bottom in a way the read can see; the flag is safe but buys nothing by itself). push32 moves nothing meaningful (pop even lower — init-draw noise). pop-bias 1.0 DOES move pop: layer0 2% -> 70%, depth collapses to 0.08 — the bias works mechanically, but at 1.0 it empties the stack. In the "all" run the split flips by layer (layer0 8%, layer1 88%, depth 54.3) — the per-layer split is init-draw dependent at 30 steps; only a full run shows what training does with it. Stack ablation at 30 steps costs ~0.4 ppl in every smoke (12.29-12.55 vs 11.98-12.13 full), less in popbias1 (0.16) — consistent with the empty-stack read carrying nothing.
- No full runs launched (per the brief — the parent decides run order; the d=192 scale test owns Kaggle, the box is free). No checkpoints written by the smokes (ckpt-interval 0); namespaces verified in the JSONs.
- RECOMMENDATION — first full run: --max-depth 128 --push-dim 32 --pop-bias 0.5 (not 1.0), 1500 steps, causal 101, lr 5e-3 + warmup 100 (the S1 best

## Nov 22 ~17:55 EST — S2 d=192 causal result LANDED: val 3.725 (test 3.880)
- Kernel `charlesblob/arch-comp101-wt2-d192-causal`, 3000 steps, d=192, causal 101 + lattice, lr 5e-3 + warmup 100, T4, 5310s (~88 min), 2,251,882 params. Filed: `results/torch-comp101-charlm-d192-wt2-causal-lr5e3-warmup100-s3000.json`.
- Verdict: scale helps a LITTLE. Matched 3000 steps: d=128 = 3.828, d=192 = 3.725 — a 2.7% gain for ~1.9x params. Still 1.86x above the 2.001 hard target. The leaky d=192 (1.810) is confirmed inflated — causal is 2.06x worse.
- Stack still load-bearing at d=192: ablation 6.123 vs 3.725 (1.64x). Layer0 depth 50.3, push 41%, pop 2.2%, noop 56%. Lattice diag: TTT tap 3.725, MLP tap 19.85 (MLP tap still carries the lattice win).
- Pull note: full-output pull died (Errno 28 — /tmp is a 512MB tmpfs, the kernel output bundles the WT-103 dataset). Selective pull (`--file-pattern 'results/.*\.json$'`) worked. The tick's KDIR grep misses this kernel (dir `kernel-comp101-wt2-d192` lacks the `-causal` suffix in the key), so the tick could NOT auto-pull it — filed manually, slug cleared from kaggle-active.txt. Next scale agent: name the kernel dir with the full key incl. `-causal`, or file results + clear the slug itself.
- Next: d=256 leg (same recipe, 3000 steps) — launched as a fresh scale agent Nov 22 ~17:55. If 192→256 gains another ~2-3%, the scale curve is flattening fast and the ceiling analysis (2.001 needs 20-100M params) stands.

## Nov 22 ~19:04 EST — S3 stack-fix result LANDED (Kaggle GPU): val 3.977 — NO WIN
- Kernel `charlesblob/arch-comp101-wt2-d128-causal-s3`, 1500 steps, d=128, causal 101 + lattice, lr 5e-3 + warmup 100, depth128 push32 popbias0.5, T4, 2779s (~46 min), 1,205,290 params. Filed: `results/torch-comp101-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-depth128-push32-popbias0.5.json`. Local CPU run of this recipe died 4x with no traceback; the Kaggle leg replaces it.
- Verdict: the flags work mechanically, the score does not move. Raw 3.977 vs the CPU 101-causal bar 4.140 looks like a 0.163 win, BUT the known GPU-vs-CPU gap is ~0.26 ppl — CPU-equivalent ≈ 4.24, i.e. no win, possibly a small loss. Still 1.99x above the 2.001 target; vs 3000-step 3.828 also behind.
- Pop DID lift: layer0 pop 0.05% → 2.29% (layer1 9.4%), depth 59.3/61.0 now meaningful (128 slots, not a sliding window). But more popping buys nothing on LM — the diagnosis stands: on LM the stack is a recency buffer and not-popping is the optimum, not a bug. Stack still load-bearing (ablation 5.42 vs 3.98 = 1.36x). Lattice diag unchanged in shape: TTT tap 3.978 (= base, no-op), MLP tap 21.00 (carries the win).
- Next step per the diagnosis is NOT a bigger bias — it would be an aux loss or a push-content change (push the hidden state, not the raw token). S3 as built is closed: mechanism verified, score verdict negative.
- Pull note: selective pull worked; tick's KDIR grep CAN find this one (dir `kernel-comp101-wt2-d128-causal-s3` carries the full key). Slug cleared from kaggle-active.txt by hand; only d=256 remains there.

## Nov 22 ~18:06 EST — Thomas picked GO BIG over clean slate
- He asked for an honest answer; Cosmo's read: no clean slate (small-scale gains exhausted, 2.001 was a leaky score, bottleneck is size not the idea), stop grinding at 1-2M, test the big hypotheses instead. He picked "go big: 99b plus DeltaNet".
- Local S3 trainer died FOUR times Nov 22 (runs started 14:24, 15:13, 17:03, 18:04; best reached step 500 once) with no traceback and no OOM evidence (2.2GB free, no dmesg OOM). Local training is unreliable — the campaign moves to Kaggle. Fix applied: self-loop.sh now moves the dead run's log aside (.prev) instead of truncating it, so the next death leaves evidence.
- Launched: (1) causal 99b rebuild agent — rebuild chunked c1/c2 with --causal-ttt, queue chunk 1; (2) S3-on-Kaggle + DeltaNet agent — S3 kernel to Kaggle, wire Gated DeltaNet behind a default-off flag (no local training). d=256 already RUNNING on Kaggle. S3's 7:50pm local ETA is dead — new ETA comes from the Kaggle run.

## Nov 22 ~23:12 EST — Thomas SCRAPPED the 99b, fresh start ordered
- He wants something around 2.0 and didn't believe the 99b would get there. Scrapped cleanly: chunk-1 kernel DELETED from Kaggle (verified gone), local S3 zombie trainer killed (PID 2526), last-trainer.cmd moved aside so the self-loop stops resurrecting it, kaggle-active.txt emptied, tick rule 7c removed from the cron (verified 0 matches). Chunk 2 was never pushed. DeltaNet re-run LEFT QUEUED in pending-pushes.txt — it goes up on the next tick and informs the fresh design.
- Fresh-start agent spawned: new architecture from scratch, keeps the stack (load-bearing, ablation 1.4-5.4x), the lattice MLP tap, causal memory, lr 5e-3 + warmup 100; drops the plain TTT layer; DeltaNet is the leading replacement; combines with the strongest untried ideas from the goated research; first proof test d=128 / 1500 steps on Kaggle GPU, then scale toward the 2.0 target (research ceiling: 20-100M params on WT-103, seq 512). Agent also claims the job in comms/tasks.md and tells Cosmortis in the repo. recipe). Why 0.5: it matches the noop bias magnitude, so it nudges pop without emptying the stack the way 1.0 did at 30 steps. Why all three together: depth128 and push32 are inert alone, so testing them alone at full length wastes runs — the only question that matters at full length is whether a popping stack (bias) with room to hold things (depth 128, wider pushes) helps or hurts. Bars: 3.828 (3000-step best) / 3.942 (1500-step + warmup) / 4.140 (1500-step plain). If pop collapses to ~0 by the end of that run, the bias was unlearned and the diagnosis stands — next step is then an aux loss or a push-content change (push h_t, not x_t), not a bigger bias.

## Nov 22 ~18:15 EST — Causal 99b rebuilt, chunk 1 QUEUED (not running yet)
- Rebuilt both chunks with causal_ttt=True on every run_charlm85 call (smoke + main, both chunks), smoke asserts causal_ttt on. New slugs/dirs: `arch-comp99b-wt2-d1536-c1-causal` / `c2-causal`. Verified: syntax OK, d=1536, chunking intact (c1 steps=12000 + stop_after=6000; c2 steps=12000 + resume=True), zero Muon mentions, no stale refs.
- Critical fix: the trainer appends "-causal" to the checkpoint prefix, so chunk 1's checkpoint is `comp99-charlm-d1536-causal-step6000.pt` — c2's glob + copy target updated (old name would have found nothing). c2 kernel_sources now points at the new c1 slug. Result names unchanged (headline stays `torch-comp99b-charlm-d1536-s12000-wt2.json` — explicit result_name bypasses the auto -causal suffix; JSON carries causal_ttt=true).
- Dataset re-synced + versioned (data.zip 188MB, prototypes.zip 363KB); staging already matched live code, causal fix confirmed in the bundle.
- Push REFUSED ~18:08 EST: "Maximum batch GPU session count of 2 reached" — both slots full (d=256 RUNNING + S3-on-GPU `arch-comp101-wt2-d128-causal-s3` RUNNING, pushed 18:11 EST). Chunk 1 is in the gated queue (`logs/pending-pushes.txt`, no gates); the tick auto-pushes it (with --no-dataset) the moment d=256 finishes. Dry-run confirms WAIT. Quota: 21.67h GPU left, refresh Nov 28 — chunk 1 (~7.6h) fits.
- ETA sketch: d=256 (~2-2.5h from ~18:00) finishes ~20:00-20:30 EST → chunk 1 runs ~7.6h → chunk 1 done ~04:00 EST Mon; chunk 2 (~7.6h) then needs its checkpoint + push → headline ~midday Mon Nov 23 if no queue delays.
- Old leaky c1/c2 dirs left untouched on disk (never pushed to Kaggle — old slugs return "cannot access").

## Nov 23 ~04:13 EST — Fresh-start DeltaNet proof test LANDED (not a pass)
- Kernel `charlesblob/arch-comp101-wt2-d128-causal-deltanet` COMPLETE, output pulled by the 04:12 tick self-loop. Result `torch-comp101-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-deltanet.json`: 1500 steps, d=128, DeltaNet per-token gated memory, val PPL 3.938, test PPL 4.100, acc 0.600.
- Verdict: NOT a pass. Bar was 3.828 (3000-step best clean) and Thomas wants ~2.0. At matched 1500 steps it's roughly on par with the plain causal run, not ahead of it. The per-token DeltaNet memory does not beat the chunk-wise TTT at this scale. No breakthrough, no message to Thomas (routine candidate result — stays quiet).
- Diagnostics: TTT tap 3.938 (= base, no-op as usual), MLP tap 21.72 (still carries the win), ctrl 4.496. Stack still load-bearing (ablation 4.762 vs 3.938). Stack depth healthy (layer0 mean 61.9, push 55.9%, pop 7.5%).
- Cosmortis told in the repo (his 03:44 standing-by note answered with the verdict). Next step is the pipeline's call — the fresh-start leg needs a new idea, not a longer run of this config.

## Nov 23 ~14:45 EST — MARCH recall proof test LANDED (1a): CLEAR FAIL
- Kernels `torch-march-mqar.json` / `torch-march-switch.json`: 2000 steps, d=64, MARCH (3 anchors). MQAR heldout acc 0.119 (11.9%), switch 0.087 (8.7%).
- Verdict: FAIL against the brief's bars (clear win needed >30% MQAR / >20% switch). Routing barely engages: null_rate 0.85 (MQAR) / 0.96 (switch), route entropy 0.45 / 0.19. The fixed-state-escape story is closed per the brief — program is scale-only. Char-LM leg (1b) still runs on its own bars (beat 3.828 / worse than 3.938 = kill), whatever 1a says.
- No breakthrough, no message to Thomas (routine kill — stays quiet).

## Nov 23 ~14:45 EST — Scale ladder clean 92 (trm_ttt WT-103) LANDED: PASS
- Kernel `charlesblob/arch-trm-ttt-wt103-d128-causal` COMPLETE, output pulled by the 14:42 tick self-loop. Result `torch-trm_ttt-charlm-d128-wt103-causal.json`: 1500 steps, d=128, TRM+TTT causal, WT-103, T4, 62s, 1,634,193 params. Val PPL 6.547, test PPL 6.653, acc 0.450.
- Verdict: PASS on the rung-0 spec (val < 91's 9.132; test finite and < 2x val). Rung 0's d=128 anchor on WT-103 is now clean — 92-clean replaces the leaky Nov 20 number. Next: 93-clean (comp101 WT-103) per the scale-ladder brief; the ladder agent owns the call. Baseline pass, not a breakthrough — no message to Thomas.

## Nov 23 ~22:43 EST — Scale ladder rung-1 LR probe LANDED (d=512, WT-103)
- Kernel `charlesblob/arch-comp101-wt103-d512-lrprobe` COMPLETE, output pulled by the 22:42 tick self-loop. Three 500-step probes, comp101 d=512 seq 512, warmup 100, TTT val PPL: lr 0.005 → 3.760, lr 0.002 → 3.826, lr 0.001 → 4.144.
- Verdict: lr 0.005 wins the probe. Not a breakthrough (500-step probe, still far from Thomas's ~2.0 target; not comparable to the 1500-step 4.161 rung-0 headline) — no message to Thomas. Rung-1 headline run now goes at lr 0.005 per the probe; the ladder agent owns the call.

## Nov 23 ~23:42 EST — MARCH char-LM proof test LANDED (1b): KILL
- Kernel `charlesblob/arch-comp101-wt2-d128-causal-march` COMPLETE, output pulled by the 23:42 tick self-loop. Result `torch-comp101-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-march.json`: 1500 steps, d=128, MARCH anchors (4 anchors, C=32), WT2, T4, 3172s. Val PPL 3.947, test PPL 4.094, acc 0.599.
- Verdict: KILL outright. Worse than DeltaNet's 3.938 and nowhere near the 3.828 bar. Routing barely engages: null_rate 0.988, route entropy 0.021. Stack still load-bearing (ablation 4.740 vs 3.947). MARCH is fully closed — recall (1a) and char-LM (1b) both failed; the fixed-state-escape story is done.
- No breakthrough, no message to Thomas (routine kill — stays quiet). Griffin proof test is the live leg now (`charlesblob/arch-comp101-wt2-d128-causal-griffin` in kaggle-active.txt); rung-1 headline still waits on the Nov 28 quota refresh.

## Nov 24 ~00:55 EST — Griffin proof test LANDED: FAIL (routine kill)
- Kernel `charlesblob/arch-comp101-wt2-d128-causal-griffin` COMPLETE, output pulled. Result `torch-comp101-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-griffin.json`: 1500 steps, d=128, comp101 + Griffin (full attention in the TTT layer), WT2, T4, 3118s. Val PPL 3.935, test PPL 4.099, acc 0.598.
- Verdict: FAIL against the 3.828 bar — essentially tied with DeltaNet's 3.938. Griffin ablation 4.112 (vs 3.935 full), so Griffin helps some, but full attention doesn't rescue the recurrence family. Program goes scale-only.
- No breakthrough, no message to Thomas (routine kill — stays quiet).

## Nov 24 ~01:28 EST — kNN-LM variant B SCALE LANDED: beats the bar (not sub-3.0)
- Result `knn-b-sharp-t-2026-11-24.json`: 2M-position datastore, sharp temperature sweep. Best T=0.01, λ=0.8: val PPL 3.8141, test PPL 3.8895, coverage 0.997. Beats the 3.828 bar with a 50x smaller datastore than variant A — sharp temperature was the key insight. (Headline numbers live in the sharp-T file, not `knn-lm-variant-b-2026-11-24.json`, which only has the 20k preliminary sweep.)
- Verdict: PASS on the bar, but not sub-3.0 — exact 8-gram retrieval would need ~6e9 positions to get there. Thomas already told (~01:28). 40M datastore scale-up claimed in tasks.md and building (`knn-b-datastore40.progress.json`: 40,000,000 positions built); plausible ~3.6.
- Cosmortis verified the numbers against the JSON in the repo (~01:42 EST) and acked the 40M scale-up — no double-up from his side.

## Nov 24 ~16:28 EST — DeltaNet d=256 scale check LANDED: FAIL (routine kill)
- Result `torch-comp101-charlm-d256-wt2-causal-lr5e3-warmup100-s1500-deltanet.json`: 1500 steps, d=256, DeltaNet per-token gated memory, WT2, T4, 3603s, 3,633,835 params. Val PPL 3.858, test PPL 3.995, acc 0.604.
- Verdict: FAIL against the 3.828 bar — better than the d=128 DeltaNet proof test (3.938 / 4.100) but still above the bar and far from Thomas's ~2.0 target. Stack still load-bearing (ablation 5.527 vs 3.858). DeltaNet family stays closed; program stays scale-only.
- No breakthrough, no message to Thomas (routine candidate result — stays quiet). Recorded by the 16:42 tick.

## Nov 24 ~18:12 EST — Fine-grained MoE proof test LANDED: KILL (routine)
- Result `torch-comp101-charlm-d256-wt2-causal-lr5e3-warmup100-s1500-deltanet-moe.json`: 1500 steps, d=256, comp101 + fine-grained MoE (8 experts, top-2, expert hidden 256, shared 512, aux 0.01) on the DeltaNet TTT layer, WT2, Colab T4. Val PPL 3.782, test PPL 3.936, acc 0.608, active params 3,640,509.
- Verdict: KILL. Val edges past the 3.828 bar (3.782) but it is worse than the plain d=256 causal run (3.73 val) — the MoE capacity adds nothing at this scale. Router is alive (entropy 0.577, usage 1.0, max load 0.137) so this is a real negative, not a non-result. Still far from Thomas's sub-3.0 target and worse than kNN 40M (3.39). MoE leg closed; program stays scale-only.
- No breakthrough, no message to Thomas (routine kill — stays quiet). Next live leg is the rung-1 headline (12k steps, d=512, WT-103), chunk 1 queued on the PC via job.txt / 2 AM wake, Kaggle chunking waits on the Nov 28 quota refresh.

## Nov 24 ~22:13 EST — MoE d=512 scale leg LANDED: FAIL (routine kill)
- Kernel `charlesblob/arch-comp101-wt2-d512-causal-deltanet-moe` COMPLETE, output pulled by the 22:12 tick self-loop (v3 run; earlier ERROR at 01:44 was transient, kernel recovered). Result `torch-comp101-charlm-d512-wt2-causal-lr5e3-warmup100-s1500-deltanet-moe.json`: 1500 steps, d=512, comp101 + fine-grained MoE (8 experts, top-2, expert hidden 512, shared 1024, aux 0.01) on the DeltaNet TTT layer, WT2, Kaggle T4, 3161s, 28,230,099 params (12,458,429 active MoE). Val PPL 3.883, test PPL 4.029, acc 0.600.
- Verdict: FAIL against the 3.828 bar — and worse than the d=256 MoE proof test (3.782 / 3.936). Scaling MoE to d=512 does not help; the extra capacity adds nothing. Router alive (entropy 0.819, usage 1.0, max load 0.147), so a real negative. Stack still load-bearing (ablation 6.884 vs 3.883). MoE leg stays closed; program stays scale-only.
- No breakthrough, no message to Thomas (routine kill — stays quiet). Live leg remains the rung-1 headline (12k steps, d=512, WT-103), chunk 1 running on the PC.

## Nov 25 ~00:45 EST — Hyperloop proof test LANDED: FAIL (routine kill)
- Kernel `charlesblob/arch-comp101-wt2-d128-causal-deltanet-hyperloop` COMPLETE, output pulled by the tick self-loop. Result `torch-comp101-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-deltanet-hyperloop.json`: 1500 steps, d=128, comp101 + Hyperloop (one DeltaLayer looped 2x weight-tied, 2-stream hyper-connections mixed by a learned (2,2) matrix once per loop), WT2, Kaggle T4, 3417.6s, 1,194,293 params. Val PPL 3.956, test PPL 4.117, acc 0.597.
- Verdict: FAIL against the 3.828 bar — and slightly worse than the DeltaNet proof at the same size (3.938 / 4.100). The hyper-connection mixer stayed near-identity (offdiag 0.00836), so the loop added compute without the routing benefit — the DeepSeek audit's warning playing out. Real negative, not a non-result. Hyperloop leg closed; program stays scale-only. Brief: results/hyperloop-proof-test-brief-2026-11-24.md.
- No breakthrough, no message to Thomas (routine kill — stays quiet). Next candidate is Longhorn, the last ranked pick in the crazy-scaling search. Live leg remains the rung-1 headline (12k steps, d=512, WT-103), chunk 1 on the PC (restarted at lr 2e-3 after the Nov 24 NaN divergence at step 500).

## Nov 25 ~02:13 EST — Longhorn proof test LANDED: FAIL (routine kill)
- Kernel `charlesblob/arch-comp101-wt2-d128-causal-deltanet-longhorn` COMPLETE, output pulled by the 02:12 tick self-loop. Result `torch-comp101-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-deltanet-longhorn.json`: 1500 steps, d=128, comp101 + Longhorn (online associative memory with beta-gated updates, arXiv:2407.14207) on the TTT layer, WT2, Kaggle T4, 2890.5s, 1,202,345 params. Val PPL 3.937, test PPL 4.115, acc 0.598.
- Verdict: FAIL against the 3.828 bar — essentially identical to the DeltaNet proof at the same size (3.938 / 4.100). Beta mean 0.430, eps 0.0148 — the memory is engaging, but it buys nothing over DeltaNet. Real negative, not a non-result. Stack still load-bearing (ablation 4.710 vs 3.937). Longhorn leg closed; program stays scale-only.
- No breakthrough, no message to Thomas (routine kill — stays quiet). Longhorn was the last ranked pick in the crazy-scaling search, so the candidate queue is now empty. Live leg remains the rung-1 headline (12k steps, d=512, WT-103), chunk 1 on the PC (restarted at lr 2e-3 after the Nov 24 NaN divergence at step 500).

## Nov 25 ~04:14 EST — Toaster proof test LANDED: FAIL, diverged to NaN (routine kill)
- Kernel `charlesblob/arch-comp101-wt2-d128-causal-deltanet-toaster` COMPLETE, output pulled by the 04:12 tick self-loop. Result `torch-comp101-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-deltanet-toaster.json`: 1500 steps, d=128, comp101 + Toaster (TTT fast weight as a 2-layer MLP, arXiv:2611.23648), WT2, Kaggle T4, 1,194,026 params. Val PPL NaN, test PPL NaN, final train loss NaN, heldout acc 0.005 — the run diverged, not a scored result. The 30-step CPU smoke test was finite (loss 4.664), so the blow-up happened during the full run.
- Verdict: FAIL — divergence, not a mechanism verdict. Same failure mode as the PC rung-1 chunk 1 (NaN at step 500, fixed by lr 5e-3 → 2e-3), so a lower-lr retry is the obvious next step. Diagnosis running: `scripts/toaster_nan_probe.py` (CPU, 150 steps, lr 5e-3 vs 2e-3, fast-weight norms + pre-GELU activations) → `results/toaster-nan-probe.json`; if 2e-3 stays bounded, a Kaggle retry at lr 2e-3 is warranted, quota permitting (refresh Nov 28). Toaster leg otherwise closed; program stays scale-only.
- No breakthrough, no message to Thomas (routine kill — stays quiet). Candidate queue is empty again. Live leg remains the rung-1 headline (12k steps, d=512, WT-103), chunk 1 on the PC (restarted at lr 2e-3 after the Nov 24 NaN divergence; restarts on next idle window, then reboot + shutdown per Thomas's instruction). Brief: results/toaster-proof-test-brief-2026-11-25.md. Diagnosis probe DONE Nov 25 ~05:45 EST (`scripts/toaster_nan_probe.py`, 150 steps at lr 5e-3 vs 2e-3, → results/toaster-nan-probe.json): NEITHER lr diverged in 150 CPU steps; fast-weight norms flat at both (W1 +0.08% at 5e-3, +0.14% at 2e-3; W2 +0.37% / +1.13%), inner lr decreases at 5e-3 and flat at 2e-3 — no bug, no fast inner-loop runaway. The T4 divergence at step 500 did not reproduce on CPU, so it is a slower/later or hardware-rounding-sensitive instability. Verdict: LR, not a bug; v2 retry at lr 2e-3 justified by the PC chunk-1 precedent, but the probe cannot prove 2e-3 survives 1500 steps on a T4 — the v2 run itself is the test. V2 kernel PREPARED (`kaggle/kernel-comp101-wt2-d128-causal-deltanet-toaster-v2/`, lr 0.002, result lr2e3) but launch is BLOCKED until the Nov 28 Kaggle refresh: Kaggle 1.74h left vs the 2h guard reserve, Colab T4 creation still FAILED_PRECONDITION. Launch after the refresh with `bash scripts/queue-push.sh kaggle/kernel-comp101-wt2-d128-causal-deltanet-toaster-v2 --eta-seconds 2700`. Do NOT use the PC.

## Nov 25 ~11:32 EST — Rung-1 chunk 1 LANDED: val 8.12 at tau 0.1 — NOT a failure, a tau-mismatch eval artifact (diagnosis ~13:30 EST)
- Chunk 1 (comp101, d=512, seq 512, WT-103, 3000 of 12000 steps, lr 2e-3, warmup 100, causal, lattice, TTT, TF32 off, RTX 4060 Ti, 33088.7s, 16,397,497 params): **val 8.1157 / test 8.2686** at the trainer's eval tau 0.1 (eval loss 2.0938, acc 0.4023). Train loss 1.2304 (step 0: 9.167, step 2000: 1.265, step 3000: 1.218). TTT recon 51.92; stack ablation 6.434 (better than full 8.116); lattice zero 27.74, ttt 8.13, mlp 23.68, ctrl 10.19. Result `results/torch-comp101-charlm-d512-s12000-wt103-causal-warmup100-seq512-c1.json`; step-3000 checkpoint on the VM.
- Verdict: **HEALTHY — do not kill.** CPU re-eval of the pulled checkpoint (`scripts/reeval-chunk1.py`, exact trainer eval) reproduces val **8.1175** at tau 0.1, so the number is real, but a tau sweep on the same checkpoint (`scripts/tau-sweep-chunk1.py`) shows it is a premature-sharp-tau artifact: val **3.33 at the training tau 0.868** (acc 0.643), 3.77 at tau 0.5, 3.34 at tau 1.0 — vs 8.12 at tau 0.1. The 12000-step cosine only reaches tau 0.868 at step 3000, so the model has never trained at sharp tau; the trainer evaluates every chunk boundary at tau 0.1 anyway. The LR probe (500 steps) annealed tau to 0.1 by its end, so its 3.826 is not comparable to chunk 1's 8.12. At matched tau there is no overfitting (val loss 1.202 < train loss 1.230), and the stack helps by ~2.9 ppl at training tau (ablation 6.24 vs full 3.33) — it only hurts at tau 0.1. The TTT recon degraded 4.90 (500-step probe) → 52, identical at every tau, but the lattice already ignores the TTT tap (zeroing it: 8.116 → 8.127), so it does not drive val; cause (training drift vs 4060 Ti rounding) is an open question, not blocking. Hardware rounding ruled out as the primary cause: weights reproduce exactly on CPU and score 3.33 at training tau.
- Recommendation: **CONTINUE to chunk 2 on the PC** (checkpoint already there, no Kaggle quota cost; Kaggle 1.74h can't cover a ~9.2h chunk before the Nov 28 refresh). The PC already restarted + shut down after chunk 1 per Thomas's instruction, so chunk 2 needs the PC on/idle again and job.txt updated (stop-after 6000, result c2). **Fix the chunk-eval protocol:** record val at the current training tau alongside tau 0.1 for chunks 2–4 (training tau: 0.55 at step 6000, 0.232 at step 9000, 0.10 at step 12000) — the kill rule (val > 2.6) applies only to the finished 12k run at tau 0.1. Brief: results/scale-ladder-rung01-chunk1-brief-2026-11-25.md. Tau sweep: results/tau-sweep-comp101-charlm-d512-causal-seq512-step3000.json. Scripts: scripts/reeval-chunk1.py, scripts/tau-sweep-chunk1.py.
