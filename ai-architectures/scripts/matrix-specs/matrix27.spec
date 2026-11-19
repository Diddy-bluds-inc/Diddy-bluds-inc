LOG: matrix27
# Matrix 27 — built on the 81 findings (DESIGNED Nov 19, 2026; NOT RUN)
# 81 is the run's best all-rounder: joint PASS both seeds at d=64 and
# d=128 (MQAR ~91%, rcopy 100%, parity 100%), WT2 val ppl 4.69 / test
# 4.89 vs transformer 8.85/8.95, trailing TRM+TTT (2.86/2.94).
# Two WT2 findings shape this matrix: (1) the stack is load-bearing
# on real text (ablated 27.05 vs 4.69); (2) it barely pops on text
# (push ~53%/45%, pop ~0.1%, mean depth 68/57) — a growing memory,
# not a balanced stack. Plus 81 carries ~26% more params than the
# transformer in the WT2 test (876,841 vs 693,121), so a param-matched
# rematch is owed.
# Order: 85 (hybrid) -> 86 (rematch) -> 87 (balanced stack).
# Trainers for 85/87 are BUILT per candidates/85 + 87 specs before
# their entries run (build steps are ECHOed, not commands, so a
# dry-run never pretends a missing trainer exists). 86 reuses the 81
# trainers at d_shrunk. WT2 probes are Kaggle-track (T4, TF32 off),
# same eval as the 81 probe; their kernel builds are ECHOed here and
# run via kaggle/push-kernel.sh, NOT through this runner.
# Bars are written in the candidate specs BEFORE any run (falsifier
# discipline): joint = 59's falsifier verbatim; WT2 bars per candidate.
# Estimates: joint headlines ~3000 s CPU each (81's number) — the
# runner routes >~90 min to GPU unless --force-cpu. NOTE: the
# estimator uses MAX recorded s/step and overstates comp81_joint
# ~9.5x (17.22 vs the recorded ~1.8 s/step: the d=128 seed-0 joint
# took 3688 s for 2000 steps). The 86 joint guard is CPU-decidable
# by recorded history — same overstatement pattern matrix25 noted
# for the comp68 gate. Do NOT let the GPU-route stop block the 86
# guard; re-run with --force-cpu when it is reached.
ECHO: == MATRIX 27: 85 stack+TTT hybrid ==
ECHO: BUILD FIRST per candidates/85-stack-ttt-hybrid.md: comp85.py + train_comp85_joint.py (81 joint + TTT layer in recall column) + train_comp85_charlm.py. Param ceiling <= 1.1M, recorded before running.
ECHO: 85 joint bars: 59 falsifier verbatim (rcopy >= 90%, MQAR > 46.7%, parity 100% at 16/32/64, sweep >= 40% at 64, ablations clean)
$PY train_comp85_joint.py --steps 200 --seed 1
GUARD: torch-comp85-joint-seed1.json :: $PY train_comp85_joint.py --steps 2000 --seed 1 --resume --ckpt-interval 500
ECHO: 85 WT2 probe (Kaggle track): kernel-comp85-wt2-d128, 1500 steps seed 0, same eval as 81 probe. Bars: val ppl <= 3.50 AND stack-ablated val ppl >= 2x intact. Build the kernel from train_comp85_charlm.py; push via kaggle/push-kernel.sh.
ECHO: == 86 param-matched 81 rematch ==
ECHO: BUILD FIRST per candidates/86-param-matched-81-rematch.md: train_comp86_charlm.py (81 charlm trainer, d parameterised). d_shrunk set from the param count to 693,121 +/- 1% (estimate d~112); record the exact count before running.
ECHO: 86 joint guard (reuses train_comp81_joint.py at d_shrunk): 59 falsifier verbatim, seed 1
$PY train_comp81_joint.py --d 112 --steps 200 --seed 1
GUARD: torch-comp81-joint-d112-seed1.json :: $PY train_comp81_joint.py --d 112 --steps 2000 --seed 1 --resume --ckpt-interval 500
ECHO: 86 WT2 probe (Kaggle track): kernel-comp86-wt2-d128, 1500 steps seed 0, same eval as 81 probe. Bars: val ppl < 8.847 AND stack-ablated val ppl >= 2x intact.
ECHO: == 87 balanced stack ==
ECHO: BUILD FIRST per candidates/87-balanced-stack.md: train_comp87_charlm.py (81 charlm trainer + depth budget above 16 + push cost 0.01, charlm-only). Joint headline reuses train_comp81_joint.py verbatim (pressures are charlm-only).
ECHO: 87 joint: NO RE-RUN — the pressures are charlm-only, so the joint headline IS 81's joint verbatim (already passed both seeds at d=64 and d=128). The joint legs are satisfied by 81's result, not re-proven; the WT2 probe is the test.
ECHO: 87 WT2 probe (Kaggle track): kernel-comp87-wt2-d128, 1500 steps seed 0, same eval as 81 probe. Bars: val ppl <= 4.69 AND mean depth <= 32 AND pop >= 5% AND push >= 10% AND stack-ablated val ppl >= 2x intact.
ECHO: == MATRIX 27 DONE (design) — results go in results/matrix27-section.md ==
