LOG: matrix28
# Matrix 28 — built on the 85 findings (DESIGNED Nov 19, 2026; NOT RUN)
# 85 is the run's new all-rounder + LM crown: joint PASS seed 1
# (rcopy 100%, MQAR 89.77%, parity 100%, sweep 61.94% at 64) and
# WT2 val ppl 2.26 / test 2.34 vs TRM+TTT 2.86/2.94 and transformer
# 8.85/8.95. Stack still load-bearing in the hybrid (ablated 10.03,
# 4.43x) and it actually pops on text now (5.8%/6.5% vs 81's ~0.1%).
# 86 hardened 81's fairness claim (4.86 at equal params); 87 killed
# the stack-balancing line (growing memory was never the bottleneck).
# Order: 88 (scale) -> 89 (second seed) -> 90 (param-matched 85).
# *** DO NOT LAUNCH THIS SPEC UNTIL THOMAS DECIDES THE 88 QUESTION ***
# 88 is blocked on an open question: Option A (WikiText-103, harder
# data) vs Option B (WT2 scale-up, d=192 / 3000 steps). WT-103 is NOT
# available: no data in data/ (only tiny-shakespeare + wikitext2-raw-v1),
# the charlm pipeline only supports tiny|wikitext2 and asserts vocab
# 1153, and NO transformer or TRM+TTT WT-103 baseline exists in the
# run — Option A needs a loader build + TWO baseline probes before
# 85's probe means anything. Option B needs no new code. The 88
# entries below are ECHO-only (blocked); the option commands are
# comments, not runnable lines. 89/90 are fully designed and runnable
# but MUST NOT be launched out of order ahead of the 88 decision —
# launch the whole spec only after Thomas picks.
# Bars are written in the candidate specs BEFORE any run (falsifier
# discipline): joint = 59's falsifier verbatim; WT2 bars per candidate.
# 90's d_shrunk=100 is already computed from the param count (693,454
# = 100.05% of 693,121 — the UNIQUE in-bar width; d=96 is -6.1%,
# d=104 is +6.3%). 88 Option B d=192 = 2,019,818 params (computed).
# WT2 probes are Kaggle-track (T4, TF32 off), same eval as the 85
# probe; their kernel builds are ECHOed here and run via
# kaggle/push-kernel.sh (with -r zip so data/ + prototypes/ are
# included), NOT through this runner.
# Estimates: joint headlines ~3000-3700 s CPU each (85/86's numbers)
# — the runner routes >~90 min to GPU unless --force-cpu. NOTE: the
# estimator uses MAX recorded s/step and overstates comp85_joint
# ~9.5x (same pattern as comp81_joint in matrix27.spec). Joint
# headlines estimated over ~90 min are CPU-decidable by recorded
# history — re-run with --force-cpu when reached. Do NOT let the
# GPU-route stop block them. Close calls get decided on CPU.
ECHO: == MATRIX 28: 88 scale — BLOCKED, open question (Thomas must pick) ==
ECHO: OPEN QUESTION: Option A = WikiText-103 (85 unchanged d=128/1500 steps seed 0, corpus swap; needs loader build + transformer + TRM+TTT baseline probes FIRST, then 85; bar = val ppl < TRM+TTT WT-103 val ppl AND ablation >= 2x AND joint guard d=128 seed 1 PASS) OR Option B = WT2 scale-up (85 at d=192, 3000 steps, seed 0; no new code; bar = val ppl < 2.264 AND ablation >= 2x AND joint guard d=192 seed 1 PASS). See candidates/88-85-scale.md. DO NOT RUN either until Thomas picks.
# Option A commands (NOT runnable until picked + baselines exist):
# $PY train_comp85_charlm.py --lm-data wikitext103 --d 128 --steps 1500 --seed 0   (Kaggle track only; loader build required first)
# GUARD: torch-comp85-joint-d128-seed1.json :: $PY train_comp85_joint.py --d 128 --steps 2000 --seed 1 --resume --ckpt-interval 500
# Option B commands (NOT runnable until picked):
# GUARD: torch-comp85-joint-d192-seed1.json :: $PY train_comp85_joint.py --d 192 --steps 2000 --seed 1 --resume --ckpt-interval 500
# (Option B WT2 probe is Kaggle track: kernel-comp85-wt2-d192, 3000 steps seed 0, d=192.)
ECHO: == 89 second seed (85 joint seed 0 + WT2 seed 1) ==
ECHO: 89 reuses train_comp85_joint.py + train_comp85_charlm.py verbatim (no new trainers). Joint bars: 59 falsifier verbatim. WT2 bars: val ppl <= 3.50 AND stack-ablated val ppl >= 2x intact.
$PY train_comp85_joint.py --steps 200 --seed 0
GUARD: torch-comp85-joint.json :: $PY train_comp85_joint.py --steps 2000 --seed 0 --resume --ckpt-interval 500
ECHO: 89 WT2 probe (Kaggle track): kernel-comp85-wt2-d128-seed1, 1500 steps seed 1, d=128, same eval as the 85 probe. Bars: val ppl <= 3.50 AND stack-ablated val ppl >= 2x intact. Build the kernel from train_comp85_charlm.py; push via kaggle/push-kernel.sh.
ECHO: == 90 param-matched 85 ==
ECHO: 90 reuses train_comp85_joint.py + train_comp85_charlm.py verbatim at d=100 (693,454 params = 100.05% of transformer 693,121, computed from the param count BEFORE running — the unique in-bar width). Joint guard bars: 59 falsifier verbatim, seed 1. WT2 bars: val ppl < 8.847 AND stack-ablated val ppl >= 2x intact.
$PY train_comp85_joint.py --d 100 --steps 200 --seed 0
GUARD: torch-comp85-joint-d100-seed1.json :: $PY train_comp85_joint.py --d 100 --steps 2000 --seed 1 --resume --ckpt-interval 500
ECHO: 90 WT2 probe (Kaggle track): kernel-comp85-wt2-d100, 1500 steps seed 0, d=100, same eval as the 85 probe. Bars: val ppl < 8.847 AND stack-ablated val ppl >= 2x intact. Build the kernel from train_comp85_charlm.py; push via kaggle/push-kernel.sh.
ECHO: == MATRIX 28 DONE (design) — results go in results/matrix28-section.md ==
