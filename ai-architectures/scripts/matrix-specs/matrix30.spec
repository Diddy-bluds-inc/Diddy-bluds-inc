LOG: matrix30
# Matrix 30 — scale 85 to the max (DESIGNED Nov 20, 2026; 94 LAUNCHED)
# Thomas asked to "train the best model as large as possible".
# 85 is the best model (WT2 val 2.264 @ d=128, WT-103 val 2.279,
# joint MQAR ~90-91.7% over two seeds, rcopy 100%, parity 100%).
# The old Matrix 30 plan (94 = d=256, 3.3M params, specced at the
# end of matrix29.spec) is SUPERSEDED: d=256 was the cautious first
# step; the sizing work for this matrix puts the ceiling at d=1536
# (~99M params) on the free T4s, and that is what 94 runs.
# Sizing (worked out Nov 20, verified by construction in the venv):
# - Params fit P(d) = 40d² + 2737d + 19754 on WT2 vocab (1153):
#   d=256: 3,341,866; d=512: 11,906,858; d=768: 25,714,730;
#   d=1024: 44,765,482; d=1280: 69,059,114; d=1536: 98,595,626.
#   d=2048 would be ~173M — past the 50-100M feasibility ceiling.
# - Per-step cost is Python-loop dominated (SCM loops T=128 in
#   Python, TwoHop grows its store per timestep, TTT loops chunks;
#   key/val dims are 16/32): T4 measured d=128 1.23 s/step,
#   d=192 1.32 s/step. Projected ~2-3 s/step at d=1536, so 3000
#   steps ≈ 1.7-2.5h — inside the 12h kernel cap and the ~22
#   GPU-hours left this week (30h/week quota, ~6-8h used by
#   Matrix 29 + verification).
# - Memory: weights + AdamW + grads ≈ 1.6GB at 98.6M params;
#   activations scale linearly in d (MLP hidden B×T×4d, 5 blocks)
#   ≈ 2-3GB. Estimated peak ~4-5GB of the T4's 16GB. The in-kernel
#   smoke asserts peak mem < 12GB and projected 3000-step time < 4h.
# - The joint guard cannot match the probe's d: train_comp85_joint.py
#   is CPU-only (no --device flag) and CPU cost fits
#   s/step ≈ 1.5 + 4e-5·d² (d=64: 1.58, d=100: 1.92, d=110: 1.86,
#   d=128: ~2.0) — d=512 ≈ 6-7h, d=1024 ≈ 24h, d=1536 ≈ 38h.
#   So 95 guards at d=512 and the exact-tests-at-full-scale claim
#   stays openly unproven. A GPU joint guard (new
#   train_comp85_joint_gpu.py, comp68 GPU joint as template) is the
#   logged follow-up if 94 passes, not committed here.
# Order: 94 (Kaggle probe) -> 95 (CPU guard, after 93's guard) ->
# 96 (WT-103 probe, gated on 94 PASS + GPU budget). 94's kernel push
# uses --no-dataset: prototypes/ are unchanged since the Matrix 29
# dataset version, so no new version is created and the candidate-91
# failure mode (kernel grabbing a half-processed version) cannot
# occur. Bars are written in the candidate specs BEFORE any run.
# 93's joint guard (Matrix 29's last leg, d=128 seed 1, CPU) is
# NOT part of this matrix — it launched Nov 20 ~10:50 EST on the
# free CPU ahead of 95. One trainer at a time on the box, never two.
ECHO: == MATRIX 30: 94 85 at d=1536 on WT2 (the max scale-up) ==
ECHO: 94 is the headline: 85 unchanged (d=1536, 3000 steps, seed 0)
# with the corpus WT2, Kaggle T4 TF32 off. Bars: val ppl < 1.810
# (88's number) AND stack-ablated val ppl >= 2x intact. See
# candidates/94-85-d1536-wt2.md.
ECHO: 94 WT2 probe (Kaggle track): kernel-comp85-wt2-d1536, 3000
# steps seed 0, d=1536. 30-step in-kernel smoke first (finite loss,
# vocab 1153, peak mem < 12GB, projected 3000-step time < 4h).
# Build from train_comp85_charlm.py run_charlm85(
# lm_data="wikitext2"); push via kaggle/push-kernel.sh --push
# --no-dataset.
ECHO: == 95 joint guard at d=512 (the scale guard) ==
ECHO: 95 guards the scale-up's exact legs at the largest
# CPU-feasible d: 85 joint, d=512, 2000 steps, seed 1, local CPU,
# --force-cpu, 59 falsifier verbatim. Bars: rcopy >= 90% AND MQAR >
# 46.7% AND parity 100% at 16/32/64 AND sweep >= 40% at 64 AND
# ablations clean. Launches AFTER 93's joint guard finishes (one
# trainer at a time). See candidates/95-joint-guard-d512.md.
$PY train_comp85_joint.py --d 512 --steps 200 --seed 1
GUARD: torch-comp85-joint-d512-seed1.json :: $PY train_comp85_joint.py --d 512 --steps 2000 --seed 1 --resume --ckpt-interval 500
ECHO: == 96 85 at d=1536 on WT-103 (gated) ==
ECHO: 96 runs ONLY if 94 PASSES and GPU budget remains: 85 at
# d=1536, 1500 steps, seed 0, corpus WT-103, Kaggle T4 TF32 off.
# Bars: val ppl < 2.764 (TRM+TTT's WT-103 val, from 92) AND
# stack-ablated val ppl >= 2x intact. See
# candidates/96-85-d1536-wt103.md.
ECHO: 96 WT-103 probe (Kaggle track, gated): kernel-comp85-wt103-
# d1536, 1500 steps seed 0, d=1536. 30-step in-kernel smoke first
# (finite loss, vocab 5008, peak mem < 12GB, projected 1500-step
# time < 4h). Build from train_comp85_charlm.py run_charlm85(
# lm_data="wikitext103"); push via kaggle/push-kernel.sh --push
# --no-dataset.
ECHO: == MATRIX 30 DONE — results go in results/matrix30-section.md ==
ECHO: Follow-ups (NOT in this matrix): matched ~99M-param
# transformer baseline on WT2 (Matrix 31 — needed before claiming
# "beats the transformer at matched size" at this scale); GPU joint
# guard at d=1536 (new train_comp85_joint_gpu.py, comp68 GPU joint
# as template — would close the exact-tests-at-full-scale gap).
ECHO: == 97 85 at d=1536 on WT2, LONG run (Thomas: "do a longer run then") ==
ECHO: 97 is the direct follow-up to 94's FAIL: same model, same
# recipe, same seed 0, only steps 3000 -> 12000. Tests one hypothesis
# — 94 failed because a 99M model is undertrained at 3000 steps, not
# because the architecture stops scaling. Bars: val ppl < 1.810 (88)
# AND stack-ablated val ppl >= 2x intact. See
# candidates/97-85-d1536-wt2-long.md.
ECHO: 97 WT2 long probe (Kaggle track): kernel-comp85-wt2-d1536-long,
# 12000 steps seed 0, d=1536. 30-step in-kernel smoke first (finite
# loss, vocab 1153, peak mem < 12GB, projected 12000-step time < 11h40m).
# Build from train_comp85_charlm.py run_charlm85(
# lm_data="wikitext2"); push via kaggle/push-kernel.sh --push
# --no-dataset. QUEUED behind the two seed-1 WT-103 re-run kernels
# (92, 93) — do NOT push while those are running; watcher
# the pending-push queue (scripts/queue-push.sh) pushes when both re-run result JSONs are
# filed (or after a 3h timeout, logged).
ECHO: == MATRIX 30 DONE — results go in results/matrix30-section.md ==
ECHO: 94 FAILED (val 3.93 vs bar 1.81, ablation 5.53x intact);
# 97 is the 4x-training retry of the same scale-up. 95 guards at
# d=512 on CPU after 93's guard. 96 stays BLOCKED unless 97 (or a
# later result) re-opens the scale-up.
