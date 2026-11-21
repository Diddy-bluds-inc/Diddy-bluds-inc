LOG: matrix31
# Matrix 31 — the scale-failure inquest (DESIGNED Nov 21, 2026; B1 + 95 LAUNCHED)
# Matrix 30 closed with 94 FAIL (val 3.93) and 97 FAIL (val 3.51) at
# d=1536 against the 1.810 bar (88's d=192 number). Two things failed
# together: the stack loses a whole layer at d=1536 (layer0 mean depth
# 0.0 in both runs, alive at d=128/d=192) and the LM improves with
# steps far too slowly to reach the small-model bar. This matrix does
# NOT run more steps of the same thing. It asks three questions, in
# order: (1) is 3.51 even bad at matched scale — the 1.810 bar is a
# 2M-param number and no matched ~99M transformer baseline exists;
# (2) do the exact legs hold at width — the joint guard at d=512;
# (3) is there a genuinely different recall mechanism left unbuilt
# that dodges the flat-read collapse — 84, the graph walk.
# Built ONLY from open threads. No 98+ numbers: those belong to the
# survey researcher working in parallel — do not write candidate files
# numbered 98 or above, do not edit survey/. B1 is a BASELINE leg, not
# a candidate, so it takes no candidate number.
# Decided already, NOT in this matrix: 77 KILLED (matrix25 — K=3 ≈ K=0,
# adapter norm ~1e-5, read line closed for good); 79 KILLED as a gate
# (rcopy 9.7%/37.9% both seeds); 80 KILLED; 81 absorbed into 85;
# 82 KILLED (no passing alpha on the theta_600 -> theta_final segment);
# 83 PROBE-WEAK, adversarial build stays unrun. 96 stays BLOCKED unless
# B1 re-opens the scale-up.
# Order: B1 (Kaggle, no local CPU) + 95 (local CPU, long pole) in
# parallel — different boxes, no conflict. 84 builds AFTER 95 finishes
# (one local training at a time; building files is fine while 95 runs,
# running its smoke is not). 84's headline runs only after its smoke
# passes the spec's degeneracy criteria.
ECHO: == MATRIX 31: B1 matched ~99M transformer baseline on WT2 ==
ECHO: B1 is the missing control for the whole scale question. 97's
# 3.51 means nothing without it: if a matched transformer scores
# BELOW 3.51, 85 loses at matched scale and the scale-up is dead as
# a win; if it scores ABOVE 3.51, 85 still wins at matched scale and
# 96 (85 d=1536 on WT-103) re-opens. Transformer d=1984 =
# 99,101,953 params (verified by construction in the venv), 100.5%
# of 85's 98,595,626 at d=1536 — inside the +/-1% matched-params
# discipline (d=1920: 92,956,033, -5.7%; d=2000: 100,669,153,
# +2.1%; d=2048: 105,444,481, +6.9%). Same recipe as 94/97: 3000
# steps, seed 0, AdamW lr 2e-3, WT2, Kaggle T4 TF32 off. No ablation
# leg (a transformer has no stack to ablate). Decision rule, stated
# BEFORE running: transformer-99M val < 3.51 = 85 loses at matched
# scale (scale-up dead as a win, report it plainly); val > 3.51 =
# 85 still wins at matched scale (96 re-opens, retune discussion
# goes to the parent — no new candidate number is taken here).
# Per-step cost scales ~d^2 from the d=128 probe (28 s / 1500 steps);
# the in-kernel smoke asserts projected 3000-step time < 10h and peak
# mem < 12GB, else the kernel stops — no silent downgrade.
ECHO: B1 WT2 probe (Kaggle track): kernel-transformer-wt2-d1984,
# 3000 steps seed 0, d=1984. 30-step in-kernel smoke first (finite
# loss, vocab 1153, params == 99101953, peak mem < 12GB, projected
# 3000-step time < 10h). Build from train_gpu.py run_gpu(
# "transformer", steps=3000, d=1984, seed=0, lm_data="wikitext2");
# push via kaggle/push-kernel.sh --push --no-dataset.
ECHO: == 95 joint guard at d=512 (the scale guard) ==
ECHO: 95 guards the scale-up's exact legs at the largest CPU-feasible
# d: 85 joint, d=512, 2000 steps, seed 1, local CPU, --force-cpu,
# 59 falsifier verbatim. Bars: rcopy >= 90% AND MQAR > 46.7% AND
# parity 100% at 16/32/64 AND sweep >= 40% at 64 AND ablations
# clean. If it PASSES, the scale failure is LM-recipe only (the
# exact legs hold at width); if it FAILS, the failure has an
# exact-leg component too. Projected ~6-7h (s/step ~= 1.5 + 4e-5*d^2).
# Smoke 200 steps first; early-kill at step 60 if losses diverge or
# rcopy/MQAR are at chance with no trend. Checkpoint resume wired
# (--resume --ckpt-interval 500).
$PY train_comp85_joint.py --d 512 --steps 200 --seed 1
GUARD: torch-comp85-joint-d512-seed1.json :: $PY train_comp85_joint.py --d 512 --steps 2000 --seed 1 --resume --ckpt-interval 500
ECHO: == 84 graph random-walk memory (build AFTER 95 finishes) ==
ECHO: 84 is the one genuinely new mechanism still unbuilt: the past
# as a graph (nodes + top-2 similarity edges + temporal edge), the
# answer as a 2-3 step walk, not a score over all nodes. Build
# graph_walk.py (new model, N=128 nodes, k=4 edges) + trainer on the
# train.py path with the multihop (2-hop MQAR) harness from matrix 17.
# Bars (spec, stated before running): 2-hop MQAR beats the 1-step
# read baseline on the SAME 2-hop task by >= 5 pts AND single-hop
# MQAR >= 86.5% AND edges non-degenerate (non-temporal share > 10%,
# mean degree > 1.5) AND hop-2 visits non-trivial. 2-hop does not
# beat 1-step, or single-hop below the bar = KILLED. Seed 1 only if
# seed 0 passes (ARMT precedent: 80.4% seed 0 / 27.6% seed 1).
# Smoke: 200 steps MQAR + 200 steps 2-hop, seed 0 — finite loss,
# MQAR above chance (1.6%), graph non-degenerate; degenerate at smoke
# = fix the build, do not burn the headline. Headline: 2-hop 2000 +
# single-hop 2000 + 128-pair sweep, seed 0, local CPU d=64. Results
# torch-grwm-{mqar,mqar2hop}.json. See
# candidates/84-graph-random-walk-memory.md.
ECHO: == MATRIX 31 DONE — results go in results/matrix31-section.md ==
ECHO: 96 stays BLOCKED unless B1 re-opens the scale-up (transformer-
# 99M val > 3.51). No new candidate numbers in this matrix.
