LOG: matrix31
# Matrix 31 — the scale-failure inquest (DESIGNED Nov 21, 2026; REVISED
# same day after the phase-20 survey landed — candidates 98-102).
# Matrix 30 closed with 94 FAIL (val 3.93) and 97 FAIL (val 3.51) at
# d=1536 against the 1.810 bar (88's d=192 number). The phase-20 survey
# (survey/landscape-phase20.md) read the run's own code and found the
# sharpest diagnosis: EVERY mechanism-capacity knob in 85 is
# WIDTH-INDEPENDENT — TTT fast weight fixed 32x32, stack controller
# hidden 32, push_dim=16, max_depth=32, chunk=16, at d=64 and d=1536
# alike. The scale curve (2.26 @ d=128 -> 1.81 @ d=192 -> 3.93/3.51 @
# d=1536) is a capacity cliff, not undertraining; 97 killed the
# steps-alone story (4x steps bought 0.42 ppl; log-slope needs ~3000x
# more steps to reach 1.81). Caveat (survey's own): the 1.81 bar is
# 88's d=192 number and 88 changed size AND steps together, so that
# leg is confounded; 99's probe uses 88's exact recipe to keep it
# clean.
# Candidate numbers 98-102 were written by the survey researcher in
# the LOCAL list only — checked against the REPO list Nov 21: NO
# collisions. They are claimed here, in the researcher's recommended
# order: 99 first, 102 second, 101 third, 100 in parallel on Kaggle
# with the matched transformer baseline (B1). 98 ranked last (recall
# half already owned by 65) — later leg, not launched.
# Order of work: 99 build + d=128 repro (local CPU) -> 99 d=192
# Kaggle probe (gates the 8h d=1536 run) -> 102 eval (local CPU) ->
# 101 gate (local CPU) + d=192 probe if it passes -> 100 Kaggle (only
# after 99's d=1536 probe resolves — ONE T4 kernel at a time) with B1
# as its control. B1 already pushed (QUEUED). 95 smoke is running on
# local CPU; its headline launches AFTER the quick local legs (102,
# 99 repro, 101 gate) so the box is not contended — ~3h of local work,
# then the 6-7h headline. 84 builds after 95 finishes. One local
# training at a time, always. Pacing: weekly 50% Sat ~10:50 AM EST,
# cap ~95% by Wed Nov 25 6:48 PM EST — slow down, no new large batches
# beyond this matrix's legs until the curve catches up. 1B 1% (985M).
ECHO: == MATRIX 31: 99 mechanism-width scaling (FIRST — the decisive test) ==
ECHO: 99 scales the mechanisms with the model: dk = dv =
# max(32, d//4), controller hidden max(32, d//4), push_dim =
# max(16, d//8), chunk 16, max_depth 32. At d=192: dk=dv=48,
# controller 48, push_dim 24. At d=1536: dk=dv=384, controller 384,
# push_dim 192 (fast weight 144x). At d=128 the rule gives the 85
# values exactly, so the d=128 run is a pure build check. Same
# trainer, same recipe (AdamW lr 2e-3, cosine, batch 64, T=128),
# same seed 0, same WT2 eval. Behind a --scale-mechanisms flag (flag
# off = 85 exactly — verify by reproducing 85's d=128 WT2 val 2.26
# BEFORE running the probe). Bars: d=192 probe val < 1.810 (88's
# number, 88's exact recipe) AND ablation >= 2x AND layer-0/1 depth
# reported. d=192 >= 1.810 = KILLED at the probe, no d=1536 run.
# d=1536 (only if d=192 passes, 12,000 steps): val < 3.51 (97) AND
# layer-0 mean depth > 2.0 AND ablation >= 2x; full PASS also needs
# val < 1.810; val in [1.81, 3.51) with depth > 2.0 = WEAKENED PASS.
# Joint guard at d=128 (59 falsifier verbatim) if either probe
# passes — a build-drift guard, not a new test. See
# candidates/99-mechanism-width-scaling.md.
ECHO: 99 build: comp85.py + models.py (TTTFastWeightLayer) + scm.py
# (SCMLayer) gain width-derived defaults behind --scale-mechanisms;
# train_comp85_charlm.py gains the flag; log per-eval val ppl,
# layer-0/1 depth, push/pop, TTT reconstruction loss, ablation.
# Results torch-comp99-charlm-d192-wt2.json,
# torch-comp99-charlm-d1536-wt2.json.
ECHO: 99 d=192 probe (Kaggle track): kernel-comp99-wt2-d192, 3000
# steps seed 0, d=192. 30-step in-kernel smoke first (finite loss,
# TTT reconstruction loss falling, layer-0 push rate > 0, projected
# 12,000-step time < 11h). Build from train_comp85_charlm.py
# run_charlm85(..., scale_mechanisms=True); push via
# kaggle/push-kernel.sh --push --no-dataset. Queues behind B1.
ECHO: 99 d=1536 probe (ONLY if d=192 passes): kernel-comp99-wt2-d1536,
# 12,000 steps seed 0, d=1536. Same smoke. Do NOT run in parallel
# with 100's Kaggle run — one T4 kernel at a time.
ECHO: == 102 hard-token microfitting (SECOND — eval-only, local CPU) ==
ECHO: 102 adapts a frozen 85 d=128 at eval only: rank-4 adapter on
# the LM head's input projection, K=3 SGD steps (lr 0.05) on each
# chunk's own top-25% hardest tokens, then score the chunk. No
# training, no Kaggle, no new trainer — the eval harness is the
# charlm eval path plus the adaptation loop (flags --adapt-k
# {0,1,3,5}, --adapt-tokens {hard,random,all}). Bars: K=0 reproduces
# 2.264 (within 0.02) AND K=3 hard val < 2.264 by >= 0.05 AND
# random-token control flat (within +/-0.02 of K=0) AND adapter norm
# > 1e-3 AND hard beats all-token. K=3 ~= K=0 = KILLED on its own
# diagnosis (as 77 was); random also improving = KILLED as a
# mechanism. Smoke: 50-chunk subsample, K in {0,3}. Headline: full
# WT2 val eval K=3 hard, then K=0, then K in {1,5}, then the
# random/all controls — local CPU, ~1-1.5h total. Results
# torch-comp102-*.json. See
# candidates/102-hard-token-microfitting.md.
ECHO: == 101 lattice streams (THIRD — local CPU gate, Kaggle probe if it passes) ==
ECHO: 101 adds a persistent per-layer horizontal latent (dim 64,
# LatticeStream per block, zero-init per sequence) conditioning the
# TTT read, the MLP and the stack controller (Lattice, Duggal et
# al. arXiv:2611.21608). Behind a --lattice flag (flag off = 85
# exactly — verify by reproducing 2.26 before the gate). Bars: d=128
# gate val < 2.264 (85) AND joint guard 59 falsifier verbatim AND
# lattice ablation >= 0.05 (gate means per layer reported). d=192
# probe (only if gate passes, Kaggle T4, 88's recipe): val < 1.810
# = strong PASS (lattice repairs the scale curve). d=128 fails =
# KILLED, no Kaggle probe; ablation < 0.05 = KILLED on its own
# diagnosis (decoration). Smoke: d=128, 200 steps, seed 0 — finite
# loss, val < 90, gate means in (0.05, 0.95), layer-0 push > 0.
# Headline: d=128 gate (1500 steps, local CPU, ~30-40 min) + joint
# guard. Results torch-comp101-charlm-d128-wt2.json,
# torch-comp101-joint.json. See candidates/101-lattice-streams.md.
ECHO: == 100 Muon recipe at 99M (Kaggle, parallel with local work) ==
ECHO: 100 retrains 85 UNCHANGED at d=1536 with Muon on matrix params
# + AdamW elsewhere, trunk lr 5.8e-4, mechanism lr 2e-3, batch 128,
# 12,000 steps, seed 0, WT2, Kaggle T4. Bars: val < 3.51 (97) AND
# ablation >= 2x AND final train loss < 1.14 (97's). Full PASS needs
# val < 1.810; [1.81, 3.51) with train loss < 1.14 = WEAKENED PASS.
# Val >= 3.51 = KILLED as a recipe fix. Slope diagnostic mandatory:
# val at steps 3000/6000/12000 vs 94's 3.93 and 97's 3.51. The
# three-way confound (Muon + LR + batch) means a pass does NOT say
# which ingredient mattered — the follow-up ablates it. MUST be
# paired with B1 (same recipe, same steps) or its verdict can only
# say "the recipe helped 85". Do NOT run in parallel with 99's
# d=1536 probe — one T4 kernel at a time. Smoke: d=1536, 30 steps
# (peak mem, projected 12,000-step time < 11h incl. Newton-Schulz
# overhead). CORRECTION Nov 21 ~17:20 EST: the "Muon step time
# within 15% of AdamW's" smoke criterion is REMOVED — the smokes
# already ran and are filed (Muon 13.28 vs AdamW 6.14 s/step,
# 2.17x); the 3000-step headline decides whether the quality edge
# justifies it. Peak-mem assert + 20-min-margin time guard stand.
# Optimiser check
# first at d=128: 30-step loss must fall and match AdamW's within
# 20%. Result torch-comp100-charlm-d1536-wt2-muon.json. See
# candidates/100-muon-recipe-99m.md.
ECHO: == B1 matched ~99M transformer baseline on WT2 (already pushed) ==
ECHO: B1 is the missing control for the whole scale question:
# transformer d=1984 = 99,101,953 params (100.5% of 85's
# 98,595,626), 3000 steps, seed 0, WT2, Kaggle T4 TF32 off. Kernel
# arch-transformer-wt2-d1984 v1 pushed Nov 21, QUEUED. Decision:
# transformer-99M val < 3.51 = 85 loses at matched scale; val >
# 3.51 = 85 still wins, 96 re-opens. Result when it lands:
# results/torch-transformer-charlm-d1984-wt2.json.
ECHO: == 95 joint guard at d=512 (the scale guard — smoke running) ==
ECHO: 95 guards the scale-up's exact legs at the largest CPU-feasible
# d: 85 joint, d=512, 2000 steps, seed 1, local CPU, --force-cpu,
# 59 falsifier verbatim. Bars: rcopy >= 90% AND MQAR > 46.7% AND
# parity 100% at 16/32/64 AND sweep >= 40% at 64 AND ablations
# clean. Smoke 200 steps launched Nov 21 ~10:25 EST (log
# logs/comp85-joint-d512-seed1.log). Headline launches AFTER the
# quick local legs (102, 99 repro, 101 gate) so the box is not
# contended. If it PASSES, the scale failure is LM-recipe only; if
# it FAILS, the failure has an exact-leg component too.
$PY train_comp85_joint.py --d 512 --steps 200 --seed 1
GUARD: torch-comp85-joint-d512-seed1.json :: $PY train_comp85_joint.py --d 512 --steps 2000 --seed 1 --resume --ckpt-interval 500
ECHO: == 84 graph random-walk memory (QUEUED behind 95) ==
ECHO: 84 builds graph_walk.py + trainer on the train.py path,
# multihop (2-hop MQAR) harness from matrix 17. Bars: 2-hop MQAR
# beats the 1-step baseline on the SAME 2-hop task by >= 5 pts AND
# single-hop MQAR >= 86.5% AND edges non-degenerate AND hop-2
# visits non-trivial. See candidates/84-graph-random-walk-memory.md.
# Results torch-grwm-{mqar,mqar2hop}.json.
ECHO: == 98 origin-anchored fast weight (LATER leg, ranked last) ==
ECHO: 98 keeps a second TTT fast weight trained only on the first
# chunk, read at every position, so early context keeps fine
# resolution. Ranked last — the recall half is already owned by 65.
# Spec candidates/98-origin-anchored-fastweight.md. No build yet.
ECHO: == MATRIX 31 DONE — results go in results/matrix31-section.md ==
ECHO: 96 stays BLOCKED unless B1 re-opens the scale-up
# (transformer-99M val > 3.51). No new candidate numbers in this
# matrix beyond 98-102 (survey researcher's, collision-checked).

# REVISION Nov 21 ~11:30 EST (Thomas's call: RETUNE FIRST).
# Thomas: "tune it for scaling" (Nov 21 ~11:24 EST, after the
# does-it-scale question). Candidate 100 (Muon + width-scaled LR +
# batch 128) is the priority GPU leg. GPU order REVISED: B1 (QUEUED)
# -> 99 d=192 probe OR 100, whichever is ready first -> 100 ->
# 99 d=1536 ONLY after 100 resolves AND GPU remains; 99 d=1536 does
# NOT auto-follow a probe pass this week. GPU budget ~11h left this
# week (estimate from result JSONs + kernel wall times since Nov 20
# 14:06 EST; quota not API-readable): B1 ~1h + 100 ~8-9h + 99 probe
# ~1h = ~10-11h. Probe-sweep alternative (3x 3000-step probes + 8h
# long run = ~14h) REJECTED on budget; 100's slope diagnostic (val
# at 3000/6000/12000) embeds the probe points. Warmup NOT in 100
# (keeps the designed 3-way confound); named follow-up if 100
# fails. Verdict limitation: B1 is 3000-step AdamW, not a 12k
# Muon-paired control, so 100's verdict is "recipe helped 85" vs
# 97; matched-transformer comparison at 12k steps stays open.

# REVISION Nov 21 ~11:35 EST (HYPER DRIVE — Thomas: "go into fucking
# hyper drive trying to fix this"). Parallel 3000-step probe sweep
# replaces the single 12k bet: A AdamW lr 1e-3 batch 64 (OURS,
# launching now), B AdamW lr 5.8e-4 batch 128 (offered to Cosmortis),
# C Muon recipe 3000-step (OURS, build underway), D AdamW lr 2e-3
# batch 256 (offered to Cosmortis). All vs 94's 3.93, same steps.
# Winner goes to the 12k long run. QUOTA CORRECTED by live `kaggle
# quota` read: GPU used 1.79h, REMAINING 28.21h, total 30h, refresh
# Nov 28 00:00 UTC — the ~11h figure was the OLD quota week, wrong.
# Budget fits everything: B1 ~1h + 4 probes ~8h + 12k long run ~8-9h
# = ~17-18h; 99 d=1536 (~8h) can follow if hours remain. Max 2
# concurrent kernels per account (community cap); quota cost is the
# same total GPU-hours as sequential — parallel just lands numbers
# sooner. Early-kill NOT available on Kaggle (no live logs on running
# kernels) — the 3000-step length IS the cost control. 1B token pool
# open for this (Thomas, Nov 20 — justified work only); weekly pacing
# stays ~95% by Wed Nov 25 6:48 PM EST reset.

# CAP DECISION Nov 21 ~12:08 EST (Thomas): hyper-drive continues at
# full speed even though weekly tokens are at 54% (11 pts above the
# Nov 21 curve) and will hit the ~95% cap early. When weekly runs
# out, justified Matrix 31 work moves to the 1B pool (985M left) —
# justified work only, never burn flat-out, ~5% spare stays for
# Thomas's normal use. The SLOW DOWN pacing flag NO LONGER APPLIES
# to Matrix 31 legs while hyper-drive is in force. Weekly pacing
# target (~95% by Wed Nov 25 6:48 PM EST) otherwise unchanged.
# Cosmortis told in the repo (same rules his side).

# CORRECTION Nov 21 ~13:15 EST (candidate 100): the specced Muon lr
# 5.8e-4 was WRONG — d=128 optimiser check: Muon as specced 30-step
# val ppl 453.0 (frozen trunk) vs AdamW 12.57. Muon lr is already
# width-independent, so the µP factor must NOT be applied to it.
# Fixed recipe: Muon lr 0.02 on BOTH Muon groups (trunk +
# mechanism), AdamW group 2e-3, batch 128. Full fix passes the
# 30-step check (val 13.91 vs 12.57, +18.1%, within the 20% bar).
# Probe tests STANDARD Muon now, not µP-scaled Muon. Kernel script
# + trainer default corrected; probe re-queued behind B1 + probe A.
# Also fixed: kaggle/push-kernel.sh now verifies the push landed
# (status check) — the Kaggle CLI exits 0 on a refused push
# ("Maximum batch GPU session count of 2 reached"), which the queue
# had logged as a false PUSHED with a phantom slug. 99 d=128 repro
# DIED in a runtime restart (log ends step 0, no result) — needs
# relaunch by the burn worker.
