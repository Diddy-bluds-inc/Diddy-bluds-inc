LOG: matrix25
# Matrix 25 — post-reset, EARLY start per Thomas Nov 18 ~18:15 EST
# (do not wait for the 6:48 PM reset). Order: 77 FIRST (82's gate
# re-run queued behind it — no theta_600 checkpoint exists, per
# survey section 4 fallback), then 82, then 78, 79, 81, 80, 83.
# Stage 1: 77 + 82. Later candidates are appended to this spec as
# their trainers land (GUARD entries make re-running safe).
# Estimates: run-matrix.sh routes >~90 min CPU estimates to GPU.
# The estimator uses MAX recorded s/step, which overstates the
# comp68 gate ~5.6x (1.79 vs the recorded 0.32 s/step, 632 s clean)
# and the load58 base; both are CPU-decidable by design and by
# recorded history — the 82 re-run goes through its wrapper, and
# --force-cpu is NOT used blindly (see matrix25 notes in the report).
ECHO: == MATRIX 25: 77 transductive store adaptation ==
ECHO: 77 base = 58 hops=1 control reproduced (52a read, max_pos 512 so the 128 sweep is evaluable; see train_load77.py header)
GUARD: torch-load77-base-mqar.json :: $PY train_load77.py --train-base --steps 2000 --resume --ckpt-interval 500
$PY train_load77.py --smoke
EARLYKILL: torch-load77-mqar-s200.json load-mqar :: torch-load77-mqar.json :: $PY train_load77.py --adapt
ECHO: == 82 WiSE-FT checkpoint interpolation ==
ECHO: 82 gate re-run (wrapper preserves theta_600 + theta_final, protects the matrix-21 comp68 result)
GUARD: torch-comp82-interp.json :: bash $HOME/workspace/novel-ai-architecture/scripts/run-82-gate-rerun.sh
GUARD: torch-comp82-interp.json :: $PY eval_interp82.py
ECHO: == 78 anchor shared TTT state ==
ECHO: 78 smokes first (headlines appended after the smoke clears)
$PY train_trm_anchor.py --task mqar --steps 200
$PY train_trm_anchor.py --task charlm --steps 200
ECHO: 78 smokes CLEAR (mqar acc 0.0785 > chance, charlm ppl 11.15, single-writer OK both) — headlines are GUARDed, not early-kill gated (no validated smoke rule for the trm_ttt family; load-mqar's 0.78 bar would falsely kill)
GUARD: torch-trm_anchor-mqar.json :: $PY train_trm_anchor.py --task mqar --steps 2000 --resume --ckpt-interval 500
GUARD: torch-trm_anchor-charlm.json :: $PY train_trm_anchor.py --task charlm --steps 1500 --resume --ckpt-interval 500
ECHO: == 79 hard stack execution ==
ECHO: 79 control verified: train_comp79 --hard off is bit-identical to train_comp68 at 200 steps (rcopy 0.7526, loss 0.1581, pop 0.1978); gold-acc 0.7486 > 50%
$PY train_comp79.py --steps 200 --seed 0 --hard
EARLYKILL: torch-comp79-gate-rcopy-s200.json stack-gate :: torch-comp79-gate-rcopy.json :: $PY train_comp79.py --steps 2000 --seed 0 --hard --resume --ckpt-interval 500
GUARD: torch-comp79-gate-rcopy-seed1.json :: $PY train_comp79.py --steps 2000 --seed 1 --hard --resume --ckpt-interval 500
ECHO: == 81 constant small anchor ==
ECHO: 81 smoke passed (rcopy 0.3456 > chance, anchor term 0.02612 non-zero; weaker early than 68's 0.7526 — expected, w_act 0.1 from step 0 vs 68's 1.0)
$PY train_comp81.py --steps 200 --seed 0
EARLYKILL: torch-comp81-gate-rcopy-s200.json stack-gate :: torch-comp81-gate-rcopy.json :: $PY train_comp81.py --steps 2000 --seed 0 --resume --ckpt-interval 500
GUARD: torch-comp81-gate-rcopy-seed1.json :: $PY train_comp81.py --steps 2000 --seed 1 --resume --ckpt-interval 500
ECHO: == 81 joint (from seed-1 anchored weights per 68 precedent; spec wanted seed-0 pass — see candidate file) ==
$PY train_comp81_joint.py --steps 200 --seed 1
GUARD: torch-comp81-joint-seed1.json :: $PY train_comp81_joint.py --steps 2000 --seed 1 --resume --ckpt-interval 500
