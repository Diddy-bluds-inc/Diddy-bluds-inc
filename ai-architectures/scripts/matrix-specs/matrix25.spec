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
