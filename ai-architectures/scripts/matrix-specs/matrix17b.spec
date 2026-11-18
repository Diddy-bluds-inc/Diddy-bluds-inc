# Matrix 17b — Phase B HEADLINES (56, 54, 55). Transcribed verbatim from
# prototypes/torch_lab/run_matrix17b.sh (the guarded-headline convention).
# Local CPU box, foreground only, never two trainings at once.
LOG: matrix17b
ECHO: === 56a headline: key_dim=32, train at 64 pairs, 2000 steps ===
GUARD: torch-load56-mqar-lam0.0-kd32-tp64.json :: $PY train_load56.py --prefix load56 --task mqar --steps 2000 --train-pairs 64 --lam 0.0 --key-dim 32 --val-dim 32
ECHO: === 56b headline: mixed-load {8,64}, key_dim=16, 2000 steps ===
GUARD: torch-load56-mqar-lam0.0-mix8-64.json :: $PY train_load56.py --prefix load56 --task mqar --steps 2000 --train-pairs-list 8 64 --lam 0.0
ECHO: === 54a headline lam-orth=1.0 (mechanism arm), 2000 steps ===
GUARD: torch-load54-mqar-lam0.0-lo1.0.json :: $PY train_load56.py --prefix load54 --task mqar --steps 2000 --lam 0.0 --lam-orth 1.0
ECHO: === 54a headline lam-orth=0.1 (spec default), 2000 steps ===
GUARD: torch-load54-mqar-lam0.0-lo0.1.json :: $PY train_load56.py --prefix load54 --task mqar --steps 2000 --lam 0.0 --lam-orth 0.1
ECHO: === 54 lam=0 control (mandatory, same code path), 2000 steps ===
GUARD: torch-load54-mqar-lam0.0.json :: $PY train_load56.py --prefix load54 --task mqar --steps 2000 --lam 0.0 --lam-orth 0.0
ECHO: === 55 headline switch 2000, tau=0.05 ===
GUARD: torch-act_trm_attn-switch-tau0.05.json :: $PY train.py --model act_trm_attn --task switch --steps 2000 --ponder-tau 0.05
ECHO: === 55 headline mqar 2000, tau=0.05 ===
GUARD: torch-act_trm_attn-mqar-tau0.05.json :: $PY train.py --model act_trm_attn --task mqar --steps 2000 --ponder-tau 0.05
