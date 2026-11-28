# Trainer liveness — 2026-11-28 20:13:39 UTC

- PID 14848 (up 04:23): `../../venv/bin/python train_comp85_joint.py --steps 2000 --seed 0 --lattice --causal-ttt --resume --ckpt-interval 500`

Latest log lines:
- autobot.log: 2026-11-28T20:13:39Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- joint-.log: step 100 loss_mqar 2.158 loss_rcopy 0.025 loss_parity 0.597 act 0.200 ent_pen 0.000 p_tf 0.83 w_act 0.10 cos_mr -0.003 cos_mp -0.003 cos_rp 0.005
- joint-deltaproduct.log: scripts/run-recall-headline-chain.sh: line 19: ./venv/bin/python: No such file or directory
- joint-kra.log: scripts/run-recall-headline-chain.sh: line 19: ./venv/bin/python: No such file or directory
- joint-select.log: scripts/run-recall-headline-chain.sh: line 19: ./venv/bin/python: No such file or directory
- joint-smoke-kra.log: {"model": "comp101", "lattice": true, "causal_ttt": true, "ttt_select": false, "ttt_deltaproduct": false, "ttt_deltaproduct_k": 2, "ttt_integral": false, "ttt_swgdn": false, "ttt_swgdn_window": 4, "tt
- joint-swgdn.log: scripts/run-recall-headline-chain.sh: line 19: ./venv/bin/python: No such file or directory
- recall-headline-chain.log: === headline  () 20:09:16 ===
- recall-sweep-chain.log: SMOKES_PASS
