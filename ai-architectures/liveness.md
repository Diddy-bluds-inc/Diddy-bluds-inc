# Trainer liveness — 2026-11-22 02:13:29 UTC

- PID 9152 (up 10:30): `../../venv/bin/python train_comp85_charlm.py --steps 1500 --seed 0 --d 128 --lm-data wikitext2 --device cpu --lattice --causal-ttt --ckpt-interval 500`

Latest log lines:
- autobot.log: 2026-11-22T02:13:29Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- comp101-charlm-d128-causal.log: step 0 loss 7.579 tau 1.00
- comp101-joint-d128-seed1.log: step 700 loss_mqar 1.005 loss_rcopy 0.020 loss_parity 0.334 act 0.263 ent_pen 0.001 p_tf 0.00 w_act 0.10 cos_mr 0.010 cos_mp -0.007 cos_rp 0.008
