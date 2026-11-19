# Trainer liveness — 2026-11-19 16:13:06 UTC

- PID 29605 (up 08:47): `../../venv/bin/python train_comp81_joint.py --d 110 --steps 2000 --seed 1 --resume --ckpt-interval 500`

Latest log lines:
- autobot.log: 2026-11-19T16:13:06Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- comp86-joint-guard-seed1.log: step 200 loss_mqar 1.530 loss_rcopy 0.036 loss_parity 0.531 act 0.323 ent_pen 0.002 p_tf 0.67 w_act 0.10 cos_mr -0.004 cos_mp -0.007 cos_rp -0.001
- comp86-joint-smoke-seed0.log: {"model": "comp81", "task": "joint:mqar,rcopy,parity", "steps": 200, "gradient_surgery": false, "batch": 64, "seed": 0, "d": 110, "k_bits": 6, "max_depth": 32, "key_dim": 16, "val_dim": 16, "push_dim"
