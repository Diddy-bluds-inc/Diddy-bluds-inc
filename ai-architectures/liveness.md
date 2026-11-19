# Trainer liveness — 2026-11-19 14:13:20 UTC

- PID 13198 (up 13:00): `../../venv/bin/python train_comp85_joint.py --steps 2000 --seed 1 --resume --ckpt-interval 500`

Latest log lines:
- autobot.log: 2026-11-19T14:13:20Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- comp85-joint-seed1.log: step 400 loss_mqar 1.426 loss_rcopy 0.018 loss_parity 0.427 act 0.343 ent_pen 0.000 p_tf 0.33 w_act 0.10 cos_mr 0.000 cos_mp -0.006 cos_rp -0.023
- comp85-joint-smoke-seed0.log: {"model": "comp85", "task": "joint:mqar,rcopy,parity", "steps": 200, "gradient_surgery": false, "batch": 64, "seed": 0, "d": 64, "k_bits": 6, "max_depth": 32, "key_dim": 16, "val_dim": 16, "push_dim":
