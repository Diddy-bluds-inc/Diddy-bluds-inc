# Trainer liveness — 2026-11-21 23:43:15 UTC

- PID 6419 (up 08:04): `../../venv/bin/python train_comp85_joint.py --steps 2000 --seed 1 --d 128 --lattice --resume --ckpt-interval 500`

Latest log lines:
- autobot.log: 2026-11-21T23:43:15Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- comp101-charlm-d128-gate.log: {"model": "comp101", "task": "charlm", "steps": 1500, "batch": 64, "seed": 0, "d": 128, "lr": 0.002, "optim": "adamw", "muon_lr": null, "muon_mech_lr": null, "base_lr": null, "eval_every": null, "eval
- comp101-joint-d128-seed1.log: step 100 loss_mqar 1.847 loss_rcopy 0.045 loss_parity 0.607 act 0.210 ent_pen 0.000 p_tf 0.83 w_act 0.10 cos_mr -0.012 cos_mp 0.006 cos_rp 0.002
