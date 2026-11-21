# Trainer liveness — 2026-11-21 22:13:46 UTC

- PID 10191 (up 11:06): `../../venv/bin/python train_comp85_charlm.py --d 128 --steps 1500 --seed 0 --lm-data wikitext2 --device cpu --lattice --resume --ckpt-interval 500`

Latest log lines:
- autobot.log: 2026-11-21T22:13:46Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- comp101-charlm-d128-gate.log: step 0 loss 7.579 tau 1.00
- comp101-charlm-d128-smoke.log: {"model": "comp101", "task": "charlm", "steps": 200, "batch": 64, "seed": 0, "d": 128, "lr": 0.002, "optim": "adamw", "muon_lr": null, "muon_mech_lr": null, "base_lr": null, "eval_every": null, "eval_
