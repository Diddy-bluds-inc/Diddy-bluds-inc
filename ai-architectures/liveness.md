# Trainer liveness — 2026-11-22 03:43:31 UTC

- PID 6477 (up 08:10): `../../venv/bin/python train_comp85_charlm.py --steps 3000 --seed 0 --d 128 --lm-data wikitext2 --device cpu --lattice --causal-ttt --ckpt-interval 500`

Latest log lines:
- autobot.log: 2026-11-22T03:43:31Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- comp101-charlm-d128-causal-s3000.log: step 0 loss 7.579 tau 1.00
- comp101-charlm-d128-causal.log: {"model": "comp101", "task": "charlm", "steps": 1500, "batch": 64, "seed": 0, "d": 128, "lr": 0.002, "optim": "adamw", "muon_lr": null, "muon_mech_lr": null, "base_lr": null, "eval_every": null, "eval
