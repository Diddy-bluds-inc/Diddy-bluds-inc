# Trainer liveness — 2026-11-23 04:43:34 UTC

- PID 11329 (up 03:56): `../../venv/bin/python -u train_comp85_charlm.py --steps 100 --d 128 --lattice --causal-ttt --lr 0.005 --warmup-steps 100 --ckpt-interval 50 --seed 0 --device cpu --stop-after 50 --result-name torch-co`

Latest log lines:
- autobot.log: 2026-11-23T04:43:34Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- schedtest-A.log: {"model": "comp101", "task": "charlm", "steps": 100, "batch": 64, "seed": 0, "d": 128, "lr": 0.005, "optim": "adamw", "muon_lr": null, "muon_mech_lr": null, "base_lr": null, "eval_every": null, "eval_
- schedtest-B1.log: step 0 loss 7.579 tau 1.00
