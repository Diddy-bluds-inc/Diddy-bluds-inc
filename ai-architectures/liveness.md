# Trainer liveness — 2026-11-22 07:13:46 UTC

- PID 7400 (up 10:27): `../../venv/bin/python train_comp85_charlm.py --steps 500 --seed 0 --d 128 --lm-data wikitext2 --device cpu --lattice --causal-ttt --lr 5e-3 --result-name torch-comp101-charlm-d128-s500-wt2-causal-lr5e`

Latest log lines:
- autobot.log: 2026-11-22T07:13:46Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- comp101-causal-lr2e3-s500.log: {"model": "comp101", "task": "charlm", "steps": 500, "batch": 64, "seed": 0, "d": 128, "lr": 0.002, "optim": "adamw", "muon_lr": null, "muon_mech_lr": null, "base_lr": null, "eval_every": null, "eval_
- comp101-causal-lr5e3-s500.log: step 0 loss 7.579 tau 1.00
