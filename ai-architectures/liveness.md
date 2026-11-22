# Trainer liveness — 2026-11-22 13:43:32 UTC

- PID 11851 (up 12:07): `../../venv/bin/python train_comp85_charlm.py --steps 1500 --seed 0 --d 128 --lm-data wikitext2 --device cpu --lattice --causal-ttt --lr 5e-3 --beta2 0.95 --result-name torch-comp101-charlm-d128-wt2-ca`

Latest log lines:
- autobot.log: 2026-11-22T13:43:32Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- comp101-causal-lr5e3-beta2-s1500.log: step 0 loss 7.579 tau 1.00
- comp101-causal-lr5e3-tied-s1500.log: {"model": "comp101", "task": "charlm", "steps": 1500, "batch": 64, "seed": 0, "d": 128, "lr": 0.005, "optim": "adamw", "muon_lr": null, "muon_mech_lr": null, "base_lr": null, "eval_every": null, "eval
