# Trainer liveness — 2026-11-21 17:13:34 UTC

- PID 3972 (up 02:24): `../../venv/bin/python train_comp85_charlm.py --d 128 --steps 30 --seed 0 --lm-data wikitext2 --device cpu --optim muon --muon-lr 0.02 --base-lr 2e-3 --batch 128 --model-name comp100 --result-name torc`
- PID 3994 (up 02:17): `../../venv/bin/python train_comp85_charlm.py --steps 5 --d 128 --seed 0 --lm-data wikitext2 --device cpu --result-name torch-comp85-charlm-resume-test-s5.json`

Latest log lines:
- autobot.log: 2026-11-21T17:13:34Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- comp100-optim-check-lr002.log: BATCH DEVICE: cpu (requested cpu)
- comp100-optim-check.log: {"model": "comp100", "task": "charlm", "steps": 30, "batch": 128, "seed": 0, "d": 128, "lr": 0.002, "optim": "muon", "muon_lr": 0.00058, "base_lr": 0.002, "eval_every": null, "eval_history": [], "val_
- comp85-charlm-resume-test-s5.log: BATCH DEVICE: cpu (requested cpu)
