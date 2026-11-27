# Trainer liveness — 2026-11-27 10:14:01 UTC

- PID 1709 (up 01:04:21): `venv/bin/python prototypes/torch_lab/train_comp85_mqar.py --d 64 --batch 64 --steps 2000 --lr 2e-3 --seed 0 --result-name 64d-c1-comp101 --n-pairs 64 --n-queries 64 --distinct --lattice --causal-ttt`
- PID 10169 (up 02:14): `venv/bin/python prototypes/torch_lab/train_comp85_charlm.py --device cpu --d 64 --batch 8 --steps 30 --seq-len 64 --lr 5e-3 --warmup-steps 10 --seed 0 --ckpt-interval 0 --result-name cpu-screen-smoke-`

Latest log lines:
- autobot.log: 2026-11-27T10:14:01Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- cpu-screen-ba-headread-all-seed1.log: {"model": "comp101", "task": "charlm", "steps": 200, "batch": 8, "seed": 1, "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": null, "muon_mech_lr": null, "base_lr": null, "eval_every":
- cpu-screen-smoke13.log: step 0 loss 7.592 tau 1.00
