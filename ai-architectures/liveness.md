# Trainer liveness — 2026-12-07 23:13:56 UTC

- PID 25582 (up 00:04): `./venv/bin/python prototypes/torch_lab/train_hnet_charlm.py --device cpu --d 64 --batch 8 --steps 200 --seq-len 256 --lr 5e-3 --warmup-steps 10 --seed 0 --ckpt-interval 0 --stages 2 --eval-every 100 -`

Latest log lines:
- autobot.log: 2026-12-07T23:13:56Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- cpu-screen-184-a-seq256-seed0.log: 
- cpu-screen-184-c-seq64-seed0.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 800, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nu
- cpu-screen-184-c-seq64-seed1.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 800, "batch": 8, "seed": 1, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nu
- screens-184.log: START cpu-screen-184-a-seq256-seed0 23:13:51
