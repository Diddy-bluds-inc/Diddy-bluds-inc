# Trainer liveness — 2026-12-07 23:43:53 UTC

- PID 30149 (up 04:47): `./venv/bin/python prototypes/torch_lab/train_hnet_charlm.py --device cpu --d 64 --batch 8 --steps 200 --seq-len 256 --lr 5e-3 --warmup-steps 10 --seed 0 --ckpt-interval 0 --stages 2 --hnet-copy --hnet`

Latest log lines:
- autobot.log: 2026-12-07T23:43:53Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- cpu-screen-184-a-seq256-seed1.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 200, "batch": 8, "seed": 1, "init_seed_mode": "off", "d": 64, "seq_len": 256, "lr": 0.005, "optim": "adamw", "muon_lr": n
- cpu-screen-184-b-seq256-seed0.log: step 0 loss 7.077 ce 5.922 ratio 1.1547 tau 1.00
- screens-184.log: START cpu-screen-184-b-seq256-seed0 23:39:05
