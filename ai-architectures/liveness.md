# Trainer liveness — 2026-12-08 00:14:20 UTC

- PID 37540 (up 10:10): `./venv/bin/python prototypes/torch_lab/train_hnet_charlm.py --device cpu --d 64 --batch 8 --steps 200 --seq-len 256 --lr 5e-3 --warmup-steps 10 --seed 0 --ckpt-interval 0 --stages 2 --hnet-copy --hnet`

Latest log lines:
- autobot.log: 2026-12-08T00:14:20Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- cpu-screen-184-b-seq256-seed1.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 200, "batch": 8, "seed": 1, "init_seed_mode": "off", "d": 64, "seq_len": 256, "lr": 0.005, "optim": "adamw", "muon_lr": n
- cpu-screen-184-c-seq256-seed0.log: eval step 100 val_ppl 8.212 train_loss 2.248 mean_chunk_len 3.36 router_entropy 0.683
- screens-184.log: START cpu-screen-184-c-seq256-seed0 00:04:10
