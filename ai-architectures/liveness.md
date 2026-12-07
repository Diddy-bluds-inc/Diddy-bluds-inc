# Trainer liveness — 2026-12-07 22:44:18 UTC

- PID 14436 (up 10:32): `./venv/bin/python prototypes/torch_lab/train_hnet_charlm.py --device cpu --d 64 --batch 8 --steps 800 --seq-len 64 --lr 5e-3 --warmup-steps 10 --seed 1 --ckpt-interval 0 --stages 2 --hnet-copy --hnet-`

Latest log lines:
- autobot.log: 2026-12-07T22:44:18Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- cpu-screen-184-b-seq64-seed0.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 800, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nu
- cpu-screen-184-b-seq64-seed1.log: eval step 600 val_ppl 6.555 train_loss 1.870 mean_chunk_len 4.36 router_entropy 0.668
- screens-184.log: START cpu-screen-184-b-seq64-seed1 22:33:46
