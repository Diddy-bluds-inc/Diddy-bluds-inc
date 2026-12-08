# Trainer liveness — 2026-12-08 05:14:04 UTC

- PID 17660 (up 07:16): `./venv/bin/python prototypes/torch_lab/train_hnet_charlm.py --device cpu --d 64 --batch 8 --steps 200 --seq-len 256 --lr 5e-3 --warmup-steps 10 --seed 0 --ckpt-interval 0 --stages 2 --eval-every 100 -`

Latest log lines:
- autobot.log: 2026-12-08T05:14:04Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- cpu-screen-185-a-seq256-seed0.log: eval step 100 val_ppl 8.068 train_loss 2.227 mean_chunk_len 3.49 router_entropy 0.681
- cpu-screen-185-d-seq64-seed1.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 800, "batch": 8, "seed": 1, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nu
- screen-185-resume2.log: START cpu-screen-185-a-seq256-seed0 05:06:47
- screens-185.log: START cpu-screen-185-a-seq256-seed0 05:06:47
