# Trainer liveness — 2026-12-08 05:44:11 UTC

- PID 25045 (up 13:59): `./venv/bin/python prototypes/torch_lab/train_hnet_charlm.py --device cpu --d 64 --batch 8 --steps 200 --seq-len 256 --lr 5e-3 --warmup-steps 10 --seed 0 --ckpt-interval 0 --stages 2 --hnet-bidir-enc -`

Latest log lines:
- autobot.log: 2026-12-08T05:44:11Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- cpu-screen-185-a-seq256-seed1.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 200, "batch": 8, "seed": 1, "init_seed_mode": "off", "d": 64, "seq_len": 256, "lr": 0.005, "optim": "adamw", "muon_lr": n
- cpu-screen-185-b-seq256-seed0.log: eval step 100 val_ppl 8.115 train_loss 2.224 mean_chunk_len 4.04 router_entropy 0.681
- screen-185-resume2.log: START cpu-screen-185-b-seq256-seed0 05:30:11
- screens-185.log: START cpu-screen-185-b-seq256-seed0 05:30:11
