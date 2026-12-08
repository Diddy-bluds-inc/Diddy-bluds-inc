# Trainer liveness — 2026-12-08 02:44:12 UTC

- PID 6764 (up 12:59): `./venv/bin/python prototypes/torch_lab/train_hnet_charlm.py --device cpu --d 64 --batch 8 --steps 800 --seq-len 64 --lr 5e-3 --warmup-steps 10 --seed 1 --ckpt-interval 0 --stages 2 --hnet-bidir-enc --`

Latest log lines:
- autobot.log: 2026-12-08T02:44:12Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- cpu-screen-185-b-seq64-seed0.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 800, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nu
- cpu-screen-185-b-seq64-seed1.log: eval step 600 val_ppl 6.634 train_loss 1.882 mean_chunk_len 4.22 router_entropy 0.668
- screen-185-resume.log: START cpu-screen-185-b-seq64-seed1 02:31:12
- screens-185.log: START cpu-screen-185-b-seq64-seed1 02:31:12
