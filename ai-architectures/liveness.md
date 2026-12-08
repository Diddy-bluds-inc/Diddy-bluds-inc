# Trainer liveness — 2026-12-08 07:14:01 UTC

- PID 15167 (up 11:30): `./venv/bin/python prototypes/torch_lab/train_hnet_charlm.py --device cpu --d 64 --batch 8 --steps 200 --seq-len 256 --lr 5e-3 --warmup-steps 10 --seed 0 --ckpt-interval 0 --stages 2 --hnet-bidir-enc -`

Latest log lines:
- autobot.log: 2026-12-08T07:14:01Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- cpu-screen-185-c-seq256-seed1.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 200, "batch": 8, "seed": 1, "init_seed_mode": "off", "d": 64, "seq_len": 256, "lr": 0.005, "optim": "adamw", "muon_lr": n
- cpu-screen-185-d-seq256-seed0.log: eval step 100 val_ppl 8.063 train_loss 2.223 mean_chunk_len 3.67 router_entropy 0.681
- screen-185-resume3.log: START cpu-screen-185-d-seq256-seed0 07:02:31
- screens-185.log: START cpu-screen-185-d-seq256-seed0 07:02:31
