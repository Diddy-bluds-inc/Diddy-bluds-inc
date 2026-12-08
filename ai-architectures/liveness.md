# Trainer liveness — 2026-12-08 01:44:15 UTC

- PID 59764 (up 04:08): `./venv/bin/python prototypes/torch_lab/train_hnet_charlm.py --device cpu --d 64 --batch 8 --steps 800 --seq-len 64 --lr 5e-3 --warmup-steps 10 --seed 1 --ckpt-interval 0 --stages 2 --eval-every 100 --`

Latest log lines:
- autobot.log: 2026-12-08T01:44:15Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- cpu-screen-185-a-seq64-seed0.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 800, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nu
- cpu-screen-185-a-seq64-seed1.log: eval step 200 val_ppl 8.961 train_loss 2.214 mean_chunk_len 3.67 router_entropy 0.667
- screen-185.log: START cpu-screen-185-a-seq64-seed1 01:40:07
- screens-185.log: START cpu-screen-185-a-seq64-seed1 01:40:07
