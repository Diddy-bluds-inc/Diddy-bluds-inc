# Trainer liveness — 2026-12-08 03:14:07 UTC

- PID 14639 (up 11:27): `./venv/bin/python prototypes/torch_lab/train_hnet_charlm.py --device cpu --d 64 --batch 8 --steps 800 --seq-len 64 --lr 5e-3 --warmup-steps 10 --seed 1 --ckpt-interval 0 --stages 2 --hnet-bidir-enc-re`

Latest log lines:
- autobot.log: 2026-12-08T03:14:07Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- cpu-screen-185-c-seq64-seed0.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 800, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nu
- cpu-screen-185-c-seq64-seed1.log: step 500 loss 1.885 ce 1.875 ratio 0.0095 tau 0.38
- screen-185-resume.log: START cpu-screen-185-c-seq64-seed1 03:02:39
- screens-185.log: START cpu-screen-185-c-seq64-seed1 03:02:39
