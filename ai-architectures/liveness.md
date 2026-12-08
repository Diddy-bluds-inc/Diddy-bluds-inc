# Trainer liveness — 2026-12-08 04:44:04 UTC

- PID 9556 (up 11:11): `./venv/bin/python prototypes/torch_lab/train_hnet_charlm.py --device cpu --d 64 --batch 8 --steps 800 --seq-len 64 --lr 5e-3 --warmup-steps 10 --seed 0 --ckpt-interval 0 --stages 2 --hnet-bidir-enc --`

Latest log lines:
- autobot.log: 2026-12-08T04:44:04Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- cpu-screen-185-d-seq64-seed0.log: step 500 loss 1.916 ce 1.913 ratio 0.0028 tau 0.38
- screen-185-resume2.log: START cpu-screen-185-d-seq64-seed0 04:32:53
- screens-185.log: START cpu-screen-185-d-seq64-seed0 04:32:53
- verify-185-d-fix-seq64-seed0.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 800, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nu
