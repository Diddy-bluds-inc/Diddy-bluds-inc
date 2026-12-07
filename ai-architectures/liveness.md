# Trainer liveness — 2026-12-07 02:13:53 UTC

- PID 7946 (up 04:24): `./venv/bin/python prototypes/torch_lab/train_hnet_charlm.py --device cpu --d 64 --batch 8 --steps 200 --seq-len 64 --lr 5e-3 --warmup-steps 10 --seed 0 --ckpt-interval 0 --lm-data code --stages 2 --hn`

Latest log lines:
- autobot.log: 2026-12-07T02:13:53Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- cpu-screen-179-a-rand200-g64.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 200, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nu
- cpu-screen-179-a-seq200-g64.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 200, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nu
- cpu-screen-179-b-rand200-g64.log: eval step 100 val_ppl 8.815 train_loss 2.238 mean_chunk_len 5.09 router_entropy 0.652
- cpu-screen-179-b-seq200-g64.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 200, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nu
- diag179-g64-driver.log: START cpu-screen-179-b-rand200-g64 02:09:28
- diag179-g64.log: START cpu-screen-179-b-rand200-g64 02:09:28
- probe-179-grad-g64.log: PROBE PASS: (b) 169(c) reproduces exactly — params 1,183,952 / 1,064,111, 5-step losses 11.392 -> 6.609 (WikiText) / 10.608 -> 5.750 (code); the state interface covers all 10 carried blocks (encoder
- probe-179-grad.log: PROBE PASS: (b) 169(c) reproduces exactly — params 1,183,952 / 1,064,111, 5-step losses 11.392 -> 6.609 (WikiText) / 10.608 -> 5.750 (code); the state interface covers all 10 carried blocks (encoder
