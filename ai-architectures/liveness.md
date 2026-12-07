# Trainer liveness — 2026-12-07 01:13:15 UTC

- PID 17487 (up 00:07): `venv/bin/python prototypes/torch_lab/train_hnet_charlm.py --device cpu --d 64 --batch 8 --steps 30 --seq-len 64 --lr 5e-3 --warmup-steps 10 --seed 0 --ckpt-interval 0 --lm-data code --stages 2 --resul`

Latest log lines:
- autobot.log: 2026-12-07T01:13:15Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- cpu-screen-179-a-random30.log: MODEL DEVICE: cpu (requested cpu) params=755279 vocab=224
- cpu-screen-179-a-smoke30.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 30, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nul
- cpu-screen-179-b-smoke30.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 30, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nul
- cpu-screen-179-c-smoke30.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 30, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nul
- cpu-screen-179-ctrl-smoke30.log: {"model": "comp101", "task": "charlm", "steps": 30, "batch": 8, "seed": 0, "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": null, "muon_scope": null, "muon_mech_lr": null, "muon_momen
- cpu-screen-179-d-smoke30.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 30, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nul
- probe-179-grad.log: PROBE PASS: (b) 169(c) reproduces exactly — params 1,183,952 / 1,064,111, 5-step losses 11.392 -> 6.609 (WikiText) / 10.608 -> 5.750 (code); the state interface covers all 10 carried blocks (encoder
