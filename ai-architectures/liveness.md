# Trainer liveness — 2026-12-09 16:44:27 UTC

- PID 10382 (up 04:30): `./venv/bin/python prototypes/torch_lab/train_hnet_charlm.py --device cpu --d 64 --batch 8 --steps 30 --seq-len 64 --lr 5e-3 --warmup-steps 10 --seed 0 --ckpt-interval 0 --stages 2 --hnet-hgrn2-enc-onl`

Latest log lines:
- autobot.log: 2026-12-09T16:44:27Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- cpu-screen-198-b-smoke30.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 30, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nul
- cpu-screen-198-c-phase1-smoke30.log: step 0 loss 11.392 ce 10.249 ratio 1.1434 tau 1.00
- cpu-screen-198-ctrl-smoke30.log: {"model": "comp101", "task": "charlm", "steps": 30, "batch": 8, "seed": 0, "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": null, "muon_scope": null, "muon_mech_lr": null, "muon_momen
- cpu-screen-198-hnet-ctrl-smoke30.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 30, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nul
- smokes-198-run.log: === c-phase1 ===
