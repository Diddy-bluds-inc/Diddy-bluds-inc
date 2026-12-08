# Trainer liveness — 2026-12-08 04:14:03 UTC

- PID 1782 (up 04:41): `./venv/bin/python -u prototypes/torch_lab/train_hnet_charlm.py --device cpu --d 64 --batch 8 --steps 800 --seq-len 64 --lr 5e-3 --warmup-steps 10 --seed 0 --ckpt-interval 0 --stages 2 --hnet-bidir-enc`

Latest log lines:
- autobot.log: 2026-12-08T04:14:03Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- cpu-screen-185-b-smoke30.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 30, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nul
- cpu-screen-185-c-smoke30.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 30, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nul
- cpu-screen-185-d-smoke30.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 30, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nul
- cpu-screen-185-hnet-ctrl-smoke30.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 30, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nul
- leak-185-a.log: leak-check PASS (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- leak-185-b.log: leak-check PASS (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- leak-185-c.log: leak-check PASS (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- leak-185-d.log: leak-check PASS (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- leak-185-leaky-b.log: leak-check FAIL (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- leak-185-leaky-d.log: leak-check FAIL (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- probe-185-grad.log: PROBE PASS
- verify-185-d-fix-seq64-seed0.log: eval step 100 val_ppl 10.472 train_loss 2.425 mean_chunk_len 3.01 router_entropy 0.664
