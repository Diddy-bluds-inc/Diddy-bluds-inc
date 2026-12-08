# Trainer liveness — 2026-12-08 01:13:55 UTC

- PID 52207 (up 00:14): `./venv/bin/python prototypes/torch_lab/train_hnet_charlm.py --device cpu --d 64 --batch 8 --steps 30 --seq-len 64 --lr 5e-3 --warmup-steps 10 --seed 0 --ckpt-interval 0 --stages 2 --hnet-bidir-enc --r`

Latest log lines:
- autobot.log: 2026-12-08T01:13:55Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- leak-185-a.log: leak-check PASS (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- leak-185-b.log: leak-check PASS (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- leak-185-c.log: leak-check PASS (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- leak-185-d.log: leak-check PASS (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- leak-185-leaky-b.log: leak-check FAIL (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- leak-185-leaky-d.log: leak-check FAIL (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- probe-184-rerun-185.log: PROBE PASS
- probe-185-grad.log: PROBE PASS
- verify-185-a-smoke30.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 30, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nul
- verify-185-b-smoke30.log: step 0 loss 9.155 ce 8.011 ratio 1.1432 tau 1.00
- verify-185-ctrl-smoke30.log: {"model": "comp101", "task": "charlm", "steps": 30, "batch": 8, "seed": 0, "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": null, "muon_scope": null, "muon_mech_lr": null, "muon_momen
