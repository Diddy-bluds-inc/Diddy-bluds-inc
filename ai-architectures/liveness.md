# Trainer liveness — 2026-12-09 13:43:47 UTC

- PID 22292 (up 03:33): `./venv/bin/python prototypes/torch_lab/train_hnet_charlm.py --device cpu --d 64 --batch 8 --steps 30 --seq-len 256 --lr 5e-3 --warmup-steps 10 --seed 0 --ckpt-interval 0 --stages 2 --hnet-hgrn2-enc-on`

Latest log lines:
- autobot.log: 2026-12-09T13:43:47Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- cpu-screen-197-b-smoke30.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 30, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nul
- cpu-screen-197-c-phase1-smoke30.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 30, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nul
- cpu-screen-197-ctrl-smoke30.log: {"model": "comp101", "task": "charlm", "steps": 30, "batch": 8, "seed": 0, "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": null, "muon_scope": null, "muon_mech_lr": null, "muon_momen
- cpu-screen-197-d-phase1-smoke30.log: step 0 loss 10.118 ce 9.292 ratio 0.8262 tau 1.00
- cpu-screen-197-hnet-ctrl-smoke30.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 30, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nul
- leak-197-a.log: leak-check PASS (vocab=1153 hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=Fal
- leak-197-b.log: leak-check PASS (vocab=1153 hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=Fal
- leak-197-c.log: leak-check PASS (vocab=1207 hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=Fal
- leak-197-d.log: leak-check PASS (vocab=1207 hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=Fal
- leak-197-leaky-b.log: leak-check FAIL (vocab=1153 hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=Fal
- leak-197-leaky-c.log: leak-check FAIL (vocab=1207 hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=Fal
- leak-197-leaky-d.log: leak-check FAIL (vocab=1207 hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=Fal
- probe-197-grad.log: PROBE PASS: (b) reproduces 169(c) on WikiText — params 1,183,952, 5-step loss 11.392 -> 6.609, bounds [0.0, 0.18, 0.36, 0.54], loop-off ablations bit-identical to their bases, second decoder pass co
