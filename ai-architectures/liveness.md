# Trainer liveness — 2026-12-09 02:44:22 UTC

- PID 9895 (up 00:47): `./venv/bin/python prototypes/torch_lab/train_hnet_charlm.py --device cpu --d 64 --batch 8 --steps 30 --seq-len 64 --lr 5e-3 --warmup-steps 10 --seed 0 --ckpt-interval 0 --stages 2 --hnet-hgrn2-enc-onl`

Latest log lines:
- autobot.log: 2026-12-09T02:44:22Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- cpu-screen-192-b-smoke30.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 30, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nul
- cpu-screen-192-c-phase1-smoke30.log: step 0 loss 10.399 ce 9.556 ratio 0.8424 tau 1.00
- cpu-screen-192-ctrl-smoke30.log: {"model": "comp101", "task": "charlm", "steps": 30, "batch": 8, "seed": 0, "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": null, "muon_scope": null, "muon_mech_lr": null, "muon_momen
- cpu-screen-192-hnet-ctrl-smoke30.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 30, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nul
- leak-192-a.log: leak-check PASS (vocab=1153 hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=Fal
- leak-192-b.log: leak-check PASS (vocab=1153 hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=Fal
- leak-192-c.log: leak-check PASS (vocab=1207 hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=Fal
- leak-192-d.log: leak-check PASS (vocab=1153 hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=Fal
- leak-192-leaky-b.log: leak-check FAIL (vocab=1153 hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=Fal
- leak-192-leaky-c.log: leak-check FAIL (vocab=1207 hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=Fal
- leak-192-leaky-d.log: leak-check FAIL (vocab=1153 hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=Fal
- probe-192-grad.log: PROBE PASS: (b) reproduces 169(c) on WikiText — params 1,183,952, 5-step loss 11.392 -> 6.609; phase-1 build verified — code at the union vocab (1207, stoi == MixedCharLM(0.5).stoi), params 1,190,
