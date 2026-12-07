# Trainer liveness — 2026-12-07 06:13:57 UTC

- PID 8334 (up 00:44): `./venv/bin/python prototypes/torch_lab/train_hnet_charlm.py --device cpu --d 64 --batch 8 --steps 30 --seq-len 64 --lr 5e-3 --warmup-steps 10 --seed 0 --ckpt-interval 0 --lm-data code --stages 2 --hne`

Latest log lines:
- autobot.log: 2026-12-07T06:13:57Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- cpu-screen-181-a-smoke30.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 30, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nul
- cpu-screen-181-b-smoke30.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 30, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nul
- cpu-screen-181-c-smoke30.log: step 0 loss 10.368 ce 9.489 ratio 0.8792 tau 1.00
- cpu-screen-181-ctrl-smoke30.log: {"model": "comp101", "task": "charlm", "steps": 30, "batch": 8, "seed": 0, "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": null, "muon_scope": null, "muon_mech_lr": null, "muon_momen
- cpu-screen-181-d-smoke30.log: train_hnet_charlm.py: error: argument --lm-data: expected one argument
- cpu-screen-181-wt-a-smoke30.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 30, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nul
- cpu-screen-181-wt-b-smoke30.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 30, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nul
- cpu-screen-181-wt-c-smoke30.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 30, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": nul
- leak-181-a-hnet2leaky.log: leak-check FAIL (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=True lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn=
- leak-181-a.log: leak-check PASS (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- leak-181-b-hgrn2leaky.log: leak-check FAIL (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- leak-181-b-vecleaky.log: leak-check FAIL (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- leak-181-b.log: leak-check PASS (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- leak-181-c-futureleaky.log: leak-check FAIL (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- leak-181-c-hgrn2leaky.log: leak-check FAIL (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- leak-181-c-vecleaky.log: leak-check FAIL (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- leak-181-c.log: leak-check PASS (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- leak-181-d-futureleaky.log: leak-check FAIL (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- leak-181-d-hgrn2leaky.log: leak-check FAIL (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- leak-181-d-vecleaky.log: leak-check FAIL (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- leak-181-d.log: leak-check PASS (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- leak-181-run.log: LEAK-181-RUN DONE 06:05:37
- probe-181-b-s256-leg.log: {"model": "hnet2", "stages": 2, "multiscale": null, "task": "charlm", "steps": 200, "batch": 8, "seed": 0, "init_seed_mode": "off", "d": 64, "seq_len": 256, "lr": 0.005, "optim": "adamw", "muon_lr": n
- smokes-181-bcd-run.log: === cpu-screen-181-c-smoke30 06:13:12 ===
- smokes-181-code-run.log: === cpu-screen-181-a-smoke30 06:09:48 ===
- smokes-181-run.log: SMOKES-181-RUN DONE 06:11:05
