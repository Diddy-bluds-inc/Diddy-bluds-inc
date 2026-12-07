# Trainer liveness — 2026-12-07 11:44:54 UTC

- PID 19561 (up 02:07): `./venv/bin/python prototypes/torch_lab/train_hnet_charlm.py --device cpu --d 64 --batch 8 --steps 30 --seq-len 64 --lr 5e-3 --warmup-steps 10 --seed 0 --ckpt-interval 0 --stages 2 --result-name verify`

Latest log lines:
- autobot.log: 2026-12-07T11:44:54Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- gates-smokes-183.log: ctrl smoke rc=0
- leak-183-a.log: leak-check PASS (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- leak-183-b.log: leak-check PASS (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- leak-183-c.log: leak-check PASS (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- leak-183-d.log: leak-check PASS (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- leak-183-leaky-vec-c.log: leak-check FAIL (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- leak-183-leaky-vec-d.log: leak-check FAIL (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- leak-183-leaky-vq-c.log: leak-check FAIL (hnet=False hnet_leaky=False hnet_multiscale=None hnet2=True hnet2_leaky=False lattice=False causal_ttt=False deltanet=False gdn2=False march=False focus=False hyperloop=False longhorn
- probe-183.log: PROBE PASS: VQ flag validation raises on every undefined combination (vq + continuous, vq-leaky without vq, vq-k 1, vq-beta -0.1) and the K=2 boundary builds, params 875,120 / 918,528 / 1,183,952 / 1,
- verify-183-a-smoke30.log: step 0 loss 8.937 ce 7.791 ratio 1.1463 tau 1.00
- verify-183-ctrl-smoke30.log: {"model": "comp101", "task": "charlm", "steps": 30, "batch": 8, "seed": 0, "d": 64, "seq_len": 64, "lr": 0.005, "optim": "adamw", "muon_lr": null, "muon_scope": null, "muon_mech_lr": null, "muon_momen
