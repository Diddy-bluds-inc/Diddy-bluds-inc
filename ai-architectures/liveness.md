# Trainer liveness — 2026-11-28 08:13:58 UTC

- PID 2192 (up 45:26): `venv/bin/python prototypes/torch_lab/train_comp85_mqar.py --d 64 --batch 64 --steps 2000 --lr 2e-3 --seed 0 --result-name 64d-xlstm --n-pairs 64 --n-queries 64 --distinct --lattice --causal-ttt --ttt-`
- PID 7670 (up 03:27): `venv/bin/python prototypes/torch_lab/train_comp85_charlm.py --device cpu --d 64 --batch 8 --steps 200 --seq-len 64 --lr 5e-3 --warmup-steps 10 --seed 1 --ckpt-interval 0 --result-name cpu-screen-f0-re`

Latest log lines:
- autobot.log: 2026-11-28T08:13:58Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- cpu-screen-batch22.log: z-produnit: ttt_recon=0.884
