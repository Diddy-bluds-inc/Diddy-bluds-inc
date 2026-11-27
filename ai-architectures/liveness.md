# Trainer liveness — 2026-11-27 12:44:13 UTC

- PID 1692 (up 01:54:40): `venv/bin/python prototypes/torch_lab/train_comp85_mqar.py --d 64 --batch 64 --steps 2000 --lr 2e-3 --seed 0 --result-name 64d-c1-comp101 --n-pairs 64 --n-queries 64 --distinct --lattice --causal-ttt`
- PID 16375 (up 04:46): `venv/bin/python prototypes/torch_lab/train_comp85_charlm.py --device cpu --d 64 --batch 8 --steps 200 --seq-len 64 --lr 5e-3 --warmup-steps 10 --seed 0 --ckpt-interval 0 --result-name cpu-screen-db-he`

Latest log lines:
- autobot.log: 2026-11-27T12:44:13Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- cpu-screen-batch14.log: step 0 loss 7.592 tau 1.00
