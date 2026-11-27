# Trainer liveness — 2026-11-27 13:43:39 UTC

- PID 1692 (up 02:54:06): `venv/bin/python prototypes/torch_lab/train_comp85_mqar.py --d 64 --batch 64 --steps 2000 --lr 2e-3 --seed 0 --result-name 64d-c1-comp101 --n-pairs 64 --n-queries 64 --distinct --lattice --causal-ttt`
- PID 19798 (up 47:14): `venv/bin/python prototypes/torch_lab/train_comp85_mqar.py --d 64 --batch 64 --steps 5 --lr 2e-3 --seed 0 --result-name probe-timing-64d --n-pairs 64 --n-queries 64 --distinct --lattice --causal-ttt`
- PID 24650 (up 06:06): `venv/bin/python prototypes/torch_lab/train_comp85_charlm.py --device cpu --d 64 --batch 8 --steps 200 --seq-len 64 --lr 5e-3 --warmup-steps 10 --seed 1 --ckpt-interval 0 --result-name cpu-screen-dc-he`

Latest log lines:
- autobot.log: 2026-11-27T13:43:39Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- cpu-screen-da-db-dc-dd-seed1.log: step 0 loss 7.504 tau 1.00
