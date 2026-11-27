# Trainer liveness — 2026-11-27 10:44:37 UTC

- PID 1709 (up 01:34:56): `venv/bin/python prototypes/torch_lab/train_comp85_mqar.py --d 64 --batch 64 --steps 2000 --lr 2e-3 --seed 0 --result-name 64d-c1-comp101 --n-pairs 64 --n-queries 64 --distinct --lattice --causal-ttt`
- PID 13905 (up 06:22): `venv/bin/python prototypes/torch_lab/train_comp85_charlm.py --device cpu --d 64 --batch 8 --steps 200 --seq-len 64 --lr 5e-3 --warmup-steps 10 --seed 0 --ckpt-interval 0 --result-name cpu-screen-ca-he`

Latest log lines:
- autobot.log: 2026-11-27T10:44:36Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- cpu-screen-batch13.log: step 0 loss 7.592 tau 1.00
- cpu-screen-smoke13.log: === smokes done 2026-11-27T10:33:50Z ===
