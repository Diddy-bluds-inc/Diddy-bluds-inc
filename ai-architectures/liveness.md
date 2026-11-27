# Trainer liveness — 2026-11-27 11:14:27 UTC

- PID 1692 (up 24:55): `venv/bin/python prototypes/torch_lab/train_comp85_mqar.py --d 64 --batch 64 --steps 2000 --lr 2e-3 --seed 0 --result-name 64d-c1-comp101 --n-pairs 64 --n-queries 64 --distinct --lattice --causal-ttt`
- PID 3083 (up 05:32): `venv/bin/python prototypes/torch_lab/train_comp85_charlm.py --device cpu --d 64 --batch 8 --steps 200 --seq-len 64 --lr 5e-3 --warmup-steps 10 --seed 0 --ckpt-interval 0 --result-name cpu-screen-cd-he`

Latest log lines:
- autobot.log: 2026-11-27T11:14:14Z tick done
- cpu-screen-batch13.log: step 0 loss 7.592 tau 1.00
- pending-pushes.log: 2026-11-27T11:13:35Z QUOTA: needs 2700s, only 1.66h left (2h reserve) — holding
