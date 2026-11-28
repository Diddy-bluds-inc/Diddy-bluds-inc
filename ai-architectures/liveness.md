# Trainer liveness — 2026-11-28 08:44:05 UTC

- PID 2192 (up 01:15:33): `venv/bin/python prototypes/torch_lab/train_comp85_mqar.py --d 64 --batch 64 --steps 2000 --lr 2e-3 --seed 0 --result-name 64d-xlstm --n-pairs 64 --n-queries 64 --distinct --lattice --causal-ttt --ttt-`
- PID 11229 (up 17:30): `venv/bin/python prototypes/torch_lab/train_comp85_charlm.py --device cpu --d 64 --batch 8 --steps 200 --seq-len 64 --lr 5e-3 --warmup-steps 10 --seed 0 --ckpt-interval 0 --result-name cpu-screen-f0-st`

Latest log lines:
- autobot.log: 2026-11-28T08:44:05Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- cpu-screen-batch23.log: step 0 loss 7.587 tau 1.00
