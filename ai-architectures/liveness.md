# Trainer liveness — 2026-11-27 14:44:28 UTC

- PID 34325 (up 09:47): `venv/bin/python prototypes/torch_lab/train_comp85_mqar.py --d 64 --batch 64 --steps 2000 --lr 2e-3 --seed 0 --result-name 64d-c1-comp101 --n-pairs 64 --n-queries 64 --distinct --lattice --causal-ttt`
- PID 34909 (up 02:24): `venv/bin/python prototypes/torch_lab/train_comp85_charlm.py --device cpu --d 64 --batch 8 --steps 200 --seq-len 64 --lr 5e-3 --warmup-steps 10 --seed 0 --ckpt-interval 0 --result-name cpu-screen-eb-he`

Latest log lines:
- autobot.log: 2026-11-27T14:44:28Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- cpu-screen-batch15.log: step 0 loss 7.592 tau 1.00
- cpu-screen-smoke15.log: === smokes done 2026-11-27T14:34:02Z ===
- mqar64d-screen-batch-mqar64d.log: MODEL DEVICE: cpu params=327465 vocab=64
