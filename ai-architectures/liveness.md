# Trainer liveness — 2026-11-27 09:13:57 UTC

- PID 1695 (up 04:18): `venv/bin/python prototypes/torch_lab/train_comp85_charlm.py --device cpu --d 64 --batch 8 --steps 200 --seq-len 64 --lr 5e-3 --warmup-steps 10 --seed 0 --ckpt-interval 0 --result-name cpu-screen-ba-he`
- PID 1709 (up 04:17): `venv/bin/python prototypes/torch_lab/train_comp85_mqar.py --d 64 --batch 64 --steps 2000 --lr 2e-3 --seed 0 --result-name 64d-c1-comp101 --n-pairs 64 --n-queries 64 --distinct --lattice --causal-ttt`

Latest log lines:
- autobot.log: 2026-11-27T09:13:57Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- cpu-screen-batch12.log: step 0 loss 7.592 tau 1.00
- cpu-screen-smoke12.log: === smoke12 done 2026-11-27T08:59:45Z ===
- mqar64d-relaunch6.log: --- 64d-c1-comp101 : --lattice --causal-ttt (2026-11-27T09:09:40Z) ---
- mqar64d-screen-batch-mqar64d.log: MODEL DEVICE: cpu params=327465 vocab=64
