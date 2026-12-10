# Trainer liveness — 2026-12-10 04:14:15 UTC

- PID 18422 (up 04:30): `venv/bin/python prototypes/torch_lab/train_ier_mqar.py --model ier3 --steps 2000 --n-pairs 16 --n-queries 16 --result-name 200-ier3-p16`
- PID 18423 (up 04:30): `venv/bin/python prototypes/torch_lab/train_ier_mqar.py --model ier0 --steps 2000 --n-pairs 16 --n-queries 16 --result-name 200-ier0-p16`
- PID 18424 (up 04:30): `venv/bin/python prototypes/torch_lab/train_ier_mqar.py --model ier5 --steps 2000 --n-pairs 16 --n-queries 16 --result-name 200-ier5-p16`
- PID 18425 (up 04:30): `venv/bin/python prototypes/torch_lab/train_comp85_mqar.py --d 64 --batch 64 --steps 2000 --lr 2e-3 --seed 0 --lattice --causal-ttt --n-pairs 16 --n-queries 16 --result-name 200-comp101-p16 --eval-nois`

Latest log lines:
- autobot.log: 2026-12-10T04:14:15Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- batch-200-nohup2.log: === wave 2 (16-pair legs) 2026-12-10T04:09:45Z ===
- batch-200.log: --- comp101-p16 started (2026-12-10T04:09:45Z) ---
- mqar-200-comp101-p16.log: CHECKPOINT step 250 -> /home/hatch/workspace/novel-ai-architecture/checkpoints/mqar-200-comp101-p16.pt
- mqar-200-ier0-p16.log: CHECKPOINT step 500 -> /home/hatch/workspace/novel-ai-architecture/checkpoints/mqar-200-ier0-p16.pt
- mqar-200-ier3-p16.log: CHECKPOINT step 250 -> /home/hatch/workspace/novel-ai-architecture/checkpoints/mqar-200-ier3-p16.pt
- mqar-200-ier5-p16.log: MODEL DEVICE: cpu params=99780 vocab=64 model=ier5
- mqar-200-ier5-p64.log: {"model": "200-ier5-p64", "task": "mqar", "steps": 2000, "batch": 64, "seed": 0, "d": 64, "n_pairs": 64, "n_queries": 64, "distinct": false, "ier_model": "ier5", "ier_n_steps": 5, "ier_read_mode": "su
