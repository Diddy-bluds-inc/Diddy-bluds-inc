# Trainer liveness — 2026-12-10 02:14:32 UTC

- PID 6712 (up 58:50): `venv/bin/python prototypes/torch_lab/train_ier_mqar.py --model ier5 --steps 2000 --n-pairs 64 --n-queries 64 --result-name 200-ier5-p64`
- PID 6715 (up 58:50): `venv/bin/python prototypes/torch_lab/train_comp85_mqar.py --d 64 --batch 64 --steps 2000 --lr 2e-3 --seed 0 --lattice --causal-ttt --n-pairs 64 --n-queries 64 --result-name 200-comp101-p64 --eval-nois`
- PID 6716 (up 58:50): `venv/bin/python prototypes/torch_lab/train_ier_mqar.py --model ier3 --steps 2000 --n-pairs 64 --n-queries 64 --result-name 200-ier3-p64`

Latest log lines:
- autobot.log: 2026-12-10T02:14:32Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- batch-200.log: --- ier0-p64 exit 0 (2026-12-10T02:01:25Z) ---
- mqar-200-comp101-p64.log: CHECKPOINT step 1000 -> /home/hatch/workspace/novel-ai-architecture/checkpoints/mqar-200-comp101-p64.pt
- mqar-200-ier0-p64.log: {"model": "200-ier0-p64", "task": "mqar", "steps": 2000, "batch": 64, "seed": 0, "d": 64, "n_pairs": 64, "n_queries": 64, "distinct": false, "ier_model": "ier0", "ier_n_steps": 0, "ier_read_mode": "su
- mqar-200-ier3-p64.log: CHECKPOINT step 750 -> /home/hatch/workspace/novel-ai-architecture/checkpoints/mqar-200-ier3-p64.pt
