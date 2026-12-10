# Trainer liveness — 2026-12-10 00:15:33 UTC

- PID 3245 (up 05:01): `venv/bin/python prototypes/torch_lab/train_ier_mqar.py --model ier0 --steps 2000 --n-pairs 64 --n-queries 64 --result-name 200-ier0-p64`
- PID 3246 (up 05:02): `venv/bin/python prototypes/torch_lab/train_ier_mqar.py --model ier5 --steps 2000 --n-pairs 64 --n-queries 64 --result-name 200-ier5-p64`
- PID 3247 (up 05:02): `venv/bin/python prototypes/torch_lab/train_ier_mqar.py --model ier3 --steps 2000 --n-pairs 64 --n-queries 64 --result-name 200-ier3-p64`
- PID 3248 (up 05:02): `venv/bin/python prototypes/torch_lab/train_comp85_mqar.py --d 64 --batch 64 --steps 2000 --lr 2e-3 --seed 0 --lattice --causal-ttt --n-pairs 64 --n-queries 64 --result-name 200-comp101-p64 --eval-nois`

Latest log lines:
- autobot.log: 2026-12-10T00:15:33Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- batch-200.log: --- comp101-p64 started (2026-12-10T00:10:31Z) ---
- mqar-200-comp101-p64.log: MODEL DEVICE: cpu params=327465 vocab=64
- mqar-200-ier0-p64.log: MODEL DEVICE: cpu params=99780 vocab=64 model=ier0
- mqar-200-ier3-p64.log: MODEL DEVICE: cpu params=99780 vocab=64 model=ier3
- mqar-200-ier5-p64.log: MODEL DEVICE: cpu params=99780 vocab=64 model=ier5
- smoke-200-comp101.log: {"model": "smoke-200-comp101-p16", "task": "mqar", "steps": 30, "batch": 64, "seed": 0, "d": 64, "n_pairs": 16, "n_queries": 16, "distinct": false, "key_vocab": null, "val_vocab": null, "lattice": tru
- smoke-200-ier3.log: {"model": "smoke-200-ier3-p16", "task": "mqar", "steps": 30, "batch": 64, "seed": 0, "d": 64, "n_pairs": 16, "n_queries": 16, "distinct": false, "ier_model": "ier3", "ier_n_steps": 3, "ier_read_mode":
