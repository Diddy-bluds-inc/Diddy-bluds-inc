# Status cache — regenerated from results/*.json
(2116 result files. Do not hand-edit: run `python3 scripts/build-status-cache.py`.)

## Recall leaders (MQAR headline, 2000/6000 steps)
- mqar-xlstm.json: MQAR 0.951 (steps 2000, d=64, train_pairs=None)
- mqar-c1-comp101.json: MQAR 0.949 (steps 2000, d=64, train_pairs=None)
- mqar-reset.json: MQAR 0.949 (steps 2000, d=64, train_pairs=None)
- torch-load54-mqar-lam0.0.json: MQAR 0.947 (steps 2000, d=64, train_pairs=8)
- torch-load54-mqar-lam0.0-lo1.0.json: MQAR 0.946 (steps 2000, d=64, train_pairs=8)
  (compare only within the same train_pairs: 8-pair headlines run easier than 64-pair ones.)

## Parity solves (100%)
- torch-bincount-parity-d128.json: bincount d=128
- torch-bincount-parity-seed1.json: bincount d=64

## Gates: 3 PASS / 29 FAIL of 32 gate files

## Most recent results
- verify-172-paired-d-on-3thread-smoke30.json: charlm steps=30 acc=0.312
- verify-172-paired-c-on-3thread-smoke30.json: charlm steps=30 acc=0.297
- verify-172-paired-b-on-3thread-smoke30.json: charlm steps=30 acc=0.310
- verify-172-paired-a-on-3thread-smoke30.json: charlm steps=30 acc=0.282
- verify-172-paired-d-off-3thread-smoke30.json: charlm steps=30 acc=0.311
- verify-172-paired-c-off-3thread-smoke30.json: charlm steps=30 acc=0.292
- verify-172-paired-b-off-3thread-smoke30.json: charlm steps=30 acc=0.316
- verify-172-paired-d-off-rerun-smoke30.json: charlm steps=30 acc=0.308
