# Status cache — regenerated from results/*.json
(965 result files. Do not hand-edit: run `python3 scripts/build-status-cache.py`.)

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
- verify-145-preview-seq64-seed0.json: charlm steps=200 acc=0.410
- verify-145-vector-smoke30.json: charlm steps=30 acc=0.290
- verify-145-flat-smoke30.json: charlm steps=30 acc=0.285
- verify-145-hgrn2-smoke30.json: charlm steps=30 acc=0.295
- verify-145-ctrl-smoke30.json: charlm steps=30 acc=0.294
- cpu-screen-144-r1-seq256-seed0.json: charlm steps=200 acc=0.365
- cpu-screen-144-r1-seq64-seed0.json: charlm steps=200 acc=0.347
- cpu-screen-144-unshared-seq256-seed1.json: charlm steps=200 acc=0.371
