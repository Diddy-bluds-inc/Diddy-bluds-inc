# Status cache — regenerated from results/*.json
(1216 result files. Do not hand-edit: run `python3 scripts/build-status-cache.py`.)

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
- cpu-screen-156-enconly-bounds-smoke30.json: charlm steps=30 acc=0.312
- cpu-screen-156-hnet-ctrl-smoke30.json: charlm steps=30 acc=0.287
- cpu-screen-156-ctrl-smoke30.json: charlm steps=30 acc=0.294
- verify-156-driver-enconly-bounds-smoke30.json: charlm steps=30 acc=0.315
- verify-156-driver-enconly-flat-smoke30.json: charlm steps=30 acc=0.308
- verify-156-driver-hnet-ctrl-smoke30.json: charlm steps=30 acc=0.287
- verify-156-c-seq64-seed0-200step.json: charlm steps=200 acc=0.402
- verify-156-enconly-bounds-smoke30.json: charlm steps=30 acc=0.312
