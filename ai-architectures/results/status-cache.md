# Status cache — regenerated from results/*.json
(1423 result files. Do not hand-edit: run `python3 scripts/build-status-cache.py`.)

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
- cpu-screen-164-b-seq64-seed0.json: charlm steps=200 acc=0.408
- cpu-screen-164-a-seq64-seed1.json: charlm steps=200 acc=0.396
- cpu-screen-164-a-seq64-seed0.json: charlm steps=200 acc=0.404
- cpu-screen-164-enconly-bounds-loop-unshared-enc2-smoke30.json: charlm steps=30 acc=0.318
- cpu-screen-164-enconly-bounds-loop-unshared-enc1-smoke30.json: charlm steps=30 acc=0.315
- cpu-screen-164-hnet-ctrl-smoke30.json: charlm steps=30 acc=0.287
- cpu-screen-164-ctrl-smoke30.json: charlm steps=30 acc=0.294
- verify-164-driver-161c-smoke30.json: charlm steps=30 acc=0.313
