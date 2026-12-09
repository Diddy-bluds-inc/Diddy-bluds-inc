# Status cache — regenerated from results/*.json
(2459 result files. Do not hand-edit: run `python3 scripts/build-status-cache.py`.)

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
- cli-199-c-off-evalonly.json: charlm steps=0 acc=0.161
- cli-199-c-train5.json: charlm steps=5 acc=0.161
- cpu-screen-199-c-off-check-smoke30.json: charlm steps=30 acc=0.310
- cpu-screen-199-d-smoke30.json: charlm steps=30 acc=0.308
- cpu-screen-199-c-smoke30.json: charlm steps=30 acc=0.310
- cpu-screen-199-b-smoke30.json: charlm steps=30 acc=0.310
- cpu-screen-199-hnet-ctrl-smoke30.json: charlm steps=30 acc=0.287
- cpu-screen-199-ctrl-smoke30.json: charlm steps=30 acc=0.294
