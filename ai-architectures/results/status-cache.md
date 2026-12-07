# Status cache — regenerated from results/*.json
(1917 result files. Do not hand-edit: run `python3 scripts/build-status-cache.py`.)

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
- cpu-screen-181-a-seq200-g64-s256.json: charlm steps=200 acc=0.535
- cpu-screen-181-b-seq200-g64.json: charlm steps=200 acc=0.516
- cpu-screen-181-a-seq200-g64.json: charlm steps=200 acc=0.494
- cpu-screen-181-b-rand200-s256.json: charlm steps=200 acc=0.577
- cpu-screen-181-a-rand200-s256.json: charlm steps=200 acc=0.540
- cpu-screen-179-b-respread200-k10.json: charlm steps=200 acc=0.466
- cpu-screen-179-a-respread200-k10.json: charlm steps=200 acc=0.447
- cpu-screen-179-b-respread200.json: charlm steps=200 acc=0.464
