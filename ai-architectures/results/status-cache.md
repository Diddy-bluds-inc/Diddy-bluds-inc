# Status cache — regenerated from results/*.json
(2368 result files. Do not hand-edit: run `python3 scripts/build-status-cache.py`.)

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
- cpu-screen-196-c-phase2-seq256-seed0.json: charlm steps=100 acc=0.493
- cpu-screen-196-c-phase1-evalonly-seq256-seed1.json: charlm steps=0 acc=0.466
- cpu-screen-196-c-phase1-evalonly-seq256-seed0.json: charlm steps=0 acc=0.467
- cpu-screen-196-c-phase1-seq64-seed1.json: charlm steps=400 acc=0.462
- cpu-screen-196-c-phase1-seq64-seed0.json: charlm steps=400 acc=0.461
- cpu-screen-196-b-seq64-seed1.json: charlm steps=800 acc=0.490
- cpu-screen-196-b-seq64-seed0.json: charlm steps=800 acc=0.494
- cpu-screen-196-a-seq64-seed1.json: charlm steps=800 acc=0.478
