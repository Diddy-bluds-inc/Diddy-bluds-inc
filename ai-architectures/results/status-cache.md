# Status cache — regenerated from results/*.json
(656 result files. Do not hand-edit: run `python3 scripts/build-status-cache.py`.)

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
- torch-comp101-joint-s200-kra.json: joint:mqar,rcopy,parity steps=200 acc=0.851
- torch-comp101-joint-s200.json: joint:mqar,rcopy,parity steps=200 acc=0.847
- mqar-128d-c1-comp101.json: mqar_distinct steps=200 acc=0.999
- cpu-screen-seq256-h2-e2mom-perblock-seed1.json: charlm steps=200 acc=0.436
- cpu-screen-seq256-h2-e2mom-perblock.json: charlm steps=200 acc=0.444
- cpu-screen-seq256-h1-origin-perblock-seed1.json: charlm steps=200 acc=0.437
- cpu-screen-seq256-h1-origin-perblock.json: charlm steps=200 acc=0.445
- mqar-64d-reset.json: mqar_distinct steps=2000 acc=0.999
