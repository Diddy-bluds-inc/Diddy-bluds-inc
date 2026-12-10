# Status cache — regenerated from results/*.json
(2554 result files. Do not hand-edit: run `python3 scripts/build-status-cache.py`.)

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
- proof-201-d-phase1-seq256-d128-s750-lr5e-3-seed0.json: charlm steps=750 acc=0.607
- proof-201-d-long-short-seq256-evalonly-d128-s1500-lr5e-3-seed0.json: charlm steps=0 acc=0.606
- proof-201-d-long-short-d128-s1500-lr5e-3-seed0.json: charlm steps=3000 acc=0.593
- proof-201-c-short-long-seq64-evalonly-d128-s1500-lr5e-3-seed0.json: charlm steps=0 acc=0.598
- proof-201-c-short-long-d128-s1500-lr5e-3-seed0.json: charlm steps=750 acc=0.616
- proof-201-c-phase1-seq64-d128-s3000-lr5e-3-seed0.json: charlm steps=3000 acc=0.586
- proof-201-b-flat-seq64-evalonly-d128-s1500-lr5e-3-seed0.json: charlm steps=0 acc=0.607
- proof-201-b-flat-d128-s1500-lr5e-3-seed0.json: charlm steps=1500 acc=0.624
