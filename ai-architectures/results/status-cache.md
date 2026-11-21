# Status cache — regenerated from results/*.json
(386 result files. Do not hand-edit: run `python3 scripts/build-status-cache.py`.)

## Recall leaders (MQAR headline, 2000/6000 steps)
- torch-load54-mqar-lam0.0.json: MQAR 0.947 (steps 2000, d=64, train_pairs=8)
- torch-load54-mqar-lam0.0-lo1.0.json: MQAR 0.946 (steps 2000, d=64, train_pairs=8)
- torch-load56-mqar-lam0.0-mix8-64.json: MQAR 0.945 (steps 2000, d=64, train_pairs=8)
- torch-load54-mqar-lam0.0-lo0.1.json: MQAR 0.944 (steps 2000, d=64, train_pairs=8)
- torch-load75-mqar-lam0.0-tp64.json: MQAR 0.942 (steps 2000, d=64, train_pairs=64)
  (compare only within the same train_pairs: 8-pair headlines run easier than 64-pair ones.)

## Parity solves (100%)
- torch-bincount-parity-d128.json: bincount d=128
- torch-bincount-parity-seed1.json: bincount d=64

## Gates: 3 PASS / 29 FAIL of 32 gate files

## Most recent results
- torch-load74-ab200-fast-mqar-s200-lam0.0-tp64.json: mqar steps=200 acc=0.742
- torch-load74-ab200-old-mqar-s200-lam0.0-tp64.json: mqar steps=200 acc=0.739
- torch-trm_ttt-charlm-d128-seed1-wt103.json: charlm steps=1500 acc=0.649
- torch-comp85-charlm-d128-seed1-wt103.json: charlm steps=1500 acc=0.744
- torch-comp85-charlm-d1536-s3000-wt2.json: charlm steps=3000 acc=0.598
- torch-comp85-joint-d128-seed1.json: joint:mqar,rcopy,parity steps=2000 acc=0.918
- torch-comp85-joint-d128-s200-seed1.json: joint:mqar,rcopy,parity steps=200 acc=0.827
- torch-comp85-joint-seed2.json: joint:mqar,rcopy,parity steps=2000 acc=0.917
