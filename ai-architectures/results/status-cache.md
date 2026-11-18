# Status cache — regenerated from results/*.json
(317 result files. Do not hand-edit: run `python3 scripts/build-status-cache.py`.)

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

## Gates: 2 PASS / 20 FAIL of 22 gate files

## Most recent results
- torch-load67-mqar-s200-lam0.0-tp64.json: mqar steps=200 acc=0.795
- torch-load64-mqar-s200-lam0.0-tp64.json: mqar steps=200 acc=0.210
- torch-load75-mqar-s200-lam0.0-tp64.json: mqar steps=200 acc=0.809
- torch-load74-mqar-s200-lam0.0-tp64.json: mqar steps=200 acc=0.739
- torch-comp76-gate-rcopy.json: None steps=2000 acc=None
- torch-load75-copy-s60-lam0.0.json: copy steps=60 acc=0.615
- torch-load74-copy-s60-lam0.0.json: copy steps=60 acc=0.548
- torch-comp76-joint-s60.json: joint:mqar,rcopy,parity steps=60 acc=0.024
