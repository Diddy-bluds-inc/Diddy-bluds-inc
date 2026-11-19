# Status cache — regenerated from results/*.json
(353 result files. Do not hand-edit: run `python3 scripts/build-status-cache.py`.)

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
- torch-comp81-joint-d110-seed1.json: joint:mqar,rcopy,parity steps=2000 acc=0.913
- torch-comp86-charlm-d110-s5-wt2.json: charlm steps=5 acc=0.205
- torch-comp81-joint-d110-s200.json: joint:mqar,rcopy,parity steps=200 acc=0.800
- torch-comp85-charlm-d128-s30-wt2.json: charlm steps=30 acc=0.300
- torch-comp85-charlm-d128-wt2.json: charlm steps=1500 acc=0.747
- torch-comp85-joint-seed1.json: joint:mqar,rcopy,parity steps=2000 acc=0.898
- torch-comp85-charlm-d128-s5-wt2.json: charlm steps=5 acc=0.242
- torch-comp85-joint-s200.json: joint:mqar,rcopy,parity steps=200 acc=0.792
