# Status cache — regenerated from results/*.json
(403 result files. Do not hand-edit: run `python3 scripts/build-status-cache.py`.)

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
- torch-comp85-charlm-d128-wt2-cpu.json: charlm steps=1500 acc=0.787
- torch-comp99-charlm-d128-wt2.json: charlm steps=1500 acc=0.787
- torch-comp100-charlm-d128-s30-wt2-muon-lr002-all.json: charlm steps=30 acc=0.317
- torch-comp100-charlm-d128-s30-wt2-muon-lr002.json: charlm steps=30 acc=0.279
- torch-comp100-charlm-d128-s30-wt2-muon.json: charlm steps=30 acc=0.097
- torch-comp85-check-charlm-d128-s30-wt2.json: charlm steps=30 acc=0.300
- torch-comp85-joint-d512-s200-seed1.json: joint:mqar,rcopy,parity steps=200 acc=0.767
- torch-comp85-charlm-d1536-s12000-wt2.json: charlm steps=12000 acc=0.638
