# Status cache — regenerated from results/*.json
(2543 result files. Do not hand-edit: run `python3 scripts/build-status-cache.py`.)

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
- proof-201-probe-lr5e-3.json: charlm steps=200 acc=0.528
- proof-201-probe-lr2e-3.json: charlm steps=200 acc=0.484
- proof-201-probe-lr1e-2.json: charlm steps=200 acc=0.543
- proof-201-c-phase1-seq64-d128-s3000-lr1e-2-seed0.json: charlm steps=3000 acc=0.005
- proof-201-b-flat-seq64-evalonly-d128-s1500-lr1e-2-seed0.json: charlm steps=0 acc=0.595
- proof-201-b-flat-d128-s1500-lr1e-2-seed0.json: charlm steps=1500 acc=0.610
- torch-hnet2-charlm-d128-wt2-causal-lr0.005-warmup100-s100-seq256.json: charlm steps=100 acc=0.404
- verify-201-b-smoke30.json: charlm steps=30 acc=0.326
