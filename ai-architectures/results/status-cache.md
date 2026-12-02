# Status cache — regenerated from results/*.json
(769 result files. Do not hand-edit: run `python3 scripts/build-status-cache.py`.)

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
- torch-hnet-charlm-d256-wt2-causal-lr5e3-warmup100-s16000-seq256.json: charlm steps=16000 acc=0.651
- cpu-screen-128-wtable-seq64-seed1.json: charlm steps=200 acc=0.495
- cpu-screen-128-wtable-seq64-seed0.json: charlm steps=200 acc=0.508
- cpu-screen-128-wtable-seq256-seed1.json: charlm steps=200 acc=0.551
- cpu-screen-128-wtable-seq256-seed0.json: charlm steps=200 acc=0.553
- cpu-screen-128-wtable-no-engram-seq64-seed0.json: charlm steps=200 acc=0.400
- cpu-screen-124-coconut-repeat-seq64-seed0.json: charlm steps=200 acc=0.402
- cpu-screen-124-coconut-seq256-seed1.json: charlm steps=200 acc=0.429
