# Status cache — regenerated from results/*.json
(683 result files. Do not hand-edit: run `python3 scripts/build-status-cache.py`.)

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
- cpu-screen-seq256-hnet-ratio6.json: charlm steps=200 acc=0.435
- cpu-screen-seq256-hnet-ratio3.json: charlm steps=200 acc=0.438
- cpu-screen-seq256-hnet-fixed8.json: charlm steps=200 acc=0.432
- cpu-screen-seq256-hnet-fixed4.json: charlm steps=200 acc=0.430
- cpu-screen-seq256-hnet.json: charlm steps=200 acc=0.437
- torch-comp101-charlm-d176-s30-seed1-wt2-causal-warmup100-seq256.json: charlm steps=30 acc=0.293
- torch-comp101-charlm-d176-wt2-causal-lr5e3-warmup100-s1500-seq256-headread-perblock-seed1.json: charlm steps=1500 acc=0.603
- torch-hnet-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-seq256-seed1.json: charlm steps=1500 acc=0.614
