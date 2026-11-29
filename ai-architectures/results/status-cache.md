# Status cache — regenerated from results/*.json
(667 result files. Do not hand-edit: run `python3 scripts/build-status-cache.py`.)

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
- torch-comp101-charlm-d176-wt2-causal-lr5e3-warmup100-s1500-seq256-headread-perblock.json: charlm steps=1500 acc=0.602
- torch-comp101-charlm-d176-s30-wt2-causal-warmup100-seq256.json: charlm steps=30 acc=0.295
- torch-hnet-charlm-d128-wt2-causal-lr5e3-warmup100-s3000-seq256.json: charlm steps=3000 acc=0.627
- hnet1-regression-s30.json: charlm steps=30 acc=0.227
- hnet2-verify-d64-seq128-s150.json: charlm steps=150 acc=0.403
- torch-comp101-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-seq256-headread-perblock.json: charlm steps=1500 acc=0.603
- torch-comp101-charlm-d128-s30-wt2-causal-warmup100-seq256.json: charlm steps=30 acc=0.276
- torch-hnet-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-seq256.json: charlm steps=1500 acc=0.614
