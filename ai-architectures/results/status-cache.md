# Status cache — regenerated from results/*.json
(678 result files. Do not hand-edit: run `python3 scripts/build-status-cache.py`.)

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
- torch-comp101-charlm-d176-s30-seed1-wt2-causal-warmup100-seq256.json: charlm steps=30 acc=0.293
- torch-comp101-charlm-d176-wt2-causal-lr5e3-warmup100-s1500-seq256-headread-perblock-seed1.json: charlm steps=1500 acc=0.603
- torch-hnet-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-seq256-seed1.json: charlm steps=1500 acc=0.614
- torch-hnet-charlm-d256-wt2-causal-lr5e3-warmup100-s12000-seq256.json: charlm steps=12000 acc=0.646
- torch-hnet2-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-seq256.json: charlm steps=1500 acc=0.615
- torch-hnet2-charlm-d128-wt2-causal-lr0.005-warmup100-s100-seq256.json: charlm steps=100 acc=0.385
- torch-hnet-charlm-d256-wt2-causal-lr5e3-warmup100-s5000-seq256.json: charlm steps=5000 acc=0.637
- torch-hnet-charlm-d256-wt2-causal-lr0.005-warmup100-s30-seq256.json: charlm steps=30 acc=0.298
