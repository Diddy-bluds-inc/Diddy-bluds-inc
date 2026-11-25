# Status cache — regenerated from results/*.json
(478 result files. Do not hand-edit: run `python3 scripts/build-status-cache.py`.)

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
- torch-comp101-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-deltanet-longhorn.json: charlm steps=1500 acc=0.598
- torch-comp101-charlm-d128-s30-wt2-causal-warmup100-longhorn.json: charlm steps=30 acc=0.290
- torch-comp101-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-deltanet-hyperloop.json: charlm steps=1500 acc=0.597
- torch-comp101-charlm-d128-s30-wt2-causal-warmup100-hyperloop.json: charlm steps=30 acc=0.284
- torch-comp101-charlm-d512-wt2-causal-lr5e3-warmup100-s1500-deltanet-moe.json: charlm steps=1500 acc=0.600
- torch-comp101-charlm-d512-s30-wt2-causal-warmup100-deltanet-moe.json: charlm steps=30 acc=0.329
- torch-comp101-charlm-d256-wt2-causal-lr5e3-warmup100-s1500-deltanet-moe.json: charlm steps=1500 acc=0.608
- torch-comp101-charlm-d256-wt2-causal-lr5e3-warmup100-s1500-deltanet.json: charlm steps=1500 acc=0.604
