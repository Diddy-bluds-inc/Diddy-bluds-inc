# Status cache — regenerated from results/*.json
(443 result files. Do not hand-edit: run `python3 scripts/build-status-cache.py`.)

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
- torch-comp101-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-deltanet.json: charlm steps=1500 acc=0.600
- torch-comp101-charlm-d128-s30-wt2-causal-warmup100-deltanet.json: charlm steps=30 acc=0.287
- torch-comp101-schedtest-B-100steps.json: charlm steps=100 acc=0.411
- torch-comp101-schedtest-B1-50steps.json: charlm steps=100 acc=0.332
- torch-comp101-schedtest-A-100steps.json: charlm steps=100 acc=0.411
- torch-comp101-charlm-d256-s30-wt2-causal-warmup100.json: charlm steps=30 acc=0.307
- torch-comp101-charlm-d256-wt2-causal-lr5e3-warmup100-s3000.json: charlm steps=3000 acc=0.613
- torch-comp101-charlm-d128-wt2-causal-lr5e3-warmup100-s1500-depth128-push32-popbias0.5.json: charlm steps=1500 acc=0.597
