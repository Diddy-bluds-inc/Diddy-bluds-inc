# Status cache — regenerated from results/*.json
(693 result files. Do not hand-edit: run `python3 scripts/build-status-cache.py`.)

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
- cpu-screen-seq256-116-copyrw3-seed1.json: charlm steps=500 acc=0.503
- cpu-screen-seq256-116-copyrw3.json: charlm steps=500 acc=0.504
- cpu-screen-smoke-116-copyrw3.json: charlm steps=30 acc=0.307
- torch-comp101-charlm-d64-s1500-wt2-causal-perblock.json: charlm steps=1500 acc=0.566
- torch-comp101-charlm-d64-s500-wt2-causal-perblock.json: charlm steps=500 acc=0.509
- torch-trm105-charlm-s500-k3.json: charlm steps=500 acc=None
- cpu-screen-seq256-mod-dense.json: charlm steps=500 acc=0.296
- cpu-screen-seq256-mod.json: charlm steps=500 acc=0.299
