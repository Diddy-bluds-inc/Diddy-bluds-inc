# Status cache — regenerated from results/*.json
(523 result files. Do not hand-edit: run `python3 scripts/build-status-cache.py`.)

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
- torch-comp101-charlm-d128-wt2-causal-lr2e3-warmup100-s1500-xlstm.json: charlm steps=1500 acc=0.591
- mqar-32d-c1-comp101.json: mqar_distinct steps=2000 acc=1.000
- mqar-16-c1-comp101.json: mqar steps=2000 acc=0.889
- mqar-xlstm.json: mqar steps=2000 acc=0.951
- mqar-reset.json: mqar steps=2000 acc=0.949
- mqar-c1-comp101.json: mqar steps=2000 acc=0.949
- torch-transformer-mqar.json: mqar steps=2000 acc=0.467
- torch-transformer-mqar-s6000.json: mqar steps=6000 acc=0.582
