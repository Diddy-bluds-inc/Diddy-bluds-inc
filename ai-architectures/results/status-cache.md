# Status cache — regenerated from results/*.json
(1095 result files. Do not hand-edit: run `python3 scripts/build-status-cache.py`.)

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
- verify-151-regress-1stage-smoke30.json: charlm steps=30 acc=0.292
- verify-151-regress-150-smoke30.json: charlm steps=30 acc=0.297
- verify-151-code-smoke30.json: charlm steps=30 acc=0.343
- verify-151-hnet-ctrl-preview-seq64-seed0.json: charlm steps=200 acc=0.405
- verify-151-preview-seq64-seed0.json: charlm steps=200 acc=0.398
- verify-151-smoke30.json: charlm steps=30 acc=0.296
- verify-151-hnet-ctrl-smoke30.json: charlm steps=30 acc=0.287
- verify-151-ctrl-smoke30.json: charlm steps=30 acc=0.294
