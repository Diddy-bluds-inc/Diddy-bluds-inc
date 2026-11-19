# Status cache — regenerated from results/*.json
(339 result files. Do not hand-edit: run `python3 scripts/build-status-cache.py`.)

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

## Gates: 3 PASS / 26 FAIL of 29 gate files

## Most recent results
- torch-comp81-charlm-d128-s5-wt2.json: charlm steps=5 acc=0.237
- torch-comp81-joint-d128.json: joint:mqar,rcopy,parity steps=2000 acc=0.917
- torch-comp81-joint-d128-seed1.json: joint:mqar,rcopy,parity steps=2000 acc=0.917
- torch-trm_anchor-mqar-s200.json: mqar steps=200 acc=0.079
- torch-comp81-joint.json: joint:mqar,rcopy,parity steps=2000 acc=0.911
- torch-comp83-probe.json: None steps=None acc=None
- torch-comp81-joint-seed1.json: joint:mqar,rcopy,parity steps=2000 acc=0.892
- torch-comp81-gate-rcopy-s200.json: None steps=200 acc=None
