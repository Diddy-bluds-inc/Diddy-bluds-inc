# Trainer liveness — 2026-11-30 23:14:16 UTC

- PID 13992 (up 01:51): `./venv/bin/python prototypes/torch_lab/train_hnet_charlm.py --device cpu --d 64 --batch 8 --steps 200 --seq-len 256 --lr 5e-3 --warmup-steps 10 --seed 0 --ckpt-interval 0 --result-name cpu-screen-seq2`

Latest log lines:
- autobot.log: 2026-11-30T23:14:16Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- cpu-screen-hnet-batch-nohup.log: 2026-11-30T23:12:25Z START hnet-fixed4 (--fixed-chunk 4)
- cpu-screen-hnet-batch.log: step 0 loss 7.806 ce 7.806 ratio 0.0000 tau 1.00
