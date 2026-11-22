# Trainer liveness — 2026-11-22 01:13:45 UTC

- PID 3442 (up 02:33): `../../venv/bin/python train_comp85_charlm.py --steps 1500 --seed 0 --d 128 --lm-data wikitext2 --device cpu --causal-ttt --resume --ckpt-interval 500`

Latest log lines:
- autobot.log: 2026-11-22T01:13:45Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- comp101-joint-d128-seed1.log: step 900 loss_mqar 0.895 loss_rcopy 0.020 loss_parity 0.281 act 0.275 ent_pen 0.000 p_tf 0.00 w_act 0.10 cos_mr 0.008 cos_mp -0.003 cos_rp 0.005
- comp85-charlm-d128-causal.log: resumed from /home/hatch/workspace/novel-ai-architecture/checkpoints/comp85-charlm-d128-step500.pt at step 500
