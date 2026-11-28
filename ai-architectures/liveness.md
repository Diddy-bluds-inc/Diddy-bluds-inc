# Trainer liveness — 2026-11-28 16:43:25 UTC

- PID 2892 (up 00:01): `venv/bin/python prototypes/torch_lab/train_comp85_charlm.py --device cpu --d 64 --batch 8 --steps 200 --seq-len 64 --lr 5e-3 --warmup-steps 10 --seed 0 --ckpt-interval 0 --result-name cpu-screen-g3-kr`

Latest log lines:
- autobot.log: 2026-11-28T16:43:25Z trainer running — results sync SKIPPED (partial JSON risk); liveness only
- cpu-screen-batch30-nohup.log: z-produnit: ttt_recon=0.884
- cpu-screen-batch30.log: z-produnit: ttt_recon=0.884
- cpu-screen-batch31-nohup.log: --- g3-kra-perblock: --lattice --causal-ttt --lattice-headread-perblock --ttt-kra (2026-11-28T16:38:43Z) ---
- cpu-screen-batch31.log: --- g3-kra-perblock: --lattice --causal-ttt --lattice-headread-perblock --ttt-kra (2026-11-28T16:38:43Z) ---
- cpu-screen-kra-direct.log: 
- cpu-screen-seed1-30.log: === seed1 runs done 2026-11-28T16:31:50Z ===
