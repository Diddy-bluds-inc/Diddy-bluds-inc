# Mixed-precision A/B — design note (Nov 20, 2026, ~23:00 EST)

Job 2 of the pass-3 follow-ups. Thomas approved Nov 20 ~22:50 EST.
Question: is fp16/bf16 ever worth it, or full precision forever?

## Design

- Models: transformer, TRM+TTT (train_gpu.run_gpu), comp85
  (train_comp85_charlm.run_charlm85). All three, same A/B.
- Config: 1500 steps, d=128, WT2, seed 0, batch 64, AdamW lr 2e-3,
  TF32 OFF (standing rule, unchanged). Identical to the recorded
  full-precision probes.
- Legs, both run fresh in ONE kernel (paired baseline, same dataset
  version, same torch build): full precision first, then fp16.
  fp16 = autocast on the TRAINING forward + GradScaler; eval and the
  comp85 stack ablation stay full precision, so perplexity numbers
  are comparable across legs.
- bf16: probed only (torch.cuda.is_bf16_supported()). T4 is Turing,
  no native bf16 tensor cores, so it is expected unsupported and
  skipped. That is a finding, not a failure.
- Recorded full-precision baselines (same config, seed 0, Kaggle T4):
  transformer val 8.847 / test 8.946; trm_ttt val 2.862 / test 2.935;
  comp85 val 2.264 / test 2.337. The kernel re-runs the fp32 leg
  anyway, so the comparison does not depend on these.
- Smoke: 30 steps per model per leg; headline only if finite loss,
  cuda device, vocab 1153. Guard: after every smoke, project
  remaining time at the slowest s/step (elapsed + max_sps * remaining
  steps + 60s) against the 42,000s limit (12h cap minus Thomas's
  20-min margin). Stop before burning a headline if it fails.

## Implementation (experiment only, no defaults changed)

- `--amp {fp16,bf16}` added to train_gpu.py and
  train_comp85_charlm.py, default None. Result JSONs carry
  `"amp": "none"/"fp16"/"bf16"` and filenames gain `-ampfp16` /
  `-ampbf16`, so they cannot collide with full-precision results.
- Kernel: kaggle/kernel-amp-fp16-wt2-d128/run_amp_fp16_wt2.py,
  slug charlesblob/arch-amp-fp16-wt2-d128.
- The queued push uses --no-dataset, so the dataset MUST be
  versioned (sync + version -r zip) with the amp edits BEFORE the
  push fires, or the kernel mounts trainers without the --amp flag.

## Gate

- Queued behind candidate 97's result
  (results/torch-comp85-charlm-d1536-s12000-wt2.json) via
  scripts/queue-push.sh. The queue never pushes while a kernel is
  RUNNING, so the 3h queue timeout cannot jump the gate while 97
  is still going. 97 due ~4 AM Nov 21.

## Verdict rule (decided before running)

- Adopt only if fp16 is materially faster (target >= 1.3x) AND val
  perplexity drift is within ~1% on all three models AND the
  85-vs-transformer win (val ratio ~0.26) holds in fp16.
- Anything else: reject, or propose a narrower follow-up.

## Crash + fix + rerun (Nov 21, 2026 ~02:00 EST)

- First kernel (arch-amp-fp16-wt2-d128) ERRORED: transformer + trm_ttt
  fp16 legs landed (transformer val 8.857 vs fp32 8.847, 17.1s vs 28.0s;
  trm_ttt val 2.858 vs 2.862, 35.8s vs 50.7s — same quality,
  ~1.4-1.6x faster). The comp85 fp16 leg crashed at smoke:
  `RuntimeError: scatter(): Expected self.dtype to be equal to src.dtype`
  at load58.py:243, `weights.scatter_(1, top_idx, top_w)` under
  autocast — softmax upcasts top_w to fp32 while weights is fp16.
- Fix: `top_w.to(weights.dtype)` at both scatter sites in load58.py
  (hop 1 + hop 2). Full-precision no-op (verified: fp32 outputs
  bit-identical with/without the cast). CPU smokes pass: amp-off
  5-step loss 5.5299 / val 61.98; amp-bf16 5-step loss 5.5293 / val
  61.95. CPU autocast does NOT reproduce the CUDA dtype mismatch
  (CPU softmax stays bf16), so the GPU rerun is the real proof.
- Rerun kernel: kaggle/kernel-amp-fp16-comp85-wt2-d128
  (slug charlesblob/arch-amp-fp16-comp85-wt2-d128), comp85 ONLY —
  fp32 paired baseline + fp16, same protocol (1500 steps, d=128,
  WT2, seed 0). Transformer/TRM+TTT legs are NOT rerun. Dataset
  re-versioned with the fix (status ready before queueing);
  queued via scripts/queue-push.sh, no gates. Expected files:
  results/torch-comp85-charlm-d128-wt2-ampfp16.json (new) and a
  fresh paired fp32 leg in the kernel log (the local fp32 JSON is
  not overwritten by the tick's copy-if-absent pull — read the
  paired baseline from the kernel log).
- Verdict pending the comp85 fp16 numbers.
