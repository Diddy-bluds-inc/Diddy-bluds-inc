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
