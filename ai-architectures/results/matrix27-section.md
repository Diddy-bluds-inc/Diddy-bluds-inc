# Matrix 27 — 85 (hybrid) — 86/87 NOT RUN

> Matrix 27 designed Nov 19, 2026 on the 81 findings. This section
> covers candidate 85 only. 86 (param-matched 81 rematch) and 87
> (balanced stack) are unrun — separate claims.

## Candidate 85 — 81 + TTT Hybrid: PASS (new all-rounder + new LM crown)

**Verdict: PASS.** Joint passes the full 59 falsifier AND WT2 val
ppl 2.26 (bar ≤ 3.50) AND stack ablation 4.43× (bar ≥ 2×). The
hybrid replaces 81 as the base for Matrix 28 — and it beats
TRM+TTT on WT2 (2.26 vs 2.86), taking the run's LM crown too.

### Build

- `prototypes/torch_lab/comp85.py`: Comp68Model + trm_ttt's exact
  `TTTFastWeightLayer` (chunk=16) in a `Block` after the two TwoHop
  reads in the recall column. 81's recall column is a verbatim
  prefix; the TTT block's params draw after the 81 weights under
  the same seed, so the comparison to 81 is clean. TTT ablation
  bypasses the block (recall column == 81's). LM head reads
  `ln_recall(h_r) + ln_stack(h_s)`, the sum the 81 WT2 probe used.
- `train_comp85_joint.py`: 81 joint verbatim + TTT params owned by
  mqar in the gradient assembly; the read ablation also bypasses
  TTT, so dissociation_read tests the whole recall column.
  Checkpoint prefix `comp85-joint`.
- `train_comp85_charlm.py`: 81 charlm verbatim + TTT; logits via
  `model.charlm_logits`.
- Params recorded BEFORE running: joint d=64 218,281; WT2 d=128
  1,025,450 (TTT block 148,609) — both under the 1.1M ceiling.

### Joint headline (59 falsifier verbatim)

2000 steps, seed 1, d=64, local CPU, 3166.7 s, resumed_from null.
rcopy 100%, MQAR 89.77%, parity 100% at 16/32/64, sweep 61.94% at
64 pairs (34.53% at 128). Family PASS, sweep PASS-HOLDS-40-AT-64,
parity PASS-100-AT-16-32-64. All three dissociations clean (read
ablation MQAR 89.77 → 1.45%; stack ablation rcopy 100 → 6.41%;
register ablation parity 100 → 48.59%). vs 81's seed-1 joint:
MQAR +0.5, sweep-64 +0.3 — the TTT layer costs the joint nothing.
Smoke first: 200 steps seed 0, 318.3 s, smoke_pass TRUE (rcopy
49.9%, MQAR 79.2%, parity 100%). Result:
`results/torch-comp85-joint-seed1.json`.

### WT2 probe (same eval as the 81 probe)

1500 steps, seed 0, d=128, Kaggle T4, TF32 off, 1847.2 s. Val ppl
**2.264** / test **2.337** — beats 81 (4.690/4.886) by ~2× and beats
TRM+TTT (2.862/2.935). Stack-ablated val ppl 10.03, **4.43×**
intact — the stack is still load-bearing in the hybrid. Stack
diag on val: mean depth 38.8/29.8, push 36.1%/29.7%, pop
5.8%/6.5% (vs 81's ~0.1% pops — the hybrid actually pops on
text). Kernel `kaggle/kernel-comp85-wt2-d128`
(charlesblob/arch-comp85-wt2-d128, v1; queued ~28 min, ran
~32 min). Result: `results/torch-comp85-charlm-d128-wt2.json`.

### Reading

The gains are more than additive in the hoped direction: the
hybrid beats BOTH parents on WT2 instead of landing between them.
The stack and the fast weights do not interfere — they compose.
The joint half is unchanged from 81 (within half a point), so the
LM gain is pure composition, not a trade against exact memory.
