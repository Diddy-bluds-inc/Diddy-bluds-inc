# Matrix 27 — 85 (hybrid) — 86 (param-matched rematch) — 87 NOT RUN

> Matrix 27 designed Nov 19, 2026 on the 81 findings. This section
> covers candidates 85 and 86. 87 (balanced stack) is unrun —
> separate claim.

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

## Candidate 86 — Param-Matched 81 Rematch: PASS (81 beats the transformer at equal params)

**Verdict: PASS.** WT2 val ppl 4.855 (bar < 8.847) AND stack ablation
5.17× (bar ≥ 2×) AND the joint guard holds the full 59 falsifier.
81's WT2 win over the transformer is a mechanism win, not a width
win — the claim hardens, and every later comparison is made at
matched params by default. 85 (2.26) keeps the LM crown; 86 is the
fairness proof, not a new crown.

### Build

- `prototypes/torch_lab/train_comp86_charlm.py`: the 81 charlm
  trainer verbatim, model name comp86, d parameterised. No other
  change — same adaptation (recall + stack columns in parallel,
  summed normalized states through the model's own vocab head, plain
  LM loss only, tau cosine 1.0 → 0.1, eval tau 0.1).
- d_shrunk = **110**, set from the param count BEFORE running: the
  WT2 model (vocab 1153) at d=110 has **692,953** params, 99.98% of
  the transformer's 693,121 — inside the ±1% bar. The matrix spec's
  d=112 estimate would have landed 712,361 (+2.8%), OUTSIDE the bar,
  so d=110 is the shrink (d=108 would be 673,801, −2.8%). Push_dim
  stays 16; only d shrinks. Joint model at d=110 (vocab 64) has
  452,284 params.
- Smokes passed first: joint smoke 200 steps seed 0, d=110, local
  CPU, 378.3 s, smoke_pass TRUE (rcopy 87.2%, MQAR 80.0%, parity
  100%); WT2 dry run 5 steps d=110 CPU, 70.0 s, finite loss 5.89,
  params confirmed 692,953. Results:
  `results/torch-comp81-joint-d110-s200.json` (seed 0 is falsy, so
  no -seed0 suffix — same naming quirk as 81) and
  `results/torch-comp86-charlm-d110-s5-wt2.json`.

### Joint guard (59 falsifier verbatim, reuses train_comp81_joint.py at d=110)

2000 steps, seed 1, d=110, local CPU, 3713.9 s, resumed_from null
(clean run, no restart). rcopy **100%**, MQAR **91.29%**, parity
**100%** at 16/32/64, sweep **62.55%** at 64 pairs (35.23% at 128).
Family PASS, sweep PASS-HOLDS-40-AT-64, parity
PASS-100-AT-16-32-64. All three dissociations clean (read ablation
MQAR 91.29 → 1.41%; stack ablation rcopy 100 → 6.12%; register
ablation parity 100 → 48.59%). Mean stack depth 1.92. The mechanism
survives the shrink: vs 81's seed-1 d=128 joint, MQAR +2.05 pts
(91.29 vs 89.24), sweep-64 +0.9 — the narrower model is, if
anything, slightly stronger on the joint legs. Result:
`results/torch-comp81-joint-d110-seed1.json`.

### WT2 probe (same eval as the 81 probe)

1500 steps, seed 0, d=110, Kaggle T4, TF32 off, 2151.1 s. Val ppl
**4.855** / test **5.049** — beats the transformer (8.847 / 8.946)
at equal params (692,953 vs 693,121), and only 3.5% worse than 81
at d=128 (4.690 / 4.886) despite 26% fewer params. Stack-ablated
val ppl 25.09, **5.17×** intact — the stack is still load-bearing
at the shrunk width. Stack diag on val: mean depth 70.6/62.1, push
55.8%/51.6%, pop 0.7%/3.1% — still a growing memory that barely
pops, same shape as 81's (depth 68/57, pop ~0.1%). Kernel
`kaggle/kernel-comp86-wt2-d128` (charlesblob/arch-comp86-wt2-d128,
v1; queued ~2 min, ran ~38 min). GPU smoke 30 steps passed first
(loss 3.31, val ppl 13.73). Result:
`results/torch-comp86-charlm-d110-wt2.json`.

### Reading

The width was not doing the work. Shrinking 81 by 26% costs 0.17
ppl (4.69 → 4.86) and the win over the transformer survives with
room to spare (4.86 vs 8.85). The joint legs even improved slightly
at the narrower width (MQAR 91.29 vs 89.24), so the shrink cost the
mechanism nothing on exact tasks and almost nothing on text. The
remaining gap to 85 (2.26) and TRM+TTT (2.86) is the TTT layer, not
params — 86 closes the fairness question, 85 holds the crown.
