# Candidate 44 — Stack + Register Composition with PCGrad (the 41 fix)

## Name
Stack + Register Composition with PCGrad (candidate 41's stack + binary register,
unchanged, with Projecting Conflicting Gradients applied to the shared trunk —
the follow-up to 41, not a rescue of it)

## Core mechanism (in plain words)
Candidate 41 put the run's two solved mechanisms in one model — 39's
content-addressed stack for retrieval, 40's ripple-carry register for parity —
and joint training killed the stack: parity 100%, rcopy 27.2%, MQAR 20.7%, read
entropy collapsed 1.89 → 0.37 nats. The survey in
`survey/composition-failure-fixes.md` diagnoses this as gradient conflict, not
just gradient domination: the parity gradient points *against* the retrieval
gradient (negative cosine), so parity steps actively destroy the trunk's key
space and the stack ends up worse than no stack at all. Loss weighting cannot
fix that — rescaling a gradient that points against the stack still points
against it, just more slowly.

This candidate changes nothing about the architecture and everything about the
optimizer step. It is 41's exact model (`Comp41Model` in `comp41.py`, reusing
`CASLayer` from `casm.py` and `BinCountLayer` from `bincount.py` as-is) trained
with PCGrad (Yu et al., arXiv:2001.06782): each step draws one parity batch and
one retrieval batch, computes both task gradients on the shared parameters, and
if the two gradients conflict (negative cosine similarity), projects each onto
the normal plane of the other — deleting exactly the component of each update
that would move the other task's loss uphill — before summing and stepping.
Device-specific parameters (stack controller, register gate) receive only their
own task's gradient, so the projection applies to the shared trunk and
embeddings only. This is the follow-up to 41, not a rescue of it: 41 is killed
and stays killed; 44 is a new candidate whose claim is that the *training*
fix, not a different architecture, is what makes the composition work.

## Why it could beat a transformer
- It doesn't have to beat the transformer on any single task — it has to hold
  two wins at once that no single candidate holds. The flat transformer does
  46.7% MQAR, 71.1% rcopy, chance parity; trm_attn does 86.5% MQAR but never
  solved parity. A model that retrieves at 39's level AND counts at 40's level
  is a different kind of result from either alone: a general-purpose small model
  with two verified internal tools.
- PCGrad is the fix the literature designed for exactly this failure shape. Its
  "tragic triad" — conflicting gradients, a large magnitude difference, high
  curvature — matches 41 on the first two by 41's own diagnostics, and the
  projection is closed-form with no new hyperparameters, so the experiment is
  clean: one change to how gradients are applied, everything else identical
  to 41.
- The diagnostic decides the diagnosis, not the headline: if the per-task
  gradient cosine on the shared trunk is negative through much of training and
  the stack recovers under PCGrad, the conflict story is confirmed
  quantitatively. If the cosine is rarely negative, the conflict story was
  wrong and the kill points at representation capacity instead — which is
  itself the answer to 41's open question.

## What it would fail at
- If the cosine between the parity and retrieval gradients is rarely negative,
  there is no conflict for PCGrad to remove, and it will do nothing — the
  failure was magnitude domination or representation capacity, and the verdict
  must say so and point at the modular (separate-trunk) build next.
- If the projection stalls learning: deleting the conflicting component from
  both gradients can shrink the effective update to near zero on steps where
  the tasks disagree most, so the model may learn neither task well instead of
  one task perfectly. The gradient-norm diagnostic shows this directly.
- If the trunk genuinely cannot represent both jobs at d=64 — parity wants a
  low-entropy single-bit stream, retrieval wants a diverse high-entropy key
  space — no gradient surgery fixes a capacity problem, and the model will
  pass one bar and fail the other exactly like 41 did. That outcome still
  answers the question: composition needs separate trunks, not better
  gradients.
- The paired-batch loop change is a confound (see the ablation): 41 alternated
  task batches, so no step ever saw both gradients. Simply seeing both
  gradients per step, even without projection, could change the outcome. The
  ablation below is designed to separate the two effects.

## What would falsify it (a test that could kill it)
- Joint headline (mandatory): one model, trained with PCGrad (paired batches),
  evaluated on all three tasks. Bars: rcopy ≥90% (39's bar), parity len 32
  >80% (40's bar), MQAR > flat transformer 46.7% (39's bar). All three must
  hold in the SAME model. If any one fails while the other two pass, the
  composition is partial — weakened pass at best, naming which mechanism lost.
  If two fail, kill it.
- The ablation that proves the fix (mandatory): the same build, same paired
  batches, with PCGrad switched off (plain summed gradients) — run in the same
  matrix. If PCGrad-on passes and PCGrad-off fails (reproducing 41's shape:
  parity 100%, rcopy and MQAR below their bars, read entropy collapsed), the
  projection did the work. If both pass, the paired batching did it and PCGrad
  is unnecessary — the verdict must say so and the candidate is downgraded,
  not passed on the fix's behalf. If both fail, the fix is not the answer and
  the kill stands.
- Gradient-conflict diagnostic (mandatory, report it): mean cosine similarity
  between the parity and retrieval gradients on the shared trunk parameters,
  logged every 100 steps, plus the mean gradient-norm ratio
  ||g_parity|| / ||g_retrieval||. If PCGrad-on passes but the cosine was never
  negative, the mechanism claim is dead even if the headline passes — the
  model got better for another reason. If PCGrad-on fails and the cosine was
  strongly negative throughout, the conflict was real and PCGrad could not
  remove enough of it — report the residual conflict.
- Device ablations (mandatory, same as 41): stack read replaced by zeros must
  kill rcopy and MQAR while parity stays >80%; register frozen at zero must
  kill parity while rcopy and MQAR stay above their bars. If either ablation
  does not bite, the corresponding device is decoration and the composition
  claim is dead even if the headline passes.
- Cross-task contamination check (mandatory, report it): MQAR pair sweep at
  4/8/16/32/64 pairs and parity at len 16/32/64 with the same weights. If the
  sweep collapses like 39's (91.6 → 16.9%), the recall limit carries over
  unchanged; report it as 39's limit, not a new failure.
- Copy / switch / charlm (secondary, standard chain if the joint headline
  passes): copy 1500, switch 2000, charlm 1500. Do not kill on tasks that are
  not the claim.

## Prototype plan
- No new architecture. Reuse `Comp41Model` from `prototypes/torch_lab/comp41.py`
  exactly as 41 built it — same trunk (d=64), same `CASLayer` stack (depth 32,
  key_dim 16, push_dim 16) from `casm.py`, same 6-bit `BinCountLayer` register
  from `bincount.py`, same per-task heads, parity head reading ONLY b_0 with
  zero init (the 40 lesson), pre-update read (the 38 head-delay lesson).
  A failure is therefore a training failure, not a device failure.
- New training file, small: `train_comp44.py` in `prototypes/torch_lab/`,
  importing `Comp41Model` from `comp41.py`, `masked_ce` / `masked_acc` from
  `train.py`, `get_batch` from `tasks.py`. One flag: `--pcgrad` (on/off).
  The loop, per step:
  - Draw one parity batch (train len ≤16, `get_batch("parity", ...)`) and one
    retrieval batch (rcopy and MQAR alternating by step parity, as in 41's
    run). Same batch size 64, same seeds (`1000 + step`) as `train_comp41.py`
    so the data matches 41's run.
  - Forward both, compute both losses. Backward each separately
    (`retain_graph=True` on the first), collecting per-task gradients on the
    shared parameters only (trunk + embeddings; stack-controller and
    register-gate parameters keep their own task's gradient untouched).
  - If `--pcgrad`: compute cos(g_parity, g_retrieval) over the shared
    parameters; if negative, project each onto the other's normal plane,
    g1' = g1 − (g1·g2 / ||g2||²)·g2 and symmetrically, then sum. If not
    negative, sum unchanged. Apply the summed gradient with AdamW, lr 2e-3,
    2000 steps — identical to 41's run except for the paired batches and the
    projection.
  - Log every 100 steps: the cosine, both gradient norms, read entropy, key
    spread, pop rate, stack depth, per-bit flip rates, in the result JSON.
- Tasks, steps, LR: joint training, 2000 steps, AdamW, lr 2e-3 (same as 41).
  Eval: rcopy 1500, parity len 16/32/64, MQAR 2000 + pair sweep, then the two
  device ablations + the PCGrad-off control run (same steps, same seeds).
  If the joint headline passes: copy 1500, switch 2000, charlm 1500.
- Smoke test: 200 steps, paired batches, PCGrad on. Criteria: finite loss,
  both tasks above chance, cosine logged (negative on at least some steps —
  if it is never negative in the smoke test, the conflict diagnosis is already
  in doubt and the builder should report it before the headline run), and
  both devices visibly active — register bit 0 flipping on roughly half the
  steps, key spread below the 0.9 collapse bar.
- Diagnostics: log the cosine, gradient norms and ratio, read entropy, key
  spread, pop rate, stack depth, per-bit flip rates, and the ablation/control
  numbers in the result JSON. A model that passes all three bars with the
  PCGrad-off control failing is a different result from one that passes with
  the control also passing, and the numbers tell them apart.
- Cost control: two backward passes per step instead of one (~2x the per-step
  cost of 41, still local CPU throughout; no Kaggle needed). No new parameters
  beyond 41's ~100k.

## Sources
- Yu et al., "Gradient Surgery for Multi-Task Learning" (PCGrad),
  arXiv:2001.06782, 19 Jan 2020 (NeurIPS 2020), abstract + §§1–2.3 read.
  Conflict = negative cosine similarity; tragic triad = conflict + magnitude
  difference + high curvature; fix = project each conflicting gradient onto
  the other's normal plane.
- Liu et al., CAGrad, arXiv:2110.14048, 26 Oct 2021 (NeurIPS 2021), abstract
  read — considered, not built: stronger theory (maximises the worst-task
  improvement, includes PCGrad and MGDA as special cases) but needs a per-step
  inner optimisation; the follow-up if PCGrad's closed-form projection is not
  enough.
- Chen et al., GradNorm, arXiv:1711.02257, 7 Nov 2017 (ICML 2018), abstract
  read — considered, not built: rescales gradient magnitudes only, cannot fix
  a directional conflict.
- Kendall, Gal & Cipolla, uncertainty weighting, arXiv:1705.07115, 19 May 2017
  (CVPR 2018), abstract read — same reason as GradNorm.
- Sener & Koltun, MTL as multi-objective optimisation / MGDA,
  arXiv:1810.04650, 10 Oct 2018 (NeurIPS 2018), abstract + §§1, 3.1 read —
  considered, not built: the minimum-norm Pareto direction can put near-zero
  weight on the weaker task.
- Pfeiffer et al., "Modular Deep Learning", arXiv:2302.11529, 22 Feb 2023,
  abstract + §§1–2 read — the separate-trunk fallback: removes interference
  by construction but abandons the shared-trunk composition claim and doubles
  the parameter budget.
- Candidate 41, ai-architectures/candidates/41-stack-register-composition.md:
  KILLED 2026-11-16 — parity 100% at 16/32/64, rcopy 27.2%, MQAR 20.7%;
  read entropy 1.89 → 0.37, stack depth 38.2 → 11.4. Full record in
  results/final-report.md §21.
- Candidate 39 (Content-Addressed Stack Memory): MQAR 80.7% beats flat 46.7%,
  rcopy 84.1% misses the ≥90% gate; pair sweep collapses 91.6/80.7/60.5/31.2/
  16.9% at 4/8/16/32/64 pairs.
- Candidate 40 (Differentiable Binary Counter): PASS 2026-11-16 — parity
  100% at len 16/32/64, two seeds, task loss only.
- `survey/composition-failure-fixes.md`: the full survey this spec is built on.

## Result (fill in only after running it)

**KILLED 2026-11-16** — headline (local CPU, 2000 paired steps, PCGrad on, seed 0): parity 100% at len 16/32/64 (bar PASSED), rcopy 36.0% (bar >=90% FAILED), MQAR 23.9% (bar >46.7% FAILED); pair sweep 41.2/23.9/13.0/7.4/4.4% at 4/8/16/32/64 pairs — collapses like 39's. Fails 2 of 3 falsifier bars.

PCGrad-off control (same steps, same seeds): parity 100%, rcopy 37.4%, MQAR 23.8%, sweep near-identical (41.7/23.8/13.2/7.5/4.5%). PCGrad changed nothing. Per the spec, "if both fail, the fix is not the answer and the kill stands."

Mechanism diagnostic (mandatory): parity gradient norm on the shared trunk 3.3e-05 vs retrieval 0.99 (ratio 0.00011); cosine mean 0.0005, negative on 37% of steps — but that is the cosine of a near-zero vector, noise, not conflict. There was never a measurable gradient conflict for PCGrad to remove, so the projection was a no-op (743 steps projected, no effect). The survey's conflict diagnosis for 41 does not hold at the trunk level. Paired batching alone gives a small lift over 41 (rcopy 27 -> 36%, MQAR 21 -> 24%, read entropy 0.37 -> 0.60, stack depth 11 -> 26) but nowhere near the bars.

Ablations: register-zero kills parity (100% -> ~49-52% chance), rcopy/MQAR untouched — the register bites. Stack-zero: rcopy 36.0% -> 19.0% but MQAR 23.9% -> 22.8% — does NOT bite on MQAR; the trunk, not the stack, does the MQAR work. The composition claim fails on the ablation too, not just the headline bars.

Smoke (200 steps): parity smoke pass, rcopy 16.2%, MQAR 5.7%; key spread 0.965 flagged KILL-KEYS-COLLAPSED at smoke but recovered to 0.72 by headline — not a key-collapse story. Flip rates halve cleanly per bit (0.473/0.23/0.109/0.047/0.016/0.0).

Verdict: PCGrad is not the answer to 41's composition failure; the failure is not gradient conflict. The open question points at representation capacity / separate trunks (the spec's fallback) — Cosmo's call. Next in queue: 47 sparse Hopfield, then 48.

Files: train_comp44.py, torch-comp44-{smoke,headline,control}.json + 4 ablation JSONs (headline/control x stack-zero/register-zero).
