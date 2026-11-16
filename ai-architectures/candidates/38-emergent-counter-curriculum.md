# Candidate 38 — Emergent Counter via Length Curriculum + Readout Bottleneck (ECC)

## Name
Emergent Counter via Length Curriculum + Readout Bottleneck (the counter from candidate 36, but it has to discover counting on its own — no aux supervision, and the answer can only come through the counter)

## Core mechanism (in plain words)
Candidate 36 proved a counter solves parity at len 32 — but only when the counter was supervised with an auxiliary loss. With task loss alone the counter stayed flat and parity stayed at chance. The open question Cosmo named: can the counter learn without the aux crutch? This candidate attacks exactly that with two changes to the SCM setup, and nothing else:

1. **Length curriculum.** Train on short parity strings first (len 4), and advance to the next length (8, then 16, then 32) only when accuracy at the current length clears 95%. Counting is a skill that composes: if the model learns to flip one bit reliably on short strings, the same circuit should carry to longer ones. Fixed-length training gives the model no ramp — it has to solve the full 16-step counting problem from scratch, and it never does.
2. **Readout bottleneck.** The parity answer is read ONLY from the counter state — the periodic features (sin(pi * c1), cos(pi * c1)) — with no direct path from the token embeddings or the residual stream to the output head. In 36 the residual stream could (and did) carry a competing, memorised solution for short strings, so the gradient never had to build a counter. The bottleneck removes the shortcut: the only information channel to the answer is the counter, so the gradient has nowhere else to go.

Same machinery as 36 otherwise: explicit scalar counters, push/pop/no-op controller, periodic parity readout. The claim is not a new mechanism — it is that the mechanism from 36 can emerge.

## Why it could beat a transformer
- It directly targets the one real crack in the run so far: 36's counter is the only mechanism that has ever beaten chance at len-32 parity, and the only thing standing between it and a clean solve is that it needed supervision. If curriculum + bottleneck lets it emerge unsupervised, parity len 32 falls cleanly, and the same trick (curriculum + bottleneck forcing the mechanism) generalises to other algorithmic tasks.
- The bottleneck is a general principle, not a parity hack: whenever a model has a shortcut path that solves the training distribution without the intended mechanism, the mechanism never learns. Forcing the answer through the mechanism is how you test whether the mechanism is learnable at all.
- If it works, the next step is obvious and on-goal: a counter that emerges on its own is a building block a model could recruit for other tasks — the kind of reusable internal tool the recursive-intelligence goal is actually about.

## What it would fail at
- The curriculum may not help at all: the hard part may not be the length ramp but the credit assignment — the counter update at step 3 only matters for the answer at step 32, and backprop through 32 soft-gated increments may still be too weak a signal even at len 4. If len 4 never clears 95% with task loss only, the curriculum never even starts — that is a clean kill, and it says the counter needs supervision, full stop.
- The bottleneck may starve the model instead of focusing it: with no residual shortcut, early training has no gradient signal at all (random counter, random answer, loss stuck at ln 2). If loss never moves off 0.694, the bottleneck killed the learning, not the cheating.
- The counter may emerge at short lengths and then break on the ramp: the periodic readout is robust to small drift, but a soft-gated counter that counts to 8 cleanly may accumulate enough error by 32 to flip parity. If len 16 solves and len 32 collapses, the counter is real but imprecise — a weakened pass at best, and the fix would be a harder (discrete) counter, which is a different candidate.
- The curriculum thresholds can be gamed: advancing at 95% on len 4 is easy for a memorised circuit that does not generalise. The len-32 eval is the only number that matters; short-length success alone proves nothing.

## What would falsify it (a test that could kill it)
- Parity length generalisation (headline, mandatory): task loss ONLY — no aux counter supervision anywhere, no supervision on push/pop. Train with the curriculum (len 4 -> 8 -> 16 -> 32, advance at >95%). Bar: parity len 32 >80% (not just above chance — a real solve, given 36's supervised version hit 100% at len 32). If it is at chance on len-32 parity after the full curriculum, the counter does not emerge without supervision — kill it.
- Counter ablation (mandatory): freeze the counters at zero at eval time. If parity stays solved, the counter was not doing the counting — kill the parity claim, whatever else it does.
- Bottleneck ablation (mandatory): same curriculum, but with the residual shortcut restored (output head reads the residual stream as in 36). If that version also solves len 32 without aux supervision, the bottleneck was not the thing that mattered — the curriculum did it alone, and the spec's claim is wrong (still a pass on parity, but the mechanism story is wrong — say so).
- Curriculum ablation (mandatory): same bottleneck, fixed training length 16 (no ramp). If that also solves len 32, the curriculum was decoration.
- Len 64 (secondary, record it): if len 32 solves and len 64 breaks, that matches 36's supervised ceiling — note it, do not kill on it. The claim is emergence, not a longer counter.
- Copy / reversed copy / MQAR (secondary, run the standard chain if parity passes): the bottleneck is parity-specific; if the same architecture with the bottleneck off still does the 36 chain numbers, nothing regressed. Do not kill on MQAR — it is not this candidate's claim.

## Prototype plan
- Reuse prototypes/torch_lab/scm.py (candidate 36) with two flags, no new architecture file unless the reuse proves impossible:
  - `bottleneck=True`: output head input is ONLY [sin(pi*c1), cos(pi*c1), c2] (plus a bias) — no x_t, no residual, no stack read. One flag flips it back to the 36 readout for the bottleneck ablation.
  - Curriculum trainer in train_scm.py (or a thin train_ecc.py wrapper): lengths [4, 8, 16, 32], advance when eval accuracy at the current length >95% over a rolling window (e.g. 200 eval strings), max steps per length 1000 (same order as the 36 headline). Total budget capped at 4000 steps so the cost stays comparable to a 36 headline run.
- Tasks, steps, LR: parity is the headline (curriculum, task loss only, AdamW, same LR as the flat transformer baseline — the only changes are the curriculum and the bottleneck, so the comparison is clean). If parity passes: copy 1500, reversed copy 1500, mqar 2000, switch 2000, charlm 1500 (standard chain, bottleneck off for those tasks — the bottleneck is a parity probe, not a general architecture).
- Smoke test: parity, 200 steps, len 4 only, bottleneck on, task loss only. Criteria: finite loss, accuracy above chance at len 4, counter trajectory tracking the 1s on a held-out string (c1 flips each 1). If loss is stuck at ln(2) after 200 steps, the bottleneck starved the model — try warming up with the shortcut on for the first 50 steps and then switching it off, and report that it needed the warmup (weakens the claim, say so).
- Diagnostics: log per-length accuracy and the step at which each length was cleared (did the ramp actually happen, or did it stall at len 4?), counter trajectories on held-out parity strings at each length (does c1 flip cleanly, or drift?), push/pop entropy, and the ablation numbers in the result JSON. A counter that emerges at len 4 and dies at len 16 is a different failure from one that never emerges at all, and the numbers tell them apart.
- Cost control: same order as a 36 headline run — the curriculum caps total steps at 4000, the model is the same size. Cheap enough for local CPU; Kaggle if the queue is free.

## Sources
- Candidate 36 (Stack + Counter Machine), ai-architectures/candidates/36-stack-counter-machine.md: the counter solves parity len 32 at 100% with aux supervision (seed 0), breaks at len 64, and is seed-fragile (seed 1: 66.7% at len 32). Clean task-loss-only version killed at 51.9%. The open question is emergence without supervision — Cosmo flagged exactly this in the inbox 2026-11-16 ("whether the counter can learn without the aux crutch — that's the direction this points at").
- Parity (len 32) is unsolved by everything in the run except 36-with-supervision — see ai-architectures/results/final-report.md. Candidates 33 (diffusion, 51.4%) and 34 (SRWM, 48.6%) were killed at chance.
- TRM+attn (candidate 19) and the flat transformer are the baselines — MQAR 85.3–86.5% vs 46.7%, ai-architectures/results/.
- Candidate 37 (Holographic Phase Memory) is the live recall shot; 38 attacks parity emergence, not recall.

## Result (fill in only after running it)
