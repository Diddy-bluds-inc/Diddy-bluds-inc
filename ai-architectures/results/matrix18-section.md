# Matrix 18 — Phase-12 results (Mon Nov 16, 2026)

DRAFT — updated as runs land. Coordinator merges into final-report.md
§ Phase 12 later. Do NOT edit final-report.md or notes.md from this matrix.

Matrix 18 runs the phase-12 candidates in order — 58 (two-hop
value-refined read), 59 (progressive columns), 57 (per-slot read
RMC), 54b (orthogonal key + train at load) — all locally on CPU,
seed 0 throughout unless noted, AdamW lr 2e-3. Usage 53% at start
(cap ~82% by Wed Nov 18 4 PM EST, reset 6:48 PM EST; 1B additional
tokens 0%, untouched). One training at a time, foreground only.
No run was repeated; the claim row was written in comms/tasks.md
FIRST (commit 7e45bf4) before any build. 53 not run (Cosmortis's,
headline landed); trm_ttt char-LM 6000 d=128 not re-run (done on
Kaggle, ppl 2.04, Phase A closed). 54b verified open before
claiming: no result JSON exists locally or in the repo
(searched `*load54*tp64*` / `*54b*`).

Box note: the box is slower this matrix than in matrix 17 (load
average ~2.5 during the 58 smokes vs ~0.5 before). 52a's smoke
took 217s in matrix 17; the same-shape hops=1 control smoke took
347s of training here (1.74 s/step vs ~1.09). Step costs below
are reported as measured, not compared across matrices.

## Step 0 — the 58 build (two-hop read on the ported 52/53 trainer)

`load58.py` + `train_load58.py`, copied from matrix 17's verified
`train_load56.py` (same trainer, same seed, one flag flipped).
Hop 1 is 52's read unchanged; hop 2 re-reads the same store with
the same tied Q/K/V projections after the MemN2N query update
q2 = q1 + hop_proj(o1), where hop_proj is a learned val_dim→
key_dim linear initialised to identity when the dims match
(key_dim = val_dim = 16), so the plain sum q2 = q1 + o1 is the
starting point, not a silent change. One flag `--hops {1,2}`
(default 2), one flag `--val-dim` (default 16; 32 for 58b).
Per-hop diagnostics in the result JSON: hop-1/hop-2 accuracy,
hit rate and margin at 8/64/128 pairs on the same trained
weights (hop-1 numbers by forcing eval_hops=1), the deltas, and
the hit−accuracy gap. Params 98,116 vs 52's 97,604 (+512, the
two hop_proj matrices) — within a few percent, as the spec
requires.

BUG FIX during the smokes: `_eval_margin` picked the all-None
`_scores_hop2` list on hops=1 models, so the hops=1 smoke JSON
reports margin64/margin128 as 0.0. The accuracy and hit numbers
in that JSON are unaffected (they use different code paths), and
the smoke's hit8/accuracy gates passed cleanly — but the 0.0
margins in `torch-load58-mqar-s200-lam0.0-hops1-tp64.json` are a
bug artifact, not a measurement. Fixed before any headline;
no smoke was re-run for it (the smoke's verdict fields are
accuracy/hit, not margin).

## 58 smokes (200 steps, train-pairs 64, lam 0.0)

| | 58a (hops=2) | hops=1 control (same code) | 52a smoke (matrix 17) |
|---|---|---|---|
| MQAR (8 pairs) | 60.7% | **84.4%** | 80.5% |
| Sweep 4/8/16/32/64/128 | 66.8 / 60.7 / 51.2 / 38.1 / 24.3 / 12.8% | 88.8 / 84.4 / 76.7 / 64.5 / 47.0 / 25.8% | 83.8 / 80.5 / 75.8 / 64.4 / 48.1 / 26.3% |
| Hit 8 / 64 / 128 | 66.6% / 42.6% / 33.9% | 94.6% / 74.3% / 61.3% | 91.3% / 73.5% / 60.8% |
| Margin 64 / 128 | −3.326 / −5.283 | 0.0 / 0.0 (bug, see above) | +0.400 / +0.091 |
| Final train loss | 3.08 | 2.00 | 1.97 |
| Train seconds | 830.4 (4.15 s/step) | 347.1 (1.74 s/step) | ~217 total |
| Read ablation | 1.9% (chance) | 2.0% (chance) | 1.2% |
| smoke_pass | **False** (hit8 66.6% < 90%, margin128 −5.28 < −0.5) | **True** | True |

Source files: `results/torch-load58-mqar-s200-lam0.0-tp64.json`,
`results/torch-load58-mqar-s200-lam0.0-hops1-tp64.json`.

The hops=1 control reproduces 52a on the 58 code path — slightly
better, in fact (MQAR 84.4% vs 80.5%, hit8 94.6% vs 91.3%, train
loss 2.00 vs 1.97). The port is verified; nothing about the build
is broken. The two-hop model is the problem: at 200 steps it is
far behind its own control on every number (MQAR −23.7 pts, hit8
−28 pts, margin128 −5.28 vs +0.09), and its train loss (3.08 vs
2.00) says it is much less trained at the same step count — the
second hop makes the model harder to train, not just slower to
evaluate (4.15 s/step vs 1.74).

The per-hop diagnostic is the sharpest part, and it is negative
at smoke scale. On the same trained two-hop weights:

| Load (pairs) | Hop-1 acc | Hop-2 acc | Δacc | Hop-1 hit | Hop-2 hit | Δhit |
|---|---|---|---|---|---|---|
| 8 | 62.8% | 60.7% | −2.1 pts | 70.8% | 66.6% | −4.2 pts |
| 64 | 25.8% | 24.3% | −1.5 pts | 44.6% | 42.6% | −2.1 pts |
| 128 | 13.2% | 12.8% | −0.4 pts | 33.9% | 33.9% | +0.0 pts |

Hop 2 is below hop 1 on accuracy at every load and below-or-flat
on hit rate — the update is amplifying first-hop errors, exactly
the failure mode the spec's smoke clause names ("report it before
burning the headline"). The gap diagnostic is wide at smoke
(hit128 − acc128 = 21.1 pts), but so is 52a's at smoke (25 pts),
so the gap alone says nothing yet. What says something is that
hop 2 does not move hit at all at 128 (+0.0 pts) while accuracy
falls: the second hop re-scores the same store and returns a
worse answer from the same ranking. That is not a readout win
in embryo; it is a readout loss.

Decision (recorded, per the spec's smoke clause and the run's
discipline): the headline runs anyway. A 200-step smoke does not
kill in this run — 56a's smoke failed hit8 (82.2%) and its
headline ran; 53a's smoke failed hit8 (87.5%) and its headline
landed at 89.1% / 40.4% at 128. The train-loss gap (3.08 vs 2.00)
leaves open that the two-hop model is undertained at 200 steps
rather than structurally worse, and only the 2000-step headline
can tell those apart. But the smoke sets the bar for what the
headline must show: hop 2 must reverse a deficit that exists at
smoke, not merely extend a lead. If the headline repeats the
smoke shape (hop-2 ≤ hop-1), the second hop is decoration that
costs training speed, and the verdict is KILLED on its own
diagnosis.

## 58a headline (2000 steps, hops=2, train-pairs 64) — KILLED

| | 58a headline | Bar | 52a (control) |
|---|---|---|---|
| MQAR (8 pairs) | **82.1%** | ≥90.35% | 90.35% |
| Sweep 4/8/16/32/64/128 | 88.8 / 82.1 / 73.5 / 59.7 / **44.7** / **22.9%** | ≥61.5% at 64, ≥40.4% at 128 | 91.6 / 90.4 / 85.7 / 71.1 / 61.5% (to 64) |
| Hit 8 / 64 / 128 | 54.1% / 37.6% / 32.0% | — | 96.3% / 68.8% / 63.7% (d=128) |
| Margin 8 / 64 / 128 | +36.09 / +2.79 / −2.58 | — | +1.537 / +0.453 / +0.231 (d=128) |
| Read ablation | 1.3% (chance — read load-bearing) | — | 1.7% |
| Final train loss | 1.47 (52a smoke: 1.97 at 200 steps) | — | — |
| Train seconds | 3333.3 (1.67 s/step — box freed up vs the smoke) | — | — |

Source file: `results/torch-load58-mqar-lam0.0-tp64.json`
(2000 steps, 98,116 params).

All three headline halves fail: MQAR 82.1% < 90.35%, 64-pair
44.7% < 61.5%, 128-pair 22.9% < 40.4%. The collapse did not
move up a load — it moved DOWN: 58a at 2000 steps is worse at
every load than 52a, and worse than 53a's 40.4% at 128 by 17.5
pts. The second hop did not buy what doubling the training load
bought; it cost 8 pts of MQAR against the model it was added to.

The mechanism diagnostic is flat, exactly as the smoke
predicted — the headline did not reverse the smoke shape:

| Load (pairs) | Hop-1 acc | Hop-2 acc | Δacc (bar ≥+5) | Hop-1 hit | Hop-2 hit | Δhit (bar ±5) |
|---|---|---|---|---|---|---|
| 8 | 84.0% | 82.1% | −1.9 pts | 54.2% | 54.1% | −0.1 pts |
| 64 | 41.7% | 44.7% | +3.0 pts | 39.2% | 37.6% | −1.6 pts |
| 128 | 22.9% | 22.9% | −0.0 pts | 31.5% | 32.0% | +0.5 pts |

At 128 pairs hop-2 accuracy minus hop-1 accuracy is −0.03 pts
against the +5 bar, with hit flat (+0.47 pts) — the second hop
re-scores the same store and returns the same answer. The
readout-vs-ranking mechanism claim is dead on its own
diagnostic, not just on the headline. At 64 pairs the +3.0 pt
accuracy gain is below the +5 bar and comes with hit DOWN
1.6 pts — the opposite of a readout win (better answers from
the same ranking would keep hit flat; here the ranking got
slightly worse while accuracy rose slightly, i.e. noise around
a flat mechanism).

Two more things the headline says. First, the gap diagnostic
"passes" (hit128 − acc128 = 9.1 pts ≤ 15) only because both
sides collapsed: hit128 is 32.0% against 52-at-d128's 63.7% —
there is no ranking left to convert, so the gap narrowed by
losing the ranking, not by fixing the readout. Second, the
read itself degraded under two-hop training: support drifted
from 7.85 to 5.75 over training (eval support 5.04 vs expected
6.88 — the `FLAG-SUPPORT-DRIFT` falsifier), and hit8 is 54.1%
against the control's 94.6% at smoke. The second hop does not
merely add nothing; training through it damages the first
hop's ranking. The margin8 of +36 (against +1.5 for 52-at-d128)
with hit8 at 54% says the scores are extremely peaked when the
true key is on top and wrong the rest of the time — a
winner-take-all read that has stopped ranking.

**Verdict: 58a KILLED** — joint headline fails on all three
halves, and the readout-vs-ranking diagnostic fails (Δacc128
−0.03 pts vs +5). The value side as attacked here (a second
hop over the same store) is dead: it adds nothing at 200 steps
and costs 8 pts of MQAR at 2000. The 53+58 combination
(two-hop read trained at 128 pairs) is NOT the matrix-19 lead
— there is nothing to combine. The named follow-ups if the
value side is revisited are the Mahalanobis/whitened read and
the hard top-1 read, not a third hop.

## Hops=1 control headline (2000 steps, same code) — PASS as a 52a rerun

| | Control headline | 52a (Kaggle) | 58a headline |
|---|---|---|---|
| MQAR (8 pairs) | **90.9%** | 90.35% | 82.1% |
| Sweep 4/8/16/32/64/128 | 92.4 / 90.9 / 86.2 / 71.4 / **61.7** / **34.3%** | 91.6 / 90.4 / 85.7 / 71.1 / 61.5% (to 64) | 88.8 / 82.1 / 73.5 / 59.7 / 44.7 / 22.9% |
| Hit 8 / 64 / 128 | 96.4% / 68.6% / 62.7% | 96.3% / 68.8% | 54.1% / 37.6% / 32.0% |
| Margin 8 / 64 / 128 | +1.629 / +0.446 / +0.219 | +0.437 at 64 | +36.09 / +2.79 / −2.58 |
| Read ablation | 1.7% (chance) | 1.7% | 1.3% |
| Train seconds | 2272.9 (1.14 s/step) | — | 3333.3 |

Source file: `results/torch-load58-mqar-lam0.0-hops1-tp64.json`
(2000 steps, 98,116 params; margins real this time — the
smoke's 0.0 margin bug is fixed).

The control reproduces 52a on the 58 code path to within a
point on every number (MQAR 90.9% vs 90.35%, sweep 61.7% vs
61.5% at 64, hit64 68.6% vs 68.8%, margin64 +0.446 vs +0.437).
The build is clean; 58a's failure is the second hop, not the
port. 58a vs this control: MQAR −8.8 pts, 64-pair −17.0 pts,
128-pair −11.4 pts — the spec's "58a must beat the control by
≥5 pts at 128" bar fails by 16.4 pts in the wrong direction.
**Candidate 58's two-hop idea is KILLED; 58b (value-capacity
attribution) still runs.**

## 58b — value-capacity attribution (val_dim 32, hops=1) — GPU headline landed, CPU re-run deciding

Kaggle GPU (charlesblob/arch-matrix18-58b, Tesla T4, TF32 off,
device cuda, kernel wall ~42 min, train 1611.4s):

| | 58b GPU | Bar | Control CPU (val_dim 16) |
|---|---|---|---|
| MQAR (8 pairs) | **89.4%** | ≥90.35% | 90.9% |
| Sweep 4/8/16/32/64/128 | 93.4 / 89.4 / 84.1 / 71.6 / **63.0** / **35.9%** | ≥61.5% at 64, ≥40.4% at 128 | 92.4 / 90.9 / 86.2 / 71.4 / 61.7 / 34.3% |
| Hit 8 / 64 / 128 | 95.7% / 70.7% / 64.9% | — | 96.4% / 68.6% / 62.7% |
| Margin 64 / 128 | +0.493 / +0.234 | — | +0.446 / +0.219 |
| Read ablation | 1.4% (chance) | — | 1.7% |
| Params | 119,108 (vs 98,116) | — | 98,116 |

Source files: `results/torch-load58-mqar-lam0.0-vd32-hops1-tp64-gpu.json`
(GPU; the in-kernel 30-step smoke is
`torch-load58-mqar-s30-lam0.0-vd32-hops1-tp64-gpu.json`:
loss 3.99, MQAR 27.7% — smoke gate passed).

On GPU numbers alone 58b fails two headline halves — but both
are within 5 pts of their bars (MQAR −0.95 pts, 128-pair −4.5
pts), and the coordinator's Kaggle rule says exactly that case
gets decided on CPU. So no verdict yet: the CPU re-run (same
command, device cpu) is running now and decides it. What the
GPU numbers already say is that widening the values buys
nothing large: 58b-GPU vs the val_dim-16 control is MQAR
−1.5 pts, sweep64 +1.3 pts, 128-pair +1.6 pts — all within
noise. If the CPU re-run confirms that shape, value capacity
is the same trap as key capacity (56a), and the value side as
attacked here (width and refinement both) is closed.

## 58b CPU deciding run (2000 steps, val_dim 32, hops=1) — RUNNING

Same command as the GPU run, device cpu. Projected ~55 min
(control headline: 2272.9s train + eval).

## 57 build (done, code only — no training yet)

`rmc57.py` + `train_rmc57.py`, copied from 51's `rmc.py` /
`train_rmc_div.py`. The read swap is one line: `h + M.mean`
becomes a per-slot content-addressed read (q = W_q h_t, K/V from
slots, softmax over 8 slots) when `--read perslot` (default);
`--read mean` reproduces 51 exactly. Same param count in both
modes (125,376 — the read projections exist in both, unused in
mean mode). New diagnostics: mean per-query read-attention
entropy in bits (uniform over 8 slots = 3 bits) and the
read-zero ablation. Smoke criteria per the 57 spec (cosine gate
only at λ > 0; read entropy < 3 bits).

## 59 build (done, code only — no training yet)

`comp59.py` + `train_comp59.py`, assembled from existing code,
no new device: recall column = 52's exact model minus its
embedding (2 Blocks of TwoHopReadLayer, hops=1) + vocab head;
reversal column = 36's stack as built in 36 (2 Blocks of
SCMLayer) + vocab head; parity column = 40's BinCountLayer fed
from the shared embedding (tokens passed) + LSB-only parity
head, zero-init. Total 179,864 params (52 alone: 97,604) — the
spec's stated cost, not a matched-params build. Trainer follows
49's paired-batch loop extended to three tasks (MQAR tp64 +
rcopy + parity per step): three backward passes, embedding gets
the sum of the three gradients, each column gets only its own.
Embedding-gradient cosines reported for all three task pairs.
Double-dissociation ablations in the result JSON (read-zero /
stack-zero / register-frozen via `set_ablate(register=True)` —
the register frozen at zero, not the frozen-gate diagnostic,
which would force the gate open and keep counting).
