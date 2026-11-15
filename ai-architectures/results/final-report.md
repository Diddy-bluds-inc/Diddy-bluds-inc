# Novel AI Architecture — Final Report

**Run:** Sat Nov 14, 2026, evening (replaces the planned Wed Nov 18 run)
**Token budget:** hard cap ~82% of free weekly usage (9% used at approval,
leave ~18% spare). 1B additional tokens untouched throughout.
**Hardware:** CPU only — 4 vCPUs, ~7.7 GB RAM, no GPU. PyTorch 2.15.0+cpu.
**Honest summary up front:** phases 1–2 found no novel architecture
that beat the transformer at toy scale. Phase 3 changed that on
recall: TRM (candidate 13), one tiny shared block recursed 3x,
beats the transformer on MQAR (56.7% vs 46.7% at 2000 steps) and
on copy (84.0% vs 80.3%), at roughly half the parameters — the
first model in the run to do so. Single seed, so it needs
confirmation, and it still fails parity like everything else
(and its test-time recursion dial does nothing, or hurts). RLT
(candidate 12) was killed on its own falsifier: chance on parity
at every length. The most promising direction that survives is
still the one the industry already shipped — the 3:1
recurrent/attention hybrid — plus now TRM as a recall mechanism
and the TTT hybrids as language modelers. Everything else either
diverged, stayed near chance, or failed its own falsification
test. This is a real result, not a null from not trying: 45+
training runs, all recorded with their numbers below.

## 1. Starting point (Thomas's existing research)

- Oct 19, 2026 turning-point research: the most likely next massive shift
  is AI automating AI research (bounded recursive self-improvement), point
  estimate Q2 2028.
- Nov 5, 2026 METR assessment: Anthropic is improving model capabilities
  at about twice its historical rate, with roughly 80% of the acceleration
  likely due to AI being used to develop AI — the first real evidence of
  that loop in the data.
- Nov 6, 2026 architecture answer: a large architectural change is almost
  certain, but as a slow takeover rather than one clean break — a
  non-transformer matching or beating frontier transformers on most things
  at ~40% by 2030 and ~70% by 2035, with AI designing architectures
  itself as the thing that could compress the timeline.
- This run was an attempt to find, by building and testing, a piece of
  that next architecture. It did not find one. What it did find is how
  hard the transformer is to beat even at toy scale, and which ideas fail
  first and why.

## 2. Survey of the non-transformer landscape (as of Nov 2026)

Full notes: `survey/landscape-2026-11.md`.

- **Gated DeltaNet-2** (NVIDIA, May 2026, arXiv 2605.22791): decoupled
  erase/write gates on the delta rule. Best retrieval among Mamba-2,
  GDN, KDA, Mamba-3 at 1.3B/100B tokens; strong on RULER multi-key.
  Fixes: state decay vs overwrite trade-off. Loses: still fixed-size
  state, exact copy of long random strings is impossible (Jelassi et
  al. 2024, pigeonhole argument).
- **Log-Linear Attention** (ICLR 2026): hierarchical Fenwick-tree state,
  O(T log T). MQAR 64 pairs: Mamba-2 89.6 → 92.9, GDN 79.0 → 84.4.
  Fixes: multi-scale retrieval. Loses: extra complexity, still bounded
  state.
- **Qwen3-Next / Qwen3.5, 3:1 hybrid**: 3 Gated DeltaNet layers per 1
  gated-attention layer. 80B-A3B, 262k context. This is now the flagship
  layout — the industry's answer is "mostly recurrent, some attention".
- **Titans** (Google, Dec 2024): surprise-gated neural long-term memory
  + sliding-window attention + persistent memory. Inspiration for the
  surprise-delta candidate here.
- **Test-time training / fast weights**: update a small weight matrix
  during the sequence (Titans, TTT). Fixes: memory that adapts to the
  current context. Loses: compute per token, stability.
- **Diffusion / non-autoregressive LMs**: parallel generation, better
  infilling; lose on pure autoregressive quality per FLOP so far.
- **RWKV, Hyena, Mamba-2**: linear-time recurrence; all hit the same
  wall — fixed-size state cannot hold arbitrary long-range exact
  information, and on reasoning tasks they lag attention.

## 3. Candidates proposed

Seven divergent ideas in `candidates/brainstorm-divergent.md`, ranked.
Five were built and tested (files in `candidates/`):

| # | Idea | Mechanism in one line |
|---|------|-----------------------|
| 1 | Surprise-Delta | DeltaNet write gate driven by prediction surprise (Titans-style) |
| 2 | TTT FastWeight | Test-time-training fast-weight memory layer |
| 3 | Skip-LM | Recurrent layer that skips ahead to salient positions |
| 4 | Sorted-Key Memory | Keys sorted at write time, bisect at read time |
| 5 | Stack + Counter | Differentiable stack + counter for exact algorithmic tasks |

Rejected without building (in brainstorm file): re-ratioed hybrid, bigger
TTT inner loop, larger SSM state, better RoPE/persistent tokens,
mixture-of-SSMs, RAG-over-context — all re-skins of known work.

## 4. Prototype setup (reproducible)

- `prototypes/torch_lab/`: `tasks.py` (MQAR, copy-with-delay, parity,
  char-LM on Tiny Shakespeare), `models.py` (all models at d=64),
  `train.py`, `eval_parity_gen.py`, `run_matrix*.sh`.
- All models ~77–108k params, 2 layers, except hybrid31 (~183k, 4
  layers — NOT param-matched, noted wherever it appears).
- Training: AdamW, cosine schedule, batch 64, seed 0.
- Tasks: MQAR (8 key-value pairs, vocab 64, chance 1.6%), copy
  (length 16, delay 32), parity (length 32, chance 50%), char-LM
  (Tiny Shakespeare, seq 128, 1500 steps).
- Results live in `results/*.json` (one file per run); logs in
  `logs/matrix*.log`. Every number in this report comes from those files.

## 5. Results

### 5.1 MQAR (8 pairs, 2000 steps, chance 1.6%)

| Model | Accuracy | Eval loss | Time | Notes |
|-------|----------|-----------|------|-------|
| transformer | **46.7%** | 2.09 | 191s | best by far |
| ttt_fastweight | 14.2% | 3.22 | 166s | stable, weak |
| hybrid31 (lr 5e-4) | 13.0% | 3.23 | 831s | 183k params, still weak |
| deltanet (lr 5e-4) | 12.0% | 3.44 | 522s | diverges at lr 2e-3 |
| skm | 7.4% | 3.95 | 857s | sort key never learned |
| surprise_delta | NaN | NaN | 537s | diverged at lr 2e-3 AND 5e-4 |

### 5.2 Copy (length 16, delay 32, 1500 steps)

| Model | Accuracy | Notes |
|-------|----------|-------|
| transformer | **80.3%** | |
| deltanet (lr 5e-4) | 47.5% | |

### 5.3 Parity (length 32, 1000 steps, chance 50%)

| Model | Accuracy |
|-------|----------|
| transformer | 48.6% |
| deltanet | 48.3% |
| ttt_fastweight | 48.3% |
| scm | 48.6% |
| surprise_delta | NaN (diverged) |

Nobody learned parity — not even the transformer, and not even the
stack+counter model built for exactly this.

### 5.4 Parity length-generalisation (train ≤16, 1500 steps)

| Model | len 16 | 24 | 32 | 48 | 64 |
|-------|--------|----|----|----|----|
| scm | 51.9% | 52.0% | 48.6% | 47.5% | 48.4% |
| transformer | 51.9% | 52.0% | 48.6% | 47.5% | 48.4% |

Identical to four decimals — both models predict a constant class, so
accuracy is just the base rate of the same eval batches. Neither model
learned anything to generalise.

### 5.5 Char-LM (Tiny Shakespeare, 1500 steps)

| Model | Val perplexity | Next-char acc. | Time |
|-------|---------------|----------------|------|
| transformer | **9.96** | 32.1% | 565s |
| deltanet (lr 5e-4) | **7.35** | 41.3% | 1974s |
| hybrid31 (lr 5e-4) | **6.89** | 43.1% | 3333s |
| skip_lm | 10.29 | 31.3% | 447s |
| ttt_fastweight | **5.47** | 43.3% | 499s |

**This is the one genuine finding of the run.** DeltaNet is *worse*
than the transformer at exact recall (MQAR 12% vs 47%, copy 47% vs
80%) and *better* at language modelling (perplexity 7.35 vs 9.96,
next-char accuracy 41% vs 32%). The trade-off the published
literature describes — recurrent state is good at soft language
statistics, bad at exact retrieval — reproduced cleanly in our own
numbers, at toy scale, on the same data and training budget. It is
also the strongest argument in the report for the hybrid: take the
recurrent layers' LM strength and add attention layers for recall.

The surprise in the table is TTT FastWeight: 5.47 perplexity, the
best of all five, at 92k params and 499 seconds — the smallest and
cheapest model and the best language modeler, despite being the
worst at exact recall (14.2% MQAR). The fast-weight update is good
at soft statistics and bad at retrieval, the same trade-off pushed
further. Hybrid31 lands second at 6.89, ahead of DeltaNet and the
transformer, which is the hybrid doing what it is supposed to do —
just not enough to beat TTT on this test. Skip-LM is the only model
worse than the transformer (10.29 vs 9.96), and its skip rate was
only 2.8%: the gate barely skipped anything, so the mechanism did
nothing useful.

### 5.6 Longer training (6000 steps, MQAR)

| Model | MQAR acc. (6000 steps) | MQAR acc. (2000 steps) | Time |
|-------|------------------------|------------------------|------|
| deltanet (lr 5e-4) | 13.0% | 12.0% | 1526s |
| transformer | **58.2%** | 46.7% | 509s |

Longer training does not close the recall gap — it widens it.
DeltaNet goes from 12.0% to 13.0% with three times the steps; the
transformer goes from 46.7% to 58.2% in a third of the time (509s
vs 1526s). The recurrent model is not just slower to learn recall,
it plateaus; the transformer keeps improving. At this scale there
is no sign the recurrent models catch up on exact retrieval with
more training.

## 6. Verdicts per candidate

- **Surprise-Delta — KILLED.** Diverged at two learning rates on two
  tasks. Unbounded surprise gate saturates the write gate and the state
  blows up. A bounded variant is a possible follow-up, not a result.
- **TTT FastWeight — back on the shortlist, as a language modeler.**
  14.2% MQAR vs 46.7% transformer is still not a win on recall, but
  its char-LM result (5.47 perplexity, 43.3% next-char accuracy, the
  best of all five models, at 92k params and 499s) is the single
  strongest language-modelling number in the whole run. Weak alone
  on retrieval, worth a real shot as a layer inside a hybrid.
- **Skip-LM — KILLED.** Its only test was char-LM and it was the only
  model worse than the transformer (10.29 perplexity vs 9.96, 31.3%
  vs 32.1% accuracy). The skip rate was 2.8% — the gate barely
  skipped anything — so the mechanism did nothing. Drops out.
- **Sorted-Key Memory — KILLED.** 7.4% MQAR; the sort key never learned
  a usable ordering.
- **Stack + Counter — KILLED.** Failed its own falsification test:
  chance at every length, including the training length.
- **Hybrid 3:1 — survives, weakly.** It is the only candidate that is
  also the industry's shipped answer, and it is stable at safe LR. But
  13.0% MQAR at 183k params does not beat a 108k transformer, so at
  this scale it is not evidence of superiority — only of viability.
  Its char-LM result (6.89 perplexity, second-best of five) is the
  one thing that keeps it above the pure recurrent models: the
  hybrid does what it is supposed to do, just not enough to beat
  TTT on this test.

## 7. Ranked shortlist (strongest first)

1. **3:1 hybrid (recurrent + sparse attention)** — the only direction
   with both real-world evidence (Qwen3-Next) and a stable prototype
   here. Next step would be scaling it up (more layers, longer
   training) rather than more toy tests.
2. **TTT / fast-weight memory** — best language modeler in the run
   (5.47 perplexity on Tiny Shakespeare, cheapest and fastest too),
   stable and principled, and the cheapest to combine with a hybrid.
   Weak alone on recall (14.2% MQAR), worth a real shot as a layer
   inside a hybrid — ideally a TTT + attention hybrid, which is now
   the most interesting untested combination here.
3. **Bounded surprise gating** — the Titans idea is sound; our
   implementation was not. A capped, normalised surprise signal is
   the one untested variant worth building.
4. Everything else tested here: dead ends at this scale.

## 8. What this does NOT show

- Toy scale (d=64, 2 layers, ~100k params, 1–2k steps) is not a fair
  test of architectures designed for billions of parameters. The
  published results for Gated DeltaNet-2, Qwen3-Next, and Log-Linear
  Attention were measured at 1B+ parameters and 100B+ tokens; nothing
  here contradicts them.
- MQAR/copy/parity are recall and algorithmic probes, not language
  modelling. A model can be worse at exact recall and better at
  long-context language modelling (in fact that is the usual SSM
  trade-off).
- The char-LM results are the most language-like test here. They
  are now complete (section 5.5): TTT FastWeight 5.47, hybrid31
  6.89, DeltaNet 7.35, transformer 9.96, skip_lm 10.29 perplexity.

## 9. Bugs found and fixed (honesty log)

- DeltaLayer gate projections were created with `bias=False` and then
  had `.bias` set — crashed 5 runs in matrix1. Fixed by giving the
  projections biases.
- TTT layer einsum subscripts were wrong (`"bcv"` for a `(B,C,d)`
  output). Fixed.
- Copy task target window was off by one (slice 49:65 on a length-64
  sequence). Fixed.
- Matrix2 died mid-run when its shell was killed; the remainder was
  rerun as matrix2b under `setsid`.
- The numpy harness's 100-step smoke test (~52%, chance) was not a
  finding — the loop was too short. Real training needed 1000+ steps.

## 10. Chat window

No prototype reached the bar for a chat Space. The best char-LM model
is a toy Tiny-Shakespeare next-character predictor at perplexity ~10 —
it would produce Shakespeare-flavoured gibberish, not a conversation.
Per the task instructions, no fake chat window with canned responses
was shipped.

## 12. Phase 2 results (Sun Nov 15, 2026)

Phase 2 tested the four untested combos from the phase-1
shortlist: TTT inside a hybrid (candidates 06, 07, 08), bounded
surprise gating (candidate 09), plus a new "switch" task (a
rule-change probe: the recall answer flips mid-query, testing
adaptation rather than retrieval), a d=128 scale-up, 6000-step
MQAR, and a TTT chunk-size ablation. 30 runs in total (16 in
matrix5, 14 in matrix6). Every number below comes from a
`results/torch-*.json` file, except the three 2000-step MQAR
numbers marked †, which survive only in `logs/matrix5.log`
because the 6000-step runs overwrote their result files
(train.py writes `torch-<model>-mqar.json` regardless of steps).

### 12.1 MQAR (8 pairs, 2000 steps, d=64, chance 1.6%)

| Model | Accuracy | Eval loss | Time | Params |
|-------|----------|-----------|------|--------|
| transformer (phase 1) | **46.7%** | 2.09 | 191s | 108k |
| ttt_delta_hybrid | **22.0%** | 2.72 | 631s | 183k |
| ttt_hybrid4 | 14.5% | 3.03 | 306s | 183k |
| ttt_fastweight (phase 1) | 14.2% | 3.22 | 166s | 91k |
| ttt_hybrid | 13.6% † | 3.01 | 189s | 100k |
| hybrid31 (phase 1) | 13.0% | 3.23 | 831s | 183k |
| deltanet (phase 1) | 12.0% | 3.44 | 522s | 92k |
| bounded_surprise | 11.6% † | 3.50 | 549s | 96k |

The attention layer did not rescue recall. ttt_hybrid (13.6%)
scores *below* plain TTT (14.2%): the TTT layer blurs exact
token identity before attention ever sees it. ttt_delta_hybrid
is the only real move — 22.0%, best of any non-transformer — but
still less than half the transformer.

### 12.2 Copy (length 16, delay 32, 1500 steps, d=64)

| Model | Accuracy | Notes |
|-------|----------|-------|
| transformer (phase 1) | **80.3%** | |
| deltanet (phase 1) | 47.5% | |
| ttt_hybrid | 19.9% | attention layer rescues nothing |
| bounded_surprise | NaN | **diverged** at lr 5e-4 |

### 12.3 Char-LM (Tiny Shakespeare, 1500 steps, d=64)

| Model | Val perplexity | Next-char acc. | Time | Params |
|-------|---------------|----------------|------|--------|
| ttt_delta_hybrid | **3.27** | 64.7% | 2435s | 183k |
| ttt_hybrid4 | **3.51** | 60.4% | 957s | 183k |
| ttt_hybrid | **4.16** | 56.7% | 535s | 100k |
| ttt_fastweight (phase 1) | 5.47 | 43.3% | 499s | 92k |
| hybrid31 (phase 1) | 6.89 | 43.1% | 3333s | 183k |
| deltanet (phase 1) | 7.35 | 41.3% | 1974s | 92k |
| transformer (phase 1) | 9.96 | 32.1% | 565s | 108k |
| bounded_surprise | NaN | 4.0% | 2017s | 96k |

This is the phase-2 headline, and it is the opposite of the
recall story: **every TTT hybrid beats every phase-1 model on
language modelling, by a lot.** ttt_delta_hybrid at 3.27
perplexity is the best language modeler in the entire run, and
even the 2-layer ttt_hybrid (4.16, 100k params, 535s) beats the
best phase-1 model (TTT 5.47). The transformer is now the
*worst* language modeler of the stable models, at 9.96. The
trade-off from phase 1 has sharpened into a split: recurrent/TTL
layers own soft language statistics, attention owns exact
retrieval, and no stack tested here owns both.

### 12.4 Switch probe (rule change mid-query, 2000 steps, d=64)

| Model | Accuracy | Eval loss |
|-------|----------|-----------|
| transformer | **48.6%** | 2.07 |
| ttt_hybrid | 9.0% | 3.46 |
| hybrid31 | 8.3% | 3.53 |
| ttt_fastweight | 8.2% | 3.56 |
| deltanet | 7.9% | 3.60 |
| bounded_surprise | 6.2% | 3.84 |

The switch task was built to favour test-time adaptation — a
fixed state should struggle with a rule change, TTT should
adapt. It did not happen. Every recurrent/hybrid model is under
9%; only the transformer adapts (48.6%). Whatever TTT's
fast-weight updates are doing, they are not tracking a rule
change at this scale. This is the cleanest single result in
phase 2 for "attention is doing something the recurrent layers
simply are not".

### 12.5 Scale-up: d=128 (4x params, MQAR 2000 / char-LM 1500)

| Model | MQAR d=64 | MQAR d=128 | Char-LM d=64 | Char-LM d=128 |
|-------|-----------|-----------|--------------|---------------|
| transformer | 46.7% | **64.9%** | 9.96 | 7.77 |
| ttt_hybrid | 13.6% | 13.9% | 4.16 | 3.25 |
| hybrid31 | 13.0% | 13.3% | 6.89 | 5.96 |
| deltanet | 12.0% | 13.1% | 7.35 | — (not run) |

Scaling up does not close the recall gap — it widens it. The
transformer goes 46.7% → 64.9% on MQAR with 4x the params; the
recurrent and hybrid models are flat (13–14%). On char-LM
everything improves with scale, and the TTT hybrids keep their
lead (3.25 vs 7.77). The recall wall is not a capacity problem
at this scale; it is a mechanism problem.

### 12.6 Longer training: MQAR 6000 steps, d=64

| Model | 2000 steps | 6000 steps |
|-------|-----------|-----------|
| transformer (phase 1) | 46.7% | **58.2%** |
| ttt_hybrid | 13.6% | 14.6% |
| ttt_hybrid4 | 14.5% | 13.8% |
| bounded_surprise | 11.6% | 12.5% |
| deltanet (phase 1) | 12.0% | 13.0% |

Same story as phase 1: longer training does not close the gap.
The transformer gains 11.5 points with 3x the steps; the
recurrent/hybrid models gain about 1 point or go backwards.

### 12.7 TTT chunk-size ablation (ttt_fastweight, d=64)

| Chunk | Char-LM perplexity | Char-LM acc. | MQAR |
|-------|-------------------|--------------|------|
| 8 | **4.05** | 54.2% | 12.1% |
| 16 (default, phase 1) | 5.47 | 43.3% | **14.2%** |
| 32 | 7.39 | 36.4% | 6.1% |

Smaller chunks help language modelling a lot (4.05 vs 5.47)
and hurt recall slightly (12.1% vs 14.2%); larger chunks hurt
both. The fast-weight update frequency is a real dial, and
chunk 8 is the best pure-TTT language modeler per parameter in
the run — worth carrying into any future hybrid, where it was
not tested (all hybrids ran at chunk 16).

### 12.8 Verdicts per phase-2 candidate

- **TTT + Attention Hybrid (06) — KILLED as a recall fix.**
  MQAR 13.6% does not beat plain TTT (14.2%), so per its own
  falsifier the attention layer is not rescuing recall. Demoted
  to a language-modelling variant: char-LM 4.16 ppl (3.25 at
  d=128) beats TTT and the transformer.
- **TTT 3:1 Hybrid (07) — SURVIVED, narrowly.** Beat hybrid31
  on both its falsifiers: char-LM 3.51 vs 6.89, MQAR 14.5% vs
  13.0%. Second-best language modeler in the run. Still a third
  of the transformer on recall, and 6000 steps made it worse.
- **TTT + DeltaNet + Attention Hybrid (08) — SURVIVED, the
  strongest candidate in the whole run.** Best char-LM of any
  model tested in either phase (3.27 ppl, 64.7% next-char) and
  best non-transformer recall (22.0% MQAR). The one stack where
  adding mechanisms helped on both tasks. Still loses to the
  transformer on recall by more than 2x.
- **Bounded Surprise Gating (09) — KILLED, decisively.** NaN on
  copy and char-LM at lr 5e-4, exactly like the unbounded
  version. The bound fixed nothing; the surprise mechanism
  itself is unstable in this implementation. MQAR 11.6% is below
  plain DeltaNet.

### 12.9 Updated ranked shortlist (strongest first)

1. **TTT + DeltaNet + Attention hybrid (08)** — best LM (3.27
   ppl) and best non-transformer recall (22.0% MQAR) in the run.
   The only stack that improved on both tasks at once.
2. **TTT 3:1 hybrid (07)** — 3.51 ppl, 14.5% MQAR. Same layout
   idea, weaker than 08 on both tasks.
3. **TTT hybrid, 2-layer (06)** — 4.16 ppl (3.25 at d=128),
   cheapest good language modeler; dead as a recall fix.
4. **TTT FastWeight, chunk 8** — 4.05 ppl at 92k params; the
   chunk ablation says smaller fast-weight chunks are worth
   testing inside a hybrid (not yet done).
5. **3:1 hybrid31 (DeltaNet + attention)** — 6.89 ppl (5.96 at
   d=128), 13.0% MQAR. The industry's shipped layout, still
   viable, still not beating a plain transformer on recall.
6. **Bounded surprise gating** — dead. Diverged at lr 5e-4 on
   two of three tasks.
7. Everything else from phase 1: dead ends at this scale.

### 12.10 Updated verdict

Nothing beat the transformer on recall, at any width, any
training length, or in any hybrid tested. The best
non-transformer MQAR in either phase is 22.0%
(ttt_delta_hybrid) against the transformer's 46.7% at d=64 and
64.9% at d=128; the switch probe is worse (48.6% vs under 9%
for every other model). On language modelling the result is the
mirror image: the transformer is the worst stable model tested
(9.96 ppl at d=64, 7.77 at d=128) and every TTT hybrid beats it
by a factor of two or more (3.27–4.16 at d=64). The two
capabilities live in different mechanisms at this scale, and
stacking them did not transfer either capability to the other
layer — the hybrid gets the LM strength and keeps the recall
weakness. That is the honest shape of the result: a clean,
reproduced trade-off, not a new architecture.

### 12.11 Run log honesty note

- Matrix5's single-script run was SIGTERMed partway (during
  bounded_surprise char-LM, after ~2h); the remaining runs were
  completed in smaller batches, all logged in logs/matrix5.log.
  Matrix6 had one SIGTERM during the first d=128 char-LM
  attempt; the run was retried and completed. All 16 matrix5
  runs and all 14 matrix6 runs finished; nothing is missing.
- The three 6000-step MQAR runs overwrote the 2000-step
  `torch-<model>-mqar.json` files for ttt_hybrid, ttt_hybrid4
  and bounded_surprise. The 2000-step numbers are preserved in
  logs/matrix5.log and marked † above. The chunk-ablation runs
  wrote separate `-c8`/`-c32` files, so the phase-1 baselines
  were not overwritten.
- Token usage: 13% at phase-2 start, 15% at phase-2 end (cap
  ~82%). The 1B additional tokens were not touched.

## 13. Files

- Survey: `survey/starting-points.md`, `survey/landscape-2026-11.md`
- Candidates: `candidates/01-surprise-delta.md`,
  `candidates/02-ttt-fastweight.md`, `candidates/03-skip-lm.md`,
  `candidates/04-sorted-key-memory.md`,
  `candidates/05-stack-counter.md`, `candidates/06-ttt-hybrid.md`,
  `candidates/07-ttt-hybrid4.md`, `candidates/08-ttt-delta-hybrid.md`,
  `candidates/09-bounded-surprise.md`,
  `candidates/12-recurrent-looped-transformer.md`,
  `candidates/13-tiny-recursive-model.md`,
  `candidates/14-atlas-omega-rule.md`,
  `candidates/15-differentiable-neural-computer.md`,
  `candidates/16-product-key-memory-layers.md`,
  `candidates/17-native-sparse-attention.md`,
  `candidates/brainstorm-divergent.md`,
  `candidates/TEMPLATE.md`
- Code: `prototypes/torch_lab/{tasks,models,train,eval_parity_gen}.py`,
  `prototypes/torch_lab/run_matrix{,2,2b,3,3b,4,5,6,7}.sh`,
  `prototypes/harness.py`, `prototypes/models.py` (numpy)
- Results: `results/*.json`, logs in `logs/`

## 14. Phase 3 results (Sun Nov 15, 2026)

Phase 3 tested the two iteration candidates from the phase-2
research: RLT (candidate 12, cross-token feedback — built for
parity, the task nobody learned) and TRM (candidate 13, one tiny
shared block recursed on its own latent state, with a test-time
recursion dial). 15 runs in matrix7 (`logs/matrix7.log`, ~95 min
total), all finished, nothing diverged, nothing crashed, nothing
was SIGTERMed this time. Every number below comes from a
`results/torch-{rlt,trm}-*.json` or `results/parity-gen-{rlt,trm}.json`
file. TRM is only ~50–58k params depending on task (one shared
block) vs the transformer's ~108k — say so wherever they are
compared. RLT is ~84–92k params.

### 14.1 Parity (length 32, 1000 steps, chance 50%)

| Model | Accuracy | Eval loss | Time | Params |
|-------|----------|-----------|------|--------|
| transformer (phase 1) | 48.6% | — | — | 108k |
| rlt | 48.6% | 0.69 | 1028s | 84k |
| trm | 48.3% | 0.69 | 640s | 50k |

Nobody learned parity — still. Not even the two models built
for exactly this. RLT's feedback scale ended at 0.138, barely
above its 0.1 init: on the one task where the feedback mattered,
the model left it almost entirely off. TRM's z_delta was 1.65:
the latent state keeps moving by ~1.6 per recursion step and
never settles.

### 14.2 Parity length-generalisation (train ≤16, 1500 steps)

| Model | len 16 | 24 | 32 | 48 | 64 |
|-------|--------|----|----|----|----|
| transformer (phase 1) | 51.9% | 52.0% | 48.6% | 47.5% | 48.4% |
| scm (phase 1) | 51.9% | 52.0% | 48.6% | 47.5% | 48.4% |
| rlt | 51.9% | 52.0% | 48.6% | 47.5% | 48.4% |
| trm | 49.5% | 50.3% | 48.3% | 49.7% | 50.0% |

RLT's numbers are identical to four decimals to the transformer
and SCM — all three predict a constant class, so accuracy is
just the base rate of the same eval batches. TRM is chance at
every length including the training length. The RLT paper's
headline (100% parity at 256 bits from ≤40-bit training) did
not survive toy scale, and the TRM iteration story did not buy
algorithmic generalisation either.

### 14.3 TRM recursion dial (same trained model, eval_r 1 / 3 / 6)

| Task | r=1 | r=3 (trained) | r=6 |
|------|-----|---------------|-----|
| parity (1000 steps) | 48.3% | 48.3% | 48.3% |
| switch (2000 steps) | — | 31.5% | **16.0%** |

The dial does nothing on parity (identical to four decimals at
all three settings) and actively hurts on switch: 31.5% → 16.0%
when running twice the trained recursion count, with eval loss
worsening from 2.21 to 3.18. The test-time-compute story is
false here. Combined with z_delta staying ~1.0–1.8 on every
task, the "iterate until the answer settles" mechanism does not
hold in this implementation — the latent state never converges,
and extra steps do not refine anything.

### 14.4 MQAR (8 pairs, 2000 steps, chance 1.6%)

| Model | Accuracy | Eval loss | Time | Params |
|-------|----------|-----------|------|--------|
| **trm** | **56.7%** | 1.84 | 233s | 58k |
| transformer (phase 1) | 46.7% | 2.09 | 191s | 108k |
| ttt_delta_hybrid (phase 2) | 22.0% | 2.72 | 631s | 183k |
| ttt_hybrid4 (phase 2) | 14.5% | 3.03 | 306s | 183k |
| rlt | 12.2% | 3.16 | 187s | 92k |

**This is the phase-3 headline, and the first time in the whole
run a model has beaten the transformer on a recall task.**
TRM at 56.7% beats the transformer at 2000 steps (46.7%) and
comes close to the transformer's 6000-step result (58.2%), at
roughly half the parameters and in comparable time. RLT, by
contrast, scores like plain DeltaNet (12.2% vs 12.0%) despite
turning its feedback scale up to 0.743 — the feedback is being
used and still does not buy recall.

### 14.5 Copy (length 16, delay 32, 1500 steps)

| Model | Accuracy | Notes |
|-------|----------|-------|
| **trm** | **84.0%** | best copy score in the run |
| transformer (phase 1) | 80.3% | |
| rlt | 72.9% | feedback scale 0.953 — nearly fully on |
| deltanet (phase 1) | 47.5% | |

TRM beats the transformer on copy too (84.0% vs 80.3%), again
at about half the params. RLT's 72.9% is its best relative
result and the second-best non-transformer copy score, far ahead
of DeltaNet (47.5%) and ttt_hybrid (19.9%).

### 14.6 Switch probe (rule change mid-query, 2000 steps)

| Model | Accuracy | Eval loss |
|-------|----------|-----------|
| transformer (phase 1) | **48.6%** | 2.07 |
| trm | 31.5% | 2.21 |
| rlt | 11.0% | 3.26 |
| ttt_hybrid (phase 2) | 9.0% | 3.46 |

TRM still loses to the transformer on adaptation, but 31.5% is
the best non-transformer switch score by more than 3x — every
other recurrent/hybrid model is under 11%. RLT at 11.0% is also
the best of the non-TRM recurrent models, but nowhere near the
transformer. Recursion helps TRM adapt somewhat; it does not
close the gap.

### 14.7 Char-LM (Tiny Shakespeare, 1500 steps)

| Model | Val perplexity | Next-char acc. | Time | Params |
|-------|---------------|----------------|------|--------|
| ttt_delta_hybrid (phase 2) | **3.27** | 64.7% | 2435s | 183k |
| ttt_hybrid4 (phase 2) | **3.51** | 60.4% | 957s | 183k |
| ttt_hybrid (phase 2) | **4.16** | 56.7% | 535s | 100k |
| rlt | 5.74 | 48.4% | 684s | 92k |
| ttt_fastweight (phase 1) | 5.47 | 43.3% | 499s | 92k |
| hybrid31 (phase 1) | 6.89 | 43.1% | 3333s | 183k |
| deltanet (phase 1) | 7.35 | 41.3% | 1974s | 92k |
| trm | 9.93 | 32.4% | 837s | 58k |
| transformer (phase 1) | 9.96 | 32.1% | 565s | 108k |

TRM is essentially tied with the transformer on LM (9.93 vs
9.96) — exactly as its candidate file predicted: recursion adds
nothing where there is no "answer" to refine. RLT at 5.74 sits
between the TTT hybrids and DeltaNet: better than the
transformer, not close to the best. The split from phase 2
holds and now has a third pole: TTT hybrids own LM, TRM owns
recall, the transformer owns neither outright any more but is
second-best at recall and worst at LM — and still the only
model that adapts on the switch probe.

### 14.8 Verdicts per phase-3 candidate

- **RLT (12) — KILLED as a parity / state-tracking
  architecture.** Chance on parity at fixed length (48.6%)
  and at every generalisation length, with numbers identical
  to the constant-class baselines. The feedback mechanism is
  real (scale grows to 0.95 on copy, 0.78 on switch, 0.74 on
  MQAR) but it buys copy skill (72.9%) and decent LM (5.74
  ppl), not algorithmic generalisation — and on parity, where
  it mattered, the scale stayed at 0.138. Demoted to a
  mid-tier copy/LM variant.
- **TRM (13) — SURVIVED, promoted to the top of the
  shortlist, with two caveats.** Killed as a parity /
  recursion-dial story (chance at every length; the dial does
  nothing on parity and halves switch accuracy at r=6; the
  latent state never converges). But MQAR 56.7% and copy 84.0%
  both beat the transformer — the first model in the run to
  do that on recall, at ~half the parameters — and switch
  31.5% is the best non-transformer adaptation score by 3x.
  Caveats, stated plainly: single seed (0), one run each, so
  the MQAR/copy wins need a second seed and longer training
  before they count as a real win rather than a lucky run; and
  it is a plain LM (9.93 ppl, tied with the transformer), so
  it is a recall specialist, not a general architecture.

### 14.9 Updated ranked shortlist (strongest first)

1. **TRM (13)** — best MQAR (56.7%) and best copy (84.0%) in
   the run, both beating the transformer at ~half its params;
   best non-transformer switch (31.5%). Needs a second seed
   and 6000-step / d=128 confirmation. The obvious next test
   is TRM + a TTT layer — the recall pole plus the LM pole in
   one stack.
2. **TTT + DeltaNet + Attention hybrid (08)** — best LM (3.27
   ppl) and best non-transformer recall before TRM (22.0%
   MQAR). Still the best language modeler in the run.
3. **TTT 3:1 hybrid (07)** — 3.51 ppl, 14.5% MQAR.
4. **TTT hybrid, 2-layer (06)** — 4.16 ppl (3.25 at d=128),
   cheapest good language modeler; dead as a recall fix.
5. **TTT FastWeight, chunk 8** — 4.05 ppl at 92k params.
6. **RLT (12)** — demoted. Copy 72.9%, char-LM 5.74 ppl, but
   killed on its own falsifier (parity).
7. **3:1 hybrid31 (DeltaNet + attention)** — 6.89 ppl (5.96 at
   d=128), 13.0% MQAR. The industry's shipped layout, still
   viable, still not beating a plain transformer on recall.
8. Everything else from phases 1–2: dead ends at this scale.

### 14.10 Updated verdict

For the first time in this run, a model beat the transformer
on exact recall: TRM, 56.7% MQAR and 84.0% copy against 46.7%
and 80.3%, at roughly half the parameters. That breaks the
phase-1/2 pattern in which attention owned recall outright —
but it does not break the transformer: TRM still fails parity
like everything else, still loses the switch probe 31.5% to
48.6%, and is a plain language modeler (9.93 ppl, tied with
the transformer). The honest shape now has three poles instead
of two: TTT hybrids own soft language statistics (3.27 ppl),
TRM owns exact recall (56.7% MQAR), and the transformer is the
only model that adapts to a rule change (48.6% switch) — while
RLT's cross-token feedback, the one mechanism aimed squarely
at the parity wound, turned out to be a copy/LM mechanism, not
an algorithmic one. No single stack tested here owns more than
one pole. The next test that matters, if the run continues, is
whether the poles combine: TRM + TTT in one stack, and TRM
confirmed at a second seed, 6000 steps, and d=128.

### 14.11 Run log honesty note

- Matrix7 ran clean in one foreground pass (~95 min, exit 0,
  "MATRIX7 DONE" in `logs/matrix7.log`); no SIGTERM, no
  restarts, no missing runs. The 15 result files are
  `torch-rlt-{parity,mqar,copy,switch,charlm}.json`,
  `torch-trm-{parity,mqar,copy,switch,charlm}.json`,
  `torch-trm-parity-er1.json`, `torch-trm-parity-er6.json`,
  `torch-trm-switch-er6.json`, `parity-gen-rlt.json`,
  `parity-gen-trm.json`. The eval_r runs wrote separate
  `-er1`/`-er6` files, so no base result was overwritten.
  (The older `torch-rlt-parity-s30.json`, `torch-rlt-mqar-s30.json`,
  `torch-trm-parity-s30.json` and `torch-trm-mqar-s30-er6.json`
  files are the 30-step smoke tests from before phase 3, not
  matrix-7 results.)
- Token usage: 16% at phase-3 start (cap ~82%). The 1B
  additional tokens were not touched.
- Single-seed caveat: every phase-3 number is seed 0, one run
  each. The TRM MQAR/copy wins are the most important numbers
  in the run and the least confirmed — a second seed is the
  first thing to do before claiming a real win.

## 15. Phase 4 results (Sun Nov 15, 2026)

Phase 4 ran two matrices back to back: matrix9 (14 runs — TRM
confirmation at seed 1, 6000 steps and d=128, plus the two TRM
hybrids trm_ttt and trm_attn) and matrix8 (12 runs — omega v1,
PKM, NSA). 26 runs in total, 22 with result files; the 4 NSA runs
all crashed on the same shape bug (see 15.4). Every number below
comes from a `results/torch-*.json` file. All models d=64, seed 0
unless noted. Baselines carried over: transformer MQAR 46.7%
(2000) / 58.2% (6000) / 64.9% (d=128), copy 80.3%, char-LM 9.96
ppl, switch 48.6%.

### 15.1 TRM confirmation — CONFIRMED, and it scales

| Run | Result | Baseline it beats |
|-----|--------|-------------------|
| MQAR 2000, seed 1 | **56.2%** (loss 1.84, 250s, 58k) | seed 0: 56.7% — reproduced |
| Copy 1500, seed 1 | **88.2%** (loss 0.34, 428s, 52k) | seed 0: 84.0% — reproduced, better |
| Switch 2000, seed 1 | **31.1%** (loss 2.17, 249s, 58k) | seed 0: 31.5% — reproduced |
| MQAR 6000 steps | **79.5%** (loss 0.85, 717s) | transformer 6000: 58.2% |
| MQAR 2000, d=128 | **82.4%** (loss 0.70, 501s, 215k) | transformer d=128: 64.9% |
| Copy 1500, d=128 | **97.7%** (loss 0.06, 914s, 203k) | — (no transformer d=128 copy run) |

Source files: `results/torch-trm-mqar-seed1.json`,
`torch-trm-copy-seed1.json`, `torch-trm-switch-seed1.json`,
`torch-trm-mqar-s6000.json`, `torch-trm-mqar-d128.json`,
`torch-trm-copy-d128.json`. z_delta 1.16–1.91 everywhere
(the latent still never converges).

The phase-3 caveat is now discharged: the MQAR win reproduces at
seed 1 (56.2% vs 56.7%) and the copy win reproduces and improves
(88.2% vs 84.0%). More importantly, TRM is the first recurrent
model in the run that *scales*: 6000 steps takes it from 56.7% to
79.5% on MQAR (the transformer gains 46.7% → 58.2% over the same
stretch; every other recurrent model gained ~1 point or went
backwards), and d=128 takes it to 82.4% (transformer: 64.9%).
Copy at d=128 is 97.7% — near ceiling. The recall wall that
stopped DeltaNet, TTT and the hybrids does not stop TRM. It is
now a confirmed result, not a lucky run: TRM beats the transformer
on exact recall at two seeds, two widths, and two training
lengths, at roughly half the parameters at d=64.

### 15.2 TRM hybrids (matrix9)

| Model | MQAR 2000 | Copy 1500 | Char-LM 1500 | Switch 2000 | Params |
|-------|-----------|-----------|--------------|-------------|--------|
| **trm_attn** | **86.5%** | **96.6%** | 7.73 ppl | **42.1%** | ~108k |
| **trm_ttt** | **69.5%** | **91.5%** | **3.86 ppl** | 35.0% | ~100k |
| trm (phase 3) | 56.7% | 84.0% | 9.93 | 31.5% | ~58k |
| transformer | 46.7% | 80.3% | 9.96 | 48.6% | ~108k |
| ttt_delta_hybrid (phase 2) | 22.0% | — | 3.27 | — | 183k |

Source files: `results/torch-trm_ttt-{mqar,copy,charlm,switch}.json`,
`results/torch-trm_attn-{mqar,copy,charlm,switch}.json`.

**trm_attn (candidate 19) — SURVIVED, top of the shortlist.**
MQAR 86.5% and copy 96.6% are the best d=64 scores in the entire
run on both tasks, at the same parameter count as the plain
transformer (~108k). Switch 42.1% beats plain TRM (31.5%) by a
wide margin, so attention on top does add adaptivity — but it
still loses to the transformer (48.6%), so the adaptation pole is
narrowed, not taken. Char-LM 7.73 ppl beats TRM and the
transformer but is far behind the TTT hybrids: a recall stack,
not an LM stack. Single seed (0), so the 86.5% wants a second
seed, same as TRM did.

**trm_ttt (candidate 18) — SURVIVED, first two-pole model by the
file's own bar.** MQAR 69.5% beats plain TRM (56.7%) and char-LM
3.86 beats plain TTT (5.47) in the same model. The feared failure
did not happen: TTT did not blur token identity before TRM —
recall went up 13 points. Copy 91.5% and switch 35.0% also beat
plain TRM. Caveats: it does not beat ttt_delta_hybrid on LM
(3.27 ppl) and trm_attn beats it on recall, so it owns two poles
only against the two named baselines, not outright. Single seed.

The phase-2/3 shape — "no stack owns more than one pole" — is
now broken in both directions: trm_ttt owns recall + LM (against
the named baselines), and trm_attn owns recall + most of
adaptation. The three-pole picture from phase 3 has collapsed
into TRM stacks: recursion plus attention is the best recall
architecture here, recursion plus TTT is the best combined
recall/LM architecture here, and the transformer now holds only
the switch pole outright (48.6% vs 42.1%).

### 15.3 Omega v1 and PKM (matrix8) — both killed

| Model | MQAR 2000 | Copy 1500 | Char-LM 1500 | Switch 2000 |
|-------|-----------|-----------|--------------|-------------|
| omega v1 | 7.5% | 12.6% | 8.88 ppl | 5.5% |
| pkm | 46.3% | 77.7% | 10.19 ppl | 24.4% |
| transformer | 46.7% | 80.3% | 9.96 | 48.6% |
| plain TTT | 14.2% | — | 5.47 | 8.2% |

**Omega v1 (candidate 14) — KILLED.** MQAR 7.5% is worse than
plain TTT (14.2%), so the windowed update buys nothing on recall;
char-LM 8.88 does not match TTT's 5.47; copy 12.6% and switch 5.5%
are near chance. Stable (no NaNs) but weak everywhere, and slow
(char-LM 1967s, ~4x plain TTT). The v2/v3 ladder (feature maps,
Muon-lite) was not built — v1 is too far behind plain TTT to
justify it. Source files:
`results/torch-omega-{mqar,copy,charlm,switch}.json`.

**PKM (candidate 16) — KILLED for recall and LM, mechanism
healthy.** MQAR 46.3% does not beat the transformer (46.7%) at
~2x the params (212k vs 108k); char-LM 10.19 is worse than 9.96;
copy 77.7% and switch 24.4% are both below the transformer. But
the diagnostics clear it of the collapse failure: slot usage
17.5–30.4% and top-1 share 19.9–27.7% on every task, so the table
is used and no slot dominates. It fails for the reason the
candidate file predicted: in-context associations live in the
current sequence, not in trained weights, so a static lookup
cannot help MQAR. Narrow kill — dead for in-context recall at
toy scale, not disproven for the factual-QA tasks the paper
tests, which no task here measures. Source files:
`results/torch-pkm-{mqar,copy,charlm,switch}.json` (slot_usage /
top1_share logged in each).

### 15.4 NSA — no results, blocked on a bug

All four NSA runs crashed on the first forward pass with the
same error (`logs/matrix8.log`):

```
models.py, line 293: pos = sel * blk + torch.arange(blk, ...)
RuntimeError: The size of tensor a (2) must match the size of
tensor b (8) at non-singleton dimension 3
```

The top-2 block selection (`sel`, last dim 2) cannot broadcast
against the 8 in-block offsets — the expression needs the block
indices expanded over the 8 positions in each block before
adding offsets. No `results/torch-nsa-*.json` files exist, so NSA
is UNTESTED, not killed. Correction to the record: the phase-4
brief said all five models were "smoke-tested, 30 steps each, no
crashes", but no `torch-nsa-*-s30.json` file exists in `results/`
(only omega and pkm s30 files do) — NSA was evidently never
smoke-tested, and the bug would have shown up immediately if it
had been. A small fix to line 293 plus a real 30-step smoke test
is all that stands between NSA and a test; it was not done here
because phase 4 was run/record only.

### 15.5 Verdicts per phase-4 candidate

- **TRM (13) — CONFIRMED.** Seed-1 MQAR 56.2% / copy 88.2% /
  switch 31.1% reproduce seed 0; 6000 steps 79.5% MQAR;
  d=128 82.4% MQAR / 97.7% copy. The phase-3 caveat is
  discharged. TRM is a real recall architecture at this scale,
  and the only recurrent model here that scales with training
  and width.
- **TRM + Attention (19) — SURVIVED, new top of the shortlist.**
  MQAR 86.5%, copy 96.6%, switch 42.1% — best d=64 recall in
  the run, best non-transformer switch by far. Still loses
  switch to the transformer (48.6%) and is a mediocre LM
  (7.73 ppl). Single seed.
- **TRM + TTT (18) — SURVIVED.** First stack to meet the
  two-pole bar: MQAR 69.5% beats TRM, char-LM 3.86 beats TTT.
  Behind trm_attn on recall and behind ttt_delta_hybrid on LM.
  Single seed.
- **Omega v1 (14) — KILLED.** Worse than plain TTT on MQAR
  (7.5% vs 14.2%) and char-LM (8.88 vs 5.47); near chance on
  copy and switch. Stable but weak and slow.
- **PKM (16) — KILLED for recall/LM.** Ties the transformer on
  MQAR (46.3% vs 46.7%) at 2x params, worse on char-LM (10.19
  vs 9.96). Mechanism healthy (slots used, no collapse) — it
  just cannot store in-context associations.
- **NSA (17) — UNTESTED.** All four runs crashed on a shape
  bug in the selection branch (models.py:293). No verdict
  possible until fixed and re-run.

### 15.6 Updated ranked shortlist (strongest first)

1. **TRM + Attention (19)** — 86.5% MQAR, 96.6% copy, 42.1%
   switch, ~108k params. Best recall stack in the run; needs a
   second seed.
2. **TRM + TTT (18)** — 69.5% MQAR, 91.5% copy, 3.86 ppl,
   35.0% switch, ~100k params. First two-pole stack.
3. **TRM (13)** — confirmed: 56.2–56.7% MQAR at two seeds,
   79.5% at 6000 steps, 82.4% at d=128, 97.7% copy at d=128.
   The recall mechanism everything above is built on.
4. **TTT + DeltaNet + Attention hybrid (08)** — still the best
   language modeler (3.27 ppl), 22.0% MQAR.
5. **TTT 3:1 hybrid (07)** — 3.51 ppl, 14.5% MQAR.
6. **TTT hybrid, 2-layer (06)** — 4.16 ppl (3.25 at d=128).
7. **TTT FastWeight, chunk 8** — 4.05 ppl at 92k params.
8. **RLT (12)** — demoted. Copy 72.9%, char-LM 5.74 ppl,
   killed on parity.
9. **PKM (16)** — killed, but mechanism healthy; the one
   phase-4 kill that teaches something (static memory cannot
   do in-context recall).
10. **3:1 hybrid31** — 6.89 ppl, 13.0% MQAR.
11. **Omega v1 (14)** — killed, worse than plain TTT everywhere.
12. **NSA (17)** — untested, blocked on a bug.
13. Everything else from phases 1–2: dead ends at this scale.

### 15.7 Updated verdict

Phase 4 is the first phase in which the run found something
better than the transformer on its own terms and kept it. TRM's
win is confirmed (two seeds, two widths, two training lengths),
and the TRM stacks go further: trm_attn beats the transformer
on MQAR by 40 points (86.5% vs 46.7%) and on copy by 16 points
(96.6% vs 80.3%) at the same parameter count, and trm_ttt is the
first stack to own two poles at once. The transformer now holds
only one pole outright — adaptation on the switch probe, 48.6%
vs trm_attn's 42.1% — and even there the gap has closed from 17
points (vs plain TRM) to 6.5. The honest shape of the result has
changed: it is no longer "attention owns recall, recurrence owns
LM". Recursion owns recall, and attention on top of recursion
owns it better than attention alone. What nothing here owns is
all three poles at once, and parity is still unlearned by
everything. The obvious next stack, if the run continues, is all
three mechanisms in one model (TTT + TRM + attention) — and NSA
still needs its one-line fix and a real test before it can be
judged at all.

### 15.8 Run log honesty note

- Matrix9 was interrupted twice by runtime restarts: first
  during trm mqar 6000 (seed-1 MQAR 56.2% and copy 88.2% had
  already finished and were kept), then the resume script ran
  clean to "MATRIX9 RESUME DONE" (exit 0). No run was repeated:
  the resume re-ran only the 12 missing runs. All 14 matrix9
  runs finished; nothing is missing.
- Matrix8 was interrupted once by a runtime restart during the
  first run (omega mqar) and re-run in full from the start.
  Omega (4 runs) and PKM (4 runs) completed; NSA crashed on all
  4 tasks with the same RuntimeError (models.py:293) and
  produced no result files. The script still exited 0 and
  printed "MATRIX8 DONE" because the script has no `set -e`.
- The phase-4 brief's claim that all five models were
  smoke-tested with no crashes was wrong for NSA: no
  `torch-nsa-*-s30.json` file exists in `results/`. Only omega
  and pkm have s30 files.
- Token usage: 17% at phase-4 start and at phase-4 end (cap
  ~82%). The 1B additional tokens were not touched.

## 16. Phase 5 results (Sun Nov 15, 2026)

Phase 5 tested one candidate only: CRAM energy descent
(candidate 20, Hoover et al., arXiv:2611.17309, Nov 12 2026) —
a learned Hopfield-style pairwise energy descended by
coordinate descent, instead of a looped network. The probe was
parity N=16, the task nobody in the whole run has learned.
Matrix 10 (`logs/matrix10.log`, ~10 min total), 5 runs, all
finished. Every number below comes from a
`results/cram-parity-*.json` file.

### 16.1 CRAM on parity (N=16, 500 steps, batch 512, chance 50%)

| Model | Seed | Accuracy | Train time | Params | Nonzero params |
|-------|------|----------|-----------|--------|----------------|
| plain | 0 | 47.3% | 2.2s | 1,190 | 0 |
| plain | 1 | 49.4% | 2.9s | 1,190 | 0 |
| latent H=16 | 0 | 47.3% | 101.3s | 4,422 | 252 |
| latent H=16 | 1 | 49.4% | 105.8s | 4,422 | 240 |
| latent H=32 | 0 | 47.3% | 383.2s | 9,702 | 628 |

### 16.2 Verdict: CRAM — KILLED, both versions, on its own falsifier

- Plain CRAM scored ~chance (47.3% / 49.4%) exactly as the
  candidate file's theory predicted before running: the
  parity cell's field is a linear threshold function of the
  inputs, and parity is not linearly separable. That confirms
  the theory, not a bug. Plain CRAM is dead for parity by
  construction, correctly. It also ended with ZERO nonzero
  weights — the L1 soft-threshold zeroed every parameter over
  500 steps, so its field was identically 0 and it predicted
  the constant class.
- Latent CRAM did NOT learn parity either: 47.3% / 49.4% /
  47.3%, chance at both hidden sizes and both seeds, nowhere
  near the >70% bar in its falsifier. The telling detail is
  that its accuracy is identical to plain CRAM to seven
  decimal places on the same seed (47.3% seed 0, 49.4%
  seed 1): the latent models predict the same constant class
  as the all-zero plain model, despite having 240–628 nonzero
  weights. The hidden cells never organised into a threshold
  circuit that computes XOR, and coordinate descent lands in
  the same trivial minimum. The latent escape does not work
  in practice at this scale with hard-EM training.
- Speed/params: plain CRAM trained in ~2–3 seconds (the only
  sense in which the paper's efficiency claim shows up here),
  but latent H=32 took 383s and bought nothing. The paper's
  "1,000x faster" claim is not reproduced on this task,
  because there is no accuracy to be fast at.

Parity remains unlearned by every model in the whole run —
transformer, DeltaNet, TTT, RLT, TRM, and now both CRAMs.
CRAM is the sharpest confirmation yet that the parity wall is
about the task, not the paradigm: energy descent fails it
exactly like looping does. Nothing in phase 5 changes the
shortlist except adding one more dead end at the bottom.

### 16.3 Updated ranked shortlist (strongest first)

1. **TRM + Attention (19)** — 86.5% MQAR, 96.6% copy, 42.1%
   switch, ~108k params. Best recall stack in the run; needs
   a second seed.
2. **TRM + TTT (18)** — 69.5% MQAR, 91.5% copy, 3.86 ppl,
   35.0% switch, ~100k params. First two-pole stack.
3. **TRM (13)** — confirmed: 56.2–56.7% MQAR at two seeds,
   79.5% at 6000 steps, 82.4% at d=128, 97.7% copy at d=128.
4. **TTT + DeltaNet + Attention hybrid (08)** — still the best
   language modeler (3.27 ppl), 22.0% MQAR.
5. **TTT 3:1 hybrid (07)** — 3.51 ppl, 14.5% MQAR.
6. **TTT hybrid, 2-layer (06)** — 4.16 ppl (3.25 at d=128).
7. **TTT FastWeight, chunk 8** — 4.05 ppl at 92k params.
8. **RLT (12)** — demoted. Copy 72.9%, char-LM 5.74 ppl,
   killed on parity.
9. **PKM (16)** — killed, but mechanism healthy.
10. **3:1 hybrid31** — 6.89 ppl, 13.0% MQAR.
11. **Omega v1 (14)** — killed, worse than plain TTT everywhere.
12. **NSA (17)** — untested, blocked on a bug.
13. **CRAM (20)** — killed on parity, both versions, chance at
    every setting. New dead end.
14. Everything else from phases 1–2: dead ends at this scale.

### 16.4 Updated verdict

Phase 5 changes nothing above the line and confirms one thing
below it: the parity wall survived a genuinely different
paradigm. CRAM is not a looped network, not a sequence model,
not attention or recurrence — it is an energy function plus
descent — and it fails parity in exactly the same way, at
exactly the same numbers, as everything else. The run's
positive results (TRM stacks owning recall, TTT hybrids owning
LM) all sit on tasks where the answer is in the context; the
one task where the answer has to be *computed* from the
context still beats every mechanism tried. The next test that
matters, if the run continues, is still the one phase 4 left
open: all three mechanisms in one stack (TTT + TRM +
attention), and NSA's one-line fix and first real test.

### 16.5 Run log honesty note

- The first matrix-10 attempt crashed all 5 runs at step 0
  with the same einsum error: `fields` and `energy` reused
  the subscript `b` for both the batch dimension (512) and
  the value dimension (2). Fixed with distinct subscripts
  (`"ijac,njc->nia"` and `"nia,ijac,njc->n"` in
  `prototypes/cram/parity_cram.py`), verified with a 5-step
  smoke test on both variants, then matrix 10 was re-run in
  full in the foreground and finished clean
  ("MATRIX10 DONE", exit 0, ~10 min). No run was partial:
  all 5 crashed runs had written nothing, so the re-run
  covered all 5.
- A second bug was fixed in the same pass: latent H=16 seed 0
  and latent H=32 seed 0 would both have written
  `cram-parity-latent-n16-seed0.json`, so the hidden size is
  now in the filename (`...-h<H>-seed<N>.json`). The 5 result
  files are `cram-parity-plain-n16-h0-seed{0,1}.json`,
  `cram-parity-latent-n16-h16-seed{0,1}.json`,
  `cram-parity-latent-n16-h32-seed0.json`.
- Token usage: 18% at phase-5 start (cap ~82%). The 1B
  additional tokens were not touched.

## 17. Phase 6 results (Sun Nov 15, 2026)

Phase 6 ran matrix 11 (`logs/matrix11.log`, ~2h15m wall clock
including two runtime-restart resumes): the three-pole stack
ttt_trm_attn (candidate 21), NSA's first real test after its two
phase-6 bug fixes (candidate 17), and seed-1 confirmations of
the two phase-4 wins (trm_attn on MQAR/copy/switch, trm_ttt on
MQAR). 12 runs, all finished, nothing diverged, nothing crashed.
Every number below comes from a `results/torch-*.json` file. All
models d=64, seed 0 unless noted. Baselines carried over:
transformer MQAR 46.7%, copy 80.3%, char-LM 9.96 ppl, switch
48.6%; trm_attn seed 0 MQAR 86.5% / copy 96.6% / switch 42.1% /
char-LM 7.73 ppl; trm_ttt seed 0 MQAR 69.5% / char-LM 3.86 ppl.

### 17.1 The three-pole stack: ttt_trm_attn (candidate 21)

| Task | ttt_trm_attn | trm_attn | trm_ttt | Transformer |
|------|-------------|----------|---------|-------------|
| MQAR 2000 | 84.2% (loss 0.65, 440s, 150k) | **86.5%** | 69.5% | 46.7% |
| Copy 1500 | **99.0%** (loss 0.03, 692s, 144k) | 96.6% | 91.5% | 80.3% |
| Char-LM 1500 | 3.91 ppl (59.2% acc, 1413s, 150k) | 7.73 | **3.86** | 9.96 |
| Switch 2000 | 40.2% (loss 1.59, 448s, 150k) | **42.1%** | 35.0% | 48.6% |

Source files: `results/torch-ttt_trm_attn-{mqar,copy,charlm,
switch}.json`. z_delta 0.74–1.11 (latent still never converges).

**Verdict: KILLED on all three of its own falsifiers — narrowly,
on every one.** MQAR 84.2% does not beat trm_attn (86.5%), so the
TTT layer adds nothing on top of the best recall stack. Char-LM
3.91 does not beat trm_ttt (3.86), so the attention layer hurts
the LM pole slightly. Switch 40.2% does not beat trm_attn
(42.1%), so the third layer adds no adaptivity either. The
headline bar — own all three poles in one model — fails: it owns
none of the three outright. The poles interfere rather than add:
adding TTT to trm_attn cost 2.3 points of MQAR and 1.9 points of
switch; adding attention to trm_ttt cost 0.05 ppl of LM. The one
genuine record is copy: 99.0% is the best copy score in the
entire run (trm_attn 96.6%, TRM at d=128 97.7%), at ~150k params
— 1.4x trm_attn, so part of that is size, say so honestly. It
is a recall stack that is slightly worse than its two-pole
parent on every task except copy. Single seed (0).

### 17.2 NSA, first real test (candidate 17)

| Task | NSA | Transformer | Notes |
|------|-----|-------------|-------|
| MQAR 2000 | 23.6% (loss 2.82, 459s, 124k) | **46.7%** | selection gate ~0.51 |
| Copy 1500 | **97.3%** (loss 0.08, 732s, 118k) | 80.3% | selection gate ~0.64 |
| Char-LM 1500 | 8.01 ppl (39.1% acc, 1742s, 124k) | 9.96 | window gate ~0.78 |
| Switch 2000 | 14.8% (loss 3.01, 459s, 124k) | **48.6%** | selection gate ~0.48 |

Source files: `results/torch-nsa-{mqar,copy,charlm,switch}.json`.
Gate triples are [compression, selection, window] per head
(confirmed in models.py: `g[...,0]*out_c + g[...,1]*out_s +
g[...,2]*out_w`). Per-head-mean gates: MQAR [0.32, 0.51, 0.17],
copy [0.23, 0.64, 0.14], char-LM [0.17, 0.05, 0.78], switch
[0.23, 0.48, 0.29].

**Verdict: KILLED on its MQAR falsifier, with a split result
that is worth stating plainly.** MQAR 23.6% does not beat the
transformer (46.7%) — the selection branch is not retrieving
better than dense attention at this scale, so per the file's
own bar, sparsity without a recall gain is just overhead here.
But the other two falsifier clauses do NOT fire: the window
branch does not dominate everywhere (it dominates only on
char-LM, where selection is nearly off at 0.05 and the model is
effectively sliding-window attention), and char-LM 8.01 beats
the transformer (9.96) rather than being worse by a point. And
copy 97.3% is the second-best copy score in the run, behind
only ttt_trm_attn's 99.0% — NSA beats trm_attn's 96.6% on copy
at similar params. The honest shape: NSA is a good copy
mechanism and a mediocre everything else. Its selection branch
does the work on recall tasks (gates 0.48–0.64) and is switched
off on LM (0.05), where the window carries it — the model uses
whichever branch fits the task, and none of them beats dense
attention on MQAR. Record correction, stated here and in the
candidate file: the phase-4 "untested" status is now resolved.
NSA was tested for real in phase 6 after two bugs were fixed
(block-index broadcasting, and softmax over all -inf for early
queries now -1e9 with zeroed rows); real 30-step smoke tests
exist (`torch-nsa-{mqar,charlm}-s30.json`, finite loss, gates
~uniform). The phase-4 brief's claim that it had been
smoke-tested was wrong; that is corrected, not repeated.

### 17.3 Confirmations of the phase-4 wins

| Run | Seed 1 | Seed 0 | Verdict |
|-----|--------|--------|---------|
| trm_attn MQAR 2000 | **85.3%** (loss 0.59, 323s, 108k) | 86.5% | CONFIRMED |
| trm_attn copy 1500 | **98.0%** (loss 0.05, 544s, 102k) | 96.6% | CONFIRMED, better |
| trm_attn switch 2000 | **82.4%** (loss 0.82, 331s, 108k) | 42.1% | NOT confirmed — see below |
| trm_ttt MQAR 2000 | **72.1%** (loss 1.10, 339s, 100k) | 69.5% | CONFIRMED, better |

Source files: `results/torch-trm_attn-{mqar,copy,switch}-seed1.
json`, `results/torch-trm_ttt-mqar-seed1.json`. z_delta 0.99–1.77.

**trm_attn MQAR and copy are confirmed.** 85.3% vs 86.5% on
MQAR and 98.0% vs 96.6% on copy reproduce the phase-4 wins at a
second seed. trm_attn is now a confirmed result, not a lucky
run: the best recall stack in the run at two seeds.

**trm_ttt MQAR is confirmed.** 72.1% vs 69.5% reproduces the
recall half of its two-pole bar at a second seed (and improves
it). The char-LM half (3.86 ppl) was not re-run at seed 1 in
this matrix, so it stays single-seed.

**trm_attn switch is NOT confirmed — it is bimodal, and that is
the most important thing phase 6 found.** Seed 1 scored 82.4%
(loss 0.82); seed 0 scored 42.1% (loss 1.45). Same model, same
hyperparameters, same training length — and a 40-point gap. This
is not a data difference: train.py seeds training batches
`1000 + step` and eval batches `90000 + i`, independent of
`--seed`; only `torch.manual_seed(seed)` changes, i.e. only the
initialisation. So the switch probe is high-variance for
trm_attn: one init learns the rule change, the other does not.
That cuts both ways and must be said both ways. It means the
transformer's switch pole (48.6%, seed 0 only) is no longer
secure — trm_attn beats it by 34 points at one seed. It also
means trm_attn cannot be said to own switch — it loses by 6.5
points at the other seed. The honest statement is that switch
is unsettled: no model owns it at two seeds, and the probe
itself may be measuring whether an init lands in the right basin
rather than whether the architecture adapts. A third seed would
settle which side of 48.6% trm_attn usually lands on; it was
not run here.

### 17.4 Verdicts per phase-6 candidate

- **TTT + TRM + Attention (21) — KILLED on its own falsifiers.**
  Fails all three bars narrowly (MQAR 84.2% vs 86.5%, char-LM
  3.91 vs 3.86, switch 40.2% vs 42.1%). The three poles do not
  compose additively at this scale. Demoted, but keep the copy
  record: 99.0%, best in the run.
- **NSA (17) — KILLED on MQAR, tested for real at last.**
  23.6% MQAR vs transformer 46.7%. Copy 97.3% and char-LM 8.01
  are real, but they do not rescue the falsifier. The
  branch-gate diagnostics are healthy (selection leads on
  recall tasks, window on LM), so the mechanism works as
  designed — it just does not beat dense attention where it
  was supposed to.
- **TRM + Attention (19) — CONFIRMED.** MQAR 85.3% / copy
  98.0% at seed 1 reproduce seed 0. Switch 82.4% at seed 1
  vs 42.1% at seed 0 is unresolved variance, not a
  confirmation and not a refutation — the switch claim stays
  open.
- **TRM + TTT (18) — CONFIRMED on MQAR.** 72.1% at seed 1 vs
  69.5% at seed 0. The two-pole stack stands; its char-LM half
  is still single-seed.

### 17.5 Updated ranked shortlist (strongest first)

1. **TRM + Attention (19)** — CONFIRMED: 85.3–86.5% MQAR,
   96.6–98.0% copy at two seeds; switch 42.1% / 82.4%
   (unresolved variance). Best recall stack in the run.
2. **TRM + TTT (18)** — CONFIRMED on MQAR: 69.5% / 72.1% at
   two seeds; char-LM 3.86 ppl (single seed). First two-pole
   stack.
3. **TRM (13)** — confirmed: 56.2–56.7% MQAR at two seeds,
   79.5% at 6000 steps, 82.4% at d=128, 97.7% copy at d=128.
4. **TTT + DeltaNet + Attention hybrid (08)** — still the best
   language modeler (3.27 ppl), 22.0% MQAR.
5. **TTT + TRM + Attention (21)** — KILLED on its falsifiers,
   but best copy in the run (99.0%). Demoted below its
   two-pole parents.
6. **TTT 3:1 hybrid (07)** — 3.51 ppl, 14.5% MQAR.
7. **TTT hybrid, 2-layer (06)** — 4.16 ppl (3.25 at d=128).
8. **TTT FastWeight, chunk 8** — 4.05 ppl at 92k params.
9. **RLT (12)** — demoted. Copy 72.9%, char-LM 5.74 ppl,
   killed on parity.
10. **PKM (16)** — killed, but mechanism healthy.
11. **NSA (17)** — killed on MQAR (23.6%); copy 97.3% and
    char-LM 8.01 ppl are its real results, and its gates
    behave as designed.
12. **3:1 hybrid31** — 6.89 ppl, 13.0% MQAR.
13. **Omega v1 (14)** — killed, worse than plain TTT everywhere.
14. **CRAM (20)** — killed on parity, both versions.
15. Everything else from phases 1–2: dead ends at this scale.

### 17.6 Updated verdict

Phase 6 closes the arc the run has been following since phase
3, and the ending is not the one the arc promised. The
three-pole stack — the natural endpoint, one layer per pole —
does not own all three poles; it owns none of them outright,
and is slightly worse than its two-pole parents on every task
except copy. Stacking mechanisms stopped composing: two-pole
stacks improved on their parts, three-pole stacking interfered.
The transformer now holds no pole outright at two seeds
either — but neither does anything else on switch, where the
only settled fact is variance. What is settled: TRM stacks own
recall (confirmed at two seeds, 85–87% MQAR against the
transformer's 47%), TTT hybrids own language modelling (3.27
ppl against the transformer's 9.96), and NSA is a strong copy
mechanism that cannot do MQAR. Parity is still unlearned by
everything, and was not re-tested here. The run's positive
finding, stated as plainly as possible: recursion plus
attention is the best recall architecture at this scale, and
adding a third mechanism on top makes it slightly worse, not
better. The next test that matters, if the run continues, is
the one phase 6 opened rather than closed: a third seed on the
switch probe, to find out whether trm_attn usually beats the
transformer there or usually loses — and the phase-7 candidates
(ARMT, MemReasoner, HRM, ATLAS v2, GDN-2, Log-Linear GDN)
already written in candidates/22–27, which are the next
mechanisms to try against the same probes.

### 17.7 Run log honesty note

- Matrix 11 was killed twice by runtime restarts: first during
  ttt_trm_attn copy (after MQAR 84.2% had finished), then
  during the last run, trm_ttt MQAR seed 1. Each time the
  remainder was resumed with a resume script
  (`run_matrix11_resume.sh`, then a single re-run of the last
  run) that re-ran only the missing runs. No run was repeated:
  the resume list was checked against existing
  `results/*.json` files first. All 12 runs finished; nothing
  is missing. "MATRIX11 DONE" was never printed as one line
  because of the restarts — the resume printed "MATRIX11
  RESUME DONE" and the final re-run printed its own done
  line; the 12 result files are the real record.
- Matrix 10 (phase 5, CRAM) finished first ("MATRIX10 DONE"
  in `logs/matrix10.log`) and no training process was running
  when matrix 11 started — verified with ps before launching.
  No two trainings overlapped at any point in phase 6.
- The switch seed-1 anomaly (82.4% vs 42.1%) was checked
  against the code before writing it up: train.py seeds
  training batches `1000 + step` and eval batches `90000 + i`
  regardless of `--seed`, so the two runs saw identical data
  and differ only in initialisation. It is reported as
  variance, not as a win.
- Token usage: 19% at phase-6 start, 22% at phase-6 end (cap
  ~82%). The 1B additional tokens were not touched.
