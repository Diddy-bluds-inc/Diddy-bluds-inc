# Candidate 46 — Relational Memory Core (slots that talk to each other)

## Name
Relational Memory Core (a fixed matrix of memory slots updated every step by
multi-head self-attention *between the slots themselves* — the chaining bet,
after ARMT's high-variance chaining win and MemReasoner's order-blind kill)

## Core mechanism (in plain words)
Every memory in this run so far is written independently: the stack pushes one
item (36/39), the delta rule writes one outer product (DeltaNet/GDN), the TTT
state takes one gradient step, the slots in MemReasoner (23) get their temporal
order from a BiGRU and are read iteratively — but no two stored items ever
interact with each other while being stored. That is exactly what chaining
needs and does not have: a 2-hop fact (a→b, b→c) is a *relation between two
stored items*, and a memory that writes them independently can only chain them
if some later read happens to combine them.

The Relational Memory Core (Santoro et al., arXiv:1806.01822) is the one
established mechanism built for that gap: a fixed set of memory slots (here
N=8 slots × d=64) that, at every step, attend to each other *and* to the
current input via multi-head dot-product attention, then update through a
gated (LSTM-style) write of the whole matrix. The slots are not a filing
cabinet — they are a small society that renegotiates what it holds at every
step, so a slot holding a→b can bind to a slot holding b→c while both are
being written, and the composition is in the memory before any query arrives.
The paper's abstract claims this solves a toy relational-reasoning problem
that LSTMs struggle with, and applies the core to partially observed RL,
program evaluation and language modelling.

The build is one causal attention layer (input encoding, as in the flat
transformer) plus one RMC layer as the memory. At each position t the RMC
takes the trunk hidden state h_t and the previous slot matrix M_{t−1}, runs
multi-head self-attention over the N slots plus the input, applies a row-wise
MLP, and writes the result back through per-slot input/forget gates
(M_t = f ⊙ M_{t−1} + i ⊙ candidate). The layer output at t is
h_t + mean_slots(M_t) — the trunk signal is preserved and the memory adds to
it, so a dead memory degrades to the transformer rather than to nothing.

This differs from MemReasoner (23) in the place that matters: MemReasoner's
slots are ordered by a BiGRU and combined at *read* time, and its 2-hop run
showed the order story was wrong (shuffled eval identical, 16.2%). RMC puts
the interaction at *write* time, between slots, every step. It differs from
TRM (13) in that TRM recurses on one latent vector while RMC recurses on a
matrix of slots that relate. It differs from the DNC (15) in having no
addressing, no linkage and no allocation — just interaction.

## Why it could beat a transformer
- It is the only unbuilt candidate whose home turf is the run's second open
  hole: chaining. ARMT (22) is the only chaining result in the run (2-hop
  64.3% / 44.7% / 45.6% across three seeds — real, but high-variance, and
  killed on retrieval at 8.3% MQAR-16), and its own write-up guesses the
  mechanism is two hops across two layers. RMC is a different, older, and
  more direct mechanism for the same job: if slot interaction is what chaining
  needs, it should chain *and* retrieve in one model, where ARMT chains
  without retrieving.
- The slot matrix is a natural fit for MQAR too: 8 slots for 8 pairs is one
  pair per slot, and slot-slot attention gives the model a way to keep pairs
  distinct (each slot can specialise) instead of compressing them into one
  32×32 state the way the delta-rule family must. That is a different answer
  to the fixed-state capacity wall than 45's exact retrieval — and the two
  candidates are complementary bets, not the same bet twice.
- The diagnostics are decisive either way: mean slot-attention entropy says
  whether slots actually interact, and the no-interaction ablation says
  whether the interaction mattered. A kill here would be informative — it
  would say slot interaction does not buy chaining at this scale, which
  bounds ARMT's win to its own two-layer mechanism.

## What it would fail at
- Slot collapse: all 8 slots could converge to the same content (the same
  failure shape as 35's key collapse and 39's late key spread 0.0), in which
  case the matrix is one slot with extra parameters and MQAR is flat. The
  slot-diversity diagnostic (mean pairwise cosine between slots) is the guard.
- The interaction could be pure mixing: attention between slots can blend
  them into mush instead of relating them, destroying the compartmentalisation
  that makes slots useful at all. If slot diversity falls while MQAR stays
  flat, that is the failure mode, and the verdict must name it.
- Gated-write starvation: the per-slot gates could learn to keep the old
  matrix and ignore the input (forget ≈ 1, input ≈ 0), freezing the memory
  after the first few positions. The mean gate values in the JSON separate
  this from a healthy memory.
- Cost: attention over N+1 = 9 rows per step, sequential over T, with a
  row-wise MLP — the most expensive candidate in this batch after ATLAS v2.
  The smoke test must project the char-LM time or char-LM drops from the
  chain (same cost gate as 25).

## What would falsify it (a test that could kill it)
- Joint headline (mandatory): MQAR 2000 > flat transformer 46.7% AND 2-hop
  MQAR > transformer 9.4% and clear 40% (the phase-7 chaining bar, same shape
  ARMT and MemReasoner were judged on). Both must hold in the SAME model. If
  MQAR passes but 2-hop fails, it is a retrieval model, not a relational one
  — weakened pass at best. If 2-hop passes but MQAR fails, it is ARMT again
  (chains without retrieving) — killed as a general recall candidate. If both
  fail, kill it.
- Slot-interaction ablation (mandatory): the same build with slot-slot
  attention disabled — each slot attends only to itself and the input, so
  slots update independently (a gated slot memory with no relational step).
  If the ablated model matches the full model on 2-hop, the interaction did
  nothing and the relational claim is dead even if the headline passes. If the
  ablated model keeps MQAR but loses 2-hop, the interaction is exactly what
  chaining needed — the strongest possible confirmation.
- Slot diagnostics (mandatory, report them): mean slot-attention entropy
  (slots attending to each other vs to themselves), mean pairwise cosine
  between slots (diversity — collapse to ~1.0 kills the slot claim), mean
  input/forget gate values. A headline pass with collapsed slots is a
  different result from a pass with diverse, interacting slots.
- Shuffled-order eval (mandatory, report it): 2-hop MQAR with the fact order
  shuffled, as built for ARMT/MemReasoner. If accuracy does not drop under
  shuffling, the model is not using order/relations even if the number is
  good — the MemReasoner lesson, applied here in advance.
- Copy / parity / switch / charlm (secondary, standard chain if the headline
  passes): copy 1500, rcopy 1500, parity 1000, switch 2000, charlm 1500.
  Do not kill on rcopy or parity — report them (rcopy is the run's
  program-evaluation analogue; the paper applies RMC to program evaluation,
  so a strong rcopy would corroborate the mechanism, a weak one would bound
  it). Char-LM runs only if the smoke test projects it under ~90 minutes.

## Prototype plan
- New layer, small: `RMCLayer` in `prototypes/torch_lab/models.py`, plus a
  `build_model("rmc")` entry returning `SequenceModel(vocab, d, [attn(),
  rmc()], "rmc")` — one causal attention layer, one RMC layer. New training
  file `train_rmc.py` reusing `tasks.py` and `train.py`'s `masked_ce` /
  `masked_acc` (same LR/optimizer as the baselines so the comparison is clean):
  - Memory: M, N=8 slots × d=64, learned initialisation (small random).
    Per step t, input is the trunk hidden state h_t at that position.
  - Interaction: multi-head dot-product attention (2 heads) over the N+1 rows
    [M_{t−1}; h_t], Q/K/V from shared row-wise projections — the paper's
    construction (queries, keys and values compiled into matrices, softmax
    over rows). Row-wise MLP (d → 4d → d, GELU) on the attention output.
  - Gated write: per-slot input gate i and forget gate f (sigmoid on the
    MLP output, row-wise), M_t = f ⊙ M_{t−1} + i ⊙ candidate, where the
    candidate is the MLP output for the slot rows. The input row's output is
    discarded after attention (it served as context, not as a slot).
  - Read: layer output at t is h_t + mean_slots(M_t); the trunk signal is
    preserved, so a dead memory degrades to the transformer.
  - No-interaction ablation: a flag on the layer that masks slot-slot
    attention (each slot attends only to itself and the input row).
- Tasks, steps, LR: MQAR 2000 + 2-hop MQAR (with the shuffled-order eval
  variant) first, then the pair sweep (4/8/16/32/64) if MQAR passes; AdamW,
  lr 2e-3 (same as the flat transformer baseline). If the headline passes:
  copy 1500, rcopy 1500, parity 1000, switch 2000, charlm 1500 (char-LM only
  if the smoke test projects it under ~90 min).
- Smoke test: MQAR 200 steps. Criteria: finite loss, above chance (1.6% at
  8 pairs), slot diversity (mean pairwise cosine < 0.9), mean input gate
  > 0.05 (the memory is actually being written). If the gates are ~0 in the
  smoke test, the write is dead and the prototype needs a gate-bias nudge
  (initialise the input-gate bias open, report it).
- Diagnostics: log slot-attention entropy, slot pairwise cosine, mean gate
  values, the no-interaction ablation numbers, and the shuffled-order 2-hop
  numbers in the result JSON.
- Cost control: ~100k params expected (trunk + slot projections + row-wise
  MLP); the per-step cost is attention over 9 rows × T steps, sequential —
  the smoke test's char-LM projection is the gate. Local CPU throughout; no
  Kaggle needed.

## Sources
- Santoro et al., "Relational recurrent neural networks" (Relational Memory
  Core), arXiv:1806.01822, submitted 5 Jun 2018, NeurIPS 2018, abstract read.
  A fixed set of memory slots with multi-head dot-product attention allowing
  memories to interact; applied to partially observed RL, program evaluation
  and language modelling. The paper's abstract claims it solves a toy
  relational-reasoning problem that current models struggle with. (No
  benchmark numbers are quoted here — the abstract gives none, and numbers
  from secondary summaries are not cited.)
- Candidate 22 (ARMT): KILLED on retrieval (MQAR-16 8.3%) but the run's only
  chaining result — 2-hop MQAR 64.3% / 44.7% / 45.6% across three seeds,
  order-sensitive (shuffled 34.3% / 23.9%). The chaining bar 46 inherits.
- Candidate 23 (MemReasoner): KILLED — 2-hop 16.2%, shuffled identical
  16.2%, so the temporal-order story was wrong; char-LM 3.61 ppl is
  second-best in the run. The shuffled-order eval borrowed here is 23's.
- Candidate 39 (Content-Addressed Stack Memory): MQAR 80.7%, rcopy 84.1%;
  pair sweep collapses 91.6 → 16.9% — the fixed-state wall 46's slots are
  an alternative answer to.
- Candidate 35 (Sorted-Key Memory): KILLED — keys collapse late. The
  slot-diversity diagnostic borrowed here is 35's.
- TRM+attn (candidate 19) and the flat transformer are the baselines — MQAR
  85.3–86.5% vs 46.7%, 2-hop transformer 9.4% / trm_attn 10.9%,
  `ai-architectures/results/` and `results/final-report.md` §18.1.

## Result (fill in only after running it)
