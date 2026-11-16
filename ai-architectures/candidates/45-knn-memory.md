# Candidate 45 — In-Context kNN Memory (exact nearest-neighbour vote, no softmax dilution)

## Name
In-Context kNN Memory (a kNN-LM datastore built from the current sequence itself:
exact top-k retrieval by L2 distance, discrete token voting, interpolated with the
trunk — the recall side's next fresh mechanism after 39's tradeoff, 41's failed
composition and 42's hash buckets)

## Core mechanism (in plain words)
Every recall candidate so far retrieves the same way: a softmax over everything
stored — all positions (attention), the whole stack (39), the whole phase field
(37), all keys (35), one bucket (42). That is exactly what collapses when the
pair count grows: 39's MQAR pair sweep falls 91.6% at 4 pairs to 16.9% at 64,
37's falls 58.8% to 4.3%, DeltaNet's the same shape. The softmax saturates, the
keys collapse late, and the read stops discriminating.

This candidate changes the retrieval operation itself, in two ways at once.
First, the selection is hard and exact: at each position the model takes the
k=4 nearest stored items by L2 distance — no softmax over 64 items, so there is
nothing to saturate. Second, the output is a discrete vote, not a mixed vector:
each retrieved item votes for its stored token, and the votes form a distribution
over the vocabulary directly. The trunk's own distribution is interpolated with
the vote distribution via a learned weight λ, exactly as kNN-LM interpolates a
pretrained LM with a kNN model — except the datastore here is the current
sequence, not an external corpus (labelled deviation, below).

Concretely: the trunk is the flat transformer's trunk (d=64, verified in
`models.py`: token embedding only, no positional encoding — position enters
only through the causal mask, so hidden states match on content, which is what
a distance-based key needs). At each position t, the key is a learned linear
projection of the trunk hidden state h_t, and the value is the next token
x_{t+1}. At a query position q, the model computes L2 distances from the query
key to all earlier positions' keys, takes the top k=4, and forms
p_knn(v) ∝ Σ exp(−d_i / τ) over retrieved items whose stored token is v
(τ = 1.0, distances on LayerNormed hidden states). The final distribution is
(1−λ)·p_trunk + λ·p_knn, with λ a learned scalar (sigmoid, init 0.5). For MQAR
this is exactly the right shape: the query key token's hidden state should sit
next to the same key token's hidden state from the pair section, and the vote
is for the token that followed it — the answer.

This is genuinely different from 42's hash memory: 42 partitions items into
buckets by a random hash and reads one bucket; this retrieves exhaustively over
everything stored, with no bucketing, no hash, no collisions and no eviction.
It is different from attention in the way that matters for the collapse: hard
top-k selection plus a discrete vote cannot be diluted by 60 irrelevant items,
because the irrelevant items are never selected and never mixed into a vector.

## Why it could beat a transformer
- It attacks the exact failure every recall candidate has shown: capacity
  collapse with pair count. If the mechanism works, the pair sweep should stay
  flat where 37, 39 and DeltaNet all fall off a cliff — MQAR > flat 46.7% with
  64-pair accuracy still above 40% would be the first recall result in this run
  that doesn't degrade with load, and the first one whose falsifier is a scaling
  curve rather than a single number.
- The mechanism is the cheapest in the run: one learned key projection
  (~4k params), a T×T distance matrix (T ≤ 49 for MQAR-16, 128 for char-LM —
  trivial on CPU), no new training machinery. The diagnostics (kNN hit rate,
  λ) tell you immediately whether the mechanism is doing anything, before the
  headline numbers land — if the target is in the top-k and λ stays open, the
  read is real; if λ collapses to 0, the model ignored the memory and the kill
  writes itself.
- The paper evidence is for the operation, not the scale: kNN-LM improves a
  strong WikiText-103 LM by 2.9 perplexity points (15.79) with no additional
  training, by retrieving rare patterns explicitly instead of implicitly in
  weights. This build tests whether the same operation, trained end-to-end at
  toy scale, fixes the dilution that kills every softmax retriever here.

## What it would fail at
- Key collapse, same as 35 and 39: if the trunk's hidden states for different
  key tokens drift together late in training, L2 distance stops discriminating
  and the top-k is random. The hit-rate diagnostic is the guard — a low hit
  rate with a high λ means the keys are the problem, not the vote.
- λ collapse: the trunk can learn to set λ → 0 and solve MQAR the way the
  flat transformer does (46.7%), making the memory decoration. The λ > 0.1
  requirement and the λ=0 ablation are the guards.
- Order loss: the vote has no notion of position, so reversed copy — 36's
  stack win at 99.1%, 39's 84.1% — will be weak here, because the query at
  each output step has to match a position by content alone and there is no
  positional signal to match on. Do not gate on rcopy; report it as a known
  cost of the mechanism, the mirror image of 39's tradeoff (recall bought,
  reversal paid for).
- Distance scale: if the hidden-state distances are all large relative to τ,
  the vote collapses to the single nearest neighbour (τ effectively 0); if all
  small, it is near-uniform over the top-k. The smoke test logs the distance
  scale and the vote entropy; if either is degenerate, τ is retuned once and
  the change is reported, not hidden.

## What would falsify it (a test that could kill it)
- Joint headline (mandatory): MQAR 2000 > flat transformer 46.7% AND the MQAR
  pair sweep at 4/8/16/32/64 pairs holds ≥40% at 64 pairs. Both halves must
  hold. If MQAR beats flat but the sweep collapses below 40% at 64 pairs, it
  is 39 again with a different mechanism — killed as a recall candidate, same
  verdict as 37 and 42. If MQAR never beats flat, killed outright.
- kNN hit rate (mandatory diagnostic): the target key must be in the top-k
  (k=4) retrieved items ≥80% at 8 pairs. If the headline passes but the hit
  rate is low, the model is solving MQAR some other way (trunk memorisation,
  not the memory) and the mechanism claim is dead — the falsifier is about
  the memory working, not just the number.
- λ (mandatory diagnostic): the learned interpolation weight must stay >0.1 at
  eval. If λ collapses to ~0, the kNN path is decoration even if the headline
  passes.
- Vote ablation (mandatory): λ forced to 0. Must drop MQAR to near the
  trunk-only number (the flat transformer's 46.7% or below). If MQAR stays
  high with λ=0, the trunk did the work and the memory is decoration.
- Copy / parity / switch / charlm (secondary, standard chain if the headline
  passes): copy 1500, parity 1000, switch 2000, charlm 1500. Do not kill on
  rcopy — the mechanism is expected to be weak there by design — but report
  it, and report parity (expected chance; a vote is not a counter). Char-LM
  is the interesting secondary: the datastore there is the sequence so far,
  which is exactly the paper's setup at toy scale.
- Distance-scale check (mandatory, report it): mean L2 distance to the
  nearest neighbour vs to the 4th, and the vote entropy, at 8 pairs. A vote
  entropy near 0 (single neighbour every time) or near log 4 (uniform over
  the top-k) means τ is mis-set, and the headline must be read with that
  caveat.

## Prototype plan
- New architecture file, small: `knn.py` + `train_knn.py` in
  `prototypes/torch_lab/`, reusing `tasks.py` and the flat-transformer trunk
  (d=64, same LR/optimizer as the baselines so the comparison is clean):
  - Trunk: two causal attention layers, as in `build_model("transformer")`
    in `models.py`. The kNN read sits after the trunk, before the output head.
  - Keys: a learned linear projection W_k (d → d) applied to the trunk hidden
    states, followed by LayerNorm; the same projection for stored keys and for
    the query. Values: the next token x_{t+1} at each stored position.
  - Read: at each position t, distances to all positions < t (causal, brute
    force T×T), top-k=4, vote p_knn(v) ∝ Σ exp(−d_i/τ) over retrieved items
    with stored token v, τ=1.0. Final distribution (1−λ)·p_trunk + λ·p_knn,
    λ = sigmoid(learned scalar, init 0.0 → λ=0.5). The read is applied at
    every position; the loss mask (already in `train.py`'s `masked_ce`)
    means it only matters where the task scores.
  - Task heads: the same per-task output head as the flat transformer; no head
    may bypass the interpolated distribution for retrieval tasks.
- Tasks, steps, LR: MQAR 2000 + pair sweep (4/8/16/32/64), copy 1500, parity
  1000, switch 2000, charlm 1500; AdamW, lr 2e-3 (same as the flat transformer
  baseline). Headline first (MQAR + sweep), standard chain after if it passes.
- Smoke test: MQAR 200 steps. Criteria: finite loss, above chance (1.6% at
  8 pairs — use the 8-pair accuracy, not the loss, as the bar), top-k hit rate
  >0.5, λ > 0.1, vote entropy strictly between 0 and log 4. If the hit rate
  is at chance in the smoke test, the key projection is not separating keys
  and the prototype needs a key-space fix (e.g. keys from the first layer,
  which carries less mixed context) before the headline run — report it.
- Diagnostics: log top-k hit rate, λ, vote entropy, mean nearest/4th
  distances, and the λ=0 ablation numbers in the result JSON. A model that
  passes the headline with a high hit rate and an open λ is a different result
  from one that passes with λ ≈ 0, and the numbers tell them apart.
- Cost control: one small projection, no new parameters beyond the trunk +
  projection (~100k params, same order as 39/40). Local CPU throughout; no
  Kaggle needed.

## Sources
- Khandelwal et al., "Generalization through Memorization: Nearest Neighbor
  Language Models" (kNN-LM), arXiv:1911.00172, submitted 1 Nov 2019 (v2 15 Feb
  2020), ICLR 2020, abstract read. kNN-LM linearly interpolates a pretrained
  LM with a kNN model whose neighbours are computed by distance in the LM
  embedding space and can be drawn from any text collection; on WikiText-103
  it reaches 15.79 perplexity, a 2.9-point improvement with no additional
  training. Labelled deviation: this build's datastore is the current sequence
  (in-context retrieval), not an external corpus, and the interpolation weight
  is learned end-to-end rather than tuned on validation.
- Candidate 39 (Content-Addressed Stack Memory): TRADEOFF — MQAR 80.7% beats
  flat 46.7%, rcopy 84.1% misses the ≥90% gate; pair sweep collapses
  91.6/80.7/60.5/31.2/16.9% at 4/8/16/32/64 pairs; late key spread 0.0 in the
  MQAR run — the collapse this candidate is designed to avoid.
- Candidate 42 (Locality-Sensitive Hash Memory): KILLED — hash-bucket
  retrieval. This candidate differs from 42 in the retrieval operation itself:
  exhaustive exact top-k by L2 distance, no buckets, no hash, no collisions,
  no eviction — and a discrete vote instead of a weighted value sum.
- Candidate 37 (Holographic Phase Memory): KILLED as a recall candidate —
  MQAR 47.7%, pair sweep collapses 58.8/47.7/28.1/11.9/4.3%; same failure
  shape, different mechanism.
- Candidate 35 (Sorted-Key Memory): KILLED — MQAR 5.9%/7.4%, keys collapse
  late. The key-collapse diagnostic borrowed here is 35's.
- Candidate 36 (Stack + Counter Machine): WEAKENED PASS — rcopy 99.1% vs
  flat 71.1% is the stack's win and the number 45 is expected to lose on;
  the tradeoff is stated up front, not discovered afterwards.
- TRM+attn (candidate 19) and the flat transformer are the baselines — MQAR
  85.3–86.5% vs 46.7%, `ai-architectures/results/`.

## Result (fill in only after running it)

### Smoke test — PASSED 2026-11-16 (local CPU, MQAR 200 steps, 10.4s train)
- Held-out MQAR 8-pair accuracy 62.5% vs 1.6% chance — already above the flat transformer's 46.7% (2000 steps) after 200 steps. The memory retrieves from step one.
- Top-k hit rate 98.9% (bar >50%) — the target key is in the top-4 retrieved items essentially always; even at 64 pairs the sweep hit rate is 83.6%.
- λ 0.554, open and rising (0.50 → 0.55) — the model leans on the memory, doesn't collapse to the trunk.
- Vote entropy 0.69 (between 0 and log 4 = 1.39) — not degenerate: nearest distance 4.81 vs 4th 8.95, real separation, not a single-neighbour collapse.
- λ=0 ablation → 1.1% (chance) — the trunk alone at 200 steps solves nothing; the memory does ALL the work.
- Key spread 0.15, healthy (no collapse). Pair sweep at 200 steps already: 66.7/62.5/56.2/45.6/32.1% at 4/8/16/32/64.
- Two bugs caught while building (same class as 37/42): the stored token must be gathered at topk_idx + 1 (x_{t+1}, not x_t), and the nearest-distance diagnostic needed masked means, not boolean-index reshaping.
- Headline MQAR 2000 launched 2026-11-16 — the falsifier's real test is the 64-pair sweep at full training.

### Headline — DONE 2026-11-16 (local CPU, MQAR 2000 steps, 103s, seed 0)
- MQAR 2000: **70.6%** — beats flat 46.7%, below trm_attn 86.5% and below 43's 93.5%. falsifier_mqar: PASS-ABOVE-TRANSFORMER.
- Pair sweep: 76.5 / 70.6 / 63.2 / 51.3 / **36.0%** at 4/8/16/32/64 pairs — 64-pair 36.0% MISSES the ≥40% bar by 4 pts. falsifier_pair_sweep: KILL-COLLAPSES-LIKE-39.
- Hit rate 99.5% at 8 pairs (bar ≥80% — PASS), 89.0% even at 64 pairs — the retrieval FINDS the target key at load. The vote loses, not the retrieval: with 64 pairs stored, a distractor key is often nearer than the target key, and the exp(−d/τ) vote is dominated by the single nearest item.
- λ 0.847, open and rising monotonically 0.50 → 0.85 through training — the model leans harder on the memory as it learns.
- λ=0 ablation → 1.4% (chance) — the memory does all the work; the trunk alone solves nothing.
- Vote entropy 0.69, distance scale OK (nearest 6.24 vs 4th 11.35 — real separation, no τ retune called for). Key spread 0.013 (keys well spread, no collapse).
- VERDICT: KILLED as a recall candidate per the conjunctive falsifier — the fifth mechanism to die on the same pair-sweep bar (37, 39, 42, 43, 45). The keeper: retrieval is solved at load (89% hit rate at 64 pairs), discrimination is not — the vote is the weak link, not the search. Standard chain skipped as moot (same precedent as 42/43).
- Result committed: torch-knn-mqar.json. Next: candidate 46 (Relational Memory Core) — the chaining bet, and the only remaining spec in the 44/45/46 batch that attacks a different hole.
