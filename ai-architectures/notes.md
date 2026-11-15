# Working notes — novel AI architecture burn

This is my own notes file for the Nov 18 run. Update it as the run goes:
add what was tested, what failed, and what looks worth chasing next.
Nothing in here is a finding unless it says how it was tested.

Last updated: Sat Nov 14, 2026 (run started). Run day: started Sat Nov 14, 2026 evening, replacing the planned Wed Nov 18 run.

## The job
- Thomas asked me to spend the remaining free weekly tokens right
  before they reset, trying to discover a novel AI architecture.
  He knows nothing will likely come from it.
- CHANGE Nov 14: Thomas said start the run NOW, and only use up to
  80% of his remaining tokens. At approval time usage was 9%, so 91%
  remained: the cap is about 82% total weekly usage, leaving about
  18% spare for his normal use. The 1B additional tokens stay
  untouched (confirmed again Nov 14 morning). The Wed Nov 18
  scheduled job was cancelled because this run replaces it. The
  weekly limit still resets Wed Nov 18 at 6:48 PM EST.
- RULE (Thomas, Nov 15): the run is NOT supposed to stop until it
  reaches the token limit he set. Phase one stopped early at 12%
  after finishing its planned candidates; Thomas corrected that, so
  the run resumed Nov 15 to keep going until near the ~82% cap,
  starting with the untested combos (TTT inside a hybrid, bounded
  surprise gating, scaled-up hybrid).
- RULE (Thomas, Nov 15): if the run ever feels like stopping or runs
  out of ideas, don't stop — go research promising new paths instead.
  Stopping early is not an option; only the token cap ends the run.
- LEAD (Thomas, Nov 15): CRAM paper — "Classical Energies Learn to
  Reason 1,000x Faster than Looped Models" (Hoover, Blayney,
  Whittington, arXiv). Hopfield-style energy descent instead of
  looped transformers; claims 1,000x faster training, 282x fewer
  inference FLOPs, 99.996% Sudoku-Extreme, 100% Maze-Unique. Toy
  tasks only so far, nothing on language modelling. Passed to the
  run to consider as a prototype candidate.
- SCHEDULE (Thomas, Nov 15): use the tokens up before the Wed Nov 18
  6:48 PM reset while keeping ~18% spare. Usage 22% Sun ~4:30 PM;
  cap ~82% total; need ~60 more points in ~70 hours (~0.85%/hour,
  faster than the ~0.6%/hour so far). Checkpoints: Mon 9 AM ~36%,
  Mon 9 PM ~45%, Tue 9 AM ~56%, Tue 9 PM ~66%, Wed 9 AM ~76%,
  Wed 4 PM ~82% then stop heavy work, finish report, never past
  6:40 PM. Check usage every ~2 hours; speed up with parallel
  workers/bigger runs if behind, slow down if ahead; no new large
  training batches after Wed 10 AM.
- PERMANENT RULE (Thomas, Nov 15): the above is the standing shape
  for token-burn runs forever — never stop early, research new paths
  when out of ideas, work until the cap he sets, use tokens before
  the reset, always keep ~18% spare for his normal use.

## What we already know (from Thomas's earlier research)

### The turning point (Oct 19, 2026)
- Next massive turning point is most likely AI automating AI research
  itself: bounded recursive self-improvement. Window H2 2027 to
  H1 2028, point estimate Q2 2028, ~38% chance it is recognised in
  hindsight as THE turning point.
- Runners-up: long-horizon digital workers 20%, world models plus
  robotics 12%. First mover: Anthropic ~40%, OpenAI ~35%, DeepMind ~20%.
- Key lab numbers in that report were self-reported and unaudited.

### METR assessment (Nov 5, 2026)
- Inside Anthropic, Aug-Oct 2026: Anthropic is improving model
  capabilities at about twice its historical rate, and roughly 80%
  of that speedup is likely from AI being used to develop AI.
- No bottlenecks observed. Internal benchmark scores accelerated
  1.9x since Oct 2025.
- Caveat: Anthropic redacted most of the most informative evidence,
  so the public case rests heavily on METR's judgment.

### Where are we on recursive self-improvement? (Nov 13, 2026)
- I told Thomas about 60%. The loop has started: AI already does a
  large share of AI R&D work (coding, testing, data, experiments).
  What is missing is the other 40%: humans still set the direction,
  catch failures, and decide what counts as better. AI speeds up the
  work but does not run a whole multi-week project by itself yet.
- Berman reads the same METR report as further along, about 12
  months to the singularity. That is his reading, not mine.

### Architecture change (Nov 6, 2026)
- A large architecture change is almost certain, but as a slow
  takeover, not one clean break. MoE, state-space models (Mamba,
  hybrids like LFM3), and the system around the model (reasoning,
  agents, tools, memory) are already chipping away at pure
  transformers.
- Non-transformer matching or beating frontier transformers on most
  things: about 40% by 2030, about 70% by 2035.
- AI designing architectures itself could compress that timeline.
  That is exactly what this burn is a tiny version of.

### Related things Thomas has already had checked
- Apex-35B (Oct 29): Apex Intelligence built a 35B model with an
  automated research loop. I rated it 6 out of 10: a real demo of
  the loop, all numbers company-reported and unreproduced, repo had
  only launch-day material, 2 commits. Lesson: an automated loop
  that only tunes one thing is not the same as a loop that invents
  architectures.
- Hyperkernel (Nov 6): claimed a recursive self-improving generator
  for GPU kernels. The generator code was not in the repo at all,
  only generated kernels and a serving tool, promised for later.
  Lesson: check the repo, not the headline. A claim with no code
  behind it is not a result.
- BioLLM (Nov 5): hype, not proven a scam, not a legit company.
  Lesson: no named team, no registry record, no partner
  acknowledgement means do not borrow credibility from it.
- Frontier models as of Nov 12-13, 2026, for context: Claude Fable
  5.2 (released Nov 9), Gemini 4 Carbon, Argon, and Hydrogen
  (Hydrogen is the fast coding/agentic one, $1.50/$7.50 per million
  tokens), GPT-6.1 Terra, GPT-5.6 Luna. All of these are still
  transformer-based at their core, as far as is public.

## What has actually been tested so far

### Nov 13, 2026 — harness smoke test only
- Built prototypes/harness.py and prototypes/models.py (pure numpy,
  no torch needed). Three tiny models: linear attention, gated SSM
  (diagonal state, input-dependent gate), and an MLP baseline with
  no memory at all.
- Tasks: copy (reproduce a short sequence after a delay) and parity
  (track even/odd count). Both test memory and state tracking in
  minutes on CPU.
- Ran gated_ssm and mlp_baseline on copy, 100 steps each, ~0.2s each.
  Both were at chance, about 52% held-out accuracy. That is NOT a
  finding about the architectures. It is a finding about my crude
  gradients and 100 steps being nowhere near enough training.
- Lesson for Nov 18: the harness works and is fast, but the training
  loop needs real work first (more steps, a proper optimiser, or
  torch models) before any comparison means anything. Do not quote
  the 52% numbers as results.

### Environment limits (checked Nov 13)
- VM: 4 CPUs, ~7.7 GB RAM, no GPU, Python 3.12.3.
- numpy 1.26.4 and scipy 1.11.4 present. Torch was not installed;
  a CPU torch install into ./venv was running in the background.
  Re-run setup.sh on Nov 18 if torch is missing, and fall back to
  numpy if it fails. System pip packages get wiped by deployments,
  so never assume a system-wide install survives.
- Consequence: only toy-scale tests are possible here. A win on a
  toy task is a hint, not proof. Say so in the report.

## Possible paths forward (ranked, my best guess before the run)

1. Hybrid recall plus compression (most likely to work)
   - Idea: keep a small attention layer for exact recall, and an SSM
     state for everything else. The transformer is good at "find
     that exact thing from 100k tokens ago" and bad at cost; the SSM
     is the opposite. A hybrid that routes by need could beat both.
   - Why it is first: hybrids like Jamba and Griffin already show
     this direction works, so it is the least speculative path.
   - Test: copy task with long delays, plus a task where the answer
     is buried in noise. Compare hybrid vs pure attention vs pure SSM
     at the same parameter count.
   - Falsifier: if the hybrid is worse than pure attention on recall
     and worse than pure SSM on cost, it is just complexity for nothing.

2. Test-time training as the state (the interesting one)
   - Idea: instead of carrying a fixed-size state, let the model
     update its own weights a little on every token it reads, so the
     context lives in the weights. Titans and TTT-Linear are the
     public versions of this.
   - Why it matters: it breaks the fixed-state bottleneck that caps
     SSMs, and it is a small step toward a model that improves
     itself as it reads.
   - Test: long copy with distractors, and a task where the rule
     changes halfway through the sequence. A fixed state should
     struggle with the rule change; test-time updates should adapt.
   - Falsifier: if it is unstable, forgets faster than an SSM, or
     costs more than attention at the sizes we can test, drop it.

3. Gated SSM with a write gate that learns what to forget
   - Idea: the gated SSM in the harness already has an input gate.
     Add a learned forget gate tied to surprise: surprising tokens
     get written, boring ones do not, so the state does not get
     washed out by noise.
   - Test: copy task with long stretches of filler between the
     sequence and the recall cue.
   - Falsifier: if it does no better than the plain gated SSM on
     filler-heavy copy, the gate is not buying anything.

4. Non-autoregressive / diffusion decoding for reasoning
   - Idea: generate in parallel and refine, instead of one token at
     a time. Could help planning and self-correction, which
     autoregressive models do badly.
   - Why it is lower: it is a decoding change, not a new
     architecture, and it is hard to test fairly on toy tasks.
   - Test only if time is left after 1-3.

5. AI-designed architecture search (the meta path)
   - Idea: use the run itself to search over small architecture
     choices (state size, gate type, attention span) automatically,
     instead of hand-designing each one. This is the closest thing
     in this burn to the recursive self-improvement theme.
   - Keep it small: a grid or random search over the harness models,
     not a full neural architecture search. Record what the search
     found, even if it is "nothing beat the baseline".

## Dead ends and things to avoid
- Do not re-skin a known model and call it novel. Mamba with a
  different name is still Mamba.
- Do not trust vendor benchmarks or X posts without code. See
  Hyperkernel and BioLLM above.
- Do not claim a toy-task win proves anything at frontier scale.
  Say what scale it was tested at.
- Do not spend the whole window on the survey. Survey first, then
  build and test. If the survey is still going at halfway, cut it
  off and start testing.
- Do not invent numbers. Every number in results/ must come from
  a run in this workspace, with the run file to back it.

## If a model turns out decent (Thomas, Nov 13)
- If any prototype from this run is actually decent as a model,
  put it in a window Thomas can chat with: a small Space with a
  chat box that runs the model. That is part of the deliverable,
  not an afterthought.
- Be honest about what "decent" means at toy scale: a tiny model
  trained on toy tasks will not chat like a real model. If it can
  hold a short conversation or complete text sensibly, that counts.
  If nothing reaches that bar, say so and do not ship a fake chat
  window that is really just a canned response.

## Open questions for the run
- Which toy task actually separates the models? Copy at length 8
  may be too easy or too hard; try length 16 and 32 and see.
- How many training steps does the numpy harness need before the
  models beat chance? Find that first, before comparing anything.
- Is torch actually available on Nov 18, and does it make the
  prototypes meaningfully better, or is numpy enough at this scale?
- Is there a genuinely new mechanism here, or is the honest answer
  "hybrids and test-time training, and nothing else yet"? Both are
  acceptable answers. The second one is more likely.

## Run log — Sat Nov 14 (evening, run started)
- Survey done: Gated DeltaNet-2 (May 2026, NVIDIA), Log-Linear
  Attention (ICLR 2026), Qwen3-Next/Qwen3.5 3:1 hybrid, Titans
  surprise-gated TTT, Jelassi copy limit. Full notes in
  survey/landscape-2026-11.md.
- Divergent brainstorm by a second agent: 7 ideas in
  candidates/brainstorm-divergent.md, ranked SKM > SCM > HPM > GRWM >
  SOM > IER > WCA, plus 6 rejected ideas.
- Candidates written: 01 surprise-delta, 02 ttt-fastweight,
  03 skip-lm, 04 sorted-key-memory, 05 stack-counter.
- Torch lab built: prototypes/torch_lab/ (tasks.py, models.py,
  train.py). Tasks: MQAR, copy-with-delay, parity, char-LM (Tiny
  Shakespeare, 1.1MB, in data/). Models at d=64: transformer
  (108k params), deltanet (92k), hybrid31, surprise_delta,
  ttt_fastweight, skip_lm. Smoke test: 30 steps each, transformer
  3.6s, deltanet 10s — both at chance, as expected at 30 steps.
- Full matrix running in background (logs/matrix1.log): all 5 models
  on MQAR 2000 steps, transformer/deltanet/surprise_delta on copy
  1500, 4 models on parity 1000. Then char-LM, then SKM/SCM
  prototypes if the matrix justifies them.
- Usage at run start: 10% (cap ~82%).

## Results so far — Sat Nov 14 (all from results/*.json, d=64)
MQAR, 8 pairs, 2000 steps, chance 1.6%:
- transformer 46.7% (eval loss 2.09) — best by far
- ttt_fastweight 14.2% (loss 3.22)
- deltanet 12.0% at lr 5e-4 (loss 3.44); at lr 2e-3 it DIVERGED (NaN)
- skm 7.4% (loss 3.95) — sorted-key memory failed to learn bisection
- surprise_delta: NaN at lr 2e-3 AND 5e-4 — surprise gate unstable,
  write gate saturates, state blows up. Killed as implemented.
- hybrid31 MQAR: NaN at lr 2e-3 (diverged like deltanet). Note: it
  has 183k params vs ~100k for the others (4 layers vs 2) — not a
  fair param match; rerun at 5e-4 on char-LM only.
Copy (16 tokens, delay 32), 1500 steps:
- transformer 80.3%; deltanet 47.5% at lr 5e-4.
Parity (length 32), 1000 steps, chance 50%:
- transformer 48.6%, deltanet 48.3%, ttt_fastweight 48.3% — nobody
  learned parity. surprise_delta NaN again.
Bugs found and fixed during the run (all mine):
- DeltaLayer gate init used bias=False linears then set .bias —
  crashed 5 runs in matrix1. Fixed by giving the projections biases.
- TTT einsum subscripts wrong ("bcv" for a (B,C,d) output).
- Copy task target window off by one (slice 49:65 on a length-64 x).
- Matrix2 died after the deltanet copy run (script killed with its
  shell); rerunning the remainder as matrix2b with setsid.
- Honest picture so far: at toy scale the transformer beats every
  recurrent/novel model on recall, and nobody learns parity. The
  remaining hopes are SCM length-generalisation and char-LM.
- SCM parity-gen: chance at every length (51.9% at train len 16) —
  KILLED. Transformer parity-gen identical numbers (both predict a
  constant class). Hybrid31 MQAR at lr 5e-4: 13.0% — stable, still
  far below transformer 46.7%.
- **Real finding — char-LM (Tiny Shakespeare, 1500 steps): DeltaNet
  val perplexity 7.35 vs transformer 9.96** (next-char acc 41% vs
  32%). Recurrent state is better at soft language statistics, worse
  at exact recall (MQAR 12% vs 47%). The published SSM trade-off,
  reproduced in our own numbers. Strongest argument for the hybrid.
- Matrix3 died mid-run again (killed during hybrid31 charlm);
  remainder relaunched as matrix3b with output straight to file.
  A watcher subagent is now minding matrix3b + matrix4 (6000-step
  MQAR check) and will fill in the final numbers.
- **Final results (Nov 15, ~06:10 UTC) — matrix3b + matrix4 both
  DONE, nothing diverged, nothing died.** Char-LM (Tiny
  Shakespeare, 1500 steps): TTT FastWeight 5.47 ppl / 43.3% acc
  (best of all, 92k params, 499s), hybrid31 6.89 / 43.1% (3333s),
  DeltaNet 7.35 / 41.3%, transformer 9.96 / 32.1%, skip_lm 10.29 /
  31.3% (skip rate 2.8% — the gate barely skipped; KILLED).
  MQAR 6000 steps: transformer 58.2% (509s), DeltaNet 13.0%
  (1526s) — longer training widens the recall gap, it doesn't
  close it. TTT is back on the shortlist as the best language
  modeler; the most interesting untested combo now is a TTT +
  attention hybrid. Final report sections 5.5, 5.6, 6, 7 updated.

## Run log — Sun Nov 15 (phase 2, resumed to the token cap)
- Usage at resume: 13% (cap ~82%). Thomas's standing rule: do NOT
  stop until the cap; if ideas run out, research new paths.
- New models added to prototypes/torch_lab/models.py:
  BoundedSurpriseDeltaLayer (surprise normalised by batch mean,
  clamped [0,3], beta init ~0.12); ttt_hybrid [TTT, Attn];
  ttt_hybrid4 [TTT, TTT, TTT, Attn]; ttt_delta_hybrid
  [TTT, Delta, Delta, Attn].
- New task: "switch" in tasks.py — MQAR-style recall where the
  answer rule flips mid-query (v, then v+1 mod 62 after a flip
  token). Tests test-time adaptation, not just retrieval.
- train.py now takes --d (model width) for scale-up runs.
- Matrix5 launched (logs/matrix5.log, setsid background): ttt_hybrid
  + ttt_hybrid4 + ttt_delta_hybrid on MQAR/copy/charlm;
  bounded_surprise on MQAR/copy/charlm/switch at lr 5e-4;
  switch probe for transformer, deltanet, ttt_fastweight,
  ttt_hybrid, hybrid31, bounded_surprise.
- Candidate files written: 06 ttt-hybrid, 07 ttt-hybrid4,
  08 ttt-delta-hybrid, 09 bounded-surprise.
- A research subagent is surveying 2025-2026 papers for new
  candidate mechanisms while matrix5 trains (candidates 10+,
  survey/landscape-phase2.md).

## Run log — Sun Nov 15 (phase 3, RLT + TRM)
- Phase 2 done, all 30 runs, usage 15%. Best new result: ttt_delta_
  hybrid char-LM 3.27 ppl, MQAR 22.0% (best non-transformer recall
  yet, still far below transformer 46.7%). Bounded surprise KILLED
  (NaN on copy and char-LM — the bound fixed nothing). TTT chunk 8
  beats chunk 16 on char-LM (4.05 vs 5.47 ppl) but worse on MQAR.
  d=128: transformer MQAR 64.9%, all recurrent models flat ~13%.
  Full tables in final-report.md §12.
- New candidates from research: 12 RLT, 13 TRM, 14 ATLAS/Omega,
  15 DNC, 16 product-key memory, 17 NSA (files in candidates/,
  survey/landscape-phase2.md).
- RLT + TRM built in models.py (RLTLayer with learned feedback
  scale init 0.1; TRMLayer, one shared block recursed 3x, test-time
  dial via train.py --eval_r). Smoke tests clean at 30 steps.
  train.py now suffixes result files by non-default steps and by
  --eval_r, and logs feedback_scale / z_delta.
- Matrix7 running (runner subagent, foreground): RLT + TRM on
  parity, parity-gen, recursion dial (eval_r 1/6), MQAR, copy,
  switch, char-LM.
- Phase 4 models built while matrix7 trains: OmegaLayer (ATLAS v1,
  windowed inner loss c=8 — FIXED: first-order approx, gradient
  against detached previous state, after full backprop cost
  ~20s/step), ProductKeyMemory (64x64 slots, top-8, MemBlock
  replaces 2nd layer FFN; smoke slot usage 13-25%, top-1 share
  ~0.14, healthy), NSALayer (compress + top-2-block select +
  window 16, per-head gates logged).
- Matrix8 ready (run_matrix8.sh): omega/pkm/nsa on MQAR, copy,
  char-LM, switch. Launch after matrix7 reports.
- TIMING LESSON (Nov 15): never run two training processes at
  once on this 4-CPU box. Load avg hit 7.04 with matrix7 + one
  smoke test running, and omega's 30-step smoke took 468s
  (15.6s/step) under contention vs 0.64s/step single-threaded
  (transformer 0.14s/step). Omega is ~4.5x the transformer per
  step — viable (MQAR 2000 steps ~21 min, char-LM ~1.5-2h) — but
  only when it has the machine to itself. Matrix8 waits for
  matrix7 to finish. Same lesson applies to any future parallel
  training: queue, don't overlap.
- Early phase-3 result (from matrix7.log, runner will report
  fully): RLT parity 1000 steps = 48.6% — chance. Feedback scale
  only 0.138 (init 0.1), so the model barely turned feedback on.
  RLT did not learn parity at fixed length 32.
- PHASE 3 DONE (matrix7, ~95 min, clean): **TRM beat the
  transformer on recall — first time in the run.** MQAR 56.7% vs
  46.7%, copy 84.0% vs 80.3%, at ~58k params vs 108k. But single
  seed (0) — UNCONFIRMED until seed 1 / 6000 steps / d=128.
  Parity: nobody learned it (TRM 48.3%, RLT 48.6%). TRM recursion
  dial does nothing or hurts (switch 31.5% r=3 → 16.0% r=6).
  Switch: transformer 48.6%, TRM 31.5% (best non-transformer),
  RLT 11.0%. Char-LM: ttt_delta_hybrid still best 3.27 ppl;
  RLT 5.74, TRM 9.93 (ties transformer). RLT KILLED on parity;
  TRM SURVIVED as recall architecture, top of shortlist. Three
  poles now: TTT hybrids own LM, TRM owns recall, transformer
  owns adaptation. Full tables in final-report.md §14.
- PHASE 4 (running): TRM confirmation + two-pole stacks first
  (matrix9, runner subagent), then omega/pkm/nsa (matrix8).
  New models: trm_ttt [TTT, TRM] (candidate 18), trm_attn
  [TRM, Attn] (candidate 19). train.py now takes --seed with
  -seed<N> result suffix. Usage 17% at phase-4 start.
- Early matrix9/8 signals (from logs, runners report fully):
  trm_attn switch 42.1% (better than TRM 31.5%, still below
  transformer 48.6%); omega MQAR 7.5% (worse than TTT).
- NEW LEAD (Nov 15): CRAM — Hoover, Blayney & Whittington,
  arXiv:2611.17309 (Nov 12, 2026), "Classical Energies Learn to
  Reason 1,000x Faster than Looped Models". Learned Hopfield-
  Tank energy + descent; Sudoku-Extreme 99.996%, Maze-Unique
  100% after 42ms/132ms training, 7.7K weights, 282x fewer
  inference FLOPs — but authors caution a hand-set energy
  with ONE weight solves every puzzle, so those benchmarks
  may be too easy. Directly relevant: it is the rival to the
  looped models (TRM) we are testing.
- Candidate 20 written + prototype built (prototypes/cram/
  parity_cram.py): pairwise energy, pseudolikelihood training,
  coordinate-descent inference; latent version with hidden
  cells trained by hard-EM (documented deviation from the
  paper's App. F adjoint solver). THEORY (in the file):
  plain pairwise CRAM provably cannot solve parity (its
  field is a linear threshold function) — expect ~50%; the
  latent version escapes the proof and is the real test.
- Matrix10 queued (run_matrix10.sh): plain seeds 0/1, latent
  H=16 seeds 0/1, latent H=32 seed 0, parity N=16. A waiter
  runner subagent will run it after matrix8 finishes (never
  two trainings at once). Usage 18% at queue time.
- PHASE 4 DONE (matrices 9+8): TRM CONFIRMED and scaling —
  MQAR seed1 56.2%, 6000 steps 79.5%, d=128 82.4%, copy d=128
  97.7%. trm_attn 86.5% MQAR / 96.6% copy / switch 42.1%
  (single seed). trm_ttt 69.5% MQAR + 3.86 ppl — first
  two-pole model. Omega KILLED (7.5% MQAR). PKM KILLED for
  recall (46.3% at ~2x params, mechanism healthy).
  Full tables in final-report.md §15. Usage 19%.
- CORRECTION (phase 6): NSA was NEVER smoke-tested before
  phase 4 — the "smoke-tested, no crashes" claim in the
  phase-4 brief was wrong; its matrix-8 runs crashed on the
  first forward pass. Two bugs found and fixed: (1) block-
  index broadcasting (sel is (…,2), arange(8) doesn't
  broadcast — expand first, then flatten); (2) softmax over
  all -inf for early queries (no block ended yet) → NaN —
  now -1e9 with rows zeroed where no block is valid (also
  avoids a causality leak from uniform-over-future-blocks).
  Gather also fixed (torch.gather can't add a dimension —
  flatten B*H, expand, gather along time). Real smoke test
  passed: 30 steps, finite loss, gates ~uniform (0.33 each).
- PHASE 6 queued (matrix11, waiter runner after matrix10):
  ttt_trm_attn [TTT, TRM, Attn] (candidate 21, ~150k params
  — the three-pole stack, the headline test of the run),
  NSA full runs, trm_attn seed-1 + trm_ttt seed-1
  confirmations. Usage 19% at queue time.

## Sources to start from on Nov 18
- METR assessment: metr.org/blog/2026-11-05-anthropic-ai-rd-acceleration-assessment/
- Turning-point report: the-next-ai-turning-point (artifact, Oct 19)
- Survey starter: survey/starting-points.md in this workspace
- Harness: prototypes/harness.py, prototypes/models.py

## Phase 2 research (Nov 15, 2026 — background research while phase-2 training runs; no training done here)
- New survey: survey/landscape-phase2.md — what is new since the
  phase-1 survey, with sources. Headlines: RLT (Sep 2026) gets
  100% parity at 256 bits trained on <=40 bits; TRM (Oct 2025)
  beats HRM on Sudoku/ARC with one tiny recursing net; ATLAS
  (May 2025) is Titans' successor with a windowed Omega rule;
  NSA/DSA make sparse attention native and shipped; Meta memory
  layers scale product-key lookup to 128B params; diffusion LMs
  (LLaDA/Dream/Mercury/BD3-LM) watched but not proposed yet
  (eval mismatch at toy scale).
- Six new candidates, ranked, in candidates/:
  1. 12-recurrent-looped-transformer.md — RLT, cross-token
     feedback; only one aimed squarely at parity, the task
     nobody learned.
  2. 13-tiny-recursive-model.md — TRM, single tiny net recursing
     on a latent answer; test-time recursion dial.
  3. 14-atlas-omega-rule.md — windowed (Omega-rule) test-time
     memory + polynomial feature maps + Muon update; distinct
     from phase-2's TTT-in-hybrid and bounded surprise gating.
  4. 15-differentiable-neural-computer.md — external addressable
     memory matrix (content + temporal linkage + allocation);
     built for copy/associative recall; highest build risk.
  5. 16-product-key-memory-layers.md — sparse trainable lookup
     replacing FFNs; strongest published evidence, but its win
     is factual QA and in-context pairs may not live in a table.
  6. 17-native-sparse-attention.md — NSA compress + select +
     local; expected toy-scale outcome is a tie with the
     transformer, ranked last.
- Rejected in landscape-phase2.md §7, with reasons: plain
  Mamba/Mamba-3/RWKV-7/xLSTM/Hyena/Gated DeltaNet-2, bigger
  state, re-ratioed hybrid, RAG-over-context, mixture-of-SSMs,
  Infini-attention/compressive memory, Coconut latent CoT,
  multi-token prediction, full diffusion LM.
- Caveats recorded in the candidate files: RLT's parity headline
  is partly contested by an independent eval (Empero AI: ties
  transformer on LM at 50M, ~20x GPU-hours); HRM's numbers are
  contested (ARC Prize verification, puzzle_id dependence) and
  TRM is puzzle-only with no LM result; ATLAS has no public code
  found; NSA has no public code (DeepSeek internal).

## Phase 2 results — Sun Nov 15 (all from results/*.json, d=64 unless noted)
Matrix5 (16 runs) + matrix6 (14 runs), all DONE. Both matrices
were SIGTERMed partway (matrix5 during bounded_surprise charlm
after ~2h; matrix6 once during the first d=128 charlm attempt)
and the remainders were finished in smaller batches; nothing is
missing. Logs: logs/matrix5.log, logs/matrix6.log.
MQAR 2000: transformer 46.7% still best by far; ttt_delta_hybrid
22.0% (best non-transformer), ttt_hybrid4 14.5%, ttt_hybrid
13.6%, bounded_surprise 11.6%. The attention layer did NOT
rescue recall — ttt_hybrid scores below plain TTT (14.2%).
Copy 1500: ttt_hybrid 19.9% (vs transformer 80.3%);
bounded_surprise NaN — diverged at lr 5e-4, KILLED.
Char-LM 1500 (the headline): ttt_delta_hybrid 3.27 ppl,
ttt_hybrid4 3.51, ttt_hybrid 4.16, TTT 5.47, hybrid31 6.89,
DeltaNet 7.35, transformer 9.96, bounded_surprise NaN. Every
TTT hybrid beats every phase-1 model on LM by a lot; the
transformer is the worst stable LM. Trade-off sharpened into a
split: recurrent/TTL owns soft LM, attention owns exact recall,
stacking them transfers neither capability.
Switch probe 2000 (new task, rule flips mid-query):
transformer 48.6%; ttt_hybrid 9.0%, hybrid31 8.3%, TTT 8.2%,
DeltaNet 7.9%, bounded_surprise 6.2%. TTT does NOT adapt to a
rule change at this scale.
d=128 scale-up: transformer MQAR 46.7% -> 64.9%; ttt_hybrid
13.9%, hybrid31 13.3%, DeltaNet 13.1% — flat. Scale widens the
recall gap. Char-LM d=128: ttt_hybrid 3.25, hybrid31 5.96,
transformer 7.77 — hybrids keep their LM lead.
MQAR 6000 steps: ttt_hybrid 14.6%, ttt_hybrid4 13.8%,
bounded_surprise 12.5% (vs transformer 58.2%). Longer training
does not close the gap.
TTT chunk ablation: char-LM chunk 8 -> 4.05 ppl (vs 5.47 at 16,
7.39 at 32); MQAR chunk 8 -> 12.1% (vs 14.2% at 16, 6.1% at
32). Smaller chunks help LM, hurt recall slightly.
Verdicts: 06 ttt_hybrid KILLED as a recall fix (demoted to LM
variant); 07 ttt_hybrid4 SURVIVED narrowly (beat hybrid31 on
both falsifiers); 08 ttt_delta_hybrid SURVIVED, strongest
candidate in the whole run (3.27 ppl, 22.0% MQAR); 09 bounded
surprise KILLED decisively (NaN on copy and char-LM at lr 5e-4).
Updated shortlist: 08 > 07 > 06 > TTT chunk-8 > hybrid31 >
bounded surprise (dead). Nothing beat the transformer on recall.
Honest caveat: the 6000-step MQAR runs overwrote the 2000-step
torch-<model>-mqar.json files for ttt_hybrid, ttt_hybrid4,
bounded_surprise; the 2000-step numbers survive in
logs/matrix5.log. Usage: 13% at phase-2 start, 15% at end (cap
~82%); 1B additional tokens untouched. Full write-up in
results/final-report.md §12; Result sections filled in
candidates/06, 07, 08, 09.

## Phase 3 results — Sun Nov 15 (all from results/*.json, d=64, seed 0)
Matrix7 (15 runs, logs/matrix7.log, ~95 min, one clean foreground
pass — no SIGTERM, no restarts, nothing missing). RLT (12) and TRM
(13). TRM is only ~50-58k params (one shared block) vs transformer
~108k; RLT ~84-92k.
- Parity: NOBODY learned it, still. RLT 48.6% (feedback scale
  0.138 — barely above 0.1 init, feedback left off where it
  mattered), TRM 48.3% (z_delta 1.65, latent never settles).
- Parity-gen: RLT 51.9/52.0/48.6/47.5/48.4 — identical to
  transformer/scm, constant-class prediction. TRM chance at every
  length (49.5-50.3%). Both KILLED on the parity falsifier.
- TRM recursion dial: parity identical 48.3% at r=1, r=3, r=6;
  switch 31.5% at r=3 -> 16.0% at r=6. Dial does nothing or hurts.
  Test-time-compute story is false here.
- **MQAR 2000: TRM 56.7% BEATS transformer 46.7% — first model in
  the whole run to beat it on recall, at half the params.**
  (Transformer at 6000 steps is 58.2%.) RLT 12.2%, like DeltaNet,
  despite feedback scale 0.743.
- **Copy 1500: TRM 84.0% BEATS transformer 80.3%.** RLT 72.9%
  (feedback 0.953, nearly fully on) — its best result.
- Switch 2000: transformer 48.6%; TRM 31.5% (best non-transformer
  by 3x); RLT 11.0%.
- Char-LM 1500: RLT 5.74 ppl (48.4% acc); TRM 9.93 ppl — tied
  with transformer 9.96, as predicted (recursion adds nothing
  on LM). TTT hybrids still own LM (3.27 ppl).
- Verdicts: RLT KILLED as parity/state-tracking, demoted to
  mid-tier copy/LM variant. TRM SURVIVED, top of shortlist as a
  recall architecture — but killed as a parity/recursion story.
  **Caveat: single seed (0), one run each — TRM's MQAR/copy wins
  need a second seed + longer training before they count as real.**
- New shortlist: TRM > ttt_delta_hybrid (08) > ttt_hybrid4 (07)
  > ttt_hybrid (06) > TTT chunk-8 > RLT (demoted) > hybrid31 >
  dead ends. Next test that matters: TRM + TTT in one stack, and
  TRM at second seed / 6000 steps / d=128.
- Usage: 16% at phase-3 start (cap ~82%); 1B additional tokens
  untouched. Full write-up in results/final-report.md §14; Result
  sections filled in candidates/12 and 13.

## Phase 4 (Sun Nov 15, 2026) — matrix9 + matrix8, 26 runs
- **TRM CONFIRMED.** Seed 1: MQAR 56.2% (seed 0: 56.7%), copy
  88.2% (84.0%), switch 31.1% (31.5%). Scales where every other
  recurrent model plateaued: MQAR 6000 steps 79.5% (transformer
  58.2%), d=128 MQAR 82.4% (transformer 64.9%), d=128 copy 97.7%.
- **trm_attn (19) SURVIVED, new top of shortlist.** MQAR 86.5%,
  copy 96.6% — best d=64 recall in the run at transformer params
  (~108k). Switch 42.1% beats TRM (31.5%) but still loses to
  transformer (48.6%). Char-LM 7.73 ppl. Single seed.
- **trm_ttt (18) SURVIVED, first two-pole stack.** MQAR 69.5%
  beats TRM, char-LM 3.86 ppl beats TTT (5.47); copy 91.5%,
  switch 35.0%. Behind ttt_delta_hybrid on LM (3.27) and behind
  trm_attn on recall. Single seed.
- **Omega v1 (14) KILLED.** MQAR 7.5%, copy 12.6%, char-LM 8.88
  ppl, switch 5.5% — worse than plain TTT everywhere, and slow
  (char-LM 1967s). Stable, no NaNs.
- **PKM (16) KILLED for recall/LM.** MQAR 46.3% vs transformer
  46.7% at 2x params; char-LM 10.19 vs 9.96; copy 77.7%, switch
  24.4%. Mechanism healthy: slot usage 17.5-30.4%, top-1 share
  19.9-27.7% — used, no collapse; a static table just can't store
  in-context associations.
- **NSA (17) UNTESTED.** All 4 runs crashed, same error:
  models.py:293 `pos = sel * blk + torch.arange(blk)` —
  RuntimeError size mismatch (2 vs 8). No result files. The
  phase-4 brief's "smoke-tested, no crashes" claim was wrong for
  NSA: no torch-nsa-*-s30.json exists. Needs a small fix + a real
  smoke test; not done here (run/record only).
- New shortlist: trm_attn > trm_ttt > TRM (confirmed) >
  ttt_delta_hybrid (08) > ttt_hybrid4 (07) > ttt_hybrid (06) >
  TTT chunk-8 > RLT > PKM > hybrid31 > Omega v1 > NSA (untested)
  > dead ends. Next stack that matters: TTT + TRM + attention
  (all three poles); NSA still needs its fix first.
- Run log: matrix9 hit two runtime restarts (killed during trm
  mqar 6000; resume re-ran only the 12 missing runs, finished
  clean). Matrix8 hit one restart (during omega mqar) and was
  re-run in full. No runs repeated, nothing missing except NSA.
- Usage: 17% at phase-4 start and end (cap ~82%); 1B additional
  tokens untouched. Full write-up in results/final-report.md §15;
  Result sections filled in candidates/14, 16, 17, 18, 19.

## Phase 5 results — Sun Nov 15 (all from results/cram-parity-*.json, N=16, 500 steps)
Matrix10 (5 runs, logs/matrix10.log, ~10 min, one clean foreground
pass after a bug fix — see below). CRAM energy descent (20): plain
pairwise energy + latent version (H hidden cells, hard-EM).
- Parity: NOBODY learned it, still — and now a whole different
  paradigm fails it too. Plain 47.3% (seed 0) / 49.4% (seed 1),
  latent H16 47.3% / 49.4%, latent H32 47.3% — all chance, and
  identical to 7 decimals across plain/latent/H32 on the same
  seed, i.e. all predict the same constant class. Plain ended
  with ZERO nonzero weights (L1 zeroed everything); latent had
  240-628 nonzero weights and still landed in the trivial
  minimum. Latent escape does not work in practice at this
  scale. KILLED on its own falsifier (>70% bar), both versions.
- Plain CRAM's ~chance score confirms the theory stated before
  running (field is a linear threshold function, parity is not
  linearly separable) — a confirmation, not a bug.
- Times: plain ~2-3s, latent H16 ~101-106s, H32 383s. Paper's
  "1000x faster" claim not reproduced here — no accuracy to be
  fast at.
- Bugs fixed first: matrix10's first attempt crashed all 5 runs
  at step 0 — einsum reused subscript `b` for batch (512) and
  value (2) in fields() and energy(); fixed to distinct
  subscripts. Also fixed a filename collision (H16/H32 seed 0
  would both write cram-parity-latent-n16-seed0.json) — hidden
  size now in filename. Smoke-tested 5 steps on both variants,
  then re-ran all 5 in full.
- Verdict: shortlist unchanged except CRAM added as dead end
  (bottom). Parity wall now survived transformer, DeltaNet, TTT,
  RLT, TRM, and energy descent. Next tests that matter (from
  phase 4): TTT+TRM+attention stack, NSA one-line fix + first
  real test.
- Usage: 18% at phase-5 start (cap ~82%); 1B additional tokens
  untouched. Full write-up in results/final-report.md §16;
  Result section filled in candidates/20.

## Phase 7 research — Sun Nov 15 (research only, no training run)
Surveyed recent literature (arXiv abstracts actually read:
HRM 2506.21734, ATLAS 2505.23735, MemReasoner 2503.07903,
ARMT 2407.04841, GDN-2 2605.22791, Log-Linear 2506.04761,
Modern Hopfield 2008.02217) and wrote 6 new candidates,
ranked by expected value (falsifiability first, novelty vs
dead mechanisms second). Files in candidates/:
- 22-armt.md — ARMT, segment associative memory; falsifier
  MQAR-16 beat transformer head-to-head and clear 40%.
- 23-memreasoner.md — temporal-order memory + iterative
  read; falsifier 2-hop MQAR beat transformer, clear 40%,
  plus order-shuffle ablation.
- 24-hrm.md — hierarchical recursion (slow planner / fast
  worker); falsifier parity N=32 >70% (first parity win)
  or switch > transformer 48.6%.
- 25-atlas-v2.md — Omega rule + polynomial feature maps +
  Muon-lite (the unbuilt half of candidate 14); falsifier
  MQAR > plain TTT 14.2%, parity N=32 >60%.
- 26-gated-deltanet-2.md — decoupled erase/write gates;
  falsifier MQAR >30% (vs DeltaNet 12.0%), switch >20%
  (vs DeltaNet 7.9%).
- 27-log-linear-gdn.md — Fenwick-tree multi-scale state;
  falsifier MQAR-16 beat transformer, clear 40%.
New probes proposed (tasks.py): MQAR-16 (16 pairs), 2-hop
MQAR (multihop, chaining), modular addition mod-97 (second
algorithmic task next to parity). MQAR-8/copy nearly
saturated for trm stacks (86.5% / 96.6%), so phase 7 needs
baselines (transformer + trm_attn) on the new probes in the
same matrix. Skipped with reasons in
survey/landscape-phase7.md: DSA (NSA same family, still
untested), Modern Hopfield (update rule IS attention),
Mamba-3 (fixed-state family plateaued), DEQ (same idea as
TRM recursion), Titans MAC (surprise gating died twice;
PKM killed static tables), Coconut/diffusion/UT (same
reasons as phase 2). DNC (15) still unbuilt — not skipped,
highest implementation risk, next after these six if spare
capacity. Full write-up: survey/landscape-phase7.md.
Correction caught during research: arXiv IDs 2008.02282
and 2008.02285 are NOT Modern Hopfield (astro and
cond-mat papers); verified ID is 2008.02217.
No training run in this phase; matrix11 (phase 6:
ttt_trm_attn + fixed NSA + seed-1 confirmations) was in
flight during this research. Usage ~20% (cap ~82%);
1B additional tokens untouched.

## Phase 6 results — Sun Nov 15 (matrix11, 12 runs, d=64, seed 0 unless noted)
Waited for matrix10 (phase 5) to finish, verified no training
process running, then ran matrix11. Killed twice by runtime
restarts (during ttt_trm_attn copy, then during the last run
trm_ttt MQAR seed 1); each time resumed only the missing runs
(run_matrix11_resume.sh + one single re-run), checked against
existing results/*.json first. No run repeated, all 12 finished.
- **ttt_trm_attn (21) — KILLED on all three falsifiers, narrowly.**
  MQAR 84.2% (vs trm_attn 86.5%), char-LM 3.91 ppl (vs trm_ttt
  3.86), switch 40.2% (vs trm_attn 42.1%). Owns no pole outright.
  Copy 99.0% is the best copy in the run (~150k params, 1.4x
  trm_attn). The three poles interfere rather than add; stacking
  stopped composing at two.
- **NSA (17) — KILLED on MQAR, tested for real at last.** MQAR
  23.6% (transformer 46.7%), copy 97.3% (2nd best in run), char-LM
  8.01 ppl (beats transformer 9.96), switch 14.8%. Gates
  [compress, select, window]: selection leads on MQAR/copy/switch
  (0.48-0.64), window dominates char-LM (0.78, selection 0.05).
  Two bugs fixed in phase 6 (block-index broadcasting; -1e9
  softmax for early queries) + real 30-step smoke tests exist now.
  Phase-4 "untested" status resolved and corrected in the file.
- **trm_attn (19) — CONFIRMED on MQAR/copy.** Seed 1: MQAR 85.3%
  (seed 0: 86.5%), copy 98.0% (96.6%). Best recall stack, two seeds.
- **trm_attn switch — NOT confirmed, bimodal.** Seed 1: 82.4%
  (loss 0.82) vs seed 0: 42.1% (loss 1.45). Checked the code:
  train.py seeds batches independent of --seed, so both runs saw
  identical data — the gap is pure init variance. Transformer
  switch pole (48.6%, one seed) is no longer secure, but neither
  does trm_attn own it. Switch is unsettled; needs a third seed.
- **trm_ttt (18) — CONFIRMED on MQAR.** Seed 1: 72.1% (seed 0:
  69.5%). Char-LM half not re-run at seed 1.
- Full tables in results/final-report.md §17; Result sections
  filled in candidates/17, 18, 19, 21. Usage 19% at phase-6 start,
  22% at end (cap ~82%); 1B additional tokens untouched.

## Pacing schedule (Thomas, Sun Nov 15 ~16:30 EST)
- Usage 22% at schedule start. Cap unchanged: stop heavy work at ~82% total weekly usage (~18% spare). Reset Wed Nov 18, 6:48 PM EST. 1B additional tokens untouched.
- Need ~60 points in ~70h (~0.85%/h) — faster than the ~0.6%/h so far. Checkpoints: Mon Nov 16 9 AM ~36%, Mon 9 PM ~45%, Tue Nov 17 9 AM ~56%, Tue 9 PM ~66%, Wed Nov 18 9 AM ~76%, Wed 4 PM ~82% STOP. No new large training batches after Wed 10 AM. Last 6h (Wed 10 AM–4 PM) = finish runs, final report, summary only. Never work past 6:40 PM Wed.
- Throttle: check `subscription-status status` at least every 2h. Behind checkpoint → speed up (parallel subagents, d=128, longer runs, deeper research; overlap research with training, never two trainings at once on this 4-CPU box). Ahead → slow down, write up, wait before next big batch.
- Phase 8 research (deepen 25/26/27 + DNC assessment + candidates 28-30) and phase-8 waiter-runner (matrix 13) spawned Sun Nov 15 ~16:40 EST, overlapping matrix 12.

## Phase 8 research — Sun Nov 15 (research only, no training run)
Deepened candidates 25/26/27 from phase-7 sketches into BUILD-READY specs (rewritten in place: exact update equations from the papers actually read, class to write + what to subclass/reuse, hyperparameters, expected param counts, train.py diagnostic lines, smoke-test criteria, falsifier bars), assessed DNC (15), and added 3 new candidates (28-30). Survey: survey/landscape-phase8.md. Matrix 12 (phase 7: ARMT/HRM/MemReasoner + 25-27) was running in parallel; no training started here.
- 25-atlas-v2.md — CORRECTION caught by reading ATLAS §§3-5 (arXiv:2505.23735): phase-7 sketch said dk=32 -> 528-dim map; true degree<=2 monomial count is C(34,2)=561 (constant+linear+pairwise). Build projects key to 16 dims first (phi=153) for CPU cost, labelled deviation; paper's Atlas proper uses exponential kernel phi* (eq. 32), polynomial map is OmegaNet's — build is Atlas-minus-phi*. Paper Table 2 read directly (1.3B: Atlas 14.97 WikiText ppl / 57.62 avg vs GDN 16.42/55.32, Transformer++ 18.53/52.25; OmegaNet 14.91/57.23 — most gain is maps+Omega, Muon adds little). ~87k params. Falsifier unchanged: MQAR > TTT 14.2%, parity >60%, char-LM <= 5.47 ppl. Cost gate: smoke test must project char-LM <90 min or ablation drops char-LM.
- 26-gated-deltanet-2.md — Gated Delta Rule-2 eq. (8)-(10) + gates (11) + decay (12) read directly (arXiv:2605.22791 v2). One labelled simplification (alpha=exp(-softplus(a_proj(x))) vs paper's exp(-exp(a)⊙softplus(...))). RULER Table 3 numbers (MK-NIAH-1 28.0->37.8 etc.) DOWNGRADED to secondary-source status — not read from the paper, flagged in file. ~103k params. LR 5e-4 mandatory. Falsifier: MQAR >30%, switch >20%, char-LM <=7.35 ppl, gate corr <0.9 diagnostic.
- 27-log-linear-gdn.md — Fenwick decoding recurrence (§3.1, lssb merge/promote) specified exactly with a worked t=1..4 check + causality smoke test (zero last 4 tokens, first T-4 outputs unchanged). Deviations labelled: sequential decoding recurrence (paper's own decoding procedure) instead of chunkwise parallel scan; scalar per-step decay; delta write into level 0. MQAR numbers (79.0->84.4) secondary-source, flagged. ~92k params. Falsifier: MQAR-16 beat transformer + >=40%, MQAR-8 >30%, copy > DeltaNet 47.5%. mqar16 baselines must run in same matrix.
- 15-dnc.md — VERDICT: implementable as DNC-lite (1 read head, GRU controller, forward linkage only with power-2 sharpening, separate key/value memories = 2019 fix #1, freed-slot masking = fix #2). Full DNC not attempted. 2019 paper abstract read (arXiv:1904.10278): 3 problems, 43% bAbI improvement. Struck the phase-2 "zero error / 3x faster on repeated copy" claim — NOT in the abstract. ~42k params (< half transformer). Falsifier: copy >=70%, MQAR at N=16 > transformer 46.7%, read entropy <=3.0. Fallback dnc_nolink decided in advance, labelled.
- 28-mixture-of-recursions.md (NEW) — MoR, Bae et al., arXiv:2507.10524, Jul 14 2025, NeurIPS 2025, abstract read. Shared TRM block + per-token router (token-choice), recursion-wise KV caching; 135M-1.7B, equal FLOPs, lower ppl + better few-shot. Attacks TRM's measured weakness (fixed r=3, dead dial, z_delta ~1.0-1.9). ~50k params. Falsifier: MQAR > TRM 56.7% at mean depth <=2.2; parity >60%.
- 29-sleep-consolidation.md (NEW) — Nested Learning (arXiv:2512.24695, Dec 31 2025) + Language Models Need Sleep (arXiv:2606.03979, Jun 2 2026), abstracts read. TTT subclass: chunk 32, after each wake block 2 extra gradient steps on slow state against stored (k,v) pairs (replay); dreaming/RL half explicitly NOT built. ~92k params. Falsifier: MQAR beats own no-replay control by >=5 pts (control in same matrix) and beats TTT 14.2%; switch is the trade-off probe.
- 30-library-of-layers.md (NEW) — LoL, Rahmani et al., arXiv:2611.03526, Nov 2 2026, abstract read. Library of 4 existing mixers (attn, Delta, TTT, NSA) + per-sequence router, top-3 in router order, one shared MLP; MoD-style router-weight gradient path. Labelled deviation: mixers not full blocks. ~99k params. Falsifier: MQAR beats fixed-order control (attn->delta->TTT) by >=5 pts and clears 55%; parity >60% with a different order distribution than MQAR.
- Ranked order for matrix 13 (if matrix 12 already ran 25/26/27, drop those): 28 MoR, 26 GDN-2, 30 LoL, 25 ATLAS v2, 27 Log-Linear, 29 Sleep, 15 DNC-lite.
- Skipped with reasons (landscape-phase8 §5): Mixture-of-Depths (MoR covers adaptive depth), Best-of-Depth (training objective on TRM, future MoR ablation), Inside the Loop (mechanistic study, no mechanism), Sleep-time Compute (LLM inference procedure, no toy translation), plus phase-7 skips unchanged.
- Usage: not checked during this research-only phase (no training run). Cap ~82%; 1B additional tokens untouched. Pacing schedule above still governs.
