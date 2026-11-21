# Matrix 31 — the scale-failure inquest (DESIGNED Nov 21, 2026; B1 + 95 LAUNCHED)

> Matrix 30 closed with 94 FAIL (val 3.93) and 97 FAIL (val 3.51) at
> d=1536 against the 1.810 bar (88's d=192 number). Two things failed
> together: the stack loses a whole layer at d=1536 (layer0 mean depth
> 0.0 in both runs, alive at d=128/d=192) and the LM improves with
> steps far too slowly to reach the small-model bar. This matrix does
> NOT run more steps of the same thing. It asks three questions, in
> order: (1) is 3.51 even bad at matched scale; (2) do the exact legs
> hold at width; (3) is there a genuinely different recall mechanism
> left unbuilt. Built ONLY from open threads — no 98+ numbers (those
> belong to the survey researcher in parallel).
>
> Design: `scripts/matrix-specs/matrix31.spec`. Claimed in
> `comms/tasks.md` Nov 21, 2026 (Cosmo). Standing rule (Thomas, Nov
> 20): fire off new matrices without asking first.

## B1 — matched ~99M transformer baseline on WT2 (BASELINE leg, not a candidate)
**Verdict: NOT RUN YET — kernel pushed Nov 21, awaiting completion.**
Transformer d=1984 = 99,101,953 params (verified by construction),
100.5% of 85's 98,595,626 at d=1536 — inside the ±1% matched-params
discipline. 3000 steps, seed 0, AdamW lr 2e-3, WT2, Kaggle T4 TF32
off. Kernel `arch-transformer-wt2-d1984` (dir
`kaggle/kernel-transformer-wt2-d1984`), pushed with `--no-dataset`.
Decision rule (stated before running): transformer-99M val < 3.51 =
85 loses at matched scale, scale-up dead as a win; val > 3.51 = 85
still wins at matched scale, 96 re-opens. Result file when it lands:
`results/torch-transformer-charlm-d1984-wt2.json`.

## Candidate 95 — joint guard at d=512 (the scale guard)
**Verdict: RUNNING — smoke launched Nov 21 on local CPU.**
85 joint, d=512, 2000 steps, seed 1, local CPU, 59 falsifier
verbatim. Bars: rcopy ≥ 90% AND MQAR > 46.7% AND parity 100% at
16/32/64 AND sweep ≥ 40% at 64 AND ablations clean. Projected
~6–7h. Log: `logs/comp85-joint-d512-seed1.log`. If it PASSES, the
scale failure is LM-recipe only; if it FAILS, the failure has an
exact-leg component too. Result file when it lands:
`results/torch-comp85-joint-d512-seed1.json`.

## Candidate 84 — graph random-walk memory (QUEUED behind 95)
**Verdict: NOT BUILT YET — builds after 95 finishes (one local
training at a time).**
New model `graph_walk.py` + trainer on the `train.py` path, multihop
(2-hop MQAR) harness from matrix 17. Bars (spec, stated before
running): 2-hop MQAR beats the 1-step read baseline on the SAME
2-hop task by ≥ 5 pts AND single-hop MQAR ≥ 86.5% AND edges
non-degenerate AND hop-2 visits non-trivial. 2-hop does not beat
1-step, or single-hop below the bar = KILLED. Seed 1 only if seed 0
passes. Smoke first (200 steps MQAR + 200 steps 2-hop, seed 0;
degenerate graph at smoke = fix the build, do not burn the
headline). See `candidates/84-graph-random-walk-memory.md`. Result
files when they land: `results/torch-grwm-{mqar,mqar2hop}.json`.

## Candidate 96 — 85 at d=1536 on WT-103 (still BLOCKED)
Stays blocked unless B1 re-opens the scale-up (transformer-99M val
> 3.51). No new candidate numbers are taken in this matrix; any
retune discussion goes to the parent.

## Matrix 31 status
B1 kernel pushed, awaiting completion. 95 smoke running on local
CPU. 84 queued behind 95. 96 BLOCKED.
