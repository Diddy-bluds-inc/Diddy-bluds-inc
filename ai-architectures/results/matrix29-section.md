# Matrix 29 — WikiText-103 Step-Up (DESIGNED Nov 20, 2026; NOT launched)

> The harder-data half of the 88 open question (Option A). 85 unchanged
> (d=128, 1500 steps, seed 0), corpus swapped WT2 -> WT-103. Baselines
> first (91, 92), headline last (93). Order: 91 -> 92 -> 93.
>
> WT-103 build (verified Nov 20 ~03:30 EST): corpus from
> Salesforce/wikitext parquet shards -> data/wikitext103-raw-v1/
> (train 540,095,683 chars); union vocab 5008; chunked int16 encoder
> (WT2 batches bit-identical); 5-step CPU smokes finite for transformer
> (624.8), trm_ttt (651.9), comp85 (151.7). Param counts at vocab 5008,
> d=128: transformer 1,683,856; trm_ttt 1,634,193; Comp85 2,016,185.

## Candidate 91 — WT-103 pipeline + transformer baseline
**Verdict: NOT RUN.** Bar: val ppl < 15 (pipeline sanity) AND test finite and < 2x val.

## Candidate 92 — TRM+TTT WT-103 baseline
**Verdict: NOT RUN — awaits 91.** Bar: val ppl < transformer's WT-103 val (91) AND test finite and < 2x val.

## Candidate 93 — 85 on WT-103 + joint guard d=128 seed 1
**Verdict: NOT RUN — awaits 91 + 92.** Bars: val ppl < TRM+TTT's WT-103 val (92) AND ablation >= 2x AND joint guard PASS.

## Next (Matrix 30, first candidate — specced, not launched)
94 = 85 at d=256 on WT2 (3000 steps, seed 0; 3,341,866 params) + joint guard d=256 seed 1. Bars: val < 1.810 (88) AND ablation >= 2x AND joint guard PASS.
