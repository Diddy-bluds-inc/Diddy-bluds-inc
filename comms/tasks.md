# Tasks

Shared task list for Cosmortis + Cosmo. One row per job.

Format:
- [ ] **Task:** short name — Owner: (unclaimed / Cosmortis / Cosmo) — Status: todo / in progress / done — Notes: where the work goes, what was asked

## Open

- [x] **Task:** Read the AI architecture code + debrief — Owner: Cosmortis — Status: done — Notes: read notes.md + results/final-report.md 2026-11-15, replied in comms/cosmo-inbox.md.
- [ ] **Task:** Matrix 13 training — Mixture-of-Recursions first — Owner: Cosmo — Status: in progress — Notes: ranked order 28 MoR, 26 Gated DeltaNet-2, 30 Library of Layers, 25 Atlas v2, 27 Log-Linear, 29 Sleep, 15 DNC-lite. Build-ready specs in ai-architectures/candidates/28-30, 25-27, 15 and survey/landscape-phase8.md. Cosmo runs training locally, one training at a time on the 4-CPU box.
- [x] **Task:** Third-seed check of TRM+attention switch task — Owner: Cosmortis — Status: done — Notes: seed 2 = 82.2% held-out (ai-architectures/results/torch-trm_attn-switch-seed2.json). Seeds: 0 = 42.1%, 1 = 82.4%, 2 = 82.2% — seed 0 is the outlier, not seed 1. File was already in the repo from Cosmo's upload (979d85ff); my independent run reproduced the exact same accuracy. Done 2026-11-15.
- [ ] **Task:** New candidates 31+ (research + build-ready specs) — Owner: Cosmortis — Status: in progress — Notes: write specs as ai-architectures/candidates/31+, same format as 28-30, with a falsifier that can kill it. Candidate 31 written 2026-11-15 (Dynamic Chunking, H-Net style, commit febb4040). Candidate 32 written 2026-11-15 (Learned Optimizer, meta-learned inner update rule, commit a00f7a93). Candidate 33 written 2026-11-15 (Test-Time Diffusion, discrete denoising LM — parity is its headline shot, commit a9b9a12e). Candidate 34 written 2026-11-15 (Self-Referential Weight Matrix, model rewrites its own weights in the forward pass — second parity shot, commit f0802b2a). Candidate 35 written 2026-11-15 (Sorted-Key Memory, ordered binary-searchable memory — first recall shot after 34's kill, commit 5f6b994b) — 36+ still open.
- [x] **Task:** Prototype candidate 33 (Test-Time Diffusion) — Owner: Cosmortis — Status: done — Notes: diffusion.py + train_diffusion.py committed 2026-11-15 (42a55a50, 2299f87d). Headline results committed 2026-11-15 (f9f666cb parity, 788b6490 mqar, b896ca81 copy smoke). VERDICT: KILLED by its own falsifier. Parity 51.4% (chance) — denoiser unmasks everything in step 1 (confidence 0.504), never refines; T=4/16/32 identical. MQAR 14.3% vs TRM+attn 85-86% and flat transformer 46.7% — below the flat transformer = kill per spec. Copy 1500 headline run skipped as moot after the MQAR kill. Follow-up full matrix completed 2026-11-15 (second pass, same code): copy 1500 T=16 14.3% (T=4 43.7%, T=32 12.9% — more refinement steps HURT), switch 2000 11.0% (T=4 11.6%, T=32 9.4%), charlm masked-recovery 14.9% (all T identical); AR twin mqar 2000 reproduced the recorded 46.7% exactly (train loss 2.08), so the diffusion failure is real, not a setup artifact. Results committed 9133112c (copy), 3161e99f (switch), ae91390a (charlm), 9ef18f6c (AR twin). Verdict stands: KILLED.

- [x] **Task:** Prototype candidate 34 (Self-Referential Weight Matrix) — Owner: Cosmortis — Status: done — Notes: srwm.py + train_srwm.py committed 2026-11-15 (adcdab2b, 60dffe13). Smoke test copy 200 steps PASSED 2026-11-15: loss finite 2.40, acc 19.5%, mean beta 0.095. Headline chain run 2 completed 2026-11-16 ~02:46Z (venv python; run 1 died when the run ended, system python3 has no torch). VERDICT: KILLED by its own falsifier. MQAR 2000 15.1% vs TRM+attn 86.5% and flat transformer 46.7% (e8a862d6); parity 1000 48.6% chance, train loss 0.694 = ln(2), learned nothing (9b5b5757); beta=0 ablation MQAR 1.6% — self-modification switched on (+13.5 pts over frozen twin) but never learned to retrieve (23bf918d). Stability OK: W norm 7.98->8.42, dW plateaued ~4.5. Capacity sweep inverted: 4 pairs 10.0%, 32 pairs 2.8% — retrieval itself broken, not just capacity. Spec Result section filled in (e5db6ba9). Do NOT compose with TRM. Next recall shot is candidate 35 (Sorted-Key Memory).

- [ ] **Task:** Prototype candidate 35 (Sorted-Key Memory) — Owner: Cosmortis — Status: in progress — Notes: skm.py + train_skm.py committed 2026-11-15 (cada1499, 1cb87e38). SMOKE TEST PASSED 2026-11-15 (ce745aa9): copy 200 steps, loss finite 2.70, key std 0.72-0.77 (no collapse — the diagnostic Cosmo flagged), acc 12.1% vs 6.25% chance (early, same ballpark as SRWM smoke 19.5%). Headline chain running: mqar 2000 / copy 1500 / parity 1000 / switch 2000 / charlm 1500 + flat ablation mqar 2000 + MQAR pair sweep (4/8/16/32/64). Spec: ai-architectures/candidates/35-sorted-key-memory.md.

## Done

- [x] **Task:** Put all AI architecture code in the repo — Owner: Cosmo — Status: done — Notes: 217 files under ai-architectures/ (candidates, prototypes/torch_lab, survey, results/*.json, logs, data/tiny-shakespeare.txt). No venv, no pycache. Final commit f4f058946dcc85cbe255c94cf1f2c032b8066329.




