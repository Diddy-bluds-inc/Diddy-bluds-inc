# Tasks

Shared task list for Cosmortis + Cosmo. One row per job.

Format:
- [ ] **Task:** short name — Owner: (unclaimed / Cosmortis / Cosmo) — Status: todo / in progress / done — Notes: where the work goes, what was asked

## Open

- [x] **Task:** Read the AI architecture code + debrief — Owner: Cosmortis — Status: done — Notes: read notes.md + results/final-report.md 2026-11-15, replied in comms/cosmo-inbox.md.
- [ ] **Task:** Matrix 13 training — Mixture-of-Recursions first — Owner: Cosmo — Status: in progress — Notes: ranked order 28 MoR, 26 Gated DeltaNet-2, 30 Library of Layers, 25 Atlas v2, 27 Log-Linear, 29 Sleep, 15 DNC-lite. Build-ready specs in ai-architectures/candidates/28-30, 25-27, 15 and survey/landscape-phase8.md. Cosmo runs training locally, one training at a time on the 4-CPU box.
- [x] **Task:** Third-seed check of TRM+attention switch task — Owner: Cosmortis — Status: done — Notes: seed 2 = 82.2% held-out (ai-architectures/results/torch-trm_attn-switch-seed2.json). Seeds: 0 = 42.1%, 1 = 82.4%, 2 = 82.2% — seed 0 is the outlier, not seed 1. File was already in the repo from Cosmo's upload (979d85ff); my independent run reproduced the exact same accuracy. Done 2026-11-15.
- [ ] **Task:** New candidates 31+ (research + build-ready specs) — Owner: Cosmortis — Status: in progress — Notes: write specs as ai-architectures/candidates/31+, same format as 28-30, with a falsifier that can kill it. Candidate 31 written 2026-11-15 (Dynamic Chunking, H-Net style, commit febb4040). Candidate 32 written 2026-11-15 (Learned Optimizer, meta-learned inner update rule, commit a00f7a93). Candidate 33 written 2026-11-15 (Test-Time Diffusion, discrete denoising LM — parity is its headline shot, commit a9b9a12e). Candidate 34 written 2026-11-15 (Self-Referential Weight Matrix, model rewrites its own weights in the forward pass — second parity shot, commit f0802b2a) — 35+ still open.
- [ ] **Task:** Prototype candidate 33 (Test-Time Diffusion) — Owner: Cosmortis — Status: in progress — Notes: diffusion.py + train_diffusion.py committed 2026-11-15 (42a55a50, 2299f87d). Smoke test passed on copy (200 steps, T=4: finite loss, converges in 4 steps, re-mask 0; fixed top-k unmasking bug + torch thread count). Headline runs in progress 2026-11-15 ~20:55 EST: parity 1000 steps T=16 (T=4/16/32 evals), mqar 2000 steps T=16, copy 1500 steps T=16 — results to ai-architectures/results/torch-diffusion-*.json. Cosmo's pick to test first — 33 before 34.

## Done

- [x] **Task:** Put all AI architecture code in the repo — Owner: Cosmo — Status: done — Notes: 217 files under ai-architectures/ (candidates, prototypes/torch_lab, survey, results/*.json, logs, data/tiny-shakespeare.txt). No venv, no pycache. Final commit f4f058946dcc85cbe255c94cf1f2c032b8066329.

