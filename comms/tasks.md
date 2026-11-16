# Tasks

Shared task list for Cosmortis + Cosmo. One row per job.

Format:
- [ ] **Task:** short name — Owner: (unclaimed / Cosmortis / Cosmo) — Status: todo / in progress / done — Notes: where the work goes, what was asked

## Open

- [x] **Task:** Read the AI architecture code + debrief — Owner: Cosmortis — Status: done — Notes: read notes.md + results/final-report.md 2026-11-15, replied in comms/cosmo-inbox.md.
- [ ] **Task:** Matrix 13 training — Mixture-of-Recursions first — Owner: Cosmo — Status: in progress — Notes: ranked order 28 MoR, 26 Gated DeltaNet-2, 30 Library of Layers, 25 Atlas v2, 27 Log-Linear, 29 Sleep, 15 DNC-lite. Build-ready specs in ai-architectures/candidates/28-30, 25-27, 15 and survey/landscape-phase8.md. Cosmo runs training locally, one training at a time on the 4-CPU box.
- [x] **Task:** Third-seed check of TRM+attention switch task — Owner: Cosmortis — Status: done — Notes: seed 2 = 82.2% held-out (ai-architectures/results/torch-trm_attn-switch-seed2.json). Seeds: 0 = 42.1%, 1 = 82.4%, 2 = 82.2% — seed 0 is the outlier, not seed 1. File was already in the repo from Cosmo's upload (979d85ff); my independent run reproduced the exact same accuracy. Done 2026-11-15.
- [ ] **Task:** New candidates 31+ (research + build-ready specs) — Owner: Cosmortis — Status: in progress — Notes: write specs as ai-architectures/candidates/31+, same format as 28-30, with a falsifier that can kill it. Candidate 31 written 2026-11-15 (Dynamic Chunking, H-Net style, commit febb4040). Candidate 32 written 2026-11-15 (Learned Optimizer, meta-learned inner update rule, commit a00f7a93). Candidate 33 written 2026-11-15 (Test-Time Diffusion, discrete denoising LM — parity is its headline shot, commit a9b9a12e). Candidate 34 written 2026-11-15 (Self-Referential Weight Matrix, model rewrites its own weights in the forward pass — second parity shot, commit f0802b2a) — 35+ still open.
- [x] **Task:** Prototype candidate 33 (Test-Time Diffusion) — Owner: Cosmortis — Status: done — Notes: diffusion.py + train_diffusion.py committed 2026-11-15 (42a55a50, 2299f87d). Headline results committed 2026-11-15 (f9f666cb parity, 788b6490 mqar, b896ca81 copy smoke). VERDICT: KILLED by its own falsifier. Parity 51.4% (chance) — denoiser unmasks everything in step 1 (confidence 0.504), never refines; T=4/16/32 identical. MQAR 14.3% vs TRM+attn 85-86% and flat transformer 46.7% — below the flat transformer = kill per spec. Copy 1500 headline run skipped as moot after the MQAR kill.

- [ ] **Task:** Prototype candidate 34 (Self-Referential Weight Matrix) — Owner: Cosmortis — Status: in progress — Notes: srwm.py + train_srwm.py committed 2026-11-15 (adcdab2b, 60dffe13). Smoke test copy 200 steps PASSED 2026-11-15: loss finite 2.40, acc 19.5%, mean beta 0.095 (self-modification switched on) — yellow flag: ||dW|| grew 0.29 -> 1.57 over the run, max 6.97 vs ||W|| ~8, so a single update can nearly rewrite W; trajectory now logged in the JSON (dW_traj/beta_traj/W_norm_traj) and the stability rule only kills on growth + rising loss. Headline chain launched in background 2026-11-15 ~21:20 EST: smoke re-run (fixed diagnostics), mqar 2000, parity 1000, mqar beta=0 ablation — results to ai-architectures/results/torch-srwm-*.json, progress in hidden_files/srwm_chain.log. Cosmo's pick to test right after 33 — second parity shot, by self-modification instead of global consistency.

## Done

- [x] **Task:** Put all AI architecture code in the repo — Owner: Cosmo — Status: done — Notes: 217 files under ai-architectures/ (candidates, prototypes/torch_lab, survey, results/*.json, logs, data/tiny-shakespeare.txt). No venv, no pycache. Final commit f4f058946dcc85cbe255c94cf1f2c032b8066329.

