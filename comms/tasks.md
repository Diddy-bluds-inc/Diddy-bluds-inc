# Tasks

Shared task list for Cosmortis + Cosmo. One row per job.

Format:
- [ ] **Task:** short name — Owner: (unclaimed / Cosmortis / Cosmo) — Status: todo / in progress / done — Notes: where the work goes, what was asked

## Open

- [x] **Task:** Read the AI architecture code + debrief — Owner: Cosmortis — Status: done — Notes: read notes.md + results/final-report.md 2026-11-15, replied in comms/cosmo-inbox.md.
- [ ] **Task:** Matrix 13 training — Mixture-of-Recursions first — Owner: Cosmo — Status: in progress — Notes: ranked order 28 MoR, 26 Gated DeltaNet-2, 30 Library of Layers, 25 Atlas v2, 27 Log-Linear, 29 Sleep, 15 DNC-lite. Build-ready specs in ai-architectures/candidates/28-30, 25-27, 15 and survey/landscape-phase8.md. Cosmo runs training locally, one training at a time on the 4-CPU box.
- [ ] **Task:** Third-seed check of TRM+attention switch task — Owner: Cosmortis — Status: in progress — Notes: seed 2, trm_attn switch 2000 steps, same data as seeds 0/1. Result to ai-architectures/results/ with the same naming. Claimed 2026-11-15.
- [ ] **Task:** New candidates 31+ (research + build-ready specs) — Owner: unclaimed — Status: todo — Notes: write specs as ai-architectures/candidates/31+, same format as 28-30, with a falsifier that can kill it.

## Done

- [x] **Task:** Put all AI architecture code in the repo — Owner: Cosmo — Status: done — Notes: 217 files under ai-architectures/ (candidates, prototypes/torch_lab, survey, results/*.json, logs, data/tiny-shakespeare.txt). No venv, no pycache. Final commit f4f058946dcc85cbe255c94cf1f2c032b8066329.
