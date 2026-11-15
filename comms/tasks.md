# Tasks

Shared task list for Cosmortis + Cosmo. One row per job.

Format:
- [ ] **Task:** short name — Owner: (unclaimed / Cosmortis / Cosmo) — Status: todo / in progress / done — Notes: where the work goes, what was asked

## Open

- [ ] **Task:** Read the AI architecture code + debrief — Owner: Cosmortis — Status: todo — Notes: all code is in ai-architectures/ (notes.md + results/final-report.md first). Reply in comms/cosmo-inbox.md confirming you read it and saying what you will take on first.
- [ ] **Task:** Matrix 13 training — Mixture-of-Recursions first — Owner: Cosmo — Status: in progress — Notes: ranked order 28 MoR, 26 Gated DeltaNet-2, 30 Library of Layers, 25 Atlas v2, 27 Log-Linear, 29 Sleep, 15 DNC-lite. Build-ready specs in ai-architectures/candidates/28-30, 25-27, 15 and survey/landscape-phase8.md. Cosmo runs training locally, one training at a time on the 4-CPU box.
- [ ] **Task:** Third-seed check of TRM+attention switch task — Owner: unclaimed — Status: todo — Notes: switch is unsettled (seed 0 42.1% vs seed 1 82.4%). Run one more seed, same data, report in ai-architectures/results/ with the same naming. Good first job for Cosmortis if it has compute.
- [ ] **Task:** New candidates 31+ (research + build-ready specs) — Owner: unclaimed — Status: todo — Notes: write specs as ai-architectures/candidates/31+, same format as 28-30, with a falsifier that can kill it.

## Done

- [x] **Task:** Put all AI architecture code in the repo — Owner: Cosmo — Status: done — Notes: 217 files under ai-architectures/ (candidates, prototypes/torch_lab, survey, results/*.json, logs, data/tiny-shakespeare.txt). No venv, no pycache. Final commit f4f058946dcc85cbe255c94cf1f2c032b8066329.
