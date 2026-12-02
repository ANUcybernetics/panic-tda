---
id: TASK-113
title: 'Generate the ablation arms for TASK-112: fixed seed, history and caption length'
status: To Do
assignee: []
created_date: '2026-12-02 15:00'
labels:
  - experiment
  - gpu
dependencies: []
references:
  - backlog/docs/long-follow-up-design.md
  - lib/panic_tda/engine/run_executor.ex
  - lib/panic_tda/models/genai.ex
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Data for TASK-112 (Sungyeon owns the question and the analysis). Proposed for Ben, who builds the datasets, subject to his agreement. The text-only arm is TASK-111; this task covers the arms that keep the image step.

Three arms, each changing one thing from the follow-up (experiment 01a10613):
- Fixed seed: the text-to-image seed is the same at every step of a run. Twins then need different fixed seeds, or the same seed and slightly different prompts for the sensitivity runs (TASK-112 AC#3).
- History: the captioner is given the last k images (or captions) of its own run. Needs a captioner that takes several images; k to be chosen.
- Caption length: two or three caption length limits. This deliberately departs from decision-01, which lets every output run to its natural length, so the limits and how they are imposed (instruction or token cap) need choosing with care; padding is a perturbation in T2I text encoders (Toker et al. 2025).

A cheap model pair keeps the cost down, e.g. Flux2Klein + Gemma4, which the follow-up already ran (a cell of 40 runs to 1,000 text states took two to four days). Prompts, runs per prompt and horizon should match the follow-up where the arm allows, so TASK-112 can compare directly.

Open choices, to settle with Sungyeon before GPU time: model pair; k for the history arm; length limits; horizon per arm (a deterministic arm may settle early and need less); the prompt variants for the sensitivity runs.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The design (model pair, arms, prompts, runs per prompt, horizon, k, length limits) is written down with its GPU-day cost and agreed with Sungyeon
- [ ] #2 The pipeline supports a fixed seed per run and a captioner that sees history, with tests, and records every seed
- [ ] #3 Each arm runs to completion, is exported, and passes the audit the follow-up passed
<!-- AC:END -->
