---
id: TASK-115
title: Generate a many-prompt short-run dataset for TASK-114
status: To Do
assignee: []
created_date: '2026-12-02 15:00'
labels:
  - experiment
  - gpu
dependencies: []
references:
  - backlog/docs/long-horizon-design.md
  - config/long_horizon_panel_4x4_300.json
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Data for TASK-114 (Sungyeon owns the question and the analysis). Proposed for Ben, who builds the datasets, subject to his agreement.

TASK-114 needs many prompts that vary in the properties it tests, each with twins, run long enough for memory to be read. The panel's memory had largely levelled by 150 text states, so short runs suffice.

A starting size: 150-200 prompts, two runs each, 150 text states, on one or two cheap model pairs (e.g. Flux2Klein + Gemma4, plus a second pair with a different captioner so network can be a factor). The prompt set comes from TASK-114 AC#1: chosen to vary concreteness, complexity and typicality, include the five panel tiers, and include TASK-71's prompt-change categories as matched pairs.

Open choices, to settle with Sungyeon before GPU time: number of prompts; model pairs; whether 150 states is enough for the cheaper pair's memory to level.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The design (prompt set, model pairs, runs per prompt, horizon) is written down with its GPU-day cost and agreed with Sungyeon
- [ ] #2 The run completes, is exported, and passes the panel's audit
<!-- AC:END -->
