---
id: TASK-115
title: Generate a many-prompt short-run dataset for TASK-114
status: To Do
assignee: []
created_date: '2026-12-02T15:00:00Z'
updated_date: '2026-12-08T03:38:40Z'
labels:
  - experiment
  - gpu
dependencies: []
references:
  - backlog/docs/long-horizon-design.md
  - config/long_horizon_panel_4x4_300.json
  - analysis/follow_up_premises.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Data for TASK-114 (Sungyeon owns the question and the analysis). Proposed for Ben, who builds the datasets, subject to his agreement.

TASK-114 needs many prompts that vary in the properties it tests, each with enough runs for its twin distance to be told from another prompt's. The runs are 150 text states, which measures how much of a prompt is kept early. The follow-up shows memory at 150 is a weak guide to memory at 1,000 (Spearman 0.41 over its 30 prompt-and-network pairs, analysis/follow_up_premises.py), and runs long enough to close that gap are not affordable over hundreds of prompts.

A starting size: 400 runs of 150 text states per model pair, split as TASK-114 AC#1 says. Two hundred prompts by two runs gives one twin pair per prompt, and a hundred prompts by four gives six. Either is 120,000 invocations, three to six GPU-days per pair at the follow-up's step times (a follow-up cell of 80,000 took two to four days). One or two cheap model pairs, e.g. Flux2Klein + Gemma4, plus a second pair with a different captioner so network can be a factor. The prompt set comes from TASK-114 AC#1: chosen to vary concreteness, complexity and typicality, include the five panel tiers, and include TASK-71's prompt-change categories as matched pairs.

Open choices, to settle with Sungyeon before GPU time: number of prompts and runs per prompt; model pairs.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The design (prompt set, model pairs, runs per prompt, horizon) is written down with its GPU-day cost and agreed with Sungyeon
- [ ] #2 The run completes, is exported, and passes the panel's audit
<!-- AC:END -->
