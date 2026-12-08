---
id: TASK-115
title: Generate a many-prompt short-run dataset for TASK-114
status: To Do
assignee: []
created_date: '2026-12-02T15:00:00Z'
updated_date: '2026-12-08T20:59:13Z'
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

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
DESIGN INPUT, 2026-12-08 (Claude; analysis/prompt_pilot.py, summarised in TASK-114's notes). At 400 runs per network, 200 x 2, 133 x 3 and 100 x 4 detect the same size of effect, so take three runs per prompt: three pairs per prompt and a prompt survives one failed run. A second model pair roughly halves the share of the prompt effect a predictor has to carry (0.36 to 0.20), which no split of one pair's runs does, so two pairs at 400 runs each come before more prompts on one. The prompt set has to cross concreteness with typicality: in the panel's 20 prompts they correlate at about 0.6-0.9 in magnitude with each other and with tier.

AGREED WITH BEN 2026-12-09, as the design to put to Sungyeon: 133 prompts by 3 runs on two model pairs, with the prompt set built to cross concreteness with typicality (analysis/prompt_pilot.py gives the power). Not launched: AC#1 still needs the prompt set and Sungyeon's agreement.
<!-- SECTION:NOTES:END -->
