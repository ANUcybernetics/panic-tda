---
id: TASK-115
title: Generate a many-prompt short-run dataset for TASK-114
status: To Do
assignee: []
created_date: '2026-12-02T15:00:00Z'
updated_date: '2026-12-09T12:21:48Z'
labels:
  - experiment
  - gpu
dependencies: []
references:
  - config/long_horizon_panel_4x4_300.json
  - analysis/follow_up_premises.py
  - backlog/docs/research-programme.md
  - backlog/docs/many-prompt-dataset.md
  - analysis/prompt_set.py
  - config/many_prompts_2x133_300.json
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
- [x] #1 The design (prompt set, model pairs, runs per prompt, horizon) is written down with its GPU-day cost and agreed with Sungyeon
- [ ] #2 The run completes, is exported, and passes the panel's audit
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
DESIGN INPUT, 2026-12-08 (Claude; analysis/prompt_pilot.py, summarised in TASK-114's notes). At 400 runs per network, 200 x 2, 133 x 3 and 100 x 4 detect the same size of effect, so take three runs per prompt: three pairs per prompt and a prompt survives one failed run. A second model pair roughly halves the share of the prompt effect a predictor has to carry (0.36 to 0.20), which no split of one pair's runs does, so two pairs at 400 runs each come before more prompts on one. The prompt set has to cross concreteness with typicality: in the panel's 20 prompts they correlate at about 0.6-0.9 in magnitude with each other and with tier.

AGREED WITH BEN 2026-12-09, as the design to put to Sungyeon: 133 prompts by 3 runs on two model pairs, with the prompt set built to cross concreteness with typicality (analysis/prompt_pilot.py gives the power). Not launched: AC#1 still needs the prompt set and Sungyeon's agreement.

DESIGN WRITTEN DOWN, 2026-12-09 (Claude; backlog/docs/many-prompt-dataset.md, analysis/prompt_set.py, config/many_prompts_2x133_300.json). For AC#1: the design and its cost are written, and Sungyeon's agreement is still needed, so the criterion stays open. Nothing is launched.

THE DESIGN. 133 prompts (the panel's 20 and 113 from PartiPrompts) by 3 runs by 150 text states on Flux2Klein + Gemma4 and ZImageTurbo + Moondream3: 119,700 invocations per network. At the panel's wall time per invocation for the same networks (2.39 s and 4.21 s) that is 3.3 and 5.8 GPU-days, 9.1 in all, embedding not included.

THE PROMPT SET. 1,228 candidates were each run for one step on both networks. Typicality is the distance from the first caption to where the network's panel runs end, ranked within network and averaged. The set is drawn from a five-by-five table of concreteness (cut at ratings 3.5, 4.0, 4.4, 4.7) by typicality (fifths), 5 or 6 prompts per cell. Concreteness and typicality correlate at -0.08 in the set (-0.26 in the candidates, -0.57 in the panel's 20), and at -0.08 and -0.04 on each network alone. 30 prompts are rated below 3.5 and 16 below 3.0.

A FINDING FOR TASK-114. The two networks rank the candidates' typicality at Spearman 0.23, so typicality is mostly a network's own and has to be a per-network predictor.

TO SETTLE WITH SUNGYEON (listed in the note): the typicality measure is a one-caption stand-in; the word ratings score names such as Times Square as abstract, so the 30 lowest prompts need rating by hand; 13 of the 16 prompts below 3.0 are one or two words, so concreteness and a very short prompt come together at that end; the set does not vary complexity and holds no TASK-71 matched pairs; and Flux2Klein + Moondream3 as the second network would hold the generator fixed and take 4.5 GPU-days in place of 5.8.

DESIGN SET, 2026-12-09 (Claude; backlog/docs/many-prompt-dataset.md). This replaces the figures in the note above. With Sungyeon away, Ben asked for a scientific recommendation on the five open points and accepted it, so AC#1 is ticked on his decision; her analysis choices are listed in the note under 'Left for TASK-114'. Not yet generated.

WHAT CHANGED. (1) The second network is Flux2Klein + Moondream3 in place of ZImageTurbo + Moondream3: with the generator shared, a difference between the two networks is the captioner's, and the cost falls to 3.3 + 4.5 = 7.8 GPU-days. (2) The word ratings cannot score a name, so the 169 candidates that name a place, work, brand or person are left out; two-word expressions the norms rate as one are rated as one; grammar words are dropped from the rating. 1,055 candidates are left. (3) The set is redrawn: concreteness and typicality correlate at -0.05 (-0.07 and -0.03 on each network; -0.51 in the panel's 20), 26 prompts are rated below 3.5 and 15 below 3.0.

A FINDING. Typicality belongs more to the captioner than the generator: over the candidates, two networks that share a captioner rank it at Spearman 0.59, two that share a generator at 0.39, two that share neither at 0.20.
<!-- SECTION:NOTES:END -->
