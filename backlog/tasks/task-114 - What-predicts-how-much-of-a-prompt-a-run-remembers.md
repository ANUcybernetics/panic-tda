---
id: TASK-114
title: What predicts how much of a prompt a run remembers?
status: To Do
assignee:
  - sungyeon-hong
created_date: '2026-12-02 15:00'
labels:
  - analysis
  - paper
dependencies:
  - TASK-115
references:
  - backlog/docs/drift-and-memory.md
  - config/long_horizon_panel_4x4_300.json
  - backlog/completed/task-71 - Design-sensitivity-to-initial-conditions-experiment-with-semantic-prompt-variants.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Owner of the question and the analysis: Sungyeon. Data: TASK-115 (proposed for Ben).

Memory is the main quantity the panel reports, and it varies far more by prompt than by anything else measured: 0.64 for a red apple, 0.12 for a city turning into a forest (drift-and-memory.md). Nothing yet says why. This task asks what property of a prompt predicts how much of it a run keeps.

CANDIDATE PREDICTORS:
- Concreteness and imageability (standard word norms, or rated per prompt).
- Compositional complexity: how many objects, relations and changes it describes.
- Typicality under the models: how likely the loop's own models are to produce such a caption or image unprompted, e.g. the captioner's likelihood of the prompt, or distance to captions of unconditioned images.
- The panel's five designed tiers (objects, scenes, people, events, abstractions), first proposed as a factor in TASK-102 (branch sungyeon/prompt-tier-factor, unmerged), restated here in terms of memory instead of the abandoned Markov model.
- The kind of change made to a prompt, from TASK-71's categories (paraphrase, physics violation, size reversal, role inversion).

THE HYPOTHESIS TO TEST. Iterated learning (Griffiths & Kalish 2007) says a chain moves toward its learners' prior, so prompts already close to that prior should look remembered and prompts far from it should be forgotten fastest. Typicality should then predict memory better than concreteness does.

PILOT ON DATA WE HAVE. The panel's 20 prompts and the follow-up's 5 are too few to fit a model, but enough to check whether the predictors move with memory at all, and to choose the ones TASK-115's prompt set should vary.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A pilot on the panel's 20 prompts and the follow-up's 5 reports memory against each candidate predictor, and the predictors worth varying are chosen and given to TASK-115
- [ ] #2 Predictors and the model to fit are stated before TASK-115's data are read
- [ ] #3 On TASK-115's data, memory is modelled against the predictors with network as a factor, with held-out prompts to check the fit predicts
- [ ] #4 A write-up in backlog/docs/ says which properties predict memory, how well, and whether typicality supports the iterated-learning reading
<!-- AC:END -->
