---
id: TASK-114
title: What predicts how much of a prompt a run remembers?
status: To Do
assignee:
  - sungyeon-hong
created_date: '2026-12-02T15:00:00Z'
updated_date: '2026-12-08T03:38:54Z'
labels:
  - analysis
  - paper
dependencies:
  - TASK-115
references:
  - backlog/docs/drift-and-memory.md
  - config/long_horizon_panel_4x4_300.json
  - >-
    backlog/completed/task-71 -
    Design-sensitivity-to-initial-conditions-experiment-with-semantic-prompt-variants.md
  - analysis/drift_memory.py
  - analysis/follow_up_premises.py
priority: medium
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

WHAT IS MODELLED. A prompt's memory is `(stranger - twin) / (stranger - noise)`, and its stranger distance is its own mean distance to the other prompts in the set (analysis/drift_memory.py, prompt_table). A prompt near the middle of the set scores lower whatever its runs do, and a typical prompt is likely to be one, so memory as a single number is confounded with the predictor under test. The two parts are modelled separately: the twin distance less the noise, which is how far a prompt's runs spread, and the prompt's distance to the others, which is how far it sits from them. Memory is reported from the two.

WHICH MEMORY. TASK-115's runs are 150 text states, and memory then is a weak guide to memory at 1,000. Across the follow-up's 30 prompt-and-network pairs, eight runs each, the two rank at Spearman 0.41, and within a network the order of the five prompts correlates anywhere from -0.3 to +1.0 (analysis/follow_up_premises.py). The train station goes from 0.35 to 0.10. What this task can explain is how much of a prompt is kept over the first 150 states.

A CAVEAT: PER-PROMPT MEMORY IS NOISY. The panel's ranking of prompts did not fully hold in the follow-up. At 1,000 text states the red apple is still top (0.33), but the city turning into a forest is 0.25 rather than bottom, and the train station, mid-table in the panel, is lowest at 0.10. Within one network a single prompt ranges from 0.00 to 0.86 (firefighters). In the panel, prompt accounts for 18% of the variation in end-of-run twin distance and network for 10%, with the rest belonging to single noisy prompt-and-network pairs (drift-and-memory.md). So part of the panel's 0.64 against 0.12 contrast may be chance among 20 prompts. A predictor has to be tested over many prompts, averaging over networks or with network as a factor, and the pilot below can choose predictors but cannot show an effect.

HOW MANY RUNS PER PROMPT. A rough count from those shares: with one twin pair per prompt and network, a predictor that captured the whole of the prompt's effect would explain about a fifth of the variation within a network (18 parts of 90), and one that captured a third of it would correlate with twin distance at about 0.25. Two hundred prompts can detect that. They cannot rank typicality above concreteness, which are correlated with each other, and that ranking is the hypothesis. The pilot uses the follow-up's 28 pairs per prompt and network to say how many runs per prompt would.

PILOT ON DATA WE HAVE. The panel's 20 prompts and the follow-up's 5 are too few to fit a model, but enough to check whether the predictors move with twin distance at all, and to choose the ones TASK-115's prompt set should vary.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A pilot on the panel's 20 prompts and the follow-up's 5 reports twin distance and distance to the other prompts against each candidate predictor, chooses the predictors worth varying, and says from the follow-up's 28 pairs per prompt and network how many runs per prompt TASK-115 needs to tell the predictors apart, with how stable each prompt's memory is between the panel and the follow-up reported alongside
- [ ] #2 Predictors and the model to fit are stated before TASK-115's data are read
- [ ] #3 On TASK-115's data, twin distance less the noise and distance to the other prompts are modelled against the predictors with network as a factor, with held-out prompts to check the fit predicts
- [ ] #4 A write-up in backlog/docs/ says which properties predict how much of a prompt is kept over the first 150 text states, how well, and whether typicality supports the iterated-learning reading
<!-- AC:END -->
