---
id: TASK-114
title: What predicts how much of a prompt a run remembers?
status: To Do
assignee:
  - sungyeon-hong
created_date: '2026-12-02T15:00:00Z'
updated_date: '2026-12-10T19:51:47Z'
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
  - backlog/docs/many-prompt-dataset.md
  - backlog/docs/prompt-predictors.md
  - analysis/prompt_predictors.py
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
- [x] #2 Predictors and the model to fit are stated before TASK-115's data are read
- [ ] #3 On TASK-115's data, twin distance less the noise and distance to the other prompts are modelled against the predictors with network as a factor, with held-out prompts to check the fit predicts
- [ ] #4 A write-up in backlog/docs/ says which properties predict how much of a prompt is kept over the first 150 text states, how well, and whether typicality supports the iterated-learning reading
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
PILOT, 2026-12-08 (Claude; analysis/prompt_pilot.py, numbers in analysis/prompt_pilot.json). It covers the noise and the split of runs in AC#1 and a first look at four predictors. Still open in AC#1: a typicality measure taken from the models themselves, a proper coding of compositional complexity, TASK-71's change categories, and the choice of predictors, which is Sungyeon's.

HOW NOISY ONE TWIN DISTANCE IS (states 130-149, the follow-up's 28 pairs per prompt and network). One pair's distance has variance 0.0204, and two pairs that share a run covary at 0.0065. On the follow-up's six networks the variance of the panel's single twin distances splits as: prompt 10%, network 7%, prompt on a particular network 13%, the single pair 70%. As a check, the panel's one pair and the follow-up's 28-pair mean should then correlate at 0.40 within a network over the 30 pairs they share, and they correlate at 0.51.

WHAT 400 RUNS PER NETWORK CAN FIND, at 80% power. Two, three or four runs per prompt are equivalent: a property of the prompt has to carry 0.36, 0.35 or 0.37 of the prompt effect to be found (200 x 2, 133 x 3, 100 x 4), rising to 0.52 at 50 x 8. A second network matters more than the split: with two networks the same figures are 0.20, 0.20 and 0.23. A predictor measured on each network, such as typicality under that network's models, has to carry 0.16-0.17 of what repeats on a network. To be told from a second predictor correlated with it at 0.5, a predictor has to carry about 0.47 of the prompt effect on one network and 0.26 on two; at a correlation of 0.7, 0.68 and 0.38.

PREDICTORS ON THE PANEL'S 20 PROMPTS (Spearman of prompt means over 16 networks; these choose predictors and show nothing). With twin distance: tier +0.62, concreteness -0.53 (Brysbaert et al. 2014), length in words -0.12, and a typicality proxy +0.18 (how far the prompt's first caption is from where the network's other prompts end). With the prompt's distance to the others: the proxy +0.61, words -0.54, tier +0.26, concreteness -0.27. So on this proxy typicality goes with where a prompt ends up and concreteness with how far its runs spread, which is not what the iterated-learning reading expects of spread. The predictors are tangled in this prompt set: tier with concreteness -0.86, tier with the proxy +0.64, concreteness with the proxy -0.62.

FOR TASK-115. Three runs per prompt rather than two (the same power, three pairs per prompt, and a prompt survives one failed run); two model pairs before more prompts on one; and a prompt set that crosses concreteness with typicality (concrete but atypical, abstract but typical), since the panel's tiers vary them together and a correlation of 0.7 between them roughly doubles what a predictor has to carry.

PROMPT SET FOR TASK-115, 2026-12-09 (Claude; backlog/docs/many-prompt-dataset.md). A set of 133 prompts is built in which concreteness and the typicality proxy correlate at -0.08 (-0.57 in the panel's 20). On the proxy the two networks rank 1,228 candidate prompts at Spearman 0.23, so typicality is mostly a network's own and belongs in the model as a per-network predictor. The note lists what is left for this task to settle before the data are generated: the typicality measure, hand ratings for the 30 least concrete prompts, the short abstract prompts, complexity and matched pairs, and the second network.

PROMPT SET REDRAWN, 2026-12-09 (Claude; backlog/docs/many-prompt-dataset.md, which replaces the figures in the note above). Networks: Flux2Klein with Gemma4 and with Moondream3. Concreteness and the typicality proxy correlate at -0.05 in the 133 prompts. Typicality is more the captioner's than the generator's (Spearman 0.59 between networks sharing a captioner, 0.39 sharing a generator, 0.20 sharing neither). Left for this task, in the note: the typicality measure (take where runs end from the panel, so the predictor is independent of the outcome); hand ratings for the 11 prompts rated 3.0-3.5; 13 of the 15 prompts below 3.0 are single words, so concreteness below 3.0 is estimated among short prompts; report twin distance at the first caption beside the end; complexity from length and PartiPrompts' challenge labels.

ANALYSIS SET BEFORE THE DATA, 2026-12-10 (Claude; backlog/docs/prompt-predictors.md, analysis/prompt_predictors.py). Committed while TASK-115's dataset (01a25fc0) was being generated and before any of it was read. Outcomes: spread (twin distance) and position (distance to the other prompts) over states 130-149, standardised within network; memory reported, not modelled. Predictors: concreteness (word norms as stored with the prompt set), atypicality (the prompt set's stored distance, from a caption outside the dataset), log words. One least-squares fit per outcome over both networks' rows, intervals from resampling prompts, p values from shuffling, five-fold held-out fit by prompt. The hypothesis is one contrast: the size of atypicality's coefficient on spread less concreteness's. The note states what counts for and against, the five refits used as checks, and what is looked at without a test. Dry run on the panel's 20 prompts and a planted effect on made-up data both pass. AC#2 is left unticked for Sungyeon and Ben: the plan is theirs to amend until the export is read.

PLAN ACCEPTED, 2026-12-11. Ben accepted backlog/docs/prompt-predictors.md as written, with one addition: the 11 prompts rated 3.0-3.5 by the word norms are to be rated by hand before the export is read, and the hand ratings replace the norms for those prompts in the model.
<!-- SECTION:NOTES:END -->
