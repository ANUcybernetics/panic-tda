---
id: TASK-114.01
title: Judge 190 pairs of prompts for concreteness (Ben)
status: To Do
assignee:
  - '@ben'
created_date: '2026-12-10T20:24:39Z'
updated_date: '2026-12-19T05:32:24Z'
due_date: '2026-12-17'
labels:
  - analysis
  - paper
dependencies: []
references:
  - backlog/docs/prompt-predictors.md
  - analysis/prompt_ratings.py
  - analysis/prompt_compare.py
  - analysis/prompt_set/ratings/instructions_pairs.txt
parent_task_id: TASK-114
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Part of TASK-114. The prompt set scores concreteness as the mean of a prompt's word ratings (Brysbaert, Warriner & Kuperman 2014), which undersells a concrete thing with an abstract word in its name (a power drill is 3.2). Three model raters have rated all 133 prompts as wholes from 1 to 5. A person's order of 20 of them, from judging every pair, tests whether the raters' ratings can stand in as the predictor (backlog/docs/prompt-predictors.md, "The predictors").

HOW. Run `./analysis/prompt_compare.py ben` in a terminal. It prints the instructions (analysis/prompt_set/ratings/instructions_pairs.txt, the definition the raters had and the only one to use), then shows every pair of the 20 prompts once, 190 pairs, and asks which of the two is more concrete: 1 or f for the first, 2 or j for the second, u to undo, q to stop. Concrete is what can be experienced directly through the senses or by doing it, abstract is what is known through other words. It is about the thing referred to, and not about how detailed, long, familiar or easy to draw the phrase is. Every pair needs an answer; go on first impressions, a few seconds each, about ten minutes in all. Answers are saved after each one to analysis/prompt_set/ratings/person_ben.json, and running the command again carries on where it stopped.

BEFORE JUDGING, do not open analysis/prompt_ratings.json, the rater_*.json files or analysis/prompt_set/chosen.json, and do not compare notes with anyone else judging.

THE RULE, set before any comparison: a prompt's score is the number of its 19 pairs it was chosen in. If these scores and the raters' mean rank the 20 prompts at Spearman 0.8 or above, the raters' mean is the concreteness predictor in TASK-114's fit and the word norms are the check; below 0.8 it is the other way round. TASK-115's export is ready, and the fit waits on this.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 analysis/prompt_set/ratings/person_ben.json holds a choice for each of the 190 pairs, made from instructions_pairs.txt without sight of the raters' or the norms' scores
- [ ] #2 analysis/prompt_ratings.py is rerun, and backlog/docs/prompt-predictors.md records the agreement and which measure the rule chose, before TASK-115's export is read
<!-- AC:END -->
