---
id: TASK-114.01
title: Rate 20 prompts for concreteness (Ben)
status: To Do
assignee:
  - '@ben'
created_date: '2026-12-10T20:24:39Z'
due_date: '2026-12-17'
labels:
  - analysis
  - paper
dependencies: []
references:
  - backlog/docs/prompt-predictors.md
  - analysis/prompt_ratings.py
  - analysis/prompt_set/ratings/instructions.txt
  - analysis/prompt_set/ratings/template.json
parent_task_id: TASK-114
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Part of TASK-114. The prompt set scores concreteness as the mean of a prompt's word ratings (Brysbaert, Warriner & Kuperman 2014), which undersells a concrete thing with an abstract word in its name (a power drill is 3.2). Three model raters have rated all 133 prompts as wholes. A person's ratings of 20 of them test whether the raters' ratings can stand in as the predictor (backlog/docs/prompt-predictors.md, "The predictors").

HOW. Read analysis/prompt_set/ratings/instructions.txt, which is the text the raters had and the only definition to use: concrete is what can be experienced directly through the senses or by doing it, abstract is what is known through other words. It is about the thing referred to, and not about how detailed, long, familiar or easy to draw the phrase is. Copy analysis/prompt_set/ratings/template.json to person_ben.json and give each of the 20 prompts a number from 1.0 to 5.0. Go on first impressions, about ten seconds each.

BEFORE RATING, do not open analysis/prompt_ratings.json, the rater_*.json files or analysis/prompt_set/chosen.json, and do not compare notes with the other person rating.

THE RULE, set before any comparison: if these ratings and the raters' mean rank the 20 prompts at Spearman 0.8 or above, the raters' mean is the concreteness predictor in TASK-114's fit and the word norms are the check; below 0.8 it is the other way round. The ratings are needed before TASK-115's export is read, about 2026-12-18.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 analysis/prompt_set/ratings/person_ben.json holds a rating for each of the 20 prompts, made from instructions.txt without sight of the raters' or the norms' scores
- [ ] #2 analysis/prompt_ratings.py is rerun, and backlog/docs/prompt-predictors.md records the agreement and which measure the rule chose, before TASK-115's export is read
<!-- AC:END -->
