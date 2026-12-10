---
id: TASK-114.02
title: Rate 20 prompts for concreteness (Sungyeon)
status: To Do
assignee:
  - '@sungyeon-hong'
created_date: '2026-12-10T20:24:39Z'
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
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Part of TASK-114. The prompt set scores concreteness as the mean of a prompt's word ratings (Brysbaert, Warriner & Kuperman 2014), which undersells a concrete thing with an abstract word in its name (a power drill is 3.2). Three model raters have rated all 133 prompts as wholes, and Ben rates 20 of them to decide whether the raters' ratings stand in as the predictor (backlog/docs/prompt-predictors.md, "The predictors"). A second person on the same 20 gives the agreement of two people, which is what the agreement of a person with the raters should be read against in the paper.

HOW. Read analysis/prompt_set/ratings/instructions.txt, which is the text the raters had and the only definition to use: concrete is what can be experienced directly through the senses or by doing it, abstract is what is known through other words. It is about the thing referred to, and not about how detailed, long, familiar or easy to draw the phrase is. Copy analysis/prompt_set/ratings/template.json to person_sungyeon.json and give each of the 20 prompts a number from 1.0 to 5.0. Go on first impressions, about ten seconds each.

BEFORE RATING, do not open analysis/prompt_ratings.json, the rater_*.json files, person_ben.json or analysis/prompt_set/chosen.json, and do not compare notes with Ben.

The rule that chooses the predictor uses Ben's ratings only, so this does not hold up TASK-114's analysis.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 analysis/prompt_set/ratings/person_sungyeon.json holds a rating for each of the 20 prompts, made from instructions.txt without sight of the raters', Ben's or the norms' scores
- [ ] #2 analysis/prompt_ratings.py is rerun, and backlog/docs/prompt-predictors.md reports the two people's agreement beside each person's agreement with the raters
<!-- AC:END -->
