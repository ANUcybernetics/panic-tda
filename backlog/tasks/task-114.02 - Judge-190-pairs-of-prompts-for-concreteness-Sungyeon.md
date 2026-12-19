---
id: TASK-114.02
title: Judge 190 pairs of prompts for concreteness (Sungyeon)
status: To Do
assignee:
  - '@sungyeon-hong'
created_date: '2026-12-10T20:24:39Z'
updated_date: '2026-12-19T05:32:25Z'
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
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Part of TASK-114. The prompt set scores concreteness as the mean of a prompt's word ratings (Brysbaert, Warriner & Kuperman 2014), which undersells a concrete thing with an abstract word in its name (a power drill is 3.2). Three model raters have rated all 133 prompts as wholes from 1 to 5. Ben judges every pair of 20 of them for which is the more concrete, and the order that gives decides whether the raters' ratings stand in as the predictor (backlog/docs/prompt-predictors.md, "The predictors"). A second person on the same pairs gives the agreement of two people, which is what the agreement of a person with the raters should be read against in the paper.

HOW. Run `./analysis/prompt_compare.py sungyeon` in a terminal. It prints the instructions (analysis/prompt_set/ratings/instructions_pairs.txt, the definition the raters had and the only one to use), then shows every pair of the 20 prompts once, 190 pairs, and asks which of the two is more concrete: 1 or f for the first, 2 or j for the second, u to undo, q to stop. Concrete is what can be experienced directly through the senses or by doing it, abstract is what is known through other words. It is about the thing referred to, and not about how detailed, long, familiar or easy to draw the phrase is. Every pair needs an answer; go on first impressions, a few seconds each, about ten minutes in all. Answers are saved after each one to analysis/prompt_set/ratings/person_sungyeon.json, and running the command again carries on where it stopped.

BEFORE JUDGING, do not open analysis/prompt_ratings.json, the rater_*.json files, person_ben.json or analysis/prompt_set/chosen.json, and do not compare notes with Ben.

The rule that chooses the predictor uses Ben's choices only, so this does not hold up TASK-114's analysis.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 analysis/prompt_set/ratings/person_sungyeon.json holds a choice for each of the 190 pairs, made from instructions_pairs.txt without sight of the raters', Ben's or the norms' scores
- [ ] #2 analysis/prompt_ratings.py is rerun, and backlog/docs/prompt-predictors.md reports the two people's agreement beside each person's agreement with the raters
<!-- AC:END -->
