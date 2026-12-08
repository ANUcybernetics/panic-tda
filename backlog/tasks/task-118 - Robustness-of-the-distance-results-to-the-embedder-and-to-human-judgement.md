---
id: TASK-118
title: Robustness of the distance results to the embedder and to human judgement
status: To Do
assignee: []
created_date: '2026-12-08T03:39:11Z'
labels:
  - analysis
  - paper
dependencies: []
references:
  - backlog/docs/drift-and-memory.md
  - >-
    backlog/tasks/task-108 -
    Image-compressed-size-as-an-image-side-observable-of-a-run.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Owner to be agreed between Sungyeon and Ben. Uses existing data; embedding compute only.

Every result rests on one text embedder, Qwen3Embed (TASK-72; drift-and-memory.md already lists a second embedder as an open check) and on reading its distances as differences in meaning. Reviewers will ask whether the results depend on either, and every new analysis (TASK-112, TASK-114, TASK-116, TASK-117) inherits the answer.

CHECKS:
- Embedder: re-embed the panel and the follow-up with at least one embedder from a different family, and recompute memory, twin and stranger distances and displacement. The claim survives if orderings and rough sizes hold, not if every number matches.
- Meaning: on a sample of caption pairs spanning the range of distances, compare embedding distance with similarity judged by people (or, as a cheaper first pass, by a strong model, checked against people on a subsample).
- Image side: one observable that does not pass through the captioner, either an image embedding or compressed image size (TASK-108), checked for agreement with the caption trajectory on where runs move and settle.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The headline quantities are recomputed with a second embedder and compared with the current ones
- [ ] #2 Embedding distance is compared with judged similarity on a stated sample, with agreement reported
- [ ] #3 One image-side observable is compared with the caption trajectory
- [ ] #4 A write-up in backlog/docs/ says which results hold under each check
<!-- AC:END -->
