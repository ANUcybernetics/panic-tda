---
id: TASK-117
title: A minimal stochastic model that reproduces memory and displacement
status: To Do
assignee:
  - sungyeon-hong
created_date: '2026-12-02 15:00'
labels:
  - analysis
  - paper
dependencies: []
references:
  - backlog/docs/drift-and-memory.md
  - analysis/drift_memory.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Owner: Sungyeon. Uses existing data; no new runs.

drift-and-memory.md describes a caption's embedding as the prompt's position, plus the run's own offset, plus the last seed's noise, each with a size and a persistence. That description is close to a model. This task writes it down as one and fits it.

THE MODEL. A pull back toward the prompt's position (strength per network), a slow random wander for the run's offset, and fresh noise each step: an AR(1) or Ornstein-Uhlenbeck form, of which TASK-103's noise estimate is already a two-lag relative (Xu & Griffiths 2010 fit the same form to iterated-learning chains). A handful of parameters per network.

WHAT IT IS FOR:
- If it reproduces the memory, twin, stranger and displacement curves, the panel's findings reduce to a few numbers per network.
- Its parameters give attraction strength without clustering, and can be compared across networks and against the iterated-learning prior.
- Fitted to the panel and projected forward, it predicts the follow-up's 1,000-state curves; the follow-up then tests it.
- It predicts which TASK-112 arms should collapse, before they are run.

WHAT WOULD COUNT AGAINST IT. Curves it cannot match with any parameters, especially memory still falling when the fitted pull says it should have levelled.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The model is written down, with how each parameter is estimated from the data
- [ ] #2 Fitted per network on the panel, it is checked against the panel's curves and, projected forward, against the follow-up's 1,000-state curves
- [ ] #3 Its predictions for TASK-112's arms are written down before those data are read
- [ ] #4 A write-up in backlog/docs/
<!-- AC:END -->
