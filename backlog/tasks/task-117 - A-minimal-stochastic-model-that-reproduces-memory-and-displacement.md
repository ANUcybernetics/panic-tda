---
id: TASK-117
title: A minimal stochastic model that reproduces memory and displacement
status: To Do
assignee:
  - sungyeon-hong
created_date: '2026-12-02T15:00:00Z'
updated_date: '2026-12-08T03:36:43Z'
labels:
  - analysis
  - paper
dependencies: []
references:
  - backlog/docs/drift-and-memory.md
  - analysis/drift_memory.py
  - analysis/follow_up_premises.py
  - analysis/long_follow_up.py
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Owner: Sungyeon. Uses existing data; no new runs. It runs first of the new tasks: its model says in advance what TASK-112's arms should show, so TASK-113 waits on AC#3 before any GPU time is spent.

drift-and-memory.md describes a caption's embedding as the prompt's position, plus the run's own offset, plus the last seed's noise, each with a size and a persistence. That description is close to a model. This task writes it down as one and fits it.

THE ONE-TIMESCALE FORM IS THE BASELINE, AND THE FOLLOW-UP RULES IT OUT. A pull back toward the prompt's position, a slow wander for the run's offset and fresh noise each step is an AR(1) or Ornstein-Uhlenbeck form, of which TASK-103's noise estimate is a two-lag relative (Xu & Griffiths 2010 fit the same form to iterated-learning chains). analysis/follow_up_premises.py fits it to the follow-up's displacement curve. Fitted to separations of 70 states or less, which is as far as the panel reaches, it levels off with a time constant of 31-47 states and predicts 47-52% of the displacement observed at a separation of 500, in all six networks. A power law with exponent 0.45-0.64, fitted to the same range, predicts 84-95%. Displacement over a gap of 50 states is also 0.37-0.57 times as large in a run's last hundred states as in its first hundred, where a stationary process gives the same figure throughout. The model needs more than one timescale, and it needs to slow as a run ages.

CANDIDATES, simplest first:
- A sum of two or three AR(1) parts with separated time constants. Two fit the 500-lag curve as well as the power law does (rms residual 0.0010-0.0019 against 0.0006-0.0014; one part gives 0.0032-0.0082). It is stationary, so ageing has to come from somewhere else.
- Runs that each follow one AR(1) at their own rate. The panel has runs that stay put and runs that travel (43 and 167 of 640), and an average over rates is not exponential.
- A walk with long waits: a run holds a scene for a time drawn from a heavy-tailed distribution, then jumps (a trap model or continuous-time random walk; Bouchaud 1992). It gives slower-than-diffusive displacement, ageing and jumps together, and drift-and-memory.md reports all three.

WHAT TELLS THEM APART. Ageing separates the stationary candidates from the waiting one. The spread of displacement across the runs of one network separates a single process from a mixture of rates. Waiting times between jumps are what the third predicts directly, and they need the definition of a jump that drift-and-memory.md lists as open. The displacement curve to 500 cannot do it alone: two timescales and a power law fit it equally well.

FIT THE NOISE WITH THE REST. `2 D(1) - D(2)` reads the noise off the first two lags, assuming the slow part moves by independent increments. A model fitted to the whole curve estimates the noise jointly, and the redrawn steps of analysis/seed_resample.py are the independent check on it.

WHAT IT IS FOR:
- If it reproduces the memory, twin, stranger and displacement curves, the panel's findings reduce to a few numbers per network.
- Its parameters give attraction strength without clustering, and can be compared across networks and against the iterated-learning prior.
- It predicts what each of TASK-112's arms should show, before they are run.

WHAT WOULD COUNT AGAINST A CANDIDATE. Fitted to the panel's 150 states, it has to predict the follow-up's displacement out to a separation of 500 and its memory out to 1,000 states, and reproduce the ageing. A candidate that matches the follow-up only once it has been fitted to the follow-up has not been tested.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each candidate is written down, with how each parameter is estimated from the data and the noise estimated jointly with the rest
- [ ] #2 Fitted per network on the panel, each candidate is checked against the panel's curves and, projected forward, against the follow-up's displacement to a separation of 500, its memory to 1,000 states and its ageing, with the one-timescale form reported as the baseline
- [ ] #3 The chosen model's predictions for TASK-112's arms are written down before those data are read, and given to TASK-113 to size the arms
- [ ] #4 A write-up in backlog/docs/
<!-- AC:END -->
