---
id: TASK-117
title: A minimal stochastic model that reproduces memory and displacement
status: To Do
assignee:
  - sungyeon-hong
created_date: '2026-12-02T15:00:00Z'
updated_date: '2026-12-09T05:02:08Z'
labels:
  - analysis
  - paper
dependencies: []
references:
  - backlog/docs/drift-and-memory.md
  - analysis/drift_memory.py
  - analysis/follow_up_premises.py
  - analysis/long_follow_up.py
  - backlog/docs/waiting-model.md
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
- [x] #1 Each candidate is written down, with how each parameter is estimated from the data and the noise estimated jointly with the rest
- [x] #2 Fitted per network on the panel, each candidate is checked against the panel's curves and, projected forward, against the follow-up's displacement to a separation of 500, its memory to 1,000 states and its ageing, with the one-timescale form reported as the baseline
- [x] #3 The chosen model's predictions for TASK-112's arms are written down before those data are read, and given to TASK-113 to size the arms
- [x] #4 A write-up in backlog/docs/
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
FIRST PASS, 2026-12-08 (Claude; analysis/minimal_model.py, numbers in analysis/minimal_model.json). Measured on the follow-up's six networks, with four forms fitted to the panel.

A run is confined. Between states 150 and 950 a run is displaced by 0.20-0.36 (nugget removed), and twin distance grows by 0.01-0.12 where two independent walks would add twice the displacement, 0.40-0.71. Shared movement is 6-15% of the displacement. The remainder is a pull back: a run's later movement undoes 53-75% of the offset it had from its prompt-mates at state 150. Displacement at a lag of 800 is close to the spread among a prompt's runs. The run's own offset is therefore a slowly changing position inside a bounded region, and the model needs a restoring pull or a bounded state space.

The semivariogram depends on age as well as lag. Its exponent in the lag is 0.43-0.53 (ages 200-400) and its exponent in the age is 0.27-0.57 at a lag of 50. From ages 100-200 to ages 700-950 displacement at a lag of 50 falls by 25-64%, and by then the part of the movement that a prompt's runs share is small, so this is not a transient left by a common start.

Movement is intermittent and the waits lengthen. The share of runs within twice the nugget of where they were 50 states earlier is 1-17% at ages 5-15 and 33-75% at ages 700-950. In the last window the tenth of 50-state blocks that moved furthest carries 34-55% of the displacement.

Runs differ in how fast they move, but not stably: within a prompt, a run's displacement at a lag of 50 correlates 0.03-0.63 between successive windows.

Forms fitted to the panel's 150 states and scored on the follow-up from state 100: one timescale, two timescales and a stationary power law overpredict displacement by a median factor of 1.9-3.8 when fitted from state 0, and 1.1-2.4 when fitted from state 40. A power law with an ageing factor (three parameters) comes within 0.6-1.4 fitted from state 0, and 0.4-1.6 fitted from state 40, because 150 states do not fix the ageing exponent.

WHAT THIS DOES TO THE CANDIDATES. A sum of AR(1) parts and a fixed mixture of rates are stationary once their start has decayed, so neither ages. The walk with long waits is the candidate left, with one change: it has to be confined, since twins do not separate at the rate runs move. The share of runs that have stayed within twice the nugget is a usable definition of a wait, which the task lacked.

NEXT, for AC#1-2: write the confined waiting model down (waiting-time tail, jump size, size of the region); read the waiting-time distribution from runs of consecutive still states; check that one tail exponent gives both the lag exponent and the ageing exponent; fit on the panel and score on the follow-up as above.

FOR TASK-113. Runs of 150 states do not fix the ageing exponent. An arm that is to be read through the model needs runs longer than 150 states (the fits separate over ages 100-400), or the arms are compared on early quantities only.

LEAD FROM TASK-77 (2026-12-09, its note and scripts now deleted; last at commit ca6d833). Runs return to a near-verbatim earlier caption after moving away: in the follow-up at 1,000 states 0.66 of Gemma4 runs and 0.13 of Moondream3 runs beat a drift-matched Gaussian null on 'return after excursion' (panel at 150 states: 0.13 of runs overall). The null overstates excursions, so the size is not settled; a null built from the runs' own steps is the test. It bears on the wait models: a jump to a fresh place never returns, so returns would mean a run has a limited set of places.

WRITTEN UP 2026-12-09 (Claude): backlog/docs/waiting-model.md; analysis/waiting_model.py and analysis/arm_predictions.py with their JSON. Six clocks for a confined offset were fitted to the panel and projected to the follow-up. The three stationary ones (one timescale, two timescales, a gamma rate for each run) overpredict follow-up displacement 1.27-2.00 times and predict no ageing; fitted to the follow-up itself the one-timescale form still has an rms log error of 0.29-0.42. Waits with full jumps (a trap model, five parameters) predicts displacement within 0.74-1.23, ageing exponent 0.23-0.60 against 0.27-0.57 observed. alpha is below 1 in 15 of 16 panel networks (median 0.53), tau0 1.2-12 states (median 3.1). CHOSEN: waits with full jumps. The part-jump (6 parameters) and two-scale (7) variants fit the panel better (0.070 and 0.047 against 0.077) and predict the follow-up no better (0.19 and 0.17 against 0.17). MISSES of the chosen model: twin distance flat after state 150 where the observed rises, so memory at 1,000 is overpredicted in the Gemma4 networks (0.36-0.45 against 0.18-0.27); lag exponent 0.58-0.69 against 0.43-0.53; the still share overpredicted by 0.15-0.37 and late displacement too concentrated in a few runs. AC#3: an arm of five prompts by eight runs detects (median over six networks, 150 states) jitter x1.17, twin distance x1.26, tau0 x2.21, alpha x1.46, memory +-0.18; running to 1,000 states changes these to x1.13, x1.29, x1.95, x1.28, +-0.17. Predictions for the caption-length and fixed-seed arms are in the write-up, made before those arms exist. Not done: Sungyeon has not reviewed the model choice; no jump has been identified in a single run.
<!-- SECTION:NOTES:END -->
