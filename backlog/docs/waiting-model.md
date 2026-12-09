# A model of how a run moves: waits and jumps inside a region

TASK-117. Six candidate models of a run's offset are fitted to the panel
(experiment `01a09e21`, 150 text states) and tested on the long follow-up
(experiment `01a10613`, 1,000 text states), which the fits have not seen. The
quantities are those of `drift-and-memory.md`.

| What | Script | Numbers |
| --- | --- | --- |
| what a model has to reproduce | `analysis/minimal_model.py` | `analysis/minimal_model.json` |
| the fits and the test | `analysis/waiting_model.py` | `analysis/waiting_model.json`, figure in `analysis/waiting_model/` |
| what an ablation arm can show | `analysis/arm_predictions.py` | `analysis/arm_predictions.json` |

## In short

- A run waits at a place and then jumps to another place inside its prompt's
  region. The waits are heavy-tailed: in 15 of the 16 networks they have no
  mean. This is a trap model (Bouchaud 1992), with five parameters per network.
- Fitted to 150 states, it predicts the follow-up's displacement out to a
  separation of 500 to within 0.74--1.23 of what is observed, and it predicts
  that movement slows as a run ages. The three stationary candidates
  overpredict the displacement by 1.3--2.0 times and predict no slowing.
- Two wait models with more parameters fit the panel better and predict the
  follow-up no better, so the five-parameter one is kept.
- It misses three things. Its twin distance is flat after state 150 where the
  observed one keeps rising, so it overpredicts memory at 1,000 states in the
  Gemma4 networks. Its displacement grows too steeply with separation. And its
  late movement is more concentrated in a few runs than the observed movement.
- An ablation arm the size of one follow-up cell learns little more from 1,000
  states than from 150. The arms should be short.

## The models

A caption's position is its prompt's centre, plus the run's offset `u`, plus
jitter. Every candidate confines `u` to a region about the centre:

    u(t) = e(t) u0 + (what the region has added since)

`u0` is where the prompt starts the run, shared by the runs of a prompt, with
`Q = |u0|^2`. `e(t)` is how much of the start is left. The region has variance
`V`. With `r = e(t0 + k) / e(t0)`:

    twin(t)   = jitter + Var[e(t)] Q + V (1 - E[e(t)^2])
    D(t0, k)  = jitter + E[ V (1 - r) + (1 - r)^2 e(t0)^2 (Q - V) / 2 ]

The candidates differ only in the clock that sets `e`:

| Model | Clock | Parameters |
| --- | --- | --- |
| one timescale | `e = exp(-age / tau)` | 4 |
| two timescales | two such parts added, each with its own `V` and `tau` | 6 |
| a rate for each run | `e = exp(-rate age)`, the run's rate drawn once from a gamma distribution | 5 |
| waits, full jumps | the run waits a time with `P(wait > x) = (1 + x / tau0)^-alpha`, then jumps to a fresh place in the region | 5 |
| waits, part jumps | the same waits, and each jump keeps a share of the offset | 6 |
| waits, two scales | the same waits; every jump redraws a near part of the offset, and a share of jumps redraw a far part as well | 7 |

The first three are stationary once the start is forgotten. Under the wait
models a run that has waited long is probably in a long wait, so an older run
moves less. With `alpha` below 1 the waits have no mean and the slowing never
ends (Monthus & Bouchaud 1996).

Each model is fitted per network by least squares on the logarithms of the
panel's twin distance, in bins of text states, and of `D` over windows of
starting age and over lags. Jitter is a parameter fitted with the rest, in
place of `2 D(1) - D(2)`. The wait models' expectations are taken over 3,000
simulated runs.

## The test

Each fitted model is run forward to 1,000 states and set against the
follow-up. The fit error is the root mean square of the error in the logarithm,
so 0.1 is about 10%. Ranges are over the six follow-up networks.

| Model | Panel fit error (median of 16) | Follow-up displacement error (median of 6) | Displacement, predicted over observed | Ageing exponent | Lag exponent | Reached by a separation of 500 | Memory at 1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| one timescale | 0.31 | 0.59 | 1.47--1.84 | 0.00 | 0.42--0.60 | 1.00 | 0.22--0.68 |
| two timescales | 0.26 | 0.69 | 1.68--2.00 | 0.01--0.04 | 0.37--0.52 | 0.65--0.95 | 0.07--0.25 |
| a rate for each run | 0.17 | 0.40 | 1.27--1.53 | 0.01--0.02 | 0.20--0.34 | 0.45--0.79 | 0.17--0.58 |
| waits, full jumps | 0.08 | 0.17 | 0.74--1.23 | 0.23--0.60 | 0.58--0.69 | 0.44--0.84 | 0.16--0.52 |
| waits, part jumps | 0.07 | 0.19 | 0.75--1.27 | 0.19--0.61 | 0.59--0.71 | 0.44--0.87 | 0.16--0.52 |
| waits, two scales | 0.05 | 0.17 | 0.87--1.29 | 0.14--0.44 | 0.49--0.63 | 0.48--0.98 | 0.15--0.45 |
| observed | | | | 0.27--0.57 | 0.43--0.53 | 0.42--0.65 | 0.13--0.44 |

The ageing exponent is how fast displacement over 50 states falls with a run's
age, and the lag exponent is how fast displacement grows with separation.
Displacement is compared at ages 100--950 and lags to 500.

Fitted to the follow-up itself, the one-timescale model still has an error of
0.29--0.42 and the full-jump model 0.09--0.13. So the stationary forms cannot
fit 1,000 states even when given them.

![The follow-up's displacement and twin distance, and three models fitted to the panel](../../analysis/waiting_model/projection.png)

The full-jump model in each follow-up network, predicted beside observed:

| Network | Displacement, predicted over observed | Lag exponent | Ageing exponent | Reached by 500 | Memory at 1,000 |
| --- | --- | --- | --- | --- | --- |
| Flux2Klein + Gemma4 | 0.97 | 0.69, 0.52 | 0.46, 0.29 | 0.59, 0.59 | 0.45, 0.21 |
| Flux2Klein + Moondream3 | 0.74 | 0.64, 0.53 | 0.60, 0.41 | 0.44, 0.59 | 0.27, 0.27 |
| SD35Medium + Gemma4 | 1.23 | 0.59, 0.45 | 0.23, 0.57 | 0.84, 0.52 | 0.36, 0.18 |
| SD35Medium + Moondream3 | 1.00 | 0.58, 0.43 | 0.37, 0.27 | 0.67, 0.65 | 0.16, 0.13 |
| ZImageTurbo + Gemma4 | 1.07 | 0.66, 0.52 | 0.49, 0.54 | 0.55, 0.42 | 0.40, 0.27 |
| ZImageTurbo + Moondream3 | 0.79 | 0.64, 0.48 | 0.57, 0.49 | 0.47, 0.53 | 0.52, 0.44 |

## The waits

Over the panel's 16 networks the wait exponent `alpha` is 0.33--1.03 with a
median of 0.53. It is below 1 in 15, and 1.03 in SD35Medium + Gemma4. The wait
scale `tau0` is 1.2--12 states with a median of 3.1. At the medians half of all
waits are shorter than 8 states and a tenth are longer than 240.

The captioner sets the waits more than the generator does. Medians by
captioner:

| Captioner | Words a caption | Jitter | `tau0` | `alpha` |
| --- | --- | --- | --- | --- |
| Gemma4 | 216 | 0.052 | 9.5 | 0.70 |
| JoyCaption | 173 | 0.037 | 2.2 | 0.48 |
| Qwen25VL | 88 | 0.035 | 3.4 | 0.55 |
| Moondream3 | 51 | 0.028 | 1.4 | 0.42 |

Within a generator, a captioner that writes twice as much has 1.21 times the
jitter (rank correlation with length 0.92), 1.74 times the `tau0` (0.77) and
1.16 times the `alpha` (0.65). JoyCaption is off the `tau0` trend. Four
captioners cannot separate length from everything else that differs between
them, which is what the caption-length arm is for.

For large ages and lags that are short beside the age, a wait model's ageing
exponent is `1 - alpha` (Godrèche & Luck 2001), and simulation of this model
agrees. The lag exponent has no such limit at these wait scales and lags.

## What the chosen model misses

- **Twin distance after state 150.** The model's twin distance is flat from
  there, at 0.33 in Flux2Klein + Gemma4, where the observed one rises from 0.39
  to 0.48. It stays flat when the model is fitted to the follow-up itself. This
  is why it overpredicts memory at 1,000 states in the three Gemma4 networks
  (0.36--0.45 against 0.18--0.27).
- **The lag exponent.** It predicts 0.58--0.69 against 0.43--0.53.
- **How still a run is, and how uneven its movement.** The share of runs found
  within two jitters of where they were, by age and lag, is ranked well
  (Spearman 0.88--0.99) and overpredicted, by 0.15--0.37 on average. Late in a
  run the model puts 0.27--1.00 of the displacement over 50 states in the tenth
  of blocks that moved furthest, against 0.34--0.55 observed.

All three say that movement has more than one scale: small moves that the
model has no place for, beside the jumps. The part-jump and two-scale models
each repair one or two of the three (the two-scale model's lag exponent is
0.49--0.63, and its error on stillness is 0.03--0.22), and neither predicts the
follow-up's displacement better.

TASK-77 left a related lead. Runs return to a near-verbatim earlier caption
after moving away, mostly with Gemma4. A jump to a fresh place never returns,
so returns would mean a run has a limited set of places. The count was made
against a null that overstates excursions and has not been repeated.

## What an ablation arm can show

`analysis/arm_predictions.py` resamples the follow-up's runs to ask how large a
difference between two arms would show, where an arm is one network with five
prompts by eight runs. The figure is the smallest ratio detected four times in
five at the 5% level, as a median over the six networks.

| Quantity | 150 states | 400 states | 1,000 states |
| --- | --- | --- | --- |
| jitter | 1.17 | 1.13 | 1.13 |
| twin distance at the end | 1.26 | 1.31 | 1.29 |
| displacement at a lag of 50 | 1.53 | 1.72 | 2.19 |
| `tau0` | 2.21 | 2.06 | 1.95 |
| `alpha` | 1.46 | 1.36 | 1.28 |
| `V` | 1.39 | 1.36 | 1.34 |
| `Q` | 1.78 | 1.55 | 1.48 |
| memory at the end, as a difference | 0.18 | 0.17 | 0.17 |

A longer arm sharpens the wait parameters a little and nothing else. The
spread is between runs, so more runs help and more states do not.

Predictions for TASK-112's arms, written before those arms exist. The arms as
designed, with a four-fold cut in caption length, are in `ablation-arms.md`:

- **Caption length.** If length is what moves the parameters across
  captioners, capping Gemma4's captions at half their length takes its jitter
  from 0.052 to 0.043, its `tau0` from 9.5 to 5.5 and its `alpha` from 0.70 to
  0.61, and leaves `V` where it is. One cell per arm would show the change in
  jitter and not the change in `tau0`. To show a `tau0` ratio of 1.74 needs
  about twice the runs, or a four-fold contrast in length. The opposite
  outcome is also on record: captions cut mid-sentence took larger steps
  than complete ones, which were 13% smaller
  (`caption-length-by-i2t-model.md`), so the cap has to end captions at a
  sentence.
- **A fixed seed.** The pilot has answered this for Moondream3
  (`drift-and-memory.md`, "With the seed held fixed"): all six runs are on a
  cycle within 26 states, so a fixed-seed arm there has no waits to fit. With
  Gemma4 five of six runs keep moving, with four-fifths of the jitter, a ratio
  of 1.2 that is at the edge of what one cell can show. Six runs cannot say
  whether Gemma4's waits change. One cell detects a ratio of 2.2 in `tau0` and
  1.5 in `alpha`.

<!-- TODO(write-up): recheck the table against `analysis/arm_predictions.json` and the predictions against `analysis/waiting_model.json`; replace the predictions with results when TASK-113's arms have run -->

## What is still open

- What the small moves are. A second scale of movement fits the panel better
  and does not yet predict better.
- Whether a run has a limited set of places it returns to.
- What starts a jump. The waits are fitted from mean distances; no jump has
  been identified in a run. With Moondream3 it needs a new seed: with the
  seed held, every run stops on a cycle within 26 states
  (`drift-and-memory.md`, "With the seed held fixed"). Each seed's map has its
  own resting captions, 0.19 apart for the two seeds of a prompt. Whether a
  fresh-seed run spends its waits near such captions has not been checked.
