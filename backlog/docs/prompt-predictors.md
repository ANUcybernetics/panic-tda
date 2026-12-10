# What predicts how much of a prompt a run keeps: the analysis, set before the data

TASK-114, on the dataset of TASK-115 (`many-prompt-dataset.md`). This note and
`analysis/prompt_predictors.py` were committed on 2026-12-10, while the dataset
was being generated and before any of it was read. The script has been run on
the panel's 20 prompts to check that it runs, and on made-up data with a known
effect, which it recovers. Ben accepted the plan on 2026-12-11 with Sungyeon
away, adding the hand ratings described under the predictors.

| What | Script | Numbers |
| --- | --- | --- |
| the model, its checks and the held-out fit | `analysis/prompt_predictors.py` | `analysis/prompt_predictors.json` |

<!-- TODO(write-up): add the results from analysis/prompt_predictors.json when the dataset has been exported and audited, under the headings below, and say for each rule in "What counts" which way it went -->

## The hypothesis

Iterated learning (Griffiths & Kalish 2007) has a chain move toward what its
learners expect. A prompt the network already tends toward should then be kept,
and one far from it should be lost fastest. Typicality should predict how much
of a prompt is kept better than concreteness does.

## What is modelled

Memory is `(stranger - twin) / (stranger - jitter)`, and a prompt near the
middle of the set scores lower whatever its runs do. Its two parts are modelled
separately, per prompt and network, over text states 130--149:

- **spread**, the prompt's twin distance, a mean over the three pairs of its
  three runs;
- **position**, the prompt's mean distance to the other prompts' runs.

Each is put on a standard scale within its network, which takes out the
network's level and its jitter. Memory is reported per prompt and not modelled.

## The predictors

| Predictor | Measured as | Varies by |
| --- | --- | --- |
| concreteness | mean rating of the prompt's content words (Brysbaert, Warriner & Kuperman 2014), as stored in `analysis/prompt_set/chosen.json` | prompt |
| atypicality | distance from one caption of the prompt, drawn at a seed of its own for the prompt set, to where the network's panel runs are at states 130--149 | prompt and network |
| words | logarithm of the prompt's length in words | prompt |

The word ratings undersell concrete things with an abstract word in their
name: a power drill is 3.2 and a present 3.4. The 11 prompts the norms rate
3.0--3.5 are rated by hand before the export is read, each prompt as a whole on
the norms' scale of 1 to 5, and the hand rating replaces the norms' for those
prompts (`analysis/prompt_set/hand_ratings.json`).

Atypicality comes from a caption that is not in the dataset and from the
panel's endings, so it shares no run with either outcome. Each predictor is put
on a standard scale within its network.

## The model

One least-squares fit per outcome, of the outcome on the three predictors, over
both networks' rows together: 266 rows from 133 prompts. A coefficient is then
the change in the outcome, in standard deviations, for one standard deviation
of the predictor with the other two held.

- **Intervals** come from resampling prompts 2,000 times, a prompt's two rows
  together.
- **p values** come from shuffling the outcome between prompts 5,000 times,
  again keeping a prompt's two rows together.
- **The test of the hypothesis** is one number: the size of atypicality's
  coefficient on spread less the size of concreteness's, with its interval from
  the same resamples.
- **Held out.** Prompts are split into five folds, 50 times over. Each model is
  fitted on four folds and scored on the fifth as the share of the
  within-network variance it predicts. The models scored are each predictor
  alone, concreteness with atypicality, and all three.

Two outcomes by three predictors is six coefficients. The checks below are
refits of the same model and are read for whether the six hold, not as further
tests.

## What the data can show

A prompt's spread is a mean over three pairs that share runs. From the
follow-up's pairs, about 0.63 of its variance between prompts is noise
(`analysis/prompt_pilot.json`, a reliability of 0.37). A property of the prompt
has to carry 0.20 of the prompt's effect to be found four times in five, and
0.27 of it to be told from a second predictor correlated with it at 0.5.
Concreteness and atypicality correlate at -0.05 in the set. The script reports
the noise share for each network from the dataset's own variance, and a
held-out share is read against one less that.

## What counts

- **For the hypothesis:** atypicality's coefficient on spread is positive with
  an interval that excludes zero, and the difference of sizes has an interval
  above zero.
- **Against it:** the difference of sizes has an interval below zero, which is
  concreteness predicting spread better.
- **Neither:** any other outcome. If no coefficient on spread has an interval
  that excludes zero, the statement is that no property measured here carries a
  fifth of the prompt's effect.
- **A predictor predicts** an outcome if its model's held-out share is above
  zero in every one of the 50 splits' means for both networks taken together.
- **Position** is read the same way and is not part of the hypothesis. An
  atypical prompt starts far from the others by construction. What the
  iterated-learning reading expects is that it ends nearer to them than it
  started, which is atypicality's coefficient on position at the first caption
  against the one at the end.

## Checks on the fit

Each is the same model refitted:

- atypicality measured from the dataset's own three first captions per prompt
  and network, in place of the stored one;
- without the 11 prompts rated by hand, and with the norms' ratings for them;
- without the 17 one-word prompts, since 13 of the 15 prompts rated below 3.0
  are single words;
- without the panel's 20 prompts, whose concreteness was rated by hand and
  whose runs define where a network's runs end;
- on ranks.

## Looked at and not tested

- a slope for each network, and the difference between them;
- spread and position at the first caption, as outcomes and as a fourth
  predictor of the value at the end, to separate what is lost at the first
  image from what is forgotten afterwards;
- the outcomes by PartiPrompts category and the panel's tiers.

## Which runs are read

All of them, if the export passes the audit. A prompt with a run that failed or
that the audit flags as an empty or looping caption is left out on both
networks. Runs that slide into images with almost nothing in them are kept:
that is something the loop does to a prompt.

## Not in this analysis

- **Compositional complexity and TASK-71's kinds of change.** The set does not
  vary them (`many-prompt-dataset.md`, "Left for TASK-114"). Length in words
  stands in for complexity.
- **Memory at 1,000 states.** Memory at 150 states is a weak guide to it
  (Spearman 0.41), so what is explained is how much of a prompt is kept over
  the first 150.
