# What predicts how much of a prompt a run keeps: the analysis, set before the data

TASK-114, on the dataset of TASK-115 (`many-prompt-dataset.md`). This note and
`analysis/prompt_predictors.py` were committed on 2026-12-10, while the dataset
was being generated and before any of it was read. The script has been run on
the panel's 20 prompts to check that it runs, and on made-up data with a known
effect, which it recovers. Ben accepted the plan on 2026-12-11 with Sungyeon
away, changing how concreteness is measured as described under the predictors.

| What | Script | Numbers |
| --- | --- | --- |
| the model, its checks and the held-out fit | `analysis/prompt_predictors.py` | `analysis/prompt_predictors.json` |
| concreteness rated as a whole, and which measure the fit uses | `analysis/prompt_ratings.py` | `analysis/prompt_ratings.json`, files in `analysis/prompt_set/ratings/` |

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

The word ratings undersell a concrete thing with an abstract word in its
name: power is rated 2.0 and drill 4.4, so a power drill is 3.2. The rule does
this across the whole set. Ben proposed on 2026-12-11 that the prompts be rated
as wholes, by a language model with a person's ratings as the check:

- **The raters' rating.** Three raters, each a separate session of Claude Fable
  5.2 given only the list of prompts in its own shuffled order and the norms'
  instructions reworded for phrases, rate every prompt from 1 to 5. None is told
  what the ratings are for. A prompt's rating is the mean of the three.
- **A person's order.** Ben judges every pair of 20 prompts, five from each of
  four bands of the word-norm score, for which is the more concrete: 190 pairs,
  each once, in an order and with sides shuffled for him
  (`analysis/prompt_compare.py`). The definition is the one the raters had
  (`analysis/prompt_set/ratings/instructions_pairs.txt`), and he sees neither
  the raters' ratings nor the norms' scores for the 20. A prompt's score is the
  number of its 19 pairs it was chosen in. Sungyeon judges the same pairs
  independently, which gives the agreement of two people to set beside the
  agreement of a person with the raters, and anyone else who judges them adds
  to that comparison. The rule below uses Ben's scores only.
- **The rule, set before the two are compared.** If the raters' mean and Ben's
  scores rank the 20 prompts at Spearman 0.8 or above, the predictor is the
  raters' mean rating of the whole prompt, and the word norms are a check.
  Below 0.8, the predictor stays the word norms and the raters' mean is the
  check.

Until 2026-12-19 each person was to rate the 20 from 1 to 5, as the raters did.
Ben changed that to pairs before anyone had rated, because a place on the scale
felt arbitrary to him and the rule reads only the order. The raters' mean ties
some of the 20, and an order that never contradicts it still correlates with it
at 0.997, so the threshold stands. The change leaves untested whether the
raters use the scale as a person would; the refit on ranks under "Checks on the
fit" is the guard against that. One person's choices also give a count of
circular triads (a over b, b over c, c over a), which is reported as how
consistent that person was.

The three raters agree with each other at Spearman 0.98--0.99, with a mean
difference of 0.05--0.06 between any two, which says the rating is stable and
not that it is right: they are sessions of one model. Their mean and the word
norms rank the 133 prompts at 0.62. The whole-prompt rating spreads the set
more (a standard deviation of 1.18 against 0.84) and puts 24 prompts below 3
where the norms put 15. The set was crossed on the word norms, so the
whole-prompt rating is less well crossed with atypicality: -0.33, against the
norms' -0.05. At a correlation of 0.3 between two predictors, one has to carry
0.22 of the prompt's effect to be told from the other, against 0.20 with none
(`analysis/prompt_pilot.json`).

<!-- TODO(write-up): check these figures against analysis/prompt_ratings.json, and add Ben's agreement with the raters, his circular triads, the agreement between people, and which measure the rule chose -->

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
- with the other measure of concreteness, the word norms or the whole-prompt
  rating, whichever the rule above leaves out;
- without the 17 one-word prompts, since 13 of the 15 prompts rated below 3.0
  are single words;
- without the panel's 20 prompts, whose concreteness was rated by hand and
  whose runs define where a network's runs end;
- with the prompts the audit flags kept (see "Which runs are read"). This check
  was added after the audit and before any outcome was read;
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

The audit (`many-prompt-dataset.md`) finds no failed run and no empty caption,
and flags looping Moondream3 captions in 23 runs of 18 prompts. That leaves 115
prompts. The rule takes more from the abstract end: of the 15 prompts the word
norms rate below 3.0 it drops 5. Concreteness and atypicality stay crossed on the
word norms, at -0.03 on Flux2Klein + Gemma4 and 0.04 on Flux2Klein +
Moondream3. With fewer prompts, the share of the prompt's effect a property has
to carry rises from 0.20 to about 0.23, taking it to scale with the number of
prompts.

## Not in this analysis

- **Compositional complexity and TASK-71's kinds of change.** The set does not
  vary them (`many-prompt-dataset.md`, "Left for TASK-114"). Length in words
  stands in for complexity.
- **Memory at 1,000 states.** Memory at 150 states is a weak guide to it
  (Spearman 0.41), so what is explained is how much of a prompt is kept over
  the first 150.
