# The ablation arms: a fixed seed and shorter captions

TASK-113, the data for TASK-112. Three experiments on Flux2Klein + Gemma4, each
changing one thing from the long follow-up. Ben settled the design on
2026-12-09 with Sungyeon away. All three have run.

| What | Script | Numbers |
| --- | --- | --- |
| which instruction shortens Gemma4's captions | `analysis/caption_instruction.py` | `analysis/caption_instruction.json` |
| what one arm can detect, and the predictions | `analysis/arm_predictions.py` | `analysis/arm_predictions.json` |
| each arm against the baseline and against each other | `analysis/arms.py` | `analysis/arms.json` |

## The design

| Arm | What changes | Configuration |
| --- | --- | --- |
| baseline | nothing | `config/arm_baseline_flux2klein_gemma4_300.json` |
| fixed seed | each run keeps one text-to-image seed at every step | `config/arm_fixed_seed_flux2klein_gemma4_300.json` |
| short captions | Gemma4 is asked to "Describe this image in three sentences." | `config/arm_short_captions_flux2klein_gemma4_300.json` |

Every arm is the follow-up's five prompts by eight runs, to 150 text states
(300 invocations), with Qwen3Embed embeddings. One arm is 12,000 invocations
and about 8 hours at the 2.39 s an invocation the network took in the panel,
so the three take about a day on the one GPU.

**Flux2Klein + Gemma4.** The caption-length arm changes the captioner's
instruction, and Moondream3's captioning takes none. With the seed held fixed,
Moondream3's runs stop on a cycle within 26 states and Gemma4's mostly keep
moving (`drift-and-memory.md`, "With the seed held fixed"), so Gemma4 is the
captioner whose fixed-seed waits are unknown.

**150 text states.** One arm of 40 runs learns almost nothing more from 1,000
states than from 150, because the spread is between runs (`waiting-model.md`,
"What an ablation arm can show").

**A baseline run now.** The follow-up ran the same five prompts by eight runs
on this network in October. A step regenerated in December from its stored
caption and seed gives a different image from the stored one, by a pixel rms of
0.012, and its caption is a whole jitter away (`analysis/jitter_source.json`).
Arms are therefore compared with a baseline generated in the same session.

**Eight seeds crossed with five prompts.** In the fixed-seed arm, run number
_k_ of every prompt uses the same seed, so each seed's map is seen from five
starting prompts.

## The caption instruction

The arm sets caption length by what the captioner is asked, never by a token
ceiling: captions cut off mid-sentence took larger steps
(`caption-length-by-i2t-model.md`). Each candidate instruction was tried on 80
stored images of this network's follow-up runs, the first image of each run and
the one at text state 500.

| Instruction | Words, median (10th--90th) | Share of the default's length | End at a sentence end | Laid out with markdown | Distance to the default's caption |
| --- | --- | --- | --- | --- | --- |
| Describe this image. | 218 (168--276) | 1.00 | 100% | 98% | 0 |
| ... in about 100 words. | 97 (87--105) | 0.45 | 100% | 0% | 0.110 |
| ... briefly. | 59 (31--89) | 0.27 | 100% | 11% | 0.147 |
| ... in three sentences. | 55 (47--64) | 0.25 | 100% | 0% | 0.149 |
| ... in about 50 words. | 43 (38--49) | 0.20 | 100% | 0% | 0.166 |
| ... in two sentences. | 38 (30--45) | 0.17 | 100% | 0% | 0.197 |
| ... in one sentence. | 19 (13--27) | 0.09 | 100% | 0% | 0.262 |

Two captions of different images under the default instruction are a median of
0.284 apart.

"In three sentences" gives a four-fold cut, which is the contrast the
predictions below need, and its captions are about as long as Moondream3's (51
words in the panel). Under every instruction, each caption ends at a sentence
end.

The instruction changes more than length. Under the default instruction 98% of
captions are laid out with bold headings and bullet lists. Under the shorter
instructions the captions are plain sentences. A difference between this arm
and the baseline is the effect of the instruction, of which length is one part.

<!-- TODO(write-up): check these figures against analysis/caption_instruction.json -->

## What an arm can detect

The model and its parameters (`jitter`, `V`, `Q`, `tau0`, `alpha`) are in
`waiting-model.md`. The smallest ratio one arm detects against another, four
times in five at the 5% level, is 1.17 in jitter, 1.26 in twin distance, 2.21
in `tau0`, 1.46 in `alpha`, 1.39 in `V` and 1.78 in `Q`.

## The data

Each arm was exported and put through the audit the panel and the follow-up
passed (`analysis/panel_audit.py`).

| Arm | Experiment | Ran | Audit |
| --- | --- | --- | --- |
| baseline | `01a25ac9` | 9--10 December, 7.9 hours | `analysis/arm_baseline_audit.json` |
| fixed seed | `01a25c78` | 10 December, 7.9 hours | `analysis/arm_fixed_seed_audit.json` |
| short captions | `01a25e2a` | 10 December, 7.4 hours | `analysis/arm_short_captions_audit.json` |

In all three, all 6,000 images decode, no caption is empty, cut off or looping,
no step was split by a restart and no embedding is missing. The fixed-seed arm
uses 8 seeds, as designed, and holds one group of byte-identical images, from
the run that reaches a cycle. The short-caption arm's captions have a median of
54 words against the baseline's 213, and none of its images is byte-identical
to another.

## A rerun of the follow-up

The baseline repeats what the follow-up ran in October on this network. Over
the first 150 states, October's runs over the baseline give a jitter ratio of
1.07 (0.9996--1.14), twin distance at the end 1.11 (0.90--1.36) and a memory
difference of -0.05 (-0.17 to 0.07). No quantity's interval excludes no change.
That is also the size of difference two arms of 40 runs show when nothing
differs between them.

Every arm's comparison with the baseline shares the baseline's draw of 40 runs.
`arms.py` therefore also sets each arm against October's runs, and a difference
is read as one only where it shows against both.

## With the seed held fixed

`analysis/arms.py`, the fixed-seed arm over the baseline, with 95% intervals
from resampling each arm's runs within prompt:

| Quantity | Baseline | Fixed seed | Ratio |
| --- | --- | --- | --- |
| jitter | 0.049 | 0.048 | 0.99 (0.92--1.06) |
| `V` | 0.22 | 0.30 | 1.35 (0.99--1.84) |
| `Q` | 0.46 | 0.47 | 1.02 (0.68--1.55) |
| `tau0` | 5.0 | 4.2 | 0.85 (0.46--1.58) |
| `alpha` | 0.54 | 0.41 | 0.76 (0.59--0.99) |
| twin distance at the end | 0.33 | 0.41 | 1.23 (1.04--1.46) |
| stranger distance at the end | 0.58 | 0.60 | 1.04 (0.99--1.10) |
| displacement at a lag of 50, less the jitter | 0.10 | 0.08 | 0.84 (0.60--1.17) |
| memory at the end | 0.46 | 0.35 | -0.11 (-0.22 to -0.002), a difference |

- **The jitter does not fall.** With Gemma4, a run on one seed moves as much
  from one caption to the next as a run on fresh seeds. The pilot's six runs
  had suggested four fifths.
- **One run in 40 reaches a cycle**, a caption that repeats from state 108. The
  other 39 give 150 different captions.
- **The waits may have a heavier tail.** `alpha` is 0.76 of the baseline's
  (0.59--0.99) and 0.71 of October's (0.55--0.90). It is the one quantity whose
  interval excludes no change against both. The predicted smallest detectable
  ratio is 1.46, so this is at the edge of what one arm shows.
- **Twin distance is not shown to change.** Two runs of a prompt, each on its
  own fixed seed, end 1.23 times as far apart as two of the baseline's runs
  (1.04--1.46), and 1.11 times as far as two of October's (0.92--1.34). The
  baseline's twin distance, 0.33, is the lowest of the four sets of runs:
  October's is 0.37, the fixed-seed arm's 0.41 and the short-caption arm's
  0.40.
- **A shared seed does not bring prompts together.** Runs of different prompts
  on the same seed end 0.609 apart, and on different seeds 0.604. Of 2,000
  shuffles of the seeds within prompts, 81% give a figure at or below 0.609.

A fixed seed therefore does not make this network's loop quieter or more
convergent over 150 states. With Gemma4 the seed is not where the jitter comes
from, which agrees with the jitter-source pilot (`drift-and-memory.md`, "Where
the jitter comes from"): a full stop added to or taken off a caption moves the
next caption by 1.08 of a jitter, and a new seed by 1.21.

<!-- TODO(write-up): check these figures against analysis/arms.json (`over_the_baseline`, `over_each_other_arm`) and the audit files -->

## With shorter captions

Across the panel's captioners, a doubling of caption length goes with 1.21
times the jitter, 1.74 times the `tau0` and 1.16 times the `alpha`, and leaves
`V` where it is (`waiting-model.md`). The arm's captions are 0.25 of the
baseline's length (a mean of 54 words against 218). If length is what moves
those parameters, that divides the jitter by 1.47, `tau0` by 3.0 and `alpha` by
1.34.

| Quantity | Baseline | Short captions | Ratio | Length predicts | Ratio to October's runs |
| --- | --- | --- | --- | --- | --- |
| jitter | 0.049 | 0.051 | 1.04 (0.95--1.13) | 0.68 | 0.97 (0.89--1.06) |
| `V` | 0.22 | 0.22 | 1.01 (0.63--1.60) | 1.08 | 0.85 (0.54--1.33) |
| `Q` | 0.46 | 0.77 | 1.66 (1.13--2.45) | 0.77 | 2.00 (1.23--3.24) |
| `tau0` | 5.0 | 8.0 | 1.61 (0.91--2.86) | 0.33 | 1.31 (0.70--2.46) |
| `alpha` | 0.54 | 0.51 | 0.95 (0.71--1.26) | 0.74 | 0.88 (0.67--1.15) |
| twin distance at the end | 0.33 | 0.40 | 1.22 (1.01--1.47) | | 1.10 (0.89--1.34) |
| stranger distance at the end | 0.58 | 0.60 | 1.03 (0.98--1.08) | | 1.01 (0.96--1.06) |
| displacement at a lag of 50, less the jitter | 0.10 | 0.08 | 0.78 (0.52--1.18) | | 0.71 (0.48--1.04) |
| memory at the end | 0.46 | 0.35 | -0.11 (-0.24 to 0.01), a difference | | -0.06 (-0.20 to 0.07) |

- **The jitter does not fall.** A caption a quarter as long moves as far from
  one state to the next. The predicted 0.68 is outside the interval against
  the baseline and against October's runs.
- **The waits do not shorten.** The predicted `tau0` ratio of 0.33 is outside
  both intervals, and the estimate is on the other side of 1.
- **`alpha` is not settled.** The predicted 0.74 is inside both intervals, as
  is no change. One arm was sized not to show it.
- **`Q` rises**, to 1.66 times the baseline's and 2.00 times October's. `Q` is
  the squared distance from where a prompt starts its runs to the middle of the
  region the runs then move in. Length predicted a fall.
- **Captions come back.** 27 of the 40 runs return to a caption they have
  already given, and 5.1% of all states carry one. On 2.1% of the steps after
  state 75, in 15 runs, the caption is word for word the one before it,
  written for a different image. The 80 runs of the baseline and of October
  hold no repeated caption. Moondream3, whose captions are this long, repeats
  on 3.3% of late steps with this generator in the panel
  (`drift-and-memory.md`, "Runs that freeze").
- **Twin distance and memory are not shown to change**, for the reason given
  under the fixed seed. The two arms are level with each other: the
  short-caption arm's twin distance is 0.99 of the fixed-seed arm's
  (0.84--1.17).

Caption length is therefore not what sets the jitter or the waits. The
captioners' differences in those (`waiting-model.md`, medians by captioner)
belong to something else about them. Exact repeats of a caption do come with
short captions. The arm changes the instruction, which removes the markdown
layout along with three quarters of the words, so it shows that neither moves
the jitter. It runs to 150 states and says nothing about later ones.

<!-- TODO(write-up): check these figures against analysis/arms.json and analysis/arm_short_captions_audit.json -->

## Left out

- **Nearby prompts.** TASK-112 asked whether a prompt and TASK-71's variants
  of it end at the same fixed point under one seed. With Gemma4 the question
  has no answer, because 39 of 40 fixed-seed runs reach no cycle. It needs a
  fixed-seed arm with Moondream3, whose pilot runs all reach one within 26
  states. Ben deferred it on 2026-12-11.
- **Memory itself.** One arm detects a difference in memory of 0.18, and both
  arms sit 0.11 below the baseline and 0.06 below October's runs. A difference
  of 0.1 needs about four times the runs. Whether to run them is to be decided
  once the many-prompt dataset is in, which sets a long captioner against a
  short one on 133 prompts.
- **A middle length.** "In about 100 words" halves the captions. The four-fold
  cut moves neither the jitter nor `tau0`, so a halving has no effect to trace.
