# The ablation arms: a fixed seed and shorter captions

TASK-113, the data for TASK-112. Three experiments on Flux2Klein + Gemma4, each
changing one thing from the long follow-up. Ben settled the design on
2026-12-09 with Sungyeon away. The baseline and the fixed-seed arm have run and
the short-caption arm has not, so for that arm this note holds the prediction.

| What | Script | Numbers |
| --- | --- | --- |
| which instruction shortens Gemma4's captions | `analysis/caption_instruction.py` | `analysis/caption_instruction.json` |
| what one arm can detect, and the predictions | `analysis/arm_predictions.py` | `analysis/arm_predictions.json` |
| each arm against the baseline | `analysis/arms.py` | `analysis/arms.json` |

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

## What the short-caption arm is predicted to show

The model and its parameters (`jitter`, `V`, `Q`, `tau0`, `alpha`) are in
`waiting-model.md`. The smallest ratio one arm detects against another, four
times in five at the 5% level, is 1.17 in jitter, 1.26 in twin distance, 2.21
in `tau0`, 1.46 in `alpha`, 1.39 in `V` and 1.78 in `Q`.

**Short captions.** Across the panel's captioners, a doubling of caption length
goes with 1.21 times the jitter, 1.74 times the `tau0` and 1.16 times the
`alpha`, and leaves `V` where it is. If length is what moves those parameters,
a four-fold cut divides the jitter by 1.46, `tau0` by 3.0 and `alpha` by 1.34.
From Gemma4's medians that is jitter from 0.052 to 0.036, `tau0` from 9.5 to
3.2 and `alpha` from 0.70 to 0.52. One arm would show the changes in jitter and
`tau0` and not the change in `alpha`. If the parameters stay where they are,
the differences between captioners are not a matter of length.

<!-- TODO(write-up): replace the prediction with the result from analysis/arms.json when the short-caption arm has run -->

## The data

Each arm that has finished was exported and put through the audit the panel and
the follow-up passed (`analysis/panel_audit.py`).

| Arm | Experiment | Ran | Audit |
| --- | --- | --- | --- |
| baseline | `01a25ac9` | 9--10 December, 7.9 hours | `analysis/arm_baseline_audit.json` |
| fixed seed | `01a25c78` | 10 December, 7.9 hours | `analysis/arm_fixed_seed_audit.json` |

In both, all 6,000 images decode, no caption is empty, cut off or looping, no
step was split by a restart and no embedding is missing. The fixed-seed arm
uses 8 seeds, as designed, and holds one pair of byte-identical images, from
the run that reaches a cycle.

## A rerun of the follow-up

The baseline repeats what the follow-up ran in October on this network. Over
the first 150 states, October's runs over the baseline give a jitter ratio of
1.07 (0.9996--1.14), twin distance at the end 1.11 (0.90--1.36) and a memory
difference of -0.05 (-0.17 to 0.07). No quantity's interval excludes no change.
That is also the size of difference two arms of 40 runs show when nothing
differs between them.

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
- **Twins end further apart.** Two runs of a prompt, each on its own fixed
  seed, end 1.23 times as far apart as two fresh-seed runs, and memory is lower
  by 0.11. Both intervals only just exclude no change, nine quantities are
  compared, and the rerun above moved twin distance by 1.11 with nothing
  changed, so this needs more runs before it is a finding.
- **A shared seed does not bring prompts together.** Runs of different prompts
  on the same seed end 0.609 apart, and on different seeds 0.604. Of 2,000
  shuffles of the seeds within prompts, 81% give a figure at or below 0.609.

A fixed seed therefore does not make this network's loop quieter or more
convergent over 150 states. With Gemma4 the seed is not where the jitter comes
from, which agrees with the jitter-source pilot (`drift-and-memory.md`, "Where
the jitter comes from"): a full stop added to or taken off a caption moves the
next caption by 1.08 of a jitter, and a new seed by 1.21.

<!-- TODO(write-up): check these figures against analysis/arms.json and the two audit files -->

## Left out

- **Nearby prompts.** TASK-112 AC#3 asks for a fixed-seed arm crossed with
  TASK-71's variants of some prompts. The arm here uses the follow-up's five
  prompts only.
- **A middle length.** "In about 100 words" halves the captions. A halving
  predicts a `tau0` ratio of 1.74, below what one arm detects. It is worth an
  arm only if the four-fold arm shows an effect and the question becomes how it
  grows with length.
