# The ablation arms: a fixed seed and shorter captions

TASK-113, the data for TASK-112. Three experiments on Flux2Klein + Gemma4, each
changing one thing from the long follow-up. Ben settled the design on
2026-12-09 with Sungyeon away. The arms have not finished, so this note holds
the design and what each arm is predicted to show.

| What | Script | Numbers |
| --- | --- | --- |
| which instruction shortens Gemma4's captions | `analysis/caption_instruction.py` | `analysis/caption_instruction.json` |
| what one arm can detect, and the predictions | `analysis/arm_predictions.py` | `analysis/arm_predictions.json` |
| each arm against the baseline | `analysis/arms.py` | `analysis/arms.json` (once the arms have run) |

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

## What each arm is predicted to show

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

**A fixed seed.** In the pilot of six runs, five kept moving to 150 states with
about four fifths of the fresh-seed jitter, and one reached a cycle. A ratio of
1.2 in jitter is at the edge of what one arm shows. The arm adds the number of
runs in 40 that reach a cycle, and whether the waits change: the model has no
prediction for `tau0` and `alpha` under a fixed seed, and one arm detects a
ratio of 2.2 and 1.5 in them.

<!-- TODO(write-up): replace the predictions with results from analysis/arms.json when the arms have run -->

## Left out

- **Nearby prompts.** TASK-112 AC#3 asks for a fixed-seed arm crossed with
  TASK-71's variants of some prompts. The arm here uses the follow-up's five
  prompts only.
- **A middle length.** "In about 100 words" halves the captions. A halving
  predicts a `tau0` ratio of 1.74, below what one arm detects. It is worth an
  arm only if the four-fold arm shows an effect and the question becomes how it
  grows with length.
