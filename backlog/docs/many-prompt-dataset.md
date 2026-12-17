# A many-prompt dataset for what predicts memory

TASK-115, the data for TASK-114. One step of the loop has been run for each
candidate prompt, to build the prompt set. The dataset is complete and passes
the audit: experiment `01a25fc0`, from `config/many_prompts_2x133_300.json`,
ran from 10 to 18 December 2026. Ben settled the design on 2026-12-09 with
Sungyeon away, and the choices that belong to her analysis are listed at the
end.

| What | Script | Numbers |
| --- | --- | --- |
| what each split of 400 runs can detect | `analysis/prompt_pilot.py` | `analysis/prompt_pilot.json` |
| memory at 150 states against memory at 1,000 | `analysis/follow_up_premises.py` | `analysis/follow_up_premises.json` |
| the prompt set | `analysis/prompt_set.py` | `analysis/prompt_set.json`, files in `analysis/prompt_set/` |
| the audit of the finished dataset | `analysis/panel_audit.py` | `analysis/many_prompts_audit.json` |

## In short

- 133 prompts, 3 runs each, 150 text states, on Flux2Klein + Gemma4 and
  Flux2Klein + Moondream3. That is 119,700 invocations per network, and it took
  7.1 days.
- All 798 runs are whole. Moondream3 falls into repetition loops in 23 runs of
  18 prompts, and TASK-114's analysis leaves those prompts out.
- The prompt set crosses concreteness with typicality. The two correlate at
  -0.05 in the set, against -0.51 in the panel's 20 prompts.
- How typical a prompt is belongs to the network, and more to its captioner
  than to its generator. Two networks that share a captioner rank the
  candidates at Spearman 0.59, two that share a generator at 0.39, and two that
  share neither at 0.20.
- Runs of 150 states measure how much of a prompt is kept early. Memory then is
  a weak guide to memory at 1,000 states (Spearman 0.41).

## The design

| Choice | Value |
| --- | --- |
| prompts | 133: the panel's 20 and 113 from PartiPrompts |
| runs per prompt | 3 on each network |
| horizon | 150 text states (300 invocations) |
| networks | Flux2Klein + Gemma4, Flux2Klein + Moondream3 |
| configuration | `config/many_prompts_2x133_300.json` |

**Three runs per prompt.** At 400 runs per network, two, three and four runs
per prompt detect the same size of effect: on one network a property of the
prompt has to carry 0.36, 0.35 or 0.37 of the prompt effect to be found at 80%
power. Three runs give three twin pairs per prompt, and a prompt with one failed
run still has a pair.

**Two networks.** With a second network the same figure is 0.20. No split of
one network's runs does as much. A predictor measured on each network, as
typicality is, has to carry 0.16 of what repeats on a network.

**These two networks.** They share a generator, so a difference between them is
the captioner's, and the captioner is where jitter, the length of the waits and
what a run ends up describing all differ (`waiting-model.md`,
`caption-content.md`). Both are in the panel and the long follow-up, so where
their runs end is already measured. Two networks with one generator are less
independent than two that share nothing, and the figure of 0.20 was worked out
from the follow-up's six networks, which mix both cases.

**150 text states.** Across the follow-up's 30 prompt-and-network pairs, memory
at state 150 and memory at state 1,000 rank at Spearman 0.41 (p = 0.025; Pearson
0.57). Within a network the order of the five prompts correlates anywhere from
-0.30 to 1.00. The dataset can say what predicts how much of a prompt is kept
over the first 150 states and cannot say what predicts memory at 1,000. Runs of
1,000 states over the same prompts would cost nearly seven times as much. A
150-state run measures jitter, twin distance and the waits nearly as well as a
1,000-state run does (`waiting-model.md`, "What an ablation arm can show").

<!-- TODO(write-up): check these figures against analysis/prompt_pilot.json and analysis/follow_up_premises.json -->

## The prompt set

**The candidates.** PartiPrompts (Yu et al. 2022) lists 1,632 prompts. 1,328
are 12 words or fewer, 1,275 of those do not ask for rendered writing, and
1,205 of those have a concreteness rating for at least two thirds of their
content words. With the panel's 20 that is 1,225. The word ratings cannot score
a name (Times Square would be rated by "times" and "square"), so the 169
prompts that name a place, work, brand or person are left out, and one more has
no first step on both networks. That leaves 1,055 candidates.

**Concreteness** is the mean rating of a prompt's content words, from 1
(abstract) to 5 (concrete), in the norms of Brysbaert, Warriner and Kuperman
(2014). A two-word expression the norms rate as one (living room, full moon)
counts as one. The panel's prompts keep the ratings made by hand for the pilot.
On those 20 the rule and the hand ratings correlate at 0.98.

**Typicality** is measured from one step of the loop. Each candidate is drawn
once on each network, at a seed fixed by the prompt, and captioned. The measure
is the distance from that caption to the mean of where the network's panel runs
are at states 130--149. A larger distance is a less typical prompt. A panel
prompt is measured against the other 19. The distances are ranked within each
network and the two ranks averaged. For the panel's prompts, the distance from
the caption drawn here and the distance from the first captions the panel
stored rank at 0.97 on Flux2Klein + Gemma4 and 0.88 on Flux2Klein + Moondream3.

**Typicality belongs to the network, and mostly to its captioner.** The
candidates were also drawn on ZImageTurbo + Moondream3. Over the 1,055
candidates the distances of two networks rank at:

| The two networks | Spearman |
| --- | --- |
| share a captioner (Flux2Klein and ZImageTurbo, with Moondream3) | 0.59 |
| share a generator (Flux2Klein, with Gemma4 and Moondream3) | 0.39 |
| share neither (Flux2Klein + Gemma4, ZImageTurbo + Moondream3) | 0.20 |

A prompt that starts near one network's endings is not reliably near
another's, which agrees with `caption-content.md`: no ending is shared across
networks. In TASK-114 typicality therefore has to be a predictor measured per
network.

**The table.** The 113 new prompts are taken as evenly as the candidates allow
from a five-by-five table of concreteness by typicality, with the panel's 20
counted first. Typicality is cut into fifths of the candidates. Concreteness is
cut at ratings of 3.5, 4.0, 4.4 and 4.7, because four fifths of the candidates
are rated above 4.0 and fifths of them would leave few prompts at the abstract
end. A candidate that shares three quarters of its content words with a prompt
already taken is passed over; 6 were. One cell of the table has only 2
candidates and holds 2 prompts, and every other cell holds 5 or 6.

| | Candidates | Panel | Chosen |
| --- | --- | --- | --- |
| prompts | 1,055 | 20 | 133 |
| concreteness with distance, mean rank of the two networks (Spearman) | -0.18 | -0.51 | -0.05 |
| the same on Flux2Klein + Gemma4 alone | -0.19 | -0.38 | -0.07 |
| the same on Flux2Klein + Moondream3 alone | -0.12 | -0.54 | -0.03 |
| concreteness with length in words | -0.26 | 0.48 | 0.28 |
| distance with length in words | 0.03 | 0.03 | -0.03 |
| standard deviation of concreteness | 0.52 | 0.66 | 0.84 |
| prompts rated below 3.5 | 42 | 2 | 26 |
| prompts rated below 3.0 | 25 | 1 | 15 |
| one-word prompts | 44 | 0 | 17 |

The chosen prompts with both scores are in `analysis/prompt_set/chosen.json`,
and `analysis/prompt_set/table.png` plots them against the candidates.

<!-- TODO(write-up): check these figures against analysis/prompt_set.json -->

## Cost

Each network is 133 x 3 x 300 = 119,700 invocations. In the panel the two
networks took 2.39 s and 3.25 s of wall time per invocation, measured from the
stored invocations' first start to last completion. At those rates Flux2Klein +
Gemma4 takes 3.3 GPU-days and Flux2Klein + Moondream3 takes 4.5, which is 7.8
in all on the one GPU. Embedding the captions adds about 20 minutes a network,
at the follow-up's rate of 40,000 captions in 15 minutes.

The run took 7.1 days: 2.9 for Flux2Klein + Gemma4 and 4.1 for Flux2Klein +
Moondream3, or 2.12 s and 2.96 s per invocation with the interruptions
included.

## The audit

`analysis/panel_audit.py` read every stored image, caption, timestamp, seed and
embedding, and the run's log.

- **Nothing is missing or broken.** All 119,700 images decode at 1024 by 1024,
  every caption has an embedding, no caption is empty, and every step ran as
  one batch of its network's 399 runs, in order.
- **Interruptions.** The run resumed three times: twice around a planned reboot
  on 11 December and once after the machine reset itself on 16 December. Each
  fell between stored steps, and the NVIDIA driver was the same throughout.
- **Repetition loops.** 332 of Moondream3's 59,850 captions repeat a phrase
  until they are cut off, in 23 runs of 18 prompts. Three prompts hold most of
  them (a phone, a pair of glasses under a computer monitor, a field with ten
  massive modern windmills), and 8 of the 23 runs have only one. Gemma4 has
  none.
- **Flat images.** 975 images in 9 runs are a single colour, all of them under
  a caption that asks for one.

<!-- TODO(write-up): check these figures against analysis/many_prompts_audit.json -->

## Left for TASK-114

How the analysis takes each of these is set in `prompt-predictors.md`, which
was written before the dataset was read.

- **The typicality measure.** The measure here is a stand-in taken from one
  caption at one seed. Whatever TASK-114 chooses can be computed afterwards
  from the dataset's own first captions, three per prompt and network. To keep
  the predictor independent of the outcome, where runs end should come from the
  panel and not from the new runs. A set crossed on this stand-in may be less
  well crossed on another measure.
- **The band from 3.0 to 3.5.** The word ratings undersell some concrete things
  with an abstract word in their name: a power drill is 3.2, a present 3.4, a
  massive modern windmill 3.5. The 11 prompts in this band need rating by hand
  before concreteness is modelled.
- **Short abstract prompts.** Of the 15 prompts rated below 3.0, 13 are a single
  word, because that is how PartiPrompts writes abstract prompts (hope, peace,
  inertia). Of the other 118, 4 are a single word and 14 are one or two. Among
  one- and two-word prompts concreteness spans the whole scale, so its effect
  can be estimated within them, and length's effect among concrete prompts.
  Abstract and long is not in the set.
- **The first step.** A one-word abstract prompt is likely to lose most of what
  it loses at the first image. Twin distance at the first caption should be
  reported beside twin distance at the end, to separate what is lost at the
  first step from what is forgotten afterwards.
- **Complexity and matched pairs.** TASK-114 also lists compositional
  complexity and TASK-71's kinds of prompt change as predictors. The set is not
  built to vary complexity, though length in words and PartiPrompts' own
  challenge labels are recorded for every prompt. It holds no matched pairs:
  with 70% of the variation in twin distance belonging to the single pair,
  three runs a prompt could show only a large difference within a pair.
