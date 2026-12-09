# A many-prompt dataset for what predicts memory: the proposed design

TASK-115, the data for TASK-114. This is a proposal. One step of the loop has
been run for each candidate prompt, to build the prompt set. The dataset itself
has not been started and needs Sungyeon's agreement first.

| What | Script | Numbers |
| --- | --- | --- |
| what each split of 400 runs can detect | `analysis/prompt_pilot.py` | `analysis/prompt_pilot.json` |
| memory at 150 states against memory at 1,000 | `analysis/follow_up_premises.py` | `analysis/follow_up_premises.json` |
| the prompt set | `analysis/prompt_set.py` | `analysis/prompt_set.json`, files in `analysis/prompt_set/` |

## In short

- 133 prompts, 3 runs each, 150 text states, on Flux2Klein + Gemma4 and
  ZImageTurbo + Moondream3. That is 119,700 invocations per network and about 9
  GPU-days.
- The prompt set crosses concreteness with typicality. The two correlate at
  -0.08 in the set, against -0.57 in the panel's 20 prompts.
- How typical a prompt is belongs mostly to the network. The two networks rank
  the 1,228 candidate prompts at Spearman 0.23.
- Runs of 150 states measure how much of a prompt is kept early. Memory then is
  a weak guide to memory at 1,000 states (Spearman 0.41).
- Five things are left to settle with Sungyeon before any GPU time. They are
  listed at the end.

## The design

| Choice | Value |
| --- | --- |
| prompts | 133: the panel's 20 and 113 from PartiPrompts |
| runs per prompt | 3 on each network |
| horizon | 150 text states (300 invocations) |
| networks | Flux2Klein + Gemma4, ZImageTurbo + Moondream3 |
| configuration | `config/many_prompts_2x133_300.json` |

**Three runs per prompt.** At 400 runs per network, two, three and four runs
per prompt detect the same size of effect: on one network a property of the
prompt has to carry 0.36, 0.35 or 0.37 of the prompt effect to be found at 80%
power. Three runs give three twin pairs per prompt, and a prompt with one failed
run still has a pair.

**Two networks.** With a second network the same figure is 0.20. No split of
one network's runs does as much. A predictor measured on each network, as
typicality is, has to carry 0.16 of what repeats on a network.

**These two networks.** Both are in the panel and the long follow-up, so where
their runs end is already measured. They differ in generator and in captioner,
so a difference between them cannot be assigned to either model.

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
1,208 of those have a concreteness rating for at least two thirds of their
content words. With the panel's 20 that is 1,228 candidates.

**Concreteness** is the mean rating of a prompt's content words, from 1
(abstract) to 5 (concrete), in the norms of Brysbaert, Warriner and Kuperman
(2014). The panel's prompts keep the ratings made by hand for the pilot. On
those 20 the rule and the hand ratings correlate at 0.98.

**Typicality** is measured from one step of the loop. Each candidate is drawn
once on each network, at a seed fixed by the prompt, and captioned. The measure
is the distance from that caption to the mean of where the network's panel runs
are at states 130--149. A larger distance is a less typical prompt. A panel
prompt is measured against the other 19. The distances are ranked within each
network and the two ranks averaged. For the panel's prompts, the distance from
the caption drawn here and the distance from the first captions the panel
stored rank at 0.97 on Flux2Klein + Gemma4 and 0.85 on ZImageTurbo + Moondream3.

**Typicality is mostly the network's own.** Over the 1,228 candidates the two
networks' distances rank at Spearman 0.23 (0.49 over the panel's 20). A prompt
that starts near one network's endings is not reliably near the other's, which
agrees with `caption-content.md`: no ending is shared across networks. In
TASK-114 typicality therefore has to be a predictor measured per network.

**The table.** The 113 new prompts are taken as evenly as the candidates allow
from a five-by-five table of concreteness by typicality, with the panel's 20
counted first. Typicality is cut into fifths of the candidates. Concreteness is
cut at ratings of 3.5, 4.0, 4.4 and 4.7, because four fifths of the candidates
are rated above 3.9 and fifths of them would leave few prompts at the abstract
end. A candidate that shares three quarters of its content words with a prompt
already taken is passed over (Times Square, Times Square during the day); 7
were. Every cell of the table holds 5 or 6 prompts.

| | Candidates | Panel | Chosen |
| --- | --- | --- | --- |
| prompts | 1,228 | 20 | 133 |
| concreteness with distance, mean rank of the two networks (Spearman) | -0.26 | -0.57 | -0.08 |
| the same on Flux2Klein + Gemma4 alone | -0.19 | -0.38 | -0.08 |
| the same on ZImageTurbo + Moondream3 alone | -0.22 | -0.61 | -0.04 |
| concreteness with length in words | -0.27 | 0.48 | 0.13 |
| distance with length in words | 0.10 | 0.02 | 0.01 |
| standard deviation of concreteness | 0.52 | 0.66 | 0.87 |
| prompts rated below 3.5 | 68 | 2 | 30 |
| prompts rated below 3.0 | 27 | 1 | 16 |
| one-word prompts | 44 | 0 | 15 |

The chosen prompts with both scores are in `analysis/prompt_set/chosen.json`,
and `analysis/prompt_set/table.png` plots them against the candidates.

<!-- TODO(write-up): check these figures against analysis/prompt_set.json -->

## Cost

Each network is 133 x 3 x 300 = 119,700 invocations. In the panel the same two
networks took 2.39 s and 4.21 s of wall time per invocation (2.41 s and 4.24 s
in the follow-up), measured from the stored invocations' first start to last
completion. At those rates Flux2Klein + Gemma4 takes 3.3 GPU-days and
ZImageTurbo + Moondream3 takes 5.8, which is 9.1 in all on the one GPU.
Embedding the captions is not included.

## To settle before launch

- **The typicality measure.** The measure here is a stand-in taken from one
  caption at one seed. TASK-114 owns the choice of measure. Whatever is chosen
  can be recomputed afterwards from the dataset's own first captions, three per
  prompt and network. A set crossed on this stand-in may be less well crossed
  on another measure.
- **Names rated as abstract.** The word ratings score a name by its common
  words, so Times Square (3.2) and the Great Pyramid (3.4) sit in the lowest
  concreteness band with gender and a present. The 30 prompts below 3.5 need
  rating by hand, as the panel's were.
- **Short abstract prompts.** Of the 16 prompts rated below 3.0, 11 are a single
  word and 13 are one or two words, because that is how PartiPrompts writes
  abstract prompts (hope, peace, imaginary numbers). Of the other 117, 4 are a
  single word and 24 are one or two. At the abstract end the set cannot tell
  concreteness from a very short prompt.
- **Complexity and matched pairs.** TASK-114 also lists compositional
  complexity and TASK-71's kinds of prompt change as predictors. The set is not
  built to vary complexity and holds no matched pairs. Pairs would be extra
  prompts.
- **The second network.** Flux2Klein + Moondream3 in place of ZImageTurbo +
  Moondream3 would hold the generator fixed, so a difference between the two
  networks would be the captioner's, and at the panel's 3.25 s per invocation it
  would take 4.5 GPU-days in place of 5.8. Its typicality would need the first
  step run again for that network, about two hours.
