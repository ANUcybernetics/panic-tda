# Who decides: the prompt, the models or chance

A second reading of the panel (experiment `01a09e21`: 16 networks, 20 prompts,
two runs per prompt, 150 text states) and the long follow-up (`01a10613`: 6
networks, 5 prompts, eight runs per prompt, 1,000 text states), separate from
the one in `drift-and-memory.md`. In both experiments every generator meets
every captioner on every prompt, and the runs of one prompt in one network
differ only in their seeds. The distance between runs can therefore be divided
among its causes, and the division answers both research questions. A run's age
here is its number of times round the loop, which is its text state plus one.

| What | Script | Numbers |
| --- | --- | --- |
| the split, the law and variety | `analysis/who_decides.py` | `analysis/who_decides.json`, figure in `analysis/who_decides/` |
| the split along named concepts | `analysis/named_shares.py` | `analysis/named_shares.json` |
| which objects two runs lose | `analysis/same_losses.py` | `analysis/same_losses.json` |
| one spread of lifetimes, against the trap model | `analysis/lifetimes.py` | `analysis/lifetimes.json` |
| the image vectors, and checks on them | `analysis/image_embedding.py` | `analysis/image_embedding.json` |

## In short

- **Runs stay about as far apart as they start, and the reason changes.** After
  one time round, the prompt accounts for 81% of the spread between images and
  chance for 18%. After 150 it is 29% and 66%. In the follow-up at 1,000 it is
  19% and 72%.
- **Forgetting follows a law with two numbers.** Each time a run's age doubles,
  the odds of the prompt against chance fall by about a quarter. Fitted to 150
  states, the law puts memory at 1,000 within 0.04 of what is seen, on the low
  side.
- **The models' own share is small, but networks keep different parts of a
  prompt.** What a prompt does in every network falls from 68% of the spread to
  5% over 1,000 states. What it does in one network only stays near 15%.
- **Two runs of a prompt lose mostly the same things, and networks different
  ones.** Followed object by object, twins agree on what they keep about twice as
  well as runs in networks that share no model. Twins also come to share new
  things: about a quarter of what they share at the end of the panel.
- **The prompt keeps the things in a picture better than its colours.** Colours
  start with more chance in them. They do not fade faster.

## The split

    spread = prompt + models + chance

Each part is a difference between mean inner products of runs that share some
things and not others, always of two different runs. No part is fitted.

- **chance** is the spread of runs alike in everything but their seeds, less the
  jitter: the run's own offset of `drift-and-memory.md`.
- **prompt** is what two runs of a prompt share within a network. Memory is
  prompt over prompt plus chance. One part is common to all networks and the
  rest is particular to one.
- **models** is what runs of different prompts share for having a generator, a
  captioner or both in common.

![Why runs differ, by age, and the odds of prompt against chance](../../analysis/who_decides/shares.png)

Shares of the spread in per cent, first state to last age bin:

| Ruler | Spread, end over start | Prompt, in every network | Prompt, in one network only | Models | Chance |
| --- | --- | --- | --- | --- | --- |
| **the panel** | | | | | |
| images, EmbeddingGemma 2 | 1.06 (1.03--1.09) | 66 to 14 | 15 to 15 | 1 to 5 | 18 to 66 |
| captions, EmbeddingGemma 2 | 0.97 (0.95--1.01) | 59 to 12 | 14 to 15 | 4 to 9 | 23 to 65 |
| captions, Qwen3Embed | 1.00 (0.97--1.03) | 65 to 17 | 12 to 14 | 6 to 12 | 18 to 57 |
| captions, BGE-M3 | 1.08 (1.06--1.11) | 57 to 14 | 16 to 14 | 7 to 12 | 20 to 60 |
| **the follow-up** | | | | | |
| images, EmbeddingGemma 2 | 1.05 (1.04--1.06) | 68 to 5 | 15 to 14 | 0 to 9 | 16 to 72 |
| captions, EmbeddingGemma 2 | 0.94 (0.93--0.95) | 61 to 4 | 14 to 12 | 6 to 16 | 20 to 68 |
| captions, Qwen3Embed | 1.07 (1.05--1.09) | 63 to 6 | 12 to 13 | 10 to 24 | 15 to 57 |
| captions, BGE-M3 | 1.11 (1.09--1.13) | 54 to 5 | 18 to 13 | 10 to 20 | 18 to 61 |

**Generator and captioner.** On the panel's images the generator ends with 2%
of the spread and the captioner with 2%. On the captions the captioner has
6--10%, much of it a way of writing, and the generator 1--2%.

**Convergence.** The spread is over all networks. Within one network it is the
spread less the models' share, and that shrinks a little in the follow-up,
because the networks draw apart while their own runs draw together. On images,
runs of different prompts in one network end at 0.95 of their starting distance
there (median; 5 of 6 networks fall) and at 0.99 in the panel (10 of 16). See
`checks-on-the-distances.md`.

**Variety.** The Vendi score, one of the measures Kong et al. (2026) report,
does not fall over the pooled runs: 7.8 to 12.4 on the panel's images and 4.9
to 10.1 on the follow-up's. With one run per prompt within a network it is flat
on images, 4.9 to 5.0 and 2.8 to 2.7.

**In plainer terms.** Asked which of the panel's 20 prompts an image sits
nearest, the answer is right 95% of the time after one time round and 57%
(45--66) after 150. In the follow-up it is 36% (32--40) at 1,000. Guessing
gives 5%.

The shares depend on which prompts and models are compared. Leaving out any one
model or prompt leaves the panel's images with 25--31% for the prompt and
64--69% for chance.

## The law

    odds of the prompt against chance = (h / age)^g

`h` is the age of even odds and `g` how fast the odds fall. Six laws were fitted
to the follow-up's first 150 states and scored on the rest. The table gives the
error in memory after state 150.

| Law | Numbers | Images | Captions, EmbeddingGemma 2 | Captions, Qwen3Embed | Captions, BGE-M3 |
| --- | --- | --- | --- | --- | --- |
| odds a power of age | 2 | 0.025 | 0.018 | 0.023 | 0.018 |
| straight line in log age | 2 | 0.040 | 0.039 | 0.014 | 0.026 |
| power of age, whole at age 0 | 2 | 0.031 | 0.038 | 0.040 | 0.041 |
| stretched exponential | 2 | 0.069 | 0.062 | 0.066 | 0.060 |
| exponential to a level | 3 | 0.114 | 0.095 | 0.111 | 0.100 |
| exponential | 2 | 0.204 | 0.191 | 0.231 | 0.210 |

- **The exponent** over all 1,000 states is 0.43 (0.40--0.47) on images and
  0.41--0.43 on captions. The panel gives 0.42--0.45. Counting age from one
  state earlier or later moves it between 0.38 and 0.46.
- **The age of even odds** is 21 on the panel's images and 32 (26--40) on the
  follow-up's. On captions it is 17--56, depending on the ruler and experiment.
- **It falls short at the end on every ruler**, by 0.03--0.04. The four rulers
  read the same runs, so this is one deviation and not four. Each interval just
  includes none.
- **Whether memory settles is still open.** A level added under the law comes to
  0.09 on images, with an interval from 0.00 to 0.16.
- **It describes averages.** Prompt by prompt it beats an exponential in all 20
  of the panel's prompts, but an exponential to a level fits two of the
  follow-up's five prompts better. Prompts differ in speed more than networks
  do: giving each prompt its own `h` cuts the error on held-out networks from
  0.15 to 0.10, and giving each network its own barely changes the error on
  held-out prompts (0.102 to 0.099).

## What a prompt loses

`analysis/same_losses.py` follows the objects that the first captions of both
runs of a pair list (the annotations of `caption-content.md`). Selectivity says
whether the two runs keep the same ones, given how many each keeps: 0 if their
losses are independent, 1 if they are as alike as the counts allow. The panel is
read over states 20--149 and the follow-up over 250--999.

| Runs of one prompt in | Panel | Follow-up |
| --- | --- | --- |
| the same network (twins) | 0.64 (0.58--0.68) | 0.71 (0.64--0.78) |
| networks that share a captioner | 0.42 (0.36--0.47) | 0.41 (0.31--0.50) |
| networks that share a generator | 0.42 (0.36--0.47) | 0.29 (0.14--0.43) |
| networks that share neither | 0.31 (0.24--0.38) | 0.31 (0.17--0.44) |

- **Some things last in any network, and more depends on which network it is.**
  Losses are alike even between networks that share no model, and most alike
  between twins. The test was set before it was run: twins above 0, above every
  other pairing, and above half the ceiling. It passes all three. The ceiling, a
  run against itself one state later, is 0.95 when an object counts as kept if
  its noun is anywhere in the caption, and twins score 0.63 on that reading.
- **It is not only a network's habits.** Leaving out what a network often shows
  whatever the prompt raises the twins' figure to 0.73 on the panel. That control
  and leaving out the prompt's own words (0.63) keep the order. The first was
  added after the test was read.
- **Twins also gain things in common.** Of the objects twins share beyond what
  strangers share, 58% (52--63) were in both first captions of the panel's runs,
  16% in one and 27% (22--32) in neither. In the follow-up 45% (37--50) were in
  neither. An object the first caption left out counts as new, so these are upper
  bounds.

On distances alone, what twins share across the gap from one run's first image
to the other's later one is 103% (96--110) of what they share late in the panel,
against 163% if each run lost things of its own. That figure mixes losses that
differ, which raise it, with shared gains, which lower it, so it cannot show by
itself that a prompt gives nothing new. Between networks it is 184% (172--201)
against 211%.

## What each decides, by name

The Universal Concept Encoder (Peng, Kleinberg & Garg 2026) names directions in
the space the images are embedded in, and the split can be taken along each. 38
everyday words whose concept identifies them well are grouped by kind. The
figures are prompt and chance, in per cent, on the panel's images:

| Kind | Words | Ages 1--6 | From state 130 | Odds fall by a factor of |
| --- | --- | --- | --- | --- |
| things | 12 | 78, 21 | 38, 56 | 5.5 (3.9--7.2) |
| places and materials | 8 | 78, 21 | 35, 61 | 6.5 (4.6--9.4) |
| sky and weather | 8 | 73, 25 | 35, 59 | 4.9 (3.3--7.2) |
| colours | 8 | 55, 43 | 17, 74 | 5.4 (4.0--7.3) |
| people | 2 | 63, 37 | 31, 64 | 3.5 (1.8--6.9) |

Among the 328 concepts in use, the prompt decides subjects most (cats and
firefighters 71%, apples 69%). The captioner decides the wording of captions
(long-form prose 71%, photography 46%). The generator's largest shares are parts
of the look: background 18%, red 14%, black and white 13%.

The encoder was trained and checked by its authors on text only. Its named
directions agree between images and captions on the prompt's share (Spearman
0.91) and on chance's (0.87), and less on the captioner's (0.51).

## Movement

The split says nothing of how a run moves. `analysis/lifetimes.py` extends the
law to it: a state is made of pieces, and each lasts for a time drawn from
`P(it outlasts x) = 1 / (1 + (x / h)^a)`. The exponent is shared by all pieces.
The prompt's pieces are half gone by 21 states on images (36 on Qwen3Embed's
captions), and the pieces chance puts in their place by 4.7 (4.0). Three numbers
fitted to the panel serve every network, with each network's jitter and spread
read off its distances.

The test is that of `waiting-model.md`: median error in the logarithm on the
follow-up, which no model was fitted to.

| Model | Fitted numbers | Displacement: captions, images | Twin distance: captions, images | Lag exponent on captions (seen 0.50) |
| --- | --- | --- | --- | --- |
| lifetimes | 3 for all networks, 2 read off each | 0.18, 0.17 | 0.08, 0.07 | 0.70 |
| waits and jumps, shape shared | 3 for all networks, 2 for each | 0.15, 0.15 | 0.16, 0.24 | 0.63 |
| waits and jumps, as in `waiting-model.md` | 5 for each network | 0.17 | 0.17 | 0.64 |

- Sharing the trap model's shape across networks costs nothing on unseen data.
- The lifetimes model is better on twin distance, so on forgetting, and slightly
  worse on displacement. It overstates how long chance's pieces last: 0.58--0.62
  of them survive a doubling of age and it says 0.65--0.70.
- Neither says which network remembers most. Their error in memory at 1,000
  (0.10--0.13) is no smaller than the spread among the networks (0.08--0.10).

## The accounts compared

| Account | Fitted numbers | What it answers | What it leaves out |
| --- | --- | --- | --- |
| the split and the law | 2 | whether, how fast and how a prompt is forgotten; what each model sets | how a run moves |
| lifetimes | 3 | forgetting and average movement, as one process | waits and jumps; too steep with separation |
| waits and jumps | 5 per network, or 3 and 2 per network | how a run moves and slows | forgetting after state 150; what each model sets |
| prompt, offset and jitter (`drift-and-memory.md`) | none | memory, jitter and movement as measured | a law; the models' part needs tables of its own |

The first is the shortest account that answers both research questions.

## Limits

- The follow-up has five prompts. Its intervals resample runs and say nothing of
  other prompts.
- The object annotations have not been checked against people's labels.
- An embedding is mostly about meaning. A generator's style may be
  under-represented in it, and with it the generator's share.
- Networks and single prompts scatter about the law, and the places several
  runs of a prompt reach are averaged over.
