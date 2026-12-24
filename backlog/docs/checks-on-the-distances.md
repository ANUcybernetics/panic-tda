# Do the distance results depend on the embedder?

Written 2026-12-09 for TASK-118, on the panel (experiment `01a09e21`: 16
networks, 20 prompts, two runs per prompt, 150 text states) and the long
follow-up (`01a10613`: 6 networks, 5 prompts, eight runs per prompt, 1,000 text
states). Every number in `drift-and-memory.md` is a cosine distance between
captions embedded by Qwen3Embed. Four checks ask whether those results would
be found with another ruler: a second embedder, a judge who reads the captions,
an embedding of the images themselves, and the images' compressed size. The terms
are in `glossary.md`.

## In short

- **The description of a run holds under every check.** Memory falls over
  a run, jitter is most of a step, and displacement grows more slowly than a
  random walk's and slows with age, under both embedders in every network. The
  slow, ageing movement is also in the compressed size of the images.
- **Memory is in the images.** Embedded directly, they remember about as much of
  a prompt as the captions do, and rank networks and prompts the same way.
- **Embedding distance tracks judged similarity of the scenes.** Both embedders
  rank a blind judge's scene scores at Spearman 0.92--0.97 within a captioner.
- **Convergence of different prompts is small and belongs to a few runs.** The
  two embedders disagree on whether stranger distance falls. The judge sees a
  rise in scene similarity from 7.7 to 10.8 of 100, made by the 8% of pairs
  that come to share a subject or a setting. The paper can say that a few runs
  of different prompts arrive at a common place. It cannot say that prompts
  converge as a body.
- **Single pairs are less safe than averages.** Pair by pair the two embedders
  rank distances at Spearman 0.64. Results averaged over many pairs carry over,
  and readings of one pair or one run do not.
- **People's scores are still owed.** No person has scored a pair.

## Which results hold

| result                                               | second embedder                | judged similarity           | image size                    | image embedding |
| ---------------------------------------------------- | ------------------------------ | --------------------------- | ----------------------------- | --- |
| memory falls over a run                              | holds, 16 of 16 and 6 of 6     | not tested                  | memory positive, 6 of 6       | holds, 16 of 16 and 6 of 6 |
| jitter is most of a step                             | holds, 16 of 16                | not tested                  | not tested                    | holds, 16 of 16 |
| displacement grows more slowly than a random walk's  | holds, 6 of 6 (exponent 0.43)  | not tested                  | holds (exponent 0.34--0.63)   | holds, 6 of 6 (exponent 0.52) |
| movement slows with age                              | holds, 6 of 6                  | not tested                  | holds, ranks networks at 0.94 | holds, 6 of 6 |
| order of networks and of prompts by memory           | holds (Spearman 0.93 and 0.97) | not tested                  | does not carry over (+0.31)   | holds (0.89 and 0.97) |
| distance means difference in what is described       | n/a                            | holds (0.92--0.97)          | n/a                           | n/a |
| runs of different prompts end closer than they start | 5 of 16 and 1 of 6 networks    | a few pairs do, most do not | not tested                    | 10 of 16 and 5 of 6 networks |

## A second embedder

`analysis/second_embedder.py` re-embeds all 312,000 distinct captions with
BGE-M3 and `analysis/embedder_robustness.py` recomputes the description with
the functions that produced the original. BGE-M3 is an XLM-RoBERTa encoder from
another lab with first-token pooling and 1,024 dimensions. Qwen3Embed is a
decoder with last-token pooling, used at 256.

In the panel, memory falls over the run, jitter is most of a step and a run
has not covered its offset by lag 70 in all 16 networks under both. Median
memory at the end is 0.39 under Qwen3Embed and 0.34 under BGE-M3. In the
follow-up, memory is lower at 1,000 text states than at 150 and still falling
after 400, and displacement is still growing at lag 500, in all six networks
under both. The lag exponent is 0.50 against 0.43 and the ageing exponent 0.45
against 0.38 (medians), and each ranks the six networks identically.

What does not carry over is the fall in stranger distance. Under Qwen3Embed
prompts end closer together than they start in all 16 panel networks, and under
BGE-M3 in 5. In the follow-up the stranger distance ends at 0.92--0.98 of its
start under the first and 0.96--1.05 under the second.

## A judge who reads the captions

`analysis/judged_similarity.py` draws 556 pairs of captions and has a language
model (Claude Sonnet 5.5) score each for how alike the scenes are and how alike
the manner of describing is, from 0 to 100. The judge sees the two captions and
nothing else, in a random order. A tenth of the pairs are shown twice. The
pairs, the instructions and every score are in `analysis/judged_similarity/`.

The judge repeats its scene score to within 3 points on average (Spearman
0.85 between the two showings). Its manner score repeats at 0.40, which is too
weak to use, and is left out of what follows.

On 160 pairs spread evenly over the range of distances, 40 from each captioner,
Qwen3Embed's distance ranks the scene score at 0.94--0.95 and BGE-M3's at
0.92--0.97. On the 56 pairs where the two embedders disagree most, the judge
scores the scenes at 14--15 whichever embedder calls them closer. The
embedders disagree about how far apart unrelated captions are, and the judge
calls them all unrelated.

For convergence, 170 pairs of runs of different prompts on the same network
were scored at text state 5 and at five states from the end.

|           | pairs of runs | scene early | scene late | p (Wilcoxon) | share at 30 or more, early | late |
| --------- | ------------- | ----------- | ---------- | ------------ | -------------------------- | ---- |
| panel     | 80            | 8.5         | 10.5       | 0.017        | 1%                         | 9%   |
| follow-up | 90            | 7.0         | 11.2       | 0.003        | 0%                         | 8%   |
| both      | 170           | 7.7         | 10.8       | 0.0003       | 1%                         | 8%   |

The median score is 5 early and late, 86 pairs rise and 52 fall. A score of 30
is where the judge's instructions place captions that share a subject or a
setting. One pair of runs, from different prompts on SD35Medium with Gemma4,
ends at the same scene (25 to 92). Over the same pairs Qwen3Embed's mean
distance falls by 0.025 and BGE-M3's does not move, and both follow the judged
change pair by pair (Spearman -0.58 and -0.52). So the convergence Qwen3Embed
reports is real and is the arrival of a few runs at a place they share, which a
mean over all pairs dilutes.

## The images, embedded

`analysis/image_embedding.py` embeds every image and caption of both experiments
with EmbeddingGemma 2, which holds images and texts in one space, and
`analysis/image_robustness.py` puts them through the comparison made for BGE-M3.

| Median over networks | Qwen3Embed, captions | EmbeddingGemma 2, images | Rank agreement over networks |
| --- | --- | --- | --- |
| panel: memory at the end | 0.39 | 0.32 | 0.89 |
| panel: jitter as a share of a step | 0.80 | 0.82 | -0.44 |
| panel: stranger distance, end over start | 0.97 | 0.99 | 0.11 |
| follow-up: memory at 1,000 | 0.24 | 0.20 | 0.94 |
| follow-up: lag exponent | 0.50 | 0.52 | 0.77 |
| follow-up: ageing exponent | 0.45 | 0.47 | 0.83 |
| follow-up: stranger distance, end over start | 0.94 | 0.95 | -0.03 |

Memory falls and jitter is most of a step in all 16 panel networks. Memory is
still falling after state 400, and displacement is subdiffusive and ages, in all
6 follow-up networks. The panel's prompts rank at 0.97 by memory. Two things
differ. Which networks have the most jitter does not carry over, so that order
belongs to the captions. And different prompts end closer together in 10 of 16
panel networks and 5 of 6 follow-up networks, but not in the same networks as on
the captions.

In the pilot (`analysis/concept_encoder_pilot.py`) the labelled concepts read
off the images put different prompts slightly closer at the end in 15 of 16
panel networks (median 0.98), so the size of any convergence depends on the
ruler here too.

## The images' compressed size

`analysis/image_side.py` puts the logarithm of each image's compressed size
through the same statistics on the six follow-up networks. Its semivariogram
grows with a lag exponent of 0.34--0.63 (captions 0.43--0.53), and it ages
where the captions age: the two rank the networks at Spearman 0.94 on the
ageing exponent. Within a network the runs that move furthest in captions
after state 150 move furthest in size (median Spearman 0.64). So the slow,
ageing movement is not made by the captioner or the embedder.

Memory in size is positive in every network (0.17--0.53 at the end) and does
not rank the networks as caption memory does (+0.31), and which prompts' runs
sit furthest apart does not carry over at all (+0.01 over 30 prompt-and-network
pairs). One number per image is too little to say how much of a prompt is
remembered. The embedding above does.

## What is still owed

- People's scores. `analysis/judged_similarity/for_people.json` holds 60 of
  the calibration pairs with blank scene and manner fields, to check the model
  judge. Until then the judge is one model.
- A check of the manner of describing. The judge's manner score does not
  repeat, so whether runs converge in style is open.
