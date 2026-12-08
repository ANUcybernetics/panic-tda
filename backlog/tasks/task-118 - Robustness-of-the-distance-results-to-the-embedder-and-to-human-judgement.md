---
id: TASK-118
title: Robustness of the distance results to the embedder and to human judgement
status: To Do
assignee: []
created_date: '2026-12-08T03:39:11Z'
updated_date: '2026-12-08T11:06:18Z'
labels:
  - analysis
  - paper
dependencies: []
references:
  - backlog/docs/drift-and-memory.md
  - >-
    backlog/tasks/task-108 -
    Image-compressed-size-as-an-image-side-observable-of-a-run.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Owner to be agreed between Sungyeon and Ben. Uses existing data; embedding compute only.

Every result rests on one text embedder, Qwen3Embed (TASK-72; drift-and-memory.md already lists a second embedder as an open check) and on reading its distances as differences in meaning. Reviewers will ask whether the results depend on either, and every new analysis (TASK-112, TASK-114, TASK-116, TASK-117) inherits the answer.

CHECKS:
- Embedder: re-embed the panel and the follow-up with at least one embedder from a different family, and recompute memory, twin and stranger distances and displacement. The claim survives if orderings and rough sizes hold, not if every number matches.
- Meaning: on a sample of caption pairs spanning the range of distances, compare embedding distance with similarity judged by people (or, as a cheaper first pass, by a strong model, checked against people on a subsample).
- Image side: one observable that does not pass through the captioner, either an image embedding or compressed image size (TASK-108), checked for agreement with the caption trajectory on where runs move and settle.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The headline quantities are recomputed with a second embedder and compared with the current ones
- [ ] #2 Embedding distance is compared with judged similarity on a stated sample, with agreement reported
- [x] #3 One image-side observable is compared with the caption trajectory
- [ ] #4 A write-up in backlog/docs/ says which results hold under each check
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
EMBEDDER AND IMAGE-SIDE CHECKS, 2026-12-08 (Claude). AC#2 (judged similarity) and AC#4 (the write-up) are open.

SECOND EMBEDDER (analysis/second_embedder.py, analysis/embedder_robustness.py and their JSON). All 312,000 distinct captions of the panel and the follow-up re-embedded with BGE-M3: an XLM-RoBERTa encoder from another lab, first-token pooling, 1,024 dimensions, against Qwen3Embed's decoder, last-token pooling and 256. nomic-embed-text-v1.5 was tried first and its model code does not run on the pipeline's transformers. The numbers were recomputed with the functions that produced the originals.

What holds. Panel, 16 networks: memory falls over the run, seed noise is most of a step, and a run has not covered its offset by lag 70, in 16 of 16 under both. Memory at the end is 0.39 under Qwen3Embed and 0.34 under BGE-M3 (medians), and the two rank the networks at Spearman 0.93 and the 20 prompts at 0.97. Follow-up, 6 networks: memory lower at 1,000 than at 150, still falling after 400, displacement still growing at lag 500, growing more slowly than a random walk's and slowing with age, in 6 of 6 under both. Lag exponent 0.50 against 0.43 and ageing exponent 0.45 against 0.38 (medians), each ranking the networks identically.

What does not hold. Prompts ending closer together than they start: 16 of 16 panel networks under Qwen3Embed and 5 under BGE-M3. In the follow-up the stranger distance ends at 0.92-0.98 of its start under Qwen3Embed and 0.96-1.05 under BGE-M3; a fall of over 3% is seen in four networks under the first and one under the second. drift-and-memory.md attributes late memory loss in four networks to strangers converging, and that attribution is embedder-dependent (a paragraph there now says so). Any claim of homogenisation across prompts needs more than one embedder behind it.

Pair by pair the embedders agree less than their summaries do: over pairs of runs at the same state, the two distances rank at Spearman 0.64 (0.52-0.77 by network), and twin distance per prompt and network at 0.85. Results that rest on averages over many pairs are safe; anything read from single pairs or single runs is not, which is a reason to do AC#2 on single pairs.

IMAGE SIDE (analysis/image_side.py and its JSON). Log compressed image size put through the same statistics on all six follow-up cells. Its semivariogram grows with an exponent of 0.34-0.63 in the lag (captions 0.43-0.53), and it ages where the captions age: the two measures rank the networks at Spearman 0.94 on the ageing exponent and on displacement in the last hundred states over the first. Within a network the runs that move furthest in captions after state 150 move furthest in size (Spearman 0.19-0.87, median 0.64). Memory in size is positive in every network (0.17-0.53 at the end) but does not rank the networks as caption memory does (+0.31), and which prompts' runs sit furthest apart does not carry over (+0.01 over 30 prompt-and-network pairs). So slow, ageing movement is in the images and is not made by the captioner or the embedder; how much of a prompt is remembered is not something one scalar per image can confirm, and an image embedding would be needed for that.
<!-- SECTION:NOTES:END -->
