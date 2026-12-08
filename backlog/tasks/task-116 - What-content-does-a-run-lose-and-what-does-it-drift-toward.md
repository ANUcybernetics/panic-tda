---
id: TASK-116
title: What content does a run lose, and what does it drift toward?
status: To Do
assignee:
  - sungyeon-hong
created_date: '2026-12-02T15:00:00Z'
updated_date: '2026-12-08T03:38:54Z'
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
Owner: Sungyeon. Uses existing data only (the panel and experiment 01a10613); no new loop runs.

Every result so far is a distance between caption embeddings, which says how far a caption has moved but not what changed. drift-and-memory.md lists where runs go among the things its description does not account for. This task reads the captions for content: which kinds of detail a run keeps and which it loses, and what it tends to end up describing.

METHOD. Annotate each caption, with a language model and a fixed schema, for: objects and their counts; colours and other attributes; spatial relations; setting; style and medium (photograph, painting, studio portrait); and, where people appear, perceived gender, age and skin tone. Check the annotator against a hand-labelled sample before using it.

WHAT A CAPTION CAN SHOW. The annotation reads captions, so content counts as lost when the captioner stops mentioning it, whether or not it has left the image. Captioners differ in what they mention at all: Moondream3 writes about 45 words and Gemma4 about 190. Survival is read within a captioner, against what that captioner mentions in its first caption of the run.

QUESTIONS:
- How long each kind of content survives from the prompt: a half-life per content type, read the way memory is read.
- What runs drift toward. Hintze et al. (2025) report convergence on a few generic visual motifs, from clusters of endpoints at 100 iterations. The follow-up hints at recurring endpoints here, such as studio portraits and a suited man in a white corridor (TASK-108), and the cores that several runs of one prompt reach (drift-and-memory.md). Are there shared defaults across prompts and networks, do they resemble theirs, and which half of the loop sets them?
- Whether attributes of people shift over a run. The panel has four prompts with people as their subject and the follow-up two, which is enough to describe what happens to them and too few to claim a consistent direction. This task reports the description and says what prompt set a claim would need. That question has the widest relevance, and it is the one that needs the most care with the annotator.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Annotation schema, annotator model and prompt are fixed, and agreement with a hand-labelled sample is reported per field
- [ ] #2 Every caption of the panel and the follow-up is annotated, stored alongside the existing exports, and the annotation is reproducible
- [ ] #3 Survival of each content type from the prompt is reported against time, by network, against what the same captioner mentions in its first caption
- [ ] #4 The most common endpoints are reported with their spread across prompts and networks, and set against Hintze et al.'s motifs
- [ ] #5 Attributes of people are reported for the prompts that have them as a description, with the prompt set a claim of consistent drift would need
- [ ] #6 A write-up in backlog/docs/
<!-- AC:END -->
