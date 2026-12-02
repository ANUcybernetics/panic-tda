---
id: TASK-116
title: What content does a run lose, and what does it drift toward?
status: To Do
assignee:
  - sungyeon-hong
created_date: '2026-12-02 15:00'
labels:
  - analysis
  - paper
dependencies: []
references:
  - backlog/docs/drift-and-memory.md
  - backlog/tasks/task-108 - Image-compressed-size-as-an-image-side-observable-of-a-run.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Owner: Sungyeon. Uses existing data only (the panel and experiment 01a10613); no new loop runs.

Every result so far is a distance between caption embeddings, which says how far a caption has moved but not what changed. This task reads the captions for content: which kinds of detail a run keeps and which it loses, and what it tends to end up describing.

METHOD. Annotate each caption, with a language model and a fixed schema, for: objects and their counts; colours and other attributes; spatial relations; setting; style and medium (photograph, painting, studio portrait); and, where people appear, perceived gender, age and skin tone. Check the annotator against a hand-labelled sample before using it.

QUESTIONS:
- How long each kind of content survives from the prompt: a half-life per content type, read the way memory is read.
- What runs drift toward. The follow-up hints at recurring endpoints, such as studio portraits and a suited man in a white corridor (TASK-108). Are there shared defaults across prompts and networks, and which half of the loop sets them?
- Whether attributes of people shift in a consistent direction over a run, and in which networks. This is the question with the widest relevance, and also the one that needs the most care with the annotator.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Annotation schema, annotator model and prompt are fixed, and agreement with a hand-labelled sample is reported per field
- [ ] #2 Every caption of the panel and the follow-up is annotated, stored alongside the existing exports, and the annotation is reproducible
- [ ] #3 Survival of each content type from the prompt is reported against time, by network
- [ ] #4 The most common endpoints, and any consistent drift in attributes of people, are reported with their spread across prompts and networks
- [ ] #5 A write-up in backlog/docs/
<!-- AC:END -->
