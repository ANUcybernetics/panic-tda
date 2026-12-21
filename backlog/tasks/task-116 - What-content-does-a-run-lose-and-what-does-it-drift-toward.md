---
id: TASK-116
title: What content does a run lose, and what does it drift toward?
status: In Progress
assignee:
  - sungyeon-hong
created_date: '2026-12-02T15:00:00Z'
updated_date: '2026-12-21T11:30:00Z'
labels:
  - analysis
  - paper
dependencies: []
references:
  - backlog/docs/drift-and-memory.md
  - >-
    backlog/tasks/task-108 -
    Image-compressed-size-as-an-image-side-observable-of-a-run.md
  - backlog/docs/caption-content.md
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
- [x] #3 Survival of each content type from the prompt is reported against time, by network, against what the same captioner mentions in its first caption
- [x] #4 The most common endpoints are reported with their spread across prompts and networks, and set against Hintze et al.'s motifs
- [x] #5 Attributes of people are reported for the prompts that have them as a description, with the prompt set a claim of consistent drift would need
- [x] #6 A write-up in backlog/docs/
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
FIRST LOOK FROM WORDS ALONE, 2026-12-08 (Claude; analysis/caption_words.py, numbers in analysis/caption_words.json). No annotator: each caption is a bag of words, a first caption's words are sorted into kinds from fixed lists, and survival is read against a caption from another prompt, as memory is. A synonym counts as a loss, so these are lower bounds.

SURVIVAL. The prompt's own words last longest: 0.77-0.93 of them survive the first step, 0.39-0.73 are there at state 20, 0.14-0.50 at state 149 (panel, 16 networks) and 0.04-0.35 at state 999 (follow-up). The other content words of the first caption go much faster: 0.44-0.59 after one step, 0.14-0.35 at state 20, 0.05-0.24 at state 149. Colour words and words for people sit between. Number, position and medium words are too few per caption to read this way (in some networks one run in forty has a medium word in its first caption), so those fields need the annotator.

WHERE RUNS END. The words that gain most between the first caption and the last twenty are colours and words of intensity, not things: black, white, red, bright, dramatic, vibrant, contrast, intense, brilliant, detailed. They reach 14-20 of the 20 prompts. They follow the captioner: Gemma4 gains evaluative words, Moondream3 and Qwen25VL gain colours and layout. One follow-up network (ZImageTurbo + Moondream3) ends on arranged, row, grid, stripe and pattern. Words do not find scene-level motifs of the kind Hintze et al. report; that needs clustering of the late captions or the annotator's setting field.

PEOPLE. For a man standing in a doorway, 0.69 of captions in the first ten states mention a man and none a woman; in the last twenty of 150, 0.59 and 0.06. For a woman reading beside a window, 0.76 mention a woman at the start, and 0.62 a woman and 0.06 a man at the end. Captions with anyone in them fall from 1.00 to 0.81-0.89 for these prompts by state 150, and to 0.66 by state 1,000 for the man in the doorway. For the prompts without people, mentions of a man go from 0.10 to 0.14 and of a woman from 0.08 to 0.11 in the panel. Skin tone is not read: its words mostly describe other things.

FOR THE ANNOTATION. (1) The fields that need the annotator are counts, positions, medium and style, age and skin tone, setting, and whether a later word is a synonym of an earlier one. (2) Survival curves need about ten log-spaced states per run, not every caption: states 0, 1, 2, 5, 10, 20, 50, 100, 149 for the panel and 300, 600, 999 as well for the follow-up come to about 8,600 captions against 336,000. AC#2 as written annotates every caption; the sample should be the default unless a question needs every state. (3) The annotator's schema should have a field for intensity and evaluative language, since that is what the endings gain.

ANNOTATOR PILOT, 2026-12-09 (Claude; analysis/annotation_pilot.py, numbers and twelve annotated captions in analysis/annotation_pilot.json). The schema of this task, as one JSON object, tried on 120 panel captions (Flux2Klein with each of the four captioners, ten prompts, states 0, 20 and 149) with the model already in the pipeline, gemma-4-E4B-it read as text only. No hand labels yet, so this says what is cheap to check, not how accurate the annotator is.

What works. Every reply parses, and a caption annotated again in another batch gives the same reply. 99.5% of the objects and 99.7% of the colours it lists are words of the caption. On whether anyone is in the caption and whether a man or a woman is mentioned it agrees with the word lists in 95-100% of captions. It costs 1.4 seconds a caption: about 3.5 GPU-hours for the 8,600-caption sample proposed above and 5.4 GPU-days for all 336,000.

What does not. 28% of replies list objects as bare names and so lose the counts, and this rises with caption length: every Moondream3 reply is complete, and 37% of JoyCaption's are. Where a count is given it is usually a 1 the caption did not state. A medium is named for 58% of captions that have no word for one, nearly always photograph. The relations field collects phrases that are not relations.

What the captions do not hold. Skin tone is stated in 0-9% of captions by captioner, so that part of AC#5 cannot be answered from captions by any annotator; it would need the images. Age is stated where anyone is present in all of JoyCaption's captions, two thirds of Gemma4's, 8% of Moondream3's and none of Qwen25VL's, so age can be followed in two captioners of four.

FOR AC#1. Keep objects, colours, setting and the people fields for gender and age. Drop counts and relations or give each its own simpler question. Ask for medium only as a yes or no on words the caption uses. Use constrained JSON output or a retry so that long captions return the full structure. The hand-labelled sample should weight JoyCaption and Gemma4, where the annotator is weakest, and a larger annotator is worth trying on that sample before choosing.

AGREED WITH BEN 2026-12-09. AC#2 is read as a log-spaced sample of text states (about 8,600 captions, 3.5 GPU-hours) in place of every caption (5.4 GPU-days), with a trimmed schema: objects as names, no counts, no relations, medium only where the caption states it, and a field for intensity language. Skin tone is dropped: captions state it in 0-9% of cases. Hand labels come before the annotator is chosen, weighted toward JoyCaption and Gemma4.

SAMPLE ANNOTATED AND READ, 2026-12-09 (Claude; analysis/caption_annotation.py and caption_content.py with their JSON; write-up backlog/docs/caption-content.md). Gemma4 annotated 8,880 captions, every run of both experiments at log-spaced states. Every reply is usable; 99.7% or more of the words it lists are in the caption. SURVIVAL of a first caption's objects, chance-corrected within a network: 0.67 after one step, 0.40 at state 20, 0.23 at 149 (0.09-0.33), 0.11 at 999. Colours 0.15 at 149. Whether anyone is present 0.73 at 149 and 0.46 at 999. ENDINGS are particular to the network and none is shared: no object is common at state 149 in more than 7 of 16 networks; the largest gains (sky and lightning in Flux2Dev + Gemma4, a galaxy in SD35Medium + Gemma4, a plain background in SD35Medium + Moondream3) reach 4-12 of 20 prompts. People leave with Gemma4 and stay with JoyCaption. PEOPLE: for the four prompts with people as subject, a man 0.45 to 0.39 and a woman 0.44 to 0.41 over 150 states. NOT DONE: AC#1's agreement with a hand-labelled sample (the sheet of 100 is analysis/caption_annotation/for_people.json and nobody has labelled it), so AC#3-5 are reported from an unchecked annotator. AC#2 as written asks for every caption; a sample was annotated (output/caption_annotation/annotations.jsonl, 13 MB, untracked like the exports). The annotator pilot's script and JSON are deleted; its findings are in the note above.
IN PROGRESS, 2026-12-21 (Sungyeon; branch sungyeon/task-116-content-drift). Sungyeon owns and leads this analysis, as the description says. AC#1: an annotator with a schema built on each prompt's own elements (analysis/content_drift/schema.md, prompt_elements.json; Qwen3-8B via vLLM, greedy, constrained JSON) is scored against 60 hand-labelled captions chosen with a second annotator (Qwen3-32B): element presence 0.91, medium 0.96, gender 0.99, people count 0.98 (analysis/content_score.py and .json). AC#2: every fifth text state of the follow-up (48,000 captions) and the panel (19,200) are annotated with it (the follow-up done, the panel running overnight on 2026-12-21). Next: how long each kind of prompt element survives (objects, attributes, relations, people, abstractions), and the figures of caption-content.md rechecked on the validated annotation, since they come from an annotator not yet checked against people (as that note says). AC#3-6 are to be read again against it before the task closes.
<!-- SECTION:NOTES:END -->
