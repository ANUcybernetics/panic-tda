---
id: TASK-111
title: 'Text-only arm: is the image step what keeps the loop from collapsing?'
status: To Do
assignee:
  - sungyeon-hong
created_date: '2026-11-19T12:00:00Z'
updated_date: '2026-12-08T03:37:54Z'
labels:
  - experiment
  - paper
  - gpu
dependencies: []
references:
  - backlog/docs/kong-2026-semantic-collapse.md
  - backlog/docs/drift-and-memory.md
  - backlog/docs/long-follow-up-design.md
  - lib/panic_tda/models/genai.ex
  - lib/panic_tda/engine/run_executor.ex
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Deferred. This arm and the history arm below are the two that move the loop toward Kong et al.'s design, and neither is scheduled until TASK-117's model and TASK-112's fixed-seed arm are in. Each builds a new system with choices of its own (the model, the instruction and the decoding here; for history, what a captioner is asked to do with several images), so its result would not isolate the image step. Kong et al. is also a recent result about generative models, which the programme treats as context and does not build on (research-programme.md, standing constraints). Roles if it is taken up: Sungyeon owns the question and the analysis (AC#1, AC#4); the pipeline support and the run (AC#2, AC#3) are proposed for Ben, subject to his agreement.

Kong et al. (2026, arXiv:2605.17193) run text-only closed loops of LLM agents for 1,000 rounds and report semantic collapse. Our image-text loops do not collapse: in the follow-up (experiment 01a10613) memory is 0.25 at 1,000 text states and still falling, and runs from different prompts converge only 5-8% (drift-and-memory.md). backlog/docs/kong-2026-semantic-collapse.md, "The question it raises: is it the modality?", sets out why the two cannot be compared directly and what would separate the explanations.

The obvious difference is the image step, and two things change there. A diffusion seed adds fresh noise at every step, while our captioners decode greedily (decision-02). And a captioner sees only the last image, never the run's history. Either could be what keeps our runs moving and our strangers apart. Kong's design differs in other ways too (three agents, a shared history, a topic-free start), so their data cannot settle it.

The direct test is a text-only arm built the way this repo's experiments are built: a text-to-text loop that sees only the previous text, started from the follow-up's prompts, with twins, run to the same horizon and read with the same quantities. The image loop's answer is already known, so two outcomes matter: the text arm collapses, which points to the image step; or it does not, which points to Kong's design (the shared start, the history).

THE HISTORY ARM sits with this one. The captioner is given the last k images (or captions) of its own run, which moves toward Kong's shared history. It needs a captioner that takes several images, a choice of k, and a decision about what the captioner is asked to describe.

WHAT THE PIPELINE NEEDS. GenAI.output_type knows only text-to-image and image-to-text models, and run_executor alternates between them. A text-to-text model kind is new code in lib/.

OPEN DESIGN CHOICES, to settle with Ben before any GPU time:
- The model. One of the panel's captioners used text-only (Gemma4 can take text alone) keeps the language model fixed and changes only the modality, which is the cleanest contrast.
- The instruction: paraphrase, describe, or continue. It should ask for a description of what the text depicts, like a caption, not a continuation.
- Noise. Greedy decoding gives a loop with no fresh noise at all, which is a different question. Seeded sampling gives noise without the image. One arm or both.
- Prompts, runs per prompt and horizon: the follow-up's five prompts by eight runs to 1,000 states would make the comparison direct. Text steps are far cheaper than diffusion steps, so horizon is unlikely to be the constraint.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The model, instruction, decoding (greedy, seeded sampling or both), prompts, runs per prompt and horizon are chosen and written down with their cost and what each is for, and Ben has agreed the design before any GPU time is spent
- [ ] #2 The pipeline runs a text-to-text model in a loop, with a test, and stores seeds where decoding is sampled
- [ ] #3 The run completes, is exported, and passes the audit the follow-up passed
- [ ] #4 Memory, twin and stranger distances and displacement are read the way drift-and-memory.md reads the image loops, and written up against the follow-up and against Kong et al.
<!-- AC:END -->
