---
id: TASK-112
title: 'Why does the loop not collapse? Ablate seed noise, history and channel width'
status: To Do
assignee:
  - sungyeon-hong
created_date: '2026-12-02 15:00'
labels:
  - analysis
  - paper
dependencies:
  - TASK-111
  - TASK-113
references:
  - backlog/docs/kong-2026-semantic-collapse.md
  - backlog/docs/drift-and-memory.md
  - backlog/docs/long-follow-up-design.md
  - backlog/completed/task-71 - Design-sensitivity-to-initial-conditions-experiment-with-semantic-prompt-variants.md
  - backlog/tasks/task-73 - Evaluate-bounded-space-alternatives-to-classical-FTLE.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Owner of the question and the analysis: Sungyeon. Data: TASK-113 (proposed for Ben) for the image-loop arms, TASK-111 for the text-only arm.

The follow-up (experiment 01a10613) shows image-text loops that do not collapse: memory is 0.25 at 1,000 text states and still falling, and strangers converge only 5-8% (drift-and-memory.md). Kong et al. (arXiv:2605.17193) report text-only LLM loops that do. The panel so far describes what our loop does; this task asks which ingredient of the loop is responsible, by removing one at a time and keeping everything else as in the follow-up.

THE ARMS. Each changes one thing:
- Fixed seed: one diffusion seed reused at every step. With greedy captioners (decision-02) the loop becomes a deterministic map. Does it settle on a fixed point or a cycle, and do strangers converge?
- Text only (TASK-111): no image step at all.
- History: the captioner sees the last k images (or captions), not only the last one, which moves toward Kong's shared-history design.
- Channel width: a sweep of caption length limits (a deliberate departure from decision-01's natural lengths), testing whether how much a caption can carry sets memory (compression pressure, Kirby et al. 2015; the short-captioner repeats in research-programme.md).

SENSITIVITY TO INITIAL CONDITIONS. The fixed-seed arm makes the loop deterministic, so how fast two runs separate from slightly different prompts is well-defined there, unlike on the noisy loop. This takes up TASK-71's question (how sensitive the loop is to the kind of change made to a prompt) on a system where it applies. Separation is read with distances that respect the sphere, avoiding the saturation TASK-73 found with FTLE.

WHAT WOULD SETTLE IT. If removing seed noise, or adding history, makes strangers converge and memory fall to near zero within the follow-up's horizon, that ingredient is what the image step supplies. If no arm collapses, the difference from Kong lies in their design (shared start, three agents), not in modality or noise.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 For each arm, the hypothesis, the quantity that tests it and the result that would count against it are written down before the data exist, and agreed with Ben alongside TASK-113's design
- [ ] #2 Memory, twin and stranger distances and displacement are computed for every arm exactly as drift-and-memory.md computes them for the follow-up, so the arms and the follow-up sit on one scale
- [ ] #3 The fixed-seed arm is checked for fixed points and cycles, and separation from slightly different prompts is measured with a bounded-space statistic, with the prompt-change kinds from TASK-71
- [ ] #4 A write-up in backlog/docs/ compares the arms with the follow-up and with Kong et al., and says which ingredient, if any, keeps the loop from collapsing
<!-- AC:END -->
