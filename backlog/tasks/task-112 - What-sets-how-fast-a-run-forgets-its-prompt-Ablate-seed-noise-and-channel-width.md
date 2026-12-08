---
id: TASK-112
title: >-
  What sets how fast a run forgets its prompt? Ablate seed noise and channel
  width
status: To Do
assignee:
  - sungyeon-hong
created_date: '2026-12-02T15:00:00Z'
updated_date: '2026-12-08T03:37:34Z'
labels:
  - analysis
  - paper
dependencies:
  - TASK-113
  - TASK-117
references:
  - backlog/docs/kong-2026-semantic-collapse.md
  - backlog/docs/drift-and-memory.md
  - backlog/docs/long-follow-up-design.md
  - >-
    backlog/completed/task-71 -
    Design-sensitivity-to-initial-conditions-experiment-with-semantic-prompt-variants.md
  - >-
    backlog/tasks/task-73 -
    Evaluate-bounded-space-alternatives-to-classical-FTLE.md
  - >-
    backlog/decisions/decision-01 -
    Let-every-model-output-run-to-its-natural-length-no-caption-or-prompt-truncation-anywhere-in-the-loop.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Owner of the question and the analysis: Sungyeon. Data: TASK-113 (proposed for Ben). TASK-117's model says what each arm should show before it runs.

The follow-up (experiment 01a10613) shows runs that forget their prompt slowly: memory is 0.25 at 1,000 text states and still falling by about 0.05 per doubling of the run's length, and strangers converge only 5-8% (drift-and-memory.md). The panel so far describes what the loop does. This task asks which ingredient of the loop sets that rate, by changing one at a time and keeping everything else as in the follow-up.

Kong et al. (arXiv:2605.17193) report text-only loops that collapse. They are context for this task and not its premise: their measure cannot tell collapse from memory and their runs share one start (kong-2026-semantic-collapse.md), and whether memory in our own loop ends above zero is still open. The two arms that move toward their design, text only and a captioner that sees its history, are TASK-111 and are deferred.

THE ARMS. Each changes one thing:
- Fixed seed. A few diffusion seeds, each reused at every step of its runs and crossed with every prompt. With greedy captioners (decision-02) each seed is then one deterministic map. For one seed across prompts: does a run reach a fixed point or a cycle, how long does it take, and do different prompts end at the same one? For one prompt across seeds: how much of where a run ends is the seed's doing? Hintze et al. (2025) left open whether their endpoints are transients or true fixed points, and this asks it of a loop in which a fixed point is defined.
- Channel width. Two or three caption lengths within one captioner, set by its instruction or its own length setting (Moondream3's caption() takes one) and never by a token cap. decision-01 stands: cutting captions mid-sentence changed the dynamics as well as the captions (caption-length-by-i2t-model.md). The arm tests whether how much a caption can carry sets memory (compression pressure, Kirby et al. 2015; the short-captioner repeats in research-programme.md).

WHAT MEMORY MEANS IN THE FIXED-SEED ARM. Two runs of one prompt at one seed are the same run, so the arm has no twins in the follow-up's sense. Two runs of a prompt at different seeds are runs of two different maps, and the distance between them says how much the maps differ, where the follow-up's twin distance says what one process's history adds. The arm is reported in its own quantities: time to a fixed point or cycle, cycle length, how many distinct endpoints the prompts of one seed reach, and the distance between one prompt's endpoints across seeds. The stranger distance, between prompts at one seed, is the one quantity that sits on the follow-up's scale.

NEARBY PROMPTS. The fixed-seed arm takes up TASK-71's question, how the kind of change made to a prompt matters, in a form that has an answer: whether a prompt and its variant (paraphrase, physics violation, size reversal, role inversion) end at the same fixed point or cycle under the same seed. A rate of separation is not measured. A caption has no small perturbation to take a limit over, and FTLE was removed because its fits never worked on bounded distances (TASK-73).

WHAT WOULD SETTLE IT. If fixed-seed runs reach fixed points or short cycles within the horizon, fresh seed noise is what keeps the follow-up's runs moving. If they are still moving at 1,000 states, the map does its own wandering and the noise adds to it. If memory rises with caption length within one captioner, channel width sets it. If it does not, what separates the panel's captioners is something other than length.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 For each arm, the hypothesis, the quantity that tests it, TASK-117's prediction and the result that would count against it are written down before the data exist, and agreed with Ben alongside TASK-113's design
- [ ] #2 The caption-length arm is read with memory, twin and stranger distances and displacement exactly as drift-and-memory.md computes them for the follow-up, so the two sit on one scale; the fixed-seed arm is read in its own quantities, as the description sets out
- [ ] #3 The fixed-seed arm is checked first for determinism (a run executed twice from its prompt and seed gives the same captions), then for fixed points and cycles, and for whether TASK-71's prompt variants end where their originals do
- [ ] #4 A write-up in backlog/docs/ compares the arms with the follow-up and says what each ingredient contributes to how fast a prompt is forgotten
<!-- AC:END -->
