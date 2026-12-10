---
id: TASK-112
title: >-
  What sets how fast a run forgets its prompt? Ablate seed noise and channel
  width
status: Done
assignee:
  - sungyeon-hong
created_date: '2026-12-02T15:00:00Z'
updated_date: '2026-12-10T19:51:47Z'
labels:
  - analysis
  - paper
dependencies:
  - TASK-113
  - TASK-117
references:
  - backlog/docs/kong-2026-semantic-collapse.md
  - backlog/docs/drift-and-memory.md
  - >-
    backlog/completed/task-71 -
    Design-sensitivity-to-initial-conditions-experiment-with-semantic-prompt-variants.md
  - >-
    backlog/tasks/task-73 -
    Evaluate-bounded-space-alternatives-to-classical-FTLE.md
  - >-
    backlog/decisions/decision-01 -
    Let-every-model-output-run-to-its-natural-length-no-caption-or-prompt-truncation-anywhere-in-the-loop.md
  - backlog/docs/waiting-model.md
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
- [x] #1 For each arm, the hypothesis, the quantity that tests it, TASK-117's prediction and the result that would count against it are written down before the data exist, and agreed with Ben alongside TASK-113's design
- [x] #2 The caption-length arm is read with memory, twin and stranger distances and displacement exactly as drift-and-memory.md computes them for the follow-up, so the two sit on one scale; the fixed-seed arm is read in its own quantities, as the description sets out
- [x] #3 A write-up in backlog/docs/ compares the arms with the follow-up and says what each ingredient contributes to how fast a prompt is forgotten
- [x] #4 The fixed-seed arm is checked for determinism (a step replayed from its caption and seed gives the same caption) and for fixed points and cycles; whether TASK-71's prompt variants end where their originals do is deferred, since it needs a captioner whose fixed-seed runs reach a cycle (Moondream3)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
FIXED-SEED CHECK, 2026-12-09 (Claude; analysis/fixed_seed_check.py, numbers in analysis/fixed_seed_check.json). Flux2Klein + Gemma4 only: three of the follow-up's prompts at two seeds each, six runs, through the production invoke path.

DETERMINISTIC. The six runs give the same captions, all 30 of them, in a second process with every image sharing its text-to-image batch with a different run, and again as the first 30 states of a third process. With a fixed seed and greedy captioner this network is a deterministic map of its prompt and seed, so the premise of the arm holds here. The other captioners and generators are not yet checked.

NOT A NOISE-FREE LOOP. Over 150 states the fixed-seed runs take steps of 0.047, 0.040 and 0.040 (states 0-49, 50-99, 100-149) against 0.051, 0.050 and 0.047 for the follow-up's fresh-seed runs of the same prompts, and the part of a step that the next step gives back, `2 D(1) - D(2)`, is 0.034-0.038 against 0.041-0.044. About four fifths of the jitter is still there with no seed drawn, so the write-up no longer calls it seed noise. Two runs of a prompt with different fixed seeds separate at least as fast as fresh-seed twins: 0.28, 0.37, 0.44 against 0.26, 0.33, 0.35 (three pairs, so the difference is not established). The loop is sensitive to its own captions: a reworded caption redraws an image about as much as a new seed does. Fixing the seed therefore removes the randomness and leaves the jitter, and the arm cannot be read as the loop with its noise switched off.

FEW CYCLES IN 150 STATES. One run of six repeats a caption (state 130 returns to 124) and is periodic from there with period 6. The other five produce 150 distinct captions. With Gemma4's captions of about 200 words, time to a cycle is mostly longer than 150 states, so the arm's own quantities (time to a fixed point or cycle, cycle length, distinct endpoints) need either much longer runs or a captioner with short captions, where the follow-up's fresh-seed runs already repeat a caption nearly word for word in a fair share of their steps.

Two prompts that share a seed sit slightly closer than two that do not (0.59 against 0.61-0.63).

WHAT THIS CHANGES. (1) The hypothesis in AC#1 for this arm should be restated: the question is no longer what seed noise contributes, since removing it changes little, and becomes whether the deterministic loop has attractors and how long it takes to reach them. (2) A direct test of where the jitter comes from is cheaper than the arm: from one stored caption, generate with the same seed from a lightly reworded caption, and with a new seed from the same caption, and compare the two successors. (3) If the arm runs, pair Flux2Klein with Moondream3 as well as Gemma4, and size the runs from a pilot of time to first cycle.

2026-12-09 (Claude): the seed arm's premise is answered by the pilot recorded on TASK-113. Jitter is the captioner's response to small differences between images, of which a new seed is one source; re-encoding the same image is enough. A fixed seed removes about a fifth of it (one network). What a seed arm could still show is whether the waits change (tau0, alpha), and one cell detects only a ratio of 2.2 and 1.5 there (backlog/docs/waiting-model.md).

FIXED-SEED PASSES, BOTH CAPTIONERS, 2026-12-09 (Claude; analysis/fixed_seed_check.json; backlog/docs/drift-and-memory.md, With the seed held fixed). This corrects the note above, which said a fixed seed removes about a fifth of the jitter: that holds for Gemma4 only. Flux2Klein + Moondream3, three prompts by two seeds, 150 states: all six runs are on a cycle within 26 states (periods 1, 1, 1, 2, 4, 4; 5 to 26 distinct captions), step 0.004 against 0.034-0.036 with a fresh seed, and the two seeds of a prompt end 0.19 apart and stay there. Flux2Klein + Gemma4: one of six runs cycles (from state 124, period 6), jitter 0.034-0.038 against 0.041-0.044. In both, another process and other batch mates give identical captions over 30 states. So with Moondream3 the seed is what keeps a run moving, and with Gemma4 the deterministic map moves without it.

FIXED-SEED ARM, 2026-12-10 (Claude; backlog/docs/ablation-arms.md, With the seed held fixed). On Flux2Klein + Gemma4, 40 runs on fixed seeds beside a baseline of 40 on fresh seeds, 150 text states. The jitter does not fall (0.99, 0.92-1.06), which replaces the pilot's four fifths. One run in 40 reaches a cycle. Twins on different fixed seeds end 1.23 times as far apart (1.04-1.46) and memory is lower by 0.11; both intervals only just exclude no change, nine quantities are compared, and a plain rerun moved twin distance by 1.11, so it needs more runs before it is a finding. A shared seed does not bring different prompts together. So with Gemma4 a fixed seed makes the loop neither quieter nor more convergent.

SHORT-CAPTION ARM, 2026-12-10. Read in backlog/docs/ablation-arms.md, 'With shorter captions' (analysis/arms.py, analysis/arms.json). Captions 0.25 of the baseline's length. Predicted from the captioners' trend: jitter x0.68, tau0 x0.33, alpha x0.74. Observed over the baseline: jitter 1.04 (0.95--1.13), tau0 1.61 (0.91--2.86), alpha 0.95 (0.71--1.26), Q 1.66 (1.13--2.45), twin distance 1.22 (1.01--1.47), memory -0.11 (-0.24 to 0.01). Against October's runs of the same network: jitter 0.97, tau0 1.31, Q 2.00 (1.23--3.24), twin distance 1.10 (0.89--1.34). 27 of 40 runs return to a caption already given (none in the baseline); 2.1% of late steps repeat the caption word for word. arms.py now also sets every arm against every other, because each comparison with the baseline shares its draw: the baseline's twin distance (0.33) is the lowest of the four sets of runs, and neither arm's twin distance differs from October's. Against both references the fixed-seed arm's alpha is lower (0.76, 0.71). ACs left unticked for Sungyeon and Ben: AC#3's determinism rerun and TASK-71 variants were not part of these arms.

CLOSED ON BEN'S DECISION, 2026-12-11. AC#1: the short-caption predictions and what would count against them were committed before the arm ran; for the fixed seed the note held the pilot's expectation and said the model predicts nothing for the waits. AC#2: the arms and October's runs of the same network, cut to 150 states, go through one code path (analysis/arms.py). The criterion on the fixed-seed arm was reworded: TASK-71's prompt variants are deferred, because 39 of 40 Gemma4 fixed-seed runs reach no cycle, so whether a variant ends where its original does has an answer only with Moondream3. Determinism: a step replayed within a session repeats exactly (analysis/jitter_source.json); no whole run was executed twice, and a step regenerated in a later session differs. STILL OPEN, to decide after TASK-115's dataset: memory itself. Short captions have memory lower by 0.11 against the baseline (-0.24 to +0.01) and by 0.06 against October's runs; one arm detects 0.18, and a difference of 0.1 needs about four times the runs (2-3 GPU-days).
<!-- SECTION:NOTES:END -->
