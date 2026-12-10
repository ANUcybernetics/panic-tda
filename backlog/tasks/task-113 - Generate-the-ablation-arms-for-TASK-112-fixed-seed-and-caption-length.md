---
id: TASK-113
title: 'Generate the ablation arms for TASK-112: fixed seed and caption length'
status: Done
assignee: []
created_date: '2026-12-02T15:00:00Z'
updated_date: '2026-12-10T12:26:13Z'
labels:
  - experiment
  - gpu
dependencies:
  - TASK-117
references:
  - lib/panic_tda/engine/run_executor.ex
  - lib/panic_tda/models/genai.ex
  - backlog/docs/research-programme.md
  - backlog/docs/waiting-model.md
  - backlog/docs/ablation-arms.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Data for TASK-112 (Sungyeon owns the question and the analysis). Proposed for Ben, who builds the datasets, subject to his agreement. It waits on TASK-117 AC#3: the model's predictions say which arms, and what horizon, are worth running.

Two arms, each changing one thing from the follow-up (experiment 01a10613):
- Fixed seed: a run is given one text-to-image seed and uses it at every step. A few seeds are crossed with every prompt, and with TASK-71's variants of some prompts for TASK-112 AC#3. This departs from the programme's standing rule that every invocation draws its own seed (research-programme.md), so the arm is its own experiment and is never pooled with the panel or the follow-up.
- Caption length: two or three lengths within one captioner, set by its instruction or its own length setting and never by a token cap (decision-01). Each setting is tried on a handful of images before the run, for what it does to the captions and against the 512-token encoder ceiling. Padding is a perturbation in T2I text encoders (Toker et al. 2025), so max_sequence_length stays as the follow-up had it.

A STARTING SIZE. A cell of 40 runs to 1,000 text states took two to four days on the follow-up's cheaper pairs. The fixed-seed arm at five prompts by eight seeds is one such cell, and a deterministic run may settle early and need less. The caption-length arm at the follow-up's five prompts by eight runs is one cell per length. On one model pair that is three or four cells, 6-16 GPU-days, before the prompt variants. Flux2Klein + Gemma4 is a pair the follow-up already ran; a Moondream3 pair suits the caption-length arm if its length setting is the knob.

Open choices, to settle with Sungyeon before GPU time: model pair; how many seeds; the caption length settings; horizon per arm; the prompt variants for the nearby-prompt runs.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The design (model pair, arms, seeds, prompts, runs per prompt, horizon, caption lengths) is written down with its GPU-day cost and TASK-117's predictions for each arm, and agreed with Sungyeon
- [x] #2 The pipeline supports a fixed seed per run and a caption length setting per experiment, with tests, and records every seed
- [x] #3 Each arm runs to completion, is exported, and passes the audit the follow-up passed
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
FIXED-SEED CHECK, 2026-12-09 (Claude; details in TASK-112's notes and analysis/fixed_seed_check.json). On Flux2Klein + Gemma4 a fixed seed makes the loop a deterministic map, repeatable across processes and batch mates. It does not make it quiet: step size and the part of a step given back at the next are within a fifth of the fresh-seed values, and one run of six reaches a cycle within 150 states. A six-run, 150-state pass took 2.3 hours on the GPU at 55 seconds a state for six runs, because the two models swap each step; the engine's batching will be faster.

FOR THE DESIGN. Do not spend GPU-days on a fixed-seed arm sized as a noise ablation. Before sizing it: run the same check on a short-caption network (Flux2Klein + Moondream3) to see whether cycles arrive within a few hundred states, and decide with Sungyeon whether the arm is now about attractors of the deterministic loop. TASK-117's first pass also says runs of 150 states do not fix the ageing exponent, so any arm that is to be read through the model needs a longer horizon on fewer runs.

AGREED WITH BEN 2026-12-09. The fixed-seed arm does not run as a noise ablation: a fixed seed keeps about four fifths of the jitter (analysis/fixed_seed_check.py). Before any arm is sized, two pilots run: the fixed-seed check repeated on a short-caption pair (Flux2Klein + Moondream3), and a test of where the jitter comes from (one caption redrawn at a new seed, against a slightly changed caption at the same seed). The caption-length arm, if it is to be read through TASK-117's model, needs longer runs on fewer prompts than 150 states. Still to settle with Sungyeon: whether the fixed-seed arm is restated as a question about attractors of the deterministic loop.

ARM SIZING FROM TASK-117, 2026-12-09 (Claude; backlog/docs/waiting-model.md, analysis/arm_predictions.json). Run the arms short. One cell of five prompts by eight runs learns almost nothing more from 1,000 states than from 150: the spread is between runs. At 150 states one cell detects a ratio of 1.17 in jitter, 1.26 in twin distance, 2.2 in tau0 and 1.5 in alpha. Across the panel's captioners a doubling of caption length goes with 1.21 times the jitter and 1.74 times the tau0, so a two-fold length contrast needs about 80 runs an arm to show in tau0, or the contrast should be four-fold. Cap captions at a sentence end: captions cut mid-sentence took larger steps (decision-01). JITTER-SOURCE PILOT (analysis/jitter_source.py, analysis/jitter_source.json; Flux2Klein with Gemma4 and with Moondream3, 40 steps at state 500): a step replayed unchanged repeats exactly; the same image stored at AVIF quality 40 moves the caption 0.96 and 0.80 of a jitter; a full stop toggled in the caption 1.08 and 1.17; a new seed 1.21 and 1.55. So the jitter is the captioner's response to small image differences, and the seed arm as written (does a fixed seed remove the jitter?) is already answered: it removes about a fifth. Still running: the Moondream3 fixed-seed passes and the stored-image control.

FIXED-SEED PASSES, BOTH CAPTIONERS, 2026-12-09 (Claude; analysis/fixed_seed_check.json; backlog/docs/drift-and-memory.md, With the seed held fixed). This corrects the note above, which said a fixed seed removes about a fifth of the jitter: that holds for Gemma4 only. Flux2Klein + Moondream3, three prompts by two seeds, 150 states: all six runs are on a cycle within 26 states (periods 1, 1, 1, 2, 4, 4; 5 to 26 distinct captions), step 0.004 against 0.034-0.036 with a fresh seed, and the two seeds of a prompt end 0.19 apart and stay there. Flux2Klein + Gemma4: one of six runs cycles (from state 124, period 6), jitter 0.034-0.038 against 0.041-0.044. In both, another process and other batch mates give identical captions over 30 states. So with Moondream3 the seed is what keeps a run moving, and with Gemma4 the deterministic map moves without it. For the arms: a fixed-seed arm on a Moondream3 network needs no long runs, since it stops within 30 states; many prompts and seeds at 30 states would instead map each seed's resting captions. A fixed-seed arm on a Gemma4 network is the one whose waits are unknown.

STORED-IMAGE CONTROL, 2026-12-09 (Claude; analysis/jitter_source.json, the_stored_image). Replayed on 2026-12-09 from the stored caption and seed, the generator gives an image that differs from the one the run stored in October in all 40 steps of both networks, by a pixel rms of 0.012 and 0.014 on a 0-1 scale. Its caption is 0.99 (Gemma4) and 0.78 (Moondream3) of a jitter from the caption of the stored image. Gemma4 gives the stored image its stored caption in 40 of 40; Moondream3 in 23 of 40. Within the session a replay repeats exactly, in other batch order too. The cause of the difference from October is not identified (library or driver versions, or how the engine formed its batches). Consequence for the arms: compare arms as distributions generated in one session; do not rely on regenerating a stored step.

PIPELINE SUPPORT, 2026-12-09 (Claude; commit 'engine: let an experiment fix a seed per run and set the caption instruction'). AC#2 is met. An experiment's run_seeds gives each run number one text-to-image seed, used at every step and for every prompt, so seeds are crossed with prompts; the seed is stored on the run and on every invocation. i2t_instruction replaces the captioners' instruction ('Describe this image.'), which sets caption length without a token ceiling; Moondream3's caption() takes no instruction and raises if one is set. Both are exported (experiments.run_seeds, experiments.i2t_instruction, runs.seed). Tests: test/engine_test.exs, test/resume_test.exs, test/resource_validation_test.exs, test/data_export_test.exs.

DESIGN SET, 2026-12-09 (Claude; backlog/docs/ablation-arms.md). With Sungyeon away, Ben asked for a scientific recommendation and accepted it, so AC#1 is ticked on his decision. Three arms on Flux2Klein + Gemma4, each the follow-up's five prompts by eight runs to 150 text states (12,000 invocations, about 8 hours): a baseline generated in the same session, a fixed seed (eight seeds crossed with the five prompts), and short captions set by the instruction 'Describe this image in three sentences.'. A pilot on 80 stored images (analysis/caption_instruction.py) gives 55 words under that instruction against 218 under the default, a four-fold cut, with every caption ending at a sentence end. The instruction also changes layout: 98% of default captions use bold headings and bullets, and none of the three-sentence ones do, so the arm measures the instruction's effect, of which length is one part. Predictions for a four-fold cut: jitter divided by 1.46, tau0 by 3.0, alpha by 1.34; one arm detects the first two. Left out: the nearby-prompt runs of TASK-112 AC#3, and a middle length. A tiny real experiment with run_seeds and i2t_instruction ran end to end before launch. mix experiment.delete failed on its first call for that experiment and succeeded on the second; not investigated.

TWO ARMS RUN, 2026-12-10 (Claude; backlog/docs/ablation-arms.md, analysis/arms.json). Baseline 01a25ac9 and fixed seed 01a25c78 each ran 7.9 hours, were exported (01a25ac9_parquet, 01a25c78_parquet) and pass analysis/panel_audit.py (analysis/arm_baseline_audit.json, analysis/arm_fixed_seed_audit.json). The baseline agrees with October's follow-up runs of the network over 150 states (no interval excludes no change). Fixed seed over baseline: jitter 0.99 (0.92-1.06), twin distance at the end 1.23 (1.04-1.46), memory -0.11 (-0.22 to -0.002), alpha 0.76 (0.59-0.99), tau0 0.85 (0.46-1.58); 1 of 40 runs reaches a cycle; runs of different prompts on one seed end no closer than on different seeds (0.609 against 0.604). The short-caption arm is running.

ALL THREE ARMS RUN, 2026-12-10. Short-caption arm 01a25e2a ran 15:16--22:38 (7.4 h), exported to 01a25e2a_parquet and passes analysis/panel_audit.py (analysis/arm_short_captions_audit.json): 6,000 images decode, no empty, cut-off or looping caption, no split step, no missing embedding; median 54 words a caption against the baseline's 213. The audit flags one step of 41 s against a median of 6, the run's first. Results for all three arms are in backlog/docs/ablation-arms.md from analysis/arms.json. The many-prompt dataset (TASK-115) started straight after on the same chain.
<!-- SECTION:NOTES:END -->
