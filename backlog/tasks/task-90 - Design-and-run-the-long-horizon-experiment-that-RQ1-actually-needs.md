---
id: TASK-90
title: Design and run the uniform 250-300 step factorial that both RQs need
status: Done
assignee:
  - '@claude'
created_date: '2026-09-04T01:00:00Z'
updated_date: '2026-12-08T22:07:04Z'
labels:
  - experiment
  - paper
  - gpu
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
RQ1 asks whether the loop reaches a stationary regime, how many metastable regions it has, and what the escape times between them are. Hintze et al. define attractors by k-means on ENDPOINT embeddings at t=100, which assumes convergence rather than demonstrating it. The gap is a trajectory-based definition over a horizon that resolves the slow timescales. See backlog/docs/research-programme.md.

WHAT THE EXISTING DATA SAYS (analysis/long_horizon_baseline.py, four 200-step experiments from Feb/Mar, old lineup, truncated captions, so design evidence only). Step-to-step distance and drift from the initial caption both plateau by step 100-150 to a persistent nonzero level. Exact caption repetition is not absorption: runs leave the repeated string immediately, and repetition tracks caption length (38/40 runs for a 23-word captioner, 0/32 for a 100-word one). So the loop is a Markov chain with a stationary regime, and the horizon question is whether there are metastable regions with escape times longer than the trajectories, not whether motion stops.

THE DESIGN. One uniform factorial (the v2 5x5 panel), 250-300 steps, 20 prompts, random recorded seed per text-to-image invocation, greedy captioner. Many independent trajectories past burn-in are the standard MSM input. The horizon is justified by implied-timescale convergence with lag time, which TASK-76 needs anyway; cells whose slowest timescale does not converge within the trajectory are reported as unresolved rather than extrapolated. No claim of a fixed 1000-iteration horizon.

COST. Measured per-item times (the model predicted 14.9 days for the panel that took ~17): 250 steps at 4 runs/prompt is 74 GPU-days, 300 steps is 89, 300 steps at 2 runs/prompt is 45. Flux2Dev and GLMImage are 86% of text-to-image time. Runs per prompt is the cheaper lever than horizon once past the plateau.

PREREQUISITES. Seed recording needs a seed attribute on Invocation (Ash migration), the seed passed through to the Python invoke path (currently generator=None), and a test that a stored seed regenerates the image. TASK-89 must land first, so the chosen horizon can be checked against the drift/noise decomposition. Already met: v2 lineup pinned and GPU-green (TASK-87), step counts measured (TASK-83), step-level CUDA retry (TASK-79).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Per-invocation text-to-image seed generated, stored on Invocation and passed to the generator, with a test that a stored seed regenerates the image; captioner stays greedy and both policies are recorded in the paper's methods
- [x] #2 TASK-89 landed first, and its noise share used to sanity-check that the stationary step size at the chosen horizon is resolvable
- [x] #3 Horizon (250-300), runs per prompt and prompt count chosen, with the GPU-day cost and the implied-timescale justification written in a form that can go into methods
- [x] #4 Config committed as a versioned file and a short pilot at the chosen horizon on one fast network confirms per-step cost and that nothing degrades over the trajectory
- [x] #5 Run launched detached with a resumable config, and the expected completion date recorded
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. AC#1: seed recording landed and GPU-verified (TASK-93); greedy captioner enforced (decision-02); both recorded in body.typ methods notes (2026-09-04/05 entries).
2. AC#2: TASK-89 landed; the settled step is at the noise floor at any horizon past the plateau, so the horizon is justified by state-level kinetics, not step size. Written into backlog/docs/long-horizon-design.md.
3. AC#3: 300 steps, 20 prompts, runs per prompt with the cost table in the design doc; config committed as config/long_horizon_panel_4x5_300.json at num_runs 4.
4. AC#4: pilot config/long_horizon_pilot_flux2klein_moondream3.json (4 prompts x 1 run x 300 steps) launched 2026-09-05 as experiment 01a0708e; checked by analysis/long_horizon_pilot.py.
5. AC#5: launch after Ben chooses runs per prompt (2 = 33 GPU-days, 4 = 67).
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
PILOT DONE 2026-09-05 (AC#4): experiment 01a0708e, Flux2Klein + Moondream3, 4 prompts x 1 run x 300 steps, 2 h 05 min wall clock. Per-item times match the cost table (Flux2Klein 4.7 s vs 4.1, Moondream3 2.3 s vs 2.4); the rest of the wall clock is the 11 s model swap on every step, which a full panel cell amortises over 40-80 items (3-5%). Nothing degrades over 300 steps: caption length flat at 44-48 words, zero exact repeats in 600 captions, step distance 0.03-0.05 with no trend; drift from t0 keeps growing while step size does not, the stationary-chain-on-a-large-space signature. Details and table in backlog/docs/long-horizon-design.md, numbers in analysis/long_horizon_pilot.json.

AC#3: 300 steps, 20 prompts, 20 cells; cost by runs per prompt (with the 17/14.9 overhead): 1 run 16.7 GPU-days, 2 runs 33.4, 3 runs 50.1, 4 runs 66.8. Runs per prompt settled at 2 on 2026-09-05 (33.4 GPU-days); config/long_horizon_panel_4x5_300.json has num_runs 2. Only the launch (AC#5) remains.

PRE-LAUNCH ENGINEERING REVIEW 2026-09-05 (wall clock). Where the time goes: the July panel's database timeline puts 390.7 of 419.3 wall-clock hours inside model calls; swaps and inserts between steps were 1-4 s per step (about 1 h in total; the other 27.6 h was a GLMImage anomaly, no longer in the lineup). So the only levers that matter are inside the invocations, and Flux2Dev is 69% of them.

1. Allocator flag (the headline). setup() sets PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, inherited from the Feb 2026 OOM-fix commit (494ab2b) and never measured on its own. With Flux2Dev's sequential CPU offload it costs a third of the model's time. Measured today, batch of 4 at 12 steps, 1024 px, same seeds:
   - standalone script: 43.6 s/item without the flag, 59.5 with it
   - mix gpu.bench Flux2Dev --batch-sizes 4 --n 4: 57.6 s/item with (current code), 43.4 without; batched-vs-serial parity identical (mean 5.78, max 12.58) in both
   Removing the line saves about 14 s per Flux2Dev image, roughly 4.9 GPU-days off the 33-day panel. Effect on the other three generators and the captioners not yet measured (they are resident, so likely smaller). Fragmentation is what the flag guards against; the panel's batch shapes are fixed within a cell, each cell starts from unload_all_models, and Retry restarts the interpreter on a sticky CUDA error, so the safety net already exists. One-line change; validate with mix gpu.bench on all four generators and a GPU smoke subset before launch.

2. Captioner batch cap. _I2T_MAX_BATCH is 8; a panel cell captions 40 per step. Measured on 40 pilot images, s/caption at cap 8 / 20 / 40: Qwen3VL 1.99 / 1.26 / 1.03 (peak 19.0 GiB at 40), Gemma4 1.01 / 0.53 / 0.37 (17.8), JoyCaption 1.14 / 0.62 / 0.46 (13.4), Qwen25VL 0.84 / 0.62 / 0.54 (17.6). Moondream3 captions serially inside its batch path (1.6 s/caption) and is unaffected. Worth about 0.7 GPU-days. Caveat: greedy captions change with batch composition (8-vs-40 identical for 1, 5, 4 and 18 of 40 respectively), so the cap is part of the captioner's effective definition; it already is at 8, but whatever value launches should stay fixed for the whole panel and be recorded in methods.

3. Image transport. Python returns each image as lossless WEBP (335 ms per 1024 px image) and Elixir re-encodes to AVIF serially (156 ms); about 0.5 s per image inside the measured invocation time, 20 s per 40-image step, roughly 0.7 GPU-days over the panel. PNG at compress_level=1 is 36 ms for the hop and the AVIF encodes parallelise cleanly (8 in 363 ms). Lossless, mechanical.

Measured and rejected as not worth the fragility: diffusers group offloading for Flux2Dev (54.7 s/item vs 57.7, with a GPU memory warning); keeping half the transformer resident via a device map (41.5 vs 43.6 s/item at the same allocator setting, at 39.5 GiB peak); Moondream3 compile() (no-op through the HF wrapper, would break under per-step CPU/GPU swapping anyway); keeping both models resident to skip swaps (about 0.5 GPU-days at most, needs a memory heuristic). Scripts and logs in the session scratchpad only; the numbers above are the record.

FIXES LANDED 2026-09-06 (all three from the review above): allocator flag removed, _I2T_MAX_BATCH 40, PNG transport with parallel AVIF encoding. mix gpu.bench without the flag: Flux2Dev 43.4 s/item at batch 4 (was 57.6), SD35Medium 5.5, ZImageTurbo 5.2, Flux2Klein 3.5, parity unchanged. Cost table in backlog/docs/long-horizon-design.md recomputed: 2 runs per prompt is now 21.9 GPU-days model, 25.0 with the old overhead factor (was 29.3 / 33.4). Details per lever in backlog/docs/model-optimisation-log.md iterations 4-6.

PRE-LAUNCH SMOKE 2026-09-07 on the code that will run the panel (the pilot predates the 2026-09-06 fixes, and iterations 5 and 6 of the optimisation log had no test gate). One cell at the panel's batch shape, Flux2Klein + Qwen3VL, 20 prompts x 2 runs x 4 steps: completed in 8 min, no errors or retries, 80 image invocations with 80 distinct recorded seeds, 80 captions with 0% cut at the generation ceiling, embeddings and persistence diagrams written. Deleted afterwards (experiment 01a07a10). Launch script and systemd unit installed and identical to bin/, linger on, 352 GB free, no stale logs/long-run.id.

One finding, now TASK-100: Qwen3VL captions of early-step images exceed the 512-token encoder ceiling for 14 of 80 under SD35Medium's T5 tokenizer (p90 563, max 744) and 2 of 80 under the Flux2 and Z-Image tokenizers, so the generator silently reads a cut caption on those steps. The other four captioners are under 512 on every measured image. Ben to decide whether to launch with this measured and disclosed post hoc (TASK-100) or swap Qwen3VL first.

READY 2026-09-07 (after TASK-101). Qwen3VL and its 4B/2B variants all exceed the 512-token ceiling, so the panel launches as 4x4 from config/long_horizon_panel_4x4_300.json, 16 cells, 20 prompts x 2 runs x 300 steps, about 20 GPU-days with overhead (long-horizon-design.md recomputed). Found and fixed: bin/panic-experiment.service and the installed unit still pointed ExecStart at the 4x5 config; both now name the 4x4 config, daemon-reloaded, not started. Re-verified: no code change since the pre-launch smoke (only analysis and docs), mix test 115/0 with GPU excluded, unit identical to bin/, linger on, no logs/long-run.id, 351 GB free, GPU idle. Launch is: systemctl --user start panic-experiment; then record the experiment id from logs/long-run.id and the expected completion date here (AC#5).

PRE-LAUNCH RESOLVABILITY CHECK 2026-09-14 (backlog/docs/escape-time-resolvability.md, analysis/escape_time_prior.py): escape times longer than a trajectory are estimable from the ensemble and are bounded by the crossings per cell, so the design's aggregate-sampling argument holds and runs per prompt stays the lever. At 40 x ~100 stationary states a cell resolves implied timescales under ~150 text states and escapes up to a few hundred to an order of magnitude; 4 runs/prompt puts an interval on them. The old 5,000-step data says a non-repeating loop's slowest timescale is ~150 text states with one dominant set and rare satellites (excursions once per thousands of states), which no affordable design resolves per cell and which is reported as a lower bound. Launch unchanged; add the second batch where the first says it is needed.

LAUNCHED 2026-09-14 14:16 AEST as experiment 01a09e21 (systemctl --user enable --now panic-experiment; the unit had been installed but never enabled, so it would not have come back after a reboot). Step 0 matches the cost model: SD35Medium 40 images in 4 min 07 s including cold load, Moondream3 40 captions in 1 min 46 s. Expected completion from the long-horizon-design.md per-item times, model-only to with-overhead: SD35Medium cells by 16-17 Sep, ZImageTurbo by 18 Sep, Flux2Klein by 19-20 Sep, Flux2Dev and the panel by 2-4 Oct 2026. Found and fixed at launch: bin/long-run's awk stage (mawk) block-buffered its piped input, so logs/long-run.id stayed empty until mix exited and a reboot or stop would have created a second experiment; the running instance's id file was written by hand and the script now captures the id with grep alone.

DATABASE MOVED 2026-09-14 16:57 AEST to /data/panic_tda/panic_tda_dev.db (the 3.7 T volume, 2.1 T free); priv/panic_tda_dev.db is now a symlink to it, so config and every script path are unchanged and SQLite writes its WAL beside the real file. Stopped the unit, checkpointed the WAL, copied (cmp identical, quick_check ok), restarted. The mid-cell resume worked as designed: it lost the in-progress Moondream3 step, redid it with all 40 items, and left no duplicate (run, sequence_number) pairs and no incomplete invocations.

STATUS 2026-09-22 (mid-panel). 12 of 16 cells complete, each inside its predicted window: SD35Medium cells 14 Sep 14:16 to 16 Sep 17:32 AEST, ZImageTurbo to 18 Sep 18:56, Flux2Klein to 20 Sep 05:32; 7.7-14.4 h of wall clock per cell, and every finished cell has its 12,000 invocations, 6,000 embeddings and 40 persistence diagrams. Flux2Dev + Moondream3 is at step 175 of 300 after 56.8 h; the other three Flux2Dev cells have not started.

REVISED COMPLETION 5-7 Oct 2026 (launch estimate was 2-4 Oct). Flux2Dev measures 50.4 s/item in the panel (33.6 min per 40-image step) against the 43.4 s/item mix gpu.bench gave after the allocator flag came out, 16% over; the captioner half of a step-pair costs 1-2 min, so a pair is ~35 min clean and ~39 min including interruptions. Remaining work: 125 steps of the current cell (~41 h), then three Flux2Dev cells at ~95 h each (the other three captioners run ~2.5 h lighter per cell than Moondream3), about 13.5 days from 22 Sep 14:30 AEST. Flux2Dev is now the entire remaining budget, so nothing else moves the date.

OOM 2026-09-22 00:53 UTC. The OOM killer took the unit after 8 days up; systemd restarted it a minute later and experiment.resume picked up mid-cell at step 164, costing ~10 min. cgroup memory is back at 118 G, but 99 G of that is page cache with 98 G available, so it is the SQLite working set rather than a leak. Expect a repeat roughly weekly at ~10 min each.

No degradation in the current cell: caption length drifts 301 to 270 chars over 175 steps, gradual, with nothing cut at the generation ceiling. The 13 GB database sits on /data with 2.1 T free.

COMPLETED 2026-10-04 03:14 AEDT (2026-10-03 16:14 UTC), inside the 2-4 Oct launch estimate. Service exited 0. The four Flux2Dev cells finished 23 Sep, 26 Sep, 30 Sep and 3 Oct (UTC). Restarts over the run: 14 Sep (database move), 15 Sep, 22 Sep (the OOM kill), 23 Sep, 1 Oct; none left a gap or duplicate.

POST-RUN INTEGRITY CHECK 2026-10-04 (read-only SQL against the database): 16 cells x 40 runs x 300 steps = 192,000 invocations, every run with exactly steps 0-299, none incomplete, no empty image or caption, every step linked to the previous step of its own run; 96,000 images each with a seed (95,999 distinct); 96,000 embeddings, one per caption, uniform vector size; 640 persistence diagrams, one per run, all with data.

Two things that look like faults and are not. (1) experiment.status reports Gemma4 at 13.1% truncated (3,151 of 24,000 captions not ending in terminal punctuation); a sample of eight all end in '.**', markdown bold closing after the full stop, so the heuristic is miscounting rather than captions hitting the ceiling. Sampled, not counted in full. (2) About 1,180 images are under 5 kB, concentrated in a few runs. The entries traced go through coherent captions (fog, dark scenes, flat colour fields), so they are compressible images rather than generation failures. Some Flux2Dev runs settle into an all-black loop: Flux2Dev + Gemma4 on 'a city slowly turning into a forest' has 140 small images of 150, with the caption repeating 'The image you provided is completely black'. Relevant to the metastability analysis (TASK-76).

CORRECTION 2026-10-04 to the post-run check above. The all-black run is Flux2Dev + Gemma4 on 'a glass bottle beside a candle', not 'a city slowly turning into a forest': I matched the smallest files to the wrong run. The city run's 140 small images are bright fog (mean luma 151), which compresses well; file size was a poor proxy for a flat image. Decoding every image (analysis/panel_audit.py) finds 224 flat images in 3 of the 640 runs: the bottle-and-candle run from step 62 (black) and two SD35Medium + Gemma4 runs (lime green, from steps 62 and 102). The Gemma4 figure also firms up: with markdown closing marks allowed for, 1 of 24,000 Gemma4 captions lacks terminal punctuation, and that one ends on a bullet point, so none was cut.

PRUNED 2026-12-09 (evergreen notes policy). backlog/docs/long-horizon-design.md and analysis/{long_horizon_baseline,long_horizon_pilot}.{py,json} are deleted; last present at commit ca6d833. They were the design study for the panel (old 200-step runs, the 300-step pilot, the cost model). The panel has run; its data is checked in backlog/docs/panel-audit.md and read in backlog/docs/drift-and-memory.md. The old runs' reading of a plateau in step size as a stationary regime did not hold: the panel shows a steady step is jitter and the slow part is still moving.
<!-- SECTION:NOTES:END -->
