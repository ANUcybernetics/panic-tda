# PANIC-TDA project overview

PANIC-TDA is an Elixir application for computing recursive text-to-image and
image-to-text model trajectories and analysing them using
[topological data analysis](https://en.wikipedia.org/wiki/Topological_data_analysis).
It systematically explores how information flows through networks of generative
AI models by feeding outputs recursively back as inputs, creating "trajectories"
through semantic space.

The project implements a two-stage computational pipeline:

1. **Runs stage**: execute networks of genAI models where outputs become inputs
2. **Embeddings stage**: embed text outputs into high-dimensional semantic space

Two analyses are separate manual steps, not part of the pipeline:
`mise exec -- mix cluster.recompute` runs global EVoC clustering over all raw
embeddings for each embedding model, pooled across experiments, and
`mise exec -- mix experiment.diagrams <id-prefix>` computes each run's
persistence diagram (opt-in since TASK-77 found they add nothing to distance
statistics; `backlog/docs/research-programme.md`, "Ruled out").

For detailed design rationale, see @DESIGN.md.

## Development

- run GPU smoke tests (all real model combinations) with
  `mise exec -- mix test --include gpu` --- takes ~70 min on an RTX 6000 Ada
  (172 tests, mostly bottlenecked by T2I model invocations)
- Python interop is via Snex --- the interpreter maintains persistent state
  across `pyeval` calls. The model registry (loading, invoking, embedding) lives
  in `priv/python/panic_models.py`; Elixir calls into it via short inline
  `pyeval` glue. The Snex venv is `priv/python/pyproject.toml`, locked by the
  tracked `priv/python/uv.lock`: run `uv lock` in `priv/python` after changing
  it, and commit both
- check the Python with `uvx ruff check priv/python analysis` and
  `uvx ty check priv/python --python _build/dev/snex/projects/Elixir.PanicTda.Models.PythonInterpreter/venv`
- the project uses a separate SQLite database

## Running experiments

Experiments are configured via JSON files in `config/` and run with:

```
mise exec -- mix experiment.run config/my_experiment.json
```

The task handles database setup and runs the full pipeline (runs → embeddings).

### Configuration format

```json
{
  "networks": [
    ["SD35Medium", "Moondream3"],
    ["Flux2Klein", "Gemma4"]
  ],
  "prompts": ["a red apple"],
  "embedding_models": ["Qwen3Embed"],
  "max_length": 100,
  "num_runs": 1
}
```

- **networks**: list of networks, where each network is a list of models that
  cycle (T2I → I2T → T2I → ...); runs sharing the same network are batched in
  lockstep, different network groups run sequentially
- **prompts**: initial text inputs; each prompt creates `num_runs` runs per
  network
- **embedding_models**: models used in the embeddings stage
- **max_length**: number of model invocations per run
- **num_runs**: number of runs per prompt per network (optional, default 1)
- **i2t_max_new_tokens**: uniform generation ceiling for every image-to-text
  model (optional; default is each model's own limit in `panic_models.py`)

### Available models

| Type            | Models                                                                      |
| --------------- | --------------------------------------------------------------------------- |
| text-to-image   | `SD35Medium`, `Flux2Klein`, `Flux2Dev`, `ZImageTurbo`                       |
| image-to-text   | `Moondream3`, `Qwen25VL`, `Qwen3VL`, `Gemma4`, `JoyCaption`                 |
| text embedding  | `Qwen3Embed`                                                                |
| dummy (testing) | `DummyT2I`, `DummyI2T`, `DummyT2I2`, `DummyI2T2`, `DummyText`, `DummyText2` |

Every text-to-image invocation draws its own seed, stores it on the invocation
and hands it to the pipeline, so any step can be regenerated and
within-condition variation is attributable. Batched steps use per-item
generators, so an image depends only on its own seed.

Every model is pinned to an explicit upstream revision (`_REVISIONS` in
`priv/python/panic_models.py`). Only text is embedded: every second state in an
alternating network is text, and a caption represents the image before it.

### Approximate model run times

Measured on a single NVIDIA RTX 6000 Ada with NF4 quantisation where applicable.
Times include model loading/swapping overhead. Values marked with † are medians
from the `penguin_campfire` experiment (300 batches of 40 per model); embedding
rows are warm-cache timings after cold load; other values are rough one-off
estimates.

| Model             | Single invocation | Batch of 3 | Per-item (batch) |
| ----------------- | ----------------- | ---------- | ---------------- |
| **Text-to-image** |                   |            |                  |
| SD35Medium        | ~9s               | ~9s        | ~6.5s †          |
| ZImageTurbo       | ~8s               | ~18s       | ~6s              |
| Flux2Klein        | ~20s              | ~20s       | ~4.1s †          |
| Flux2Dev          | ~69s              | —          | ~43s ‡           |
| **Image-to-text** |                   |            |                  |
| Moondream3        | —                 | —          | ~2.4s ¶          |
| Qwen25VL          | ~12s              | ~14s       | ~0.9s †          |
| Qwen3VL           | —                 | —          | ~4.0s ¶          |
| Gemma4            | —                 | —          | ~2.6s ¶          |
| JoyCaption        | —                 | —          | ~2.2s ¶          |

‡ is warm per-item time from `mix gpu.bench` at `batch=4`. ¶ is seconds per
caption at natural length over a batch of four; the captioner batch cap is 40
(`_I2T_MAX_BATCH`), and Moondream3 captions serially. Benchmark and quality
gate: `mix gpu.bench`; history is in `backlog/docs/model-optimisation-log.md`,
per-captioner lengths and timings in
`backlog/docs/caption-length-by-i2t-model.md`.

### Other experiment tasks

- `mise exec -- mix experiment.list` --- list all experiments
- `mise exec -- mix experiment.status <id-prefix>` --- show experiment details
  and progress
- `mise exec -- mix experiment.resume <id-prefix>` --- resume an interrupted
  experiment (picks up where it left off: skips completed runs, computes missing
  embeddings; does not recluster or compute diagrams)
- `mise exec -- mix experiment.export <id-prefix> [--output path.mp4] [--fps 10] [--resolution hd|4k]` ---
  export mosaic video of an experiment
- `mise exec -- mix experiment.export --image <invocation-id> [--output image.png]` ---
  export a single invocation's image
- `mise exec -- mix experiment.export_images <id-prefix> [--output dir] [--every N] [--limit N]` ---
  dump every image invocation as an AVIF file (organised by network/prompt/run)
  with EXIF/XMP metadata (needs `exiftool`); `--every N` keeps every Nth image
  of each run
- `mise exec -- mix experiment.export_data <id-prefix> [<id-prefix> ...] [--output dir] [--embedding-model NAME] [--embed-prompts]` ---
  dump experiment data (everything except image bytes) to parquet, one file per
  table, for analysis in polars/pandas; `--embed-prompts` also embeds each run's
  initial prompt as a synthetic `sequence_number == -1` row (`t_0`)
- `mise exec -- mix experiment.delete <id-prefix> [--force]` --- delete an
  experiment and all its data
- `bin/long-run config/x.json` --- run an experiment to completion across
  crashes and reboots; the header comment covers the systemd unit
  (`bin/panic-experiment@.service`) that keeps it alive

Cells (one network's runs, batched in lockstep) execute in the order the config
lists them, and each cell is embedded as soon as its runs finish, so put the
slow generators last and analyse the fast cells while they run.

While a long run is live (`systemctl --user list-units 'panic-experiment@*'`),
leave `lib/`, `priv/`, `config/` and `bin/long-run` alone and keep other work
off the GPU. A restart resumes on whatever code is on disk, and editing an `.ex`
file recompiles the dev build at once through the format hook. `mix test` is
safe: it has its own build and database.

Before a run longer than any before it, rehearse the stages that follow a cell
at that length (`test/long_run_rehearsal_test.exs`). They first meet a run's
full length when its cell finishes, days into the GPU time.

## Analysis scripts

One-off analyses live in `analysis/` as uv inline-metadata scripts
(`#!/usr/bin/env -S uv run --script`) that write their results to a JSON file of
the same name beside them, so the number in a doc traces back to a tracked
script and its tracked output. Lock each script's dependencies with
`uv lock --script analysis/x.py` and commit the `.lock`; uv honours it
automatically, and without it the resolved versions float per machine. Scripts
that need the GPU models run inside the Snex venv instead and carry no header.

## Research notes

`backlog/docs/` and the paper skeleton
(`~/projects/research-papers/typst/semantic-dynamics-2026/`) state only what is
currently true. When a result changes, edit the note that owns it in place;
never append a correction below the old claim.

When an analysis is ruled out:

- record the finding in its backlog task, with what the finding rested on, so it
  can be reopened if that changes
- add one row to "Ruled out" in `backlog/docs/research-programme.md`: the
  reason, the task and the last commit that held the note
- delete the note, its script and its JSON, and remove it from the paper
  skeleton

Each figure belongs to one note and is quoted from the JSON beside its script.
Other notes and the paper link to that note instead of restating the figure.
Engineering records (`model-optimisation-log.md`, `ash-sql-cast-issue.md`) are
exempt.

Put durable project guidance in this file, not in agent memory.

<!-- usage-rules-start -->
<!-- ash-start -->

## ash usage

_A declarative, extensible framework for building Elixir applications._

[ash usage rules](deps/ash/usage-rules.md)

<!-- ash-end -->
<!-- usage-rules-end -->
