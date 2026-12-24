# PANIC-TDA project overview

PANIC-TDA is an Elixir application that feeds the output of a text-to-image
model to an image-to-text model and back, many times over, and records the
trajectory. The research question and its current answers are in
`backlog/docs/research-programme.md`.

The pipeline has two stages:

1. **Runs stage**: execute networks of genAI models where outputs become inputs
2. **Embeddings stage**: embed text outputs into high-dimensional semantic space

`mise exec -- mix cluster.recompute` (EVoC clustering) and
`mise exec -- mix experiment.diagrams <id-prefix>` (persistence diagrams) are
manual steps outside the pipeline, and no current analysis uses either.
`cluster.recompute` pools every experiment in the database and relabels them
all.

## Development

- the one machine is a 24-core (48-thread) Threadripper with 128 GB of RAM and
  an RTX 6000 Ada (48 GB)
- run GPU smoke tests (all real model combinations) with
  `mise exec -- mix test --include gpu` --- takes ~70 min on an RTX 6000 Ada
- Python interop is via Snex --- the interpreter maintains persistent state
  across `pyeval` calls. The model registry (loading, invoking, embedding) lives
  in `priv/python/panic_models.py`; Elixir calls into it via short inline
  `pyeval` glue. The Snex venv is `priv/python/pyproject.toml`, locked by the
  tracked `priv/python/uv.lock`: run `uv lock` in `priv/python` after changing
  it, and commit both
- check the Python with `uvx ruff check priv/python analysis` and
  `uvx ty check priv/python --python _build/dev/snex/projects/Elixir.PanicTda.Models.PythonInterpreter/venv`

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
- **i2t_instruction**: the instruction given to every image-to-text model
  (optional; default "Describe this image."). Moondream3 takes none, so an
  experiment that sets one cannot include it
- **run_seeds**: one text-to-image seed per run number, used at every step of
  that run and for every prompt (optional; default is a fresh seed for every
  invocation). Never pool a fixed-seed experiment with one that draws fresh
  seeds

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
`priv/python/panic_models.py`). The pipeline embeds only text: every second state
in an alternating network is text, and a caption represents the image before it.
`analysis/image_embedding.py` embeds the images of the panel and the follow-up.

### Approximate model run times

Seconds per item when batched, on one NVIDIA RTX 6000 Ada.

| Model             | Per item |
| ----------------- | -------- |
| **Text-to-image** |          |
| SD35Medium        | ~6.5 †   |
| ZImageTurbo       | ~6       |
| Flux2Klein        | ~4.1 †   |
| Flux2Dev          | ~43 ‡    |
| **Image-to-text** |          |
| Moondream3        | ~2.4 ¶   |
| Qwen25VL          | ~0.9 †   |
| Qwen3VL           | ~4.0 ¶   |
| Gemma4            | ~2.6 ¶   |
| JoyCaption        | ~2.2 ¶   |

† is a median over 300 batches of 40. ‡ is warm time from `mix gpu.bench` at
`batch=4`. ¶ is per caption at natural length over a batch of four; the
captioner batch cap is 40 (`_I2T_MAX_BATCH`), and Moondream3 captions serially.
ZImageTurbo's figure is a rough estimate. Benchmark and quality gate:
`mix gpu.bench`; history is in `backlog/docs/model-optimisation-log.md`.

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

Run logs (`logs/long-run.*.log`) and `mix` output hold every SQL statement with
its image bytes: filter them (`grep`, `cut -c1-200`), never print them whole.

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
currently true. Edit the note that owns a result in place; never append a
correction below the old claim. Each figure lives in one note, quoted from its
script's JSON, and other notes link to it.

When an analysis is ruled out, record the finding and what it rested on in its
backlog task, add a row to "Ruled out" in `backlog/docs/research-programme.md`,
then delete its note, script and JSON and remove it from the paper skeleton.

Durable project guidance goes in this file, not in agent memory.

<!-- usage-rules-start -->
<!-- ash-start -->

## ash usage

_A declarative, extensible framework for building Elixir applications._

[ash usage rules](deps/ash/usage-rules.md)

<!-- ash-end -->
<!-- usage-rules-end -->
