---
id: TASK-119
title: Fold the Snex.pyeval case blocks into with, once the many-prompt run ends
status: To Do
assignee: []
created_date: '2026-12-14T09:08:19Z'
labels:
  - models
  - engine
dependencies:
  - TASK-115
references:
  - lib/panic_tda/models/genai.ex
  - lib/panic_tda/models/embeddings.ex
  - lib/panic_tda/models/clustering.ex
  - lib/panic_tda/models/tda.ex
  - lib/panic_tda/models/python_bridge.ex
  - lib/panic_tda/export.ex
  - test/query_plan_test.exs
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A trial of burnish (https://github.com/QuinnWilton/burnish), a proof-backed Elixir simplifier, on 2026-12-14 proposed rewrites in this repo. They were checked in a scratch clone at 0875c94 (130 tests, 0 failures, 50 excluded, before and after) but not applied, because the TASK-115 run was live and lib/ stays unchanged until it ends. The patch files were temporary, so redo the edits by hand from this description.

Eleven functions wrap a Python call as `case Snex.pyeval(...) do {:ok, x} -> f(x); error -> error end`, several of them nested inside a `with`. Each becomes a `{:ok, x} <- Snex.pyeval(...)` clause with `f(x)` as the body, joining the enclosing `with` where there is one. None of those `with` blocks has an `else`. The functions: Clustering.evoc; Tda.compute_persistence_diagram; Embeddings.embed_real_text and embed_dummy_text; GenAI.invoke_real_t2i, invoke_real_i2t, invoke_batch_real_t2i, invoke_batch_real_i2t, invoke_dummy_t2i and invoke_batch_dummy_t2i; PythonBridge.swap_model_to_gpu.

Two `Enum.map |> Enum.join` pipelines become `Enum.map_join`: Export.net_label_text and the plan-reading helper in test/query_plan_test.exs. Both subjects are lists.

Six of the eleven have no test outside the `:gpu` tag (the four GenAI real-model functions, embed_real_text and swap_model_to_gpu), so the scratch run did not exercise them.

Leave one burnish proposal out: in engine/clustering_stage.ex it turns `if label == -1, do: nil, else: ...` into `if label != -1, do: ...`, which hides the nil written to a nullable field.

Found on the way: `MIX_ENV=test mix format` fails on every file with "Spark.Formatter requires sourceror to run", because mix.exs does not list sourceror. The dev environment was not checked, to keep off the live run's build.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The eleven pyeval wrappers use a with clause in place of the case, and each returns the same term as before for every result that is not {:ok, _}
- [ ] #2 Export.net_label_text and the query plan test helper use Enum.map_join
- [ ] #3 mix test passes with the :gpu tests in real_models_test.exs included, since only they reach the six real-model wrappers
- [ ] #4 MIX_ENV=test mix format --check-formatted runs without the Spark.Formatter sourceror error
<!-- AC:END -->
