defmodule Mix.Tasks.Experiment.Run do
  @shortdoc "Run a PANIC-TDA experiment from a JSON config file"

  @moduledoc """
  Runs a PANIC-TDA experiment pipeline from a JSON configuration file.

      $ mix experiment.run config/experiment.example.json

  The JSON config must contain the following keys:

    - `networks` - list of networks, where each network is a list of model names
      forming the cycle (e.g. `[["SD35Medium", "Moondream3"], ["Flux2Dev", "Qwen3VL"]]`)
    - `prompts` - list of initial prompt strings
    - `embedding_models` - list of embedding model names
    - `max_length` - integer trajectory length (must be > 0)

  Optional keys:

    - `num_runs` - number of runs per prompt (default: 1)
    - `i2t_max_new_tokens` - uniform generation ceiling for every image-to-text
      model (default: each model's own hardcoded limit)
    - `i2t_instruction` - the instruction given to every instruction-driven
      image-to-text model (default: the one in `panic_models.py`)
    - `run_seeds` - one text-to-image seed per run number, used at every step of
      that run (default: a fresh seed for every invocation)

  The task ensures the database is created and migrated before running.
  """

  use Mix.Task

  require Ash.Query

  @impl Mix.Task
  def run([config_path]) do
    setup_db()
    Mix.Task.run("app.start")

    config = read_config(config_path)
    experiment = PanicTda.create_experiment!(config)
    # the whole id, which bin/long-run records: the first eight characters of a
    # UUIDv7 are shared by every experiment created within about 65 seconds
    Mix.shell().info("Created experiment #{experiment.id}")

    try do
      {:ok, experiment} = PanicTda.Engine.perform_experiment(experiment.id)
      print_summary(experiment)
    rescue
      e -> Mix.raise("Experiment failed: #{Exception.message(e)}")
    end
  end

  def run(_args) do
    Mix.raise("Usage: mix experiment.run <config.json>")
  end

  defp setup_db do
    Mix.Task.run("ecto.create", ["--quiet"])
    Mix.Task.run("ecto.migrate", ["--quiet"])
  end

  @required_keys %{
    "networks" => :networks,
    "prompts" => :prompts,
    "embedding_models" => :embedding_models,
    "max_length" => :max_length
  }

  @optional_keys %{
    "num_runs" => {:num_runs, 1},
    "i2t_max_new_tokens" => {:i2t_max_new_tokens, nil},
    "i2t_instruction" => {:i2t_instruction, nil},
    "run_seeds" => {:run_seeds, nil}
  }

  defp read_config(path) do
    json = path |> File.read!() |> Jason.decode!()

    required =
      Map.new(@required_keys, fn {str_key, atom_key} ->
        {atom_key, Map.fetch!(json, str_key)}
      end)

    optional =
      Map.new(@optional_keys, fn {str_key, {atom_key, default}} ->
        {atom_key, Map.get(json, str_key, default)}
      end)

    Map.merge(required, optional)
  end

  defp print_summary(experiment) do
    counts = experiment_counts(experiment)

    Mix.shell().info("""

    Experiment #{short_id(experiment.id)} completed successfully.

      Runs:                 #{counts.runs}
      Embeddings:           #{counts.embeddings}
      Persistence diagrams: #{counts.persistence_diagrams}
      Clustering layers:    #{format_layers(counts.clustering_layers)}
    """)
  end

  defp format_layers(layers) when layers == %{}, do: "(none)"

  defp format_layers(layers) do
    layers
    |> Enum.sort_by(fn {model, _} -> model end)
    |> Enum.map_join(", ", fn {model, count} -> "#{model}=#{count}" end)
  end

  defp experiment_counts(experiment) do
    %{
      runs:
        PanicTda.Run
        |> Ash.Query.filter(experiment_id == ^experiment.id)
        |> Ash.count!(),
      embeddings:
        PanicTda.Embedding
        |> Ash.Query.filter(invocation.run.experiment_id == ^experiment.id)
        |> Ash.count!(),
      persistence_diagrams:
        PanicTda.PersistenceDiagram
        |> Ash.Query.filter(run.experiment_id == ^experiment.id)
        |> Ash.count!(),
      clustering_layers: clustering_layers(experiment)
    }
  end

  defp clustering_layers(experiment) do
    PanicTda.ClusteringResult
    |> Ash.Query.filter(embedding_model in ^experiment.embedding_models)
    |> Ash.read!()
    |> Enum.group_by(& &1.embedding_model)
    |> Map.new(fn {model, results} -> {model, length(results)} end)
  end

  defp short_id(id), do: String.slice(id, 0, 8)
end
