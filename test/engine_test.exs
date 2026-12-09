defmodule PanicTda.EngineTest do
  use ExUnit.Case

  require Ash.Query

  alias PanicTda.Engine
  alias PanicTda.Models.{GenAI, Embeddings, PythonInterpreter, Tda}

  setup do
    :ok = Ecto.Adapters.SQL.Sandbox.checkout(PanicTda.Repo)
    :ok
  end

  describe "Python interop" do
    setup do
      {:ok, interpreter} = PythonInterpreter.start_link()
      {:ok, env} = Snex.make_env(interpreter)

      on_exit(fn ->
        if Process.alive?(interpreter), do: GenServer.stop(interpreter)
      end)

      %{env: env}
    end

    test "DummyT2I generates images", %{env: env} do
      {:ok, image} = GenAI.invoke(env, "DummyT2I", "A test prompt")

      assert is_binary(image)
      assert byte_size(image) > 0
    end

    test "DummyI2T generates captions", %{env: env} do
      {:ok, image} = GenAI.invoke(env, "DummyT2I", "A test prompt")
      {:ok, caption} = GenAI.invoke(env, "DummyI2T", image)

      assert is_binary(caption)
      assert String.starts_with?(caption, "dummy caption:")
    end

    test "DummyText generates embeddings", %{env: env} do
      {:ok, [emb1, emb2]} = Embeddings.embed(env, "DummyText", ["hello", "world"])

      assert is_binary(emb1)
      assert is_binary(emb2)
      assert byte_size(emb1) == 256 * 4
      assert byte_size(emb2) == 256 * 4
    end

    # A diagram over 700 points takes several seconds, which is longer than
    # Snex waits by default. The cloud is a random walk under fresh noise at
    # every state, the shape a run's captions have.
    test "a run of 700 text states gets its persistence diagram", %{env: env} do
      key = Nx.Random.key(0)
      {steps, key} = Nx.Random.normal(key, shape: {700, 256}, type: :f32)
      {noise, _key} = Nx.Random.normal(key, shape: {700, 256}, type: :f32)
      cloud = steps |> Nx.cumulative_sum(axis: 0) |> Nx.add(noise)

      assert {:ok, %{dgms: [components, _loops, _voids]}} =
               Tda.compute_persistence_diagram(env, Nx.to_binary(cloud), 256)

      assert length(components) == 700
    end
  end

  describe "full pipeline" do
    test "runs cells in config order and finishes each before the next starts" do
      # Term order would put DummyT2I before DummyT2I2; the config lists them
      # the other way round. Each cell's embeddings must also land before the
      # next cell's first invocation, so a long run can be analysed cell by cell.
      experiment =
        PanicTda.create_experiment!(%{
          networks: [["DummyT2I2", "DummyI2T2"], ["DummyT2I", "DummyI2T"]],
          prompts: ["A beautiful sunset"],
          embedding_models: ["DummyText"],
          max_length: 2
        })

      {:ok, _} = Engine.perform_experiment(experiment.id)

      invocations_of = fn network ->
        PanicTda.Invocation
        |> Ash.Query.filter(run.experiment_id == ^experiment.id and run.network == ^network)
        |> Ash.read!()
      end

      first = invocations_of.(["DummyT2I2", "DummyI2T2"])
      second = invocations_of.(["DummyT2I", "DummyI2T"])
      second_started = second |> Enum.map(& &1.started_at) |> Enum.min(DateTime)

      assert first != [] and second != []

      assert Enum.all?(first, &(DateTime.compare(&1.completed_at, second_started) != :gt)),
             "the first-listed cell must finish before the second starts"

      first_embeddings =
        PanicTda.Embedding
        |> Ash.Query.filter(invocation.run.experiment_id == ^experiment.id)
        |> Ash.Query.filter(invocation.run.network == ^["DummyT2I2", "DummyI2T2"])
        |> Ash.read!()

      assert first_embeddings != []

      assert Enum.all?(
               first_embeddings,
               &(DateTime.compare(&1.completed_at, second_started) != :gt)
             ),
             "the first cell must be embedded before the second cell starts"
    end

    test "executes a simple T2I -> I2T trajectory" do
      experiment =
        PanicTda.create_experiment!(%{
          networks: [["DummyT2I", "DummyI2T"]],
          prompts: ["A beautiful sunset"],
          embedding_models: ["DummyText"],
          max_length: 4
        })

      {:ok, completed_experiment} = Engine.perform_experiment(experiment.id)

      assert completed_experiment.started_at != nil
      assert completed_experiment.completed_at != nil

      completed_experiment = Ash.load!(completed_experiment, runs: [:invocations])

      assert length(completed_experiment.runs) == 1

      run = hd(completed_experiment.runs)
      assert length(run.invocations) == 4

      [inv0, inv1, inv2, inv3] = run.invocations
      assert inv0.type == :image
      assert inv0.model == "DummyT2I"
      assert inv0.output_image != nil

      assert inv1.type == :text
      assert inv1.model == "DummyI2T"
      assert inv1.output_text != nil

      assert inv2.type == :image
      assert inv2.model == "DummyT2I"

      assert inv3.type == :text
      assert inv3.model == "DummyI2T"
    end

    test "records a seed on every text-to-image invocation and none on captions" do
      experiment =
        PanicTda.create_experiment!(%{
          networks: [["DummyT2I", "DummyI2T"]],
          prompts: ["A beautiful sunset", "A quiet harbour"],
          embedding_models: ["DummyText"],
          max_length: 4,
          num_runs: 2
        })

      {:ok, completed} = Engine.perform_experiment(experiment.id)
      completed = Ash.load!(completed, runs: [:invocations])
      invocations = Enum.flat_map(completed.runs, & &1.invocations)

      {images, texts} = Enum.split_with(invocations, &(&1.type == :image))

      assert images != []
      assert Enum.all?(images, &is_integer(&1.seed)), "every T2I step must record its seed"
      assert Enum.all?(texts, &is_nil(&1.seed)), "I2T steps have no seed"

      # Seeds are drawn per invocation, not once per run or per step, so a
      # batch of runs at the same step must not share one.
      seeds = Enum.map(images, & &1.seed)
      assert length(Enum.uniq(seeds)) == length(seeds)
    end

    test "run_seeds fix one seed per run number, at every step and for every prompt" do
      experiment =
        PanicTda.create_experiment!(%{
          networks: [["DummyT2I", "DummyI2T"]],
          prompts: ["A beautiful sunset", "A quiet harbour"],
          embedding_models: ["DummyText"],
          max_length: 6,
          num_runs: 2,
          run_seeds: [11, 4_294_967_295]
        })

      {:ok, completed} = Engine.perform_experiment(experiment.id)
      completed = Ash.load!(completed, runs: [:invocations])

      assert length(completed.runs) == 4

      for run <- completed.runs do
        assert run.seed == Enum.at(experiment.run_seeds, run.run_number)

        {images, texts} = Enum.split_with(run.invocations, &(&1.type == :image))
        assert length(images) == 3
        assert Enum.all?(images, &(&1.seed == run.seed)), "every T2I step uses the run's seed"
        assert Enum.all?(texts, &is_nil(&1.seed))
      end
    end

    test "applies i2t_instruction to the Python model registry" do
      {:ok, interpreter} = PythonInterpreter.start_link()
      {:ok, env} = Snex.make_env(interpreter)
      on_exit(fn -> if Process.alive?(interpreter), do: GenServer.stop(interpreter) end)

      instruction = fn ->
        {:ok, value} = Snex.pyeval(env, "return panic_models._i2t_instruction()", %{})
        value
      end

      config = %{
        networks: [["DummyT2I", "DummyI2T"]],
        prompts: ["A beautiful sunset"],
        embedding_models: ["DummyText"],
        max_length: 2
      }

      brief =
        PanicTda.create_experiment!(
          Map.put(config, :i2t_instruction, "Describe this image in one sentence.")
        )

      {:ok, _} = Engine.perform_experiment(brief.id, env: env)
      assert instruction.() == "Describe this image in one sentence."

      {:ok, _} = Engine.perform_experiment(PanicTda.create_experiment!(config).id, env: env)
      assert instruction.() == "Describe this image."
    end

    test "captioners decode greedily by default" do
      # decision-02: the text-to-image seed is the loop's only source of
      # randomness. Three captioners ship do_sample=True and would otherwise
      # add a second, unrecorded one, worth as much as the whole step.
      {:ok, interpreter} = PythonInterpreter.start_link()
      {:ok, env} = Snex.make_env(interpreter)
      on_exit(fn -> if Process.alive?(interpreter), do: GenServer.stop(interpreter) end)
      :ok = PanicTda.Models.PythonBridge.ensure_setup(env)

      assert {:ok, true} = Snex.pyeval(env, "return panic_models._I2T_FORCE_GREEDY", %{})

      assert {:ok, %{"do_sample" => false}} =
               Snex.pyeval(env, "return panic_models._i2t_decode_kwargs()", %{})
    end

    test "applies i2t_max_new_tokens to the Python model registry" do
      {:ok, interpreter} = PythonInterpreter.start_link()
      {:ok, env} = Snex.make_env(interpreter)
      on_exit(fn -> if Process.alive?(interpreter), do: GenServer.stop(interpreter) end)

      read_override = fn ->
        {:ok, value} = Snex.pyeval(env, "return panic_models._I2T_MAX_NEW_TOKENS_OVERRIDE", %{})
        value
      end

      capped =
        PanicTda.create_experiment!(%{
          networks: [["DummyT2I", "DummyI2T"]],
          prompts: ["A beautiful sunset"],
          embedding_models: ["DummyText"],
          max_length: 2,
          i2t_max_new_tokens: 512
        })

      {:ok, _} = Engine.perform_experiment(capped.id, env: env)
      assert read_override.() == 512

      uncapped =
        PanicTda.create_experiment!(%{
          networks: [["DummyT2I", "DummyI2T"]],
          prompts: ["A beautiful sunset"],
          embedding_models: ["DummyText"],
          max_length: 2
        })

      {:ok, _} = Engine.perform_experiment(uncapped.id, env: env)
      assert read_override.() == nil
    end

    test "creates embeddings for text invocations" do
      experiment =
        PanicTda.create_experiment!(%{
          networks: [["DummyT2I", "DummyI2T"]],
          prompts: ["Test prompt"],
          embedding_models: ["DummyText"],
          max_length: 4
        })

      {:ok, _} = Engine.perform_experiment(experiment.id)

      embeddings = PanicTda.list_embeddings!(query: [filter: [embedding_model: "DummyText"]])

      assert length(embeddings) == 2

      Enum.each(embeddings, fn emb ->
        assert %Nx.Tensor{} = emb.vector
        assert Nx.shape(emb.vector) == {256}
      end)
    end

    test "persistence diagrams are opt-in, computed after the pipeline via giotto-ph" do
      experiment =
        PanicTda.create_experiment!(%{
          networks: [["DummyT2I", "DummyI2T"]],
          prompts: ["Test prompt"],
          embedding_models: ["DummyText"],
          max_length: 4
        })

      {:ok, _} = Engine.perform_experiment(experiment.id)
      assert PanicTda.list_persistence_diagrams!() == []

      :ok = Engine.compute_persistence_diagrams(experiment.id)
      :ok = Engine.compute_persistence_diagrams(experiment.id)

      pds = PanicTda.list_persistence_diagrams!()

      assert length(pds) == 1
      pd = hd(pds)

      assert pd.embedding_model == "DummyText"
      assert pd.diagram_data != nil
      assert is_map(pd.diagram_data)
      assert Map.has_key?(pd.diagram_data, :dgms)
      assert Map.has_key?(pd.diagram_data, :entropy)
      assert is_list(pd.diagram_data.dgms)
      assert length(pd.diagram_data.dgms) == 3
    end

    test "handles multiple embedding models" do
      experiment =
        PanicTda.create_experiment!(%{
          networks: [["DummyT2I", "DummyI2T"]],
          prompts: ["Test"],
          embedding_models: ["DummyText", "DummyText2"],
          max_length: 4
        })

      {:ok, _} = Engine.perform_experiment(experiment.id)

      first =
        PanicTda.list_embeddings!(query: [filter: [embedding_model: "DummyText"]])

      second =
        PanicTda.list_embeddings!(query: [filter: [embedding_model: "DummyText2"]])

      assert length(first) == 2
      assert length(second) == 2
    end

    test "handles multiple runs and prompts" do
      experiment =
        PanicTda.create_experiment!(%{
          networks: [["DummyT2I", "DummyI2T"]],
          num_runs: 2,
          prompts: ["Prompt A", "Prompt B"],
          embedding_models: ["DummyText"],
          max_length: 2
        })

      {:ok, completed} = Engine.perform_experiment(experiment.id)
      completed = Ash.load!(completed, :runs)

      assert length(completed.runs) == 4
    end

    test "global clustering across all embeddings of a model" do
      experiment =
        PanicTda.create_experiment!(%{
          networks: [["DummyT2I", "DummyI2T"]],
          num_runs: 3,
          prompts: ["Alpha", "Beta", "Gamma"],
          embedding_models: ["DummyText"],
          max_length: 6
        })

      {:ok, _} = Engine.perform_experiment(experiment.id)

      assert PanicTda.list_clustering_results!() == []

      {:ok, interpreter} = PythonInterpreter.start_link()
      {:ok, env} = Snex.make_env(interpreter)

      try do
        :ok = PanicTda.Engine.ClusteringStage.recompute(env, ["DummyText"])
      after
        GenServer.stop(interpreter)
      end

      clustering_results = PanicTda.list_clustering_results!()
      assert length(clustering_results) >= 1

      Enum.each(clustering_results, fn cr ->
        assert cr.embedding_model == "DummyText"
        assert cr.algorithm == "evoc"
        assert is_map(cr.parameters)
        assert cr.parameters["metric"] == "euclidean_on_normalised"
        assert is_integer(cr.layer) and cr.layer >= 0
        assert cr.started_at != nil
        assert cr.completed_at != nil
      end)

      layer_indices = clustering_results |> Enum.map(& &1.layer) |> Enum.sort()
      assert layer_indices == Enum.to_list(0..(length(clustering_results) - 1))

      all_embeddings =
        PanicTda.list_embeddings!(query: [filter: [embedding_model: "DummyText"]])

      embedding_clusters = PanicTda.list_embedding_clusters!()
      assert length(embedding_clusters) == length(all_embeddings) * length(clustering_results)

      Enum.each(clustering_results, fn cr ->
        per_layer = Enum.filter(embedding_clusters, &(&1.clustering_result_id == cr.id))
        assert length(per_layer) == length(all_embeddings)
      end)
    end
  end
end
