defmodule ResourceValidationTest do
  use ExUnit.Case

  setup do
    :ok = Ecto.Adapters.SQL.Sandbox.checkout(PanicTda.Repo)
    :ok
  end

  defp create_experiment(overrides \\ %{}) do
    defaults = %{
      networks: [["DummyT2I", "DummyI2T"]],
      prompts: ["test prompt"],
      embedding_models: ["DummyText"],
      max_length: 4
    }

    PanicTda.create_experiment!(Map.merge(defaults, overrides))
  end

  defp create_run(experiment, overrides \\ %{}) do
    defaults = %{
      network: ["DummyT2I", "DummyI2T"],
      run_number: 0,
      max_length: 4,
      initial_prompt: "test prompt",
      experiment_id: experiment.id
    }

    PanicTda.create_run!(Map.merge(defaults, overrides))
  end

  describe "experiment validations" do
    test "rejects empty networks array" do
      assert_raise Ash.Error.Invalid, fn ->
        create_experiment(%{networks: []})
      end
    end

    test "rejects empty prompts array" do
      assert_raise Ash.Error.Invalid, fn ->
        create_experiment(%{prompts: []})
      end
    end

    test "rejects empty embedding_models array" do
      assert_raise Ash.Error.Invalid, fn ->
        create_experiment(%{embedding_models: []})
      end
    end

    test "rejects max_length of 0" do
      assert_raise Ash.Error.Invalid, fn ->
        create_experiment(%{max_length: 0})
      end
    end

    test "rejects negative max_length" do
      assert_raise Ash.Error.Invalid, fn ->
        create_experiment(%{max_length: -1})
      end
    end

    test "accepts max_length of 1" do
      experiment = create_experiment(%{max_length: 1})
      assert experiment.max_length == 1
    end

    test "rejects num_runs of 0" do
      assert_raise Ash.Error.Invalid, fn ->
        create_experiment(%{num_runs: 0})
      end
    end

    test "rejects negative num_runs" do
      assert_raise Ash.Error.Invalid, fn ->
        create_experiment(%{num_runs: -1})
      end
    end

    test "rejects i2t_max_new_tokens of 0" do
      assert_raise Ash.Error.Invalid, fn ->
        create_experiment(%{i2t_max_new_tokens: 0})
      end
    end

    test "accepts nil i2t_max_new_tokens" do
      assert create_experiment().i2t_max_new_tokens == nil
    end

    test "accepts positive i2t_max_new_tokens" do
      assert create_experiment(%{i2t_max_new_tokens: 512}).i2t_max_new_tokens == 512
    end

    test "accepts run_seeds holding one seed per run" do
      assert create_experiment(%{num_runs: 2, run_seeds: [0, 4_294_967_295]}).run_seeds ==
               [0, 4_294_967_295]
    end

    test "rejects run_seeds of another length than num_runs" do
      assert_raise Ash.Error.Invalid, fn ->
        create_experiment(%{num_runs: 2, run_seeds: [1]})
      end
    end

    test "rejects a run seed outside 32 bits" do
      assert_raise Ash.Error.Invalid, fn ->
        create_experiment(%{run_seeds: [4_294_967_296]})
      end

      assert_raise Ash.Error.Invalid, fn ->
        create_experiment(%{run_seeds: [-1]})
      end
    end

    test "accepts num_runs of 1" do
      experiment = create_experiment(%{num_runs: 1})
      assert experiment.num_runs == 1
    end

    test "defaults num_runs to 1" do
      experiment = create_experiment()
      assert experiment.num_runs == 1
    end
  end

  describe "run validations" do
    test "rejects empty network array" do
      experiment = create_experiment()

      assert_raise Ash.Error.Invalid, fn ->
        create_run(experiment, %{network: []})
      end
    end

    test "rejects empty initial_prompt" do
      experiment = create_experiment()

      assert_raise Ash.Error.Invalid, fn ->
        create_run(experiment, %{initial_prompt: ""})
      end
    end

    test "rejects negative run_number" do
      experiment = create_experiment()

      assert_raise Ash.Error.Invalid, fn ->
        create_run(experiment, %{run_number: -1})
      end
    end

    test "accepts run_number of 0" do
      experiment = create_experiment()
      run = create_run(experiment, %{run_number: 0})
      assert run.run_number == 0
    end

    test "rejects duplicate run within experiment" do
      experiment = create_experiment()
      _run1 = create_run(experiment)

      assert_raise Ash.Error.Invalid, fn ->
        create_run(experiment)
      end
    end
  end

  describe "invocation validations" do
    test "rejects negative sequence_number" do
      experiment = create_experiment()
      run = create_run(experiment)
      now = DateTime.utc_now()

      assert_raise Ash.Error.Invalid, fn ->
        PanicTda.create_invocation!(%{
          model: "DummyT2I",
          type: :image,
          sequence_number: -1,
          output_image: <<0, 1, 2, 3>>,
          started_at: now,
          completed_at: now,
          run_id: run.id
        })
      end
    end

    test "rejects duplicate sequence_number within run" do
      experiment = create_experiment()
      run = create_run(experiment)
      now = DateTime.utc_now()

      PanicTda.create_invocation!(%{
        model: "DummyT2I",
        type: :image,
        sequence_number: 0,
        output_image: <<0, 1, 2, 3>>,
        started_at: now,
        completed_at: now,
        run_id: run.id
      })

      assert_raise Ash.Error.Invalid, fn ->
        PanicTda.create_invocation!(%{
          model: "DummyT2I",
          type: :image,
          sequence_number: 0,
          output_image: <<4, 5, 6, 7>>,
          started_at: now,
          completed_at: now,
          run_id: run.id
        })
      end
    end

    test "rejects text invocation with output_image set" do
      experiment = create_experiment()
      run = create_run(experiment)
      now = DateTime.utc_now()

      assert_raise Ash.Error.Invalid, fn ->
        PanicTda.create_invocation!(%{
          model: "DummyI2T",
          type: :text,
          sequence_number: 0,
          output_text: "hello",
          output_image: <<0, 1, 2, 3>>,
          started_at: now,
          completed_at: now,
          run_id: run.id
        })
      end
    end

    test "rejects image invocation with output_text set" do
      experiment = create_experiment()
      run = create_run(experiment)
      now = DateTime.utc_now()

      assert_raise Ash.Error.Invalid, fn ->
        PanicTda.create_invocation!(%{
          model: "DummyT2I",
          type: :image,
          sequence_number: 0,
          output_text: "hello",
          output_image: <<0, 1, 2, 3>>,
          started_at: now,
          completed_at: now,
          run_id: run.id
        })
      end
    end

    test "rejects text invocation with nil output_text" do
      experiment = create_experiment()
      run = create_run(experiment)
      now = DateTime.utc_now()

      assert_raise Ash.Error.Invalid, fn ->
        PanicTda.create_invocation!(%{
          model: "DummyI2T",
          type: :text,
          sequence_number: 0,
          started_at: now,
          completed_at: now,
          run_id: run.id
        })
      end
    end

    test "rejects image invocation with nil output_image" do
      experiment = create_experiment()
      run = create_run(experiment)
      now = DateTime.utc_now()

      assert_raise Ash.Error.Invalid, fn ->
        PanicTda.create_invocation!(%{
          model: "DummyT2I",
          type: :image,
          sequence_number: 0,
          started_at: now,
          completed_at: now,
          run_id: run.id
        })
      end
    end
  end

  describe "timestamp ordering" do
    test "rejects invocation where completed_at is before started_at" do
      experiment = create_experiment()
      run = create_run(experiment)
      started = ~U[2024-01-01 12:00:00.000000Z]
      completed = ~U[2024-01-01 11:00:00.000000Z]

      assert_raise Ash.Error.Invalid, fn ->
        PanicTda.create_invocation!(%{
          model: "DummyT2I",
          type: :image,
          sequence_number: 0,
          output_image: <<0, 1, 2, 3>>,
          started_at: started,
          completed_at: completed,
          run_id: run.id
        })
      end
    end

    test "accepts invocation where completed_at equals started_at" do
      experiment = create_experiment()
      run = create_run(experiment)
      now = ~U[2024-01-01 12:00:00.000000Z]

      inv =
        PanicTda.create_invocation!(%{
          model: "DummyT2I",
          type: :image,
          sequence_number: 0,
          output_image: <<0, 1, 2, 3>>,
          started_at: now,
          completed_at: now,
          run_id: run.id
        })

      assert inv.started_at == now
      assert inv.completed_at == now
    end

    test "rejects embedding where completed_at is before started_at" do
      experiment = create_experiment()
      run = create_run(experiment)
      now = DateTime.utc_now()

      inv =
        PanicTda.create_invocation!(%{
          model: "DummyT2I",
          type: :image,
          sequence_number: 0,
          output_image: <<0, 1, 2, 3>>,
          started_at: now,
          completed_at: now,
          run_id: run.id
        })

      vector = [0.1, 0.2, 0.3, 0.4] |> Nx.tensor(type: :f32) |> Nx.to_binary()

      assert_raise Ash.Error.Invalid, fn ->
        PanicTda.create_embedding!(%{
          embedding_model: "DummyText",
          vector: vector,
          started_at: ~U[2024-01-01 12:00:00.000000Z],
          completed_at: ~U[2024-01-01 11:00:00.000000Z],
          invocation_id: inv.id
        })
      end
    end

    test "rejects persistence diagram where completed_at is before started_at" do
      experiment = create_experiment()
      run = create_run(experiment)

      assert_raise Ash.Error.Invalid, fn ->
        PanicTda.create_persistence_diagram!(%{
          embedding_model: "DummyText",
          diagram_data: %{dgms: [], entropy: []},
          started_at: ~U[2024-01-01 12:00:00.000000Z],
          completed_at: ~U[2024-01-01 11:00:00.000000Z],
          run_id: run.id
        })
      end
    end

    test "rejects clustering result where completed_at is before started_at" do
      experiment = create_experiment()

      assert_raise Ash.Error.Invalid, fn ->
        PanicTda.create_clustering_result!(%{
          embedding_model: "DummyText",
          algorithm: "hdbscan",
          started_at: ~U[2024-01-01 12:00:00.000000Z],
          completed_at: ~U[2024-01-01 11:00:00.000000Z],
          experiment_id: experiment.id
        })
      end
    end
  end
end
