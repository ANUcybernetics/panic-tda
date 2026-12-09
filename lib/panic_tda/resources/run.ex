defmodule PanicTda.Run do
  use Ash.Resource,
    domain: PanicTda,
    data_layer: AshSqlite.DataLayer

  sqlite do
    table("runs")
    repo(PanicTda.Repo)

    # Expression indexes for the CAST predicates ash_sql emits on uuid columns
    # (backlog/docs/ash-sql-cast-issue.md); drop them with TASK-99.
    custom_indexes do
      index(["CAST(id AS TEXT)"], name: "runs_id_text_index")
      index(["CAST(experiment_id AS TEXT)"], name: "runs_experiment_id_text_index")
    end
  end

  attributes do
    uuid_v7_primary_key(:id)

    attribute :network, {:array, :string} do
      allow_nil?(false)
      public?(true)
      constraints(min_length: 1)
    end

    attribute :run_number, :integer do
      allow_nil?(false)
      public?(true)
    end

    attribute :max_length, :integer do
      allow_nil?(false)
      public?(true)
    end

    attribute :initial_prompt, :string do
      allow_nil?(false)
      public?(true)
      constraints(min_length: 1)
    end

    # The run's fixed text-to-image seed, from its experiment's `run_seeds`;
    # nil when every invocation draws its own.
    attribute :seed, :integer do
      public?(true)
    end

    create_timestamp(:inserted_at)
    update_timestamp(:updated_at)
  end

  relationships do
    belongs_to :experiment, PanicTda.Experiment do
      allow_nil?(false)
      attribute_type(:uuid_v7)
    end

    has_many :invocations, PanicTda.Invocation do
      destination_attribute(:run_id)
      sort(sequence_number: :asc)
    end

    has_many :persistence_diagrams, PanicTda.PersistenceDiagram do
      destination_attribute(:run_id)
    end
  end

  identities do
    identity(:unique_experiment_run, [:experiment_id, :network, :initial_prompt, :run_number])
  end

  actions do
    defaults([:read, :destroy])

    create :create do
      accept([:network, :run_number, :max_length, :initial_prompt, :seed, :experiment_id])
    end

    update :update do
      accept([:network, :run_number, :max_length, :initial_prompt])
    end
  end

  validations do
    validate compare(:max_length, greater_than: 0) do
      message("must be greater than 0")
    end

    validate compare(:run_number, greater_than_or_equal_to: 0)
  end
end
