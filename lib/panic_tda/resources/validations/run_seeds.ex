defmodule PanicTda.Validations.RunSeeds do
  @moduledoc """
  An experiment's `run_seeds`, when given, hold one 32-bit seed per run number.
  """
  use Ash.Resource.Validation

  @max_seed 4_294_967_295

  @impl true
  def validate(changeset, _opts, _context) do
    seeds = Ash.Changeset.get_attribute(changeset, :run_seeds)
    num_runs = Ash.Changeset.get_attribute(changeset, :num_runs)

    cond do
      is_nil(seeds) ->
        :ok

      length(seeds) != num_runs ->
        {:error, field: :run_seeds, message: "must hold one seed per run (#{num_runs})"}

      Enum.any?(seeds, &(&1 < 0 or &1 > @max_seed)) ->
        {:error, field: :run_seeds, message: "must be between 0 and #{@max_seed}"}

      true ->
        :ok
    end
  end
end
