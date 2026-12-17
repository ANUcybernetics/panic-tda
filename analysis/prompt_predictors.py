#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "polars>=1.0",
#   "numpy>=2.0",
#   "scipy>=1.13",
#   "matplotlib>=3.9",
# ]
# ///
"""What predicts how far a prompt's runs spread and where they sit (TASK-114, CPU)

The many-prompt dataset (TASK-115) is 133 prompts by 3 runs of 150 text states
on Flux2Klein + Gemma4 and Flux2Klein + Moondream3. This script and the plan in
backlog/docs/prompt-predictors.md were written before that dataset existed, and
everything below is fixed there.

Outcomes, per prompt and network, over text states 130 to 149:

- spread: the prompt's twin distance, the mean over its pairs of runs;
- position: the prompt's mean distance to the other prompts' runs.

Memory is reported from the two and is not modelled, because a prompt near the
middle of the set scores lower whatever its runs do.

Predictors, each put on a standard scale within a network:

- concreteness: either the mean rating of the prompt's content words
  (Brysbaert, Warriner & Kuperman 2014), as stored with the prompt set, or the
  mean of three raters' ratings of the prompt as a whole. `prompt_ratings.py`
  holds the ratings and the rule that chooses between them;
- atypicality: the distance from the prompt's first caption to where the
  network's panel runs end, as measured for the prompt set from one caption at
  a seed of its own (`prompt_set.py`), so it shares no run with the outcome;
- words: the logarithm of the prompt's length in words.

The model is a least-squares fit of the outcome, standardised within network,
on the three predictors, over both networks' rows together. Its uncertainty
comes from resampling prompts, both networks' rows of a prompt together, and
its p values from shuffling the outcome between prompts. The hypothesis under
test is that atypicality predicts spread better than concreteness does: the
difference of the two coefficients' sizes, with its interval.

Held out: five folds of prompts, repeated, each fit on four fifths of the
prompts and scored on the rest as the share of the within-network variance it
predicts. Beside it, the share that is noise in a mean over three runs' pairs
(from the follow-up's pairs, `prompt_pilot.json`), which bounds what any
property of the prompt can predict.

Checks on the fit, each a refit of the model: atypicality from the dataset's
own first captions; with the measure of concreteness the rule left out;
without one-word prompts; without the panel's 20 prompts; with the prompts the
audit flags kept; and on ranks. Looked at and not tested: a slope for each network, twin distance at
the first caption as an outcome and as a fourth predictor, and the outcomes by
PartiPrompts category.

A prompt with an empty or looping caption in any run is left out on both
networks, read from the export's audit (`panel_audit.py`).

    ./analysis/prompt_predictors.py <dataset export> --audit <its audit>.json
    ./analysis/prompt_predictors.py 01a09e21_parquet --out /tmp/dry.json

The second form is a dry run on the panel's 20 prompts and two runs. It reads
the panel's export for where runs end, analysis/prompt_set/chosen.json for the
predictors and analysis/prompt_pilot.json for the noise.

Results -> analysis/prompt_predictors.json, summary to stdout.
"""

import argparse
import itertools
import json
import pathlib
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import drift_memory as panel
import prompt_pilot as pilot

HERE = pathlib.Path(__file__).parent
OUT = pathlib.Path(__file__).with_suffix(".json")
CHOSEN = HERE / "prompt_set" / "chosen.json"
PILOT = HERE / "prompt_pilot.json"
RATINGS = HERE / "prompt_ratings.json"
PANEL = HERE.parent / "01a09e21_parquet"

NETWORKS = (("Flux2Klein", "Gemma4"), ("Flux2Klein", "Moondream3"))
WINDOW = pilot.WINDOW
PREDICTORS = ("concreteness", "atypicality", "words")
OUTCOMES = ("spread", "position")
RESAMPLES = 2000
SHUFFLES = 5000
FOLDS = 5
REPEATS = 50
SEED = 0
MODELS = {
    "words": ("words",),
    "concreteness": ("concreteness",),
    "atypicality": ("atypicality",),
    "concreteness and atypicality": ("concreteness", "atypicality"),
    "all three": PREDICTORS,
}


def key(network: tuple[str, str]) -> str:
    return json.dumps(list(network), separators=(",", ":"))


def measured(x: np.ndarray) -> dict[str, np.ndarray]:
    """Per prompt: the outcomes at the end and at the first caption."""
    upper = np.triu_indices(x.shape[1], 1)
    first = x[:, :, 0]
    centre = first.mean(axis=1)
    apart = 1.0 - centre @ centre.T
    return {
        "spread": pilot.pair_distances(x)[:, upper[0], upper[1]].mean(axis=1),
        "position": pilot.to_others(x),
        "spread at the first caption": (
            1.0 - np.einsum("prd,psd->prs", first, first)[:, upper[0], upper[1]]
        ).mean(axis=1),
        "position at the first caption": apart[~np.eye(len(apart), dtype=bool)]
        .reshape(len(apart), -1)
        .mean(axis=1),
        "jitter": panel.step_noise(x, 0, x.shape[2]),
    }


def own_atypicality(
    x: np.ndarray, ends: np.ndarray, prompts: list[str], panel_prompts: list[str]
) -> np.ndarray:
    """Per prompt: its own first captions' distance to where the panel's runs end.

    `ends` is the panel's (prompt, dimension) mean over the late window. A panel
    prompt is measured against where the other 19 end.
    """
    first = x[:, :, 0].mean(axis=1)
    distance = 1.0 - first @ ends.mean(axis=0)
    for i, prompt in enumerate(prompts):
        if prompt in panel_prompts:
            j = panel_prompts.index(prompt)
            others = (ends.sum(axis=0) - ends[j]) / (len(ends) - 1)
            distance[i] = 1.0 - first[i] @ others
    return distance


def standard(v: np.ndarray, ranked: bool = False) -> np.ndarray:
    """(network, prompt) values on a standard scale within each network."""
    v = stats.rankdata(v, axis=1) if ranked else v
    return (v - v.mean(axis=1, keepdims=True)) / v.std(axis=1, ddof=1, keepdims=True)


def coefficients(columns: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least squares of y, (network, prompt), on columns, (predictor, network, prompt)."""
    design = np.column_stack([np.ones(y.size), *(c.ravel() for c in columns)])
    return np.linalg.lstsq(design, y.ravel(), rcond=None)[0][1:]


def fitted(columns: np.ndarray, y: np.ndarray, names: tuple[str, ...]) -> dict:
    """The model's coefficients with intervals, p values and the tested contrast."""
    rng = np.random.default_rng(SEED)
    prompts = y.shape[1]
    point = coefficients(columns, y)
    boots = np.array(
        [
            coefficients(columns[:, :, draw], y[:, draw])
            for draw in rng.integers(0, prompts, (RESAMPLES, prompts))
        ]
    )
    shuffled = np.array(
        [coefficients(columns, y[:, rng.permutation(prompts)]) for _ in range(SHUFFLES)]
    )
    out = {
        name: {
            "coefficient": float(point[i]),
            "interval_95": [float(v) for v in np.quantile(boots[:, i], [0.025, 0.975])],
            "p_from_shuffles": float(
                (1 + (np.abs(shuffled[:, i]) >= abs(point[i])).sum()) / (1 + SHUFFLES)
            ),
        }
        for i, name in enumerate(names)
    }
    if {"atypicality", "concreteness"} <= set(names):
        a, c = names.index("atypicality"), names.index("concreteness")
        gap = np.abs(boots[:, a]) - np.abs(boots[:, c])
        out["size of atypicality's coefficient less concreteness's"] = {
            "difference": float(abs(point[a]) - abs(point[c])),
            "interval_95": [float(v) for v in np.quantile(gap, [0.025, 0.975])],
        }
    return out


def held_out(columns: np.ndarray, y: np.ndarray) -> dict:
    """Share of the within-network variance predicted for prompts left out."""
    rng = np.random.default_rng(SEED)
    networks, prompts = y.shape
    scores = np.zeros((REPEATS, networks))
    for repeat in range(REPEATS):
        fold = rng.permutation(prompts) % FOLDS
        error = np.zeros(networks)
        baseline = np.zeros(networks)
        for f in range(FOLDS):
            train, test = fold != f, fold == f
            mean = y[:, train].mean(axis=1, keepdims=True)
            sd = y[:, train].std(axis=1, ddof=1, keepdims=True)
            scaled = (y - mean) / sd
            design = np.column_stack(
                [
                    np.ones(networks * train.sum()),
                    *(c[:, train].ravel() for c in columns),
                ]
            )
            beta = np.linalg.lstsq(design, scaled[:, train].ravel(), rcond=None)[0]
            predicted = beta[0] + np.einsum("knp,k->np", columns[:, :, test], beta[1:])
            error += ((scaled[:, test] - predicted) ** 2).sum(axis=1)
            baseline += (scaled[:, test] ** 2).sum(axis=1)
        scores[repeat] = 1.0 - error / baseline
    by_network = scores.mean(axis=0)
    return {
        "by_network": [float(v) for v in by_network],
        "mean_of_the_networks": float(by_network.mean()),
        "range_over_repeats_of_the_mean": [
            float(scores.mean(axis=1).min()),
            float(scores.mean(axis=1).max()),
        ],
    }


def noise_share(spread: np.ndarray, runs: int, names: list[str]) -> dict:
    """How much of the spread's variance between prompts is noise in a mean of pairs."""
    stored = json.loads(PILOT.read_text())["pair_noise"]["by_network"]
    out = {}
    for name, values in zip(names, spread, strict=True):
        z1, z2 = stored[name]["z1"], stored[name]["z2"]
        noise = pilot.mean_variance(runs, z1, z2)
        observed = float(values.var(ddof=1))
        out[panel.short(name)] = {
            "variance_between_prompts": observed,
            "noise_variance_of_a_prompt's_mean": float(noise),
            "share_that_is_noise": float(noise / observed),
        }
    return out


def outcomes(
    cells: dict[str, np.ndarray], names: list[str]
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """(network, prompt) outcomes, and each network's jitter."""
    per_network = [measured(cells[n][:, :, : WINDOW[1]]) for n in names]
    outcome = {
        k: np.stack([m[k] for m in per_network])
        for k in per_network[0]
        if k != "jitter"
    }
    return outcome, np.array([m["jitter"].mean() for m in per_network])[:, None]


def flagged_prompts(audit: pathlib.Path | None) -> set[str]:
    """Prompts with a run the audit flags as holding an empty or looping caption."""
    if audit is None:
        return set()
    captions = json.loads(audit.read_text())["captions"]
    assert captions["empty_placeholder"] == 0, "the audit does not say which are empty"
    return {r["prompt"] for r in captions["looping"]["by_run"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("export", type=pathlib.Path)
    parser.add_argument("--audit", type=pathlib.Path)
    parser.add_argument("--panel", type=pathlib.Path, default=PANEL)
    parser.add_argument("--out", type=pathlib.Path, default=OUT)
    args = parser.parse_args()
    assert args.audit or args.out != OUT, "the dataset is read with its audit"

    names = [key(n) for n in NETWORKS]
    all_cells, all_prompts, _ = panel.load_cells(args.export)
    flagged = flagged_prompts(args.audit)
    assert flagged <= set(all_prompts), sorted(flagged - set(all_prompts))
    kept = np.array([p not in flagged for p in all_prompts])
    cells = {n: all_cells[n][kept] for n in names}
    prompts = [p for p in all_prompts if p not in flagged]
    panel_cells, panel_prompts, _ = panel.load_cells(args.panel)
    rows = {r["prompt"]: r for r in json.loads(CHOSEN.read_text())}
    assert set(all_prompts) <= set(rows), sorted(set(all_prompts) - set(rows))[:5]
    runs = cells[names[0]].shape[1]

    outcome, jitter = outcomes(cells, names)
    memory = (outcome["position"] - outcome["spread"]) / (outcome["position"] - jitter)

    rated = json.loads(RATINGS.read_text())
    assert "rule" in rated, "the person's ratings are not in: run prompt_ratings.py"
    chosen = rated["rule"]["concreteness_in_the_fit"]
    other = ({"raters_mean", "word_norms"} - {chosen}).pop()
    measures = {r["prompt"]: r for r in rated["by_prompt"]}
    both = np.ones((len(names), 1))

    def predictors(of: list[str]) -> dict[str, np.ndarray]:
        return {
            "concreteness": np.array([measures[p][chosen] for p in of]) * both,
            "atypicality": np.stack(
                [
                    [rows[p][f"distance to where runs end, {g}+{c}"] for p in of]
                    for g, c in NETWORKS
                ]
            ),
            "words": np.log([rows[p]["words"] for p in of]) * both,
        }

    raw = predictors(prompts)
    concreteness, stored = raw["concreteness"][0], raw["atypicality"]
    left_out = np.array([measures[p][other] for p in prompts])
    words = np.array([rows[p]["words"] for p in prompts])
    own = np.stack(
        [
            own_atypicality(
                cells[n],
                panel_cells[n][:, :, WINDOW[0] : WINDOW[1]].mean(axis=(1, 2)),
                prompts,
                panel_prompts,
            )
            for n in names
        ]
    )

    def columns(
        wanted: tuple[str, ...], keep: np.ndarray, ranked: bool = False, **swap
    ) -> np.ndarray:
        source = {**raw, **swap}
        return np.stack([standard(source[k][:, keep], ranked) for k in wanted])

    everything = np.ones(len(prompts), dtype=bool)
    subsets = {
        "without one-word prompts": words > 1,
        "without the panel's prompts": np.array(
            [rows[p]["source"] != "panel" for p in prompts]
        ),
    }

    result: dict = {
        "export": str(args.export),
        "prompts": len(prompts),
        "prompts_the_audit_leaves_out": sorted(flagged),
        "runs_per_prompt": runs,
        "networks": [panel.short(n) for n in names],
        "concreteness_from": chosen,
        "text_states": list(WINDOW),
        "resamples": RESAMPLES,
        "shuffles": SHUFFLES,
        "folds": FOLDS,
        "fold_repeats": REPEATS,
        "between_predictors_spearman": {
            f"{a} with {b}, {panel.short(n)}": float(
                stats.spearmanr(raw[a][i], raw[b][i]).statistic
            )
            for a, b in itertools.combinations(PREDICTORS, 2)
            for i, n in enumerate(names)
        },
        "atypicality_stored_with_own_first_captions_spearman": {
            panel.short(n): float(stats.spearmanr(stored[i], own[i]).statistic)
            for i, n in enumerate(names)
        },
        "between_networks": {
            k: {
                "pearson": float(stats.pearsonr(v[0], v[1]).statistic),
                "spearman": float(stats.spearmanr(v[0], v[1]).statistic),
            }
            for k, v in {**outcome, "memory": memory}.items()
        },
        "noise_in_spread": noise_share(outcome["spread"], runs, names),
        "memory_by_network_median": [float(v) for v in np.median(memory, axis=1)],
        "outcomes": {},
    }

    with_flagged = outcomes(all_cells, names)[0] if flagged else {}
    for name in OUTCOMES:
        y = outcome[name]
        scaled = standard(y)
        with_first = (*PREDICTORS, f"{name} at the first caption")
        first = {
            f"{name} at the first caption": outcome[f"{name} at the first caption"]
        }
        signs = np.array([1.0, -1.0])[:, None]
        result["outcomes"][name] = {
            "model": fitted(columns(PREDICTORS, everything), scaled, PREDICTORS),
            "held_out": {
                label: held_out(columns(wanted, everything), y)
                for label, wanted in MODELS.items()
            },
            "one_predictor_at_a_time_spearman": {
                k: [
                    float(stats.spearmanr(raw[k][i], y[i]).statistic)
                    for i in range(len(names))
                ]
                for k in PREDICTORS
            },
            "checks": {
                "atypicality from the dataset's own first captions": fitted(
                    columns(PREDICTORS, everything, atypicality=own), scaled, PREDICTORS
                ),
                **{
                    label: fitted(
                        columns(PREDICTORS, keep), standard(y[:, keep]), PREDICTORS
                    )
                    for label, keep in subsets.items()
                    if keep.sum() > len(PREDICTORS) + 1
                },
                f"concreteness from the {other.replace('_', ' ')}": fitted(
                    columns(PREDICTORS, everything, concreteness=left_out * both),
                    scaled,
                    PREDICTORS,
                ),
                **(
                    {
                        "with the prompts the audit flags kept": fitted(
                            np.stack(
                                [
                                    standard(predictors(all_prompts)[k])
                                    for k in PREDICTORS
                                ]
                            ),
                            standard(with_flagged[name]),
                            PREDICTORS,
                        )
                    }
                    if flagged
                    else {}
                ),
                "on ranks": fitted(
                    columns(PREDICTORS, everything, ranked=True),
                    standard(y, ranked=True),
                    PREDICTORS,
                ),
            },
            "looked_at": {
                "a slope for each network": {
                    panel.short(n): dict(
                        zip(
                            PREDICTORS,
                            (
                                float(v)
                                for v in coefficients(
                                    columns(PREDICTORS, everything)[:, i : i + 1],
                                    scaled[i : i + 1],
                                )
                            ),
                            strict=True,
                        )
                    )
                    for i, n in enumerate(names)
                },
                "the difference of the networks' slopes": fitted(
                    columns(PREDICTORS, everything) * signs,
                    scaled,
                    PREDICTORS,
                ),
                "with the first caption's value as a predictor": fitted(
                    columns(with_first, everything, **first), scaled, with_first
                ),
                "the first caption's value as the outcome": fitted(
                    columns(PREDICTORS, everything),
                    standard(first[f"{name} at the first caption"]),
                    PREDICTORS,
                ),
                "by_category": {
                    category: {
                        "prompts": int(members.sum()),
                        "mean_on_the_standard_scale": float(scaled[:, members].mean()),
                    }
                    for category in sorted({rows[p]["category"] for p in prompts})
                    for members in [
                        np.array([rows[p]["category"] == category for p in prompts])
                    ]
                },
            },
        }

    result["by_prompt"] = [
        {
            "prompt": p,
            "category": rows[p]["category"],
            "concreteness": float(concreteness[i]),
            f"concreteness, {other.replace('_', ' ')}": float(left_out[i]),
            "words": int(words[i]),
            **{
                panel.short(n): {
                    "atypicality": float(stored[j, i]),
                    "atypicality from its own first captions": float(own[j, i]),
                    "memory": float(memory[j, i]),
                    **{k: float(v[j, i]) for k, v in outcome.items()},
                }
                for j, n in enumerate(names)
            },
        }
        for i, p in enumerate(prompts)
    ]
    args.out.write_text(json.dumps(result, indent=1) + "\n")

    print(f"{len(prompts)} prompts by {runs} runs on {', '.join(result['networks'])}")
    for name in OUTCOMES:
        block = result["outcomes"][name]
        print(f"\n{name}")
        for k, v in block["model"].items():
            centre = v.get("coefficient", v.get("difference"))
            p = f"   p = {v['p_from_shuffles']:.3f}" if "p_from_shuffles" in v else ""
            print(
                f"  {k:54} {centre:+.2f} ({v['interval_95'][0]:+.2f} to {v['interval_95'][1]:+.2f}){p}"
            )
        for label, score in block["held_out"].items():
            print(f"  held out, {label:44} {score['mean_of_the_networks']:+.3f}")
    for network, v in result["noise_in_spread"].items():
        print(f"\nnoise in spread, {network}: {v['share_that_is_noise']:.2f}")


if __name__ == "__main__":
    main()
