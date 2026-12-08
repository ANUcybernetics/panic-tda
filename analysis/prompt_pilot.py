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
"""How many runs per prompt, and which predictors: the pilot for TASK-114 and TASK-115

TASK-114 asks what property of a prompt predicts how far its runs spread by
150 text states, and TASK-115 generates the data: 400 runs per network, split
over prompts. This reads the panel (01a09e21: 20 prompts, 2 runs, 16 networks)
and the long follow-up (01a10613: 5 of those prompts, 8 runs, 6 of those
networks) for what that split should be, and takes a first look at the
predictors.

The number modelled is a prompt's twin distance over text states 130 to 149:
the cosine distance between two of its runs at the same state, averaged over
the window.

1. How noisy one twin distance is. With 8 runs a prompt has 28 pairs, which
   share runs. For a mean over the pairs of `r` runs,

       variance = (2 / (r (r - 1))) (2 (r - 2) z1 + z2)

   where `z2` is the variance of one pair's distance and `z1` the covariance of
   two pairs that share a run (Hoeffding 1948). Both are estimated without bias
   from the follow-up's pairs, per prompt and network, and averaged.

2. How much prompts really differ. In the panel's table of single twin
   distances, restricted to the follow-up's six networks so that the noise in
   (1) applies, a two-way analysis of variance separates the prompt's effect
   common to the networks, the network's, and the rest. The rest less `z2` is
   what is specific to a prompt on a network and would repeat.

   As a check on both, the model predicts how well the panel's single twin
   distance and the follow-up's 28-pair mean should agree over the 30 prompts
   and networks they share, and that correlation is measured.

3. What each split of 400 runs can detect, from (1) and (2): the share of the
   prompt effect a property of the prompt must capture to be found, the share
   of what repeats on one network that a predictor measured on that network
   must capture, and the share needed to tell a predictor from a second one
   correlated with it.

4. The predictors on the panel's 20 prompts, against twin distance and against
   the prompt's distance to the other prompts. Twenty prompts choose
   predictors. They cannot show an effect.

       tier           the panel's five designed tiers, objects to abstractions
       words          length of the prompt in words
       concreteness   mean rating of its content words, 1 abstract to 5
                      concrete (Brysbaert, Warriner & Kuperman 2014)
       start          how far the prompt's first caption is from where the
                      network's runs of the other prompts end up: a proxy for
                      how typical the prompt is under the network

    ./analysis/prompt_pilot.py 01a09e21_parquet 01a10613_parquet

Results -> analysis/prompt_pilot.json, summary to stdout.
"""

import argparse
import itertools
import json
import pathlib
import re
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import drift_memory as panel

OUT = pathlib.Path(__file__).with_suffix(".json")
CONFIG = (
    pathlib.Path(__file__).parent.parent / "config" / "long_horizon_panel_4x4_300.json"
)

WINDOW = (130, 150)
BUDGET = 400
RUNS_PER_PROMPT = (2, 3, 4, 5, 6, 8)
NETWORK_COUNTS = (1, 2)
# a predictor is "found" at this power, two-sided 5%
POWER = 0.8
PREDICTOR_CORRELATIONS = (0.3, 0.5, 0.7)
TIERS = ("objects", "scenes", "people", "events", "abstractions")

# Brysbaert, Warriner & Kuperman (2014), Behavior Research Methods 46, 904-911:
# mean concreteness rating, 1 (abstract) to 5 (concrete), of each content word
# of the panel's prompts, looked up by its lemma in US spelling. Function words
# and "Tokyo", which the norms do not hold, are left out.
CONCRETENESS = {
    "apple": 5.0, "approaching": 2.63, "architecture": 3.59, "basket": 5.0,
    "bicycle": 4.89, "books": 4.9, "bookshelf": 4.93, "bottle": 4.91,
    "brick": 4.83, "building": 4.64, "bustling": 2.21, "cafe": 4.96,
    "candle": 4.86, "carrying": 3.67, "cat": 4.86, "city": 4.79,
    "colourful": 3.78, "crafts": 3.48, "dinner": 4.5, "displaying": 3.86,
    "doorway": 4.75, "dreaming": 2.6, "family": 4.23, "feeling": 1.68,
    "festival": 4.33, "filled": 3.03, "fire": 4.68, "firefighters": 4.87,
    "fishing": 4.3, "flowers": 5.0, "forest": 4.76, "friends": 3.07,
    "fruit": 4.81, "glass": 4.82, "handmade": 4.25, "impossible": 1.66,
    "kitchen": 4.97, "leaning": 3.59, "library": 4.8, "luggage": 4.83,
    "machine": 4.25, "man": 4.79, "market": 4.7, "moving": 3.82,
    "narrow": 3.04, "night": 4.52, "nostalgia": 1.83, "photographs": 4.89,
    "picnic": 4.83, "plants": 4.76, "procession": 3.21, "reading": 3.71,
    "red": 4.24, "responding": 2.64, "river": 4.89, "sitting": 3.76,
    "slowly": 3.1, "small": 3.22, "stall": 4.37, "standing": 4.04,
    "station": 4.32, "storm": 4.7, "street": 4.75, "table": 4.9,
    "talking": 3.72, "train": 4.79, "travellers": 4.07, "tree": 5.0,
    "turning": 3.19, "village": 4.89, "wall": 4.86, "window": 4.86,
    "windowsill": 4.7, "woman": 4.46, "wooden": 4.61,
}  # fmt: skip


def pair_distances(x: np.ndarray) -> np.ndarray:
    """(prompt, run, run): two runs' distance at the same state, over WINDOW."""
    chunk = x[:, :, WINDOW[0] : WINDOW[1]]
    return 1.0 - np.einsum("prtd,pstd->prst", chunk, chunk).mean(axis=3)


def to_others(x: np.ndarray) -> np.ndarray:
    """(prompt): mean distance from a prompt's runs to the other prompts' runs."""
    centre = x[:, :, WINDOW[0] : WINDOW[1]].mean(axis=1)
    d = 1.0 - np.einsum("ptd,qtd->pq", centre, centre) / centre.shape[1]
    return d[~np.eye(len(d), dtype=bool)].reshape(len(d), -1).mean(axis=1)


def start_to_centre(x: np.ndarray) -> np.ndarray:
    """(prompt): its first captions' distance to where the other prompts end."""
    late = x[:, :, WINDOW[0] : WINDOW[1]].mean(axis=(1, 2))
    first = x[:, :, 0].mean(axis=1)
    others = (late.sum(axis=0) - late) / (len(late) - 1)
    return 1.0 - np.einsum("pd,pd->p", first, others)


def pair_noise(h: np.ndarray) -> tuple[float, float]:
    """z1 and z2 of one prompt's (run, run) table of pair distances, unbiased."""
    runs = range(len(h))
    pairs = list(itertools.combinations(runs, 2))
    squares = np.mean([h[a, b] ** 2 for a, b in pairs])
    apart = np.mean(
        [
            h[a, b] * h[c, d]
            for (a, b), (c, d) in itertools.combinations(pairs, 2)
            if len({a, b, c, d}) == 4
        ]
    )
    sharing = np.mean(
        [
            h[a, b] * h[a, c]
            for a in runs
            for b, c in itertools.combinations([r for r in runs if r != a], 2)
        ]
    )
    return float(sharing - apart), float(squares - apart)


def mean_variance(r: int, z1: float, z2: float) -> float:
    """Variance of the mean twin distance over the pairs of r runs."""
    return 2 / (r * (r - 1)) * (2 * (r - 2) * z1 + z2)


def components(table: np.ndarray, z2: float) -> dict:
    """Variance components of a (network, prompt) table of single twin distances."""
    n_networks, n_prompts = table.shape
    grand = table.mean()
    by_prompt, by_network = table.mean(axis=0), table.mean(axis=1)
    ms_prompt = n_networks * ((by_prompt - grand) ** 2).sum() / (n_prompts - 1)
    ms_network = n_prompts * ((by_network - grand) ** 2).sum() / (n_networks - 1)
    residual = table - by_prompt[None, :] - by_network[:, None] + grand
    ms_rest = (residual**2).sum() / ((n_prompts - 1) * (n_networks - 1))
    return {
        "prompt": float((ms_prompt - ms_rest) / n_networks),
        "network": float((ms_network - ms_rest) / n_prompts),
        "prompt_on_network": float(ms_rest - z2),
        "one_pair": z2,
    }


def needed_correlation(n: int) -> float:
    """The true correlation found with POWER over n prompts, two-sided 5%."""
    z = stats.norm.ppf(0.975) + stats.norm.ppf(POWER)
    return float(np.tanh(z / np.sqrt(n - 3)))


def designs(parts: dict, z1: float, z2: float) -> list[dict]:
    """What each split of BUDGET runs per network can find."""
    common, specific = parts["prompt"], parts["prompt_on_network"]
    out = []
    for r, networks in itertools.product(RUNS_PER_PROMPT, NETWORK_COUNTS):
        n = BUDGET // r
        noise = mean_variance(r, z1, z2)
        # a predictor that is a property of the prompt alone, read on the
        # prompt's mean over the networks
        ceiling = common / (common + (specific + noise) / networks)
        need = needed_correlation(n) ** 2
        row = {
            "prompts": n,
            "runs_per_prompt": r,
            "networks": networks,
            "variance_of_a_prompts_mean": noise,
            "reliability_within_a_network": (common + specific)
            / (common + specific + noise),
            "largest_r_squared_a_prompt_property_can_reach": ceiling,
            "share_of_prompt_effect_to_be_found": need / ceiling,
            # a predictor measured on each network, such as how typical the
            # prompt is under that network's models, read within one network
            "share_of_what_repeats_on_a_network_to_be_found": need
            * (common + specific + noise)
            / (common + specific),
            "share_to_be_told_from_a_correlated_predictor": {},
        }
        for rho in PREDICTOR_CORRELATIONS:
            # predictor A carries share f of the prompt effect, predictor B
            # only what it shares with A: A's partial r^2 given B has to reach
            # the needed one, with one more parameter fitted
            partial = needed_correlation(n - 1) ** 2
            # partial = f c (1 - rho^2) / (1 - f c rho^2), solved for f
            f = partial / (ceiling * (1 - rho**2 + partial * rho**2))
            row["share_to_be_told_from_a_correlated_predictor"][str(rho)] = float(f)
        out.append(row)
    return out


def concreteness(prompt: str) -> float:
    words = [w for w in re.findall(r"[a-z]+", prompt.lower()) if w in CONCRETENESS]
    return float(np.mean([CONCRETENESS[w] for w in words]))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return float(stats.spearmanr(a, b).statistic)


def predictors(cells: dict, prompts: list[str]) -> dict:
    """Each predictor against twin distance and distance to the other prompts."""
    order = json.loads(CONFIG.read_text())["prompts"]
    twin = np.stack([pair_distances(x)[:, 0, 1] for x in cells.values()])
    others = np.stack([to_others(x) for x in cells.values()])
    start = np.stack([start_to_centre(x) for x in cells.values()])
    fixed = {
        "tier": np.array([order.index(p) // 4 for p in prompts], dtype=float),
        "words": np.array([len(p.split()) for p in prompts], dtype=float),
        "concreteness": np.array([concreteness(p) for p in prompts]),
    }
    out = {}
    for name, values in {**fixed, "start": start}.items():
        mean = values if values.ndim == 1 else values.mean(axis=0)
        per_network = values[None, :] if values.ndim == 1 else values
        out[name] = {}
        for target, table in (("twin_distance", twin), ("distance_to_others", others)):
            within = [
                spearman(per_network[i % len(per_network)], table[i])
                for i in range(len(table))
            ]
            out[name][target] = {
                "spearman_of_prompt_means": spearman(mean, table.mean(axis=0)),
                "within_network_median": float(np.median(within)),
                "within_network_range": [float(min(within)), float(max(within))],
                "networks_with_the_same_sign_as_the_median": int(
                    (np.sign(within) == np.sign(np.median(within))).sum()
                ),
            }
    return {
        "prompts": len(prompts),
        "networks": len(cells),
        "between_predictors": {
            f"{a} with {b}": spearman(
                *(
                    v if v.ndim == 1 else v.mean(axis=0)
                    for v in ({**fixed, "start": start}[k] for k in (a, b))
                )
            )
            for a, b in itertools.combinations([*fixed, "start"], 2)
        },
        "by_predictor": out,
        "by_tier": {
            tier: {
                "twin_distance": float(twin[:, fixed["tier"] == i].mean()),
                "distance_to_others": float(others[:, fixed["tier"] == i].mean()),
            }
            for i, tier in enumerate(TIERS)
        },
        "by_prompt": [
            {
                "prompt": p,
                "tier": TIERS[int(fixed["tier"][i])],
                "words": int(fixed["words"][i]),
                "concreteness": float(fixed["concreteness"][i]),
                "start": float(start[:, i].mean()),
                "twin_distance": float(twin[:, i].mean()),
                "distance_to_others": float(others[:, i].mean()),
            }
            for i, p in enumerate(prompts)
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("panel_export", type=pathlib.Path)
    parser.add_argument("follow_up_export", type=pathlib.Path)
    args = parser.parse_args()
    panel_cells, panel_prompts, _ = panel.load_cells(args.panel_export)
    follow_cells, follow_prompts, _ = panel.load_cells(args.follow_up_export)

    noise = {}
    for name, x in follow_cells.items():
        z = np.array([pair_noise(h) for h in pair_distances(x)])
        noise[name] = {"z1": float(z[:, 0].mean()), "z2": float(z[:, 1].mean())}
    z1 = float(np.mean([v["z1"] for v in noise.values()]))
    z2 = float(np.mean([v["z2"] for v in noise.values()]))

    table = np.stack([pair_distances(panel_cells[n])[:, 0, 1] for n in follow_cells])
    parts = components(table, z2)

    shared = [panel_prompts.index(p) for p in follow_prompts]
    one_pair = table[:, shared]
    follow_runs = next(iter(follow_cells.values())).shape[1]
    off = ~np.eye(follow_runs, dtype=bool)
    many_pairs = np.stack(
        [pair_distances(x)[:, off].mean(axis=1) for x in follow_cells.values()]
    )
    centred = [m - m.mean(axis=1, keepdims=True) for m in (one_pair, many_pairs)]
    real = parts["prompt"] + parts["prompt_on_network"]
    many = mean_variance(follow_runs, z1, z2)
    agreement = {
        "prompt_and_network_pairs": int(one_pair.size),
        "measured_within_network": float(
            np.corrcoef(centred[0].ravel(), centred[1].ravel())[0, 1]
        ),
        "predicted": float(real / np.sqrt((real + z2) * (real + many))),
    }

    result = {
        "panel_export": args.panel_export.name,
        "follow_up_export": args.follow_up_export.name,
        "text_states": WINDOW,
        "pair_noise": {"by_network": noise, "z1": z1, "z2": z2},
        "variance_components": {
            "networks": [" + ".join(json.loads(n)) for n in follow_cells],
            **parts,
        },
        "panel_against_follow_up": agreement,
        "budget_runs_per_network": BUDGET,
        "power": POWER,
        "designs": designs(parts, z1, z2),
        "predictors": predictors(panel_cells, panel_prompts),
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")

    total = sum(parts.values())
    print(f"Twin distance over text states {WINDOW[0]}-{WINDOW[1] - 1}")
    print(f"one pair's variance z2 {z2:.5f}, two pairs sharing a run z1 {z1:.5f}")
    print(
        "variance of a single twin distance: "
        + ", ".join(f"{k} {v / total:.0%}" for k, v in parts.items())
    )
    print(
        "panel's one pair against the follow-up's 28, within network: "
        f"r = {agreement['measured_within_network']:.2f} measured, "
        f"{agreement['predicted']:.2f} predicted"
    )
    print()
    print(f"Splits of {BUDGET} runs per network, at {POWER:.0%} power")
    print(
        f"{'prompts':>8}{'runs':>5}{'networks':>9}{'reliability':>12}"
        f"{'prompt effect to be found':>27}{'on-network effect':>19}"
        + "".join(f"{f'told apart, r={rho}':>20}" for rho in PREDICTOR_CORRELATIONS)
    )
    for d in result["designs"]:
        print(
            f"{d['prompts']:8d}{d['runs_per_prompt']:5d}{d['networks']:9d}"
            f"{d['reliability_within_a_network']:12.2f}"
            f"{d['share_of_prompt_effect_to_be_found']:27.2f}"
            f"{d['share_of_what_repeats_on_a_network_to_be_found']:19.2f}"
            + "".join(
                f"{v:20.2f}"
                for v in d["share_to_be_told_from_a_correlated_predictor"].values()
            )
        )
    print()
    p = result["predictors"]
    print("Predictors on the panel's 20 prompts: Spearman of prompt means, then the")
    print("median within a network and how many of 16 networks share its sign")
    for name, r in p["by_predictor"].items():
        cols = "   ".join(
            f"{target.replace('_', ' ')} {v['spearman_of_prompt_means']:+.2f}"
            f" ({v['within_network_median']:+.2f},"
            f" {v['networks_with_the_same_sign_as_the_median']})"
            for target, v in r.items()
        )
        print(f"{name:14}{cols}")
    print(
        "between predictors: "
        + ", ".join(f"{k} {v:+.2f}" for k, v in p["between_predictors"].items())
    )


if __name__ == "__main__":
    main()
