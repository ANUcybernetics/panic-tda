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
"""Do the panel's and the follow-up's results hold under a second embedder? (TASK-118)

`second_embedder.py` embeds every caption of the panel (01a09e21) and the long
follow-up (01a10613) with BGE-M3. This recomputes the numbers the two
write-ups rest on from those vectors, with the functions that computed them
from Qwen3Embed's (`drift_memory.py`, `long_follow_up.py`, `minimal_model.py`),
and sets the two embedders side by side:

- each headline number per network under each embedder, and how well the two
  rank the networks. Distances are on each embedder's own scale, so sizes are
  compared for the numbers without units: memory, shares and exponents.
- each claim the write-ups make about a network (memory falls, the prompts'
  centres converge, displacement grows more slowly than a random walk's, and so
  on): in how many networks it holds under each embedder
- the panel's per-prompt memory, and its twin distance per prompt and network
- the raw distances: over pairs of runs at the same text state, how well one
  embedder's distance ranks the other's

    ./analysis/embedder_robustness.py 01a09e21_parquet 01a10613_parquet

Results -> analysis/embedder_robustness.json, summary to stdout.
"""

import argparse
import json
import pathlib
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import drift_memory as panel
import long_follow_up as follow
import minimal_model as model

HERE = pathlib.Path(__file__).parent
OUT = pathlib.Path(__file__).with_suffix(".json")
SECOND = HERE.parent / "output" / "second_embedder"
CHECKS = HERE / "second_embedder.json"
FIRST_NAME = "Qwen3Embed"

# compared for size as well as for order: these have no units
UNITLESS = (
    "noise_share", "memory_start", "memory_150", "memory_end", "stranger_change",
    "reached", "reached_150", "reached_500", "shared_late_share", "late_growth",
    "memory_per_doubling_mid", "memory_per_doubling_late",
    "lag_exponent", "ageing_exponent",
)  # fmt: skip
PANEL_SCALARS = (
    "noise", "noise_share", "offset_start", "offset_end", "prompt_gap_end",
    "memory_start", "memory_end", "stranger_change", "accumulated_70", "reached",
    "shared_late_share",
)  # fmt: skip
FOLLOW_SCALARS = (
    "noise", "noise_share", "memory_start", "memory_150", "memory_end",
    "stranger_change", "reached_150", "reached_500", "late_growth",
    "memory_per_doubling_mid", "memory_per_doubling_late",
    "twin_per_doubling_late", "lag_exponent", "ageing_exponent",
)  # fmt: skip
PANEL_CLAIMS = {
    "memory falls over the run": lambda s: s["memory_end"] < s["memory_start"],
    "prompts end closer together than they start": lambda s: s["stranger_change"] < 1,
    "a run has not covered its offset by lag 70": lambda s: s["reached"] < 1,
    "seed noise is most of a step": lambda s: s["noise_share"] > 0.5,
}
FOLLOW_CLAIMS = {
    "memory is lower at 1,000 than at 150": lambda s: s["memory_end"] < s["memory_150"],
    "memory still falling after 400": lambda s: s["memory_per_doubling_late"] < 0,
    "prompts end closer together than they start": lambda s: s["stranger_change"] < 1,
    "prompts end over 3% closer together": lambda s: s["stranger_change"] < 0.97,
    "displacement still growing at lag 500": lambda s: s["late_growth"] > 1,
    "displacement grows more slowly than a random walk's": lambda s: (
        s["lag_exponent"] < 1
    ),
    "a run moves less the older it is": lambda s: s["ageing_exponent"] > 0,
}
PAIR_STATES = range(0, 150, 10)


def spearman(a, b) -> float:
    return float(stats.spearmanr(a, b).statistic)


def second_cells(captions: dict, lookup: dict, vectors: np.ndarray) -> dict:
    """The cells of `load_cells`, rebuilt from the second embedder's vectors."""
    cells = {}
    for network, texts in captions.items():
        rows = np.array([lookup[t] for t in texts.ravel()]).reshape(texts.shape)
        cells[network] = vectors[rows].astype(np.float64)
    return cells


def panel_scalars(x: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
    s = panel.cell_statistics(x)
    out = panel.summarise(s, np.arange(len(x)))
    twin = s["twin"][:, -panel.END_BINS :].mean(axis=1)
    return {k: out[k] for k in PANEL_SCALARS}, twin, s["stranger"]


def follow_scalars(x: np.ndarray) -> dict:
    s = follow.summarise(follow.statistics(x), np.ones(x.shape[:2]))
    out = follow.scalars(s)
    nugget = model.nugget(x)
    shape = model.exponents(
        model.surface(x, model.FOLLOW_WINDOWS, model.FOLLOW_LAGS, nugget),
        model.FOLLOW_WINDOWS,
        model.FOLLOW_LAGS,
    )
    out["lag_exponent"] = shape["lag_exponent"]
    out["ageing_exponent"] = shape["ageing_exponent_by_lag"]["50"]
    return {k: out[k] for k in FOLLOW_SCALARS}


def compare(first: dict, second: dict, names: tuple, claims: dict) -> dict:
    """first and second: network -> scalars, under each embedder."""
    networks = list(first)

    def column(table: dict, name: str) -> np.ndarray:
        return np.array([table[n][name] for n in networks])

    out = {"networks": len(networks), "numbers": {}, "claims": {}}
    for name in names:
        a, b = column(first, name), column(second, name)
        row = {
            "first": {"median": float(np.median(a)), "range": [a.min(), a.max()]},
            "second": {"median": float(np.median(b)), "range": [b.min(), b.max()]},
            "rank_agreement_across_networks": spearman(a, b),
        }
        if name in UNITLESS:
            row["median_absolute_difference"] = float(np.median(np.abs(a - b)))
        out["numbers"][name] = row
    for claim, holds in claims.items():
        a = np.array([bool(holds(first[n])) for n in networks])
        b = np.array([bool(holds(second[n])) for n in networks])
        out["claims"][claim] = {
            "first": int(a.sum()),
            "second": int(b.sum()),
            "networks_where_they_agree": int((a == b).sum()),
        }
    out["by_network"] = {
        " + ".join(json.loads(n)): {"first": first[n], "second": second[n]}
        for n in networks
    }
    return out


def pair_agreement(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman of the two embedders' distances over run pairs at the same state."""
    out = []
    for x in (a, b):
        flat = x.reshape(-1, *x.shape[2:])[:, PAIR_STATES]
        d = 1.0 - np.einsum("atd,btd->abt", flat, flat)
        out.append(d[np.triu_indices(len(flat), 1)].ravel())
    return spearman(*out)


def print_comparison(title: str, r: dict, second_name: str) -> None:
    print(f"{title}: {r['networks']} networks")
    print(f"{'':28}{FIRST_NAME:>24}{second_name:>24}{'rank agreement':>16}")
    for name, row in r["numbers"].items():
        cols = "".join(
            f"{row[k]['median']:10.3f} [{row[k]['range'][0]:.2f}, {row[k]['range'][1]:.2f}]"
            for k in ("first", "second")
        )
        print(f"{name:28}{cols}{row['rank_agreement_across_networks']:16.2f}")
    for claim, row in r["claims"].items():
        print(
            f"  {claim}: {row['first']} and {row['second']} of {r['networks']}, "
            f"agreeing in {row['networks_where_they_agree']}"
        )
    print()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("panel_export", type=pathlib.Path)
    parser.add_argument("follow_up_export", type=pathlib.Path)
    args = parser.parse_args()

    texts = json.loads((SECOND / "captions.json").read_text())
    lookup = {t: i for i, t in enumerate(texts)}
    vectors = np.load(SECOND / "vectors.npy")
    checks = json.loads(CHECKS.read_text())

    cells, prompts, captions = panel.load_cells(args.panel_export)
    other = second_cells(captions, lookup, vectors)
    first, second, twins, memory, raw = {}, {}, {}, {}, {}
    for n in cells:
        for x, table, key in ((cells[n], first, "first"), (other[n], second, "second")):
            table[n], twin, stranger = panel_scalars(x)
            twins.setdefault(key, []).append(twin)
            far = np.where(np.eye(len(x), dtype=bool)[:, :, None], np.nan, stranger)
            far = np.nanmean(far[:, :, -panel.END_BINS :], axis=(1, 2))
            memory.setdefault(key, []).append((far - twin) / (far - table[n]["noise"]))
        raw[" + ".join(json.loads(n))] = pair_agreement(cells[n], other[n])
    panel_result = compare(first, second, PANEL_SCALARS, PANEL_CLAIMS)
    twins = {k: np.stack(v) for k, v in twins.items()}
    memory = {k: np.stack(v).mean(axis=0) for k, v in memory.items()}
    order = np.argsort(-memory["first"])
    panel_result["by_prompt"] = {
        "memory_rank_agreement": spearman(memory["first"], memory["second"]),
        "twin_distance_rank_agreement_over_prompt_and_network_pairs": spearman(
            twins["first"].ravel(), twins["second"].ravel()
        ),
        "memory": [
            {
                "prompt": prompts[i],
                "first": float(memory["first"][i]),
                "second": float(memory["second"][i]),
            }
            for i in order
        ],
    }
    del cells, other

    cells, _, captions = panel.load_cells(args.follow_up_export)
    first, second = {}, {}
    for n in cells:
        first[n] = follow_scalars(cells[n])
        second[n] = follow_scalars(second_cells({n: captions[n]}, lookup, vectors)[n])
        print(" + ".join(json.loads(n)), "done", flush=True)
    follow_result = compare(first, second, FOLLOW_SCALARS, FOLLOW_CLAIMS)

    agreement = np.array(list(raw.values()))
    result = {
        "first_embedder": FIRST_NAME,
        "second_embedder": {k: checks[k] for k in ("model", "revision", "dimension")},
        "panel": {"export": args.panel_export.name, **panel_result},
        "follow_up": {"export": args.follow_up_export.name, **follow_result},
        "distances_between_runs_at_the_same_state": {
            "text_states": list(PAIR_STATES),
            "spearman_by_panel_network": raw,
            "median": float(np.median(agreement)),
            "range": [float(agreement.min()), float(agreement.max())],
        },
    }
    OUT.write_text(json.dumps(result, indent=2, default=float) + "\n")

    name = checks["model"].split("/")[-1]
    print()
    print_comparison("Panel", panel_result, name)
    print_comparison("Follow-up", follow_result, name)
    by_prompt = panel_result["by_prompt"]
    print(
        f"panel, memory by prompt: Spearman {by_prompt['memory_rank_agreement']:.2f}; "
        "twin distance over prompt-and-network pairs: "
        f"{by_prompt['twin_distance_rank_agreement_over_prompt_and_network_pairs']:.2f}"
    )
    print(
        "raw distances between runs at the same state, per panel network: "
        f"Spearman {np.median(agreement):.2f} "
        f"[{agreement.min():.2f}, {agreement.max():.2f}]"
    )


if __name__ == "__main__":
    main()
