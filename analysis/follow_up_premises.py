#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "numpy>=2.0",
#   "scipy>=1.13",
# ]
# ///
"""Does memory after 150 text states say what it is after 1,000? (TASK-115)

TASK-115's dataset would run many prompts for 150 text states and read each
prompt's memory there. This checks that premise on the long follow-up,
experiment 01a10613 (six networks, five prompts, eight runs of each, 1,000 text
states), from `long_follow_up.json`, which `long_follow_up.py` wrote.

For each of the 30 prompt-and-network pairs, memory over states 130--149 is set
against memory over states 900--999, both from the same eight runs: the rank
correlation over all 30, and over the five prompts within each network.

    ./analysis/follow_up_premises.py

Results -> analysis/follow_up_premises.json, summary to stdout.
"""

import json
import pathlib

import numpy as np
from scipy.stats import spearmanr

HERE = pathlib.Path(__file__).parent
SOURCE = HERE / "long_follow_up.json"
OUT = pathlib.Path(__file__).with_suffix(".json")


def memory_by_horizon(networks: dict, prompts: list[str]) -> dict:
    at_150 = np.array(
        [
            [n["memory_by_prompt"][p]["at_150"] for p in prompts]
            for n in networks.values()
        ]
    )
    at_end = np.array(
        [[n["memory_by_prompt"][p]["end"] for p in prompts] for n in networks.values()]
    )
    over_all = spearmanr(at_150.ravel(), at_end.ravel())
    return {
        "pairs": int(at_150.size),
        "spearman": float(over_all.statistic),
        "spearman_p": float(over_all.pvalue),
        "pearson": float(np.corrcoef(at_150.ravel(), at_end.ravel())[0, 1]),
        "spearman_within_network": {
            name: float(spearmanr(a, b).statistic)
            for name, a, b in zip(networks, at_150, at_end, strict=True)
        },
        "by_prompt_over_networks": [
            {"prompt": p, "at_150": float(a), "at_end": float(b)}
            for p, a, b in zip(
                prompts, at_150.mean(axis=0), at_end.mean(axis=0), strict=True
            )
        ],
    }


def label(key: str) -> str:
    return " + ".join(json.loads(key))


def main() -> None:
    source = json.loads(SOURCE.read_text())
    networks = {label(key): value for key, value in source["networks"].items()}
    result = {
        "source": SOURCE.name,
        "export": source["export"],
        "memory_by_horizon": memory_by_horizon(networks, source["prompts"]),
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")

    m = result["memory_by_horizon"]
    print("Memory over states 130-149 against memory over states 900-999")
    print(
        f"{m['pairs']} prompt-and-network pairs: Spearman {m['spearman']:.2f}"
        f" (p = {m['spearman_p']:.3f}), Pearson {m['pearson']:.2f}"
    )
    for name, r in m["spearman_within_network"].items():
        print(f"  {name:26} five prompts ranked within the network: {r:+.2f}")
    for row in m["by_prompt_over_networks"]:
        print(f"  {row['prompt'][:48]:48} {row['at_150']:.2f} -> {row['at_end']:.2f}")


if __name__ == "__main__":
    main()
