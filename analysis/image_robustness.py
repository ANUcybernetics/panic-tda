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
"""Do the panel's and the follow-up's results hold on the images themselves? (TASK-118)

Every distance in `drift-and-memory.md` is between captions. `image_embedding.py`
embeds every image of the panel (01a09e21) and the long follow-up (01a10613), and
every caption, in EmbeddingGemma 2. This puts both through the comparison
`embedder_robustness.py` makes for BGE-M3, with the same functions: the numbers and
the claims from Qwen3Embed's captions beside those from the images, and beside those
from the captions in the images' own space, which separates a change of embedder from
a change of what is embedded.

    ./analysis/image_robustness.py 01a09e21_parquet 01a10613_parquet

Results -> analysis/image_robustness.json, summary to stdout.
"""

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import drift_memory as panel
from embedder_robustness import (
    FOLLOW_CLAIMS,
    FOLLOW_SCALARS,
    PANEL_CLAIMS,
    PANEL_SCALARS,
    compare,
    follow_scalars,
    panel_scalars,
    print_comparison,
    spearman,
)
from who_decides import embedded

OUT = pathlib.Path(__file__).with_suffix(".json")
SIDES = ("image", "caption")


def by_prompt(x: np.ndarray, noise: float, stranger: np.ndarray) -> np.ndarray:
    """Each prompt's memory at the end of the panel, as `embedder_robustness` reads it."""
    twin = panel.cell_statistics(x)["twin"][:, -panel.END_BINS :].mean(axis=1)
    far = np.where(np.eye(len(x), dtype=bool)[:, :, None], np.nan, stranger)
    far = np.nanmean(far[:, :, -panel.END_BINS :], axis=(1, 2))
    return (far - twin) / (far - noise)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("panel_export", type=pathlib.Path)
    parser.add_argument("follow_up_export", type=pathlib.Path)
    args = parser.parse_args()
    result: dict = {}
    for name, export in (("panel", args.panel_export), ("follow_up", args.follow_up_export)):  # fmt: skip
        cells, prompts, _ = panel.load_cells(export)
        shape = (len(cells), *next(iter(cells.values())).shape[:3], -1)
        tables, memory = {}, {}
        sources = {"first": np.stack(list(cells.values()))}
        sources |= {side: embedded(export, side).reshape(shape) for side in SIDES}
        for source, x in sources.items():
            tables[source], memory[source] = {}, []
            for network, z in zip(cells, x, strict=True):
                z = z.astype(np.float64)
                if name == "follow_up":
                    tables[source][network] = follow_scalars(z)
                    continue
                scalars, _, stranger = panel_scalars(z)
                tables[source][network] = scalars
                memory[source].append(by_prompt(z, scalars["noise"], stranger))
        names, claims = (PANEL_SCALARS, PANEL_CLAIMS) if name == "panel" else (FOLLOW_SCALARS, FOLLOW_CLAIMS)  # fmt: skip
        result[name] = {
            f"{side}s": compare(tables["first"], tables[side], names, claims)
            for side in SIDES
        }
        if name == "panel":
            order = {k: np.mean(v, axis=0) for k, v in memory.items()}
            for side in SIDES:
                result[name][f"{side}s"]["memory_by_prompt"] = {
                    "rank_agreement": spearman(order["first"], order[side]),
                    "memory": dict(zip(prompts, order[side].tolist(), strict=True)),
                }
        for side in SIDES:
            print_comparison(f"{name}, {side}s", result[name][f"{side}s"], "EmbeddingGemma 2")  # fmt: skip
    OUT.write_text(json.dumps(result, indent=1, default=float) + "\n")
    for side in SIDES:
        print(f"memory by prompt, {side}s: Spearman {result['panel'][f'{side}s']['memory_by_prompt']['rank_agreement']:.2f}")  # fmt: skip


if __name__ == "__main__":
    main()
