#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "polars>=1.0",
#   "openpyxl>=3.1",
# ]
# ///
"""Choose the items a person labels to check the TASK-116 annotator.

Two models annotate the 200-item sample (`content_annotate.py sample`). A
person then labels 60 of those items, blind to both models' answers:

- 40 drawn from the items where the two models disagree on a prompt element,
  topped up from other fixed-choice disagreements if there are too few. Here
  at least one model is wrong, so these show which one to trust.
- 20 drawn from the items where they agree on every fixed-choice field. Two
  models of one family can share an error, and only these items can show it.

Accuracy over the whole sample is then the two groups' accuracies weighted by
their sizes, which `review_sample_key.csv` records.

The sheet is `label_sample.xlsx` cut down to the chosen rows, without the two
free-text fields the analysis does not rely on (main_subject, setting). Its
element wording and its "how to label" tab are refreshed from the current
`prompt_elements.json` and `schema.md`, which have changed since that sheet
was drawn.

    ./analysis/content_review_sample.py analysis/content_drift/annotations_sample.parquet \\
        analysis/content_drift/annotations_sample_qwen3-32b.parquet
"""

import argparse
import json
import pathlib
import random

import polars as pl
from openpyxl import load_workbook

HERE = pathlib.Path(__file__).parent / "content_drift"
SEED = 20261221
N_DISAGREE, N_AGREE = 40, 20
ELEMENTS = [f"element_{j}_present" for j in range(1, 5)]
OTHER = ["medium", "near_empty", "text_in_image", "people_count", "gender", "age"]
DROP = ["main_subject", "setting"]


def differs(r: dict, fields: list[str]) -> bool:
    return any(r[f] is not None and r[f + "_b"] is not None and r[f] != r[f + "_b"] for f in fields)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a", type=pathlib.Path)
    ap.add_argument("b", type=pathlib.Path)
    args = ap.parse_args()

    cols = ["item", *ELEMENTS, *OTHER]

    def load(path: pathlib.Path) -> pl.DataFrame:
        # With no people described, n/a and not_stated are the same answer.
        none = pl.col("people_count") == "0"
        return pl.read_parquet(path).select(cols).with_columns(
            [pl.when(none).then(pl.lit("n/a")).otherwise(pl.col(c)).alias(c) for c in ["gender", "age"]]
        )

    both = load(args.a).join(load(args.b), on="item", suffix="_b")
    rows = sorted(both.to_dicts(), key=lambda r: r["item"])
    elem = [r["item"] for r in rows if differs(r, ELEMENTS)]
    other = [r["item"] for r in rows if not differs(r, ELEMENTS) and differs(r, OTHER)]
    agree = [r["item"] for r in rows if not differs(r, ELEMENTS + OTHER)]

    rng = random.Random(SEED)
    pick_elem = rng.sample(elem, min(N_DISAGREE, len(elem)))
    pick_other = rng.sample(other, min(N_DISAGREE - len(pick_elem), len(other)))
    pick_agree = rng.sample(agree, min(N_AGREE, len(agree)))
    stratum = (
        {i: "element_disagree" for i in pick_elem}
        | {i: "other_disagree" for i in pick_other}
        | {i: "agree" for i in pick_agree}
    )
    sizes = {"element_disagree": len(elem), "other_disagree": len(other), "agree": len(agree)}

    pl.DataFrame(
        [{"item": i, "stratum": s, "stratum_size": sizes[s]} for i, s in sorted(stratum.items())]
    ).write_csv(HERE / "review_sample_key.csv")

    wb = load_workbook(HERE / "label_sample.xlsx")
    ws = wb["labels"]
    header = [c.value for c in ws[1]]
    for name in DROP:
        ws.delete_cols(header.index(name) + 1)
        header.remove(name)
    # Delete from the bottom so row numbers above stay put.
    for r in range(ws.max_row, 1, -1):
        if ws.cell(row=r, column=1).value not in stratum:
            ws.delete_rows(r)
    elements = json.loads((HERE / "prompt_elements.json").read_text())["prompts"]
    col = {name: i + 1 for i, name in enumerate(header)}
    for r in range(2, ws.max_row + 1):
        els = elements[ws.cell(row=r, column=col["prompt"]).value]
        for j in range(1, 5):
            ws.cell(row=r, column=col[f"element_{j}"]).value = els[j - 1]["element"] if j <= len(els) else None
    guide = wb["how to label"]
    guide.delete_rows(1, guide.max_row)
    for line in (HERE / "schema.md").read_text().splitlines():
        guide.append([line])

    out = HERE / "review_sample.xlsx"
    wb.save(out)

    summary = {"seed": SEED, "a": str(args.a), "b": str(args.b), "strata": sizes,
               "picked": {s: sum(v == s for v in stratum.values()) for s in sizes}}
    pathlib.Path(__file__).with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{len(stratum)} items -> {out}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
