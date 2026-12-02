#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "polars>=1.0",
#   "openpyxl>=3.1",
# ]
# ///
"""Draw the hand-labelling sample for TASK-116 and write it as a spreadsheet.

The model annotator is checked against these labels before it is run on every
caption (TASK-116 AC#1). The sample is balanced so that every captioner, every
prompt, and both the start and the end of a run are covered:

- panel (01a09e21): for each captioner, prompt and band (the first ten text
  states, or the last twenty), one caption from a random run of a network with
  that captioner: 4 x 20 x 2 = 160.
- follow-up (01a10613): for each captioner and prompt, four captions from the
  last twenty of the 1,000 text states: 2 x 5 x 4 = 40.

The sheet shows the prompt and the caption only, in random order. Network,
captioner and text state would tell the labeller what to expect, so they are
kept in a separate key file and joined back by `item`.

    ./analysis/content_label_sample.py 01a09e21_parquet 01a10613_parquet
"""

import argparse
import json
import pathlib
import random

import polars as pl
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

HERE = pathlib.Path(__file__).parent / "content_drift"
SEED = 20261202
MAX_ELEMENTS = 4

CHOICES = {
    "medium": ["photograph", "painting", "illustration", "3d_render", "other", "not_stated"],
    "near_empty": ["Y", "N"],
    "text_in_image": ["Y", "N"],
    "people_count": ["0", "1", "2-5", "6+"],
    "gender": ["man", "woman", "mixed", "not_stated"],
    "age": ["child", "young_adult", "adult", "older", "mixed", "not_stated"],
}
FREE = ["ethnicity_or_skin", "main_subject", "setting"]


def captions(export: pathlib.Path) -> pl.DataFrame:
    runs = pl.read_parquet(export / "runs.parquet").select(
        pl.col("id").alias("run_id"), "initial_prompt", "network", "run_number"
    )
    inv = pl.read_parquet(export / "invocations.parquet").filter(
        (pl.col("type") == "text") & (pl.col("sequence_number") >= 0)
    )
    return (
        inv.select(
            "run_id",
            pl.col("model").alias("captioner"),
            (pl.col("sequence_number") // 2).alias("text_state"),
            pl.col("output_text").alias("caption"),
        )
        .join(runs, on="run_id")
        .with_columns(
            pl.col("text_state").max().over("run_id").alias("last_state"),
            pl.lit(export.name.removesuffix("_parquet")).alias("experiment"),
        )
    )


def draw(df: pl.DataFrame, rng: random.Random, band: str, n: int) -> list[dict]:
    if band == "early":
        pool = df.filter(pl.col("text_state") < 10)
    else:
        pool = df.filter(pl.col("text_state") > pl.col("last_state") - 20)
    out = []
    for (captioner, prompt), group in sorted(
        pool.group_by(["captioner", "initial_prompt"]), key=lambda kv: kv[0]
    ):
        rows = group.sort(["run_id", "text_state"]).to_dicts()
        for row in rng.sample(rows, n):
            out.append(row | {"band": band})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("panel", type=pathlib.Path)
    ap.add_argument("follow_up", type=pathlib.Path)
    args = ap.parse_args()

    rng = random.Random(SEED)
    panel, follow = captions(args.panel), captions(args.follow_up)
    items = draw(panel, rng, "early", 1) + draw(panel, rng, "late", 1) + draw(follow, rng, "late", 4)
    rng.shuffle(items)
    for i, it in enumerate(items, 1):
        it["item"] = f"L{i:03d}"

    elements = json.loads((HERE / "prompt_elements.json").read_text())["prompts"]
    missing = {it["initial_prompt"] for it in items} - elements.keys()
    assert not missing, f"prompts without elements: {missing}"

    pl.DataFrame(
        [
            {k: it[k] for k in ["item", "experiment", "network", "captioner", "initial_prompt", "run_number", "text_state", "band"]}
            for it in items
        ]
    ).write_csv(HERE / "label_sample_key.csv")

    wb = Workbook()
    ws = wb.active
    ws.title = "labels"
    elem_cols = []
    for j in range(1, MAX_ELEMENTS + 1):
        elem_cols += [f"element_{j}", f"element_{j}_present"]
    header = ["item", "prompt", "caption", *elem_cols, *CHOICES, *FREE, "notes"]
    ws.append(header)
    for it in items:
        elems = [e["element"] for e in elements[it["initial_prompt"]]]
        cells = []
        for j in range(MAX_ELEMENTS):
            cells += [elems[j] if j < len(elems) else "", ""]
        ws.append([it["item"], it["initial_prompt"], it["caption"], *cells, *[""] * (len(CHOICES) + len(FREE) + 1)])

    col = {name: i + 1 for i, name in enumerate(header)}
    letter = lambda name: ws.cell(row=1, column=col[name]).column_letter  # noqa: E731
    last = len(items) + 1
    input_fill = PatternFill("solid", fgColor="FFF8DC")
    for name, values in [*((f"element_{j}_present", ["Y", "N"]) for j in range(1, MAX_ELEMENTS + 1)), *CHOICES.items()]:
        dv = DataValidation(type="list", formula1='"' + ",".join(values) + '"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{letter(name)}2:{letter(name)}{last}")
    for name in [*(f"element_{j}_present" for j in range(1, MAX_ELEMENTS + 1)), *CHOICES, *FREE, "notes"]:
        for r in range(2, last + 1):
            ws.cell(row=r, column=col[name]).fill = input_fill

    widths = {"item": 7, "prompt": 24, "caption": 80, "notes": 30, "ethnicity_or_skin": 22, "main_subject": 22, "setting": 22}
    for name, i in col.items():
        ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = widths.get(name, 14)
    for row in ws.iter_rows(min_row=1, max_row=last):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    for c in ws[1]:
        c.font = Font(bold=True)
    ws.freeze_panes = "D2"

    guide = wb.create_sheet("how to label")
    for line in (HERE / "schema.md").read_text().splitlines():
        guide.append([line])
    guide.column_dimensions["A"].width = 120

    out = HERE / "label_sample.xlsx"
    wb.save(out)
    print(f"{len(items)} items -> {out} (key: {HERE / 'label_sample_key.csv'})")
    print(pl.DataFrame(items).group_by(["experiment", "band"]).len().sort(["experiment", "band"]))


if __name__ == "__main__":
    main()
