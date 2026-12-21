#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "polars>=1.0",
#   "fastexcel>=0.11",
# ]
# ///
"""Score the TASK-116 model annotators against the hand-labelled review sheet.

The 60 hand-labelled items (`content_review_sample.py`) come from three strata
of the 200-item sample: items where the two models split on a prompt element,
items where they split on another fixed-choice field, and items where they
agree on everything. Accuracy is reported per stratum and as an estimate for
the whole sample, weighting each stratum by its size.

Cleaning of the hand labels, decided before scoring:

- a typed count is read as its band ("2" and "5" are 2-5); a people_count of
  not_stated is not one of the choices, so that item is left out of the
  people_count score;
- gender and age left blank because no people are described count as n/a, as
  do the models' answers when they find no people; ethnicity_or_skin is
  scored as stated or not;
- six element definitions were reworded after the first sheet was drawn
  (`prompt_elements.json`). Where the labeller saw the old wording, that
  element is scored separately ("reworded") instead of with the rest;
- the labeller's corrections after reading the first scores (CORRECTIONS):
  near_empty was first read as "a sparse scene" instead of "an almost blank
  image", and no caption in the sheet describes an almost blank image, so it
  is N throughout; two judgement calls follow the schema, which the labeller
  confirmed (2026-12-21).

    ./analysis/content_score.py analysis/content_drift/review_sample.xlsx \\
        analysis/content_drift/annotations_sample.parquet \\
        analysis/content_drift/annotations_sample_qwen3-32b.parquet

Results go to `content_score.json` beside this script.
"""

import argparse
import json
import pathlib

import polars as pl

HERE = pathlib.Path(__file__).parent / "content_drift"
FIELDS = ["medium", "near_empty", "text_in_image", "people_count", "gender", "age", "ethnicity_stated"]
# Old wording of the six reworded elements, as the first sheet showed them.
OLD_WORDING = {
    "a glass bottle",
    "a bookshelf",
    "a train station",
    "a family or group of people together",
    "fire",
    "nostalgia, memory or longing, stated or clearly evoked",
}
NONE = {None, "", "not_stated", "n/a", "none"}
# (item, element or field) -> corrected hand label, with the reason.
CORRECTIONS = {
    # A relation needs both parts: a mound of sugar is not a wooden surface.
    ("L060", "the apple is on the table or surface"): "N",
    ("L116", "the apple is on the table or surface"): "N",
    # "A person" in jeans and dress shoes is not stated to be a man.
    ("L148", "a man"): "N",
}


def stated(v: str | None) -> str:
    return "N" if v is None or v.strip().lower() in NONE else "Y"


def long_elements(df: pl.DataFrame, who: str) -> pl.DataFrame:
    return pl.concat(
        [
            df.select("item", pl.lit(j).alias("j"), pl.col(f"element_{j}").alias("element"),
                      pl.col(f"element_{j}_present").alias(who))
            for j in range(1, 5)
        ]
    ).filter(pl.col(who).is_not_null() & (pl.col(who) != ""))


def human(path: pathlib.Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    df = pl.read_excel(path, sheet_name="labels", infer_schema_length=0)
    df = df.with_columns(pl.lit("N").alias("near_empty"))
    for (item, element), value in CORRECTIONS.items():
        for j in range(1, 5):
            hit = (pl.col("item") == item) & (pl.col(f"element_{j}") == element)
            df = df.with_columns(pl.when(hit).then(pl.lit(value)).otherwise(pl.col(f"element_{j}_present")).alias(f"element_{j}_present"))
    band = {"2": "2-5", "3": "2-5", "4": "2-5", "5": "2-5", "not_stated": None}
    df = df.with_columns(pl.col("people_count").replace(band))
    none = pl.col("people_count") == "0"
    df = df.with_columns(
        *[pl.when(none).then(pl.lit("n/a")).otherwise(pl.col(c)).alias(c) for c in ["gender", "age"]],
        pl.col("ethnicity_or_skin").map_elements(stated, return_dtype=pl.Utf8, skip_nulls=False).alias("ethnicity_stated"),
    )
    return df.select("item", *FIELDS), long_elements(df, "human")


def model(path: pathlib.Path, who: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    df = pl.read_parquet(path)
    none = pl.col("people_count") == "0"
    df = df.with_columns(
        *[pl.when(none).then(pl.lit("n/a")).otherwise(pl.col(c)).alias(c) for c in ["gender", "age"]],
        pl.col("ethnicity_or_skin").map_elements(stated, return_dtype=pl.Utf8, skip_nulls=False).alias("ethnicity_stated"),
    )
    fields = df.select("item", *[pl.col(f).alias(f"{f}_{who}") for f in FIELDS])
    return fields, long_elements(df, who).drop("element")


def weighted(df: pl.DataFrame, correct: str, sizes: dict[str, int]) -> dict:
    per = df.group_by("stratum").agg(pl.col(correct).mean().alias("acc"), pl.len().alias("n"))
    acc = {r["stratum"]: (round(r["acc"], 3), r["n"]) for r in per.iter_rows(named=True)}
    present = [s for s in sizes if s in acc]
    total = sum(sizes[s] for s in present)
    est = sum(acc[s][0] * sizes[s] for s in present) / total
    return {"sample_estimate": round(est, 3), "per_stratum": {s: {"acc": acc[s][0], "n": acc[s][1]} for s in present}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("labels", type=pathlib.Path)
    ap.add_argument("models", nargs="+", type=pathlib.Path)
    args = ap.parse_args()

    key = pl.read_csv(HERE / "review_sample_key.csv")
    sizes = dict(key.select("stratum", "stratum_size").unique().iter_rows())
    h_fields, h_elem = human(args.labels)
    names = [p.stem.removeprefix("annotations_sample").strip("_") or "qwen3-8b" for p in args.models]

    result = {"labels": str(args.labels), "models": dict(zip(names, map(str, args.models), strict=True)),
              "strata": sizes, "elements": {}, "elements_reworded": {}, "fields": {}}
    elem = h_elem.join(key.select("item", "stratum"), on="item")
    fields = h_fields.join(key.select("item", "stratum"), on="item")
    for name, path in zip(names, args.models, strict=True):
        m_fields, m_elem = model(path, name)
        elem = elem.join(m_elem, on=["item", "j"], how="left")
        fields = fields.join(m_fields, on="item", how="left")

    reworded = pl.col("element").is_in(list(OLD_WORDING))
    for name in names:
        e = elem.with_columns((pl.col("human") == pl.col(name)).alias("ok"))
        result["elements"][name] = weighted(e.filter(~reworded), "ok", sizes) | {"n": e.filter(~reworded).height}
        rw = e.filter(reworded)
        result["elements_reworded"][name] = {"acc": round(rw["ok"].mean(), 3), "n": rw.height}
        result["fields"][name] = {}
        for f in FIELDS:
            sub = fields.filter(pl.col(f).is_not_null()).with_columns((pl.col(f) == pl.col(f"{f}_{name}")).alias("ok"))
            result["fields"][name][f] = weighted(sub, "ok", sizes) | {"n": sub.height}

    # The element calls the models got wrong, for reading.
    best = names[-1]
    misses = elem.filter(~reworded & (pl.col("human") != pl.col(best))).sort("item")
    result["misses_" + best] = misses.select("item", "element", "human", *names).to_dicts()

    out = pathlib.Path(__file__).with_suffix(".json")
    out.write_text(json.dumps(result, indent=2) + "\n")

    rows = [{"field": "elements", **{n: result["elements"][n]["sample_estimate"] for n in names}}]
    rows += [{"field": "elements (reworded, old wording)", **{n: result["elements_reworded"][n]["acc"] for n in names}}]
    rows += [{"field": f, **{n: result["fields"][n][f]["sample_estimate"] for n in names}} for f in FIELDS]
    with pl.Config(tbl_rows=-1, tbl_hide_dataframe_shape=True):
        print("accuracy against the hand labels, weighted to the 200-item sample")
        print(pl.DataFrame(rows))
    print(f"\n{misses.height} element misses by {best} -> {out}")


if __name__ == "__main__":
    main()
