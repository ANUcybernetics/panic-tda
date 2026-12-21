#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "polars>=1.0",
#   "openpyxl>=3.1",
#   "fastexcel>=0.11",
# ]
# ///
"""Compare two annotations of the TASK-116 sample, field by field.

Either side can be a model's parquet (`content_annotate.py sample`) or the
hand-labelling sheet. For each categorical field it reports raw agreement and
Cohen's kappa; free-text fields are compared after lower-casing. Items where
the two disagree are listed in `content_drift/review_disagreements.csv`, and
the agreement table goes to `content_agreement.json` beside this script.

    ./analysis/content_agreement.py analysis/content_drift/annotations_sample.parquet \\
        analysis/content_drift/annotations_sample_qwen3-32b.parquet
"""

import argparse
import json
import pathlib

import polars as pl

HERE = pathlib.Path(__file__).parent / "content_drift"
ELEMENTS = [f"element_{j}_present" for j in range(1, 5)]
CATEGORICAL = ["medium", "near_empty", "text_in_image", "people_count", "gender", "age"]
FREE = ["ethnicity_or_skin", "main_subject", "setting"]


def load(path: pathlib.Path) -> pl.DataFrame:
    if path.suffix == ".xlsx":
        df = pl.read_excel(path, sheet_name="labels", infer_schema_length=0)
        df = df.filter(pl.col(ELEMENTS[0]).is_not_null() & (pl.col(ELEMENTS[0]) != ""))
    else:
        df = pl.read_parquet(path)
    df = df.select("item", *ELEMENTS, *CATEGORICAL, *FREE).with_columns(pl.all().cast(pl.Utf8))
    # When no people are described, the people fields mean nothing: n/a, blank
    # and not_stated are the same answer.
    none = pl.col("people_count") == "0"
    return df.with_columns(
        [pl.when(none).then(pl.lit("n/a")).otherwise(pl.col(c)).alias(c) for c in ["gender", "age", "ethnicity_or_skin"]]
    )


def kappa(a: pl.Series, b: pl.Series) -> float:
    n = len(a)
    po = (a == b).sum() / n
    pa, pb = a.value_counts(normalize=True), b.value_counts(normalize=True)
    pe = pa.join(pb, left_on=a.name, right_on=b.name, how="inner").select(
        (pl.col("proportion") * pl.col("proportion_right")).sum()
    ).item()
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a", type=pathlib.Path)
    ap.add_argument("b", type=pathlib.Path)
    ap.add_argument("--review", type=pathlib.Path, default=HERE / "review_disagreements.csv")
    args = ap.parse_args()

    a, b = load(args.a), load(args.b)
    both = a.join(b, on="item", suffix="_b")
    print(f"{len(both)} items in both\n")

    rows = []
    for f in ELEMENTS + CATEGORICAL + FREE:
        sub = both.filter(pl.col(f).is_not_null() & pl.col(f"{f}_b").is_not_null())
        x, y = sub[f], sub[f"{f}_b"].alias(f)
        if f in FREE:
            x, y = x.str.to_lowercase().str.strip_chars(" ."), y.str.to_lowercase().str.strip_chars(" .")
        rows.append(
            {
                "field": f,
                "n": len(sub),
                "agree": round(float((x == y).mean()), 3),
                "kappa": None if f in FREE else round(kappa(x, y.alias(x.name)), 3),
            }
        )
    with pl.Config(tbl_rows=-1):
        print(pl.DataFrame(rows))
    result = {"a": str(args.a), "b": str(args.b), "n_items": len(both), "fields": rows}

    # Free text rarely matches word for word, so only the fields with a fixed
    # set of answers decide which items go to review.
    caption = pl.read_excel(HERE / "label_sample.xlsx", sheet_name="labels", infer_schema_length=0).select(
        "item", "prompt", "caption"
    )
    out = []
    for r in both.iter_rows(named=True):
        diffs = [f"{f}: {r[f]} | {r[f + '_b']}" for f in ELEMENTS + CATEGORICAL if r[f] is not None and r[f + "_b"] is not None and r[f] != r[f + "_b"]]
        if diffs:
            out.append({"item": r["item"], "n_diff": len(diffs), "differences": "; ".join(diffs)})
    review = pl.DataFrame(out).join(caption, on="item", how="left").sort("item")
    review.write_csv(args.review)
    result["n_items_disagreeing"] = len(review)
    pathlib.Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"\n{len(review)} of {len(both)} items disagree on at least one fixed-choice field -> {args.review}")


if __name__ == "__main__":
    main()
