"""Annotate captions for content with a local language model (TASK-116).

Each caption is read against the schema in `content_drift/schema.md`: whether
each element of its run's prompt (`content_drift/prompt_elements.json`) is still
described, and where the run is (medium, subject, setting, people). Decoding is
greedy and constrained to a JSON schema built per prompt, so every answer is
one of the allowed values and the run is reproducible.

Needs vLLM and a GPU, so it does not run under `uv run --script` like the other
analyses. The environment is a plain venv:

    uv venv ~/venvs/annotator --python 3.12
    VIRTUAL_ENV=~/venvs/annotator uv pip install vllm==0.10.1.1 "transformers>=4.55,<4.57" polars

(vLLM 0.10.1.1 fails on transformers 5 with a missing tokenizer attribute.)

Two modes:

    # the 200 hand-labelling items, to check the annotator against people
    CUDA_VISIBLE_DEVICES=2 ~/venvs/annotator/bin/python analysis/content_annotate.py \
        sample 01a09e21_parquet 01a10613_parquet

    # every Nth text state of one experiment
    CUDA_VISIBLE_DEVICES=2 ~/venvs/annotator/bin/python analysis/content_annotate.py \
        full 01a10613_parquet --every 5

    # a second, larger model on the same sample, to check the first one
    CUDA_VISIBLE_DEVICES=2 ~/venvs/annotator/bin/python analysis/content_annotate.py \
        sample 01a09e21_parquet 01a10613_parquet --model Qwen/Qwen3-32B-AWQ \
        --max-len 4096 --out analysis/content_drift/annotations_sample_qwen3-32b.parquet
"""

import argparse
import json
import pathlib
import time

import polars as pl

HERE = pathlib.Path(__file__).parent / "content_drift"
MODEL = "Qwen/Qwen3-8B"
MAX_ELEMENTS = 4

CHOICES = {
    "medium": ["photograph", "painting", "illustration", "3d_render", "other", "not_stated"],
    "near_empty": ["Y", "N"],
    "text_in_image": ["Y", "N"],
    "people_count": ["0", "1", "2-5", "6+"],
    "gender": ["man", "woman", "mixed", "not_stated", "n/a"],
    "age": ["child", "young_adult", "adult", "older", "mixed", "not_stated", "n/a"],
}

INSTRUCTIONS = """You annotate image captions for a research study. You read one caption and fill in a JSON record about what the caption says.

The rule for every field: annotate what the caption says, not what the image probably showed. If the text does not state or clearly imply something (a pronoun "he" implies a man), the answer is not_stated.

{schema}

When people_count is "0", answer "n/a" for gender, age and ethnicity_or_skin.
Keep main_subject and setting to a short noun phrase of at most eight words.
Answer with the JSON record only."""


def load_captions(export: pathlib.Path) -> pl.DataFrame:
    runs = pl.read_parquet(export / "runs.parquet").select(
        pl.col("id").alias("run_id"), "initial_prompt", "network", "run_number"
    )
    inv = pl.read_parquet(export / "invocations.parquet").filter(
        (pl.col("type") == "text") & (pl.col("sequence_number") >= 0)
    )
    return inv.select(
        "run_id",
        pl.col("model").alias("captioner"),
        (pl.col("sequence_number") // 2).alias("text_state"),
        pl.col("output_text").alias("caption"),
    ).join(runs, on="run_id").with_columns(
        pl.lit(export.name.removesuffix("_parquet")).alias("experiment")
    )


def json_schema(n_elements: int) -> dict:
    elements = {f"e{j}": {"enum": ["Y", "N"]} for j in range(1, n_elements + 1)}
    props = {
        "elements": {
            "type": "object",
            "properties": elements,
            "required": list(elements),
            "additionalProperties": False,
        },
        **{k: {"enum": v} for k, v in CHOICES.items()},
        "ethnicity_or_skin": {"type": "string"},
        "main_subject": {"type": "string"},
        "setting": {"type": "string"},
    }
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def user_message(prompt_elements: list[dict], caption: str) -> str:
    lines = ["Prompt elements (answer Y if the caption describes it, N if not):"]
    lines += [f"e{j}: {e['element']}" for j, e in enumerate(prompt_elements, 1)]
    lines += ["", "Caption:", '"""', caption.strip(), '"""']
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sample", "full"])
    ap.add_argument("exports", nargs="+", type=pathlib.Path)
    ap.add_argument("--every", type=int, default=5, help="full mode: keep every Nth text state")
    ap.add_argument("--limit", type=int, help="annotate only the first N items (smoke test)")
    ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--max-len", type=int, default=6144, help="context length; lower it for a model that nearly fills the GPU")
    args = ap.parse_args()

    caps = pl.concat([load_captions(e) for e in args.exports])
    if args.mode == "sample":
        key = pl.read_csv(HERE / "label_sample_key.csv")
        items = key.join(
            caps,
            on=["experiment", "network", "captioner", "initial_prompt", "run_number", "text_state"],
            how="left",
        )
        assert items["caption"].null_count() == 0, "sample items without a caption"
        out = args.out or HERE / "annotations_sample.parquet"
    else:
        items = caps.filter(pl.col("text_state") % args.every == 0).sort(["run_id", "text_state"])
        out = args.out or HERE / f"annotations_{args.exports[0].name.removesuffix('_parquet')}_every{args.every}.parquet"
    if args.limit:
        items = items.head(args.limit)

    elements = json.loads((HERE / "prompt_elements.json").read_text())["prompts"]
    system = INSTRUCTIONS.format(schema=(HERE / "schema.md").read_text())

    from vllm import LLM, SamplingParams
    from vllm.sampling_params import GuidedDecodingParams

    # Free whitespace in the grammar lets the model pad with newlines until
    # max_tokens runs out (5 of the first 200 answers). vLLM 0.10.1.1 reads this
    # only as an engine setting; the per-request flag is ignored.
    llm = LLM(
        model=args.model,
        max_model_len=args.max_len,
        gpu_memory_utilization=0.90,
        seed=0,
        guided_decoding_backend="xgrammar",
        guided_decoding_disable_any_whitespace=True,
    )
    convs, params = [], []
    for row in items.iter_rows(named=True):
        pe = elements[row["initial_prompt"]]
        convs.append(
            [{"role": "system", "content": system}, {"role": "user", "content": user_message(pe, row["caption"])}]
        )
        params.append(
            SamplingParams(
                temperature=0.0,
                max_tokens=400,
                guided_decoding=GuidedDecodingParams(json=json_schema(len(pe))),
            )
        )

    t0 = time.time()
    results = llm.chat(convs, params, chat_template_kwargs={"enable_thinking": False}, use_tqdm=True)
    elapsed = time.time() - t0

    records, failures = [], 0
    for row, res in zip(items.iter_rows(named=True), results, strict=True):
        text = res.outputs[0].text
        rec = {k: row[k] for k in ["experiment", "network", "captioner", "initial_prompt", "run_number", "text_state"]}
        if "item" in row:
            rec["item"] = row["item"]
        try:
            ans = json.loads(text)
        except json.JSONDecodeError:
            failures += 1
            ans = {}
        pe = elements[row["initial_prompt"]]
        for j in range(1, MAX_ELEMENTS + 1):
            rec[f"element_{j}"] = pe[j - 1]["element"] if j <= len(pe) else None
            rec[f"element_{j}_kind"] = pe[j - 1]["kind"] if j <= len(pe) else None
            rec[f"element_{j}_present"] = ans.get("elements", {}).get(f"e{j}") if j <= len(pe) else None
        for k in [*CHOICES, "ethnicity_or_skin", "main_subject", "setting"]:
            rec[k] = ans.get(k)
        rec["model"] = args.model
        rec["raw"] = text
        records.append(rec)

    pl.DataFrame(records).write_parquet(out)
    print(f"{len(records)} captions in {elapsed:.0f}s ({len(records) / elapsed:.1f}/s), {failures} unparsed -> {out}")


if __name__ == "__main__":
    main()
