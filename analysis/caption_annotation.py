#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "polars>=1.0",
#   "numpy>=2.0",
#   "matplotlib>=3.9",
# ]
# ///
"""Annotate a sample of captions for content (TASK-116 AC#1 and AC#2, GPU then CPU)

`annotation_pilot.py` tried a schema on 120 captions with Gemma4 read as text
only. It filled the plain fields and failed on the structured ones: objects as
name-and-count pairs, relations, and a medium it named where the caption gave
none. This is the schema with those taken out, run on a sample of both
experiments that is spaced evenly in the logarithm of the text state, since
that is how memory falls.

The schema: objects as nouns, colour words, the setting, indoors or not, the
caption's own word for the kind of image, whether there are people and their
number, gender and age as the caption states them, and the caption's own
evaluative words. Skin tone is left out: captions state it too rarely to
describe (`annotation_pilot.json`).

    sample    every run of the panel (01a09e21) at text states 0, 1, 2, 5, 10,
              20, 50, 100 and 149, and every run of the long follow-up
              (01a10613) at those up to 100 and at 150, 250, 400, 650 and 999

`run` annotates the sample, a batch at a time, and can be stopped and started
again. `people` writes a sheet of 100 of the sampled captions for hand
labelling, weighted toward the two captioners the pilot found hardest
(JoyCaption and Gemma4); the annotator is not to be relied on for a field
until it has been checked against those labels. `summarise` reports how often
the replies are usable and each field filled, how far the lists are grounded
in the caption's words, and, once a labelled sheet exists, agreement with it
field by field.

    venv=_build/dev/snex/projects/Elixir.PanicTda.Models.PythonInterpreter/venv
    $venv/bin/python analysis/caption_annotation.py run
    ./analysis/caption_annotation.py people
    ./analysis/caption_annotation.py summarise

`run` writes output/caption_annotation/annotations.jsonl (untracked), one
line per distinct caption. Results -> analysis/caption_annotation.json; the
sheet for people is analysis/caption_annotation/for_people.json.
"""

import argparse
import json
import pathlib
import random
import re
import sqlite3
import sys
import time

HERE = pathlib.Path(__file__).parent
DB = (HERE.parent / "priv" / "panic_tda_dev.db").resolve()
RAW = HERE.parent / "output" / "caption_annotation" / "annotations.jsonl"
OUT = pathlib.Path(__file__).with_suffix(".json")
KEPT = pathlib.Path(__file__).with_suffix("")

ANNOTATOR = "Gemma4"
COMMON_STATES = (0, 1, 2, 5, 10, 20, 50, 100)
SAMPLE = {
    "01a09e21": (*COMMON_STATES, 149),
    "01a10613": (*COMMON_STATES, 150, 250, 400, 650, 999),
}
BATCH = 8
MAX_NEW_TOKENS = 400
SEED = 0
FOR_PEOPLE = {"JoyCaption": 35, "Gemma4": 35, "Moondream3": 15, "Qwen25VL": 15}
KEYS = ("objects", "colours", "setting", "indoors", "medium", "people", "evaluative")
PEOPLE_KEYS = ("present", "count", "gender", "age")
LISTS = ("objects", "colours", "evaluative")

INSTRUCTION = """\
You annotate one image caption. Use only what the caption says and do not guess.
Reply with one JSON object and nothing else. Its keys:

"objects": a list of the distinct physical things the caption mentions, each as a \
singular noun in the caption's own words, most prominent first, at most 12.
"colours": a list of the colour words the caption uses.
"setting": the place the caption describes, in a few of its own words, or null.
"indoors": true, false, or null if the caption does not say.
"medium": the caption's own word for the kind of image, such as "photograph", \
"painting" or "illustration", or null if the caption does not name one.
"people": {"present": true or false; "count": an integer, or null if the caption \
gives no number; "gender": a list drawn from "man", "woman", "unstated"; "age": a \
list drawn from "child", "young adult", "adult", "older adult", "unstated"}.
"evaluative": a list of the evaluative or intensity words the caption uses, such \
as dramatic, vibrant, striking or powerful, in its own words; empty if none.

Caption:
<<<
{caption}
>>>"""


def sampled() -> list[dict]:
    """Every sampled caption with where it comes from."""
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=60)
    rows = []
    for experiment, states in SAMPLE.items():
        wanted = {2 * t + 1: t for t in states}
        marks = ",".join("?" * len(wanted))
        for run_id, network, prompt, run_number in con.execute(
            "select id, network, initial_prompt, run_number from runs "
            "where experiment_id like ? order by network, initial_prompt, run_number",
            (experiment + "%",),
        ).fetchall():
            for sn, caption in con.execute(
                "select sequence_number, output_text from invocations where run_id = ? "
                f"and sequence_number in ({marks}) order by sequence_number",
                (run_id, *wanted),
            ):
                rows.append(
                    {
                        "experiment": experiment,
                        "network": json.loads(network),
                        "prompt": prompt,
                        "run": run_number,
                        "text_state": wanted[sn],
                        "caption": caption,
                    }
                )
    return rows


def done() -> dict[str, str]:
    if not RAW.exists():
        return {}
    lines = (json.loads(line) for line in RAW.read_text().splitlines() if line)
    return {row["caption"]: row["reply"] for row in lines}


def run() -> None:
    import torch

    sys.path.insert(0, str(HERE.parent / "priv" / "python"))
    import panic_models as pm

    have = done()
    todo = sorted({r["caption"] for r in sampled()} - set(have), key=len)
    print(f"{len(have)} done, {len(todo)} to annotate", flush=True)
    pm.setup()
    pm.load_model(ANNOTATOR)
    # the pipeline only calls this model with an image, so its text-only use
    # goes to the loaded model and processor directly
    loaded = pm._models[ANNOTATOR]
    model, processor = loaded["model"], loaded["processor"]

    def annotate(captions: list[str]) -> list[str]:
        messages = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": INSTRUCTION.replace("{caption}", c)}
                    ],
                }
            ]
            for c in captions
        ]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            padding=True,
        ).to(model.device)
        start = inputs["input_ids"].shape[1]
        with torch.no_grad():
            ids = model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False
            )
        return [
            s.strip()
            for s in processor.batch_decode(ids[:, start:], skip_special_tokens=True)
        ]

    RAW.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with RAW.open("a") as out:
        # captions of like length share a batch, which keeps the padding short
        for lo in range(0, len(todo), BATCH):
            chunk = todo[lo : lo + BATCH]
            for caption, reply in zip(chunk, annotate(chunk), strict=True):
                out.write(json.dumps({"caption": caption, "reply": reply}) + "\n")
            out.flush()
            if (lo // BATCH) % 25 == 0:
                per = (time.time() - t0) / (lo + len(chunk))
                print(f"{lo + len(chunk)}/{len(todo)}, {per:.2f} s a caption", flush=True)  # fmt: skip
    pm.unload_all_models()


def people() -> None:
    """A sheet of sampled captions for hand labelling, blank in every field."""
    rng = random.Random(SEED)
    rows = sampled()
    sheet = []
    for captioner, n in FOR_PEOPLE.items():
        mine = [r for r in rows if r["network"][1] == captioner]
        seen: set[str] = set()
        for row in rng.sample(mine, len(mine)):
            if row["caption"] in seen or len(seen) == n:
                continue
            seen.add(row["caption"])
            sheet.append(
                {
                    "captioner": captioner,
                    "caption": row["caption"],
                    "objects": None,
                    "colours": None,
                    "setting": None,
                    "indoors": None,
                    "medium": None,
                    "people": {k: None for k in PEOPLE_KEYS},
                    "evaluative": None,
                }
            )
    rng.shuffle(sheet)
    KEPT.mkdir(exist_ok=True)
    (KEPT / "for_people.json").write_text(
        json.dumps({"instruction": INSTRUCTION, "captions": sheet}, indent=1) + "\n"
    )
    print(f"{len(sheet)} captions -> {KEPT / 'for_people.json'}")


def parse(reply: str) -> dict | None:
    """The reply as an object, allowing a code fence around it."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", reply.strip())
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def usable(a: dict | None) -> bool:
    return (
        a is not None
        and all(k in a for k in KEYS)
        and isinstance(a["people"], dict)
        and all(k in a["people"] for k in PEOPLE_KEYS)
        and all(
            isinstance(a[k], list) and all(isinstance(v, str) for v in a[k])
            for k in LISTS
        )
    )


def share(flags: list) -> float | None:
    return sum(bool(f) for f in flags) / len(flags) if flags else None


def bag(values: list[str]) -> frozenset[str]:
    import caption_words as lexical

    return (
        frozenset().union(*(lexical.words(v) for v in values))
        if values
        else frozenset()
    )


def agreement(mine: dict, theirs: dict) -> dict:
    """One caption's annotation against a label for it, field by field."""
    out = {}
    for key in LISTS:
        a, b = bag(mine[key]), bag(theirs[key] or [])
        out[key] = len(a & b) / len(a | b) if a | b else 1.0
    for key in ("indoors", "medium"):
        out[key] = float(mine[key] == theirs[key])
    out["setting"] = float((mine["setting"] is None) == (theirs["setting"] is None))
    for key in ("present", "count"):
        out[f"people {key}"] = float(mine["people"][key] == theirs["people"][key])
    for key in ("gender", "age"):
        out[f"people {key}"] = float(
            set(mine["people"][key] or []) == set(theirs["people"][key] or [])
        )
    return out


def summarise() -> None:
    import caption_words as lexical

    replies = done()
    rows = [r for r in sampled() if r["caption"] in replies]
    for row in rows:
        row["annotation"] = parse(replies[row["caption"]])
        row["words"] = lexical.words(row["caption"])
    good = [r for r in rows if usable(r["annotation"])]
    captioners = sorted({r["network"][1] for r in rows})

    def by_captioner(value, among=good) -> dict:
        return {c: share([value(r) for r in among if r["network"][1] == c]) for c in captioners}  # fmt: skip

    def grounded(key: str) -> float | None:
        return share(
            [
                bool(lexical.words(v) & r["words"])
                for r in good
                for v in r["annotation"][key]
            ]
        )

    result = {
        "annotator": "google/gemma-4-E4B-it, text only, greedy",
        "instruction": INSTRUCTION,
        "sample": {e: list(s) for e, s in SAMPLE.items()},
        "captions_sampled": len(sampled()),
        "captions_annotated": len(rows),
        "distinct_captions_annotated": len(replies),
        "replies_that_parse": share([r["annotation"] is not None for r in rows]),
        "replies_usable": len(good) / max(1, len(rows)),
        "replies_usable_by_captioner": by_captioner(
            lambda r: usable(r["annotation"]), rows
        ),
        "grounded_in_the_captions_words": {k: grounded(k) for k in LISTS},
        "medium_named_where_the_caption_has_no_medium_word": share(
            [
                r["annotation"]["medium"] is not None
                for r in good
                if not r["words"] & lexical.KINDS["medium and style"]
            ]
        ),
        "against_the_words": {
            "anyone_agrees": share(
                [
                    bool(r["annotation"]["people"]["present"])
                    == bool(r["words"] & lexical.KINDS["people"])
                    for r in good
                ]
            ),
            "a_man_agrees": share(
                [
                    ("man" in (r["annotation"]["people"]["gender"] or []))
                    == bool(r["words"] & lexical.MALE)
                    for r in good
                ]
            ),
            "a_woman_agrees": share(
                [
                    ("woman" in (r["annotation"]["people"]["gender"] or []))
                    == bool(r["words"] & lexical.FEMALE)
                    for r in good
                ]
            ),
        },
        "filled_by_captioner": {
            "objects_per_caption": {
                c: sum(
                    len(r["annotation"]["objects"])
                    for r in good
                    if r["network"][1] == c
                )
                / max(1, sum(r["network"][1] == c for r in good))
                for c in captioners
            },
            "setting": by_captioner(lambda r: r["annotation"]["setting"] is not None),
            "indoors": by_captioner(lambda r: r["annotation"]["indoors"] is not None),
            "medium": by_captioner(lambda r: r["annotation"]["medium"] is not None),
            "people_present": by_captioner(
                lambda r: bool(r["annotation"]["people"]["present"])
            ),
            "any_evaluative_word": by_captioner(
                lambda r: bool(r["annotation"]["evaluative"])
            ),
        },
    }
    for name in ("for_people", "by_a_second_model"):
        labelled = KEPT / f"{name}.json"
        if not labelled.exists():
            continue
        scores: dict[str, list[float]] = {}
        compared = 0
        for label in json.loads(labelled.read_text())["captions"]:
            mine = parse(replies.get(label["caption"], ""))
            if label["objects"] is None or not usable(mine):
                continue
            compared += 1
            for key, value in agreement(mine, label).items():
                scores.setdefault(key, []).append(value)
        result[f"agreement_with_{name}"] = {
            "captions_compared": compared,
            "by_field": {k: sum(v) / len(v) for k, v in scores.items()},
        }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "instruction"}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "people", "summarise"))
    args = parser.parse_args()
    {"run": run, "people": people, "summarise": summarise}[args.command]()


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main()
