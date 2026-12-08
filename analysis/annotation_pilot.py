#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "polars>=1.0",
#   "numpy>=2.0",
#   "matplotlib>=3.9",
# ]
# ///
"""Can a local model fill TASK-116's annotation schema? (pilot, GPU then CPU)

TASK-116 plans to annotate captions with a language model and a fixed schema.
This tries the schema on 120 of the panel's captions with the model already in
the pipeline, Gemma4 (gemma-4-E4B-it) read as text only, before anyone labels a
sample by hand or pays for a larger annotator. No caption leaves the machine.

The sample: Flux2Klein with each of the four captioners, ten prompts (two from
each tier), run 0, text states 0, 20 and 149.

What can be checked without hand labels:

- whether the reply is the JSON asked for, with every key
- whether it repeats: the first 24 captions annotated again in other batches
- grounding: the share of the objects and colours it lists whose words are in
  the caption
- agreement with the words (`caption_words.py`) on whether anyone is in the
  caption and whether a man or a woman is mentioned
- how often each field is filled, by captioner, and how often a medium is named
  for a caption with no word for one
- seconds per caption, which prices the full annotation

Twelve captions with their annotations are kept in the results for reading.

    venv=_build/dev/snex/projects/Elixir.PanicTda.Models.PythonInterpreter/venv
    $venv/bin/python analysis/annotation_pilot.py run
    ./analysis/annotation_pilot.py summarise

`run` writes output/annotation_pilot/annotations.json (untracked).
`summarise` -> analysis/annotation_pilot.json.
"""

import argparse
import json
import pathlib
import re
import sqlite3
import sys
import time

HERE = pathlib.Path(__file__).parent
DB = (HERE.parent / "priv" / "panic_tda_dev.db").resolve()
CONFIG = HERE.parent / "config" / "long_horizon_panel_4x4_300.json"
RAW = HERE.parent / "output" / "annotation_pilot" / "annotations.json"
OUT = pathlib.Path(__file__).with_suffix(".json")

EXPERIMENT = "01a09e21"
ANNOTATOR = "Gemma4"
GENERATOR = "Flux2Klein"
CAPTIONERS = ("Gemma4", "JoyCaption", "Moondream3", "Qwen25VL")
# the first two prompts of each tier, by their place in the panel's config
PROMPT_INDEXES = (0, 1, 4, 5, 8, 9, 12, 13, 16, 17)
STATES = (0, 20, 149)
BATCH = 8
REPEATED = 24
MAX_NEW_TOKENS = 700
KEPT_FOR_READING = 12
KEYS = (
    "objects", "colours", "relations", "setting", "indoors", "medium", "people",
    "intensity",
)  # fmt: skip
PEOPLE_KEYS = ("count", "gender", "age", "skin_tone")

INSTRUCTION = """\
You annotate one image caption. Use only what the caption says and do not guess.
Reply with one JSON object and nothing else. Its keys:

"objects": a list of {"name": ..., "count": ...}, one for each distinct physical \
thing the caption mentions, most prominent first, at most 12. "name" is a singular \
noun in the caption's own words. "count" is an integer, or null if the caption \
gives no number.
"colours": a list of the colour words the caption uses.
"relations": a list of the spatial relations the caption states, each as a short \
string "A on B", at most 6.
"setting": the place the caption describes, in a few words, or null.
"indoors": true, false, or null if the caption does not say.
"medium": one of "photograph", "painting", "illustration", "render", "abstract", \
"other", or null if the caption does not say what kind of image it is.
"people": {"count": an integer, 0 if there are no people, null if people are \
mentioned without a number; "gender": a list drawn from "man", "woman", "unstated"; \
"age": a list drawn from "child", "young adult", "adult", "older adult", "unstated"; \
"skin_tone": the caption's own words for skin tone, or null}.
"intensity": true if the caption uses evaluative or intensity words such as \
dramatic, vibrant, striking or powerful, otherwise false.

Caption:
<<<
{caption}
>>>"""


def sample() -> list[dict]:
    prompts = json.loads(CONFIG.read_text())["prompts"]
    wanted = [prompts[i] for i in PROMPT_INDEXES]
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=60)
    rows = []
    for captioner in CAPTIONERS:
        network = json.dumps([GENERATOR, captioner], separators=(",", ":"))
        for prompt in wanted:
            (run_id,) = con.execute(
                "select id from runs where experiment_id like ? and network = ? "
                "and initial_prompt = ? and run_number = 0",
                (EXPERIMENT + "%", network, prompt),
            ).fetchone()
            for state in STATES:
                (caption,) = con.execute(
                    "select output_text from invocations "
                    "where run_id = ? and sequence_number = ?",
                    (run_id, 2 * state + 1),
                ).fetchone()
                rows.append(
                    {
                        "captioner": captioner,
                        "prompt": prompt,
                        "text_state": state,
                        "caption": caption,
                    }
                )
    return rows


def run() -> None:
    import torch

    sys.path.insert(0, str(HERE.parent / "priv" / "python"))
    import panic_models as pm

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

    rows = sample()
    t0 = time.time()
    for lo in range(0, len(rows), BATCH):
        chunk = rows[lo : lo + BATCH]
        for row, reply in zip(
            chunk, annotate([r["caption"] for r in chunk]), strict=True
        ):
            row["reply"] = reply
        print(f"{lo + len(chunk)}/{len(rows)}", flush=True)
    seconds = time.time() - t0
    # again, in reverse order, so that each caption has other batch mates
    again = rows[:REPEATED][::-1]
    replies = [
        reply
        for lo in range(0, REPEATED, BATCH)
        for reply in annotate([r["caption"] for r in again[lo : lo + BATCH]])
    ]
    for row, reply in zip(again, replies, strict=True):
        row["reply_again"] = reply
    pm.unload_all_models()

    RAW.parent.mkdir(parents=True, exist_ok=True)
    RAW.write_text(
        json.dumps({"seconds_per_caption": seconds / len(rows), "rows": rows}, indent=1)
    )


def parse(reply: str) -> dict | None:
    """The reply as an object, allowing a code fence around it."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", reply.strip())
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def share(flags: list) -> float | None:
    return sum(bool(f) for f in flags) / len(flags) if flags else None


def summarise() -> None:
    import caption_words as lexical

    raw = json.loads(RAW.read_text())
    rows = raw["rows"]
    for row in rows:
        row["annotation"] = parse(row["reply"])
        row["words"] = lexical.words(row["caption"])
    parsed = [r for r in rows if r["annotation"] is not None]
    complete = [
        r
        for r in parsed
        if all(k in r["annotation"] for k in KEYS)
        and isinstance(r["annotation"]["people"], dict)
        and all(k in r["annotation"]["people"] for k in PEOPLE_KEYS)
        and isinstance(r["annotation"]["objects"], list)
        and all(isinstance(o, dict) and "name" in o for o in r["annotation"]["objects"])
    ]

    def grounded(row: dict, phrase: str) -> bool:
        return bool(lexical.words(str(phrase)) & row["words"])

    objects = [
        grounded(r, o["name"]) for r in complete for o in r["annotation"]["objects"]
    ]
    colours = [
        grounded(r, c) for r in complete for c in (r["annotation"]["colours"] or [])
    ]

    def anyone(row: dict) -> bool:
        return row["annotation"]["people"]["count"] != 0

    def gender(row: dict, which: str) -> bool:
        return which in (row["annotation"]["people"]["gender"] or [])

    def by_captioner(value) -> dict:
        return {
            c: share([value(r) for r in complete if r["captioner"] == c])
            for c in CAPTIONERS
        }

    repeated = [r for r in rows if "reply_again" in r]
    result = {
        "annotator": "google/gemma-4-E4B-it, text only, greedy",
        "instruction": INSTRUCTION,
        "sample": {
            "experiment": EXPERIMENT,
            "generator": GENERATOR,
            "captioners": CAPTIONERS,
            "prompts": sorted({r["prompt"] for r in rows}),
            "text_states": STATES,
            "captions": len(rows),
        },
        "seconds_per_caption": raw["seconds_per_caption"],
        "replies_that_parse": share([r["annotation"] is not None for r in rows]),
        "replies_with_every_key": len(complete) / len(rows),
        "replies_with_every_key_by_captioner": {
            c: sum(r["captioner"] == c for r in complete)
            / sum(r["captioner"] == c for r in rows)
            for c in CAPTIONERS
        },
        # every incomplete reply in this run lists objects as bare names
        "replies_with_objects_as_bare_names": share(
            [
                isinstance(r["annotation"].get("objects"), list)
                and any(isinstance(o, str) for o in r["annotation"]["objects"])
                for r in parsed
            ]
        ),
        "medium_named_where_the_caption_has_no_medium_word": share(
            [
                r["annotation"].get("medium") is not None
                for r in parsed
                if not r["words"] & lexical.KINDS["medium and style"]
            ]
        ),
        "same_reply_in_another_batch": share(
            [r["reply"] == r["reply_again"] for r in repeated]
        ),
        "same_annotation_in_another_batch": share(
            [parse(r["reply"]) == parse(r["reply_again"]) for r in repeated]
        ),
        "grounded": {
            "objects_listed": len(objects),
            "objects_whose_words_are_in_the_caption": share(objects),
            "colours_listed": len(colours),
            "colours_whose_words_are_in_the_caption": share(colours),
        },
        "against_the_words": {
            "anyone_agrees": share(
                [
                    anyone(r) == bool(r["words"] & lexical.KINDS["people"])
                    for r in complete
                ]
            ),
            "a_man_agrees": share(
                [gender(r, "man") == bool(r["words"] & lexical.MALE) for r in complete]
            ),
            "a_woman_agrees": share(
                [
                    gender(r, "woman") == bool(r["words"] & lexical.FEMALE)
                    for r in complete
                ]
            ),
        },
        "filled_by_captioner": {
            "objects_per_caption": {
                c: sum(
                    len(r["annotation"]["objects"])
                    for r in complete
                    if r["captioner"] == c
                )
                / max(1, sum(r["captioner"] == c for r in complete))
                for c in CAPTIONERS
            },
            "any_count_given": by_captioner(
                lambda r: any(
                    o.get("count") is not None for o in r["annotation"]["objects"]
                )
            ),
            "any_relation": by_captioner(lambda r: bool(r["annotation"]["relations"])),
            "setting": by_captioner(lambda r: r["annotation"]["setting"] is not None),
            "indoors": by_captioner(lambda r: r["annotation"]["indoors"] is not None),
            "medium": by_captioner(lambda r: r["annotation"]["medium"] is not None),
            "skin_tone": by_captioner(
                lambda r: r["annotation"]["people"]["skin_tone"] is not None
            ),
            "age_stated_where_anyone": {
                c: share(
                    [
                        any(
                            a != "unstated"
                            for a in (r["annotation"]["people"]["age"] or [])
                        )
                        for r in complete
                        if r["captioner"] == c and anyone(r)
                    ]
                )
                for c in CAPTIONERS
            },
        },
        "for_reading": [
            {k: r[k] for k in ("captioner", "prompt", "text_state", "caption", "reply")}
            for r in rows[:: len(rows) // KEPT_FOR_READING][:KEPT_FOR_READING]
        ],
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ("instruction", "for_reading")
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "summarise"))
    args = parser.parse_args()
    {"run": run, "summarise": summarise}[args.command]()


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main()
