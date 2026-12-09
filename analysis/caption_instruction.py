#!/usr/bin/env python
"""Which instruction gives Gemma4 shorter captions? (TASK-113 pilot, GPU)

The caption-length arm changes how long a caption is by changing what the
captioner is asked, never by a token ceiling: captions cut off mid-sentence
took larger steps (decision-01). This tries each candidate instruction on
stored images before an arm is run with it.

Eighty images of the long follow-up's Flux2Klein + Gemma4 runs (01a10613): the
first image of each of the 40 runs and the one at text state 500. Each is
captioned under every instruction, greedily, in the batches the engine uses.
Reported per instruction: the caption's length in words, whether it ends at a
sentence end, whether it is laid out with markdown headings or bullets, how far
it is from the caption the default instruction gives the same image, and the
time per caption.

    venv=_build/dev/snex/projects/Elixir.PanicTda.Models.PythonInterpreter/venv
    $venv/bin/python analysis/caption_instruction.py

Captions are kept in output/caption_instruction/ (untracked). Results ->
analysis/caption_instruction.json.
"""

import base64
import json
import pathlib
import sqlite3
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "priv" / "python"))

OUT = pathlib.Path(__file__).with_suffix(".json")
RAW = HERE.parent / "output" / "caption_instruction"
DB = (HERE.parent / "priv" / "panic_tda_dev.db").resolve()

EXPERIMENT = "01a10613"
GENERATOR, CAPTIONER, EMBEDDER = "Flux2Klein", "Gemma4", "Qwen3Embed"
STATES = (0, 500)
DEFAULT = "Describe this image."
INSTRUCTIONS = (
    DEFAULT,
    "Describe this image in about 100 words.",
    "Describe this image in about 50 words.",
    "Describe this image in three sentences.",
    "Describe this image in two sentences.",
    "Describe this image in one sentence.",
    "Describe this image briefly.",
)
SENTENCE_ENDS = (".", "!", "?", '."', ".'", ".”")
# bold headings and bullet lists
MARKUP = ("**", "\n*", "\n-")


def stored_images() -> list[bytes]:
    """The runs' images at `STATES`, ordered by state, prompt and run."""
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=60)
    network = json.dumps([GENERATOR, CAPTIONER], separators=(",", ":"))
    return [
        image
        for state in STATES
        for (image,) in con.execute(
            "select i.output_image from runs r join invocations i on i.run_id = r.id "
            "where r.experiment_id like ? and r.network = ? and i.sequence_number = ? "
            "order by r.initial_prompt, r.run_number",
            (EXPERIMENT + "%", network, 2 * state),
        )
    ]


def spread(values: np.ndarray) -> dict:
    lo, mid, hi = np.quantile(values, [0.1, 0.5, 0.9])
    return {
        "median": float(mid),
        "tenth": float(lo),
        "ninetieth": float(hi),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def main() -> None:
    import panic_models as pm

    images = [base64.b64encode(image).decode() for image in stored_images()]
    pm.setup()
    pm.load_model(CAPTIONER)
    pm.swap_to_gpu(CAPTIONER)
    captions, seconds = {}, {}
    for instruction in INSTRUCTIONS:
        pm.set_i2t_instruction(None if instruction == DEFAULT else instruction)
        t0 = time.time()
        captions[instruction] = pm.invoke_i2t_batch(CAPTIONER, images)
        seconds[instruction] = (time.time() - t0) / len(images)
        print(f"{instruction!r}: {seconds[instruction]:.2f} s a caption", flush=True)
    pm.set_i2t_instruction(None)
    pm.unload_all_models()
    pm.load_model(EMBEDDER)
    vectors = {
        instruction: np.stack(
            [
                np.frombuffer(base64.b64decode(b), dtype=np.float32)
                for b in pm.embed_text(EMBEDDER, texts)
            ]
        ).astype(np.float64)
        for instruction, texts in captions.items()
    }
    pm.unload_all_models()
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / "captions.json").write_text(json.dumps(captions, indent=1))

    def unit(x: np.ndarray) -> np.ndarray:
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    base = unit(vectors[DEFAULT])
    words = {k: np.array([len(c.split()) for c in v]) for k, v in captions.items()}
    # two different images under the default instruction, for scale
    other = 1.0 - np.einsum("id,id->i", base, np.roll(base, 1, axis=0))
    result = {
        "experiment": EXPERIMENT,
        "network": [GENERATOR, CAPTIONER],
        "images": len(images),
        "states": list(STATES),
        "default_instruction": DEFAULT,
        "distance_between_two_images_default_captions": spread(other),
        "by_instruction": {
            instruction: {
                "words": spread(words[instruction]),
                "words_over_default_median": float(
                    np.median(words[instruction]) / np.median(words[DEFAULT])
                ),
                "ends_at_a_sentence_end": float(
                    np.mean(
                        [
                            # a closing sentence set in bold still ends one
                            c.rstrip().rstrip("*").endswith(SENTENCE_ENDS)
                            for c in captions[instruction]
                        ]
                    )
                ),
                "laid_out_with_markdown": float(
                    np.mean(
                        [any(m in c for m in MARKUP) for c in captions[instruction]]
                    )
                ),
                "distance_to_default_caption_of_the_image": spread(
                    1.0 - np.einsum("id,id->i", base, unit(vectors[instruction]))
                ),
                "seconds_per_caption": seconds[instruction],
            }
            for instruction in INSTRUCTIONS
        },
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    for instruction, r in result["by_instruction"].items():
        w = r["words"]
        print(
            f"{instruction!r}: {w['median']:.0f} words ({w['tenth']:.0f}-{w['ninetieth']:.0f}), "
            f"{r['ends_at_a_sentence_end']:.0%} end a sentence, "
            f"{r['distance_to_default_caption_of_the_image']['median']:.3f} from the default"
        )


if __name__ == "__main__":
    main()
