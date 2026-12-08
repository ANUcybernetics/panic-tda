#!/usr/bin/env python
"""Embed the panel's and the follow-up's captions with a second embedder (TASK-118, GPU)

Every distance in `drift-and-memory.md` is in Qwen3Embed's geometry: a 4B
decoder language model, last-token pooling, cut to 256 dimensions. This embeds
the same captions with BGE-M3, which differs in each of those: a 568M
XLM-RoBERTa encoder from another lab, the first token's vector as the model
card prescribes for dense retrieval, 1,024 dimensions. It loads with stock
transformers. nomic-embed-text-v1.5, which the SMC 2025 runs used, was tried
first and its custom model code does not run on transformers 5.22.

Before embedding everything the model is checked, as every new model here is:
that no caption runs past its context window, that the same text embeds to the
same vector twice and in a different batch, and that the vectors are finite and
unit length.

    venv=_build/dev/snex/projects/Elixir.PanicTda.Models.PythonInterpreter/venv
    $venv/bin/python analysis/second_embedder.py 01a09e21 01a10613

Vectors go to output/second_embedder/ (untracked): `captions.json`, the
distinct captions in order, and `vectors.npy`, one row each.
`embedder_robustness.py` reads them. The checks -> analysis/second_embedder.json.
"""

import json
import pathlib
import sqlite3
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

HERE = pathlib.Path(__file__).parent
DB = (HERE.parent / "priv" / "panic_tda_dev.db").resolve()
OUT = pathlib.Path(__file__).with_suffix(".json")
RAW = HERE.parent / "output" / "second_embedder"

MODEL = "BAAI/bge-m3"
REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
MAX_TOKENS = 8192
BATCH = 64
CHECK = 256


def captions(experiments: list[str]) -> list[str]:
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    rows = []
    for experiment in experiments:
        rows += con.execute(
            "select distinct i.output_text from invocations i "
            "join runs r on r.id = i.run_id "
            "where r.experiment_id like ? and i.output_text is not null "
            "and i.sequence_number >= 0",
            (experiment + "%",),
        ).fetchall()
    return sorted({text for (text,) in rows})


@torch.no_grad()
def embed(model, tokenizer, texts: list[str]) -> np.ndarray:
    """The first token's vector at unit length, as the model card prescribes."""
    out = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    # longest first, so each batch pads to texts of about its own length
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    for lo in range(0, len(order), BATCH):
        idx = order[lo : lo + BATCH]
        batch = tokenizer(
            [texts[i] for i in idx],
            padding=True,
            truncation=True,
            max_length=MAX_TOKENS,
            return_tensors="pt",
        ).to("cuda")
        pooled = model(**batch)[0][:, 0]
        out[idx] = F.normalize(pooled, p=2, dim=1).float().cpu().numpy()
    return out


def main() -> None:
    experiments = sys.argv[1:]
    texts = captions(experiments)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModel.from_pretrained(MODEL, revision=REVISION).to("cuda").eval()

    lengths = np.array(
        [
            len(ids)
            for lo in range(0, len(texts), 4096)
            for ids in tokenizer(texts[lo : lo + 4096])[
                "input_ids"
            ]
        ]
    )
    rng = np.random.default_rng(0)
    sample = [texts[i] for i in rng.choice(len(texts), CHECK, replace=False)]
    first = embed(model, tokenizer, sample)
    again = embed(model, tokenizer, sample)
    # the same texts among different batch mates, so with different padding
    shuffled = embed(model, tokenizer, sample[: CHECK // 2] + texts[:BATCH])[
        : CHECK // 2
    ]

    t0 = time.time()
    vectors = embed(model, tokenizer, texts)
    seconds = time.time() - t0

    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / "captions.json").write_text(json.dumps(texts))
    np.save(RAW / "vectors.npy", vectors)
    result = {
        "model": MODEL,
        "revision": REVISION,
        "pooling": "first token, then unit length",
        "dimension": int(vectors.shape[1]),
        "experiments": experiments,
        "distinct_captions": len(texts),
        "tokens": {
            "context_window": MAX_TOKENS,
            "median": int(np.median(lengths)),
            "p99": int(np.percentile(lengths, 99)),
            "max": int(lengths.max()),
            "over_context_window": int((lengths > MAX_TOKENS).sum()),
        },
        "checks": {
            "sampled": CHECK,
            "min_cosine_same_text_twice": float((first * again).sum(axis=1).min()),
            "min_cosine_same_text_other_batch": float(
                (first[: CHECK // 2] * shuffled).sum(axis=1).min()
            ),
            "all_finite": bool(np.isfinite(vectors).all()),
            "norm_range": [
                float(np.linalg.norm(vectors, axis=1).min()),
                float(np.linalg.norm(vectors, axis=1).max()),
            ],
        },
        "seconds": round(seconds, 1),
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
