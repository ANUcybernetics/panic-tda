#!/usr/bin/env python
"""Labelled concepts and an image embedding, tried on a sample of the panel (TASK-116, TASK-118, GPU)

A Universal Concept Encoder (Peng, Kleinberg & Garg 2026, https://kennypeng.me/uce)
turns a text into a short list drawn from 62,311 labelled concepts. `uce-gemma` is
one linear layer on EmbeddingGemma 2, which embeds texts and images in one space.
The layer was trained on text only and its authors report no check on images. This
tries both on the panel (01a09e21): every run at 19 text states, each caption with
the image it describes.

- labels: for common words, whether the concept named for the word is active on
  the captions that use it. The concept and its calibrated cut are chosen on half
  of the prompts and scored on the other half. Beside it, on the same captions,
  the annotation of TASK-116, and the plain embedding queried with the word. An
  image is scored against the words of its own caption. The reference is the
  caption's words, which favours the annotation, since that copies them out.
- memory: as `drift_memory.py` defines it, on these states, under Qwen3Embed,
  EmbeddingGemma 2's captions and images, and the concept lists
- strangers: whether runs of different prompts end closer together than they start
- endings: the concepts whose share of runs rises most, by network, and those that
  rise across networks, against flipping the sign of whole prompts

    venv=_build/dev/snex/projects/Elixir.PanicTda.Models.PythonInterpreter/venv
    $venv/bin/python analysis/concept_encoder_pilot.py embed [--shard 0/6]
    $venv/bin/python analysis/concept_encoder_pilot.py read

`embed` takes nine minutes in one process and writes output/concept_encoder_pilot/
(untracked). Results -> analysis/concept_encoder_pilot.json, summary to stdout.
"""

import argparse
import csv
import json
import pathlib
import re
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import reduce
from operator import getitem

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from scipy import sparse, stats
from sentence_transformers import SentenceTransformer
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import caption_annotation as annotation

HERE = pathlib.Path(__file__).parent
DB = (HERE.parent / "priv" / "panic_tda_dev.db").resolve()
RAW = HERE.parent / "output" / "concept_encoder_pilot"
OUT = pathlib.Path(__file__).with_suffix(".json")

EXPERIMENT = "01a09e21"
BASE = ("google/embeddinggemma-2", "914f7f89142e33e77833254d9c9b90c3cef7303b")
UCE = ("klpeng/uce-gemma", "250b1e7efac4fc1ff47532fa998bb753738daa73")
TOP, CUT = 128, float(np.log(0.92278 / (1 - 0.92278)))  # the shipped rule, as a logit

# TASK-116's annotated states, and late triples for the jitter
STATES = (0, 1, 2, 5, 10, 20, 50, 100, 101, 102, 130, 131, 132, 140, 141, 142, 147, 148, 149)  # fmt: skip
START = [STATES.index(t) for t in (0, 1, 2, 5)]
END = [i for i, t in enumerate(STATES) if t >= 130]
TRIPLES = [STATES.index(t) for t in (100, 130, 140, 147)]
WORDS = re.findall(
    "[a-z]+",
    "man woman child person car window tree sky cloud lightning galaxy star table "
    "bowl apple boat wall flower mountain building street rain fire book chair "
    "door dog cat bird train lamp road water snow suit hat night red blue green "
    "yellow black white orange purple portrait painting forest city field beach "
    "kitchen food sun moon light shadow smoke glass wood brick grass rock bridge "
    "house storm clock bicycle horse fish ",
)
PLURALS = {"men": "man", "women": "woman", "children": "child", "people": "person"}
ALSO = {"man": "men|male", "woman": "women|female", "child": "children", "person": "people|persons"}  # fmt: skip
ENOUGH = 40  # captions with and without a word, on each half of the prompts
DRAWS = 1000


def unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def load_model(**config) -> SentenceTransformer:
    return SentenceTransformer(
        BASE[0],
        revision=BASE[1],
        device="cuda",
        config_kwargs={"audio_config": None, **config},
        model_kwargs={"dtype": torch.bfloat16},
    ).eval()


def embed(shard: int, of: int, out: pathlib.Path) -> None:
    import pyvips
    from PIL import Image

    def decode(blob: bytes) -> Image.Image:
        image = pyvips.Image.new_from_buffer(blob, "")
        return Image.fromarray((image[:3] if image.bands > 3 else image).numpy())

    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=60)
    runs = con.execute(
        "select id, network, initial_prompt, run_number from runs where "
        "experiment_id like ? order by network, initial_prompt, run_number",
        (EXPERIMENT + "%",),
    ).fetchall()[shard::of]
    marks = ",".join("?" * len(STATES))
    model = load_model()
    meta, captions, first, images = [], [], [], []
    t0 = time.time()
    with ThreadPoolExecutor(6) as pool:
        for run_id, network, prompt, number in runs:
            blobs = dict(
                con.execute(
                    "select sequence_number, output_image from invocations "
                    f"where run_id = ? and sequence_number in ({marks})",
                    (run_id, *(2 * t for t in STATES)),
                )
            )
            texts = {
                sn: (text, vector)
                for sn, text, vector in con.execute(
                    "select i.sequence_number, i.output_text, e.vector from "
                    "invocations i join embeddings e on e.invocation_id = i.id "
                    "where i.run_id = ? and e.embedding_model = 'Qwen3Embed' "
                    f"and i.sequence_number in ({marks})",
                    (run_id, *(2 * t + 1 for t in STATES)),
                )
            }
            for t in STATES:
                text, vector = texts[2 * t + 1]
                meta.append([" + ".join(json.loads(network)), prompt, number, t])
                captions.append(text)
                first.append(np.frombuffer(vector, dtype="<f4"))
            decoded = list(pool.map(decode, (blobs[2 * t] for t in STATES)))
            images.append(unit(model.encode(decoded, batch_size=len(STATES))))
    print(f"{len(captions) / (time.time() - t0):.1f} images/s", flush=True)
    t0 = time.time()
    texts = unit(model.encode(captions, prompt_name="Document", batch_size=32))
    print(f"{len(captions) / (time.time() - t0):.0f} captions/s", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / f"{shard}of{of}.npz",
        image=np.concatenate(images),
        caption=texts,
        qwen=unit(np.stack(first)),
    )
    (out / f"{shard}of{of}.json").write_text(
        json.dumps({"meta": meta, "captions": captions})
    )


def load() -> tuple[dict, np.ndarray, list, list]:
    """Vectors as (network, prompt, run, state, dimension), and the captions."""
    meta, captions, parts = [], [], []
    for path in sorted(RAW.glob("*.json")):
        part = json.loads(path.read_text())
        meta += [tuple(m) for m in part["meta"]]
        captions += part["captions"]
        parts.append(np.load(path.with_suffix(".npz")))
    networks = sorted({m[0] for m in meta})
    prompts = sorted({m[1] for m in meta})
    shape = (len(networks), len(prompts), 2, len(STATES))
    at = [
        np.ravel_multi_index(
            (networks.index(n), prompts.index(p), r, STATES.index(t)), shape
        )
        for n, p, r, t in meta
    ]
    assert sorted(at) == list(range(np.prod(shape))), "the sample is not complete"
    vectors = {}
    for name in ("qwen", "caption", "image"):
        flat = np.concatenate([p[name] for p in parts])
        vectors[name] = np.empty_like(flat)
        vectors[name][at] = flat
        vectors[name] = vectors[name].reshape(*shape, -1)
    texts = np.empty(len(captions), dtype=object)
    texts[at] = captions
    return vectors, texts.reshape(shape), networks, prompts


class Concepts:
    def __init__(self) -> None:
        head = load_file(hf_hub_download(UCE[0], "encoder.safetensors", revision=UCE[1]))  # fmt: skip
        self.weight, self.bias = head["weight"].cuda(), head["bias"].cuda()
        with open(hf_hub_download(UCE[0], "labels.csv", revision=UCE[1]), newline="") as f:  # fmt: skip
            rows = list(csv.DictReader(f))
        self.labels = [r["label"] for r in rows]
        self.kinds = np.array([r["category"] for r in rows])

    def logits(self, x: np.ndarray, ids: list[int]) -> np.ndarray:
        at = torch.tensor(ids).cuda()
        x = torch.from_numpy(x.reshape(-1, x.shape[-1])).cuda()
        return (x @ self.weight[at].T + self.bias[at]).cpu().numpy()

    def active(self, x: np.ndarray) -> sparse.csr_matrix:
        """The shipped rule: the top 128 concepts by logit, then those past the cut."""
        out = []
        for lo in range(0, len(x), 2048):
            z = torch.from_numpy(x[lo : lo + 2048]).cuda() @ self.weight.T + self.bias
            top, ids = z.topk(TOP, dim=1)
            row, column = np.nonzero((top > CUT).cpu().numpy())
            ids = ids.cpu().numpy()[row, column]
            ones = np.ones(len(row), dtype=np.float32)
            out.append(sparse.csr_matrix((ones, (row, ids)), shape=z.shape))
        return sparse.vstack(out, format="csr")


def stem(word: str) -> str:
    word = PLURALS.get(word, word)
    return (
        word[:-1] if len(word) > 3 and word.endswith("s") and word[-2] != "s" else word
    )


def words(text: str) -> frozenset[str]:
    return frozenset(stem(w) for w in re.findall(r"[a-z]+", text.lower()))


def annotated() -> dict[str, frozenset[str]]:
    """Every word TASK-116's annotation holds for a caption."""
    out = {}
    for caption, reply in annotation.done().items():
        a = annotation.parse(reply)
        if annotation.usable(a):
            people = a["people"]
            parts = [*a["objects"], *a["colours"], a["setting"], a["medium"]]
            parts += [*(people["gender"] or []), "person" if people["present"] else ""]
            out[caption] = words(" ".join(str(p) for p in parts if p))
    return out


def scores(on: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    hit = float((on & truth).sum())
    return {
        "precision": hit / max(1, on.sum()),
        "recall": hit / max(1, truth.sum()),
        "f1": 2 * hit / max(1, on.sum() + truth.sum()),
    }


def read_labels(vectors: dict, captions: np.ndarray, captioner: np.ndarray, concepts: Concepts) -> dict:  # fmt: skip
    chosen = np.zeros(captions.shape, dtype=bool)
    chosen[:, ::2] = True
    fit, texts = chosen.ravel(), captions.ravel()
    who = np.broadcast_to(captioner[:, None, None, None], captions.shape).ravel()
    bags, notes = [words(c) for c in texts], annotated()
    noted = ~fit & np.array([c in notes for c in texts])
    queries = load_model(vision_config=None).encode(
        [f"task: search result | query: {w}" for w in WORDS]
    )
    rows = []
    for w, query in zip(WORDS, unit(queries), strict=True):
        truth = np.array([stem(w) in bag for bag in bags])
        if min(truth[fit].sum(), truth[~fit].sum(), (~truth)[~fit].sum()) < ENOUGH:
            continue
        also = f"|{ALSO[w]}" if w in ALSO else ""
        named = re.compile(rf"\b({w}(s|es|y|en)?{also})\b", re.IGNORECASE)
        ids = [i for i, label in enumerate(concepts.labels) if named.search(label)]
        row = {"word": w, "share_of_captions": float(truth[~fit].mean())}
        for side in ("caption", "image"):
            z = concepts.logits(vectors[side], ids)
            best = max(
                range(len(ids)),
                key=lambda j: scores(z[fit, j] > CUT, truth[fit])["f1"],
            )
            z = z[:, best]
            grid = np.quantile(z[fit], np.linspace(0.02, 0.998, 120))
            cut = max(grid, key=lambda g: scores(z[fit] > g, truth[fit])["f1"])
            plain = vectors[side].reshape(len(z), -1) @ query
            row[side] = {
                "concept": concepts.labels[ids[best]],
                "auc": float(roc_auc_score(truth[~fit], z[~fit])),
                "auc_plain_embedding": float(roc_auc_score(truth[~fit], plain[~fit])),
                "shipped": scores(z[~fit] > CUT, truth[~fit]),
                "calibrated": scores(z[~fit] > cut, truth[~fit]),
            }
            if side == "caption":
                held = np.array([stem(w) in notes.get(c, ()) for c in texts])
                row["annotated_captions"] = {
                    "shipped": scores(z[noted] > CUT, truth[noted]),
                    "calibrated": scores(z[noted] > cut, truth[noted]),
                    "annotation": scores(held[noted], truth[noted]),
                }
                row["recall_by_captioner"] = {
                    c: scores(z[~fit & (who == c)] > CUT, truth[~fit & (who == c)])["recall"]
                    for c in sorted(set(who.tolist()))
                    if truth[~fit & (who == c)].sum() >= ENOUGH
                }  # fmt: skip
        rows.append(row)

    def median(*path: str) -> float:
        """The median over words of the number at `path` in each word's row."""
        return float(np.median([reduce(getitem, path, r) for r in rows]))

    medians = {
        side: {k: median(side, k) for k in ("auc", "auc_plain_embedding")}
        | {
            cut: {k: median(side, cut, k) for k in rows[0][side][cut]}
            for cut in ("shipped", "calibrated")
        }
        for side in ("caption", "image")
    }
    return {
        "words": len(rows),
        "medians_over_words": medians,
        "medians_on_annotated_captions": {
            k: {m: median("annotated_captions", k, m) for m in v}
            for k, v in rows[0]["annotated_captions"].items()
        },
        "annotated_captions": int(noted.sum()),
        "words_where_calibrated_beats_annotation_on_f1": sum(
            int(
                r["annotated_captions"]["calibrated"]["f1"]
                > r["annotated_captions"]["annotation"]["f1"]
            )
            for r in rows
        ),
        "by_captioner": {
            c: {
                "median_words_per_caption": int(
                    np.median([len(t.split()) for t in texts[who == c]])
                ),
                "median_recall_shipped": float(
                    np.median(
                        [
                            r["recall_by_captioner"][c]
                            for r in rows
                            if c in r["recall_by_captioner"]
                        ]
                    )
                ),
            }
            for c in sorted(set(who.tolist()))
        },
        "by_word": rows,
    }


def between_runs(z: np.ndarray, states: list[int]) -> np.ndarray:
    """(network, prompt, prompt): mean distance between runs at the same state.

    The diagonal is the twin distance, a prompt's two runs from each other.
    """
    n, p, r, _, dim = z.shape
    x = z[:, :, :, states].reshape(n, p * r, len(states), dim).transpose(0, 2, 1, 3)
    d = 1 - (x @ x.transpose(0, 1, 3, 2)).mean(axis=1)
    blocks = d.reshape(n, p, r, p, r).transpose(0, 1, 3, 2, 4)
    out = blocks.mean(axis=(3, 4))
    i = np.arange(p)
    out[:, i, i] = blocks[:, i, i, 0, 1]
    return out


def jitter(z: np.ndarray) -> np.ndarray:
    """(network, prompt): the part of a step the next one takes back."""

    def apart(a: int, b: int) -> np.ndarray:
        return 1 - (z[:, :, :, a] * z[:, :, :, b]).sum(axis=-1).mean(axis=2)

    return np.mean(
        [apart(t, t + 1) + apart(t + 1, t + 2) - apart(t, t + 2) for t in TRIPLES],
        axis=0,
    )


def summary(tables: dict, idx: np.ndarray) -> dict[str, np.ndarray]:
    """Memory and the change in stranger distance, by network, over prompts `idx`."""
    other = idx[:, None] != idx[None]
    noise = tables["jitter"][:, idx].mean(axis=1)
    out, far = {}, {}
    for when in ("start", "end"):
        d = tables[when][:, idx][:, :, idx]
        far[when] = (d * other).sum(axis=(1, 2)) / other.sum()
        twin = tables[when][:, idx, idx].mean(axis=1)
        out[f"memory_{when}"] = (far[when] - twin) / (far[when] - noise)
    return out | {"stranger_change": far["end"] / far["start"]}


def read_memory(representations: dict[str, np.ndarray], prompts: int) -> dict:
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, prompts, prompts) for _ in range(DRAWS)]
    everyone = np.arange(prompts)
    full, medians, by_prompt = {}, {}, {}
    for name, z in representations.items():
        t = {"start": between_runs(z, START), "end": between_runs(z, END)}
        t["jitter"] = jitter(z)
        full[name] = summary(t, everyone)
        drawn = [summary(t, i) for i in draws]
        medians[name] = {k: np.array([np.median(s[k]) for s in drawn]) for k in full[name]}  # fmt: skip
        off = ~np.eye(prompts, dtype=bool)
        far = (t["end"] * off).sum(axis=2) / off.sum(axis=1)
        twin = t["end"][:, everyone, everyone]
        noise = t["jitter"].mean(axis=1, keepdims=True)
        by_prompt[name] = ((far - twin) / (far - noise)).mean(axis=0)

    def interval(x: np.ndarray) -> list[float]:
        return [float(v) for v in np.percentile(x, [2.5, 97.5])]

    out = {}
    for name, s in full.items():
        out[name] = {
            k: {"median": float(np.median(v)), "interval": interval(medians[name][k]), "range": [float(v.min()), float(v.max())]}
            for k, v in s.items()
        }  # fmt: skip
        out[name] |= {
            "networks_where_memory_falls": int((s["memory_end"] < s["memory_start"]).sum()),
            "networks_where_strangers_end_closer": int((s["stranger_change"] < 1).sum()),
            "networks_ranked_as_qwen_does": float(stats.spearmanr(s["memory_end"], full["qwen"]["memory_end"]).statistic),
            "prompts_ranked_as_qwen_does": float(stats.spearmanr(by_prompt[name], by_prompt["qwen"]).statistic),
        }  # fmt: skip
    gap = medians["image"]["stranger_change"] - medians["caption"]["stranger_change"]
    out["stranger_change_image_less_caption"] = {
        "median": out["image"]["stranger_change"]["median"]
        - out["caption"]["stranger_change"]["median"],
        "interval": interval(gap),
    }
    return out


def own_caption(vectors: dict, states: list[int]) -> float:
    """How often an image is nearest its own caption among its network's 40 at a state."""
    image, caption = (
        vectors[k][:, :, :, states].transpose(0, 3, 1, 2, 4) for k in ("image", "caption")
    )  # fmt: skip
    n, s, p, r, dim = image.shape
    image, caption = (x.reshape(n * s, p * r, dim) for x in (image, caption))
    nearest = (image @ caption.transpose(0, 2, 1)).argmax(axis=2)
    return float((nearest == np.arange(p * r)).mean())


def read_endings(on: np.ndarray, ids: np.ndarray, networks: list, concepts: Concepts) -> dict:  # fmt: skip
    """`on`: (network, prompt, run, state, concept), over the concepts in `ids`."""
    start, end = on[:, :, :, 0].mean(axis=2), on[:, :, :, END].mean(axis=(2, 3))
    gain = end - start
    by_prompt = gain.mean(axis=0)
    overall = by_prompt.mean(axis=0)
    rng = np.random.default_rng(0)
    flips = rng.choice([-1, 1], (DRAWS, len(by_prompt)))
    cut = float(np.quantile(np.abs(flips @ by_prompt / len(by_prompt)).max(axis=1), 0.95))  # fmt: skip

    def row(j: int, network: int | None = None) -> dict:
        at = slice(None) if network is None else [network]
        return {
            "concept": concepts.labels[ids[j]],
            "share_at_start": float(start[at, :, j].mean()),
            "share_at_end": float(end[at, :, j].mean()),
            "prompts": int((end[at, :, j].mean(axis=0) > 0).sum()),
        }

    out = {"by_network": {}, "gain_needed_family_wise_5_percent": cut}
    for i, network in enumerate(networks):
        reached = np.flatnonzero((end[i] > 0).sum(axis=0) >= 3)
        top = reached[np.argsort(-gain[i].mean(axis=0)[reached])][:6]
        out["by_network"][network] = [row(j, i) for j in top]
    order = np.argsort(-overall)
    for name, picks in (("gains", order[:12]), ("losses", order[::-1][:12])):
        out[f"largest_{name}_over_all_networks"] = [
            row(j)
            | {
                "networks": int((np.sign(overall[j]) * gain[:, :, j].mean(axis=1) > 0.02).sum()),
                "passes": bool(abs(overall[j]) > cut),
            }
            for j in picks
        ]  # fmt: skip
    return out


def concept_memory(on: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per concept, how much likelier twins are to share it than strangers, 0 to 1."""
    late = on[:, :, :, END]
    prompts = late.shape[1]
    mean = late.mean(axis=2)
    twin = (late[:, :, 0] * late[:, :, 1]).mean(axis=(1, 2))
    far = ((mean.sum(axis=1) ** 2 - (mean**2).sum(axis=1)) / (prompts * (prompts - 1))).mean(axis=1)  # fmt: skip
    held = late.mean(axis=(1, 2, 3))
    memory = (twin - far).sum(axis=0) / np.maximum((held - far).sum(axis=0), 1e-9)
    enough = ((late.mean(axis=(0, 2, 3)) > 0.02).sum(axis=0) >= 5) & (held.mean(axis=0) >= 0.01)  # fmt: skip
    return memory, enough


def read() -> None:
    vectors, captions, networks, prompts = load()
    concepts = Concepts()
    captioner = np.array([n.split(" + ")[1] for n in networks])

    with open(hf_hub_download(UCE[0], "example_outputs.json", revision=UCE[1])) as f:
        examples = json.load(f)["examples"]
    mine = concepts.active(
        unit(
            load_model(vision_config=None).encode(
                [e["text"] for e in examples], prompt_name="Document"
            )
        )
    )
    same = [
        set(mine[i].indices) == set(e["active_concept_ids"])
        for i, e in enumerate(examples)
    ]

    # images sit apart from texts in the shared space, so for the concept lists they
    # are moved by the difference of the two means
    flat = {k: vectors[k].reshape(-1, 768) for k in ("caption", "image")}
    moved = unit(flat["image"] + flat["caption"].mean(axis=0) - flat["image"].mean(axis=0))  # fmt: skip
    lists = {"caption": concepts.active(flat["caption"]), "image": concepts.active(moved)}  # fmt: skip
    ids = np.flatnonzero(np.maximum(*(np.asarray(s.mean(axis=0)).ravel() for s in lists.values())) >= 0.002)  # fmt: skip
    on = {k: s[:, ids].toarray().reshape(*captions.shape, -1) for k, s in lists.items()}
    used = {k: np.flatnonzero(np.asarray(s.sum(axis=0)).ravel()) for k, s in lists.items()}  # fmt: skip

    representations = dict(vectors) | {
        f"concepts of the {k}": unit(s[:, used[k]].toarray()).reshape(*captions.shape, -1)
        for k, s in lists.items()
    }  # fmt: skip
    memory = {k: concept_memory(x) for k, x in on.items()}
    enough = memory["caption"][1] & memory["image"][1]
    order = np.flatnonzero(memory["caption"][1])
    order = order[np.argsort(-memory["caption"][0][order])]
    result = {
        "experiment": EXPERIMENT,
        "text_states": list(STATES),
        "captions": int(captions.size),
        "models": {"embedding": BASE, "concepts": UCE},
        "shipped_examples_reproduced": f"{sum(same)} of {len(same)}",
        "active_concepts_per_item": {
            k: {c: float(np.asarray(s.sum(axis=1)).reshape(captions.shape)[captioner == c].mean()) for c in sorted(set(captioner.tolist()))}
            for k, s in lists.items()
        },
        "labels": read_labels(vectors, captions, captioner, concepts),
        "memory": read_memory(representations, len(prompts)),
        "image_nearest_its_own_caption_of_40": {
            "start": own_caption(vectors, START),
            "end": own_caption(vectors, END),
        },
        "endings": {k: read_endings(x, ids, networks, concepts) for k, x in on.items()},
        "concept_memory": {
            "concepts_read_on_both_sides": int(enough.sum()),
            "captions_against_images_spearman": float(
                stats.spearmanr(memory["caption"][0][enough], memory["image"][0][enough]).statistic
            ),
            "most_kept_in_captions": [[concepts.labels[ids[j]], float(memory["caption"][0][j])] for j in order[:12]],
            "least_kept_in_captions": [[concepts.labels[ids[j]], float(memory["caption"][0][j])] for j in order[-12:]],
        },
    }  # fmt: skip
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print_summary(result)


def print_summary(r: dict) -> None:
    print(f"shipped examples reproduced: {r['shipped_examples_reproduced']}")
    labels = r["labels"]
    print(f"labels, medians over {labels['words']} words (precision / recall / F1)")
    for side, m in labels["medians_over_words"].items():
        cuts = "  ".join(f"{c} " + "/".join(f"{v:.2f}" for v in m[c].values()) for c in ("shipped", "calibrated"))  # fmt: skip
        print(f"  {side:8} AUC {m['auc']:.2f}, plain embedding {m['auc_plain_embedding']:.2f}  {cuts}")  # fmt: skip
    print("  on annotated captions: " + "  ".join(f"{k} " + "/".join(f"{x:.2f}" for x in v.values()) for k, v in labels["medians_on_annotated_captions"].items()))  # fmt: skip
    print("  by captioner:", {c: tuple(v.values()) for c, v in labels["by_captioner"].items()})  # fmt: skip
    print("active concepts per item:", {k: {c: round(x, 1) for c, x in v.items()} for k, v in r["active_concepts_per_item"].items()})  # fmt: skip
    for name, m in r["memory"].items():
        if name == "stranger_change_image_less_caption":
            print(f"{name}: {m['median']:+.3f} {np.round(m['interval'], 3)}")
            continue
        end, change = m["memory_end"], m["stranger_change"]
        print(
            f"{name:26} memory {m['memory_start']['median']:.2f} -> {end['median']:.2f} {np.round(end['interval'], 2)}"
            f" falls in {m['networks_where_memory_falls']}/16; strangers {change['median']:.3f} {np.round(change['interval'], 3)}"
            f" closer in {m['networks_where_strangers_end_closer']}/16; ranks networks {m['networks_ranked_as_qwen_does']:.2f}"
            f" prompts {m['prompts_ranked_as_qwen_does']:.2f}"
        )  # fmt: skip
    print("image nearest its own caption:", r["image_nearest_its_own_caption_of_40"])
    for side, e in r["endings"].items():
        print(f"{side}: gains over all networks, {e['gain_needed_family_wise_5_percent']:.3f} needed")  # fmt: skip
        for x in e["largest_gains_over_all_networks"][:6]:
            print(f"  {x['share_at_start']:.2f} -> {x['share_at_end']:.2f} in {x['networks']}/16{' *' if x['passes'] else ''} {x['concept']}")  # fmt: skip
    print("concept memory, captions against images:", r["concept_memory"]["captions_against_images_spearman"])  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("embed", "read"))
    parser.add_argument("--shard", default="0/1", help="one part of how many")
    parser.add_argument("--out", type=pathlib.Path, default=RAW)
    args = parser.parse_args()
    if args.stage == "embed":
        embed(*(int(n) for n in args.shard.split("/")), args.out)
    else:
        read()


if __name__ == "__main__":
    main()
