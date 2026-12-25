#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "polars>=1.0",
#   "numpy>=2.0",
#   "scipy>=1.13",
#   "matplotlib>=3.9",
#   "httpx2",
#   "openpyxl>=3.1",
# ]
#
# [tool.uv]
# exclude-newer = "7 days"
# ///
"""A prompt set that crosses concreteness with typicality (TASK-115 AC#1, CPU, GPU, CPU)

TASK-114 asks whether how typical a prompt is under the loop's models predicts
how much of it a run keeps, better than how concrete it is. In the panel's 20
prompts the two move together (`prompt_pilot.py`: Spearman -0.62, and each
follows the designed tier), so the panel cannot separate them and neither could
a larger set built the same way. This builds a set in which they are crossed.

    pool     candidate prompts: the panel's 20, and PartiPrompts (Yu et al.
             2022, Apache 2.0) of 12 words or fewer, less the prompts that ask
             for rendered writing. Each gets the mean concreteness rating of
             its content words (Brysbaert, Warriner & Kuperman 2014), and is
             kept if two thirds of its content words are rated. A two-word
             expression the norms rate as one (living room, full moon) counts
             as one. The ratings cannot score a name (Times Square is rated by
             "times" and "square"), so a prompt that names a place, work, brand
             or person is marked and `choose` leaves it out. The one- and
             two-word prompts stay in: they hold nearly all of the list's
             abstract prompts (peace, gravity, hope) and as many concrete ones
             (wood, a dog), so length does not stand in for concreteness.
    first    one step of the loop for every candidate on each of two networks:
             an image at a seed fixed by the prompt, its caption, and the
             caption's embedding. GPU.
    choose   typicality as `prompt_pilot.py` measures it: the distance from the
             prompt's first caption to where the network's panel runs end up,
             here ranked within each network and averaged over the two. Then
             133 prompts, the panel's 20 and 113 from the pool, taken as evenly
             as the pool allows from a five-by-five table of concreteness by
             typicality. Typicality is cut into fifths of the pool.
             Concreteness is cut at fixed ratings, because four fifths of the
             pool are rated above 3.9 and fifths of it would leave the
             abstract end of the scale to a handful of prompts. The list holds
             families of prompts on one subject (Times Square, Times Square
             during the day), and a candidate that shares three quarters of
             its content words with a prompt already taken is passed over.

The typicality here is a proxy measured from the loop's own models on one step.
Whether it is the right measure, and the coding of complexity and of TASK-71's
matched pairs, are TASK-114's to settle.

    ./analysis/prompt_set.py pool
    venv=_build/dev/snex/projects/Elixir.PanicTda.Models.PythonInterpreter/venv
    $venv/bin/python analysis/prompt_set.py first
    ./analysis/prompt_set.py choose 01a09e21_parquet

`pool` -> analysis/prompt_set/pool.json. `first` writes
output/prompt_set/<network>/ (untracked). `choose` ->
analysis/prompt_set/chosen.json, analysis/prompt_set/table.{png,pdf},
analysis/prompt_set.json, and the experiment's configuration,
config/many_prompts_2x133_300.json.
"""

import argparse
import base64
import json
import pathlib
import re
import sys
import time
import zlib

import numpy as np

HERE = pathlib.Path(__file__).parent
CONFIG = HERE.parent / "config" / "long_horizon_panel_4x4_300.json"
RAW = HERE.parent / "output" / "prompt_set"
KEPT = pathlib.Path(__file__).with_suffix("")
OUT = pathlib.Path(__file__).with_suffix(".json")

PARTI = "https://raw.githubusercontent.com/google-research/parti/main/PartiPrompts.tsv"
NORMS = (
    "https://static-content.springer.com/esm/art%3A10.3758%2Fs13428-013-0403-5/"
    "MediaObjects/13428_2013_403_MOESM1_ESM.xlsx"
)
NETWORKS = (("Flux2Klein", "Gemma4"), ("Flux2Klein", "Moondream3"))
# drawn as well, to see what typicality belongs to: it shares a captioner with
# one of the two and a generator with neither
OTHER = ("ZImageTurbo", "Moondream3")
EMBEDDER = "Qwen3Embed"
QUALITY = 50
WORDS = (1, 12)
LEFT_OUT = "Writing & Symbols"
RATED_WORDS, RATED_SHARE = 1, 2 / 3
BATCH = 32
LATE = (130, 150)
PROMPTS, BINS = 133, 5
CONCRETE_EDGES = (3.5, 4.0, 4.4, 4.7)
ABSTRACT = (3.0, 3.5)
SHARED = 0.75
RUNS, LENGTH = 3, 300
DATASET = HERE.parent / "config" / "many_prompts_2x133_300.json"
SEED = 0
TIERS = ("objects", "scenes", "people", "events", "abstractions")
FUNCTION_WORDS = frozenset({
    "a", "an", "the", "of", "in", "on", "at", "to", "from", "by", "with", "without",
    "for", "and", "or", "but", "nor", "as", "is", "are", "was", "were", "be", "been",
    "being", "am", "do", "does", "did", "has", "have", "had", "it", "its", "this",
    "that", "these", "those", "there", "here", "he", "she", "they", "them", "his",
    "her", "their", "him", "you", "your", "we", "our", "i", "my", "me", "who", "whom",
    "whose", "which", "what", "when", "where", "while", "into", "onto", "over",
    "under", "above", "below", "behind", "beside", "between", "through", "across",
    "near", "next", "up", "down", "out", "off", "about", "than", "then", "so", "very",
    "not", "no", "each", "every", "some", "any", "all", "both", "other", "another",
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "s", "t", "because", "too", "just", "how", "if", "also", "only", "can", "will",
})  # fmt: skip
NAMED = "World Knowledge"


def stem(word: str, norms: dict[str, float]) -> str | None:
    """The word, or a plainer form of it, as the norms hold it."""
    tries = [word]
    for end, puts in (
        ("ies", ("y",)),
        ("es", ("", "e")),
        ("s", ("",)),
        ("ing", ("", "e")),
        ("ed", ("", "e")),
    ):
        if word.endswith(end) and len(word) > len(end) + 2:
            base = word[: -len(end)]
            tries += [base + put for put in puts]
            if len(base) > 2 and base[-1] == base[-2]:
                tries.append(base[:-1])
    return next((t for t in tries if t in norms), None)


def rate(prompt: str, norms: dict[str, float]) -> dict:
    words = re.findall(r"[a-z]+", prompt.lower())
    content, at = [], 0
    while at < len(words):
        pair = words[at : at + 2]
        if len(pair) == 2 and " ".join(pair) in norms and not FUNCTION_WORDS & set(pair):  # fmt: skip
            content.append(" ".join(pair))
            at += 2
            continue
        if words[at] not in FUNCTION_WORDS:
            content.append(words[at])
        at += 1
    rated = [
        norms[s]
        for w in content
        if (s := w if " " in w else stem(w, norms)) is not None
    ]
    return {
        "words": len(prompt.split()),
        "content_words": len(content),
        "rated_words": len(rated),
        "concreteness": float(np.mean(rated)) if rated else None,
    }


def names_something(prompt: str, category: str) -> bool:
    """PartiPrompts files it under world knowledge, or a later word is capitalised."""
    later = [w.strip("\"'.,") for w in prompt.split()[1:]]
    return category == NAMED or any(w[:1].isupper() and w != "I" for w in later)


def fetch(url: str, name: str) -> pathlib.Path:
    import httpx2

    path = RAW / "sources" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(httpx2.get(url, follow_redirects=True, timeout=120).content)
    return path


def pool() -> None:
    import openpyxl
    import prompt_pilot

    sheet = openpyxl.load_workbook(fetch(NORMS, "norms.xlsx"), read_only=True).active
    rows = sheet.iter_rows(values_only=True)
    head = list(next(rows))
    word, mean = head.index("Word"), head.index("Conc.M")
    norms = {str(r[word]).lower(): float(r[mean]) for r in rows if r[word] is not None}

    panel = json.loads(CONFIG.read_text())["prompts"]
    out = [
        {
            "prompt": p,
            "source": "panel",
            "category": TIERS[i // 4],
            "challenge": None,
            "names_something": False,
            **rate(p, norms),
            # by hand, with the lemma in US spelling, as the pilot rated them
            "concreteness": prompt_pilot.concreteness(p),
        }
        for i, p in enumerate(panel)
    ]
    by_rule = [rate(p, norms)["concreteness"] for p in panel]
    seen = {p.lower() for p in panel}
    counts = {"listed": 0, "of the length": 0, "asking for no writing": 0, "rated": 0}
    lines = fetch(PARTI, "parti.tsv").read_text().splitlines()[1:]
    for line in lines:
        prompt, category, challenge = (f.strip() for f in line.split("\t")[:3])
        counts["listed"] += 1
        if not WORDS[0] <= len(prompt.split()) <= WORDS[1]:
            continue
        counts["of the length"] += 1
        if challenge == LEFT_OUT or prompt.lower() in seen:
            continue
        counts["asking for no writing"] += 1
        rated = rate(prompt, norms)
        if (
            rated["rated_words"] < RATED_WORDS
            or rated["rated_words"] < RATED_SHARE * rated["content_words"]
        ):
            continue
        counts["rated"] += 1
        seen.add(prompt.lower())
        out.append(
            {
                "prompt": prompt,
                "source": "PartiPrompts",
                "category": category,
                "challenge": challenge,
                "names_something": names_something(prompt, category),
                **rated,
            }
        )
    KEPT.mkdir(exist_ok=True)
    (KEPT / "pool.json").write_text(
        json.dumps(
            {
                "sources": {"PartiPrompts": PARTI, "concreteness norms": NORMS},
                "words": WORDS,
                "left_out": LEFT_OUT,
                "PartiPrompts": counts,
                "panel_concreteness_by_rule_against_by_hand": float(
                    np.corrcoef(by_rule, [r["concreteness"] for r in out[:20]])[0, 1]
                ),
                "prompts": out,
            },
            indent=1,
        )
        + "\n"
    )
    print(counts, len(out), "in the pool")


def seed_of(prompt: str) -> int:
    return zlib.crc32(prompt.encode())


def first() -> None:
    import pyvips

    sys.path.insert(0, str(HERE.parent / "priv" / "python"))
    import panic_models as pm

    prompts = [r["prompt"] for r in json.loads((KEPT / "pool.json").read_text())["prompts"]]  # fmt: skip
    pm.setup()
    for generator, captioner in NETWORKS:
        out = RAW / f"{generator}+{captioner}"
        if (out / "vectors.npy").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        pm.load_model(generator)
        pm.swap_to_gpu(generator)
        images = []
        for lo in range(0, len(prompts), BATCH):
            chunk = prompts[lo : lo + BATCH]
            for png in pm.invoke_t2i_batch(generator, chunk, [seed_of(p) for p in chunk]):  # fmt: skip
                image = pyvips.Image.new_from_buffer(base64.b64decode(png), "")
                # the pipeline's storage encoding (ImageConverter.to_avif!/2)
                avif = image.heifsave_buffer(compression="av1", Q=QUALITY)
                images.append(base64.b64encode(avif).decode())
            print(f"[{generator}] drew {len(images)}/{len(prompts)}, "
                  f"{time.time() - t0:.0f} s", flush=True)  # fmt: skip
        pm.unload_all_models()
        pm.load_model(captioner)
        pm.swap_to_gpu(captioner)
        captions = []
        for lo in range(0, len(images), BATCH):
            captions += pm.invoke_i2t_batch(captioner, images[lo : lo + BATCH])
        print(f"[{captioner}] captioned {len(captions)}, {time.time() - t0:.0f} s", flush=True)  # fmt: skip
        pm.unload_all_models()
        pm.load_model(EMBEDDER)
        vectors = np.stack(
            [
                np.frombuffer(base64.b64decode(b), dtype=np.float32)
                for lo in range(0, len(captions), 256)
                for b in pm.embed_text(EMBEDDER, captions[lo : lo + 256])
            ]
        )
        pm.unload_all_models()
        (out / "captions.json").write_text(
            json.dumps(
                [
                    {"prompt": p, "seed": seed_of(p), "caption": c}
                    for p, c in zip(prompts, captions, strict=True)
                ],
                indent=1,
            )
        )
        np.save(out / "vectors.npy", vectors)
    print("FIRST DONE", flush=True)


def content(prompt: str) -> frozenset[str]:
    return frozenset(re.findall(r"[a-z]+", prompt.lower())) - FUNCTION_WORDS


def same_subject(a: frozenset[str], b: frozenset[str]) -> bool:
    """Two prompts of two content words or more, the shorter mostly inside the other."""
    fewer = min(len(a), len(b))
    return fewer >= 2 and len(a & b) >= SHARED * fewer


def ranks(values: np.ndarray) -> np.ndarray:
    from scipy import stats

    return (stats.rankdata(values) - 0.5) / len(values)


def bins(values: np.ndarray) -> np.ndarray:
    """Which fifth of the pool each value is in, 0 lowest."""
    return np.minimum((ranks(values) * BINS).astype(int), BINS - 1)


def choose(export_dir: pathlib.Path) -> None:
    import drift_memory as panel
    import matplotlib
    from scipy import stats

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kept = json.loads((KEPT / "pool.json").read_text())
    # the first step is matched to the pool by prompt, and a candidate needs one
    # on every network
    drawn = {
        f"{g}+{c}": {
            r["prompt"]: i
            for i, r in enumerate(
                json.loads((RAW / f"{g}+{c}" / "captions.json").read_text())
            )
        }
        for g, c in (*NETWORKS, OTHER)
    }
    design = [f"{g}+{c}" for g, c in NETWORKS]
    listed = kept["prompts"]
    rows = [
        r
        for r in listed
        if not r["names_something"] and all(r["prompt"] in drawn[k] for k in design)
    ]
    cells, panel_prompts, _ = panel.load_cells(export_dir)
    n = len(rows)
    is_panel = np.array([r["source"] == "panel" for r in rows])
    assert [r["prompt"] for r in rows[:20]] == json.loads(CONFIG.read_text())["prompts"]
    order = [panel_prompts.index(r["prompt"]) for r in rows[:20]]

    proxy, check = {}, {}
    for generator, captioner in (*NETWORKS, OTHER):
        name = f"{generator}+{captioner}"
        x = cells[json.dumps([generator, captioner], separators=(",", ":"))][order]
        late = x[:, :, LATE[0] : LATE[1]].mean(axis=(1, 2))
        centre = late.mean(axis=0)
        vectors = np.load(RAW / name / "vectors.npy").astype(np.float64)
        assert vectors.shape == (len(drawn[name]), x.shape[-1]), vectors.shape
        vectors = vectors[[drawn[name][r["prompt"]] for r in rows]]
        distance = 1.0 - vectors @ centre
        # a panel prompt is measured against where the other 19 end, as the pilot does
        others = (late.sum(axis=0) - late) / (len(late) - 1)
        distance[:20] = 1.0 - np.einsum("pd,pd->p", vectors[:20], others)
        proxy[name] = distance
        stored = 1.0 - np.einsum("pd,pd->p", x[:, :, 0].mean(axis=1), others)
        check[name] = float(stats.spearmanr(distance[:20], stored).statistic)
    names = design
    other = "+".join(OTHER)
    atypical = np.mean([ranks(proxy[k]) for k in names], axis=0)
    concrete = np.array([r["concreteness"] for r in rows])
    words = np.array([r["words"] for r in rows])

    table = np.digitize(concrete, CONCRETE_EDGES) * BINS + bins(atypical)
    rng = np.random.default_rng(SEED)
    chosen = list(np.flatnonzero(is_panel))
    waiting = {c: list(rng.permutation(np.flatnonzero((table == c) & ~is_panel))) for c in range(BINS * BINS)}  # fmt: skip
    subject = [content(r["prompt"]) for r in rows]
    passed_over = 0
    while len(chosen) < PROMPTS:
        # the emptiest cell that still has a candidate takes the next prompt
        filled = np.bincount(table[chosen], minlength=BINS * BINS)
        cell = min((c for c in waiting if waiting[c]), key=lambda c: (filled[c], c))
        candidate = waiting[cell].pop()
        if any(same_subject(subject[candidate], subject[i]) for i in chosen):
            passed_over += 1
            continue
        chosen.append(candidate)
    chosen = np.array(sorted(chosen))

    def describe(idx: np.ndarray) -> dict:
        return {
            "prompts": len(idx),
            "concreteness_with_atypicality_spearman": float(
                stats.spearmanr(concrete[idx], atypical[idx]).statistic
            ),
            "concreteness_with_words_spearman": float(
                stats.spearmanr(concrete[idx], words[idx]).statistic
            ),
            "atypicality_with_words_spearman": float(
                stats.spearmanr(atypical[idx], words[idx]).statistic
            ),
            # the table is cut on the two networks' mean rank; these are each alone
            "concreteness_with_one_network_s_distance_spearman": {
                k: float(stats.spearmanr(concrete[idx], proxy[k][idx]).statistic)
                for k in names
            },
            "distance_between_the_two_networks_spearman": float(
                stats.spearmanr(proxy[names[0]][idx], proxy[names[1]][idx]).statistic
            ),
            "distance_min_median_max": {
                k: [float(v) for v in np.quantile(proxy[k][idx], [0, 0.5, 1])]
                for k in names
            },
            "concreteness_range": [
                float(concrete[idx].min()),
                float(concrete[idx].max()),
            ],
            "concreteness_sd": float(concrete[idx].std()),
            "prompts_rated_below": {
                str(edge): int((concrete[idx] < edge).sum()) for edge in ABSTRACT
            },
            "one_word_prompts": int((words[idx] == 1).sum()),
            "table_concreteness_by_atypicality": np.bincount(
                table[idx], minlength=BINS * BINS
            )
            .reshape(BINS, BINS)
            .tolist(),
        }

    result = {
        "networks": names,
        "concreteness_cut_at": list(CONCRETE_EDGES),
        "passed_over_as_the_same_subject": passed_over,
        "dataset": {
            "configuration": str(DATASET.relative_to(HERE.parent)),
            "runs_per_prompt": RUNS,
            "text_states": LENGTH // 2,
            "invocations_per_network": PROMPTS * RUNS * LENGTH,
        },
        "concreteness_fifths_of_the_pool": [
            float(v) for v in np.quantile(concrete, [0.2, 0.4, 0.6, 0.8])
        ],
        "candidates": {
            "in the pool": len(listed),
            "naming something": sum(r["names_something"] for r in listed),
            "without a first step on both networks": sum(
                not all(r["prompt"] in drawn[k] for k in design) for r in listed
            ),
            "left": n,
        },
        "pool": describe(np.arange(n)),
        "panel": describe(np.flatnonzero(is_panel)),
        "chosen": describe(chosen),
        # the panel's prompts drawn again here, against their stored first captions
        "panel_proxy_redrawn_against_stored_spearman": check,
        "distance_between_networks_spearman_over_the_candidates": {
            "same generator, another captioner": float(
                stats.spearmanr(proxy[names[0]], proxy[names[1]]).statistic
            ),
            "same captioner, another generator": float(
                stats.spearmanr(proxy[names[1]], proxy[other]).statistic
            ),
            "another generator and captioner": float(
                stats.spearmanr(proxy[names[0]], proxy[other]).statistic
            ),
        },
        "chosen_by_category": {
            c: int(sum(rows[i]["category"] == c for i in chosen))
            for c in sorted({rows[i]["category"] for i in chosen})
        },
    }
    (KEPT / "chosen.json").write_text(
        json.dumps(
            [
                {
                    **rows[i],
                    "atypicality": float(atypical[i]),
                    **{
                        f"distance to where runs end, {k}": float(proxy[k][i])
                        for k in names
                    },
                }
                for i in chosen
            ],
            indent=1,
        )
        + "\n"
    )
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    DATASET.write_text(
        json.dumps(
            {
                "networks": [list(pair) for pair in NETWORKS],
                "prompts": [rows[i]["prompt"] for i in chosen],
                "embedding_models": [EMBEDDER],
                "max_length": LENGTH,
                "num_runs": RUNS,
            },
            indent=2,
        )
        + "\n"
    )

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.scatter(concrete, atypical, s=5, color="0.75", label=f"pool ({n})")
    new = chosen[~is_panel[chosen]]
    ax.scatter(concrete[new], atypical[new], s=14, color="tab:blue", label=f"chosen ({len(new)})")  # fmt: skip
    ax.scatter(concrete[is_panel], atypical[is_panel], s=22, color="tab:red", label="panel (20)")  # fmt: skip
    ax.set_xlabel("concreteness of the prompt's words (1 abstract, 5 concrete)")
    ax.set_ylabel("first caption's distance to where runs end\n(rank, mean of two networks)")  # fmt: skip
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(KEPT / f"table.{suffix}", dpi=200)
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("pool", "first", "choose"))
    parser.add_argument("export_dir", nargs="?", type=pathlib.Path)
    args = parser.parse_args()
    if args.command == "choose":
        choose(args.export_dir)
    else:
        {"pool": pool, "first": first}[args.command]()


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main()
