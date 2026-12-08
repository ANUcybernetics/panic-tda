#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "polars>=1.0",
#   "numpy>=2.0",
#   "scipy>=1.13",
#   "matplotlib>=3.9",
# ]
# ///
"""Does embedding distance track judged similarity? (TASK-118 AC#2, first pass)

Every distance result reads an embedder's distance as a difference in meaning.
The two embedders tried agree on most claims and only moderately on single
pairs of captions (`embedder_robustness.py`), and they disagree on whether
runs of different prompts end closer together than they start. This sets both
against a judge who reads the captions.

The judge here is a language model, so this is the cheaper first pass that
TASK-118 allows; a subsample is set aside for people to rate.

`sample` draws three sets of caption pairs from the panel (01a09e21) and the
long follow-up (01a10613), always two captions from one network:

    convergence   two runs of different prompts, once early (text state 5)
                  and once late (five states from the end): the same two runs
                  at both times
    calibration   pairs of every kind (two states of a run at several lags,
                  two runs of a prompt, runs of different prompts), drawn
                  evenly over the range of Qwen3Embed's distance within each
                  captioner
    disagreement  pairs on which the two embedders' ranks differ most, half
                  each way

The pairs are shuffled into batches that carry the two captions and nothing
else. For each pair the judge gives two scores from 0 to 100: how alike the
scenes described are (subjects, objects, setting, action), and how alike the
manner of describing is (vocabulary, tone, attention to mood, light and
technique), whatever is described. A tenth of the pairs appear in two batches,
which gives the judge's agreement with itself.

`summarise` reads the scores back and reports: how well each embedder's
distance ranks the judged scene and manner scores, within captioner; which
embedder the judge sides with where they disagree; and whether the judge sees
runs of different prompts as closer late than early.

    ./analysis/judged_similarity.py sample 01a09e21_parquet 01a10613_parquet
    (the batches under output/judged_similarity/batches/ are judged)
    ./analysis/judged_similarity.py summarise

The pairs and the scores given are kept in analysis/judged_similarity/, since a
judge's scores cannot be recomputed. Results -> analysis/judged_similarity.json.
"""

import argparse
import json
import pathlib
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import itertools

import drift_memory as panel

HERE = pathlib.Path(__file__).parent
OUT = pathlib.Path(__file__).with_suffix(".json")
KEPT = pathlib.Path(__file__).with_suffix("")
WORK = HERE.parent / "output" / "judged_similarity"
SECOND = HERE.parent / "output" / "second_embedder"

SEED = 0
EARLY, FROM_END = 5, 5
CONVERGENCE_PAIRS = {"panel": 5, "follow_up": 15}  # pairs of runs per network
LAGS = (1, 5, 20, 100, 400)
STATES = (5, 50, 140, 500, 990)
POOL_PER_NETWORK = 400
DISTANCE_BINS, PER_BIN = 8, 5
DISAGREEMENT = 60
DISAGREEMENT_TOP = 0.05
REPEATED = 0.1
BATCH = 24
FOR_PEOPLE = 60
SCORES = ("scene", "manner")
# a scene score from which the judge's anchors say a subject or a setting is shared
SHARES = 30


def captioner(network: str) -> str:
    return json.loads(network)[1]


def load(exports: dict[str, pathlib.Path]) -> dict:
    """experiment -> network -> (Qwen3Embed vectors, captions)."""
    data = {}
    for name, export in exports.items():
        cells, _, captions = panel.load_cells(export)
        data[name] = {n: (cells[n], captions[n]) for n in cells}
    return data


def second_vectors() -> tuple[dict, np.ndarray]:
    texts = json.loads((SECOND / "captions.json").read_text())
    return {t: i for i, t in enumerate(texts)}, np.load(SECOND / "vectors.npy")


def convergence(data: dict, rng: np.random.Generator) -> list[dict]:
    pairs = []
    for experiment, networks in data.items():
        for network, (x, _) in networks.items():
            prompts, runs, states, _ = x.shape
            for _ in range(CONVERGENCE_PAIRS[experiment]):
                p, q = rng.choice(prompts, 2, replace=False)
                r, s = rng.integers(runs, size=2)
                for when, t in (("early", EARLY), ("late", states - FROM_END)):
                    pairs.append(
                        {
                            "set": "convergence",
                            "kind": "different prompts",
                            "when": when,
                            "experiment": experiment,
                            "network": network,
                            "a": [int(p), int(r), int(t)],
                            "b": [int(q), int(s), int(t)],
                        }
                    )
    return pairs


def pool(data: dict, rng: np.random.Generator) -> list[dict]:
    """Candidate pairs of every kind, POOL_PER_NETWORK from each network."""
    pairs = []
    for experiment, networks in data.items():
        for network, (x, _) in networks.items():
            prompts, runs, states, _ = x.shape
            lags = [k for k in LAGS if k < states - 1]
            times = [t for t in STATES if t < states]
            for _ in range(POOL_PER_NETWORK):
                kind = rng.choice(["one run", "one prompt", "different prompts"])
                p, r = int(rng.integers(prompts)), int(rng.integers(runs))
                if kind == "one run":
                    k = int(rng.choice(lags))
                    t = int(rng.integers(states - k))
                    a, b = [p, r, t], [p, r, t + k]
                elif kind == "one prompt":
                    t = int(rng.choice(times))
                    s = int(rng.choice([i for i in range(runs) if i != r]))
                    a, b = [p, r, t], [p, s, t]
                else:
                    t = int(rng.choice(times))
                    q = int(rng.choice([i for i in range(prompts) if i != p]))
                    a, b = [p, r, t], [q, int(rng.integers(runs)), t]
                pairs.append(
                    {
                        "kind": str(kind),
                        "experiment": experiment,
                        "network": network,
                        "a": a,
                        "b": b,
                    }
                )
    return pairs


def measure(pairs: list[dict], data: dict, lookup: dict, second: np.ndarray) -> None:
    """Add both embedders' distances and the two captions to each pair."""
    for pair in pairs:
        x, captions = data[pair["experiment"]][pair["network"]]
        (p, r, t), (q, s, u) = pair["a"], pair["b"]
        pair["texts"] = [str(captions[p, r, t]), str(captions[q, s, u])]
        pair["qwen"] = float(1.0 - x[p, r, t] @ x[q, s, u])
        va, vb = (second[lookup[text]].astype(np.float64) for text in pair["texts"])
        pair["bge"] = float(1.0 - va @ vb)


def calibration(candidates: list[dict], rng: np.random.Generator) -> list[dict]:
    chosen = []
    for name in sorted({captioner(c["network"]) for c in candidates}):
        mine = [c for c in candidates if captioner(c["network"]) == name]
        d = np.array([c["qwen"] for c in mine])
        edges = np.linspace(d.min(), np.quantile(d, 0.99), DISTANCE_BINS + 1)
        for lo, hi in itertools.pairwise(edges):
            inside = [c for c, v in zip(mine, d, strict=True) if lo <= v <= hi]
            take = rng.choice(len(inside), min(PER_BIN, len(inside)), replace=False)
            chosen += [{**inside[i], "set": "calibration"} for i in take]
    return chosen


def disagreement(
    candidates: list[dict], taken: list[dict], rng: np.random.Generator
) -> list[dict]:
    """Pairs the embedders rank most differently, ranked within their captioner."""
    used = {json.dumps([c["experiment"], c["network"], c["a"], c["b"]]) for c in taken}
    chosen = []
    names = sorted({captioner(c["network"]) for c in candidates})
    for name in names:
        mine = [
            c
            for c in candidates
            if captioner(c["network"]) == name
            and json.dumps([c["experiment"], c["network"], c["a"], c["b"]]) not in used
            and c["texts"][0] != c["texts"][1]
        ]
        gap = stats.rankdata([c["qwen"] for c in mine]) - stats.rankdata(
            [c["bge"] for c in mine]
        )
        top = max(1, int(len(mine) * DISAGREEMENT_TOP))
        for order, which in ((np.argsort(gap), "qwen closer"), (np.argsort(-gap), "bge closer")):  # fmt: skip
            take = rng.choice(order[:top], DISAGREEMENT // (2 * len(names)), replace=False)  # fmt: skip
            chosen += [{**mine[i], "set": "disagreement", "which": which} for i in take]
    return chosen


def sample(panel_export: pathlib.Path, follow_up_export: pathlib.Path) -> None:
    rng = np.random.default_rng(SEED)
    data = load({"panel": panel_export, "follow_up": follow_up_export})
    lookup, second = second_vectors()
    pairs = convergence(data, rng)
    candidates = pool(data, rng)
    measure(pairs, data, lookup, second)
    measure(candidates, data, lookup, second)
    pairs += calibration(candidates, rng)
    pairs += disagreement(candidates, pairs, rng)
    for i, pair in enumerate(pairs):
        pair["id"] = f"p{i:04d}"

    # what the judge sees: the two captions in a random order, under a fresh label
    shown = []
    order = rng.permutation(len(pairs))
    repeats = rng.choice(len(pairs), int(len(pairs) * REPEATED), replace=False)
    for n, i in enumerate([*order, *rng.permutation(repeats)]):
        flip = bool(rng.integers(2))
        texts = pairs[i]["texts"][::-1] if flip else pairs[i]["texts"]
        shown.append({"label": f"j{n:04d}", "pair": pairs[i]["id"], "texts": texts})

    (WORK / "batches").mkdir(parents=True, exist_ok=True)
    (WORK / "scores").mkdir(exist_ok=True)
    for b in range(0, len(shown), BATCH):
        (WORK / "batches" / f"{b // BATCH:02d}.json").write_text(
            json.dumps(
                [
                    {
                        "label": s["label"],
                        "first": s["texts"][0],
                        "second": s["texts"][1],
                    }
                    for s in shown[b : b + BATCH]
                ],
                indent=1,
            )
        )
    KEPT.mkdir(exist_ok=True)
    (KEPT / "pairs.json").write_text(
        json.dumps(
            {
                "pairs": [{k: v for k, v in p.items() if k != "texts"} for p in pairs],
                "shown": [{"label": s["label"], "pair": s["pair"]} for s in shown],
            },
            indent=1,
        )
        + "\n"
    )
    # for people: calibration pairs, spread over the distance range
    people = [p for p in pairs if p["set"] == "calibration"]
    people = [people[i] for i in rng.choice(len(people), FOR_PEOPLE, replace=False)]
    (KEPT / "for_people.json").write_text(
        json.dumps(
            [
                {
                    "pair": p["id"],
                    "first": p["texts"][0],
                    "second": p["texts"][1],
                    "scene": None,
                    "manner": None,
                }
                for p in people
            ],
            indent=1,
        )
        + "\n"
    )
    counts = {s: sum(p["set"] == s for p in pairs) for s in ("convergence", "calibration", "disagreement")}  # fmt: skip
    print(counts, f"{len(shown)} shown in {-(-len(shown) // BATCH)} batches")


def runs_of(pair: dict) -> str:
    return json.dumps(
        [pair["experiment"], pair["network"], pair["a"][:2], pair["b"][:2]]
    )


def spearman(a, b) -> float:
    return float(stats.spearmanr(a, b).statistic)


def summarise() -> None:
    kept = json.loads((KEPT / "pairs.json").read_text())
    pairs = {p["id"]: p for p in kept["pairs"]}
    label_to_pair = {s["label"]: s["pair"] for s in kept["shown"]}
    given: dict[str, list[dict]] = {}
    files = sorted((WORK / "scores").glob("*.json"))
    raw = []
    for file in files:
        for row in json.loads(file.read_text()):
            pair = label_to_pair[row["label"]]
            score = {k: float(row[k]) for k in SCORES}
            given.setdefault(pair, []).append(score)
            raw.append({"label": row["label"], **score})
    (KEPT / "scores.json").write_text(json.dumps(raw, indent=1) + "\n")
    missing = sorted(set(pairs) - set(given))
    twice = [v for v in given.values() if len(v) > 1]
    mean = {
        pid: {k: float(np.mean([s[k] for s in v])) for k in SCORES}
        for pid, v in given.items()
    }

    def column(ids: list[str], key: str) -> np.ndarray:
        return np.array([mean[i][key] if key in SCORES else pairs[i][key] for i in ids])

    judged = [i for i in pairs if i in mean]
    names = sorted({captioner(pairs[i]["network"]) for i in judged})

    tracking = {}
    for name in [*names, "every captioner, mean of the four"]:
        row = {}
        for score in SCORES:
            for embedder in ("qwen", "bge"):
                if name in names:
                    ids = [
                        i
                        for i in judged
                        if pairs[i]["set"] == "calibration"
                        and captioner(pairs[i]["network"]) == name
                    ]
                    row[f"{embedder} distance with {score}"] = spearman(
                        column(ids, embedder), column(ids, score)
                    )
                    row["pairs"] = len(ids)
                else:
                    row[f"{embedder} distance with {score}"] = float(
                        np.mean(
                            [
                                tracking[n][f"{embedder} distance with {score}"]
                                for n in names
                            ]
                        )
                    )
        tracking[name] = row

    sides = {}
    for which in ("qwen closer", "bge closer"):
        ids = [i for i in judged if pairs[i].get("which") == which]
        sides[which] = {
            "pairs": len(ids),
            **{f"{k}_mean": float(column(ids, k).mean()) for k in SCORES},
            "qwen_distance": float(column(ids, "qwen").mean()),
            "bge_distance": float(column(ids, "bge").mean()),
        }

    converge = {}
    for experiment in ("panel", "follow_up", "both"):
        rows = [
            pairs[i]
            for i in judged
            if pairs[i]["set"] == "convergence"
            and experiment in (pairs[i]["experiment"], "both")
        ]
        early = {runs_of(r): r for r in rows if r["when"] == "early"}
        late = {runs_of(r): r for r in rows if r["when"] == "late"}
        both = sorted(set(early) & set(late))
        out = {"pairs_of_runs": len(both)}
        changes = {}
        for key in (*SCORES, "qwen", "bge"):
            e = np.array([mean[early[k]["id"]][key] if key in SCORES else early[k][key] for k in both])  # fmt: skip
            late_values = np.array([mean[late[k]["id"]][key] if key in SCORES else late[k][key] for k in both])  # fmt: skip
            change = changes[key] = late_values - e
            out[key] = {
                "early": float(e.mean()),
                "late": float(late_values.mean()),
                "change": float(change.mean()),
                "standard_error": float(change.std(ddof=1) / np.sqrt(len(both))),
                "p_wilcoxon": float(stats.wilcoxon(change).pvalue),
            }
            if key == "scene":
                # the anchor for sharing a subject or a setting
                out[key] |= {
                    "share_at_or_above_30_early": float((e >= SHARES).mean()),
                    "share_at_or_above_30_late": float((late_values >= SHARES).mean()),
                    "median_early": float(np.median(e)),
                    "median_late": float(np.median(late_values)),
                    "pairs_that_rose": int((change > 0).sum()),
                    "pairs_that_fell": int((change < 0).sum()),
                }
        for embedder in ("qwen", "bge"):
            out[embedder]["change_with_change_in_scene_spearman"] = spearman(
                changes[embedder], changes["scene"]
            )
        converge[experiment] = out

    result = {
        "judge": json.loads((KEPT / "judge.json").read_text()),
        "pairs": len(pairs),
        "pairs_judged": len(judged),
        "pairs_not_judged": missing,
        "judge_against_itself": {
            "pairs_scored_twice": len(twice),
            **{
                f"{k}_spearman": spearman(
                    [v[0][k] for v in twice], [v[1][k] for v in twice]
                )
                for k in SCORES
            },
            **{
                f"{k}_mean_absolute_difference": float(
                    np.mean([abs(v[0][k] - v[1][k]) for v in twice])
                )
                for k in SCORES
            },
        },
        "scene_with_manner_spearman": spearman(
            column(judged, "scene"), column(judged, "manner")
        ),
        "distance_against_judgement_on_calibration_pairs": tracking,
        "where_the_embedders_disagree": sides,
        "different_prompts_early_and_late": converge,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "pairs_not_judged"}, indent=2
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("sample")
    p.add_argument("panel_export", type=pathlib.Path)
    p.add_argument("follow_up_export", type=pathlib.Path)
    sub.add_parser("summarise")
    args = parser.parse_args()
    if args.command == "sample":
        sample(args.panel_export, args.follow_up_export)
    else:
        summarise()


if __name__ == "__main__":
    main()
