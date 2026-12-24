#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "polars>=1.0",
#   "numpy>=2.0",
#   "matplotlib>=3.9",
# ]
# ///
"""Do two runs of a prompt lose the same things? A direct test of `who_decides.py`

`who_decides.py` infers from mean distances that twins lose mostly the same parts of
a prompt and networks different parts. Mean distances cannot rule out that two errors
cancel: each run losing things of its own, and both gaining something new in common.
This follows named objects, from the annotations of TASK-116.

- selectivity: of the n objects that the first captions of both runs of a pair list,
  one run still has a at a later state, the other b, and both have c. If which ones
  they keep is independent, c is ab / n on average. Selectivity is the sum of
  c - ab / n over its largest possible value, min(a, b) - ab / n. 0 is independent
  losses and 1 the same losses, whatever the number lost. For twins, and for pairs of
  the same prompt in networks that share a captioner, a generator or neither
- ceiling: a run against itself one state later, since a caption may leave out a thing
  that is still in the picture
- origin: of the objects both twins list late, in excess of what runs of other prompts
  in the network list, the share that was in both first captions, in one, in neither

Set before it was run: twins losing the same things needs a selectivity above 0, above
that of pairs in different networks, and above half of the ceiling, over states 20-149
of the panel (01a09e21). An object is kept if the annotation lists it (`listed`) or if
its noun is anywhere in the caption (`in the text`); only the second has a ceiling.
The long follow-up (01a10613) is read the same way.

    ./analysis/same_losses.py 01a09e21_parquet 01a10613_parquet

Added after the first reading: the same with the things that are common in the network
whatever the prompt left out, in case twins agree only on those.

Intervals resample prompts in the panel, and runs within a prompt in the follow-up.
Results -> analysis/same_losses.json, summary to stdout.
"""

import argparse
import json
import pathlib
import sys
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import caption_content as content
import caption_words as lexical
import drift_memory as panel

OUT = pathlib.Path(__file__).with_suffix(".json")
STATES = {
    "panel": (1, 5, 20, 50, 100, 149),
    "follow_up": (1, 5, 20, 50, 100, 150, 250, 400, 650, 999),
}
LATE = {"panel": (20, 50, 100, 149), "follow_up": (250, 400, 650, 999)}
BOOTSTRAPS = 1000
NONE: frozenset = frozenset()
COMMON = 0.05  # of a network's runs of other prompts
PAIRS = ("twins", "same captioner", "same generator", "neither shared")


def terms(first: frozenset, a: frozenset, b: frozenset) -> np.ndarray:
    """Observed less expected agreement, and the most it could be."""
    n = len(first)
    if n < 2:
        return np.zeros(2)
    x, y = len(first & a), len(first & b)
    expected = x * y / n
    return np.array([len(first & a & b) - expected, min(x, y) - expected])


def kind(m: str, n: str) -> str:
    if m == n:
        return "twins"
    (g, k), (h, j) = m.split(" + "), n.split(" + ")
    return "same captioner" if k == j else "same generator" if g == h else "neither shared"  # fmt: skip


def tastes(runs: dict, states: tuple) -> dict:
    """(network, prompt, state) -> what COMMON of its runs of other prompts have."""
    out = {}
    for n, cell in runs.items():
        for prompt in {p for p, _ in cell}:
            for t in states:
                there = [
                    x[t][0] for (p, _), x in cell.items() if p != prompt and t in x
                ]
                count = Counter(w for words in there for w in words)
                out[n, prompt, t] = frozenset(w for w, c in count.items() if c >= COMMON * len(there))  # fmt: skip
    return out


def selectivity(runs: dict, prompt: str, picks: dict, states: tuple, drop: frozenset, taste: dict) -> dict:  # fmt: skip
    """pair kind -> state -> terms, summed. `picks`: network -> run numbers drawn."""
    out = defaultdict(lambda: np.zeros((len(states), 2)))
    mine = [(n, r) for n, rs in picks.items() for r in rs if 0 in runs[n].get((prompt, r), {})]  # fmt: skip
    for (m, q), (n, r) in combinations(mine, 2):
        if m == n and q == r:
            continue
        a, b = runs[m][(prompt, q)], runs[n][(prompt, r)]
        first = (a[0][0] & b[0][0]) - drop
        for i, t in enumerate(states):
            if t in a and t in b:
                out[kind(m, n)][i] += terms(first - taste.get((m, prompt, t), NONE) - taste.get((n, prompt, t), NONE), a[t][0], b[t][0])  # fmt: skip
    for n, r in mine:
        a = runs[n][(prompt, r)]
        for i, t in enumerate(states):
            if t in a and a[t][1] is not None:
                out["itself a state earlier"][i] += terms(a[0][0] - drop - taste.get((n, prompt, t), NONE), a[t][0], a[t][1])  # fmt: skip
    return out


def origins(cell: dict, prompt: str, picks: list, states: tuple) -> np.ndarray:
    """(state, in both firsts / one / neither): twins' shared objects beyond strangers'."""
    out = np.zeros((len(states), 3))
    others = [x for (p, _), x in cell.items() if p != prompt]
    for i, t in enumerate(states):
        there = [x[t][0] for x in others if t in x]
        rate = defaultdict(float)
        for words in there:
            for w in words:
                rate[w] += 1 / len(there)
        for q, r in combinations(picks, 2):
            a, b = cell.get((prompt, q), {}), cell.get((prompt, r), {})
            if q == r or not {0, t} <= a.keys() or not {0, t} <= b.keys():
                continue
            for x, y in ((a, b), (b, a)):
                for w in x[t][0]:
                    firsts = (w in x[0][1]) + (w in y[0][1])
                    out[i, 2 - firsts] += (w in y[t][0]) - rate[w]
    return out


def ratio(x: np.ndarray) -> np.ndarray:
    return x[..., 0] / x[..., 1]


def bounds(draws: list) -> list:
    return np.percentile(draws, [2.5, 97.5], axis=0).T.round(3).tolist()


def read(runs: dict, prompts: list, which: str, leaving_out: str) -> dict:
    states, late = STATES[which], [STATES[which].index(t) for t in LATE[which]]
    numbers = sorted({r for cell in runs.values() for _, r in cell})
    rng = np.random.default_rng(0)
    taste = (
        tastes(runs, states) if leaving_out == "what the network often shows" else {}
    )

    def one(prompt: str, picks: dict) -> tuple[dict, np.ndarray]:
        drop = (
            lexical.words(prompt)
            if leaving_out == "the prompt's words"
            else frozenset()
        )
        origin = sum(origins(runs[n], prompt, rs, states) for n, rs in picks.items())
        return selectivity(runs, prompt, picks, states, drop, taste), origin

    def total(parts: list) -> dict:
        kinds = {k for sel, _ in parts for k in sel}
        out = {k: sum(sel[k] for sel, _ in parts if k in sel) for k in kinds}
        return out | {"origin": sum(o for _, o in parts)}

    def figures(t: dict) -> dict:
        out = {k: np.append(ratio(v), ratio(v[late].sum(axis=0))) for k, v in t.items() if k != "origin"}  # fmt: skip
        o = np.vstack([t["origin"], t["origin"][late].sum(axis=0)])
        share = o / o.sum(axis=1, keepdims=True)
        return out | {f"origin: {k}": share[:, i] for i, k in enumerate(("both firsts", "one first", "neither"))}  # fmt: skip

    everyone = {n: numbers for n in runs}
    whole = [one(p, everyone) for p in prompts]
    seen = figures(total(whole))
    if which == "panel":
        draws = [figures(total([whole[i] for i in rng.integers(0, len(prompts), len(prompts))])) for _ in range(BOOTSTRAPS)]  # fmt: skip
    else:
        draws = [
            figures(total([one(p, {n: list(rng.choice(numbers, len(numbers))) for n in runs}) for p in prompts]))
            for _ in range(BOOTSTRAPS // 10)
        ]  # fmt: skip
    drawn = {k: np.array([d[k] for d in draws]) for k in seen}
    others = [k for k in PAIRS[1:] if k in seen]
    return {
        "columns": [*states, "late"],
        **{k: {"value": v.round(3).tolist(), "interval": bounds(drawn[k])} for k, v in seen.items()},
        "twins less other pairs, late": {
            k: {"value": round(float(seen["twins"][-1] - seen[k][-1]), 3), "interval": bounds(drawn["twins"][:, -1] - drawn[k][:, -1])}
            for k in others
        },
    }  # fmt: skip


def load(exports: dict) -> dict:
    """measure -> experiment -> network -> (prompt, run) -> state -> (kept, kept a state
    earlier). State 0 holds the listed objects of the first caption, which are the ones
    followed, and all that the measure finds in it, for telling what is new."""
    listed = dict(zip(exports, content.load().values(), strict=True))
    vocabulary = frozenset().union(
        *(s["objects"] for e in listed.values() for c in e.values() for r in c.values() for s in r.values())
    )  # fmt: skip
    out = {"listed": {}, "in the text": {}}
    for which, export in exports.items():
        _, prompts, captions = panel.load_cells(export)
        lists, texts = {}, {}
        for network, text in captions.items():
            name = " + ".join(json.loads(network))
            cell = listed[which][name]
            numbers = sorted({r for _, r in cell})
            assert len(numbers) == text.shape[1]
            lists[name] = {k: {t: (s["objects"], s["objects"] if t == 0 else None) for t, s in run.items()} for k, run in cell.items()}  # fmt: skip
            texts[name] = {}
            for (p, r), run in cell.items():
                if 0 not in run:
                    continue
                words = text[prompts.index(p), numbers.index(r)]
                texts[name][(p, r)] = {
                    0: (run[0]["objects"], lexical.words(words[0]) & vocabulary)
                } | {
                    t: (
                        lexical.words(words[t]) & vocabulary,
                        lexical.words(words[t - 1]) & vocabulary if t > 1 else None,
                    )
                    for t in STATES[which]
                }
        out["listed"][which], out["in the text"][which] = lists, texts
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("panel_export", type=pathlib.Path)
    parser.add_argument("follow_up_export", type=pathlib.Path)
    args = parser.parse_args()
    exports = {"panel": args.panel_export, "follow_up": args.follow_up_export}
    result: dict = {}
    for measure, experiments in load(exports).items():
        for which, runs in experiments.items():
            prompts = sorted({p for cell in runs.values() for p, _ in cell})
            for out in (
                "nothing",
                "the prompt's words",
                "what the network often shows",
            ):
                name = f"{which}, {measure}, leaving out {out}"
                result[name] = r = read(runs, prompts, which, out)
                print(f"\n== {name}: states {r['columns']}")
                for k, v in r.items():
                    if k == "twins less other pairs, late":
                        print("  ", k, v)
                    elif k != "columns":
                        print(f"   {k:24}", np.round(v["value"], 2), "late", v["interval"][-1])  # fmt: skip
    OUT.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
