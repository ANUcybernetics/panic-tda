#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "polars>=1.0",
#   "numpy>=2.0",
#   "matplotlib>=3.9",
# ]
# ///
"""What the words of the captions already say about content (TASK-116, first look)

TASK-116 plans to annotate every caption with a language model. Before that
is paid for, this reads the captions of the panel (01a09e21) and the long
follow-up (01a10613) as bags of words, which costs nothing and repeats
exactly, to see which of the task's questions words can answer and which need
the annotator.

1. How long content survives. For each run, the words of its first caption are
   sorted into kinds from fixed lists (colour, number, place and position,
   medium and style, people) with every remaining content word as `other`, and
   the words of the prompt itself as a kind of their own. `kept(t)` is the
   share of a kind's words still in the caption at state `t`. A caption from a
   run of another prompt, same network and state, gives `chance(t)`: the share
   it would hold anyway. Survival is read the way memory is:

       survival(t) = (kept(t) - chance(t)) / (1 - chance(t))

   and it starts below 1 at the first step, because a caption of a redrawn
   image of the same scene already changes words.

2. Where runs end. Per network, the words whose share of captions rises most
   between the first state and the last twenty, with how many prompts they
   reach. Words common to many prompts' endings are the candidates for shared
   defaults.

3. People. The share of captions that mention a man, a woman, or an age, at
   the start and at the end, for the prompts with people as their subject and
   for the rest. These are counts of the captioner's words and describe its
   output. Skin tone is left to the annotator: its words (white, black, dark)
   mostly describe other things.

A word here is a lower-cased run of letters with a final plural `s` removed. A
synonym counts as a loss (bicycle to bike), which the annotator would not
count, so survival read from words is a lower bound.

    ./analysis/caption_words.py 01a09e21_parquet 01a10613_parquet

Results -> analysis/caption_words.json, summary to stdout.
"""

import argparse
import json
import pathlib
import re
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import drift_memory as panel

OUT = pathlib.Path(__file__).with_suffix(".json")

REPORT_STATES = (1, 2, 5, 10, 20, 50, 100, 149, 300, 600, 999)
LAST = 20
ENDPOINT_WORDS = 12
REACHES = 0.25
PEOPLE_PROMPTS = (
    "a man standing in a doorway",
    "a woman reading beside a window",
    "a family dinner in a small kitchen",
    "two friends talking at a cafe",
)


def stem(word: str) -> str:
    return (
        word[:-1] if len(word) > 3 and word.endswith("s") and word[-2] != "s" else word
    )


def words(text: str) -> frozenset[str]:
    return frozenset(stem(w) for w in re.findall(r"[a-z]+", text.lower()))


def listed(text: str) -> frozenset[str]:
    return frozenset(stem(w) for w in text.split())


STOP = listed(
    "a an the this that these those it its they them their there here and or but"
    " nor so yet if then than as of in on at by for with without from to into onto"
    " over under up down out off about is are was were be been being am has have"
    " had do does did can could will would may might shall should must not no very"
    " more most much many some any each every all both few other another such own"
    " same just only also too while when where which who whom whose what why how"
    " image picture photo scene view shot shows show showing depicts depict"
    " depicting features feature featuring appears appear appearing seen visible"
    " captures capture capturing creates create creating suggests suggest"
    " suggesting overall likely slightly quite either through between against"
    " during before after above below near within around across along toward"
    " towards one s t"
)
KINDS = {
    "colour": listed(
        "red blue green yellow orange purple pink brown black white grey gray"
        " golden gold silver beige cream tan teal turquoise maroon violet amber"
        " crimson navy olive bronze copper"
    ),
    "number": listed(
        "two three four five six seven eight nine ten pair couple several multiple"
        " single dozen numerous"
    ),
    "place and position": listed(
        "left right center centre middle foreground background top bottom front"
        " behind beside next side corner edge inside outside indoor outdoor"
        " indoors outdoors upper lower distance distant closer close-up"
    ),
    "medium and style": listed(
        "photograph photography photographic painting painted illustration"
        " illustrated drawing render rendering rendered digital cinematic studio"
        " portrait realistic photorealistic stylized stylised cartoon anime sketch"
        " watercolor watercolour surreal vintage monochrome sepia macro aerial"
        " artwork art"
    ),
    "people": listed(
        "man men woman women person people boy girl child children kid lady"
        " gentleman male female figure individual adult baby toddler teenager"
        " he she his her him"
    ),
}
MALE = listed("man men boy gentleman male he his him")
FEMALE = listed("woman women girl lady female she her")
AGE = listed(
    "young younger old older elderly child children kid baby toddler teenager"
    " teenage aged middle-aged senior youthful"
)


def bags(captions: np.ndarray) -> np.ndarray:
    """(prompt, run, state) captions as sets of words."""
    out = np.empty(captions.shape, dtype=object)
    for index, text in np.ndenumerate(captions):
        out[index] = words(text)
    return out


def survival(sets: np.ndarray, prompts: list[str]) -> dict:
    """Per kind: kept, chance and survival at each state, averaged over runs."""
    n_prompts, n_runs, n_states = sets.shape
    states = [t for t in REPORT_STATES if t < n_states]
    closed = frozenset().union(*KINDS.values())
    kept, chance, sizes = {}, {}, {}
    for p, r in np.ndindex(n_prompts, n_runs):
        first = sets[p, r, 0]
        elsewhere = sets[(p + 1) % n_prompts, r]
        kinds = {kind: first & members for kind, members in KINDS.items()}
        kinds["other"] = first - closed - STOP
        kinds["prompt"] = first & (words(prompts[p]) - STOP)
        for kind, held in kinds.items():
            if not held:
                continue
            kept.setdefault(kind, []).append(
                [len(held & s) / len(held) for s in sets[p, r]]
            )
            chance.setdefault(kind, []).append(
                [len(held & s) / len(held) for s in elsewhere]
            )
            sizes.setdefault(kind, []).append(len(held))
    out = {}
    for kind, rows in kept.items():
        k, c = np.mean(rows, axis=0), np.mean(chance[kind], axis=0)
        s = (k - c) / (1 - c)
        below = np.nonzero(s[1:] < 0.5)[0]
        out[kind] = {
            "runs_with_such_words": len(rows),
            "words_per_run": float(np.mean(sizes[kind])),
            "states": states,
            "kept": [float(k[t]) for t in states],
            "chance": [float(c[t]) for t in states],
            "survival": [float(s[t]) for t in states],
            "first_state_below_half": int(below[0] + 1) if below.size else None,
        }
    return out


def endpoints(sets: np.ndarray) -> list[dict]:
    """Words that gain most between the first caption and the last LAST states."""
    n_prompts, n_runs, _ = sets.shape
    first = Counter(w for s in sets[:, :, 0].ravel() for w in s)
    late = Counter(w for s in sets[:, :, -LAST:].ravel() for w in s)
    by_prompt = [
        Counter(w for s in sets[p, :, -LAST:].ravel() for w in s)
        for p in range(n_prompts)
    ]
    n_first, n_late = n_prompts * n_runs, n_prompts * n_runs * LAST
    gain = {w: late[w] / n_late - first[w] / n_first for w in late if w not in STOP}
    return [
        {
            "word": w,
            "share_of_last_captions": late[w] / n_late,
            "share_of_first_captions": first[w] / n_first,
            "prompts_it_reaches": sum(
                c[w] / (n_runs * LAST) >= REACHES for c in by_prompt
            ),
        }
        for w in sorted(gain, key=gain.get, reverse=True)[:ENDPOINT_WORDS]
    ]


def mentions(sets: np.ndarray, members: frozenset) -> float:
    return float(np.mean([bool(s & members) for s in sets.ravel()]))


def people(sets: np.ndarray, prompts: list[str]) -> dict:
    rows = {p: [prompts.index(p)] for p in PEOPLE_PROMPTS if p in prompts}
    rows["every other prompt"] = [
        i for i, p in enumerate(prompts) if p not in PEOPLE_PROMPTS
    ]
    out = {}
    for name, idx in rows.items():
        out[name] = {
            when: {
                "a man": mentions(chunk, MALE),
                "a woman": mentions(chunk, FEMALE),
                "anyone": mentions(chunk, KINDS["people"]),
                "an age": mentions(chunk, AGE),
            }
            for when, chunk in (
                ("first_ten", sets[idx, :, :10]),
                ("last_twenty", sets[idx, :, -LAST:]),
            )
        }
    return out


def analyse(export: pathlib.Path) -> dict:
    _, prompts, captions = panel.load_cells(export)
    out = {}
    for network, texts in captions.items():
        sets = bags(texts)
        name = " + ".join(json.loads(network))
        out[name] = {
            "words_per_caption": float(
                np.mean([len(t.split()) for t in texts.ravel()])
            ),
            "survival": survival(sets, prompts),
            "endpoints": endpoints(sets),
            "people": people(sets, prompts),
        }
        print(export.name, name, flush=True)
    return {"prompts": prompts, "text_states": int(texts.shape[2]), "networks": out}


def print_summary(title: str, result: dict) -> None:
    networks = result["networks"]
    kinds = [*KINDS, "other", "prompt"]
    last = min(result["text_states"] - 1, REPORT_STATES[-1])
    print(f"\n{title}: survival at the first step, at state 20 and at state {last}")
    print(f"{'network':26}{'words':>6}" + "".join(f"{k[:16]:>18}" for k in kinds))
    for name, r in networks.items():
        cols = ""
        for kind in kinds:
            s = r["survival"].get(kind)
            if s is None:
                cols += f"{'':>18}"
                continue
            at = dict(zip(s["states"], s["survival"], strict=True))
            cols += f"{at[1]:6.2f}{at[20]:6.2f}{at[last]:6.2f}"
        print(f"{name:26}{r['words_per_caption']:6.0f}{cols}")
    counts = {
        kind: [
            r["survival"][kind]["runs_with_such_words"]
            for r in networks.values()
            if kind in r["survival"]
        ]
        for kind in kinds
    }
    print(
        "runs per network with such words in their first caption: "
        + ", ".join(f"{kind} {min(v)}-{max(v)}" for kind, v in counts.items())
    )
    print(f"\n{title}: words that gain most by the end (prompts reached)")
    for name, r in networks.items():
        top = ", ".join(
            f"{e['word']} {e['share_of_last_captions']:.2f} ({e['prompts_it_reaches']})"
            for e in r["endpoints"][:8]
        )
        print(f"{name:26}{top}")
    print(
        f"\n{title}: share of captions that mention a man / a woman, first ten then last twenty"
    )
    for row in next(iter(networks.values()))["people"]:
        table = [r["people"][row] for r in networks.values()]

        def mean(when: str, who: str, table: list = table) -> float:
            return float(np.mean([t[when][who] for t in table]))

        print(
            f"{row:38}"
            f"{mean('first_ten', 'a man'):.2f} / {mean('first_ten', 'a woman'):.2f}"
            f"   then   "
            f"{mean('last_twenty', 'a man'):.2f} / {mean('last_twenty', 'a woman'):.2f}"
            f"   (anyone: {mean('first_ten', 'anyone'):.2f} then "
            f"{mean('last_twenty', 'anyone'):.2f})"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("panel_export", type=pathlib.Path)
    parser.add_argument("follow_up_export", type=pathlib.Path)
    args = parser.parse_args()
    result = {
        "panel": analyse(args.panel_export),
        "follow_up": analyse(args.follow_up_export),
    }
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print_summary("Panel", result["panel"])
    print_summary("Follow-up", result["follow_up"])


if __name__ == "__main__":
    main()
