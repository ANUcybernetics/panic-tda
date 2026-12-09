#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "polars>=1.0",
#   "numpy>=2.0",
#   "matplotlib>=3.9",
# ]
# ///
"""What a run keeps of its first caption, and what it ends up describing (TASK-116)

`caption_annotation.py` annotated a sample of the captions of the panel
(01a09e21) and the long follow-up (01a10613), spaced evenly in the logarithm of
the text state. This reads those annotations. The annotator has not been
checked against people's labels yet, so every figure here describes the
annotator's reading of the captions.

1. Survival. For each run, what the annotation of its first caption holds is
   followed through the later sampled states: the objects and the colour words
   as sets, and whether the scene is indoors and whether anyone is present as
   single values. `kept(t)` is the share of the first
   caption's objects (or colours) still listed at state `t`, or the share of
   runs whose value is unchanged. The runs of other prompts on the same
   network at the same state give `chance(t)`, and survival is read the way
   memory is:

       survival(t) = (kept(t) - chance(t)) / (1 - chance(t))

   Objects are in the caption's own words, so a synonym counts as a loss, and a
   list is cut at twelve. Survival is read within a network, against what its
   captioner mentioned first. The medium is not followed: two captioners
   rarely name one and the other two nearly always say photograph.

2. Where runs end. Per network, the object words whose share of runs rises
   most between the first and the last sampled state, with how many prompts
   each reaches; then the words that gain in the most networks. Beside them,
   the shares of runs at the start and the end that are indoors, name a medium,
   use an evaluative word and have anyone in them.

3. People. For the prompts with people as their subject: the share of
   captions with anyone in them, with a man, with a woman, with a stated age
   and with each age, by state. For the other prompts, the share with anyone
   in them.

    ./analysis/caption_content.py

Reads output/caption_annotation/annotations.jsonl (untracked) and the sample
from the database. Results -> analysis/caption_content.json, summary to stdout.
"""

import json
import pathlib
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import caption_annotation as annotation
import caption_words as lexical

OUT = pathlib.Path(__file__).with_suffix(".json")

SETS = ("objects", "colours")
VALUES = ("indoors", "anyone present")
FIELDS = (*SETS, *VALUES)
ENDPOINT_WORDS = 10
# a word counts as an ending of a network when this share of its runs list it
COMMON = 0.2
MEDIA = {"photo": "photograph", "photography": "photograph", "image": None}
AGES = ("child", "young adult", "adult", "older adult")


def reading(a: dict) -> dict:
    """One annotation, reduced to what is followed."""
    people = a["people"]
    medium = a["medium"].strip().lower() if isinstance(a["medium"], str) else None
    return {
        "objects": annotation.bag(a["objects"]),
        "colours": annotation.bag(a["colours"]),
        "evaluative": bool(a["evaluative"]),
        "indoors": a["indoors"] if isinstance(a["indoors"], bool) else None,
        "medium": MEDIA.get(medium, medium),
        "anyone present": bool(people["present"]),
        "gender": frozenset(g for g in people["gender"] or [] if g != "unstated"),
        "age": frozenset(g for g in people["age"] or [] if g in AGES),
    }


def load() -> dict:
    """experiment -> network -> (prompt, run) -> text state -> reading"""
    replies = annotation.done()
    runs = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for row in annotation.sampled():
        a = annotation.parse(replies[row["caption"]])
        if annotation.usable(a):
            network = " + ".join(row["network"])
            runs[row["experiment"]][network][(row["prompt"], row["run"])][
                row["text_state"]
            ] = reading(a)
    return runs


def kept_of(first: dict, later: dict, field: str) -> float | None:
    """How much of `first`'s field `later` still holds, or None if nothing to keep."""
    if field in SETS:
        return (
            len(first[field] & later[field]) / len(first[field])
            if first[field]
            else None
        )
    if first[field] is None:
        return None
    return float(first[field] == later[field])


def mean(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def survival(network: dict, states: tuple) -> dict:
    out = {}
    for field in FIELDS:
        rows = []
        for t in states[1:]:
            kept, chance = [], []
            for (prompt, run), by_state in network.items():
                if 0 not in by_state or t not in by_state:
                    continue
                k = kept_of(by_state[0], by_state[t], field)
                if k is None:
                    continue
                kept.append(k)
                chance.append(
                    mean(
                        [
                            kept_of(by_state[0], other[t], field)
                            for (p, _), other in network.items()
                            if p != prompt and t in other
                        ]
                    )
                )
            k, c = mean(kept), mean(chance)
            rows.append(
                {
                    "text_state": t,
                    "runs": len(kept),
                    "kept": k,
                    "chance": c,
                    "survival": (k - c) / (1 - c) if kept and c < 1 else None,
                }
            )
        out[field] = rows
    return out


def half_life(rows: list[dict]) -> float | None:
    """The text state at which survival first falls to a half, read on log(1 + t)."""
    before = (0, 1.0)
    for row in rows:
        s = row["survival"]
        if s is None:
            continue
        if s <= 0.5:
            (t0, s0), t1 = before, row["text_state"]
            x = np.log1p(t0) + (s0 - 0.5) / (s0 - s) * (np.log1p(t1) - np.log1p(t0))
            return float(np.expm1(x))
        before = (row["text_state"], s)
    return None


def endpoints(network: dict, last: int) -> dict:
    runs = [by for by in network.values() if 0 in by and last in by]
    prompts_of = defaultdict(set)
    start, end = Counter(), Counter()
    for (prompt, _), by in network.items():
        if 0 in by and last in by:
            start.update(by[0]["objects"])
            end.update(by[last]["objects"])
            for word in by[last]["objects"]:
                prompts_of[word].add(prompt)
    n = len(runs)
    gains = sorted(end, key=lambda w: (start[w] - end[w], w))[:ENDPOINT_WORDS]
    media = Counter(by[last]["medium"] for by in runs if by[last]["medium"])
    return {
        "runs": n,
        "objects_gaining": [
            {
                "word": w,
                "share_at_start": start[w] / n,
                "share_at_end": end[w] / n,
                "prompts": len(prompts_of[w]),
            }
            for w in gains
        ],
        "common_at_end": sorted(w for w in end if end[w] / n >= COMMON),
        "shares": {
            name: {
                "start": mean([test(by[0]) for by in runs]),
                "end": mean([test(by[last]) for by in runs]),
            }
            for name, test in (
                ("indoors, of those that say", lambda r: r["indoors"]),
                ("names a medium", lambda r: r["medium"] is not None),
                ("uses an evaluative word", lambda r: r["evaluative"]),
                ("anyone present", lambda r: r["anyone present"]),
            )
        },
        "media_at_end": dict(media.most_common(4)),
    }


def people(networks: dict, states: tuple, subject: bool, captioner: str | None) -> list:
    rows = []
    for t in states:
        readings = [
            by[t]
            for name, network in networks.items()
            if captioner is None or name.endswith(" + " + captioner)
            for (prompt, _), by in network.items()
            if (prompt in lexical.PEOPLE_PROMPTS) == subject and t in by
        ]
        present = [r for r in readings if r["anyone present"]]
        row = {
            "text_state": t,
            "captions": len(readings),
            "anyone_present": mean([r["anyone present"] for r in readings]),
        }
        if subject:
            row |= {
                "a_man": mean(["man" in r["gender"] for r in readings]),
                "a_woman": mean(["woman" in r["gender"] for r in readings]),
                "age_stated_where_present": mean([bool(r["age"]) for r in present]),
                "ages_where_stated": {
                    age: mean([age in r["age"] for r in present if r["age"]])
                    for age in AGES
                },
            }
        rows.append(row)
    return rows


def analyse(networks: dict, states: tuple) -> dict:
    by_network = {}
    for name, network in sorted(networks.items()):
        s = survival(network, states)
        by_network[name] = {
            "survival": s,
            "half_life": {field: half_life(rows) for field, rows in s.items()},
            "endpoints": endpoints(network, states[-1]),
        }
    shared = Counter(
        w for r in by_network.values() for w in r["endpoints"]["common_at_end"]
    )
    gaining = Counter(
        row["word"]
        for r in by_network.values()
        for row in r["endpoints"]["objects_gaining"]
    )
    captioners = sorted({name.split(" + ")[1] for name in networks})
    return {
        "text_states": list(states),
        "networks": by_network,
        "objects_common_at_the_end_by_networks": dict(shared.most_common(20)),
        "objects_gaining_by_networks": dict(gaining.most_common(20)),
        "people": {
            "prompts_with_people_as_subject": {
                "all": people(networks, states, True, None),
                **{c: people(networks, states, True, c) for c in captioners},
            },
            "other_prompts": people(networks, states, False, None),
        },
    }


def spread(values: list) -> str:
    values = [v for v in values if v is not None]
    if not values:
        return f"{'':>16}"
    return f"{np.median(values):6.2f} {min(values):4.2f}-{max(values):4.2f}"


def print_summary(title: str, result: dict) -> None:
    networks = result["networks"]
    print(f"{title}: {len(networks)} networks")
    print("survival by text state: median over networks, range")
    states = result["text_states"][1:]
    print(f"{'':16}" + "".join(f"{t:>17}" for t in states))
    for field in FIELDS:
        cols = "".join(
            " "
            + spread([r["survival"][field][i]["survival"] for r in networks.values()])
            for i in range(len(states))
        )
        print(f"{field:16}{cols}")
    print("half-life in text states, by network (- where survival stays above a half)")
    print(f"{'network':26}" + "".join(f"{field:>16}" for field in FIELDS))
    for name, r in networks.items():
        cols = "".join(
            f"{v:16.1f}" if v is not None else f"{'-':>16}"
            for v in r["half_life"].values()
        )
        print(f"{name:26}{cols}")
    print("start -> end shares, and the objects that gain most (prompts reached)")
    for name, r in networks.items():
        e = r["endpoints"]
        shares = "  ".join(
            f"{k.split(',')[0]} {v['start']:.2f}->{v['end']:.2f}"
            for k, v in e["shares"].items()
            if v["start"] is not None
        )
        words = ", ".join(
            f"{row['word']} {row['share_at_start']:.2f}->{row['share_at_end']:.2f}"
            f" ({row['prompts']})"
            for row in e["objects_gaining"][:6]
        )
        print(f"  {name}: {shares}\n      {words}\n      media {e['media_at_end']}")
    print("objects common at the end, by number of networks:")
    print("  ", result["objects_common_at_the_end_by_networks"])
    print("objects among a network's ten largest gains, by number of networks:")
    print("  ", result["objects_gaining_by_networks"])
    print("people, prompts with people as their subject:")
    for who, rows in result["people"]["prompts_with_people_as_subject"].items():
        for row in (rows[0], rows[-1]):
            ages = " ".join(
                f"{a} {v:.2f}" for a, v in row["ages_where_stated"].items() if v
            )
            stated = row["age_stated_where_present"]
            print(
                f"  {who:11} state {row['text_state']:4}: anyone {row['anyone_present']:.2f}"
                f" man {row['a_man']:.2f} woman {row['a_woman']:.2f}"
                f" age stated {0 if stated is None else stated:.2f} ({ages})"
            )
    other = result["people"]["other_prompts"]
    print(
        "  other prompts, anyone present: "
        + " ".join(f"{r['text_state']}: {r['anyone_present']:.2f}" for r in other)
    )
    print()


def main() -> None:
    runs = load()
    result = {
        "annotations": annotation.RAW.name,
        "experiments": {
            experiment: analyse(runs[experiment], states)
            for experiment, states in annotation.SAMPLE.items()
        },
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    for experiment, r in result["experiments"].items():
        print_summary(experiment, r)


if __name__ == "__main__":
    main()
