#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "numpy>=2.0",
#   "scipy>=1.13",
# ]
# ///
"""Concreteness of each prompt rated as a whole, and which measure the fit uses (TASK-114, CPU)

The prompt set scores a prompt's concreteness as the mean of its words' ratings
in the norms of Brysbaert, Warriner and Kuperman (2014), which undersells a
concrete thing with an abstract word in its name. Here three raters, each a
separate session of a language model shown only the prompts and the
instructions in analysis/prompt_set/ratings/instructions.txt, rate every prompt
as a whole from 1 to 5, and each person rates the 20 prompts of
person_sample.json from the same instructions without seeing either score
(copy template.json to person_<name>.json and fill it in). The raters were
shown the instructions with "each of 133 short phrases" in the first line.

This reports how well the raters agree with each other and with the word
norms, where the two measures differ most, and how the whole-prompt rating
sits with the set's other predictors. When the person's ratings are in
(analysis/prompt_set/ratings/person_<name>.json, {"ratings": {prompt: number}})
it applies the rule set in backlog/docs/prompt-predictors.md before the two
were compared: at a Spearman of 0.8 or above between the person's ratings and
the raters' mean, the fit's concreteness is the raters' mean, and otherwise it
stays the word norms.

    ./analysis/prompt_ratings.py

Results -> analysis/prompt_ratings.json, summary to stdout.
"""

import itertools
import json
import pathlib

import numpy as np
from scipy import stats

HERE = pathlib.Path(__file__).parent
OUT = pathlib.Path(__file__).with_suffix(".json")
CHOSEN = HERE / "prompt_set" / "chosen.json"
RATINGS = HERE / "prompt_set" / "ratings"
THRESHOLD = 0.8
SHOWN = 10


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return float(stats.spearmanr(a, b).statistic)


def agreement(a: np.ndarray, b: np.ndarray) -> dict:
    return {
        "spearman": spearman(a, b),
        "pearson": float(stats.pearsonr(a, b).statistic),
        "mean_absolute_difference": float(np.abs(a - b).mean()),
        "mean_difference": float((a - b).mean()),
    }


def main() -> None:
    rows = json.loads(CHOSEN.read_text())
    prompts = [r["prompt"] for r in rows]
    norms = np.array([r["concreteness"] for r in rows])
    raters = np.array(
        [
            [json.loads(path.read_text())["ratings"][p] for p in prompts]
            for path in sorted(RATINGS.glob("rater_*.json"))
        ]
    )
    assert raters.shape == (3, len(prompts)), raters.shape
    mean = raters.mean(axis=0)
    gap = mean - norms

    result: dict = {
        "prompts": len(prompts),
        "raters": len(raters),
        "between_raters": {
            f"rater {a + 1} with rater {b + 1}": agreement(raters[a], raters[b])
            for a, b in itertools.combinations(range(len(raters)), 2)
        },
        "largest_spread_between_raters": float(np.ptp(raters, axis=0).max()),
        "raters_mean_with_the_word_norms": agreement(mean, norms),
        "standard_deviation": {
            "raters_mean": float(mean.std(ddof=1)),
            "word_norms": float(norms.std(ddof=1)),
        },
        "prompts_rated_below_3": {
            "raters_mean": int((mean < 3).sum()),
            "word_norms": int((norms < 3).sum()),
        },
        "with_the_other_predictors_spearman": {
            measure: {
                "atypicality": spearman(values, [r["atypicality"] for r in rows]),
                "words": spearman(values, [r["words"] for r in rows]),
            }
            for measure, values in (("raters_mean", mean), ("word_norms", norms))
        },
        "rated_most_above_the_word_norms": [
            {
                "prompt": prompts[i],
                "raters_mean": float(mean[i]),
                "word_norms": float(norms[i]),
            }
            for i in np.argsort(-gap)[:SHOWN]
        ],
        "rated_most_below_the_word_norms": [
            {
                "prompt": prompts[i],
                "raters_mean": float(mean[i]),
                "word_norms": float(norms[i]),
            }
            for i in np.argsort(gap)[:SHOWN]
        ],
    }

    sample = json.loads((RATINGS / "person_sample.json").read_text())
    at = [prompts.index(p) for p in sample]
    people = {}
    for path in sorted(RATINGS.glob("person_*.json")):
        if path.name == "person_sample.json":
            continue
        given = json.loads(path.read_text())["ratings"]
        assert set(given) == set(sample), sorted(set(given) ^ set(sample))
        person = np.array([given[p] for p in sample], dtype=float)
        people[path.stem.removeprefix("person_")] = {
            "prompts": len(sample),
            "with_the_raters_mean": agreement(person, mean[at]),
            "with_the_word_norms": agreement(person, norms[at]),
        }
    result["people"] = people
    given = {
        name: np.array(
            [
                json.loads((RATINGS / f"person_{name}.json").read_text())["ratings"][p]
                for p in sample
            ],
            dtype=float,
        )
        for name in people
    }
    result["between_people"] = {
        f"{a} with {b}": agreement(given[a], given[b])
        for a, b in itertools.combinations(given, 2)
    }
    result["raters_mean_with_the_word_norms_on_the_sample"] = agreement(
        mean[at], norms[at]
    )
    if "ben" in people:
        found = people["ben"]["with_the_raters_mean"]["spearman"]
        result["rule"] = {
            "threshold": THRESHOLD,
            "spearman_of_ben_with_the_raters_mean": found,
            "concreteness_in_the_fit": "raters_mean"
            if found >= THRESHOLD
            else "word_norms",
        }
    result["by_prompt"] = [
        {
            "prompt": p,
            "raters": [float(v) for v in raters[:, i]],
            "raters_mean": float(mean[i]),
            "word_norms": float(norms[i]),
        }
        for i, p in enumerate(prompts)
    ]
    OUT.write_text(json.dumps(result, indent=1) + "\n")

    for pair, v in result["between_raters"].items():
        print(
            f"{pair}: Spearman {v['spearman']:.2f}, mean absolute difference {v['mean_absolute_difference']:.2f}"
        )
    v = result["raters_mean_with_the_word_norms"]
    print(
        f"raters' mean with the word norms: Spearman {v['spearman']:.2f}, mean absolute difference {v['mean_absolute_difference']:.2f}"
    )
    for name, v in people.items():
        print(
            f"{name} with the raters' mean: Spearman {v['with_the_raters_mean']['spearman']:.2f}; with the word norms {v['with_the_word_norms']['spearman']:.2f}"
        )
    print("rule:", result.get("rule", "waiting for Ben's ratings"))


if __name__ == "__main__":
    main()
