#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""A person's pairwise judgements of which prompt is more concrete (TASK-114, CPU)

Shows every pair of the 20 prompts in analysis/prompt_set/ratings/person_sample.json
once, 190 pairs, in an order and with sides shuffled for that person, and asks
which of the two is more concrete under
analysis/prompt_set/ratings/instructions_pairs.txt. A prompt's score is the
number of pairs it was chosen in, which analysis/prompt_ratings.py counts.

    ./analysis/prompt_compare.py <name>

Answers -> analysis/prompt_set/ratings/person_<name>.json, written after every
answer, so quitting loses nothing and running it again carries on.
"""

import itertools
import json
import pathlib
import random
import sys
import termios
import tty

RATINGS = pathlib.Path(__file__).parent / "prompt_set" / "ratings"
KEYS = {"1": 0, "f": 0, "2": 1, "j": 1}


def pairs(sample: list[str], seed: int) -> list[tuple[str, str]]:
    """Every pair once, in a shuffled order with shuffled sides, fixed by the seed"""
    rng = random.Random(seed)
    out = [tuple(rng.sample(pair, 2)) for pair in itertools.combinations(sample, 2)]
    rng.shuffle(out)
    return out


def key() -> str:
    if not sys.stdin.isatty():
        return sys.stdin.readline().strip()[:1]
    fd = sys.stdin.fileno()
    before = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, before)


def main(name: str) -> None:
    sample = json.loads((RATINGS / "person_sample.json").read_text())
    path = RATINGS / f"person_{name}.json"
    state = (
        json.loads(path.read_text())
        if path.exists()
        else {"seed": random.SystemRandom().randrange(2**32), "comparisons": []}
    )
    order = pairs(sample, state["seed"])
    done = state["comparisons"]

    print((RATINGS / "instructions_pairs.txt").read_text())
    print("1 or f for the first phrase, 2 or j for the second, u to undo, q to stop.")
    while len(done) < len(order):
        first, second = order[len(done)]
        print(f"\n[{len(done) + 1}/{len(order)}]\n  1  {first}\n  2  {second}")
        pressed = key().lower()
        if pressed == "q" or pressed == "":
            break
        if pressed == "u" and done:
            done.pop()
        elif pressed in KEYS:
            done.append(
                {
                    "first": first,
                    "second": second,
                    "more_concrete": (first, second)[KEYS[pressed]],
                }
            )
        path.write_text(json.dumps(state, indent=1) + "\n")
    print(f"\n{len(done)} of {len(order)} pairs answered -> {path}")


if __name__ == "__main__":
    assert len(sys.argv) == 2, "usage: prompt_compare.py <name>"
    main(sys.argv[1])
