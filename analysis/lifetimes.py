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
"""One spread of lifetimes, against the trap model of `waiting_model.py`

`who_decides.py` finds that the odds of prompt against chance fall as a power of age
and that a prompt mostly loses its hold without gaining a new one. A model that says
both, and says how a run moves as well:

    A state is made of pieces. Each piece lasts a while and is then replaced at
    random. P(it outlasts x) = S(x) = 1 / (1 + (x / h)^a).

The exponent `a` is one number for every piece. The scale `h` is one number for the
pieces the prompt set and another for the pieces chance puts in their place. How long
a piece of the prompt lasts belongs to the piece, so two runs of a prompt lose the
same ones. With m(u) the rate of replacement at age u:

    prompt's share at age t              S_prompt(t)
    a run at age s, with itself at t     A(s, t) = S_prompt(t) + sum over u <= s
                                                   of m(u) S_chance(t - u)
    displacement D(s, k)                 jitter + spread (1 - A(s, s + k))
    twin distance                        jitter + spread (1 - S_prompt(t))

Jitter and spread are read off each network's distances and not fitted. The other
three numbers are shared by all the networks: `a` and the prompt's `h` come from the
panel's forgetting curve, and chance's `h` from the panel's displacement.

The test is `waiting_model.py`'s own, on the long follow-up, which nothing is fitted
to: displacement at ages 100-950 and lags to 500, twin distance after state 150, and
memory at the end. Beside it stand that script's stored models, fitted network by
network, and its trap model refitted here with the shape shared by all networks, so
that the two are also compared at the same count of numbers.

    ./analysis/lifetimes.py 01a09e21_parquet 01a10613_parquet

Results -> analysis/lifetimes.json, summary to stdout.
"""

import argparse
import json
import pathlib
import sys
from collections.abc import Callable

import numpy as np
from scipy.optimize import least_squares, minimize

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import minimal_model as mm
import waiting_model as wm
from who_decides import LAWS, ODDS, bins, fit, in_parallel, load, mid_ages, rms

HERE = pathlib.Path(__file__).parent
OUT = pathlib.Path(__file__).with_suffix(".json")
STORED = HERE / "waiting_model.json"
RULERS = ("captions, Qwen3Embed", "images, EmbeddingGemma 2", "captions, BGE-M3")
TRAP = "waits, full jumps"
PANEL = (mm.PANEL_WINDOWS, mm.PANEL_LAGS)
FOLLOW = (mm.FOLLOW_WINDOWS, mm.FOLLOW_LAGS)
LATE = [mm.FOLLOW_WINDOWS.index(w) for w in mm.LATE_WINDOWS]
STARTS, MULTIPLES = (32, 64, 128, 256, 512), (1.05, 1.2, 1.5, 2, 4, 8, 16)


# --- the model


def outlasts(x: np.ndarray, h: float, a: float) -> np.ndarray:
    return 1 / (1 + (x / h) ** a)


def agreement(prompt: float, chance: float, a: float, last: int) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """The prompt's share by age, and A(s, t) for ages s <= t, both from age 0."""
    ages = np.arange(last + 1)
    of_prompt, of_chance = (outlasts(ages, h, a) for h in (prompt, chance))
    ends_prompt, ends_chance = -np.diff(of_prompt), -np.diff(of_chance)
    rate = np.zeros(last + 1)
    for u in range(1, last + 1):
        rate[u] = ends_prompt[u - 1] + rate[1:u] @ ends_chance[: u - 1][::-1]
    same = np.zeros((last + 1, last + 1))
    for t in range(1, last + 1):
        same[1 : t + 1, t] = of_prompt[t] + np.cumsum(rate[1 : t + 1] * of_chance[:t][::-1])  # fmt: skip
    return of_prompt, same


def surface(moved: Callable, states: int, windows: tuple, lags: tuple) -> np.ndarray:
    """`moved(lag)`, by start state, averaged as `minimal_model.surface` averages."""
    out = np.full((len(windows), len(lags)), np.nan)
    for j, k in enumerate(lags):
        d = moved(k)
        for i, (lo, hi) in enumerate(windows):
            top = min(hi, states - k)
            if top - lo >= max(1, (hi - lo) // 2):
                out[i, j] = d[lo:top].mean()
    return out


def predict(shape: tuple, network: dict, states: int, windows: tuple, lags: tuple) -> dict:  # fmt: skip
    share, same = agreement(*shape, states)
    s = np.arange(1, states + 1)

    def moved(k: int) -> np.ndarray:
        return network["spread"] * (1 - same[s[: states - k], s[: states - k] + k])

    return {
        "surface": network["jitter"] + surface(moved, states, windows, lags),
        "twin": network["jitter"] + network["spread"] * (1 - share[1:]),
        "memory": float(share[-wm.END :].mean()),
    }


# --- what is seen


def describe(x: np.ndarray, windows: tuple, lags: tuple) -> dict:
    """One network: its distances between runs by state, and its displacement."""
    x = x.astype(np.float64)
    prompts, runs = x.shape[:2]
    total = x.sum(axis=1)
    twin = 1 - ((np.square(total).sum(axis=-1) - runs) / (runs * (runs - 1))).mean(axis=0)  # fmt: skip
    pairs = np.einsum("ptd,qtd->tpq", total, total, optimize=True) / runs**2
    stranger = 1 - pairs[:, ~np.eye(prompts, dtype=bool)].mean(axis=1)
    jitter = mm.nugget(x)
    return {
        "twin": twin,
        "stranger": stranger,
        "jitter": jitter,
        "spread": float((stranger - jitter).mean()),
        "surface": mm.surface(x, windows, lags, 0.0),
        "memory": wm.memory_at_end(x, jitter),
    }


def chance_kept(x: np.ndarray, jitter: float) -> np.ndarray:
    """(start age, multiple): of what chance had written by an age, the share still
    there at a multiple of it. One network; nan past the end of the run."""
    prompts, runs, states, _ = x.shape
    x = x.astype(np.float64)
    total, others = x.sum(axis=1), ~np.eye(prompts, dtype=bool)

    def parts(t0: np.ndarray, t1: np.ndarray) -> tuple[float, float]:
        """Mean inner product, less the strangers', with a twin and with itself."""
        own = np.einsum("prtd,prtd->prt", x[:, :, t0], x[:, :, t1])
        cross = np.einsum("ptd,qtd->pqt", total[:, t0], total[:, t1], optimize=True)
        far = cross[others].mean() / runs**2
        i = np.arange(prompts)
        twin = (cross[i, i] - own.sum(axis=1)).mean() / (runs * (runs - 1))
        return twin - far, own.mean() - far

    out = np.full((len(STARTS), len(MULTIPLES), 2), np.nan)
    for i, start in enumerate(STARTS):
        ages = np.unique(np.linspace(start * 0.85, start * 1.15, 24).round().astype(int))  # fmt: skip
        for j, times in enumerate(MULTIPLES):
            later = np.maximum((ages * times).round().astype(int), ages + 1)
            t0, t1 = ages[later <= states] - 1, later[later <= states] - 1
            if start * times <= states and start * (times - 1) >= 1 and len(t0) > 7:
                at_start, itself = parts(t0, t0)
                at_end, _ = parts(t1, t1)
                _, across = parts(t0, t1)
                out[i, j] = across - at_end, itself - jitter - at_start
    return out


def said_chance_kept(shape: tuple, states: int) -> np.ndarray:
    share, same = agreement(*shape, states)
    out = np.full((len(STARTS), len(MULTIPLES)), np.nan)
    for i, s in enumerate(STARTS):
        for j, times in enumerate(MULTIPLES):
            t = round(s * times)
            if s < t <= states:
                out[i, j] = (same[s, t] - share[t]) / (1 - share[s])
    return out


# --- fitting to the panel


def log_error(said: np.ndarray, seen: np.ndarray) -> np.ndarray:
    keep = np.isfinite(seen)
    return np.log(said[keep]) - np.log(seen[keep])


def fit_lifetimes(seen: list[dict]) -> tuple[tuple, float]:
    """The exponent and the prompt's scale from the forgetting curve, averaged over
    the networks; then chance's scale from displacement."""
    states = len(seen[0]["twin"])
    top = np.mean([s["stranger"] - s["twin"] for s in seen], axis=0)
    bottom = np.mean([s["stranger"] - s["jitter"] for s in seen], axis=0)
    curve = np.array([top[a - 1 : b - 1].mean() / bottom[a - 1 : b - 1].mean() for a, b in bins(states)])  # fmt: skip
    even, a = fit(*LAWS["odds a power of age"], mid_ages(states), curve)
    prompt = float(np.exp(even))

    def miss(z: np.ndarray) -> np.ndarray:
        shape = (prompt, float(np.exp(z[0])), a)
        return np.concatenate([log_error(predict(shape, s, states, *PANEL)["surface"], s["surface"]) for s in seen])  # fmt: skip

    z = least_squares(miss, [np.log(4.0)], diff_step=0.02).x
    assert rms(ODDS(mid_ages(states), even, a) - curve) < 0.02
    return (prompt, float(np.exp(z[0])), float(a)), rms(miss(z))


def fit_trap(seen: list[dict]) -> tuple[dict, list[dict], float]:
    """The trap model with `Q / V`, `tau0` and `alpha` shared by every network, and
    each network's own jitter and `V`, by the residuals `waiting_model.fit` uses."""
    states = len(seen[0]["twin"])

    def target(s: dict) -> np.ndarray:
        return np.concatenate([s["surface"][np.isfinite(s["surface"])], wm.binned(s["twin"], wm.TWIN_BINS)])  # fmt: skip

    def unit(shape: np.ndarray) -> np.ndarray:
        q, tau0, alpha = np.exp(shape)
        p = {"jitter": 0.0, "V": 1.0, "Q": q, "tau0": tau0, "alpha": alpha}
        said = wm.predict(TRAP, p, states, *PANEL)
        return target(said)

    def networks(shape: np.ndarray) -> list:
        one = unit(shape)
        return [least_squares(lambda z, s=s: np.log(np.exp(z[0]) + np.exp(z[1]) * one) - np.log(target(s)), np.log([s["jitter"], s["spread"] / 2])) for s in seen]  # fmt: skip

    starts = np.log([[0.5, 3.0, 0.5], [0.2, 8.0, 0.7], [1.0, 1.5, 0.4]])
    best = min(
        (minimize(lambda z: sum(r.cost for r in networks(z)), start, method="Nelder-Mead", options={"maxiter": 70, "xatol": 0.01, "fatol": 1e-4}) for start in starts),
        key=lambda r: r.fun,
    )  # fmt: skip
    q, tau0, alpha = (float(v) for v in np.exp(best.x))
    own = [dict(zip(("jitter", "V"), np.exp(r.x).tolist(), strict=True)) for r in networks(best.x)]  # fmt: skip
    for p in own:
        p |= {"Q": q * p["V"], "tau0": tau0, "alpha": alpha}
    error = float(np.sqrt(2 * best.fun / (len(seen) * len(target(seen[0])))))
    return {"Q_over_V": q, "tau0": tau0, "alpha": alpha}, own, error


# --- the test


def score(said: dict, seen: dict, jitter: float) -> dict:
    d = log_error(said["surface"][LATE], seen["surface"][LATE])
    twin = [np.log(wm.binned(s["twin"], wm.LATE_TWIN_BINS)) for s in (said, seen)]
    out = {
        "displacement_error": rms(d),
        "displacement_said_over_seen": float(np.exp(np.median(d))),
        "twin_error": rms(twin[0] - twin[1]),
        "memory_said": said["memory"],
        "memory_seen": seen["memory"],
    }
    for who, s, j in (("said", said, jitter), ("seen", seen, seen["jitter"])):
        e = mm.exponents(s["surface"] - j, *FOLLOW)
        out[f"lag_exponent_{who}"] = e["lag_exponent"]
        out[f"ageing_exponent_{who}"] = e["ageing_exponent_by_lag"]["50"]
    return out


def trap_said(p: dict, gap: float) -> dict:
    said = wm.predict(TRAP, p, 1000, *FOLLOW)
    offset = said["twin"][-wm.END :].mean() - p["jitter"]
    return {k: said[k] for k in ("surface", "twin")} | {"memory": float(gap / (gap + offset))}  # fmt: skip


def stored_scores(stored: dict, name: str, networks: list[str]) -> list[dict]:
    """A model `waiting_model.py` fitted network by network, in this script's terms."""
    out = []
    for n in networks:
        t = stored["by_network"][n][name]["on_the_follow_up"]
        out.append(
            {
                "displacement_error": t["displacement_ages_100_to_950"]["rms_log_error"],
                "displacement_said_over_seen": t["displacement_ages_100_to_950"]["median_predicted_over_observed"],
                "twin_error": t["twin_distance_after_150"]["rms_log_error"],
                "memory_said": t["memory_at_1000"]["predicted"],
                "memory_seen": t["memory_at_1000"]["observed"],
                "lag_exponent_said": t["lag_exponent"]["predicted"],
                "lag_exponent_seen": t["lag_exponent"]["observed"],
                "ageing_exponent_said": t["ageing_exponent_at_lag_50"]["predicted"],
                "ageing_exponent_seen": t["ageing_exponent_at_lag_50"]["observed"],
            }
        )  # fmt: skip
    return out


def summarise(scores: list[dict], shared: int, own: int) -> dict:
    def median(k: str) -> float:
        return float(np.median([s[k] for s in scores]))

    return {
        "numbers_shared": shared,
        "numbers_per_network": own,
        "displacement_error": median("displacement_error"),
        "displacement_said_over_seen": [f([s["displacement_said_over_seen"] for s in scores]) for f in (min, max)],
        "twin_error": median("twin_error"),
        "memory_error_at_the_end": rms(np.array([s["memory_said"] - s["memory_seen"] for s in scores])),
        "lag_exponent": median("lag_exponent_said"),
        "ageing_exponent": median("ageing_exponent_said"),
        "by_network": scores,
    }  # fmt: skip


def read(panel_export: pathlib.Path, follow_up_export: pathlib.Path, ruler: str) -> dict:  # fmt: skip
    (px, order, _), (fx, networks, _) = (load(e, ruler) for e in (panel_export, follow_up_export))  # fmt: skip
    at = [order.index(n) for n in networks]
    before = [describe(x, *PANEL) for x in px]
    after = [describe(x, *FOLLOW) for x in fx]
    shape, error = fit_lifetimes(before)
    trap_shape, trap_own, trap_error = fit_trap(before)
    models = {
        "lifetimes, three shared": summarise([score(predict(shape, before[i], 1000, *FOLLOW), s, before[i]["jitter"]) for i, s in zip(at, after, strict=True)], 3, 2),
        "waits and full jumps, three shared": summarise([score(trap_said(trap_own[i], wm.gap_at_end(px[i].astype(np.float64))), s, trap_own[i]["jitter"]) for i, s in zip(at, after, strict=True)], 3, 2),
    }  # fmt: skip
    if ruler == RULERS[0]:  # what `waiting_model.py` was fitted to
        stored = json.loads(STORED.read_text())
        names = [" + ".join(n) for n in networks]
        for name in ("waits, full jumps", "waits, two scales", "one timescale"):
            numbers = stored["summary"][name]["parameters"]
            models[f"{name}, own"] = summarise(stored_scores(stored, name, names), 0, numbers)  # fmt: skip
    kept = np.sum([chance_kept(x, s["jitter"]) for x, s in zip(fx, after, strict=True)], axis=0)  # fmt: skip
    return {
        "prompt_pieces_half_gone_by": shape[0],
        "chance_pieces_half_gone_by": shape[1],
        "exponent": shape[2],
        "error_on_the_panels_displacement": error,
        "trap_shape": trap_shape,
        "trap_error_on_the_panel": trap_error,
        "seen": {k: float(np.median([m[f"{k}_seen"] for m in models["lifetimes, three shared"]["by_network"]])) for k in ("lag_exponent", "ageing_exponent")},
        "on_the_follow_up": models,
        "spread_of_memory_among_networks": float(np.std([s["memory"] for s in after])),
        "chance_kept": {
            "from_age": STARTS,
            "at_a_multiple": MULTIPLES,
            "seen": np.round(kept[..., 0] / kept[..., 1], 3).tolist(),
            "said": np.round(said_chance_kept(shape, 1000), 3).tolist(),
        },
    }  # fmt: skip


def show(result: dict) -> None:
    for ruler, r in result.items():
        print(f"\n== {ruler}: exponent {r['exponent']:.3f}; half gone by {r['prompt_pieces_half_gone_by']:.0f} (prompt) and {r['chance_pieces_half_gone_by']:.1f} (chance); panel displacement error {r['error_on_the_panels_displacement']:.3f}")  # fmt: skip
        print("   trap, shape shared:", {k: round(v, 2) for k, v in r["trap_shape"].items()}, f"panel error {r['trap_error_on_the_panel']:.3f}")  # fmt: skip
        for name, m in r["on_the_follow_up"].items():
            lo, hi = m["displacement_said_over_seen"]
            print(f"   {name:36} {m['numbers_shared']} + {m['numbers_per_network']} a network | displacement {m['displacement_error']:.3f} ({lo:.2f}-{hi:.2f}) | twin {m['twin_error']:.3f} | memory {m['memory_error_at_the_end']:.3f} | lag {m['lag_exponent']:.2f} ageing {m['ageing_exponent']:.2f}")  # fmt: skip
        print("   seen: lag {lag_exponent:.2f}, ageing {ageing_exponent:.2f}".format(**r["seen"]))  # fmt: skip
        k = r["chance_kept"]
        print("   what chance wrote, still there at a multiple of its age", k["at_a_multiple"])  # fmt: skip
        for i, s in enumerate(k["from_age"]):
            print(f"     from {s:4}: seen", k["seen"][i], "said", k["said"][i])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("panel_export", type=pathlib.Path)
    parser.add_argument("follow_up_export", type=pathlib.Path)
    args = parser.parse_args()
    jobs = [(args.panel_export, args.follow_up_export, ruler) for ruler in RULERS]
    result = dict(zip(RULERS, in_parallel(read, jobs, threads=8), strict=True))
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    show(result)


if __name__ == "__main__":
    main()
