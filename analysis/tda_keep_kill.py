#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "polars>=1.0",
#   "numpy>=2.0",
#   "scikit-learn>=1.5",
#   "giotto-ph>=0.2.4",
# ]
# ///
"""Does a run's persistence diagram say anything the distances do not? (TASK-77)

The pipeline gives every run one Vietoris-Rips diagram, to dimension 2, over
its caption embeddings (`lib/panic_tda/models/tda.ex`). TASK-103 describes the
same runs with plain distances: step size, seed noise, how far a run spreads
and moves, and how far it sits from its twin. TDA earns a place in the paper
only if the diagram carries something those numbers do not. Three tests:

- redundancy: how much of each diagram feature the distance numbers predict,
  cross-validated with whole prompts held out
- added value: whether diagram features improve on the distance numbers at
  telling the four generators, and the four captioners, apart
- a null: each run's diagram against the diagram of a Gaussian cloud with the
  run's own mean and covariance. H1 and H2 bars that a cloud with no structure
  also produces are geometry of the noise, not loops in the run.
- the stronger null: TASK-103's description and nothing else, a Gaussian
  process with the run's own displacement curve, centre, main directions and
  local intrinsic dimension (`sliding_window.Null`). A diagram feature that
  this null reproduces is already said by the displacement curve.

A Rips diagram is computed on the set of states, so it cannot see their order:
shuffling a run in time leaves it unchanged. Recurrence in time is a separate
question (sliding-window persistence), not tested here.

The embeddings are unit vectors and the diagrams use Euclidean distance, which
is a monotone function of cosine distance, so the filtration is the cosine one
reparametrised. Distance numbers below are cosine distances.

Run length is not assumed: the panel's runs are 150 text states, the follow-up
`01a10613`'s are 1,000. Lengths derived from it (the "late" part of a run) are
shares of the run, and `--states` takes a stretch of each run instead of all of
it. The stored diagram is the pipeline's, over the whole run, so it is used only
when the whole run is analysed; a stretch is given its own diagram.

    ./analysis/tda_keep_kill.py long_horizon_panel_01a09e21_parquet
    ./analysis/tda_keep_kill.py 01a10613_parquet --states 1:150 --workers 60

Results -> analysis/tda_keep_kill.json, summary to stdout.
"""

import argparse
import json
import os
import pathlib
from multiprocessing import Pool

# one numerical thread per worker; the pool supplies the parallelism
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
import polars as pl
from gph import ripser_parallel
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = pathlib.Path(__file__).with_suffix(".json")
# The "late" part of a run, as a share of its length: the panel's 150-state runs
# were read from state 75 on.
LATE_SHARE = 0.5
FOLDS = 5
NULL_DRAWS = 3
PROCESS_DRAWS = 9
WORKERS = 4
BOOTSTRAPS = 1000
SEED = 0

BASELINE = (
    "step", "noise", "spread", "spread_late", "displacement",
    "twin_late", "unique_share", "repeat_share", "nearest", "nearest_late",
    "participation", "twonn",
)  # fmt: skip


def load(export_dir: pathlib.Path) -> pl.DataFrame:
    """One row per run: its labels, embeddings (T x 256) and captions.

    The invocation at sequence number -1 is the run's prompt, not a state the
    loop produced, and is dropped. The pipeline's stored diagrams leave it out
    too, so keeping it would compare features of different point sets.
    """
    embeddings = pl.read_parquet(export_dir / "embeddings.parquet").select(
        "invocation_id", "vector"
    )
    invocations = pl.read_parquet(export_dir / "invocations.parquet").select(
        "id", "run_id", "sequence_number", "output_text"
    )
    runs = pl.read_parquet(export_dir / "runs.parquet").select(
        "id", "network", "initial_prompt", "run_number"
    )
    diagrams = pl.read_parquet(export_dir / "persistence_diagrams.parquet").select(
        "run_id", "diagram_data"
    )
    steps = (
        embeddings.join(invocations, left_on="invocation_id", right_on="id")
        .filter(pl.col("output_text").is_not_null() & (pl.col("sequence_number") >= 0))
        .sort("run_id", "sequence_number")
        .group_by("run_id", maintain_order=True)
        .agg("vector", "output_text")
    )
    return (
        runs.join(steps, left_on="id", right_on="run_id")
        .join(diagrams, left_on="id", right_on="run_id")
        .with_columns(
            pl.col("network").str.json_decode(pl.List(pl.String)).alias("pair")
        )
        .with_columns(
            pl.col("pair").list.get(0).alias("generator"),
            pl.col("pair").list.get(1).alias("captioner"),
        )
        .sort("network", "initial_prompt", "run_number")
    )


def stretch(spec: str | None, n: int) -> slice:
    """`--states FIRST:LAST`, 1-based and inclusive, as a slice of a run."""
    if not spec:
        return slice(0, n)
    first, last = (int(v) for v in spec.split(":"))
    if not 1 <= first <= last <= n:
        raise SystemExit(f"--states {spec} outside 1:{n}")
    return slice(first - 1, last)


def late_from(n: int) -> int:
    return round(LATE_SHARE * n)


def bars(dgms: list) -> list[np.ndarray]:
    """Finite bars per dimension, as (birth, death) arrays."""
    out = []
    for d in dgms:
        a = np.asarray(d, dtype=np.float64).reshape(-1, 2)
        out.append(a[np.isfinite(a[:, 1])])
    return out


def diagram_features(dgms: list) -> dict[str, float]:
    """Counts, total and longest persistence, and entropy per dimension.

    Zero-length bars (from repeated captions) are dropped before anything is
    counted, so H0's count is the number of distinct points less one.
    """
    feats = {}
    for dim, a in enumerate(bars(dgms)):
        life = a[:, 1] - a[:, 0]
        life = life[life > 1e-9]
        n = len(life)
        total = float(life.sum())
        p = life / total if total > 0 else life
        entropy = float(-(p * np.log(p)).sum()) if n else 0.0
        feats |= {
            f"h{dim}_count": float(n),
            f"h{dim}_total": total,
            f"h{dim}_max": float(life.max()) if n else 0.0,
            f"h{dim}_entropy": entropy,
            f"h{dim}_entropy_norm": entropy / np.log(n) if n > 1 else 0.0,
        }
    return feats


def rips(x: np.ndarray, threads: int = 1) -> list:
    return ripser_parallel(x, maxdim=2, n_threads=threads)["dgms"]


def process_null(job: tuple) -> dict[str, dict[str, list[float]]]:
    """Diagram features of PROCESS_DRAWS draws of TASK-103's process for one run,
    over the whole run and over its second half alone. The process moves at the
    same rate throughout, while runs move faster early; the second half checks
    that a difference is not that."""
    from sliding_window import Null

    index, x = job
    out = {}
    for name, y in (("whole", x), ("late", x[late_from(len(x)) :])):
        null = Null(y, np.random.default_rng([SEED, index]))
        draws = [
            diagram_features(rips(null.draw(), threads=1)) for _ in range(PROCESS_DRAWS)
        ]
        out[name] = {k: [d[k] for d in draws] for k in draws[0]} | {
            "real": diagram_features(rips(y, threads=1))
        }
    return out


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 1.0 - (a * b).sum(axis=-1)


def participation(x: np.ndarray) -> float:
    """How many directions the run's variance is spread over: (sum l)^2 / sum l^2."""
    lam = np.linalg.svd(x - x.mean(axis=0), compute_uv=False) ** 2
    return float(lam.sum() ** 2 / (lam**2).sum())


def twonn(x: np.ndarray) -> float:
    """Local intrinsic dimension from the ratio of each point's second to first
    nearest-neighbour distance (Facco et al. 2017). Repeated captions, which
    have a first neighbour at distance zero, are left out."""
    _, keep = np.unique(x.round(6), axis=0, return_index=True)
    y = x[np.sort(keep)]
    d = np.sqrt(np.maximum(2.0 * (1.0 - y @ y.T), 0.0))
    np.fill_diagonal(d, np.inf)
    d.sort(axis=1)
    mu = d[:, 1] / d[:, 0]
    mu = mu[np.isfinite(mu) & (mu > 1)]
    return float(len(mu) / np.log(mu).sum())


def baseline_features(x: np.ndarray, twin: np.ndarray, captions: list) -> dict:
    """TASK-103's vocabulary, per run. x and twin are (T, 256) unit vectors."""
    d1 = cosine(x[1:], x[:-1]).mean()
    d2 = cosine(x[2:], x[:-2]).mean()
    gram = 1.0 - x @ x.T
    iu = np.triu_indices(len(x), 1)
    lo = late_from(len(x))
    late = gram[lo:, lo:][np.triu_indices(len(x) - lo, 1)]
    caps = np.asarray(captions, dtype=object)
    np.fill_diagonal(gram, np.inf)
    nearest = gram.min(axis=1)
    return {
        "participation": participation(x),
        "twonn": twonn(x),
        "nearest": float(nearest.mean()),
        "nearest_late": float(nearest[lo:].mean()),
        "step": float(d1),
        "noise": float(2 * d1 - d2),
        "spread": float(gram[iu].mean()),
        "spread_late": float(late.mean()),
        "displacement": float((1.0 - x[:10] @ x[-10:].T).mean()),
        "twin_late": float(cosine(x[lo:], twin[lo:]).mean()),
        "unique_share": len(set(captions)) / len(captions),
        "repeat_share": float((caps[1:] == caps[:-1]).mean()),
    }


def null_clouds(x: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    """Gaussian clouds with x's mean and covariance, projected back to the
    sphere as the real embeddings are."""
    mu = x.mean(axis=0)
    centred = x - mu
    draws = []
    for _ in range(NULL_DRAWS):
        # x's covariance, sampled through its own centred rows: rank <= n-1 as x's
        z = rng.standard_normal((len(x), len(x))) / np.sqrt(len(x) - 1)
        y = mu + z @ centred
        y /= np.linalg.norm(y, axis=1, keepdims=True)
        draws.append(y)
    return draws


def features_of(y: np.ndarray) -> dict[str, float]:
    """Diagram features of a point set, on one thread. See `main` on why."""
    return diagram_features(rips(y, threads=1))


def r2(y: np.ndarray, pred: np.ndarray) -> float:
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def redundancy(table: pl.DataFrame, tda: list[str]) -> dict[str, float]:
    """Cross-validated R^2 of each diagram feature from the distance numbers,
    whole prompts held out."""
    X = table.select(BASELINE).to_numpy()
    groups = table["initial_prompt"].to_numpy()
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
    out = {}
    for f in tda:
        y = table[f].to_numpy()
        if y.std() == 0:
            continue
        pred = cross_val_predict(model, X, y, groups=groups, cv=GroupKFold(FOLDS))
        out[f] = r2(y, pred)
    return out


def classify(table: pl.DataFrame, cols: list[str], label: str) -> np.ndarray:
    """Held-out predictions of a label, whole prompts held out."""
    X = table.select(cols).to_numpy()
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0))
    return cross_val_predict(
        model, X, table[label].to_numpy(),
        groups=table["initial_prompt"].to_numpy(), cv=GroupKFold(FOLDS),
    )  # fmt: skip


def added_value(table: pl.DataFrame, tda: list[str], rng) -> dict:
    """Accuracy at naming the generator and the captioner from the distance
    numbers, the diagram, and both; the gain is bootstrapped over prompts.

    H0's bars are the edges of the minimum spanning tree, so they are a
    statement about spacing between captions rather than about shape. The
    second gain asks what H1 and H2 add once H0 is in.

    Chance is one over the number of levels the label actually has (four
    generators and four captioners in the panel, three and two in follow-up
    `01a10613`), not a constant."""
    h0 = [c for c in tda if c.startswith("h0_")]
    prompts = table["initial_prompt"].to_numpy()
    unique = np.unique(prompts)
    index = {p: np.flatnonzero(prompts == p) for p in unique}
    out = {}
    for label in ("generator", "captioner"):
        truth = table[label].to_numpy()
        hits = {
            name: classify(table, cols, label) == truth
            for name, cols in (
                ("distances", list(BASELINE)),
                ("diagram", tda),
                ("both", list(BASELINE) + tda),
                ("distances_h0", list(BASELINE) + h0),
                ("distances_h0_h1_h2", list(BASELINE) + tda),
            )
        }
        gains, higher = [], []
        for _ in range(BOOTSTRAPS):
            rows = np.concatenate([index[p] for p in rng.choice(unique, len(unique))])
            gains.append(hits["both"][rows].mean() - hits["distances"][rows].mean())
            higher.append(
                hits["distances_h0_h1_h2"][rows].mean()
                - hits["distances_h0"][rows].mean()
            )
        out[label] = {k: float(v.mean()) for k, v in hits.items()} | {
            "gain": float(np.mean(gains)),
            "gain_interval": [float(q) for q in np.percentile(gains, [2.5, 97.5])],
            "gain_h1_h2_over_h0": float(np.mean(higher)),
            "gain_h1_h2_over_h0_interval": [
                float(q) for q in np.percentile(higher, [2.5, 97.5])
            ],
            "chance": 1 / len(np.unique(truth)),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("export", type=pathlib.Path)
    parser.add_argument(
        "--states", metavar="FIRST:LAST",
        help="1-based inclusive stretch of each run to analyse (default: all)",
    )  # fmt: skip
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument(
        "--out", type=pathlib.Path, default=OUT,
        help="where the results go; the per-run table goes beside it",
    )  # fmt: skip
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)

    runs = load(args.export)
    vectors = [np.asarray(v.to_list(), dtype=np.float64) for v in runs["vector"]]
    xs = [a / np.linalg.norm(a, axis=1, keepdims=True) for a in vectors]
    lengths = {len(x) for x in xs}
    if len(lengths) > 1:
        raise SystemExit(f"runs of different lengths: {sorted(lengths)}")
    keep = stretch(args.states, lengths.pop())
    whole_run = keep.start == 0 and keep.stop == len(xs[0])
    xs = [x[keep] for x in xs]
    key = list(zip(runs["network"], runs["initial_prompt"], runs["run_number"]))
    where = {k: i for i, k in enumerate(key)}

    # Every diagram computed here goes through the pool, one thread each: a
    # Rips diagram to H2 on 1,000 states is minutes of CPU, and `ripser_parallel`
    # above one thread loses an H1 bar on about one diagram in 350, which at four
    # threads made the Gaussian-cloud null differ between runs of this script.
    # The clouds are drawn in run order, before the pool, so which cloud a run
    # gets does not depend on how the work is divided.
    clouds = [y for x in xs for y in null_clouds(x, rng)]
    check_at = list(range(0, len(xs), 40)) if whole_run else []
    with Pool(args.workers) as pool:
        cloud_features = pool.map(features_of, clouds, chunksize=1)
        # The pipeline's stored diagram is over the whole run, so a stretch of
        # one is given its own.
        real = (
            [diagram_features(json.loads(d)["dgms"]) for d in runs["diagram_data"]]
            if whole_run
            else pool.map(features_of, xs, chunksize=1)
        )
        # Spot-check that the pipeline's diagrams are the ones this script would
        # compute from the same embeddings.
        recomputed = pool.map(features_of, [xs[i] for i in check_at], chunksize=1)
    del clouds

    stored_vs_recomputed = [
        max(abs(again[k] - real[i][k]) for k in again if k.endswith("_total"))
        for i, again in zip(check_at, recomputed)
    ]
    rows = []
    for i, (network, prompt, run) in enumerate(key):
        # Runs come in twins: consecutive run numbers share a prompt and a
        # network and differ only in seed. The panel had two runs a prompt, the
        # follow-up has eight, paired 0-1, 2-3, 4-5, 6-7.
        twin = xs[where[(network, prompt, run ^ 1)]]
        row = {
            "network": network,
            "generator": runs["generator"][i],
            "captioner": runs["captioner"][i],
            "initial_prompt": prompt,
            "run_number": run,
        }
        row |= baseline_features(xs[i], twin, runs["output_text"][i].to_list())
        row |= real[i]
        draws = cloud_features[i * NULL_DRAWS : (i + 1) * NULL_DRAWS]
        row |= {f"null_{k}": float(np.mean([d[k] for d in draws])) for k in draws[0]}
        rows.append(row)
    table = pl.DataFrame(rows)
    table.write_parquet(args.out.with_suffix(".parquet"))

    tda = [c for c in real[0] if table[c].std() > 0]

    with Pool(args.workers) as pool:
        # One run a chunk: a run's nulls are minutes of CPU at 1,000 states,
        # and chunking hands the work to a fraction of the workers.
        process = pool.map(process_null, list(enumerate(xs)), chunksize=1)
    against_process = {"whole": {}, "late": {}}
    for part in ("whole", "late"):
        for f in tda:
            draws = np.array([p[part][f] for p in process])
            real = np.array([p[part]["real"][f] for p in process])
            against_process[part][f] = {
                "real": float(real.mean()),
                "null": float(draws.mean()),
                "share_of_runs_above_every_draw": float(
                    (real > draws.max(axis=1)).mean()
                ),
                "share_of_runs_below_every_draw": float(
                    (real < draws.min(axis=1)).mean()
                ),
                "share_expected_by_chance": 1 / (PROCESS_DRAWS + 1),
            }

    null = {}
    for f in tda:
        diff = (table[f] - table[f"null_{f}"]).to_numpy()
        null[f] = {
            "real": float(table[f].mean()),
            "null": float(table[f"null_{f}"].mean()),
            "share_of_runs_above_null": float((diff > 0).mean()),
        }

    result = {
        "export": str(args.export),
        "runs": table.height,
        "states_per_run": len(xs[0]),
        "states": args.states or f"1:{len(xs[0])}",
        "diagrams": "the pipeline's" if whole_run else "recomputed for this stretch",
        "late_from_text_state": late_from(len(xs[0])),
        "stored_diagram_max_total_difference": (
            float(max(stored_vs_recomputed)) if stored_vs_recomputed else None
        ),
        "redundancy_r2": redundancy(table, tda),
        "added_value": added_value(table, tda, rng),
        "against_null": null,
        "against_task103_process": against_process,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")

    print(
        f"{result['runs']} runs of {result['states_per_run']} states "
        f"(states {result['states']}), diagrams {result['diagrams']}"
    )
    if stored_vs_recomputed:
        print(
            f"stored vs recomputed diagrams, worst total-persistence gap: "
            f"{result['stored_diagram_max_total_difference']:.2e}"
        )
    print("\nredundancy: R^2 of each diagram feature from the distance numbers")
    for f, v in result["redundancy_r2"].items():
        print(f"  {f:18s} {v:6.3f}")
    print("\nadded value: held-out accuracy")
    for label, v in result["added_value"].items():
        lo, hi = v["gain_interval"]
        print(
            f"  {label:10s} chance {v['chance']:.3f}  distances {v['distances']:.3f}"
            f"  diagram {v['diagram']:.3f}"
            f"  both {v['both']:.3f}  gain {v['gain']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        )
        lo, hi = v["gain_h1_h2_over_h0_interval"]
        print(
            f"  {'':10s} distances+H0 {v['distances_h0']:.3f}  +H1,H2 "
            f"{v['distances_h0_h1_h2']:.3f}  gain {v['gain_h1_h2_over_h0']:+.3f}"
            f" [{lo:+.3f}, {hi:+.3f}]"
        )
    print("\nagainst a Gaussian cloud of the run's own shape")
    for f, v in null.items():
        print(
            f"  {f:18s} real {v['real']:8.3f}  null {v['null']:8.3f}"
            f"  runs above null {v['share_of_runs_above_null']:.2f}"
        )
    for part, rows_ in against_process.items():
        print(
            f"\nagainst TASK-103's process, {part} run ({PROCESS_DRAWS} draws a run; "
            f"chance {1 / (PROCESS_DRAWS + 1):.2f} each side)"
        )
        for f, v in rows_.items():
            print(
                f"  {f:18s} real {v['real']:8.3f}  null {v['null']:8.3f}"
                f"  above every draw {v['share_of_runs_above_every_draw']:.2f}"
                f"  below every draw {v['share_of_runs_below_every_draw']:.2f}"
            )


if __name__ == "__main__":
    main()
