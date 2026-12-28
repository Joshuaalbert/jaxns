"""Reintegrate posterior systems, reweight them, and predict the withheld visits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from benchmarks.pulsar.integrate import response
from benchmarks.pulsar.system import CENT, SCALE, TIMES, TRAIN
from benchmarks.pulsar.timing import direct_log_likelihood, predict
from benchmarks.pulsar.viewer import export


def replay(
    item: tuple[np.ndarray, float], schedule: np.ndarray, observed: np.ndarray
) -> tuple[float, int, np.ndarray]:
    q, step = item
    orbit = response(q, h=step, n=len(TIMES))
    predictions = predict(q, orbit, schedule)
    ll, gap = direct_log_likelihood(predictions, observed)
    return ll, gap, predictions[TRAIN:, :3]


def select(logdp: np.ndarray, n: int) -> np.ndarray:
    """Systematically resample equal-weight systems from the classic posterior."""
    weights = np.exp(logdp - logsumexp(logdp))
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    positions = (np.arange(n) + np.random.default_rng(9013).uniform()) / n
    return np.searchsorted(cdf, positions, side="right")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--draws", type=int, default=3072)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.draws < 2:
        parser.error("At least two draws are required.")
    with np.load(args.run / "posterior.npz") as data:
        ids = select(data["logdp"], args.draws)
        q = CENT + SCALE * (data["w"][ids] @ data["rotation"])
        selected = data["ll"][ids]
        logz = float(data["logz"])
        schedule, observed = data["schedule"], data["observed"]
    n = len(q)
    refine = min(n, 48)
    jobs = [(x, 103.0) for x in q] + [(x, 64.0) for x in q[:refine]]
    check = partial(replay, schedule=schedule, observed=observed)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(check, jobs, chunksize=3))
    ll, gap, forecast = [np.array(col) for col in zip(*rows, strict=True)]
    if not np.isfinite(ll).all():
        raise ArithmeticError("Non-finite likelihood on direct replay.")
    print(f"Max log likelihood change on finer steps {abs(ll[n:] - ll[:refine]).max():.6g}")
    # The original nested-sampling weights are already in the resampling step.
    # Applying them again here would count the response likelihood twice.
    delta = ll[:n] - selected
    w = np.exp(delta - logsumexp(delta))
    correction = logsumexp(delta) - np.log(n)
    print(f"Log evidence correction {correction:+.6f}, corrected classic {logz + correction:.6f}")
    print(f"Weight ESS {1 / (w @ w):.2f} of {n}, {len(np.unique(ids))} distinct rows")
    export(args.run, q, w, ids, gap[:n], forecast[:n], observed[TRAIN:, :3])


if __name__ == "__main__":
    main()
