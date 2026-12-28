"""Generate synthetic pulse observations and a checked quadratic timing response."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.pulsar.integrate import response
from benchmarks.pulsar.system import (
    CENT,
    DIM,
    ERRORS,
    FIRST,
    NAMES,
    SCALE,
    TIMES,
    TRAIN,
    TRUTH,
)
from benchmarks.pulsar.timing import Campaign, approximate, predict


def simulate() -> tuple[np.ndarray, np.ndarray]:
    orbit = response(TRUTH, h=62.0, n=len(TIMES))
    schedule = orbit[:, 1].copy()
    clean = predict(TRUTH, orbit, schedule)
    y = clean + np.random.default_rng(79703).normal(size=clean.shape) * ERRORS
    # Each campaign has internal pulse counts. B loses its origin across the
    # long gap. C is a future test, with only fractional phases available.
    y[FIRST:TRAIN, :3] -= round(y[FIRST, 1])
    y[TRAIN:, :3] %= 1
    return schedule, y


def solve(z: np.ndarray) -> np.ndarray:
    return response(CENT + SCALE * z, h=104.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("Use an .npz output file.")
    schedule, observed = simulate()
    rng = np.random.default_rng(2808)
    # All coordinates affected by the dynamics, including the small spins.
    ids = list(range(23)) + [27]
    h = 0.85
    step = np.eye(DIM) * h
    pts = [np.zeros(DIM)] + [sgn * step[i] for i in ids for sgn in [1, -1]]
    cross = [
        (i, j)
        for i in ids
        for j in ids
        if i < j and (i < 17 and j < 17 or i == 18 and j == 19 or 20 <= i < j <= 22)
    ]
    for i, j in cross:
        pts.append(step[i] + step[j])
    pts = np.array(pts)
    n = len(pts)
    pts = np.vstack([pts, rng.normal(size=(64, DIM)), (TRUTH - CENT) / SCALE])
    with ProcessPoolExecutor(args.workers) as pool:
        out = np.array(list(pool.map(solve, pts, chunksize=1)))
    print(f"{n} fit and {len(pts) - n} validation integrations")
    base = out[0]
    lin = np.zeros((DIM, TRAIN, 5))
    quad = []
    ij = []
    for t, i in enumerate(ids):
        p, m = out[1 + 2 * t : 3 + 2 * t]
        lin[i] = (p - m) / (2 * h)
        quad.append((p + m - 2 * base) / (2 * h * h))
        ij.append((i, i))
    for t, (i, j) in enumerate(cross):
        quad.append(
            (
                out[1 + 2 * len(ids) + t]
                - out[1 + 2 * ids.index(i)]
                - out[1 + 2 * ids.index(j)]
                + base
            )
            / h**2
        )
        ij.append((i, j))
    ii, jj = np.array(ij).T
    # The faint rotational effects of the stars and orbit parameters couple
    # weakly. Retain every fitted term and verify in actual measurement units.
    quad = np.array(quad)

    data = Campaign(
        np.eye(DIM),
        base,
        np.concatenate([lin, quad]).reshape(-1, TRAIN * 5),
        ii,
        jj,
        schedule[:TRAIN],
        observed[:TRAIN],
    )

    def prediction(z: np.ndarray) -> np.ndarray:
        return predict(CENT + SCALE * z, approximate(z, data), data.schedule)

    # The likelihood is extremely stiff. Rotate standard normal coordinates
    # without changing their joint prior or using the withheld measurements.
    step = 0.001 * np.eye(DIM)
    jac = (prediction(step) - prediction(-step)) / (0.002 * ERRORS)
    _, _, rotation = np.linalg.svd(jac.reshape(DIM, -1).T, full_matrices=False)
    test = pts[n:]
    diff = prediction(test) - predict(CENT + SCALE * test, out[n:], data.schedule)
    largest = np.linalg.norm((diff / ERRORS).reshape(len(test), -1), axis=1).max()
    print(f"Peak phase error {abs(diff[:, :, :3]).max():.6g} turns, max noise norm {largest:.4g}")
    if not np.isfinite(largest) or largest >= 1:
        raise ArithmeticError("Response approximation exceeds the observation noise budget.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Publish the unrotated prior in the exact units used to construct the data.
    with args.output.with_suffix(".priors.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["parameter", "injected", "prior_mean", "prior_sd"])
        writer.writerows(zip(NAMES, TRUTH, CENT, SCALE, strict=True))
    np.savez(
        args.output,
        rotation=rotation,
        base=base,
        coeff=data.coeff,
        ii=ii,
        jj=jj,
        schedule=schedule,
        observed=observed,
    )


if __name__ == "__main__":
    main()
