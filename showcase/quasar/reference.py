"""Independent scalar state-space calculation and quadrature for the delay."""

import argparse
import json

import numpy as np
from scipy.special import logsumexp

from showcase.quasar.model import (
    LAG_LIMIT,
    SCALES,
    SIGMA,
    TAU,
    Observations,
    observations,
)


def integrated_log_likelihood(lags: np.ndarray, obs: Observations) -> np.ndarray:
    """Integrate Gaussian trend coefficients after whitening by the OU filter."""
    t, y, noise, design = obs
    times = np.concatenate(
        [np.broadcast_to(t, (len(lags), len(t))), t[None, :] - lags[:, None]], axis=1
    )
    ordering = times.argsort(axis=1)
    # Run the same linear innovations filter on the response and basis vectors.
    columns = np.column_stack((y, design * SCALES))
    m = np.zeros((len(lags), 4))
    var = np.full(len(lags), SIGMA**2)
    gram = np.zeros((len(lags), 4, 4))
    logdet = np.zeros(len(lags))
    previous = np.min(times, axis=1)
    for idx in ordering.T:
        now = times[np.arange(len(lags)), idx]
        decay = np.exp(-(now - previous) / TAU)
        m *= decay[:, None]
        var = decay**2 * var + (1 - decay**2) * SIGMA**2
        innovation = columns[idx] - m
        s = var + noise[idx] ** 2
        gram += (innovation[:, :, None] * innovation[:, None, :]) / s[:, None, None]
        logdet += np.log(s)
        m += (var / s)[:, None] * innovation
        var *= noise[idx] ** 2 / s
        previous = now
    # Standard normal trend priors add unit precision to the three whitened columns.
    precision = gram[:, 1:, 1:] + np.eye(3)
    cross = gram[:, 1:, 0]
    projection = np.linalg.solve(precision, cross[..., None])[..., 0]
    chi2 = gram[:, 0, 0] - np.sum(projection * cross, axis=1)
    return -0.5 * (len(y) * np.log(2 * np.pi) + logdet + np.linalg.slogdet(precision)[1] + chi2)


def grid(obs: Observations, cells: int) -> tuple[np.ndarray, np.ndarray]:
    """Keep memory bounded while integrating over a uniform prior in days."""
    if cells < 2:
        raise ValueError("Use at least two integration cells.")

    step = 2 * LAG_LIMIT / cells
    lag = -LAG_LIMIT + step * (np.arange(cells) + 0.5)
    scores = np.concatenate(
        [integrated_log_likelihood(lag[i : i + 512], obs) for i in range(0, cells, 512)]
    )
    return lag, scores


def reference(visits: int, cells: int) -> dict:
    """Return the log evidence and normalized delay statistics."""
    lag, scores = grid(observations(visits), cells)
    normalizer = logsumexp(scores)
    w = np.exp(scores - normalizer)
    mean = lag @ w
    return {
        "visits": visits,
        "cells": cells,
        "log_z": float(normalizer - np.log(cells)),
        "delay_days": float(mean),
        "sd_days": float(np.sqrt((lag - mean) ** 2 @ w)),
        "central_95_days": np.interp([0.025, 0.975], w.cumsum() - w / 2, lag).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visits", type=int, default=32)
    parser.add_argument("--cells", type=int, default=16384)
    options = parser.parse_args()
    if options.cells < 4:
        parser.error("Use at least four cells for a two-resolution check.")
    for n in (options.cells // 2, options.cells):
        print(json.dumps(reference(options.visits, n)), flush=True)


if __name__ == "__main__":
    main()
