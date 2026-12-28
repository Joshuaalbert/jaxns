"""NumPy timing model for simulation, direct validation and evidence integration."""

from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.special import logsumexp

from benchmarks.pulsar.system import AMP, FIRST, KDEL, NOISE, TIMES, TRAIN, WIDTH, F, R


class Campaign(NamedTuple):
    """The fit sees only the first two campaigns. Rows of rotation are prior axes."""

    rotation: np.ndarray
    base: np.ndarray
    coeff: np.ndarray
    ii: np.ndarray
    jj: np.ndarray
    schedule: np.ndarray
    observed: np.ndarray


def load(path: Path) -> Campaign:
    with np.load(path) as data:
        return Campaign(
            data["rotation"],
            data["base"],
            data["coeff"],
            data["ii"],
            data["jj"],
            data["schedule"][:TRAIN],
            data["observed"][:TRAIN],
        )


def approximate(z: np.ndarray, data: Campaign) -> np.ndarray:
    """Local response in standardized discovery coordinates, before rotation."""
    features = np.concatenate((z, z[..., data.ii] * z[..., data.jj]), axis=-1)
    return data.base + (features @ data.coeff).reshape(*z.shape[:-1], *data.base.shape)


def predict(q: np.ndarray, orbit: np.ndarray, schedule: np.ndarray) -> np.ndarray:
    """Three phase residuals (turns), peak and width (rad), optionally batched."""
    clock, delay, azimuth, beta, radial = np.moveaxis(orbit, -1, 0)
    # One Newton correction for the small delay relative to the fixed arrival schedule.
    dt = (schedule - delay) / (1 - radial)
    t = TIMES[: len(schedule)]
    tau = t + clock + dt
    nu = q[..., 17, None]
    phase = (
        q[..., 23, None]
        + (nu - F) * t
        + nu * (clock + dt)
        + 0.5 * q[..., 24, None] * tau**2
        - azimuth
    )
    alpha = q[..., 25, None] * R
    sigma = np.exp(q[..., 26, None]) * R
    peak = np.exp(-0.5 * ((beta - alpha) / sigma) ** 2)
    width = sigma / np.sqrt(np.sin(alpha) * np.sin(beta))
    bands = phase[..., None] - (q[..., 28, None, None] - 100) * KDEL
    return np.concatenate((bands, peak[..., None], width[..., None]), axis=-1)


def direct_log_likelihood(pred: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    """Explicit sum over the five nearest common integer pulse counts in B."""
    r = pred[:TRAIN] - y[:TRAIN]
    b = r[FIRST:, :3]
    k = int(np.rint(b.mean()))
    ks = k + np.arange(-2, 3)
    ell = -0.5 * np.sum(((b[None, ...] - ks[:, None, None]) / NOISE) ** 2, axis=(1, 2))
    err = (
        np.sum((r[:FIRST, :3] / NOISE) ** 2)
        + np.sum((r[:, 3] / AMP) ** 2)
        + np.sum((r[:, 4] / WIDTH) ** 2)
    )
    norm = -TRAIN * np.log((2 * np.pi) ** 2.5 * NOISE**3 * AMP * WIDTH)
    return norm - 0.5 * err + logsumexp(ell), k
