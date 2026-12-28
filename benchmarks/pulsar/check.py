"""Independent evidence estimate using integer search and importance sampling."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.special import logsumexp, ndtri
from scipy.stats import qmc

from benchmarks.pulsar.integrate import response
from benchmarks.pulsar.system import CENT, DIM, ERRORS, FIRST, SCALE, TRAIN
from benchmarks.pulsar.timing import (
    Campaign,
    approximate,
    direct_log_likelihood,
    load,
    predict,
)


def residual(z: np.ndarray, data: Campaign, offset: int) -> np.ndarray:
    """Append standardized measurement errors to the Gaussian prior residuals."""
    z = np.atleast_2d(z)
    pred = predict(CENT + SCALE * z, approximate(z, data), data.schedule)
    r = pred - data.observed
    r[:, FIRST:, :3] -= offset
    return np.column_stack((z, (r / ERRORS).reshape(len(z), -1)))


def direct(q: np.ndarray, schedule: np.ndarray, observed: np.ndarray) -> tuple[float, int]:
    return direct_log_likelihood(predict(q, response(q, h=90), schedule), observed)


def estimate(log_weights: np.ndarray) -> tuple[float, float]:
    total = logsumexp(log_weights)
    w = np.exp(log_weights - total)
    return float(total - np.log(len(w))), float(1 / (w @ w))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--direct", action="store_true", help="Also integrate 2048 systems")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    data = load(args.data)
    norm = -TRAIN * np.log(np.sqrt(2 * np.pi) * ERRORS).sum()
    # Search around the prior prediction, without consulting the injected count.
    centre = int(
        np.rint((predict(CENT, data.base, data.schedule) - data.observed)[FIRST:, :3].mean())
    )
    fits = {}
    for k in range(centre - 10, centre + 11):

        def fun(z: np.ndarray, offset: int = k) -> np.ndarray:
            return residual(z, data, offset)[0]

        def jac(z: np.ndarray, offset: int = k) -> np.ndarray:
            # Complex-step derivatives avoid subtracting large pulse counts.
            return (residual(z + 1j * 1e-16 * np.eye(DIM), data, offset).imag / 1e-16).T

        fit = least_squares(fun, np.zeros(DIM), jac=jac, xtol=1e-9, ftol=1e-10, max_nfev=120)
        if not fit.success:
            raise ArithmeticError(f"Pulse count {k} failed to converge")
        _, s, rotation = np.linalg.svd(fit.jac, full_matrices=False)
        fits[k] = (norm - fit.cost - np.log(s).sum(), fit.x, s, rotation)
    best = max(fits, key=lambda k: fits[k][0])
    if abs(best - centre) == 10:
        raise ArithmeticError("Best count is on the search boundary. Widen the window.")
    # Use local Gaussian proposals for important branches and their neighbours.
    # Evaluate the nonlinear model, cancelling the normal prior/proposal constants.
    estimates = []
    for k, (linear, mode, s, rotation) in fits.items():
        if linear < fits[best][0] - 35 and abs(k - best) > 1:
            continue
        values = []
        for seed in range(3729, 3737):
            power = 15 if k == best else 12
            x = ndtri(qmc.Sobol(d=DIM, seed=seed, scramble=True).random_base2(power))
            weights = []
            for chunk in np.split(x, len(x) // 512):
                z = mode + (chunk / s) @ rotation
                r = residual(z, data, k)
                log_ratio = 0.5 * ((chunk**2).sum(1) - (r**2).sum(1)) - np.log(s).sum()
                weights.append(norm + log_ratio)
            values.append(estimate(np.concatenate(weights))[0])
        print(f"Gap {k}, mean log evidence {np.mean(values):.6f}")
        estimates.append(values)
    total = logsumexp(estimates, axis=0)
    print(f"Response log evidence {total.mean():.6f}, replicate SD {total.std(ddof=1):.6f}")
    if args.direct:
        _, mode, s, rotation = fits[best]
        x = ndtri(qmc.Sobol(d=DIM, seed=8129, scramble=True).random_base2(11))
        z = mode + (x / s) @ rotation
        evaluate = partial(direct, schedule=data.schedule, observed=data.observed)
        with ProcessPoolExecutor(args.workers) as pool:
            out = list(pool.map(evaluate, CENT + SCALE * z, chunksize=4))
        if any(k != best for _, k in out):
            raise ArithmeticError("Multiple relevant offsets require a mixture proposal.")
        ll = np.array([value for value, _ in out])
        logz, ess = estimate(ll + 0.5 * ((x**2).sum(1) - (z**2).sum(1)) - np.log(s).sum())
        print(f"Leading branch direct log evidence {logz:.6f}, weight ESS {ess:.1f}")


if __name__ == "__main__":
    main()
