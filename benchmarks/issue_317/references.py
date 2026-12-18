"""Independent quadrature checks for the non-analytic posterior observables."""

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import roots_legendre
from scipy.stats import multivariate_normal, norm

from benchmarks.issue_275.jones_reference import reference_summary
from benchmarks.paper_phantom_conditioning.cases import (
    CG8_BETA,
    CG8_LIKELIHOOD_COVARIANCE,
    CG8_LIKELIHOOD_MEAN,
)


def rosenbrock(order: int) -> tuple[float, float]:
    """Integrate the nearest-neighbour factors, splitting at the sign boundary."""
    nodes, weights = roots_legendre(order)
    x = np.concatenate(((nodes - 1) * 2.5, (nodes + 1) * 2.5))
    weights = np.tile(weights / 4, 2)
    pair = np.exp(-(1 - x[:, None]) ** 2 - 100 * (x[None, :] - x[:, None] ** 2) ** 2)
    integrated = np.ones_like(x)
    for _ in range(9):
        integrated = pair @ (weights * integrated)
    z = weights @ integrated
    return float(np.log(z)), float((weights * integrated)[:order].sum() / z)


def curved_gaussian() -> tuple[float, float]:
    """Given the first coordinate the shear is a shift of a conditional normal."""
    mean = np.asarray(CG8_LIKELIHOOD_MEAN)
    cov = CG8_LIKELIHOOD_COVARIANCE
    slope = cov[1:, 0] / cov[0, 0]
    conditional = cov[1:, 1:] - np.outer(slope, cov[0, 1:])
    # Integrate the seven remaining variables against their standard normal prior.
    overlap = multivariate_normal(cov=conditional + np.eye(7))

    def integrand(x):
        delta = x - mean[0]
        m = mean[1:] + slope * delta
        m[0] += CG8_BETA * (delta**2 - cov[0, 0])
        density = norm.pdf(x) * norm.pdf(delta, scale=np.sqrt(cov[0, 0])) * overlap.pdf(m)
        return density * np.array([1.0, x])

    (z, first), _ = quad_vec(integrand, -np.inf, np.inf, epsabs=1e-17)
    return float(np.log(z)), float(first / z)


if __name__ == "__main__":
    for size in (512, 1024):
        print("rosen", size, rosenbrock(size))
    print("curve", curved_gaussian())
    for size in (128, 256):
        print("jones", size, reference_summary(size, 256))
