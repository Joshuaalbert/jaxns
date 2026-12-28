"""CPU-only integration for preparation, validation and plotting.

The sampled likelihood does not load the library or integrate trial trajectories.
"""

import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.integrate import DOP853
from scipy.spatial.transform import Rotation

from benchmarks.pulsar.system import SUN, TAU, TIMES, TRAIN, C, G, R, axis, convert

# DOP853's 12 stages plus the final combination, without an adaptive controller.
TABLE = np.ascontiguousarray(np.vstack([DOP853.A, DOP853.B]), dtype=np.float64)
LIBRARY = Path(__file__).with_name("force.so")


@lru_cache(maxsize=1)
def library(path: Path) -> ct.CDLL:
    if not path.exists():
        raise FileNotFoundError("Build force.so as described in benchmarks/pulsar/README.md")
    lib = ct.CDLL(str(path))
    arr = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    lib.solve.argtypes = [arr, arr, arr, arr, ct.c_int, ct.c_double, arr, arr]
    lib.solve.restype = None
    return lib


def orbit(
    mu: float, p: float, e: float, inc: float, node: float, peri: float, mean: float
) -> tuple[np.ndarray, np.ndarray]:
    """Convert Kepler labels to initial relative position and momentum per mass."""
    a = (mu * (p / TAU) ** 2) ** (1 / 3)
    E = mean * R
    for _ in range(8):
        E -= (E - e * np.sin(E) - mean * R) / (1 - e * np.cos(E))
    b = np.sqrt(1 - e * e)
    rot = Rotation.from_euler("ZXZ", [node, inc, peri], degrees=True)
    return a * rot.apply([np.cos(E) - e, b * np.sin(E), 0]), (TAU * a / p) / (
        1 - e * np.cos(E)
    ) * rot.apply([-np.sin(E), b * np.cos(E), 0])


def start(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Transform the two Jacobi orbits to barycentric initial data, G = c = 1."""
    m = q[:3] * SUN
    mb = m[0] + m[1]
    r, v = orbit(mb, *q[3:9])
    X, V = orbit(m.sum(), *q[9:12], 0.0, *q[12:14])

    def jac(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        c = y * m[2] / m.sum()
        return np.array([c + x * m[1] / mb, c - x * m[0] / mb, -mb * y / m.sum()])

    scale = 1 + q[27]
    x = jac(r, X)
    p = m[:, None] * jac(v, V)
    s = axis(q[18], q[19])
    # Stellar moments of inertia are in SI. Geometric spins scale as mass squared.
    Iwd = 0.2 * (m[1] / scale) * C**3 / G * 8.7e6**2
    spin = np.array(
        [
            TAU * 1.3e38 * G / C**5 * q[17] * scale**3 * s,
            TAU * Iwd * G / C**5 / q[20] * scale**2 * axis(q[21], q[22]),
            q[14] * m[2] ** 2 * axis(q[15], q[16]),
        ]
    )
    e = np.array([0.0, 0.0, 1.0]) - s[2] * s
    return m, np.r_[x.ravel(), p.ravel(), spin.ravel(), e / np.linalg.norm(e), 0.0]


def solve(
    q: np.ndarray, times: np.ndarray, h: float, *, library_path: Path = LIBRARY
) -> tuple[np.ndarray, np.ndarray]:
    """Return observables at sorted epochs and the initial derivative for cross-checks."""
    times = np.ascontiguousarray(times, dtype=np.float64)
    if (
        times.ndim != 1
        or not np.isfinite(times).all()
        or (np.diff(times) < 0).any()
        or not np.isfinite(h)
        or h <= 0
    ):
        raise ValueError("Expected sorted finite seconds and a positive maximum step.")
    m, y = start(np.asarray(q, dtype=np.float64))
    if m.shape != (3,) or y.shape != (31,) or TABLE.shape != (13, 12):
        raise ValueError("Unexpected state or DOP853 tableau shape.")
    out = np.empty((times.size, 28))
    dy = np.empty(31)
    library(library_path).solve(m, y, TABLE, times, times.size, h, out, dy)
    if not np.isfinite(out).all():
        raise ArithmeticError("Invalid trajectory")
    return out, dy


def response(q: np.ndarray, h: float, n: int = TRAIN) -> np.ndarray:
    """Clock offset, relative delay, meridian turns, sightline angle and radial speed."""
    times = np.sort(np.r_[0.0, TIMES[:n]])
    out, _ = solve(convert(q), times, h)
    values = out[np.searchsorted(times, TIMES[:n]), :5]
    # The time origin is local to this orbit, including both companion delays.
    values[:, 1] -= out[np.searchsorted(times, 0.0), 1]
    return values
