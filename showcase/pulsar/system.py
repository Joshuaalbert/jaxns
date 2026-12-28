"""Synthetic discovery priors and visit schedule in observer timing units."""

import numpy as np

# Times are seconds, angles degrees, radio frequencies GHz, masses solar masses.
# Q is fixed for generating the data. Each trial has its own 1 + redshift.
C = 299792458.0
G = 6.67430e-11
GM = 1.3271244e20
SUN = GM / C**3
Q = 1.01
TAU = 2 * np.pi
F = 100 / Q
FDOT = -1e-15 / Q**2
R = np.pi / 180
BAND = np.array([0.8, 1.4, 2.0])
K = 4.148808e-3  # Dispersion delay in seconds for DM in pc cm^-3 and GHz.
DAY = 86400.0
BASE = np.array(
    [
        1.4 * Q,
        0.60 * Q,
        10000 * Q,
        5400 * Q,
        0.06,
        50,
        18,
        72,
        15,
        3 * DAY * Q,
        0.4,
        60,
        55,
        20,
        0.7,
        45,
        35,
        F,
        48,
        25,
        7200,
        52,
        -60,
        0.2,
        FDOT,
        47,
        4,
        0.01,
        100.0,
    ]
)
NAMES = [
    "mzNS",
    "mzWD",
    "mzBH",
    "PinZ",
    "ein",
    "iin",
    "node",
    "periIn",
    "MIn",
    "PoutZ",
    "eout",
    "iout",
    "periOut",
    "MOut",
    "chi",
    "thetaBH",
    "psiBH",
    "nuZ",
    "thetaNS",
    "psiNS",
    "wdPeriod",
    "thetaWD",
    "psiWD",
    "phase0",
    "fdotZ",
    "alpha",
    "sigma",
    "z",
    "DM",
]
# Injected times set the observing schedule once. A and B are the fitted
# campaigns and C is held out. These epochs are independent of trial z.
rng = np.random.default_rng(18366)
DAYS = np.sort(
    np.r_[
        np.linspace(-7, 7, 24) + rng.uniform(-0.23, 0.23, 24),
        120 + np.linspace(-7, 7, 24) + rng.uniform(-0.24, 0.24, 24),
        207 + np.linspace(-1.5, 1.5, 9),
    ]
)
TIMES = DAYS * DAY * Q
TRAIN = 48
FIRST = 24

# Cartesian spin components avoid a coordinate singularity. Positive
# quantities with appreciable relative uncertainty use log coordinates.
TRUTH = BASE.copy()


def axis(t: float, p: float) -> np.ndarray:
    return np.array([np.cos(p * R) * np.sin(t * R), np.sin(p * R) * np.sin(t * R), np.cos(t * R)])


TRUTH[14:17] = BASE[14] * axis(*BASE[15:17])
TRUTH[20] = np.log(BASE[20])
TRUTH[26] = np.log(BASE[26])
NAMES[14:17] = ["sx", "sy", "sz"]
NAMES[20] = "lnP_WD"
NAMES[26] = "lnWidth"
SCALE = np.array(
    [
        6e-4,
        2.5e-4,
        0.08,
        0.0014,
        0.00012,
        0.025,
        0.05,
        0.055,
        0.055,
        0.007,
        0.0000016,
        0.00012,
        0.00012,
        0.00012,
        0.012,
        0.025,
        0.025,
        6e-8,
        0.45,
        4,
        0.45,
        8,
        18,
        0.09,
        4e-16,
        0.55,
        0.055,
        0.00010,
        0.12,
    ]
)
# The forecast is a deliberately local problem with identifying prior information.
# Redshift uses the external measurement.
z0 = np.random.default_rng(3157).normal(size=len(TRUTH))
z0[27] = 0.0
CENT = TRUTH + SCALE * z0
NOISE = 0.03
AMP = 0.018
WIDTH = 0.006
KDEL = K * F / BAND**2


DIM = len(TRUTH)
ERRORS = np.array([NOISE] * 3 + [AMP, WIDTH])


def convert(par: np.ndarray) -> np.ndarray:
    """Restore spherical spin angles and positive quantities before integration."""
    q = par.copy()
    q[14] = np.linalg.norm(par[14:17])
    q[15] = np.arccos(par[16] / q[14]) / R
    q[16] = np.arctan2(par[15], par[14]) / R
    q[20] = np.exp(par[20])
    q[26] = np.exp(par[26])
    return q
