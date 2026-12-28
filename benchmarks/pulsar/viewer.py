"""Reproduce intervals and display orbits from the directly reweighted fit."""

import base64
import csv
import json
from pathlib import Path

import numpy as np

from benchmarks.pulsar.integrate import solve
from benchmarks.pulsar.system import DAY, NOISE, TIMES, TRAIN, TRUTH, F, R, convert

FIELDS = [
    ("NS mass", "M☉", 5),
    ("WD mass", "M☉", 5),
    ("BH mass", "M☉", 2),
    ("Inner P", "s", 2),
    ("Inner e", "", 5),
    ("Inner i", "°", 3),
    ("Node", "°", 3),
    ("Inner ω", "°", 3),
    ("Inner M", "°", 3),
    ("Outer P", "d", 5),
    ("Outer e", "", 7),
    ("Outer i", "°", 5),
    ("Outer ω", "°", 5),
    ("Outer M", "°", 5),
    ("BH spin χ", "", 4),
    ("BH tilt", "°", 2),
    ("BH az.", "°", 2),
    ("NS freq.", "Hz", 4),
    ("NS tilt", "°", 2),
    ("NS az.", "°", 2),
    ("WD spin P", "h", 2),
    ("WD tilt", "°", 1),
    ("WD az.", "°", 1),
    ("Phase", "turns", 3),
    ("Spin drift", "10⁻¹⁵ Hz/s", 2),
    ("Beam tilt", "°", 2),
    ("Beam σ", "°", 2),
    ("Redshift", "", 6),
    ("DM", "pc cm⁻³", 3),
]


def physical(q: np.ndarray) -> np.ndarray:
    """Convert timing-frame samples to source-frame quantities for display."""
    v = convert(q)
    a = 1 + q[27]
    v[:4] /= a
    v[9] /= a * DAY
    v[17] *= a
    v[20] /= 3600
    v[24] *= a * a * 1e15
    return v


def render(q: np.ndarray, i: int) -> dict:
    # Render exactly three source days. Relative coordinates preserve
    # separation when quantising the trajectory for the embedded viewer.
    v = convert(q)
    a = 1 + q[27]
    o, _ = solve(v, np.linspace(0, 3 * DAY * a, 1537), h=85.0)
    ns, wd, bh = [o[:, j : j + 3] / a for j in [5, 8, 11]]
    mid = (v[0] * ns + v[1] * wd) / (v[0] + v[1])
    data = np.column_stack([mid, ns - wd, bh, o[:, 14:23], o[:, 25:28], o[:, [23, 24, 4]]])
    if data.shape != (1537, 24):
        raise ValueError("Unexpected orbit frame for viewer")
    orbit = base64.b64encode(data.astype("<f4").tobytes()).decode("ascii")
    return {
        "idx": int(i),
        "masses": (q[:3] / a).tolist(),
        "seconds": 3 * DAY,
        "inner": v[3] / a,
        "alpha": v[25] * R,
        "width": v[26] * R,
        "freq": q[17] * a,
        "dm": v[28],
        "z": v[27],
        "orbit": orbit,
    }


def quant(
    x: np.ndarray, w: np.ndarray, probs: tuple[float, ...] = (0.025, 0.16, 0.5, 0.84, 0.975)
) -> np.ndarray:
    order = np.argsort(x)
    return np.interp(probs, np.cumsum(w[order]) - 0.5 * w[order], x[order])


def export(
    output: Path,
    q: np.ndarray,
    w: np.ndarray,
    ids: np.ndarray,
    gaps: np.ndarray,
    forecast: np.ndarray,
    observed: np.ndarray,
) -> None:
    """Use every weighted draw for statistics and a subset for the orbit selector."""
    p = np.vstack([physical(row) for row in q])
    truth = physical(TRUTH)
    qs = np.array([quant(x, w) for x in p.T])
    covered = np.sum((qs[:, 0] <= truth) & (truth <= qs[:, 4]))
    print(f"Central 95% intervals contain {covered} of {len(truth)} injected values")
    with (output / "posterior.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["sample_row", "weight", "gap_turns"] + [name + " " + unit for name, unit, _ in FIELDS]
        )
        writer.writerows(zip(ids, w, gaps, *p.T))
    cols = []
    with (output / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["parameter", "unit", "injected", "p025", "p16", "median", "p84", "p975"])
        for j, (name, unit, digits) in enumerate(FIELDS):
            cols.append([name, unit, p[:, j].tolist(), truth[j], digits])
            writer.writerow([name, unit, truth[j], *qs[j]])
    count = min(48, len(w))
    draws = np.searchsorted(w.cumsum(), (np.arange(count) + 0.5) / count)
    rng = np.random.default_rng(7901)
    rng.shuffle(draws)
    # Start from a representative orbit close to the posterior median spin.
    j = np.argmin(abs(p[draws, 14] - qs[14, 2]))
    draws[[0, j]] = draws[[j, 0]]
    states = [render(q[i], i) for i in draws]
    # Phase wraps at one turn, so average phasors before converting to milliseconds.
    diff = forecast - observed
    mu = np.angle(np.einsum("n,nij->ij", w, np.exp(2j * np.pi * diff))) / (2 * np.pi)
    noise = np.random.default_rng(133).normal(size=diff.shape) * NOISE
    centered = (diff - mu + noise + 0.5) % 1 - 0.5
    future = []
    for i, j in np.ndindex(mu.shape):
        lo, hi = (quant(centered[:, i, j], w, (0.025, 0.975)) + mu[i, j]) * 1000 / F
        future.append([TIMES[TRAIN + i] / DAY, [800, 1400, 2000][j], mu[i, j] * 1000 / F, lo, hi])
    np.savetxt(
        output / "holdout.csv",
        future,
        delimiter=",",
        header="observer_day_nominal,MHz,predicted_minus_observed_ms,lo95_ms,hi95_ms",
        comments="",
    )
    print(f"Held-out phase RMS {np.sqrt(np.mean(mu**2)) * 1000 / F:.4g} ms")
    payload = {
        "reference": render(TRUTH, -1),
        "w": w.tolist(),
        "cols": cols,
        "stats": qs.tolist(),
        "draws": states,
        "forecast": future,
    }
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    javascript = Path(__file__).with_name("viewer.js").read_text(encoding="utf-8")
    data = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    html = template.replace("__VIEWER__", javascript).replace("__PAIR__", data)
    (output / "pulsar.html").write_text(html, encoding="utf-8")
