"""Turn a saved fit into a standalone interactive alignment plot."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from showcase.quasar.model import LAG_LIMIT, TRUE_LAG, observations
from showcase.quasar.reference import grid


def display_data(fit: Path, cells: int) -> dict:
    """Plot a normalized histogram and filter density on the same scale in days."""
    with np.load(fit, allow_pickle=False) as data:
        n = int(data["visits"])
        delay = data["delay"]
        weight = data["weight"]
        trend = data["trend"]
    if (
        delay.ndim != 1
        or weight.shape != delay.shape
        or trend.shape != (len(delay), 3)
        or not np.isfinite(delay).all()
        or not np.isfinite(trend).all()
        or np.any(abs(delay) > LAG_LIMIT)
        or np.any(weight < 0)
        or not np.isclose(weight.sum(), 1)
    ):
        raise ValueError("Expected weighted samples from showcase.quasar.run.")

    obs = observations(n)
    t, mag, noise, design = obs
    lag, scores = grid(obs, cells)
    mass = softmax(scores)
    step = 2 * LAG_LIMIT / cells
    # Zoom in around both distributions. The area is still normalized on the full prior.
    lo, hi = np.interp([0.001, 0.999], mass.cumsum() - mass / 2, lag)
    order = delay.argsort()
    a, b = np.interp([0.001, 0.999], weight[order].cumsum(), delay[order])
    left = min(lo, a, TRUE_LAG)
    right = max(hi, b, TRUE_LAG)
    padding = max(0.1 * (right - left), 2 * step)
    edges = np.linspace(max(left - padding, -LAG_LIMIT), min(right + padding, LAG_LIMIT), 45)
    hist = np.histogram(delay, bins=edges, weights=weight)[0] / (edges[1] - edges[0])
    view = (lag >= edges[0]) & (lag <= edges[-1])
    return {
        "time": t.tolist(),
        "a": mag[:n].tolist(),
        "b": mag[n:].tolist(),
        "offset": (design[n:] @ (weight @ trend)).tolist(),
        "noise": noise.tolist(),
        "edges": edges.tolist(),
        "hist": hist.tolist(),
        "curve": np.column_stack([lag[view], mass[view] / step]).tolist(),
        "mean": float(weight @ delay),
        "reference": float(lag @ mass),
        "truth": TRUE_LAG,
        "limit": LAG_LIMIT,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path, help="NPZ created with run --save")
    parser.add_argument("--cells", type=int, default=16384)
    args = parser.parse_args()
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    # Only numeric arrays generated above are embedded. The page needs no server.
    payload = json.dumps(
        display_data(args.fit, args.cells), allow_nan=False, separators=(",", ":")
    )
    output = args.fit.with_suffix(".html")
    output.write_text(template.replace("__CURVES__", payload), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
