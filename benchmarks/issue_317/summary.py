"""Compute run-level bias, paired differences and Student t intervals."""

import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
from scipy.stats import t


def interval(x: np.ndarray) -> str:
    """Pointwise 95% interval over independently seeded trees or pairs."""
    half_width = t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return f"{x.mean():+.5f} [{x.mean()-half_width:+.5f}, {x.mean()+half_width:+.5f}]"


def summary(source: Path) -> None:
    by_problem = {}
    files = sorted(source.rglob("*.csv")) if source.is_dir() else [source]
    if not files:
        raise ValueError(f"No results found in {source}")
    for path in files:
        with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as stream:
            for row in csv.DictReader(stream):
                seed = int(row["seed"]) - (1000000 if row["arm"] == "pilot" else 0)
                data = by_problem.setdefault(row["problem"], {}).setdefault(row["arm"], {})
                if seed in data:
                    raise ValueError(f"Duplicate seed {seed} in {path}")
                data[seed] = [
                    float(row[name]) for name in ("error", "moment_error", "uncert", "calls")
                ]
    for name, samples in sorted(by_problem.items()):
        seeds = sorted(samples["online"])
        print(name, len(seeds))
        results = {}
        for arm, rows in sorted(samples.items()):
            if sorted(rows) != seeds:
                raise ValueError(f"Unpaired seeds in {name} {arm}")
            data = np.asarray([rows[seed] for seed in seeds])
            if not np.all(np.isfinite(data)):
                raise ValueError(f"Non-finite result in {name} {arm}")
            results[arm] = data
            z, moment, sd, calls = data.T
            print(
                arm, interval(z), interval(moment),
                f"RMSE {np.sqrt(np.mean(z**2)):.4f} {np.sqrt(np.mean(moment**2)):.5f}",
                f"coverage {(np.abs(z) <= 2 * sd).mean():.3f} calls {calls.mean():.0f}",
            )
        for arm in ("fixed", "replay"):
            if arm in results:
                delta = results["online"] - results[arm]
                print("online minus", arm, interval(delta[:, 0]), interval(delta[:, 1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="A CSV, gzipped CSV, or directory of CSV files.")
    summary(parser.parse_args().source)
