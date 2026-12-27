"""Validate paired benchmark cohorts and emit one CSV row per setting."""

import argparse
import csv
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def evidence_stats(errors: np.ndarray, sigma: np.ndarray) -> dict:
    """Signed bias, root mean square error and calibration across independent trees."""
    if not np.isfinite(errors).all() or not np.isfinite(sigma).all() or np.any(sigma <= 0):
        raise ValueError("Evidence errors must be finite and uncertainties positive.")
    z = errors / sigma
    return {
        "bias": np.mean(errors), "rmse": np.sqrt(np.mean(errors**2)),
        "mean_sigma": np.mean(sigma), "z_mean": np.mean(z),
        "z_sd": np.std(z, ddof=1) if len(z) > 1 else None,
        "coverage_2sigma": np.mean(np.abs(z) <= 2),
    }


def summarise(header: dict, rows: list[dict], warmups: list[dict]) -> dict:
    """Keep hard stops visible. Never reward a missed goal with a low cost."""
    values = {key: np.array([row[key] for row in rows]) for key in rows[0]}
    reference = header["reference"]
    result = {
        "suite": header["suite"], "problem": header["problem"], "mode": header["mode"],
        "allocation": header["allocation"],
        "sampler": header["sampler"], "n": len(rows), "first_seed": min(values["seed"]),
        "last_seed": max(values["seed"]), "hard_stops": np.count_nonzero(values["stop"]),
        **evidence_stats(values["log_z"] - reference, values["sigma"]),
        "posterior_rmse": np.sqrt(np.mean(values["posterior_error"]**2)),
        "mean_evals": np.mean(values["evals"]), "peak_rss_kib": max(values["peak_rss_kib"]),
    }
    if header["problem"] == "weak":
        # Report both tails. Overweighting a rare mode can hide many losses in the mean.
        from benchmarks.problems import WEAK_MASS

        mass = values["posterior_error"] + WEAK_MASS
        result.update(mean_mass=np.mean(mass), below_tenth=np.sum(mass < WEAK_MASS / 10),
                      above_half=np.sum(mass > 0.5))
    if header["suite"] == "timing":
        if not warmups or np.any(values["compile_s"]) or np.any(values["worker_compile_s"]):
            raise ValueError("Timing requires a warm-up and compilation-free measured runs.")
        q1, median, q3 = np.percentile(values["seconds"], [25, 50, 75])
        result.update(
            median_s=median, q25_s=q1, q75_s=q3, warmups=len(warmups),
            warmup_s=sum(w["seconds"] for w in warmups),
            compile_s=sum(w["compile_s"] for w in warmups),
            worker_compile_s=sum(w["worker_compile_s"] for w in warmups),
        )
    else:
        if np.any(values["goal_evals"] < values["evals"]):
            raise ValueError("Goal work must include the entire default run.")
        hit = values["reached"]
        if np.any(hit & ((values["goal_stop"] != 0) | (values["goal_sigma"] > header["target"]))):
            raise ValueError("Invalid goal success.")
        result.update(
            target=header["target"], reached=np.sum(hit),
            mean_spent_evals=np.mean(values["goal_evals"]),
        )
        # An incomplete cohort must not look cheaper by silently dropping expensive seeds.
        if np.all(hit):
            result["evals_to_target"] = np.mean(values["goal_evals"])
            stats = evidence_stats(values["goal_log_z"] - reference, values["goal_sigma"])
            result.update({f"goal_{k}": v for k, v in stats.items()})
        else:
            result.update(evals_to_target=None, goal_bias=None, goal_rmse=None)
    return result


def read_runs(paths: list[Path]) -> list[dict]:
    """Combine disjoint seed ranges, checking like-for-like settings before reporting."""
    groups = defaultdict(list)
    headers = {}
    warmups = defaultdict(list)
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            header = json.loads(next(stream))
            records = [json.loads(line) for line in stream]
        cell = tuple(header[k] for k in ("suite", "problem", "mode", "allocation", "sampler"))
        rows = [r for r in records if "warmup" not in r]
        start, count = header.pop("start"), header.pop("seeds")
        if not rows or [r["seed"] for r in rows] != list(range(start, start + count)):
            raise ValueError(f"{path} is incomplete or has duplicate seeds.")
        # Shards can run on different pinned cores with the same CPU count.
        if header["cpu_affinity"] is not None:
            header["cpu_count"] = len(header.pop("cpu_affinity"))
        if headers.setdefault(cell, header) != header:
            raise ValueError(f"Inconsistent settings for {cell}.")
        groups[cell].extend(rows)
        warmups[cell].extend(r["warmup"] for r in records if "warmup" in r)

    if not groups:
        raise ValueError("No benchmark records found.")
    comparisons = {}
    paired_seeds = {}
    output = []
    for cell, rows in sorted(groups.items()):
        header = headers[cell]
        seeds = sorted(r["seed"] for r in rows)
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"Duplicate seeds in {cell}.")
        # Only the kernel and allocation (including its dependent increment) may differ.
        shared = {k: v for k, v in header.items() if k not in (
            "sampler", "allocation", "kernel", "delta_K",
        )}
        # The two runners may use different hardware and budgets. Match their
        # seeds, while allowing accuracy to use a larger cohort than timing.
        if paired_seeds.setdefault(cell[:2], seeds) != seeds:
            raise ValueError(f"Unmatched seeds for {cell[:2]}.")
        if comparisons.setdefault(cell[:3], shared) != shared:
            raise ValueError(f"Unmatched settings for {cell[:3]}.")
        result = summarise(header, rows, warmups[cell])
        result.update(header)
        output.append(result)
    expected = set(itertools.product(("uniform", "evidence_improving"), ("slice", "reflection")))
    for case in comparisons:
        if {cell[3:] for cell in groups if cell[:3] == case} != expected:
            raise ValueError(f"Missing a sampler/allocation setting for {case}.")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    args = parser.parse_args()
    rows = read_runs([p for d in args.directories for p in sorted(d.glob("*.jsonl"))])
    columns = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(sys.stdout, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
