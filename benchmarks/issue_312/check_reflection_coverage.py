"""Measure two-sigma coverage on independent runs of the standard stiff ridge."""

import argparse
import csv
import sys

import jax
import numpy as np

from cicd.tests.stiff_ridge import PEAK_LOG_L, REFERENCE_LOG_Z, build_ridge_model
from jaxns.constrained_sampler import ReflectionSampler
from jaxns.core import NestedSampler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=30)
    args = parser.parse_args()
    model = build_ridge_model()
    runner = NestedSampler(
        model=model, sampler=ReflectionSampler(), root_allocation_degree=150,
        collect_phantom_samples=True,
    )
    writer = csv.writer(sys.stdout)
    writer.writerow((
        "seed", "classic_log_z", "classic_sd", "classic_mc_log_z", "classic_mc_sd",
        "phantom_log_z", "phantom_sd", "peak_gap", "sd_x1", "sd_x16", "sd_x17",
        "sd_x5", "calls",
    ))
    for seed in range(args.start, args.start + args.count):
        state = runner.run(jax.random.PRNGKey(seed))
        result = state.to_result().trim()
        estimates = []
        for condition in (False, True):
            # Use the standard test's prefix and evidence draws. Both estimates
            # use the same tree. Independent trees provide the coverage trials.
            draws = np.asarray(result.sample_evidence(
                num_samples=1000, phantom_conditioning=condition,
                num_phantoms=result.log_L_phantom.shape[1] if condition else None,
                key=jax.random.PRNGKey(20260823),
            ).log_Z_samples)
            estimates.extend([draws.mean() - REFERENCE_LOG_Z, draws.std()])
        u = np.asarray(result.X_samples["x"])[:, [1, 16, 17, 5]]
        weights = np.exp(np.asarray(result.log_dp) - np.max(result.log_dp))
        weights /= weights.sum()
        mean = weights @ u
        widths = np.sqrt(weights @ ((u - mean) ** 2))
        writer.writerow((
            seed, float(result.log_Z_mean) - REFERENCE_LOG_Z, float(result.log_Z_uncert),
            *estimates, float(PEAK_LOG_L - result.log_L_supremum), *widths,
            int(result.total_num_likelihood_evaluations),
        ))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
