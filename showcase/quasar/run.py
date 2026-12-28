"""Fit the same two light curves with one local runner or a shared worker pool."""

import argparse
import json
import time
from pathlib import Path

import jax
import numpy as np
from scipy.special import softmax

from jaxns.constrained_sampler import UniDimSliceSampler
from jaxns.core import NestedSampler
from jaxns.distributed_core import DistributedNestedSampler
from jaxns.model import Model
from showcase.quasar.model import observations, prior_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visits", type=int, default=32)
    parser.add_argument("--port", type=int, help="Coordinator port for distributed runs")
    parser.add_argument("--roots", type=int, default=120)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--save", type=Path, help="Optional weighted samples for the alignment viewer"
    )
    parser.add_argument("--batch", type=int, help="Local likelihood batch size")
    opts = parser.parse_args()
    if not jax.config.x64_enabled:
        parser.error("Set JAX_ENABLE_X64=1 for the covariance calculation.")
    if opts.port is not None and opts.batch is not None:
        parser.error("Set distributed likelihood_batch_size on each worker")
    args = observations(opts.visits)
    # Preserve the four-dimensional slice baseline used for the published timings.
    settings = {
        "model": Model(prior_model),
        "root_allocation_degree": opts.roots,
        "sampler": UniDimSliceSampler(num_slices=20),
    }
    if opts.port is None:
        runner = (
            NestedSampler(**settings)
            if opts.batch is None
            else NestedSampler(
                **settings,
                likelihood_batch_size=opts.batch,
            )
        )
    else:
        runner = DistributedNestedSampler(**settings, coordinator_port=opts.port)
    key = jax.random.PRNGKey(opts.seed)
    start = time.perf_counter()
    state = runner.run(key=key, args=args)
    result = jax.block_until_ready(state.to_result().trim())
    elapsed = time.perf_counter() - start
    w = softmax(np.asarray(result.log_dp))
    lag = np.asarray(result.X_samples["delay_days"])
    mu = lag @ w
    print(
        json.dumps(
            {
                "seed": opts.seed,
                "visits": opts.visits,
                "roots": opts.roots,
                "wall_s": elapsed,
                "calls": int(result.total_num_likelihood_evaluations),
                "log_z": float(result.log_Z_mean),
                "log_z_sd": float(result.log_Z_uncert),
                "delay_days": float(mu),
                "sd_days": float(np.sqrt((lag - mu) ** 2 @ w)),
            }
        ),
        flush=True,
    )
    if opts.save:
        opts.save.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            opts.save,
            visits=opts.visits,
            delay=lag,
            weight=w,
            trend=np.asarray(result.X_samples["trend"]),
        )


if __name__ == "__main__":
    main()
