"""Time a fixed sampler request separately from a physical call census."""

import argparse
import json
import statistics
import time

import jax
import jax.numpy as jnp
import numpy as np

from cicd.tests.stiff_ridge import DIMENSION, PEAK_LOG_L, ridge_log_likelihood
from jaxns.constrained_sampler import ReflectionSampler, UniDimSliceSampler
from jaxns.samples import SeedPoint
from jaxns.sampling.batching import sample_complete_chains
from jaxns.sampling.protocol import ConstrainedSampleRequest


def spectrum(x: jax.Array, channels: int) -> jax.Array:
    """Add differentiable work without changing the thin ridge scale."""
    value = ridge_log_likelihood(x)
    if channels:
        f = jnp.arange(channels, dtype=x.dtype) * 0.01
        for i in range(4):
            f = jnp.sin(f + x[2 + i]) + f
        value -= 0.001 * jnp.mean(f**2)
    return value


def request(width: int, channels: int) -> ConstrainedSampleRequest:
    """Start on the analytic ridge, with a mix of tight and loose contours."""
    seeds = jnp.full((width, DIMENSION), 0.5, dtype=jnp.float64)
    return ConstrainedSampleRequest(
        keys=jax.random.split(jax.random.PRNGKey(328), width),
        valid=jnp.ones(width, dtype=bool),
        from_root=jnp.zeros(width, dtype=bool),
        log_L_constraints=PEAK_LOG_L - jnp.geomspace(20.0, 1.0e8, width),
        seed_points=SeedPoint(seeds, jax.vmap(lambda x: spectrum(x, channels))(seeds)),
    )


def measure(kernel, size, data, channels: int, repeats: int, census: bool) -> None:
    calls = []

    class Spectrum:
        def log_likelihood(self, x, args=(), params=None):
            if census:
                # A callback per mapped point, including any physical filler.
                jax.debug.callback(lambda _: calls.append(1), x[0])
            return spectrum(x, channels)

    model = Spectrum()
    start = time.perf_counter()

    def evaluate(r):
        if size == -1:
            return kernel.get_samples(r, model=model)
        if not size:
            return sample_complete_chains(kernel, r, model=model)
        from jaxns.sampling.continuation import run_chains

        return run_chains(kernel, r, model=model, likelihood_batch_size=size)

    program = jax.jit(evaluate).lower(data).compile()
    compile_s = time.perf_counter() - start
    memory = program.memory_analysis()
    result = jax.block_until_ready(program(data))
    times = []
    if census:
        jax.effects_barrier()
    else:
        for _ in range(repeats):
            start = time.perf_counter()
            jax.block_until_ready(program(data))
            times.append(time.perf_counter() - start)
    print(json.dumps({
        "sampler": repr(kernel), "batch": size, "channels": channels, "width": len(data.valid), "compile_s": compile_s,
        "temp_bytes": None if memory is None else memory.temp_size_in_bytes,
        "logical": int(result.num_likelihood_evaluations.sum()),
        "physical": len(calls) if census else None,
        "median_s": statistics.median(times) if times else None,
        "checksum": float(np.sum(result.log_likelihoods)),
    }), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--channels", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--batch", nargs="+", type=int, default=[0, 1, 4, 8])
    parser.add_argument("--census", action="store_true")
    options = parser.parse_args()
    data = request(options.width, options.channels)
    for sampler in [UniDimSliceSampler(32), ReflectionSampler(num_cycles=8, num_bounces=5)]:
        for size in options.batch:
            measure(sampler, size, data, options.channels, options.repeats, options.census)
