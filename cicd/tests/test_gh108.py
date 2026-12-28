"""Memory stability when repeatedly reconstructing equivalent local samplers."""

import gc
import os

import jax
import numpy as np
import psutil
import pytest

from jaxns.core import NestedSampler
from jaxns.model import Model
from jaxns.priors import Prior


@pytest.mark.requirement("REQ-251")
def test_gh108():
    import tensorflow_probability.substrates.jax as tfp

    tfpd = tfp.distributions
    process = psutil.Process(os.getpid())

    def nested_sampling():
        def prior_model():
            return Prior(tfpd.Uniform(0., 1.), name="x").realise()

        # Reconstruct the function and the model every time, as in #108.
        ns = NestedSampler(model=Model(prior_model=prior_model))
        jax.block_until_ready(ns.run().to_result())

    # The first execution owns a compiled depth program and sample buffers.
    # Compare equivalent warmed runs. Clearing JAX caches between them would
    # measure fresh compiler allocations and prevent the reuse under test.
    jax.clear_caches()
    nested_sampling()
    gc.collect()
    baseline = process.memory_info().rss
    rss = []
    for _ in range(6):
        nested_sampling()
        gc.collect()
        rss.append(process.memory_info().rss)

    np.testing.assert_allclose(np.asarray(rss) / 2**30, baseline / 2**30, atol=2e-2)
