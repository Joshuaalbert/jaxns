import dataclasses

import jax
import numpy as np
import pytest
from jax import numpy as jnp
from jax import random
from tensorflow_probability.substrates import jax as tfp

from jaxns.diagnostics.plotting import _weighted_percentile
from jaxns.diagnostics.reference import (
    bruteforce_evidence,
    bruteforce_posterior_samples,
)
from jaxns.model import Model
from jaxns.priors import Prior
from jaxns.pytree import PureDataclassPytree
from jaxns.random_utils import resample

tfpd = tfp.distributions


@pytest.mark.requirement("REQ-258")
def test_resample():
    x = random.normal(key=random.PRNGKey(0), shape=(50,))
    logits = -jnp.ones(50)
    samples = {'x': x}
    assert jnp.all(resample(random.PRNGKey(0), samples, logits)['x'] == resample(random.PRNGKey(0), x, logits))


@pytest.mark.requirement("REQ-260")
def test_weighted_percentile():
    # Test the weighted percentile function
    samples = np.asarray([1, 2, 3, 4, 5])
    log_weights = np.asarray([0, 0, 0, 0, 0])
    percentiles = [50]
    assert np.allclose(_weighted_percentile(samples, log_weights, percentiles), 3.0)


@pytest.mark.requirement("REQ-261")
def test_bruteforce_utilities_preserve_model_unit_dtypes():
    def prior_model():
        x = Prior(
            tfpd.Uniform(
                low=jnp.asarray(0.0, dtype=jnp.float32),
                high=jnp.asarray(1.0, dtype=jnp.float32),
            ),
            name='x',
        ).realise()
        y = Prior(
            tfpd.Uniform(
                low=jnp.asarray(0.0, dtype=jnp.float64),
                high=jnp.asarray(1.0, dtype=jnp.float64),
            ),
            name='y',
        ).realise()
        return -jnp.square(x.astype(jnp.float64)) - jnp.square(y)

    model = Model(prior_model=prior_model)

    # jaxctx validates each realised U leaf against the corresponding prior.
    # Exercising mixed precision proves that grid flattening does not erase
    # those leaf-level dtype contracts.
    log_evidence = bruteforce_evidence(model=model, grid_res=4)
    _, weights = bruteforce_posterior_samples(model=model, grid_res=4)

    assert jnp.isfinite(log_evidence)
    assert jnp.all(jnp.isfinite(weights.log_abs_val))


@pytest.mark.requirement("REQ-261")
def test_bruteforce_evidence_assigns_unit_volume_to_constant_likelihood():
    """A regular U-space grid must integrate the unit likelihood to one."""

    def prior_model():
        Prior(
            tfpd.Uniform(
                low=jnp.zeros(2),
                high=jnp.ones(2),
            ),
            name='x',
        ).realise()
        return jnp.asarray(0.0)

    log_evidence = bruteforce_evidence(
        model=Model(prior_model=prior_model),
        grid_res=4,
    )

    np.testing.assert_allclose(log_evidence, 0.0, atol=1e-8)


@pytest.mark.requirement("REQ-261")
def test_bruteforce_reference_vectorisation_matches_memory_bounded_batches():
    """The fast default and explicitly bounded reference paths must agree."""

    def prior_model():
        x = Prior(tfpd.Uniform(low=-1.0, high=2.0), name='x').realise()
        y = Prior(tfpd.Uniform(low=0.0, high=1.0), name='y').realise()
        return -jnp.square(x - y)

    model = Model(prior_model=prior_model)
    vectorised_log_Z = bruteforce_evidence(model=model, grid_res=7)
    bounded_log_Z = bruteforce_evidence(
        model=model,
        grid_res=7,
        batch_size=5,
    )
    vectorised_x, vectorised_weights = bruteforce_posterior_samples(
        model=model,
        grid_res=7,
    )
    bounded_x, bounded_weights = bruteforce_posterior_samples(
        model=model,
        grid_res=7,
        batch_size=5,
    )

    # Reduction order differs between vectorised and fixed-width batches, so
    # float32 model leaves agree to their arithmetic precision rather than
    # bitwise identity.
    np.testing.assert_allclose(vectorised_log_Z, bounded_log_Z, rtol=5e-8)
    np.testing.assert_allclose(vectorised_x['x'], bounded_x['x'], rtol=0.0)
    np.testing.assert_allclose(vectorised_x['y'], bounded_x['y'], rtol=0.0)
    np.testing.assert_allclose(
        vectorised_weights.log_abs_val,
        bounded_weights.log_abs_val,
        rtol=5e-8,
    )


@dataclasses.dataclass(frozen=True, slots=True)
class MockPyTree171(PureDataclassPytree):
    x: jax.Array  # [N]


MockPyTree171.register_pytree()


@pytest.mark.requirement("REQ-019")
def test_gh171(tmp_path):
    pytree = MockPyTree171(jnp.array([1., 2., 3.]))
    filename = str(tmp_path / "results.pkl")
    pytree.save(filename)
    loaded_pytree = MockPyTree171.load(filename)
    np.testing.assert_allclose(loaded_pytree.x, pytree.x)
