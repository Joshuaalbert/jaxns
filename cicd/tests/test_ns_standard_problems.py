from collections.abc import Callable
from dataclasses import dataclass

import jax
import matplotlib
import numpy as np
import pytest
from jax import numpy as jnp
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import logsumexp
from tensorflow_probability.substrates import jax as tfp

from cicd.tests.stiff_ridge import REFERENCE_LOG_Z, build_ridge_model
from jaxns.constrained_sampler import (
    AbstractSampler,
    ReflectionSampler,
    UniDimSliceSampler,
)
from jaxns.core import NestedSampler
from jaxns.diagnostics.reference import bruteforce_evidence
from jaxns.model import Model
from jaxns.priors import Prior

matplotlib.use("Agg")

tfpd = tfp.distributions
tfb = tfp.bijectors


@pytest.fixture(autouse=True)
def _clear_case_specific_jax_executables():
    """Bound memory while this module compiles many unrelated model shapes."""
    yield
    jax.clear_caches()


@dataclass(frozen=True, slots=True)
class StandardProblemCase:
    name: str
    build_case: Callable
    run_seed: int = 42
    sampler: AbstractSampler | None = None
    roots: int | None = None
    classic_sigma: float = 3.0
    evidence_draws: int = 1000


def _log_normal(x, mean, cov):
    L = jnp.linalg.cholesky(cov)
    dx = x - mean
    dx = solve_triangular(L, dx, lower=True)
    return -0.5 * x.size * jnp.log(2.0 * jnp.pi) - jnp.sum(jnp.log(jnp.diag(L))) - 0.5 * dx @ dx


def _gaussian_mixture_evidence(prior_mean, prior_cov, component_means, component_covs, weights):
    component_log_z = jnp.asarray([
        _log_normal(mean, prior_mean, prior_cov + cov)
        for mean, cov in zip(component_means, component_covs)
    ])
    return logsumexp(jnp.log(weights) + component_log_z)


def _weak_curving_bijector(ndims: int, beta: float, sigma0: float):
    zero = jnp.asarray(0.0)

    def _forward(z):
        shift = beta * (z[..., 0] ** 2 - sigma0 ** 2)
        first = z[..., :1]
        second = (z[..., 1] + shift)[..., None]
        tail = z[..., 2:]
        return jnp.concatenate([first, second, tail], axis=-1)

    def _inverse(x):
        shift = beta * (x[..., 0] ** 2 - sigma0 ** 2)
        first = x[..., :1]
        second = (x[..., 1] - shift)[..., None]
        tail = x[..., 2:]
        return jnp.concatenate([first, second, tail], axis=-1)

    def _zero_log_det(_):
        return zero

    return tfb.Inline(
        forward_fn=_forward,
        inverse_fn=_inverse,
        inverse_log_det_jacobian_fn=_zero_log_det,
        forward_log_det_jacobian_fn=_zero_log_det,
        forward_min_event_ndims=1,
        is_constant_jacobian=True,
        name=f"weak_curve_{ndims}d"
    )


def _basic_model_case():
    model = _build_basic_model()
    log_Z_true = bruteforce_evidence(model=model, grid_res=200)
    return model, log_Z_true


def _stiff_ridge_case():
    return build_ridge_model(), REFERENCE_LOG_Z


def _basic_prior_model():
    x = Prior(tfpd.Uniform(low=0, high=1), name='x').realise()
    return -jnp.sum(x ** 2)


def _build_basic_model():
    return Model(prior_model=_basic_prior_model)


def _basic2_model_case():
    n = 2
    log_Z_true = jnp.log(1.0 - 1.0 / (n + 1))

    def prior_model():
        x = Prior(tfpd.Uniform(low=0, high=1), name='x').realise()
        return jnp.log(1.0 - x ** n)

    model = Model(prior_model=prior_model)
    return model, log_Z_true


def _basic3_model_case():
    def prior_model():
        x = Prior(tfpd.Uniform(low=0, high=2), name='x').realise()
        y = Prior(tfpd.Normal(loc=2, scale=x), name='y').realise()
        z = x + y
        return -z ** 2

    model = Model(prior_model=prior_model)
    log_Z_true = bruteforce_evidence(model=model, grid_res=500)
    return model, log_Z_true


def _plateau_model_case():
    def prior_model():
        Prior(tfpd.Uniform(low=0, high=1), name='x').realise()
        return 0.0

    model = Model(prior_model=prior_model)
    log_Z_true = jnp.asarray(0.0)
    return model, log_Z_true


def _jones_scalar_model_case(periodic: bool = True):
    """Infer dispersive, clock, periodic phase, and noise gain terms."""
    dtype = jnp.float64
    num_channels = 20
    frequencies_mhz = jnp.linspace(
        700.0,
        702.6,
        num_channels,
        dtype=dtype,
    )
    tec_conversion = jnp.asarray(-8.4479745, dtype=dtype)
    clock_conversion = jnp.asarray(2.0e-3 * jnp.pi, dtype=dtype)
    true_dtec_mtecu = jnp.asarray(90.0, dtype=dtype)
    true_clock_ns = jnp.asarray(0.5, dtype=dtype)
    true_constant = jnp.asarray(jnp.pi - 0.03, dtype=dtype)
    true_uncertainty = jnp.asarray(0.1, dtype=dtype)
    phase = (
        true_dtec_mtecu * tec_conversion / frequencies_mhz
        + true_clock_ns * clock_conversion * frequencies_mhz
        + true_constant
    )
    # [2 N] observed real components followed by imaginary components.
    gain_mean = jnp.concatenate([jnp.cos(phase), jnp.sin(phase)])
    key = jax.random.PRNGKey(275)
    gains = gain_mean + true_uncertainty * jax.random.normal(
        key,
        shape=(2 * num_channels,),
        dtype=dtype,
    )

    def prior_model():
        dtec_mtecu = Prior(
            tfpd.Uniform(
                low=jnp.asarray(-300.0, dtype=dtype),
                high=jnp.asarray(300.0, dtype=dtype),
            ),
            name='dtec_mtecu',
        ).realise()
        clock_ns = Prior(
            tfpd.Uniform(
                low=jnp.asarray(-2.0, dtype=dtype),
                high=jnp.asarray(2.0, dtype=dtype),
            ),
            name='clock_ns',
        ).realise()
        constant = Prior(
            tfpd.Uniform(
                low=jnp.asarray(-jnp.pi, dtype=dtype),
                high=jnp.asarray(jnp.pi, dtype=dtype),
            ),
            name='constant',
        ).realise(periodic=periodic)
        uncertainty = Prior(
            tfpd.HalfNormal(
                scale=jnp.asarray(0.25, dtype=dtype),
            ),
            name='uncertainty',
        ).realise()

        # DTEC is in mTECU and clock in ns. Frequencies are MHz, hence the
        # 1e-3 factor in the non-dispersive 2 pi nu clock conversion.
        model_phase = (
            dtec_mtecu * tec_conversion / frequencies_mhz
            + clock_ns * clock_conversion * frequencies_mhz
            + constant
        )
        # [2 N] predicted real components followed by imaginary components.
        mean = jnp.concatenate([
            jnp.cos(model_phase),
            jnp.sin(model_phase),
        ])
        return jnp.sum(tfpd.Normal(mean, uncertainty).log_prob(gains))

    # Independent nested quadrature integrates the periodic constant and
    # uncertainty before tensor quadrature over DTEC and clock. See
    # benchmarks/issue_275/jones_reference.py for the convergence evidence.
    log_Z_true = jnp.asarray(34.803948945405, dtype=dtype)
    return Model(prior_model=prior_model), log_Z_true


def _basic_mvn_model_case():
    ndims = 8
    prior_mu = 6 * jnp.ones(ndims)
    prior_cov = np.eye(ndims)
    prior_cov[prior_cov == 0] = 0.99

    data_mu = jnp.zeros(ndims)
    data_cov = jnp.eye(ndims)
    log_Z_true = _log_normal(data_mu, prior_mu, prior_cov + data_cov)

    def prior_model():
        x = Prior(
            tfpd.MultivariateNormalTriL(loc=prior_mu, scale_tril=jnp.linalg.cholesky(prior_cov)),
            name='x'
        ).realise()
        return tfpd.MultivariateNormalTriL(loc=data_mu, scale_tril=jnp.linalg.cholesky(data_cov)).log_prob(x)

    model = Model(prior_model=prior_model)
    return model, log_Z_true


def _spike_slab_model_case():
    model = _build_spike_slab_model()
    ndims = 8
    prior_mean = jnp.zeros(ndims)
    prior_cov = jnp.diag(4.0 * jnp.ones(ndims))

    component_means = jnp.stack([
        jnp.concatenate([3.5 * jnp.ones(4), jnp.zeros(4)]),
        jnp.concatenate([-3.0 * jnp.ones(4), 1.5 * jnp.ones(4)])
    ], axis=0)
    component_covs = jnp.stack([
        jnp.diag(jnp.concatenate([0.05 * jnp.ones(4), 0.4 * jnp.ones(4)])),
        jnp.diag(jnp.concatenate([0.6 * jnp.ones(4), 0.08 * jnp.ones(4)]))
    ], axis=0)
    weights = jnp.asarray([0.25, 0.75])

    log_Z_true = _gaussian_mixture_evidence(
        prior_mean=prior_mean,
        prior_cov=prior_cov,
        component_means=component_means,
        component_covs=component_covs,
        weights=weights
    )
    return model, log_Z_true


def _build_spike_slab_model():
    ndims = 8
    prior_mean = jnp.zeros(ndims)
    prior_cov = jnp.diag(4.0 * jnp.ones(ndims))

    component_means = jnp.stack([
        jnp.concatenate([3.5 * jnp.ones(4), jnp.zeros(4)]),
        jnp.concatenate([-3.0 * jnp.ones(4), 1.5 * jnp.ones(4)])
    ], axis=0)
    component_covs = jnp.stack([
        jnp.diag(jnp.concatenate([0.05 * jnp.ones(4), 0.4 * jnp.ones(4)])),
        jnp.diag(jnp.concatenate([0.6 * jnp.ones(4), 0.08 * jnp.ones(4)]))
    ], axis=0)
    weights = jnp.asarray([0.25, 0.75])

    def prior_model():
        x = Prior(
            tfpd.MultivariateNormalTriL(loc=prior_mean, scale_tril=jnp.linalg.cholesky(prior_cov)),
            name='x'
        ).realise()
        mixture = tfpd.MixtureSameFamily(
            mixture_distribution=tfpd.Categorical(probs=weights),
            components_distribution=tfpd.MultivariateNormalTriL(
                loc=component_means,
                scale_tril=jnp.linalg.cholesky(component_covs)
            )
        )
        return mixture.log_prob(x)

    return Model(prior_model=prior_model)


def _spike_slab10_model_case():
    ndims = 10
    prior_mean = jnp.zeros(ndims)
    prior_cov = jnp.diag(9.0 * jnp.ones(ndims))

    component_means = jnp.stack([
        jnp.concatenate([4.0 * jnp.ones(3), jnp.zeros(7)]),
        jnp.concatenate([-3.5 * jnp.ones(3), 2.0 * jnp.ones(3), jnp.zeros(4)])
    ], axis=0)
    component_covs = jnp.stack([
        jnp.diag(jnp.concatenate([0.03 * jnp.ones(3), 0.7 * jnp.ones(7)])),
        jnp.diag(jnp.concatenate([0.5 * jnp.ones(3), 0.06 * jnp.ones(3), 0.9 * jnp.ones(4)]))
    ], axis=0)
    weights = jnp.asarray([0.4, 0.6])

    log_Z_true = _gaussian_mixture_evidence(
        prior_mean=prior_mean,
        prior_cov=prior_cov,
        component_means=component_means,
        component_covs=component_covs,
        weights=weights
    )

    def prior_model():
        x = Prior(
            tfpd.MultivariateNormalTriL(loc=prior_mean, scale_tril=jnp.linalg.cholesky(prior_cov)),
            name='x'
        ).realise()
        mixture = tfpd.MixtureSameFamily(
            mixture_distribution=tfpd.Categorical(probs=weights),
            components_distribution=tfpd.MultivariateNormalTriL(
                loc=component_means,
                scale_tril=jnp.linalg.cholesky(component_covs)
            )
        )
        return mixture.log_prob(x)

    model = Model(prior_model=prior_model)
    return model, log_Z_true


def _weak_curved_mvn8_model_case():
    ndims = 8
    beta = 0.18
    prior_mean = jnp.zeros(ndims)
    prior_cov_diag = jnp.asarray([2.5, 1.7, 2.0, 1.5, 1.8, 1.6, 1.4, 1.9])
    prior_cov = jnp.diag(prior_cov_diag)
    likelihood_mean = jnp.asarray([2.0, -1.0, 0.8, -0.4, 0.2, -0.3, 1.2, -0.7])
    likelihood_cov = jnp.diag(jnp.asarray([0.25, 0.45, 0.3, 0.35, 0.5, 0.4, 0.28, 0.32]))

    log_Z_true = _log_normal(likelihood_mean, prior_mean, prior_cov + likelihood_cov)
    curve = _weak_curving_bijector(ndims=ndims, beta=beta, sigma0=jnp.sqrt(prior_cov_diag[0]))

    def prior_model():
        x = Prior(
            tfpd.TransformedDistribution(
                distribution=tfpd.MultivariateNormalTriL(
                    loc=prior_mean,
                    scale_tril=jnp.linalg.cholesky(prior_cov)
                ),
                bijector=curve
            ),
            name='x'
        ).realise()
        z = curve.inverse(x)
        return tfpd.MultivariateNormalTriL(
            loc=likelihood_mean,
            scale_tril=jnp.linalg.cholesky(likelihood_cov)
        ).log_prob(z)

    model = Model(prior_model=prior_model)
    return model, log_Z_true


def _weak_curved_spike_slab8_model_case():
    model = _build_weak_curved_spike_slab8_model()
    ndims = 8
    prior_mean = jnp.zeros(ndims)
    prior_cov_diag = jnp.asarray([4.5, 3.2, 2.8, 2.6, 2.5, 2.3, 2.1, 2.0])
    prior_cov = jnp.diag(prior_cov_diag)
    component_means = jnp.stack([
        jnp.asarray([2.6, -0.8, 1.2, 0.0, 0.4, -0.3, 0.9, -0.6]),
        jnp.asarray([-2.1, 1.0, -0.9, 0.6, -0.5, 0.7, -1.1, 0.4])
    ], axis=0)
    component_covs = jnp.stack([
        jnp.diag(jnp.asarray([0.18, 0.35, 0.26, 0.42, 0.38, 0.34, 0.29, 0.31])),
        jnp.diag(jnp.asarray([0.45, 0.16, 0.37, 0.3, 0.28, 0.24, 0.2, 0.33]))
    ], axis=0)
    weights = jnp.asarray([0.55, 0.45])

    log_Z_true = _gaussian_mixture_evidence(
        prior_mean=prior_mean,
        prior_cov=prior_cov,
        component_means=component_means,
        component_covs=component_covs,
        weights=weights
    )
    return model, log_Z_true


def _build_weak_curved_spike_slab8_model():
    ndims = 8
    beta = 0.14
    prior_mean = jnp.zeros(ndims)
    prior_cov_diag = jnp.asarray([4.5, 3.2, 2.8, 2.6, 2.5, 2.3, 2.1, 2.0])
    prior_cov = jnp.diag(prior_cov_diag)
    component_means = jnp.stack([
        jnp.asarray([2.6, -0.8, 1.2, 0.0, 0.4, -0.3, 0.9, -0.6]),
        jnp.asarray([-2.1, 1.0, -0.9, 0.6, -0.5, 0.7, -1.1, 0.4])
    ], axis=0)
    component_covs = jnp.stack([
        jnp.diag(jnp.asarray([0.18, 0.35, 0.26, 0.42, 0.38, 0.34, 0.29, 0.31])),
        jnp.diag(jnp.asarray([0.45, 0.16, 0.37, 0.3, 0.28, 0.24, 0.2, 0.33]))
    ], axis=0)
    weights = jnp.asarray([0.55, 0.45])
    curve = _weak_curving_bijector(ndims=ndims, beta=beta, sigma0=jnp.sqrt(prior_cov_diag[0]))

    def prior_model():
        x = Prior(
            tfpd.TransformedDistribution(
                distribution=tfpd.MultivariateNormalTriL(
                    loc=prior_mean,
                    scale_tril=jnp.linalg.cholesky(prior_cov)
                ),
                bijector=curve
            ),
            name='x'
        ).realise()
        z = curve.inverse(x)
        mixture = tfpd.MixtureSameFamily(
            mixture_distribution=tfpd.Categorical(probs=weights),
            components_distribution=tfpd.MultivariateNormalTriL(
                loc=component_means,
                scale_tril=jnp.linalg.cholesky(component_covs)
            )
        )
        return mixture.log_prob(z)

    return Model(prior_model=prior_model)


def _weak_curved_spike_slab10_model_case():
    ndims = 10
    beta = 0.12
    prior_mean = jnp.zeros(ndims)
    prior_cov_diag = jnp.asarray([5.0, 3.8, 3.2, 2.9, 2.7, 2.6, 2.4, 2.2, 2.0, 1.8])
    prior_cov = jnp.diag(prior_cov_diag)
    component_means = jnp.stack([
        jnp.asarray([2.8, -0.9, 1.0, 0.5, -0.2, 0.7, 0.4, -0.5, 0.8, -0.3]),
        jnp.asarray([-2.5, 1.2, -1.1, -0.4, 0.6, -0.8, -0.3, 0.9, -0.7, 0.5])
    ], axis=0)
    component_covs = jnp.stack([
        jnp.diag(jnp.asarray([0.14, 0.33, 0.22, 0.36, 0.31, 0.29, 0.35, 0.27, 0.25, 0.3])),
        jnp.diag(jnp.asarray([0.41, 0.12, 0.3, 0.28, 0.26, 0.2, 0.24, 0.18, 0.23, 0.34]))
    ], axis=0)
    weights = jnp.asarray([0.48, 0.52])

    log_Z_true = _gaussian_mixture_evidence(
        prior_mean=prior_mean,
        prior_cov=prior_cov,
        component_means=component_means,
        component_covs=component_covs,
        weights=weights
    )
    curve = _weak_curving_bijector(ndims=ndims, beta=beta, sigma0=jnp.sqrt(prior_cov_diag[0]))

    def prior_model():
        x = Prior(
            tfpd.TransformedDistribution(
                distribution=tfpd.MultivariateNormalTriL(
                    loc=prior_mean,
                    scale_tril=jnp.linalg.cholesky(prior_cov)
                ),
                bijector=curve
            ),
            name='x'
        ).realise()
        z = curve.inverse(x)
        mixture = tfpd.MixtureSameFamily(
            mixture_distribution=tfpd.Categorical(probs=weights),
            components_distribution=tfpd.MultivariateNormalTriL(
                loc=component_means,
                scale_tril=jnp.linalg.cholesky(component_covs)
            )
        )
        return mixture.log_prob(z)

    model = Model(prior_model=prior_model)
    return model, log_Z_true


STANDARD_PROBLEM_CASES = [
    StandardProblemCase('basic', _basic_model_case),
    StandardProblemCase('basic2', _basic2_model_case),
    StandardProblemCase('basic3', _basic3_model_case),
    StandardProblemCase('plateau', _plateau_model_case),
    StandardProblemCase(
        'jones_scalar',
        _jones_scalar_model_case,
        run_seed=1001,
        # On the same tree 1,000 draws put the conditioned reference at
        # 2.0024 SD. Two larger ensembles agree at 1.918 and 1.926 SD.
        # Resolve the conditional moments before applying the two-SD gate.
        evidence_draws=4096,
    ),
    # This eight-dimensional Gaussian has prior correlation 0.99. Comparing
    # 5D and 10D slices on eight independent trees improved conditioned RMSE
    # from 0.200 to 0.129 nats, with classic RMSE also improving (#315).
    StandardProblemCase(
        'basic_mvn', _basic_mvn_model_case,
        sampler=UniDimSliceSampler(num_slices=80),
    ),
    StandardProblemCase('spike_slab', _spike_slab_model_case),
    StandardProblemCase('spike_slab10', _spike_slab10_model_case),
    StandardProblemCase('weak_curved_mvn8', _weak_curved_mvn8_model_case),
    StandardProblemCase('weak_curved_spike_slab8', _weak_curved_spike_slab8_model_case),
    StandardProblemCase('weak_curved_spike_slab10', _weak_curved_spike_slab10_model_case),
    # Two coordinate sweeps free the nuisance axes, while the dense reflected
    # trajectories still move along the curved ridge. Both budgets used the
    # reported 150 roots in the independent comparison in issue #315.
    StandardProblemCase(
        'stiff_curved_ridge18', _stiff_ridge_case,
        sampler=ReflectionSampler(num_cycles=36, coordinate_slices=True),
        roots=150, classic_sigma=2.0,
    ),
]

STANDARD_PROBLEM_CASES_BY_NAME = {
    case.name: case for case in STANDARD_PROBLEM_CASES
}

STANDARD_PROBLEM_MODEL_BUILDERS_BY_NAME = {
    'basic': _build_basic_model,
    'spike_slab': _build_spike_slab_model,
    'weak_curved_spike_slab8': _build_weak_curved_spike_slab8_model,
    'stiff_curved_ridge18': build_ridge_model,
}


class StandardProblemNode:
    def __init__(self, case_name: str):
        self.case_name = case_name
        try:
            self.model = STANDARD_PROBLEM_MODEL_BUILDERS_BY_NAME[case_name]()
        except KeyError as e:
            raise ValueError(f"No model-only builder configured for distributed case '{case_name}'.") from e

    def evaluate(self, u):
        return self.model.log_likelihood(u)


def make_standard_problem_node(case_name: str) -> StandardProblemNode:
    return StandardProblemNode(case_name=case_name)


@pytest.mark.requirement("REQ-125", "REQ-126", "REQ-230")
@pytest.mark.parametrize("collect_phantom_samples", [False, True])
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            case, id=case.name,
            marks=pytest.mark.requirement("REQ-127") if case.name == "stiff_curved_ridge18" else (),
        )
        for case in STANDARD_PROBLEM_CASES
    ],
)
def test_nested_sampling_run_results(case, collect_phantom_samples):
    """Release gate for v2 tolerances and expectation/MC agreement."""
    model, log_Z_true = case.build_case()
    ns = NestedSampler(
        model=model,
        collect_phantom_samples=collect_phantom_samples,
        sampler=case.sampler,
        root_allocation_degree=case.roots,
    )
    state = ns.run(jax.random.PRNGKey(case.run_seed))
    results = state.to_result().trim()

    assert not np.isnan(results.log_Z_mean)
    assert not np.isnan(results.log_Z_uncert)
    if collect_phantom_samples:
        assert results.log_L_phantom.shape[1] > 0
        # A constant likelihood can allocate only sentinel children. Direct
        # prior draws have no chain, even when they occur in a depth iteration.
        num_chains = int(state.num_samples) - int(state.root_out_degree)
        assert int(results.total_phantom_samples) == (
            num_chains * results.log_L_phantom.shape[1]
        )
    else:
        assert results.log_L_phantom.shape[1] == 0
        assert int(results.total_phantom_samples) == 0

    # The deterministic result is the expectation of the classic race model,
    # so validate it against a classic MC ensemble even when this run also
    # retained phantoms. Phantom conditioning is a distinct posterior update
    # and is checked separately against the known evidence below.
    classic_shrinkage = results.sample_evidence(
        num_samples=case.evidence_draws,
        phantom_conditioning=False,
        key=jax.random.PRNGKey(20260823),
    )
    classic_log_Z_mean = np.mean(
        np.asarray(classic_shrinkage.log_Z_samples)
    )
    np.testing.assert_allclose(
        classic_log_Z_mean,
        results.log_Z_mean,
        atol=results.log_Z_uncert,
        rtol=0,
    )

    if collect_phantom_samples:
        # Keep the established D-observation accuracy gate fixed when the
        # storage policy changes. Full-retention uncertainty can be narrower
        # without calibrated coverage (see benchmarks/issue_307/README.md).
        evidence = results.sample_evidence(
            num_samples=case.evidence_draws,
            phantom_conditioning=True,
            num_phantoms=min(model.U_ndims(), results.log_L_phantom.shape[1]),
            key=jax.random.PRNGKey(20260823),
        )
    else:
        evidence = classic_shrinkage
    log_Z_samples = np.asarray(evidence.log_Z_samples)
    log_Z_ensemble_mean = np.mean(log_Z_samples)
    log_Z_ensemble_std = np.std(log_Z_samples)

    # Historical cases retain their v2 tolerances. The stiff ridge also
    # requires the deterministic classic estimate to meet two sigma.
    estimates = (
        ("classic", results.log_Z_mean, results.log_Z_uncert, case.classic_sigma),
        ("phantom MC" if collect_phantom_samples else "classic MC",
         log_Z_ensemble_mean, log_Z_ensemble_std, 2.0),
    )
    # Report both estimators even when the first one misses. Each checks
    # its own quoted uncertainty against the same independently known truth.
    misses = [
        f"{name} {float(mean):.6g} +/- {float(sigma):.6g} ({limit:g}-sigma gate)"
        for name, mean, sigma, limit in estimates
        if not bool(np.less_equal(abs(mean - log_Z_true), limit * sigma))
    ]
    assert not misses, f"Reference log Z {float(log_Z_true):.6g}, " + ", ".join(misses)
