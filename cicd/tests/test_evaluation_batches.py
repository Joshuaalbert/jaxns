"""Fixed-key checks for separating scientific chains from physical model calls."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxns.constrained_sampler import ReflectionSampler, UniDimSliceSampler
from jaxns.core import NestedSampler
from jaxns.samples import SeedPoint
from jaxns.sampling.batching import (
    evaluate_request,
    sample_complete_chains,
    sample_request,
)
from jaxns.sampling.continuation import run_chains
from jaxns.sampling.covariance import DirectionContext
from jaxns.sampling.evaluation import evaluate_ready
from jaxns.sampling.protocol import ConstrainedSampleRequest, LikelihoodRequest


@pytest.mark.requirement("REQ-033", "REQ-064", "REQ-065", "REQ-106")
@pytest.mark.parametrize("size", [1, 2, 4, 7, 8])
def test_ready_batches_scatter_to_logical_ids_and_skip_empty_work(size):
    observed = []

    def model(u):
        jax.debug.callback(lambda x: observed.append(float(x)), u["x"])
        return u["x"] + u["y"][1]

    ready = jnp.array([False, True, True, False, False, True, False])
    x = jnp.arange(7) / 8
    points = {"x": x, "y": jnp.stack((x, -0.5 * x), axis=1)}
    run = jax.jit(lambda mask: evaluate_ready(model, points, mask, -jnp.ones_like(x), size))
    np.testing.assert_array_equal(run(ready), jnp.where(ready, 0.5 * x, -1))
    np.testing.assert_array_equal(run(jnp.zeros_like(ready)), -1)
    jax.effects_barrier()
    # One incomplete physical batch. The sentinel must never overwrite a real ID.
    assert sorted(observed) == sorted([0.125, 0.25, 0.625] + [0.5] * (-3 % min(7, size)))


@pytest.mark.requirement("REQ-033", "REQ-064", "REQ-106")
@pytest.mark.parametrize("size", [1, 2, 3])
def test_uncompiled_likelihood_request_accepts_host_buffers(size):
    from cicd.tests.test_core import TwoDimensionalModel

    # The coordinator serializes root points as host arrays. An eager client
    # has no enclosing jit to convert these before the gather.
    x = np.asarray([[0.1, 0.2], [0.3, 0.7], [0.9, 0.4]])
    result = evaluate_request(
        TwoDimensionalModel(), LikelihoodRequest(x), likelihood_batch_size=size,
    )
    np.testing.assert_allclose(result.log_likelihoods, -((x - [0.3, 0.7]) ** 2).sum(axis=1))


@pytest.mark.requirement("REQ-033", "REQ-064", "REQ-106")
def test_scalar_likelihood_keeps_conditional_branch_lazy():
    calls = []

    class Conditional:
        def log_likelihood(self, x, args=(), params=None):
            def slow(u):
                jax.debug.callback(lambda a: calls.append(float(a)), u)
                return -u

            return jax.lax.cond(x > 0.5, slow, lambda u: u, x)

    @jax.jit
    def scalar(points):
        return evaluate_request(
            Conditional(), LikelihoodRequest(points), likelihood_batch_size=1,
        ).log_likelihoods

    np.testing.assert_array_equal(scalar(jnp.array([0.25, 0.75, 0.125])), [0.25, -0.75, 0.125])
    np.testing.assert_array_equal(scalar(jnp.array([0.25])), [0.25])
    jax.effects_barrier()
    assert calls == [0.75]


@pytest.mark.requirement("REQ-064", "REQ-107")
@pytest.mark.parametrize("size", [0, -1, True, 2.5])
def test_evaluation_batch_size_validation(size):
    for sampler in (UniDimSliceSampler(1), ReflectionSampler()):
        with pytest.raises(ValueError, match="likelihood_batch_size"):
            NestedSampler(model=Ellipse(), sampler=sampler, likelihood_batch_size=size)


class Ellipse:
    def log_likelihood(self, u, args=(), params=None):
        return -120 * (u["x"] - args[0]) ** 2 - (u["y"][0] - 0.45) ** 2


@pytest.mark.requirement(
    "REQ-064", "REQ-065", "REQ-074", "REQ-102", "REQ-104", "REQ-105", "REQ-106",
    "REQ-107", "REQ-108", "REQ-109", "REQ-165", "REQ-262",
)
@pytest.mark.parametrize("sampler,context", [
    (UniDimSliceSampler(1), None),
    (UniDimSliceSampler(32, 3), DirectionContext(
        crossfit_cholesky=jnp.stack([jnp.eye(2), jnp.diag(jnp.array([0.1, 0.7]))]),
        fit_key=jax.random.PRNGKey(44),
    )),
    (UniDimSliceSampler(4, 2, _periodic=(False, True)), None),
    (UniDimSliceSampler(4, 2, use_exact_hessian=True), DirectionContext(peak=jnp.array(0.0))),
    (ReflectionSampler(4, 2, 3, num_phantom_samples=3, adapt_velocity=True), None),
    (ReflectionSampler(4, 1, 3, step_size=0.3, num_phantom_samples=2,
                       _periodic=(False, True), coordinate_slices=False, adapt_step_size=False), None),
])
def test_packed_chains_match_reference_with_interleaved_padding(sampler, context):
    width = 13
    model = Ellipse()
    seeds = {"x": jnp.full(width, 0.5), "y": jnp.full((width, 1), 0.45)}
    tuning = sampler.initialise_reflection(2)
    if tuning is not None:
        context = DirectionContext(reflection=dataclasses.replace(
            tuning.settings, velocity_scale=jnp.array([0.7, 1.3]),
        ))
    valid = jnp.array([True, False, True, False, True, True, True] + [True] * 6)
    request = ConstrainedSampleRequest(
        keys=jax.random.split(jax.random.key(328), width),
        valid=valid,
        from_root=jnp.zeros(width, bool),
        seed_points=SeedPoint(seeds, jnp.zeros(width)),
        seed_ids=jnp.arange(width),
        log_L_constraints=-jnp.geomspace(0.001, 0.25, width),
        directions=context,
    )

    @jax.jit
    def compare(r, centre):
        expected = sample_complete_chains(sampler, r, model=model, args=(centre,))
        actual = run_chains(sampler, r, model=model, args=(centre,), likelihood_batch_size=3)
        return expected, actual

    expected, actual = compare(request, jnp.array(0.5))
    for reference, result in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
        np.testing.assert_allclose(result[valid], reference[valid], rtol=1e-11, atol=1e-12)
    np.testing.assert_array_equal(actual.num_likelihood_evaluations[~valid], 0)
    assert not actual.phantom_samples.valid_mask[~valid].any()
    assert (actual.log_likelihoods[valid] > request.log_L_constraints[valid]).all()


@pytest.mark.requirement("REQ-033", "REQ-065", "REQ-106", "REQ-108", "REQ-159", "REQ-165")
@pytest.mark.parametrize("sampler", [
    UniDimSliceSampler(4),
    ReflectionSampler(3, num_bounces=2),
])
def test_scalar_packing_executes_exact_logical_work_including_mixed_roots(sampler):
    calls = []

    class Observed:
        def sample_U(self, key, args=(), params=None):
            return jax.random.uniform(key, (2,))

        def log_likelihood(self, u, args=(), params=None):
            def left(x):
                jax.debug.callback(lambda _: calls.append("left"), x[0])
                return -jnp.sum((x - 0.5) ** 2)

            def right(x):
                jax.debug.callback(lambda _: calls.append("right"), x[0])
                return -jnp.sum((x - 0.5) ** 2)

            # A vmap over either root or chain likelihoods runs both callbacks.
            return jax.lax.cond(u[0] < 0.5, left, right, u)

    request = ConstrainedSampleRequest(
        keys=jax.random.split(jax.random.PRNGKey(43), 5),
        valid=jnp.array([True, False, True, True, False]),
        from_root=jnp.array([True, False, False, False, True]),
        seed_points=SeedPoint(jnp.full((5, 2), 0.5), jnp.zeros(5)),
        log_L_constraints=jnp.array([-jnp.inf, 0.0, -0.005, -0.04, 0.0]),
    )
    result = jax.jit(lambda r: sample_request(sampler, r, model=Observed(), likelihood_batch_size=1))(request)
    jax.block_until_ready(result)
    jax.effects_barrier()
    counts = np.asarray(result.num_likelihood_evaluations)
    assert counts.tolist()[0:2] == [1, 0] and counts[-1] == 0
    assert counts.sum() == len(calls)


@pytest.mark.requirement("REQ-066", "REQ-096", "REQ-106", "REQ-122", "REQ-148")
@pytest.mark.parametrize("target", [
    "uniform", "evidence_improving", "posterior_improving",
    {"uniform": 0.2, "evidence_improving": 0.8},
])
def test_allocation_defaults_are_independent_of_execution_settings(target):
    from cicd.tests.test_core import TwoDimensionalModel
    from jaxns.distributed_core import DistributedNestedSampler

    model = TwoDimensionalModel()
    options = {"model": model, "root_allocation_degree": 60, "allocation_target": target}
    for runner in (
        NestedSampler(**options, likelihood_batch_size=1),
        NestedSampler(**options, likelihood_batch_size=32),
        DistributedNestedSampler(**options, coordinator_port=5555),
    ):
        config = runner._resolve_config(model, (), None)
        assert config.delta_K == 60
    assert NestedSampler(**options, delta_K=7)._resolve_config(model, (), None).delta_K == 7
    with pytest.raises(TypeError, match="replacement_width"):
        NestedSampler(**options, replacement_width=3)
    with pytest.raises(TypeError, match="likelihood_batch_size"):
        DistributedNestedSampler(**options, coordinator_port=5555, likelihood_batch_size=1)


@pytest.mark.requirement("REQ-063", "REQ-064", "REQ-065", "REQ-106", "REQ-107", "REQ-108")
@pytest.mark.parametrize("sampler", [
    UniDimSliceSampler(5),
    ReflectionSampler(4, num_bounces=3, adapt_velocity=True),
])
def test_local_likelihood_width_preserves_planning_and_order(sampler):
    from cicd.tests.test_core import TwoDimensionalModel

    def run(size):
        runner = NestedSampler(
            model=TwoDimensionalModel(), sampler=sampler,
            root_allocation_degree=17, max_samples=67,
            likelihood_batch_size=size, collect_phantom_samples=True,
        )
        return runner.run(jax.random.PRNGKey(329))

    scalar, packed = run(1), run(5)
    assert int(scalar.num_samples) == 67
    for a, b in zip(jax.tree.leaves(scalar.samples), jax.tree.leaves(packed.samples), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-12)


@pytest.mark.requirement("REQ-106", "REQ-108", "REQ-159")
def test_float32_ridge_matches_isolated_direction_and_chord():
    """A float32 batched norm must not move a float32 endpoint off a narrow ridge."""
    from cicd.tests.stiff_ridge import build_ridge_model

    model = build_ridge_model()
    sampler = UniDimSliceSampler(12, 11, whiten=False)
    keys = jax.random.split(jax.random.PRNGKey(42), 16)
    seeds = jax.vmap(model.sample_U)(keys)
    values = jax.vmap(model.log_likelihood)(seeds)
    request = ConstrainedSampleRequest(
        keys, jnp.ones(16, bool), jnp.zeros(16, bool), values - 0.1,
        SeedPoint(seeds, values),
    )

    @jax.jit
    def run(r):
        return sample_request(sampler, r, model=model, likelihood_batch_size=1)

    batch = run(request)
    for i in range(16):
        isolated = run(jax.tree.map(lambda v, i=i: v[i:i + 1], request))
        np.testing.assert_array_equal(
            batch.num_likelihood_evaluations[i], isolated.num_likelihood_evaluations[0],
        )
        for points, point in zip(
            jax.tree.leaves(batch.U_samples), jax.tree.leaves(isolated.U_samples), strict=True,
        ):
            np.testing.assert_allclose(points[i], point[0], atol=1e-7, rtol=0)


@pytest.mark.requirement("REQ-101", "REQ-106", "REQ-108")
def test_float32_isotropic_direction_rounds_after_normalization():
    """Use the same per-leaf random bits and an independent double precision reference."""
    from scipy.special import erfinv

    from jaxns.pytree import TreeField
    from jaxns.sampling.slice import _sample_direction

    template = TreeField((jnp.zeros(1, jnp.float32), jnp.zeros(3, jnp.float32)))
    keys = jax.random.split(jax.random.PRNGKey(330), 32)
    directions = jax.jit(jax.vmap(lambda k: _sample_direction(k, template)))(keys)
    actual = np.concatenate(directions.tree, axis=1)
    assert actual.dtype == np.float32

    # Check the individual uniforms, including the split between scalar and
    # vector leaves. A float32 normal promoted just for the norm loses bits here.
    low = np.nextafter(np.float32(-1), np.float32(0))
    per_leaf = jax.vmap(lambda k: jax.random.split(k, 2))(keys)
    uniforms = []
    for i, leaf in enumerate(template.tree):
        def draw(k, leaf=leaf):
            return jax.random.uniform(k, leaf.shape, dtype=leaf.dtype, minval=low, maxval=1)

        uniforms.append(jax.vmap(draw)(per_leaf[:, i]))
    gaussian = erfinv(np.concatenate(uniforms, axis=1).astype(np.float64))
    expected = gaussian / np.linalg.norm(gaussian, axis=1, keepdims=True)
    np.testing.assert_array_equal(actual, expected.astype(np.float32))


@pytest.mark.requirement("REQ-064", "REQ-108", "REQ-110", "REQ-203")
@pytest.mark.parametrize("size", [3, 8])
def test_phantom_storage_preserves_compiled_likelihood_reductions(size):
    """Compile with distinct histories so XLA cannot share the model call."""
    from cicd.tests.test_core import TwoDimensionalModel

    model = TwoDimensionalModel()
    request = ConstrainedSampleRequest(
        keys=jax.random.split(jax.random.PRNGKey(42), 8),
        valid=jnp.ones(8, bool),
        from_root=jnp.zeros(8, bool),
        seed_points=SeedPoint(jnp.full((8, 2), 0.5), jnp.full(8, -0.08)),
        log_L_constraints=jnp.full(8, -0.31),
        directions=DirectionContext(cholesky=jnp.eye(2)),
    )

    @jax.jit
    def run(sampler, work):
        return sample_request(sampler, work, model=model, likelihood_batch_size=size)

    classic = run(UniDimSliceSampler(10), request)
    retained = run(UniDimSliceSampler(10, num_phantom_samples=9), request)
    np.testing.assert_array_equal(classic.U_samples, retained.U_samples)
    np.testing.assert_array_equal(classic.log_likelihoods, retained.log_likelihoods)
    np.testing.assert_array_equal(
        classic.num_likelihood_evaluations, retained.num_likelihood_evaluations,
    )
