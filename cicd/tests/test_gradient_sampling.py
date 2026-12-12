"""Stationarity, frozen proposal geometry, and public sampler configuration."""

import dataclasses
import pickle

import jax
import numpy as np
import pytest
from jax import numpy as jnp
from jax import random

from cicd.tests.core_fixtures import make_state
from jaxns.algorithm.allocation import build_allocation_plan, resolve_allocation
from jaxns.algorithm.depth import _start_schedule_round
from jaxns.constrained_sampler import ReflectionSampler, UniDimSliceSampler
from jaxns.depth_condition import DepthCondition
from jaxns.pytree import TreeField
from jaxns.samples import SeedPoint
from jaxns.sampling.covariance import (
    DirectionContext,
    empty_covariance,
    population_direction,
    refresh_covariance,
)
from jaxns.sampling.gradient import (
    hessian_geometry,
    log_direction_density,
    midpoint_trajectory,
)
from jaxns.sampling.protocol import ConstrainedSampleRequest


@pytest.mark.requirement("REQ-074", "REQ-105")
def test_reflection_retraces_faces_seams_and_zero_gradients():
    x = jnp.array([0.91, 0.08, 0.31])
    v = jnp.array([1.51, -2.72, 0.6])
    step = jnp.array(0.79)
    modes = (False, True, False)
    for grad in (
        lambda u: jnp.zeros_like(u),
        lambda u: jnp.array([u[0], jnp.cos(2 * jnp.pi * u[1]), -0.2]),
        lambda u: jnp.full_like(u, jnp.nan),
    ):
        y, w = midpoint_trajectory(x, v, step, 7, grad, modes)
        recovered, backwards = midpoint_trajectory(y, -w, step, 7, grad, modes)
        np.testing.assert_allclose(recovered, x, atol=1e-10)
        np.testing.assert_allclose(backwards, -v, atol=1e-10)
        np.testing.assert_allclose(np.linalg.norm(w), np.linalg.norm(v), rtol=1e-12)


@pytest.mark.requirement("REQ-104")
def test_hessian_angular_density_matches_dense_precision_and_flat_fallback():
    hessian = jnp.array([[-120.0, -41.0], [-41.0, 50.0]])
    v = jnp.array([0.6, 0.8])
    geometry = hessian_geometry(hessian, 2.0)
    eig, axes = np.linalg.eigh(-np.asarray(hessian) / 2)
    precision = (axes * np.maximum(eig, 12.0)) @ axes.T
    expected = 0.5 * np.linalg.slogdet(precision)[1] - np.log(v @ precision @ v)
    np.testing.assert_allclose(log_direction_density(v, geometry), expected, atol=1e-12)
    flat = hessian_geometry(jnp.full_like(hessian, jnp.nan), 2.0)
    np.testing.assert_allclose(log_direction_density(v, flat), 0.0, atol=1e-12)


@pytest.mark.requirement("REQ-104", "REQ-105", "REQ-160", "REQ-192")
@pytest.mark.parametrize(
    "sampler",
    [
        UniDimSliceSampler(4, num_phantom_samples=3, use_exact_hessian=True),
        ReflectionSampler(num_cycles=4, num_bounces=4, step_size=0.04, num_phantom_samples=3),
    ],
)
def test_gradient_classics_and_phantoms_preserve_curved_uniform_band(sampler):
    class Band:
        def log_likelihood(self, u, args=(), params=None):
            residual = u[0] - (0.5 + 0.24 * jnp.sin(2 * jnp.pi * u[1]))
            return -((residual / 0.09) ** 2)

    model = Band()
    key1, key2, key3 = random.split(random.PRNGKey(315), 3)
    count = 4096
    ridge = random.uniform(key1, (count,))
    residual = random.uniform(key2, (count,), minval=-1.0, maxval=1.0)
    seeds = jnp.stack([0.5 + 0.24 * jnp.sin(2 * jnp.pi * ridge) + 0.09 * residual, ridge], axis=1)
    request = ConstrainedSampleRequest(
        keys=random.split(key3, count),
        log_L_constraints=-jnp.ones(count),
        valid=jnp.ones(count, dtype=bool),
        from_root=jnp.zeros(count, dtype=bool),
        seed_points=SeedPoint(U0=seeds, log_L0=jax.vmap(model.log_likelihood)(seeds)),
        directions=DirectionContext(peak=jnp.array(-0.001)),
    )
    sampled = jax.jit(lambda r: sampler.get_samples(r, model=model))(request)
    for points in [sampled.U_samples, *jnp.moveaxis(sampled.phantom_samples.U_samples, 1, 0)]:
        residual = (points[:, 0] - 0.5 - 0.24 * jnp.sin(2 * jnp.pi * points[:, 1])) / 0.09
        assert np.all(np.abs(residual) < 1.0)
        assert np.all((points >= 0.0) & (points <= 1.0))
        # Under the area-uniform band, ridge and signed residual ranks are
        # independent uniforms. Check both marginal CDFs and their coupling.
        for ranks in (points[:, 1], 0.5 + 0.5 * residual):
            assert np.max(np.abs(np.sort(ranks) - (np.arange(count) + 0.5) / count)) < 0.035
        assert abs(np.corrcoef(points[:, 1], residual)[0, 1]) < 0.07


@pytest.mark.requirement("REQ-104", "REQ-105", "REQ-165")
@pytest.mark.parametrize(
    "sampler",
    [
        ReflectionSampler(num_cycles=2, slices_per_cycle=1, num_bounces=3),
        UniDimSliceSampler(3, use_exact_hessian=True),
    ],
)
def test_gradient_modes_count_model_calls_and_preserve_cube_dtype(sampler):
    observations = []

    class Constant:
        def log_likelihood(self, u, args=(), params=None):
            jax.debug.callback(lambda _: observations.append(1), u["x"])
            return jnp.zeros((), jnp.float64) + 0.0 * u["x"].sum()

    seed = SeedPoint(U0={"x": jnp.full((2,), 0.5, jnp.float32)}, log_L0=jnp.array(0.0))
    restored = pickle.loads(pickle.dumps(sampler))
    point, _, calls, phantom = jax.jit(
        lambda key: restored.get_sample(
            key,
            jnp.array(-1.0),
            seed,
            model=Constant(),
        )
    )(random.PRNGKey(220))
    jax.block_until_ready(point)
    jax.effects_barrier()
    assert int(calls) == len(observations)
    assert point["x"].dtype == seed.U0["x"].dtype
    assert phantom.log_L.shape == (0,)


@pytest.mark.requirement("REQ-102")
def test_whitening_uses_strict_classics_and_freezes_until_efold():
    state = make_state(
        log_likelihoods=(0.0, 1.0, 2.0, 3.0, 4.0),
        out_degree=(0, 0, 1, 0, 0),
        root_out_degree=4,
        log_L_constraints=(-np.inf, -np.inf, -np.inf, -np.inf, 2.0),
        max_samples=8,
    )
    points = jnp.asarray(
        [
            [0.2, 0.4],
            [0.4, 0.45],
            [0.3, 0.7],
            [0.8, 0.25],
            [0.6, 0.3],
            [0.99, 0.99],
            [0.99, 0.99],
            [0.99, 0.99],
        ]
    )
    samples = dataclasses.replace(state.samples, U_samples=points)

    def refresh(previous, contour, log_x):
        return refresh_covariance(
            previous,
            random.PRNGKey(1),
            samples,
            state.num_samples,
            jnp.asarray(contour),
            jnp.asarray(log_x),
            1.0,
            0.01,
        )

    first = refresh(empty_covariance(2, 32), 1.0, -2.0)
    expected = np.cov(np.asarray(points[2:4]).T)
    expected += 0.01 * np.trace(expected) / 2 * np.eye(2)
    np.testing.assert_allclose(first.context.cholesky @ first.context.cholesky.T, expected)
    np.testing.assert_allclose(first.mean, np.mean(points[2:4], axis=0))
    assert int(first.num_points) == 2
    np.testing.assert_array_equal(
        np.sort(first.context.donor_ids[first.context.donor_ids >= 0]), [2, 3]
    )
    assert int(refresh(first, 2.0, -2.99).num_updates) == 1
    assert int(refresh(first, 2.0, -3.0).num_updates) == 2


@pytest.mark.requirement("REQ-103")
def test_differential_chords_use_two_distinct_eligible_other_points():
    context = DirectionContext(
        cholesky=jnp.eye(2),
        donors=jnp.asarray([[0.2, 0.1], [0.2, 0.7], [0.4, 0.4], [0.6, 0.4], [0.9, 0.9]]),
        donor_ids=jnp.arange(5),
        donor_birth=jnp.asarray([-1.0, 1.0, -1.0, -1.0, 1.5]),
        donor_log_l=jnp.asarray([2.0, 3.0, 1.0, 3.0, 2.0]),
    )
    # Excluding seed 3, the tie at 1, and row 4 born above 1 leaves donors 0,1.
    direction = jax.vmap(
        lambda key: (
            population_direction(
                key,
                TreeField(jnp.ones(2)),
                context,
                3,
                1.0,
                1.0,
            ).tree
        )
    )(random.split(random.PRNGKey(120), 100))
    np.testing.assert_allclose(np.abs(direction), np.tile([0.0, 1.0], (100, 1)))


@pytest.mark.requirement("REQ-094")
def test_mixed_allocation_blends_unrounded_gaps_and_keeps_uniform_tail():
    state = make_state(
        log_likelihoods=(0.0, 1.0, 2.0, 3.0),
        out_degree=(0, 0, 0, 0),
        root_out_degree=4,
        max_samples=8,
    )
    strategies = ("uniform", "evidence_improving", "posterior_improving")
    for s in strategies:
        assert resolve_allocation({s: 9.0}) == s
    choice = dict(zip(strategies, (1.0, 2.0, 3.0)))
    resolved = resolve_allocation(choice)
    plan = build_allocation_plan(state, choice, 2, 5)
    e = build_allocation_plan(state, strategies[1], 2, 5)
    p = build_allocation_plan(state, strategies[2], 2, 5)
    uniform_gap = np.maximum(14 - plan.current_K, 0)
    expected = np.ceil((uniform_gap + 5 * (2 * e.unit_peak_utility + 3 * p.unit_peak_utility)) / 6)
    np.testing.assert_array_equal(plan.allocation_gap(), np.where(plan.valid, expected, 0))
    schedule = _start_schedule_round(
        state,
        DepthCondition(),
        replacement_width=1,
        allocation_target=resolved,
        root_degree=4,
        delta_K=5,
    ).scheduler_data
    assert int(schedule.tail_K) == 1
    assert resolve_allocation({k: w * 7 for k, w in choice.items()}) == resolved


@pytest.mark.requirement("REQ-094")
@pytest.mark.parametrize(
    "weights",
    [
        {},
        {"uniform": 0.0},
        {"other": 1.0},
        {"uniform": -0.2},
        {"uniform": np.nan},
        {"evidence_improving": np.inf},
    ],
)
def test_invalid_weighted_allocations_fail_before_dispatch(weights):
    with pytest.raises(ValueError):
        resolve_allocation(weights)


@pytest.mark.requirement("REQ-104")
def test_observed_peak_is_frozen_in_the_dispatched_hessian_request():
    from unittest.mock import patch

    from jaxns.algorithm.depth import CoreWorkBatch, _sample_work_batch

    state = make_state(root_out_degree=3, log_likelihoods=(4.0, 5.0, 8.0), out_degree=(0, 0, 0))
    work = CoreWorkBatch(
        valid=jnp.array([True]),
        parent_idx=jnp.array([0]),
        log_L_constraint=jnp.array([4.0]),
        seed_idx=jnp.array([1]),
    )

    def inspect(_, request, **kwargs):
        return request.directions

    sampler = UniDimSliceSampler(2, use_exact_hessian=True)
    with patch("jaxns.algorithm.depth.sample_request", inspect):
        context = _sample_work_batch(random.PRNGKey(1), state, sampler, work)
    assert float(context.peak) == 8.0
    assert float(state.samples.log_likelihoods[work.seed_idx[0]]) == 5.0


@pytest.mark.requirement("REQ-019", "REQ-020")
def test_legacy_state_loads_without_reactivating_fitted_directions():
    state = make_state(root_out_degree=2, log_likelihoods=(1.0, 2.0), out_degree=(0, 0))
    children, aux = type(state).flatten(state)
    fields = dict(children[0], sampler_data=None)
    del fields["covariance_data"]
    restored = type(state).unflatten(aux, [fields])
    np.testing.assert_array_equal(restored.samples.log_likelihoods, state.samples.log_likelihoods)
    assert restored.covariance_data is None
