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
    refresh_covariance,
)
from jaxns.sampling.gradient import (
    hessian_geometry,
    log_direction_density,
    midpoint_trajectory,
)
from jaxns.sampling.protocol import ConstrainedSampleRequest
from jaxns.sampling.reflection import finish_reflection
from jaxns.sampling.slice import _new_proposal


@pytest.mark.requirement("REQ-074", "REQ-105", "REQ-262")
@pytest.mark.parametrize("scale", [None, jnp.array([0.35, 1.5, 0.9])])
def test_reflection_retraces_faces_seams_and_zero_gradients(scale):
    x = jnp.array([0.91, 0.08, 0.31])
    v = jnp.array([1.51, -2.72, 0.6])
    step = jnp.array(0.79)
    modes = (False, True, False)
    for grad in (
        lambda u: jnp.zeros_like(u),
        lambda u: jnp.array([u[0], jnp.cos(2 * jnp.pi * u[1]), -0.2]),
        lambda u: jnp.full_like(u, jnp.nan),
    ):
        y, w = midpoint_trajectory(x, v, step, 7, grad, modes, velocity_scale=scale)
        recovered, backwards = midpoint_trajectory(y, -w, step, 7, grad, modes, velocity_scale=scale)
        np.testing.assert_allclose(recovered, x, atol=1e-10)
        np.testing.assert_allclose(backwards, -v, atol=1e-10)
        np.testing.assert_allclose(np.linalg.norm(w), np.linalg.norm(v), rtol=1e-12)


@pytest.mark.requirement("REQ-105", "REQ-122")
def test_reflection_drifts_through_a_discrete_threshold():
    # A jump in the first prior affects the endpoint likelihood but contributes
    # no gradient. Only the continuous coordinate reverses at this midpoint.
    def log_likelihood(u):
        return u[1] - 2.0 * (u[0] > 0.5)

    start = jnp.array([0.44, 0.3])
    end, velocity = midpoint_trajectory(
        start, jnp.array([1.0, 0.5]), jnp.array(0.1), 1, jax.grad(log_likelihood),
    )
    np.testing.assert_allclose(end, [0.54, 0.3])
    np.testing.assert_allclose(velocity, [1.0, -0.5])
    # The same category change is possible on a loose contour and rejected
    # on a tighter one. A rejection retains the whole post-slice point.
    for contour, expected in [(-2.0, end), (0.0, start)]:
        retained, value, _ = finish_reflection(
            ReflectionSampler(), start, log_likelihood(start), end, log_likelihood(end),
            contour, level=None, cost=2, totals=None,
        )
        np.testing.assert_array_equal(retained, expected)
        assert value == log_likelihood(expected)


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
        ReflectionSampler(
            num_cycles=4, num_bounces=4, step_size=0.04,
            num_phantom_samples=3, coordinate_slices=False,
        ),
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


@pytest.mark.requirement("REQ-105", "REQ-109")
def test_coordinate_chords_update_each_cube_axis_once_per_sweep():
    class Flat:
        def log_likelihood(self, point, args=(), params=None):
            return jnp.zeros((), dtype=point.dtype)

    dimension = 4
    sampler = ReflectionSampler(
        num_cycles=4, slices_per_cycle=2, num_bounces=1,
        step_size=1e-30, num_phantom_samples=3,
    )
    with pytest.raises(TypeError, match="coordinate_slices must be a bool"):
        dataclasses.replace(sampler, coordinate_slices=1)
    restored = pickle.loads(pickle.dumps(sampler))
    start = jnp.full((dimension,), 0.5)
    final, _, _, phantoms = restored.get_sample(
        random.PRNGKey(315), jnp.asarray(-jnp.inf), SeedPoint(start, jnp.array(0.0)), model=Flat(),
    )
    # Negligible drift isolates which components the chords move. Two chords
    # visit two distinct axes in each cycle and cover all four in two cycles.
    endpoints = np.vstack([start, phantoms.U_samples, final])
    moved = np.abs(np.diff(endpoints, axis=0)) > 1e-10
    np.testing.assert_array_equal(moved.sum(axis=1), np.full(4, 2))
    for sweep in moved.reshape(2, 2, dimension):
        np.testing.assert_array_equal(sweep.sum(axis=0), np.ones(dimension))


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

    first = refresh(empty_covariance(2), 1.0, -2.0)
    # Either seed has at most one independent fitting point. An isotropic
    # law prevents the line between these two points from defining its step.
    for seed_id in (-1, 2, 3):
        np.testing.assert_array_equal(first.context.cholesky_for_seed(seed_id), np.eye(2))
    np.testing.assert_allclose(first.mean, np.mean(points[2:4], axis=0))
    assert int(first.num_points) == 2
    np.testing.assert_array_equal(first.context.fit_key, random.split(random.PRNGKey(1))[0])
    assert int(refresh(first, 2.0, -2.99).num_updates) == 1
    assert int(refresh(first, 2.0, -3.0).num_updates) == 2


@pytest.mark.requirement("REQ-102", "REQ-108", "REQ-160")
def test_fitted_directions_exclude_their_own_seed_and_preserve_cube_variance():
    # The entire cube is the contour, so every seed and the replacement
    # must each have variance 1/12. Reusing the seed in a small covariance
    # fit visibly pulls the first proposal towards the population centre.
    count, dimension = 8, 4
    state = make_state(
        log_likelihoods=(1.0,) * count, log_L_constraints=(-np.inf,) * count,
        out_degree=(0,) * count, root_out_degree=count,
    )
    initial = empty_covariance(dimension)
    sampler = UniDimSliceSampler(1)

    def transition(points, key):
        fit_key, direction_key, displacement_key = random.split(key, 3)
        fit = refresh_covariance(
            initial, fit_key, dataclasses.replace(state.samples, U_samples=points),
            count, jnp.array(0.0), jnp.array(-1.0), 1.0, 0.01,
        )
        direction = sampler.slice_direction(direction_key, TreeField(points[0]), fit.context, 0)
        candidate, _, _ = _new_proposal(
            displacement_key, TreeField(points[0]), direction, jnp.array(0.0),
            lambda u: jnp.asarray(1.0),
        )
        return fit.context.cholesky_for_seed(0), candidate.tree

    seeds_key, chain_key = random.split(random.PRNGKey(315))
    populations = random.uniform(seeds_key, (4096, count, dimension))
    keys = random.split(chain_key, len(populations))
    batch = jax.jit(jax.vmap(transition))
    factors, draws = batch(populations, keys)
    changed_factors, _ = batch(populations.at[:, 0].set(1.0 - populations[:, 0]), keys)
    np.testing.assert_array_equal(changed_factors, factors)
    assert np.any(np.asarray(factors)[:, 1, 0] != 0.0)
    np.testing.assert_allclose(
        np.mean((np.asarray(draws) - 0.5) ** 2), 1.0 / 12.0, atol=0.0025, rtol=0.0,
    )


@pytest.mark.requirement("REQ-102")
def test_whitened_direction_normalises_after_applying_the_frozen_factor():
    sampler = UniDimSliceSampler(1)
    key = random.PRNGKey(120)
    factor = jnp.array([[0.25, 0.0], [0.4, 0.1]])
    context = DirectionContext(cholesky=factor)
    point = TreeField(jnp.array([0.3, 0.5]))
    direction = sampler.slice_direction(key, point, context, seed_id=0)
    transformed = factor @ random.normal(key, (2,), dtype=point.tree.dtype)
    np.testing.assert_allclose(direction.tree, transformed / jnp.linalg.norm(transformed))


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

    # An experimental pooled covariance has no independent fitting group.
    # Resume discards that fit while keeping the tree used for the next one.
    fit = dataclasses.replace(
        empty_covariance(2), context=DirectionContext(cholesky=2 * jnp.eye(2)),
        num_updates=jnp.array(1),
    )
    saved = pickle.loads(pickle.dumps(dataclasses.replace(state, covariance_data=fit)))
    resumed = saved.with_sampler_geometry(UniDimSliceSampler(2), dimension=2)
    assert int(resumed.covariance_data.num_updates) == 0
    np.testing.assert_array_equal(resumed.samples.log_likelihoods, state.samples.log_likelihoods)
