"""Online reflection feedback, tuning and state lifetime."""

import dataclasses
import pickle

import jax
import numpy as np
import pytest
from jax import numpy as jnp

from cicd.tests.test_core import TwoDimensionalModel
from jaxns.constrained_sampler import ReflectionSampler, UniDimSliceSampler
from jaxns.core import NestedSampler
from jaxns.samples import SeedPoint
from jaxns.sampling.batching import sample_request
from jaxns.sampling.covariance import DirectionContext
from jaxns.sampling.protocol import ConstrainedSampleRequest
from jaxns.sampling.reflection import (
    ReflectionStats,
    squared_jump,
    update_reflection_tuning,
)


@pytest.mark.requirement("REQ-105", "REQ-262")
def test_reflection_defaults_and_control_validation():
    sampler = ReflectionSampler()
    assert sampler.num_cycles is None
    assert sampler.coordinate_slices and sampler.adapt_step_size and not sampler.adapt_velocity
    assert (sampler.slices_per_cycle, sampler.num_bounces, sampler.step_size) == (1, 10, 0.003)
    with pytest.raises(ValueError, match="cube dimension"):
        sampler.max_num_phantom()
    with pytest.raises(ValueError, match="num_cycles"):
        ReflectionSampler(num_cycles=0)
    with pytest.raises(ValueError, match="final cycle"):
        ReflectionSampler(num_cycles=4, num_phantom_samples=4)
    with pytest.raises(TypeError, match="adapt_step_size"):
        ReflectionSampler(adapt_step_size=1)
    with pytest.raises(TypeError, match="adapt_velocity"):
        ReflectionSampler(adapt_velocity=1)
    fixed = dataclasses.replace(sampler, adapt_step_size=False)
    assert fixed.initialise_reflection(3) is None


@pytest.mark.requirement("REQ-009", "REQ-105", "REQ-109", "REQ-165")
def test_direct_default_reflections_visit_all_flattened_coordinates():
    class Flat:
        def log_likelihood(self, u, args=(), params=None):
            return 0.0 * u["vector"].sum() + 0.0 * u["scalar"]

    # The model has two leaves and 64 scalar coordinates. Negligible drift
    # isolates the axis chosen by each ordinary slice in the recorded path.
    seed = SeedPoint({"scalar": jnp.array(0.5), "vector": jnp.full(63, 0.5)}, jnp.array(0.0))
    sampler = ReflectionSampler(num_phantom_samples=63, step_size=1e-30)
    final, _, calls, history = jax.jit(
        lambda key: sampler.get_sample(key, jnp.array(-1.0), seed, model=Flat())
    )(jax.random.PRNGKey(317))
    assert history.log_L.shape == (63,)
    assert int(calls) == 64 * (1 + 10 + 1)
    for name in seed.U0:
        path = jnp.concatenate((seed.U0[name][None], history.U_samples[name], final[name][None]))
        np.testing.assert_array_equal(jnp.sum(jnp.diff(path, axis=0) != 0, axis=0), 1)
    with pytest.raises(ValueError, match="final cycle"):
        sampler.get_sample(
            jax.random.PRNGKey(317), jnp.array(-1.0),
            SeedPoint(jnp.ones(2), jnp.array(0.0)), model=TwoDimensionalModel(),
        )


@pytest.mark.requirement("REQ-262")
@pytest.mark.parametrize("adapt_step,adapt_velocity", [(True, True), (False, True), (True, False)])
def test_window_scores_slow_axes_per_call_and_excludes_stale_lanes(adapt_step, adapt_velocity):
    sampler = ReflectionSampler(adapt_step_size=adapt_step, adapt_velocity=adapt_velocity)
    t = sampler.initialise_reflection(2)
    # Middle has the largest arithmetic mean but a stuck second coordinate.
    # Short has twice the jump of long but costs four times as much.
    seed = jnp.tile(jnp.array([[0.1, 0.45], [0.9, 0.55]]), (76, 1))
    jumps = jnp.array([[2.0, 2 / 64], [100.0, 0.0], [1.0, 1 / 64]])
    stats = ReflectionStats(
        generation=jnp.zeros(152, dtype=int).at[0].set(-1),
        seed=seed.at[:2].set(jnp.nan),
        count=jnp.ones((152, 3), dtype=int),
        cost=jnp.tile(jnp.array([80, 20, 20]), (152, 1)),
        jump=jnp.broadcast_to(jumps, (152, 3, 2)).at[:2].set(jnp.nan),
    )
    valid = jnp.arange(152) != 1
    first = jax.tree.map(lambda x: x[:-1], stats)
    t = update_reflection_tuning(t, first, valid[:-1])
    assert int(t.num_chains) == 149 and int(t.settings.generation) == 0
    assert float(t.settings.step_size) == sampler.step_size
    last = jax.tree.map(lambda x: x[-1:], stats)
    t = update_reflection_tuning(t, last, valid[-1:])
    assert int(t.num_chains) == 0 and int(t.settings.generation) == 1
    np.testing.assert_array_equal(t.jump, 0)
    np.testing.assert_allclose(t.settings.step_size, 0.003 * (np.sqrt(1.6) if adapt_step else 1))
    speed = np.array([0.4, 0.05]) / 0.225 if adapt_velocity else np.ones(2)
    np.testing.assert_allclose(t.settings.velocity_scale, speed**0.1)
    # A late worker result from generation zero cannot restart this window.
    assert int(update_reflection_tuning(t, last, valid[-1:]).num_chains) == 0


@pytest.mark.requirement("REQ-074", "REQ-262")
def test_velocity_and_displacement_are_continuous_across_periodic_seam():
    periodic = (True, False)
    sampler = ReflectionSampler(adapt_step_size=False, adapt_velocity=True)._with_periodic(periodic)
    tuning = sampler.initialise_reflection(2)
    seed = jnp.tile(jnp.array([[0.99, 0.4], [0.01, 0.6]]), (75, 1))
    stats = dataclasses.replace(ReflectionStats.empty(tuning.settings, 150), seed=seed)
    updated = update_reflection_tuning(tuning, stats, jnp.ones(150, bool))
    distance = np.sin(0.02 * np.pi) / np.pi
    np.testing.assert_allclose(squared_jump(seed[0], seed[1], periodic), [distance**2, 0.04])
    spread = np.array([distance, 0.2])
    np.testing.assert_allclose(updated.settings.velocity_scale, (spread / spread.mean())**0.1)


@pytest.mark.requirement("REQ-009", "REQ-105", "REQ-165", "REQ-262")
def test_feedback_tracks_only_reflections_with_or_without_phantoms():
    class TinyDisc(TwoDimensionalModel):
        def log_likelihood(self, U, args=(), params=None):
            # Flat inside and outside so midpoints cannot steer large drifts
            # back into the disc. Root draws may land anywhere in the cube.
            distance = jnp.sum((U - jnp.array([0.3, 0.7])) ** 2)
            return jnp.where(distance < 1e-10, 0.0, -1.0)

    model = TinyDisc()
    sampler = ReflectionSampler(num_cycles=5, num_bounces=2, step_size=0.9)
    t = sampler.initialise_reflection(2)
    width = 12
    seed = jnp.broadcast_to(jnp.array([0.3, 0.7]), (width, 2))
    request = ConstrainedSampleRequest(
        keys=jax.random.split(jax.random.PRNGKey(317), width),
        valid=jnp.arange(width) < width - 1,
        from_root=jnp.arange(width) == 0,
        log_L_constraints=jnp.full((width,), -1e-5),
        seed_points=SeedPoint(seed, jnp.zeros(width)),
        directions=DirectionContext(reflection=t.settings),
    )
    plain = sample_request(sampler, request, model=model)
    retained = sample_request(sampler._with_phantom_count(4), request, model=model)
    np.testing.assert_array_equal(plain.U_samples, retained.U_samples)
    assert plain.phantom_samples.log_L.shape[1] == 0
    assert retained.phantom_samples.log_L.shape[1] == 4
    stats = plain.reflection_stats
    for a, b in zip(jax.tree.leaves(stats), jax.tree.leaves(retained.reflection_stats), strict=True):
        np.testing.assert_array_equal(a, b)
    valid = request.valid & ~request.from_root
    np.testing.assert_array_equal(stats.count[valid].sum(axis=1), 5)
    np.testing.assert_array_equal(
        stats.cost[valid].sum(axis=1), plain.num_likelihood_evaluations[valid]
    )
    # Every large drift leaves this tiny disc. Chords still move and cost calls.
    np.testing.assert_array_equal(stats.jump[valid], 0.0)
    assert np.all(np.linalg.norm(plain.U_samples[valid] - seed[valid], axis=1) > 0)
    updated = update_reflection_tuning(t, stats, valid)
    assert int(updated.num_chains) == width - 2


@pytest.mark.requirement("REQ-081", "REQ-214", "REQ-262")
def test_resume_preserves_reflection_settings_and_partial_window():
    runner = NestedSampler(
        model=TwoDimensionalModel(), sampler=ReflectionSampler(num_cycles=4, num_bounces=2),
        root_allocation_degree=40, replacement_width=10, initial_capacity=2048,
        collect_phantom_samples=False,
    )
    key = jax.random.PRNGKey(317)
    first = runner.run(key)
    assert int(first.reflection_tuning.settings.generation) > 0
    assert 0 < int(first.reflection_tuning.num_chains) < 150
    restored = pickle.loads(pickle.dumps(first))
    assert restored.with_sampler_geometry(runner.sampler, 2) is restored
    assert restored.with_sampler_geometry(UniDimSliceSampler(2), 2).reflection_tuning is None
    changed = dataclasses.replace(runner.sampler, step_size=0.01)
    fresh = restored.with_sampler_geometry(changed, 2).reflection_tuning
    assert int(fresh.num_chains) == 0
    assert float(fresh.settings.step_size) == 0.01

    def goal(state):
        return int(state.goal_loop_iter) >= 2

    resumed = runner.resume_until_goal(restored, goal)
    reference = runner.run_until_goal(goal, key=key)
    assert int(resumed.reflection_tuning.settings.generation) > int(
        first.reflection_tuning.settings.generation
    )
    for left, right in zip(jax.tree.leaves(resumed), jax.tree.leaves(reference), strict=True):
        np.testing.assert_array_equal(left, right)


@pytest.mark.requirement("REQ-105", "REQ-125", "REQ-262")
def test_online_reflection_defaults_recover_classic_stiff_ridge_evidence():
    """Exercise the actual one-sweep defaults on the original regression seed."""
    from cicd.tests.stiff_ridge import REFERENCE_LOG_Z, build_ridge_model

    runner = NestedSampler(
        model=build_ridge_model(), root_allocation_degree=150, allocation_target="uniform",
        sampler=ReflectionSampler(), collect_phantom_samples=False,
    )
    state = runner.run(jax.random.PRNGKey(42))
    assert int(state.reflection_tuning.settings.generation) > 1
    results = state.to_result().trim()
    assert results.log_L_phantom.shape[1] == 0
    assert abs(float(results.log_Z_mean) - REFERENCE_LOG_Z) <= 2 * float(results.log_Z_uncert)
    draws = np.asarray(results.sample_evidence(
        key=jax.random.PRNGKey(20260823), num_samples=1000, phantom_conditioning=False,
    ).log_Z_samples)
    assert abs(draws.mean() - REFERENCE_LOG_Z) <= 2 * draws.std()
