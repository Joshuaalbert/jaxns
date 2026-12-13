import dataclasses

import jax
import numpy as np
import pytest
from jax import numpy as jnp
from jax import random

from jaxns.constrained_sampler import (
    UniDimSliceSampler,
)
from jaxns.pytree import PureDataclassPytree, TreeField
from jaxns.samples import SeedPoint
from jaxns.sampling.batching import (
    sample_complete_chains as _sample_complete_chains,
)
from jaxns.sampling.protocol import ConstrainedSampleRequest
from jaxns.sampling.slice import (
    _new_proposal,
)


@dataclasses.dataclass(slots=True, frozen=True)
class QuadraticModel(PureDataclassPytree):
    """Small traceable model for fixed-stream sampler comparisons."""

    centre: jax.Array  # [D]

    def log_likelihood(
            self,
            U,
            args=(),
            params=None,
    ):
        del args, params
        return -jnp.sum(jnp.square(U - self.centre))


QuadraticModel.register_pytree()


@pytest.mark.requirement("REQ-101", "REQ-160", "REQ-192", "REQ-196", "REQ-238")
def test_stationary_chains_preserve_classic_and_phantom_disk_marginals():
    model = QuadraticModel(centre=jnp.asarray([0.5, 0.5]))
    width = 4096
    radius = 0.2
    radial_key, angle_key, chain_key = random.split(random.PRNGKey(303), 3)
    # Independent uniform disk seeds are an exact stationary oracle. Starting
    # every chain at the centre would test burn-in instead of invariance.
    radii = radius * jnp.sqrt(random.uniform(radial_key, (width,)))
    angles = 2 * jnp.pi * random.uniform(angle_key, (width,))
    seeds = model.centre + radii[:, None] * jnp.stack(
        (jnp.cos(angles), jnp.sin(angles)), axis=1,
    )
    request = ConstrainedSampleRequest(
        keys=random.split(chain_key, width),
        valid=jnp.ones(width, dtype=bool),
        from_root=jnp.zeros(width, dtype=bool),
        log_L_constraints=jnp.full((width,), -radius ** 2),
        seed_points=SeedPoint(
            U0=seeds, log_L0=jax.vmap(model.log_likelihood)(seeds),
        ),
    )
    sampler = UniDimSliceSampler(num_slices=4, num_phantom_samples=3)
    sampled = jax.jit(lambda r: sampler.get_samples(r, model=model))(request)
    states = np.concatenate((
        np.asarray(sampled.phantom_samples.U_samples),
        np.asarray(sampled.U_samples)[:, None, :],
    ), axis=1)
    displacement = states - np.asarray(model.centre)
    radial_cdf = np.sum(displacement ** 2, axis=-1) / radius ** 2
    assert np.all((radial_cdf >= 0.0) & (radial_cdf < 1.0))
    # Each transition is checked across independent chains, never by treating
    # the correlated observations within a chain as additional replicates.
    np.testing.assert_allclose(displacement.mean(axis=0), 0.0, atol=0.008)
    np.testing.assert_allclose(
        (displacement ** 2).mean(axis=0), radius ** 2 / 4, atol=0.001,
    )
    grid = np.arange(1, width + 1)[:, None] / width
    assert np.max(np.abs(np.sort(radial_cdf, axis=0) - grid)) < 0.04
    # Accidentally broadcasting one chain's seed or key couples clusters even
    # if a marginal histogram can still appear stationary.
    for index in range(states.shape[1]):
        correlation = np.corrcoef(
            radial_cdf[::2, index], radial_cdf[1::2, index],
        )[0, 1]
        assert abs(correlation) < 0.09


@pytest.mark.requirement("REQ-101", "REQ-108", "REQ-165")
def test_scalar_chain_counts_each_likelihood_evaluation_once():
    calls = []

    class ObservedModel:
        def log_likelihood(self, u, args=(), params=None):
            del args, params
            jax.debug.callback(lambda value: calls.append(np.asarray(value)), u)
            return -jnp.sum((u - 0.5) ** 2)

    model = ObservedModel()
    sampler = UniDimSliceSampler(num_slices=4, num_phantom_samples=3)
    seed = SeedPoint(U0=jnp.asarray([0.5, 0.5]), log_L0=jnp.asarray(0.0))
    sample = jax.jit(lambda key: sampler.get_sample(
        key, jnp.asarray(-0.001), seed, model=model,
    ))(random.PRNGKey(305))
    jax.block_until_ready(sample)
    jax.effects_barrier()
    assert len(calls) == int(sample[2])
    assert len(calls) > sampler.num_slices


@pytest.mark.requirement("REQ-147", "REQ-152")
@pytest.mark.parametrize("num_slices,width", [(2, 1), (32, 8)])
def test_sampler_uses_the_model_supplied_for_each_request(num_slices, width):
    """Reusing transition settings must never reuse another run's model."""
    sampler = UniDimSliceSampler(num_slices=num_slices)
    request = dataclasses.replace(
        _request(width), log_L_constraints=jnp.full((width,), -jnp.inf),
    )
    execute = jax.jit(lambda model: sampler.get_samples(request, model=model))
    first_model = QuadraticModel(centre=jnp.asarray([0.1, 0.2]))
    second_model = QuadraticModel(centre=jnp.asarray([0.8, 0.9]))
    first = execute(first_model)
    second = execute(second_model)
    # Every first proposal is accepted here. The random coordinates should
    # agree while the evaluated likelihood follows the explicitly passed model.
    np.testing.assert_array_equal(first.U_samples, second.U_samples)
    np.testing.assert_allclose(
        first.log_likelihoods, jax.vmap(first_model.log_likelihood)(first.U_samples),
    )
    np.testing.assert_allclose(
        second.log_likelihoods, jax.vmap(second_model.log_likelihood)(second.U_samples),
    )
    assert not np.allclose(first.log_likelihoods, second.log_likelihoods)


@dataclasses.dataclass(slots=True, frozen=True)
class CircularModel(PureDataclassPytree):
    """Traceable likelihood using minimum-image circular displacement."""

    centre: jax.Array  # [D]

    def log_likelihood(
            self,
            U,
            args=(),
            params=None,
    ):
        del args, params
        displacement = jnp.mod(U - self.centre + 0.5, 1.0) - 0.5
        return -jnp.sum(jnp.square(displacement))


CircularModel.register_pytree()


@dataclasses.dataclass(slots=True, frozen=True)
class CylinderModel(PureDataclassPytree):
    """Traceable likelihood with one circular and one hard coordinate."""

    centre: jax.Array  # [2]

    def log_likelihood(
            self,
            U,
            args=(),
            params=None,
    ):
        del args, params
        circular = jnp.mod(U[0] - self.centre[0] + 0.5, 1.0) - 0.5
        hard = U[1] - self.centre[1]
        displacement = jnp.asarray([circular, hard])
        return -jnp.sum(jnp.square(displacement / 0.1))


CylinderModel.register_pytree()


def _request(width: int) -> ConstrainedSampleRequest:
    seeds = jnp.linspace(0.35, 0.65, width * 2).reshape((width, 2))
    model = QuadraticModel(centre=jnp.asarray([0.45, 0.55]))
    log_likelihoods = jax.vmap(model.log_likelihood)(seeds)
    return ConstrainedSampleRequest(
        keys=random.split(random.PRNGKey(244), width),
        valid=jnp.ones((width,), dtype=jnp.bool_),
        from_root=jnp.zeros((width,), dtype=jnp.bool_),
        log_L_constraints=jnp.full((width,), -0.25),
        seed_points=SeedPoint(
            U0=seeds,
            log_L0=log_likelihoods,
        ),
    )


def _periodic_request(width: int) -> ConstrainedSampleRequest:
    seeds = jnp.linspace(0.01, 0.99, width * 2).reshape((width, 2))
    model = CircularModel(centre=jnp.asarray([0.99, 0.01]))
    log_likelihoods = jax.vmap(model.log_likelihood)(seeds)
    return ConstrainedSampleRequest(
        keys=random.split(random.PRNGKey(275), width),
        valid=jnp.ones((width,), dtype=jnp.bool_),
        from_root=jnp.zeros((width,), dtype=jnp.bool_),
        log_L_constraints=jnp.full((width,), -0.5),
        seed_points=SeedPoint(
            U0=seeds,
            log_L0=log_likelihoods,
        ),
    )


@pytest.mark.requirement("REQ-033", "REQ-064", "REQ-106", "REQ-107", "REQ-108", "REQ-165")
def test_slice_continuations_preserve_complete_chain_outputs():
    model = QuadraticModel(centre=jnp.asarray([0.45, 0.55]))
    sampler = UniDimSliceSampler(
        num_slices=32,
        num_phantom_samples=2,
    )
    request = _request(width=8)
    reference = jax.jit(
        lambda value: _sample_complete_chains(sampler, value, model=model)
    )(request)
    continued = jax.jit(
        lambda value: sampler.get_samples(value, model=model)
    )(request)

    # The fixed logical IDs, random streams, phantom prefix, and counters must
    # survive removal of the barrier between individual slice transitions.
    np.testing.assert_array_equal(continued.U_samples, reference.U_samples)
    np.testing.assert_array_equal(
        continued.num_likelihood_evaluations, reference.num_likelihood_evaluations,
    )
    np.testing.assert_array_equal(
        continued.phantom_samples.U_samples, reference.phantom_samples.U_samples,
    )
    np.testing.assert_array_equal(
        continued.phantom_samples.valid_mask, reference.phantom_samples.valid_mask,
    )
    # XLA can fuse the quadratic likelihood differently in the two layouts.
    # Permit the final rounding bit only for that reduction at identical points.
    np.testing.assert_array_max_ulp(continued.log_likelihoods, reference.log_likelihoods, 1)
    np.testing.assert_array_max_ulp(
        continued.phantom_samples.log_L, reference.phantom_samples.log_L, 1,
    )
    assert np.all(continued.log_likelihoods > request.log_L_constraints)
    assert np.all(continued.phantom_samples.log_L > request.log_L_constraints[:, None])


@pytest.mark.requirement("REQ-009", "REQ-109", "REQ-191")
def test_phantom_capacity_retains_start_prefix_and_excludes_classic():
    model = QuadraticModel(centre=jnp.asarray([0.45, 0.55]))
    seed = SeedPoint(
        U0=jnp.asarray([0.35, 0.65]),
        log_L0=model.log_likelihood(jnp.asarray([0.35, 0.65])),
    )
    complete_prefix_sampler = UniDimSliceSampler(
        num_slices=4,
        num_phantom_samples=3,
    )
    bounded_sampler = UniDimSliceSampler(
        num_slices=4,
        num_phantom_samples=2,
    )
    key = random.PRNGKey(284)

    complete = complete_prefix_sampler.get_sample(
        key,
        jnp.asarray(-0.25),
        seed,
        model=model,
    )
    bounded = bounded_sampler.get_sample(
        key,
        jnp.asarray(-0.25),
        seed,
        model=model,
    )

    # Four generated transitions contain exactly three eligible phantoms; the
    # fourth output is reserved for the classic replacement. Changing only the
    # retained width cannot change that replacement or its evaluation count.
    assert complete[3].log_L.shape == (3,)
    assert bounded[3].log_L.shape == (2,)
    np.testing.assert_array_equal(bounded[3].log_L, complete[3].log_L[:2])
    np.testing.assert_array_equal(
        bounded[3].U_samples,
        complete[3].U_samples[:2],
    )
    np.testing.assert_array_equal(bounded[0], complete[0])
    np.testing.assert_array_equal(bounded[1], complete[1])
    np.testing.assert_array_equal(bounded[2], complete[2])
    assert not np.array_equal(
        np.asarray(complete[0]),
        complete[3].U_samples[-1],
    )


@pytest.mark.requirement("REQ-009", "REQ-017")
def test_phantom_capacity_validation():

    for non_python_integer in (np.int64(2), jnp.asarray(2)):
        with pytest.raises(TypeError, match="Python integer"):
            UniDimSliceSampler(
                num_slices=4,
                num_phantom_samples=non_python_integer,
            )
    with pytest.raises(ValueError, match="num_phantom_samples"):
        UniDimSliceSampler(
            num_slices=4,
            num_phantom_samples=-1,
        )
    with pytest.raises(ValueError, match="num_slices - 1"):
        UniDimSliceSampler(
            num_slices=4,
            num_phantom_samples=4,
        )
    assert UniDimSliceSampler(num_slices=4, num_phantom_samples=0).num_phantom() == 0


@pytest.mark.requirement("REQ-064", "REQ-071", "REQ-072", "REQ-106", "REQ-108", "REQ-155")
def test_periodic_slice_continuations_preserve_complete_chain_outputs():
    """The pool scheduler preserves each random-chart scalar transition."""
    model = CircularModel(centre=jnp.asarray([0.99, 0.01]))
    sampler = UniDimSliceSampler(
        num_slices=32,
        num_phantom_samples=2,
    )._with_periodic((True, True))
    request = _periodic_request(width=8)
    reference = jax.jit(
        lambda value: _sample_complete_chains(sampler, value, model=model)
    )(request)
    continued = jax.jit(
        lambda value: sampler.get_samples(value, model=model)
    )(request)

    for expected, actual in zip(
        jax.tree.leaves(reference),
        jax.tree.leaves(continued),
        strict=True,
    ):
        expected = np.asarray(expected)
        actual = np.asarray(actual)
        if np.issubdtype(expected.dtype, np.inexact):
            # Separate complete-chain and continuation lowering can reassociate
            # the final circular subtraction by ordinary machine roundoff.
            tolerance = 32 * np.finfo(expected.dtype).eps
            np.testing.assert_allclose(
                actual,
                expected,
                rtol=tolerance,
                atol=tolerance,
            )
        else:
            np.testing.assert_array_equal(actual, expected)
    canonical_values = (
        *jax.tree.leaves(continued.U_samples),
        *jax.tree.leaves(continued.phantom_samples.U_samples),
    )
    for leaf in canonical_values:
        assert np.all(np.asarray(leaf) >= 0.0)
        assert np.all(np.asarray(leaf) < 1.0)


@pytest.mark.requirement("REQ-072", "REQ-108", "REQ-163")
def test_periodic_scalar_and_vmapped_chains_share_one_transition_law():
    """Batch width changes execution only, not a logical chain's result."""
    width = 4
    model = CircularModel(centre=jnp.asarray([0.99, 0.01]))
    sampler = UniDimSliceSampler(
        num_slices=8,
    )._with_periodic((True, True))
    request = _periodic_request(width)

    vmapped = sampler.get_samples(request, model=model)
    scalar_results = []
    for lane in range(width):
        scalar_request = jax.tree.map(
            lambda value, index=lane: value[index:index + 1],
            request,
        )
        scalar_results.append(sampler.get_samples(scalar_request, model=model))
    scalar = jax.tree.map(
        lambda *values: jnp.concatenate(values, axis=0),
        *scalar_results,
    )

    for expected, actual in zip(
        jax.tree.leaves(vmapped),
        jax.tree.leaves(scalar),
        strict=True,
    ):
        expected = np.asarray(expected)
        actual = np.asarray(actual)
        if np.issubdtype(expected.dtype, np.inexact):
            # The outer conditional may change likelihood reduction fusion;
            # permit only ordinary roundoff, never a different random stream.
            tolerance = 32 * np.finfo(expected.dtype).eps
            np.testing.assert_allclose(
                actual,
                expected,
                rtol=tolerance,
                atol=tolerance,
            )
        else:
            np.testing.assert_array_equal(actual, expected)


@pytest.mark.requirement("REQ-072", "REQ-155")
def test_random_charts_preserve_uniform_circular_measure():
    """A flat circular slice remains uniform after random chart mixtures."""
    U0 = TreeField(jnp.asarray([0.99]))
    direction = TreeField(jnp.asarray([1.0]))

    def draw(key):
        point, _, _ = _new_proposal(
            key=key,
            U0=U0,
            direction=direction,
            log_L_constraint=jnp.asarray(-1.0),
            log_likelihood_fn=lambda value: jnp.asarray(0.0),
            periodic=(True,),
        )
        return point.tree[0]

    samples = jax.jit(jax.vmap(draw))(
        random.split(random.PRNGKey(276), 8192)
    )
    histogram, _ = np.histogram(
        np.asarray(samples),
        bins=8,
        range=(0.0, 1.0),
    )

    np.testing.assert_allclose(np.mean(samples), 0.5, atol=0.02)
    np.testing.assert_allclose(
        histogram,
        np.full((8,), 1024),
        rtol=0.15,
    )
    assert np.all(np.asarray(samples) >= 0.0)
    assert np.all(np.asarray(samples) < 1.0)


@pytest.mark.requirement("REQ-072", "REQ-164")
def test_mixed_cylinder_crosses_only_the_periodic_seam():
    """Endpoint adjacency is periodic while the companion cube face is hard."""
    width = 256
    centre = jnp.asarray([0.99, 0.5])
    model = CylinderModel(centre=centre)
    seeds = jnp.broadcast_to(centre, (width, 2))
    request = ConstrainedSampleRequest(
        keys=random.split(random.PRNGKey(278), width),
        valid=jnp.ones((width,), dtype=jnp.bool_),
        from_root=jnp.zeros((width,), dtype=jnp.bool_),
        log_L_constraints=jnp.full((width,), -2.0),
        seed_points=SeedPoint(
            U0=seeds,
            log_L0=jnp.zeros((width,)),
        ),
    )
    sampler = UniDimSliceSampler(
        num_slices=16,
    )._with_periodic((True, False))

    samples = np.asarray(sampler.get_samples(request, model=model).U_samples)

    assert np.any(samples[:, 0] < 0.1)
    assert np.any(samples[:, 0] > 0.9)
    assert np.all(samples[:, 1] > 0.35)
    assert np.all(samples[:, 1] < 0.65)
    assert np.all(samples >= 0.0)
    assert np.all(samples < 1.0)


@pytest.mark.requirement("REQ-106", "REQ-107", "REQ-108")
def test_slice_continuations_handle_one_scalar_transition():
    model = QuadraticModel(centre=jnp.asarray([0.45, 0.55]))
    sampler = UniDimSliceSampler(
        num_slices=1,
        num_phantom_samples=0,
    )
    request = _request(width=1)
    result = jax.jit(
        lambda value: sampler.get_samples(value, model=model)
    )(request)

    assert result.log_likelihoods.shape == (1,)
    assert result.phantom_samples.log_L.shape == (1, 0)
    assert int(result.num_likelihood_evaluations[0]) >= 1


@pytest.mark.requirement("REQ-033", "REQ-107")
def test_narrow_batch_keeps_complete_chain_reference():
    model = QuadraticModel(centre=jnp.asarray([0.45, 0.55]))
    sampler = UniDimSliceSampler(num_slices=40)
    request = _request(width=4)
    reference = _sample_complete_chains(sampler, request, model=model)
    observed = sampler.get_samples(request, model=model)

    for expected, actual in zip(
        jax.tree.leaves(reference),
        jax.tree.leaves(observed),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


@pytest.mark.requirement("REQ-064", "REQ-107")
def test_continuation_outer_jit_captures_registered_function_args():
    model = QuadraticModel(centre=jnp.asarray([0.45, 0.55]))
    sampler = UniDimSliceSampler(num_slices=32)
    request = _request(width=8)
    registered_args = (lambda value: value,)

    observed = jax.jit(
        lambda value: sampler.get_samples(
            value,
            args=registered_args,
            model=model,
        )
    )(request)

    assert observed.log_likelihoods.shape == (8,)
    assert np.all(np.asarray(observed.log_likelihoods) > -0.25)


@pytest.mark.requirement("REQ-065", "REQ-106", "REQ-108", "REQ-165")
def test_slice_continuations_do_not_execute_scheduler_padding():
    model = QuadraticModel(centre=jnp.asarray([0.45, 0.55]))
    sampler = UniDimSliceSampler(
        num_slices=32,
        num_phantom_samples=1,
    )
    request = _request(width=8)
    padded_request = dataclasses.replace(
        request,
        valid=jnp.asarray([True] + [False] * 7),
    )
    scalar_request = ConstrainedSampleRequest(
        keys=request.keys[:1],
        valid=request.valid[:1],
        from_root=jnp.zeros_like(request.valid[:1]),
        log_L_constraints=request.log_L_constraints[:1],
        seed_points=SeedPoint(
            U0=jax.tree.map(
                lambda values: values[:1],
                request.seed_points.U0,
            ),
            log_L0=request.seed_points.log_L0[:1],
        ),
    )

    reference = sampler.get_samples(scalar_request, model=model)
    continued = sampler.get_samples(padded_request, model=model)

    # An invalid tail lane is transport/storage padding, not a logical chain.
    # It remains a filler device lane only while the valid chain is active.
    assert int(continued.num_likelihood_evaluations[1]) == 0
    assert not bool(continued.phantom_samples.valid_mask[1])
    np.testing.assert_allclose(
        np.asarray(continued.log_likelihoods[0]),
        np.asarray(reference.log_likelihoods[0]),
        rtol=1e-5,
        atol=1e-6,
    )
    for expected, actual in zip(
        jax.tree.leaves(reference.U_samples),
        jax.tree.leaves(continued.U_samples),
        strict=True,
    ):
        np.testing.assert_allclose(
            np.asarray(actual[0]),
            np.asarray(expected[0]),
            rtol=1e-5,
            atol=1e-6,
        )
