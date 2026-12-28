from __future__ import annotations

import dataclasses
import math
import operator
import warnings
from abc import ABC, abstractmethod
from typing import Any

import jax
from jax import numpy as jnp
from jax import random

from jaxns.mixed_precision import mp_policy
from jaxns.model import Model, PriorMetadata
from jaxns.pytree import PureDataclassPytree, TreeField
from jaxns.samples import PhantomSamples, SeedPoint
from jaxns.sampling.batching import sample_complete_chains
from jaxns.sampling.continuation import (
    SLICES,
    Continuation,
    run_chains,
)
from jaxns.sampling.covariance import (
    ContourCovariance,
    DirectionContext,
    empty_covariance,
    population_direction,
)
from jaxns.sampling.differentiated import HESSIAN, REFLECTION
from jaxns.sampling.evaluation import SCALAR, EvaluationBatch
from jaxns.sampling.gradient import hessian_slice_chain, midpoint_trajectory
from jaxns.sampling.protocol import (
    ConstrainedSampleBatch,
    ConstrainedSampleRequest,
)
from jaxns.sampling.reflection import (
    ReflectionPolicy,
    ReflectionStats,
    ReflectionTuning,
    finish_reflection,
    reflection_direction,
    reflection_inputs,
    reflection_schedule,
)
from jaxns.sampling.slice import (
    _new_proposal,
    _sample_direction,
    _slice_keys,
)
from jaxns.types import FloatArray, IntArray, UType

__all__ = [
    "AbstractSampler",
    "ReflectionSampler",
    "UniDimSliceSampler",
]

# Continuation bookkeeping dominates cheap, short or narrow batches. The
# issue-244 matrix shows material physical-work savings at 32 slice transitions
# and eight lanes. At eight lanes this costs 7.5% on a cheap GMM benchmark but
# removes 39.8% of physical calls; narrower requests keep the complete-chain
# reference because their bookkeeping cost outweighed the smaller saving.
MIN_CONTINUATION_SLICES = 32
MIN_CONTINUATION_CHAINS = 8


class AbstractSampler(ABC):
    """Stateless, pure transitions from stationary seeds to classic children."""

    def _continuation(self) -> Continuation | None:
        """Return the resumable implementation, or use the custom scalar fallback."""
        return None

    @abstractmethod
    def num_phantom(self) -> int:
        """Return the retained phantom capacity per classic child."""
        ...

    @abstractmethod
    def get_sample(
        self,
        key,
        log_L_constraint: FloatArray,
        seed_point: SeedPoint,
        *,
        model: Model,
        args=(),
        params=None,
    ) -> tuple[UType, FloatArray, IntArray, PhantomSamples]:
        """Produce a classic sample strictly above the parent contour.

        Args:
            key: PRNGkey
            model: Model owned by the calling run.
            log_L_constraint: the constraint to sample within
            seed_point: A stationary seed for the strict constrained prior.

        Returns:
            Classic coordinates from the strict constrained-prior marginal,
            their log likelihood, the chain's likelihood-evaluation count,
            and retained intermediate states excluding the final classic child.
        """
        ...

    def _get_sample_in_context(self, key, contour, seed, context, seed_id, *, model, args, params):
        """Use the ordinary stateless transition unless the kernel needs population geometry."""
        return self.get_sample(key, contour, seed, model=model, args=args, params=params)

    def _sample_chain(
        self, key: jax.Array, contour: FloatArray, seed: SeedPoint,
        context: DirectionContext | None, seed_id: IntArray | None, *, model: Model, args, params,
    ) -> tuple[tuple[UType, FloatArray, IntArray, PhantomSamples], ReflectionStats | None]:
        """Return a complete chain and any feedback for the coordinator."""
        result = self._get_sample_in_context(
            key, contour, seed, context, seed_id, model=model, args=args, params=params
        )
        return result, None

    def initialise_reflection(self, dimension: int) -> ReflectionTuning | None:
        return None

    def initialise_covariance(self, dimension: int) -> ContourCovariance | None:
        return None

    def covariance_refresh(self) -> tuple[float, float] | None:
        return None

    def direction_context(
        self, covariance: ContourCovariance | None, peak: FloatArray
    ) -> DirectionContext | None:
        return None

    def get_samples(
        self,
        request: ConstrainedSampleRequest,
        *,
        model: Model,
        args=(),
        params=None,
    ) -> ConstrainedSampleBatch:
        """Sample a batch through the complete-chain reference path.

        Subclasses may override this when they can preserve their scalar law
        while scheduling likelihood evaluations more efficiently.
        """
        return sample_complete_chains(
            self,
            request,
            model=model,
            args=args,
            params=params,
        )

    def _check_priors(self, metadata: PriorMetadata) -> None:
        """Check sampler-specific prior assumptions once at run configuration."""

    def _resolve_dimension(self, dimension: int) -> AbstractSampler:
        """Resolve any dimension-dependent defaults before sizing phantom storage."""
        return self

    def _with_periodic(self, periodic: tuple[bool, ...]) -> AbstractSampler:
        """Return a sampler configured for static U-space topology."""
        if periodic:
            raise ValueError(
                f"{type(self).__name__} does not support periodic U-space coordinates."
            )
        return self

    def max_num_phantom(self) -> int:
        """Return the number of available intermediate states per chain.

        Fixed-capacity custom samplers may use their existing retained count.
        Configurable samplers override this independently of current retention.
        """
        return self.num_phantom()

    def _with_phantom_count(self, num_phantom_samples: int) -> AbstractSampler:
        """Configure exactly the count requested by the owning runner."""
        if num_phantom_samples != self.num_phantom():
            raise ValueError(
                "The requested phantom count differs from this custom sampler's "
                "fixed count. Implement _with_phantom_count to configure it."
            )
        return self

    def validate_core(self, dimension: int) -> None:
        """Validate sampler compatibility with the current race-tree core."""
        del dimension


def _take_phantom_prefix(history, count: int):
    return jax.tree.map(lambda value: value[:count], history)


@dataclasses.dataclass(slots=True, frozen=True)
class UniDimSliceSampler(AbstractSampler, PureDataclassPytree):
    """Stateless slice transitions using perfect unit-hypercube bracketing.

    Args:
        num_slices: Number of transitions per classic replacement.
        num_phantom_samples: Number of intermediate states retained by direct
            sampler calls, between zero and num_slices - 1. A runner owns its
            collection policy and sets this to all intermediates or zero.
        use_exact_hessian: Opt in to a dense autodiff Hessian and symmetric
            eigensolve at the seed and each proposed endpoint. Default False.
        whiten: Fit regularized covariance using other live points above the dispatch
            contour. Enabled for nonperiodic multidimensional runs unless using the exact Hessian.
        refresh_efolds: Change in expected log prior volume between covariance fits.
        relative_regularisation: Isotropic variance added relative to the mean axis variance.
        hessian_dimension: Effective quadratic dimension for contour scaling. Defaults to
            the number of cube coordinates.
    """

    num_slices: int
    num_phantom_samples: int = 0
    # Internal scalar topology derived from JAXCTX metadata by NestedSampler.
    # Keeping this private avoids a second user-supplied flat-index API.
    _periodic: tuple[bool, ...] = dataclasses.field(default=(), kw_only=True)
    use_exact_hessian: bool = False
    whiten: bool = True
    refresh_efolds: float = 1.0
    relative_regularisation: float = 1e-8
    hessian_dimension: int | None = None

    @classmethod
    def flatten(cls, this) -> tuple[list[Any], tuple[Any, ...]]:
        return cls.build_flatten(
            this,
            [
                "num_slices",
                "num_phantom_samples",
                "_periodic",
                "use_exact_hessian",
                "hessian_dimension",
                "whiten",
                "refresh_efolds",
                "relative_regularisation",
            ],
        )

    def __post_init__(self):
        try:
            num_slices = operator.index(self.num_slices)
        except TypeError as error:
            raise TypeError("num_slices must be a Python integer.") from error
        if num_slices is not self.num_slices:
            raise TypeError("num_slices must be a Python integer.")
        if num_slices < 1:
            raise ValueError(f"num_slices should be >= 1, got {self.num_slices}.")
        try:
            num_phantom = operator.index(self.num_phantom_samples)
        except TypeError as error:
            raise TypeError("num_phantom_samples must be a Python integer.") from error
        if num_phantom is not self.num_phantom_samples:
            raise TypeError("num_phantom_samples must be a Python integer.")
        if not 0 <= num_phantom <= self.num_slices - 1:
            raise ValueError("num_phantom_samples must be in [0, num_slices - 1].")

        if type(self.use_exact_hessian) is not bool:
            raise TypeError("use_exact_hessian must be a bool.")
        if type(self.whiten) is not bool:
            raise TypeError("whiten must be a bool.")
        if not math.isfinite(self.refresh_efolds) or self.refresh_efolds <= 0:
            raise ValueError("refresh_efolds must be positive and finite.")
        if not math.isfinite(self.relative_regularisation) or self.relative_regularisation <= 0:
            raise ValueError("relative_regularisation must be positive and finite.")
        if self.hessian_dimension is not None and (
            not self.use_exact_hessian or operator.index(self.hessian_dimension) < 1
        ):
            raise ValueError(
                "hessian_dimension requires exact Hessian directions and a positive dimension."
            )

    def covariance_refresh(self) -> tuple[float, float] | None:
        if self.whiten and not self.use_exact_hessian and not self._periodic:
            return self.refresh_efolds, self.relative_regularisation
        return None

    def initialise_covariance(self, dimension: int) -> ContourCovariance | None:
        if dimension < 2 or self.covariance_refresh() is None:
            return None
        return empty_covariance(dimension)

    def direction_context(
        self, covariance: ContourCovariance | None, peak: FloatArray
    ) -> DirectionContext | None:
        if self.use_exact_hessian:
            return DirectionContext(peak=peak)
        return None if covariance is None else covariance.context

    def slice_direction(
        self, key: jax.Array, template: TreeField, context: DirectionContext | None, seed_id: IntArray
    ) -> TreeField:
        if context is None or (context.cholesky is None and context.crossfit_cholesky is None):
            return _sample_direction(key, template)
        return population_direction(key, template, context, seed_id)

    def num_phantom(self) -> int:
        return self.num_phantom_samples

    def max_num_phantom(self) -> int:
        return self.num_slices - 1

    def _with_periodic(
        self,
        periodic: tuple[bool, ...],
    ) -> UniDimSliceSampler:
        """Install the model-derived static topology on this sampler."""
        return dataclasses.replace(self, _periodic=periodic)

    def _with_phantom_count(self, num_phantom_samples: int) -> UniDimSliceSampler:
        """Validate the runner's retention request without changing transitions."""
        return dataclasses.replace(self, num_phantom_samples=num_phantom_samples)

    def validate_core(self, dimension: int) -> None:
        if self.use_exact_hessian and dimension < 1:
            raise ValueError("Exact Hessian directions need at least one cube coordinate.")
        if self.hessian_dimension is not None and self.hessian_dimension > dimension:
            raise ValueError("hessian_dimension cannot exceed the cube dimension.")
        if self._periodic and len(self._periodic) != dimension:
            raise ValueError("Periodic U-space topology does not match model dimension.")

    def _continuation(self) -> Continuation | None:
        return HESSIAN if self.use_exact_hessian else SLICES

    def get_samples(
        self, request: ConstrainedSampleRequest, *, model: Model, args=(), params=None,
    ) -> ConstrainedSampleBatch:
        width = request.valid.shape[0]
        if width >= MIN_CONTINUATION_CHAINS and self.num_slices >= MIN_CONTINUATION_SLICES:
            return run_chains(self, request, model=model, args=args, params=params)
        return sample_complete_chains(self, request, model=model, args=args, params=params)

    def get_sample(
        self,
        key: jax.Array,
        log_L_constraint: FloatArray,
        seed_point: SeedPoint,
        *,
        model: Model,
        args=(),
        params=None,
    ) -> tuple[UType, FloatArray, IntArray, PhantomSamples]:
        return self._get_sample_in_context(
            key,
            log_L_constraint,
            seed_point,
            None,
            -1,
            model=model,
            args=args,
            params=params,
        )

    def _get_sample_in_context(
        self, key, log_L_constraint, seed_point, context, seed_id, *, model, args, params,
        batch: EvaluationBatch = SCALAR,
    ):
        def likelihood(u):
            return model.log_likelihood(u, args=args, params=params)

        if self.use_exact_hessian:
            point, unravel = batch.flatten_points(seed_point.U0)
            x, log_l, calls, (points, values) = hessian_slice_chain(
                key,
                point,
                seed_point.log_L0,
                log_L_constraint,
                lambda flat: likelihood(unravel(flat)),
                self.num_slices,
                self._periodic,
                None if context is None else context.peak,
                self.hessian_dimension,
                batch=batch,
            )
            p = self.num_phantom_samples
            return (
                batch.per_chain(unravel)(x),
                log_l,
                calls,
                PhantomSamples(
                    U_samples=batch.scan_axes(jax.vmap(batch.per_chain(unravel))(points[:p])),
                    log_L=batch.scan_axes(values[:p]),
                    valid_mask=jnp.asarray(p > 0),
                ),
            )

        # Keep the first-transition key order aligned with continuation batching.
        direction_key, sample_key = random.split(key)
        sample_key, first_key = random.split(sample_key)
        direction = self.slice_direction(direction_key, TreeField(seed_point.U0), context, seed_id)

        def transition(carry, step_key):
            x, direction, calls = carry
            y, log_l, evaluations = _new_proposal(
                step_key,
                x,
                direction,
                log_L_constraint,
                likelihood,
                self._periodic,
            )
            after_key = _slice_keys(step_key, self._periodic)[-1]
            direction = self.slice_direction(after_key, direction, context, seed_id)
            return (y, direction, calls + evaluations), (y.tree, log_l)

        initial = (TreeField(seed_point.U0), direction, jnp.asarray(0, mp_policy.count_dtype))
        first_carry, first = transition(initial, first_key)
        (_, _, calls), later = jax.lax.scan(
            transition, first_carry, random.split(sample_key, self.num_slices - 1),
        )
        points, values = jax.tree.map(
            lambda start, rest: jnp.concatenate([start[None], rest]), first, later,
        )
        p = self.num_phantom_samples
        return (
            jax.tree.map(lambda x: x[-1], points),
            values[-1],
            calls,
            PhantomSamples(
                U_samples=_take_phantom_prefix(points, p),
                log_L=values[:p],
                valid_mask=jnp.asarray(p > 0),
            ),
        )


UniDimSliceSampler.register_pytree()


@dataclasses.dataclass(slots=True, frozen=True)
class ReflectionSampler(AbstractSampler, PureDataclassPytree):
    """Alternate ordinary slices and fixed-count midpoint reflection paths.

    Nested runs tune from ordinary replacements after a batch brings the
    window to at least 150 chains. Direct calls without a run context use
    the initial step and unit velocity scales.

    Args:
        num_cycles: Fresh velocity draws per replacement. None selects
            max(18, D) for D scalar unit-cube coordinates.
        slices_per_cycle: Ordinary full-chord slices before each trajectory.
        num_bounces: Gradient-evaluated midpoint steps per trajectory.
        step_size: Initial time per step for a standard normal velocity.
            Each trajectory independently jitters this by a factor in [0.8, 1.2].
        num_phantom_samples: Retained cycle endpoints for direct calls. The
            runner controls retention when used through NestedSampler.
        coordinate_slices: Visit cube axes in a fresh random order for each
            sweep of ordinary chords. The midpoint trajectory still draws a
            dense Gaussian velocity. Set False for isotropic ordinary chords.
        adapt_step_size: Compare short, central and long steps by normalised
            reflection displacement per model evaluation.
        adapt_velocity: Opt in to bounded diagonal velocity scales learned
            from seed spreads. By default every axis has unit scale.
    """

    num_cycles: int | None = None
    slices_per_cycle: int = 1
    num_bounces: int = 10
    step_size: float = 0.003
    num_phantom_samples: int = 0
    coordinate_slices: bool = dataclasses.field(default=True, kw_only=True)
    adapt_step_size: bool = dataclasses.field(default=True, kw_only=True)
    adapt_velocity: bool = dataclasses.field(default=False, kw_only=True)
    _periodic: tuple[bool, ...] = dataclasses.field(default=(), kw_only=True)

    @classmethod
    def flatten(cls, this):
        return cls.build_flatten(
            this,
            [
                "num_cycles",
                "slices_per_cycle",
                "num_bounces",
                "step_size",
                "num_phantom_samples",
                "coordinate_slices",
                "adapt_step_size",
                "adapt_velocity",
                "_periodic",
            ],
        )

    def __post_init__(self):
        if (
            (self.num_cycles is not None and operator.index(self.num_cycles) < 1)
            or operator.index(self.slices_per_cycle) < 1
            or operator.index(self.num_bounces) < 1
        ):
            raise ValueError(
                "num_cycles, slices_per_cycle and num_bounces must be positive integers."
            )
        if not math.isfinite(self.step_size) or self.step_size <= 0:
            raise ValueError("step_size must be positive and finite.")
        if type(self.coordinate_slices) is not bool:
            raise TypeError("coordinate_slices must be a bool.")
        if type(self.adapt_step_size) is not bool:
            raise TypeError("adapt_step_size must be a bool.")
        if type(self.adapt_velocity) is not bool:
            raise TypeError("adapt_velocity must be a bool.")
        retained = operator.index(self.num_phantom_samples)
        if retained < 0 or (self.num_cycles is not None and retained >= self.num_cycles):
            raise ValueError("num_phantom_samples must exclude the final cycle.")

    def _cycle_count(self, dimension: int) -> int:
        # With one coordinate slice per cycle, cover every axis at least once.
        # Keep the original minimum budget on small problems.
        return max(18, dimension) if self.num_cycles is None else self.num_cycles

    def _check_priors(self, metadata: PriorMetadata) -> None:
        discrete = [
            f"{name} ({dtype})"
            for name, dtype in metadata.output_dtypes
            if not jnp.issubdtype(dtype, jnp.inexact)
        ]
        if discrete:
            warnings.warn(
                "ReflectionSampler cannot obtain gradient guidance through "
                f"non-floating, non-complex prior outputs: {', '.join(discrete)}. "
                "Trajectories still move in those directions and can be rejected. "
                "Check mixing or select UniDimSliceSampler(num_slices=...) explicitly.",
                UserWarning,
                stacklevel=4,
            )

    def _resolve_dimension(self, dimension: int) -> ReflectionSampler:
        if self.num_cycles is not None:
            return self
        # A direct-call prefix chosen for a larger cube may be too long here.
        # The runner selects its own retention once the cycle count is known.
        return dataclasses.replace(
            self, num_cycles=self._cycle_count(dimension), num_phantom_samples=0,
        )

    def num_phantom(self) -> int:
        return self.num_phantom_samples

    def max_num_phantom(self) -> int:
        if self.num_cycles is None:
            raise ValueError("Resolve the cube dimension or set num_cycles before sizing phantoms.")
        return self.num_cycles - 1

    def _with_phantom_count(self, num_phantom_samples: int) -> ReflectionSampler:
        return dataclasses.replace(self, num_phantom_samples=num_phantom_samples)

    def _with_periodic(self, periodic: tuple[bool, ...]) -> ReflectionSampler:
        return dataclasses.replace(self, _periodic=periodic)

    def validate_core(self, dimension: int) -> None:
        if dimension < 1 or (self._periodic and len(self._periodic) != dimension):
            raise ValueError("ReflectionSampler requires a nonempty, aligned cube topology.")

    def initialise_reflection(self, dimension: int) -> ReflectionTuning | None:
        if not (self.adapt_step_size or self.adapt_velocity):
            return None
        policy = ReflectionPolicy(
            initial_step_size=self.step_size,
            adapt_step_size=self.adapt_step_size,
            adapt_velocity=self.adapt_velocity,
            num_bounces=self.num_bounces,
            slices_per_cycle=self.slices_per_cycle,
            coordinate_slices=self.coordinate_slices,
            periodic=self._periodic,
        )
        return ReflectionTuning.initial(policy, dimension)

    def _continuation(self) -> Continuation | None:
        return REFLECTION

    def get_sample(
        self,
        key: jax.Array,
        log_L_constraint: FloatArray,
        seed_point: SeedPoint,
        *,
        model: Model,
        args=(),
        params=None,
    ) -> tuple[UType, FloatArray, IntArray, PhantomSamples]:
        result, _ = self._sample_chain(
            key, log_L_constraint, seed_point, None, None, model=model, args=args, params=params
        )
        return result

    def _sample_chain(
        self, key: jax.Array, log_L_constraint: FloatArray, seed_point: SeedPoint,
        context: DirectionContext | None, seed_id: IntArray | None, *, model: Model, args, params,
        batch: EvaluationBatch = SCALAR,
    ) -> tuple[tuple[UType, FloatArray, IntArray, PhantomSamples], ReflectionStats | None]:
        point, unravel = batch.flatten_points(seed_point.U0)
        # Direct calls lack the runner's resolved configuration. The flattened
        # seed size is static even when the chain is traced under vmap.
        dimension = point.shape[-1]
        num_cycles = self._cycle_count(dimension)
        if self.num_phantom_samples >= num_cycles:
            raise ValueError("num_phantom_samples must exclude the final cycle.")
        settings = None if context is None else context.reflection
        scale = None
        if settings is not None and self.adapt_velocity:
            scale = settings.velocity_scale.astype(point.dtype)

        def likelihood(x):
            return model.log_likelihood(unravel(x), args=args, params=params)

        gradient = jax.grad(likelihood)

        @batch.per_chain
        def schedule(key):
            return reflection_schedule(self, key, dimension, num_cycles, settings)

        @batch.per_chain
        def cycle_inputs(cycle_key, level):
            return reflection_inputs(self, cycle_key, level, dimension, point.dtype, settings)

        @batch.per_chain
        def direction(key, axis):
            return reflection_direction(self, key, axis, dimension, point.dtype)

        def chord(current, inputs):
            x, _, calls = current
            proposal_key, v = direction(*inputs)
            y, log_l, cost = _new_proposal(
                proposal_key, TreeField(x), TreeField(v), log_L_constraint,
                likelihood, self._periodic, batch=batch,
            )
            return (y.tree, log_l.astype(seed_point.log_L0.dtype), calls + cost), None

        @batch.per_chain
        def finish(x, log_l, y, value, contour, level, cost, totals):
            return finish_reflection(self, x, log_l, y, value, contour, level, cost, totals)

        def cycle(carry, inputs):
            current, totals = carry
            cycle_key, chord_axes, level = inputs
            keys, velocity, step = cycle_inputs(cycle_key, level)
            (x, log_l, calls), _ = jax.lax.scan(
                chord, current, batch.scan_axes((keys, chord_axes)),
            )
            y, _ = midpoint_trajectory(
                x, velocity, step, self.num_bounces, gradient, self._periodic,
                velocity_scale=scale, batch=batch,
            )
            value = batch.evaluate(lambda u: likelihood(u).astype(log_l.dtype), y, log_l)
            calls += self.num_bounces + 1
            retained, log_l, totals = finish(
                x, log_l, y, value, log_L_constraint, level, calls - current[2], totals,
            )
            return ((retained, log_l, calls), totals), (retained, log_l)

        totals = None
        if settings is not None:
            # Only the three tuning totals survive across cycles.
            groups = (*point.shape[:-1], 3)
            totals = (
                jnp.zeros(groups, mp_policy.count_dtype),
                jnp.zeros(groups, mp_policy.count_dtype),
                jnp.zeros((*groups, dimension), mp_policy.measure_dtype),
            )
        initial = (point, seed_point.log_L0, jnp.zeros_like(log_L_constraint, mp_policy.count_dtype))
        ((x, log_l, calls), totals), (points, values) = jax.lax.scan(
            cycle, (initial, totals), batch.scan_axes(schedule(key)),
        )
        stats = None
        if settings is not None:
            stats = ReflectionStats(
                jnp.broadcast_to(settings.generation, point.shape[:-1]),
                point.astype(mp_policy.measure_dtype), *totals,
            )
        p = self.num_phantom_samples
        result = (
            batch.per_chain(unravel)(x),
            log_l,
            calls,
            PhantomSamples(
                U_samples=batch.scan_axes(jax.vmap(batch.per_chain(unravel))(points[:p])),
                log_L=batch.scan_axes(values[:p]),
                valid_mask=jnp.asarray(p > 0),
            ),
        )
        return result, stats


ReflectionSampler.register_pytree()
