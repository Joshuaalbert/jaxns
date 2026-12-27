"""Online reflection tuning from completed replacement chains."""

from __future__ import annotations

import dataclasses

import jax
from jax import numpy as jnp
from jax import random

from jaxns.mixed_precision import mp_policy
from jaxns.pytree import PureDataclassPytree
from jaxns.types import BoolArray, FloatArray, IntArray

WINDOW_CHAINS = 150
STEP_RATIO = 1.6
# Giving the newest spread estimate 70% weight biased log evidence on
# Rosenbrock relative to independent replay. See the bias study in issue #317.
VELOCITY_RATE = 0.1


@dataclasses.dataclass(frozen=True, slots=True)
class ReflectionSettings(PureDataclassPytree):
    """Frozen for the lifetime of a request, including retries."""

    step_size: FloatArray  # [] central step before randomisation
    velocity_scale: FloatArray  # [D] diagonal drift multiplier
    generation: IntArray  # [] completed updates


ReflectionSettings.register_pytree()


@dataclasses.dataclass(frozen=True, slots=True)
class ReflectionStats(PureDataclassPytree):
    """Per-chain sufficient statistics, with an extra leading axis in batches."""

    generation: IntArray  # []
    seed: FloatArray  # [D]
    count: IntArray  # [3] short, central, long
    cost: IntArray  # [3] total model evaluations, including chords
    jump: FloatArray  # [3,D] total squared displacement from reflections alone

    @classmethod
    def empty(cls, settings: ReflectionSettings, width: int) -> ReflectionStats:
        dimension = settings.velocity_scale.size
        return cls(
            generation=jnp.zeros((width,), mp_policy.count_dtype),
            seed=jnp.zeros((width, dimension), mp_policy.measure_dtype),
            count=jnp.zeros((width, 3), mp_policy.count_dtype),
            cost=jnp.zeros((width, 3), mp_policy.count_dtype),
            jump=jnp.zeros((width, 3, dimension), mp_policy.measure_dtype),
        )


ReflectionStats.register_pytree()


@dataclasses.dataclass(frozen=True, slots=True)
class ReflectionPolicy:
    """Static controls whose change invalidates a partially learned window."""

    initial_step_size: float
    adapt_step_size: bool
    adapt_velocity: bool
    num_bounces: int
    slices_per_cycle: int
    coordinate_slices: bool
    periodic: tuple[bool, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class ReflectionTuning(PureDataclassPytree):
    """Coordinator-owned state, retained across depth epochs and checkpoints."""

    policy: ReflectionPolicy
    settings: ReflectionSettings
    num_chains: IntArray  # []
    seed_sum: FloatArray  # [D] or [2,D] including the circular embedding
    seed_square_sum: FloatArray  # [D]
    count: IntArray  # [3]
    cost: IntArray  # [3]
    jump: FloatArray  # [3,D]

    @classmethod
    def flatten(cls, this):
        return cls.build_flatten(this, ["policy"])

    @classmethod
    def initial(cls, policy: ReflectionPolicy, dimension: int) -> ReflectionTuning:
        dtype = mp_policy.measure_dtype
        zero = jnp.asarray(0, mp_policy.count_dtype)
        settings = ReflectionSettings(
            jnp.asarray(policy.initial_step_size, dtype), jnp.ones(dimension, dtype), zero
        )
        return cls(
            policy=policy,
            settings=settings,
            num_chains=zero,
            seed_sum=jnp.zeros((2, dimension) if any(policy.periodic) else (dimension,), dtype),
            seed_square_sum=jnp.zeros(dimension, dtype),
            count=jnp.zeros(3, mp_policy.count_dtype),
            cost=jnp.zeros(3, mp_policy.count_dtype),
            jump=jnp.zeros((3, dimension), dtype),
        )


ReflectionTuning.register_pytree()


def squared_jump(start: FloatArray, end: FloatArray, periodic: tuple[bool, ...]) -> FloatArray:
    """Use chord lengths on a circle of circumference one at periodic seams."""
    delta = end - start
    if any(periodic):
        delta = jnp.where(jnp.asarray(periodic), jnp.sin(jnp.pi * delta) / jnp.pi, delta)
    return delta**2


def _finish_window(tuning: ReflectionTuning) -> ReflectionTuning:
    settings = tuning.settings
    n = tuning.num_chains
    square = tuning.seed_sum**2
    if any(tuning.policy.periodic):
        square = square.sum(axis=0)
    variance = jnp.maximum((tuning.seed_square_sum - square / n) / (n - 1), 1e-14)

    step = settings.step_size
    if tuning.policy.adapt_step_size:
        # Independent endpoints give a normalised squared jump of one in
        # expectation. The harmonic mean penalises directions that barely move.
        count = jnp.maximum(tuning.count, 1)
        rates = tuning.jump / (2 * count[:, None] * variance)
        score = 1 / jnp.mean(1 / jnp.maximum(rates, 1e-14), axis=1)
        score *= count / jnp.maximum(tuning.cost, 1)
        # If every trajectory was rejected, try shorter steps next time.
        winner = jnp.where(jnp.any(tuning.jump > 0), jnp.argmax(score) - 1, -1)
        factor = STEP_RATIO ** (0.5 * winner)
        initial = tuning.policy.initial_step_size
        proposal = jnp.clip(step * factor, min(1e-4, initial), max(0.12, initial))
        step = jnp.where(jnp.min(tuning.count) >= 16, proposal, step)

    speed = settings.velocity_scale
    if tuning.policy.adapt_velocity:
        # Separate relative scales from overall step size. Bound the influence
        # of a noisy or temporarily collapsed marginal, then smooth in log space.
        sd = jnp.sqrt(variance)
        target = jnp.clip(sd / jnp.median(sd), 0.125, 8.0)
        speed = jnp.exp(
            (1 - VELOCITY_RATE) * jnp.log(speed) + VELOCITY_RATE * jnp.log(target)
        )

    return dataclasses.replace(
        tuning,
        settings=ReflectionSettings(step, speed, settings.generation + 1),
        num_chains=jnp.zeros_like(n),
        seed_sum=jnp.zeros_like(tuning.seed_sum),
        seed_square_sum=jnp.zeros_like(tuning.seed_square_sum),
        count=jnp.zeros_like(tuning.count),
        cost=jnp.zeros_like(tuning.cost),
        jump=jnp.zeros_like(tuning.jump),
    )


def update_reflection_tuning(
    tuning: ReflectionTuning | None, stats: ReflectionStats | None, valid: BoolArray
) -> ReflectionTuning | None:
    """Commit one batch, updating only after a full window of non-root chains."""
    if tuning is None or stats is None:
        return tuning
    # A worker can finish an older request after the coordinator has moved
    # on. Keep its sample, but never credit its jumps to the new step sizes.
    valid = valid & (stats.generation == tuning.settings.generation)
    mask = valid[:, None]
    seed = stats.seed
    if any(tuning.policy.periodic):
        # Sum both component variances for periodic coordinates. This gives
        # the same distance convention as squared_jump, even across the seam.
        angle = 2 * jnp.pi * seed
        periodic = jnp.asarray(tuning.policy.periodic)
        seed = jnp.stack(
            (
                jnp.where(periodic, jnp.sin(angle) / (2 * jnp.pi), seed),
                jnp.where(periodic, jnp.cos(angle) / (2 * jnp.pi), 0.0),
            ),
            axis=1,
        )
        seed = jnp.where(mask[:, :, None], seed, 0.0)
        squares = (seed**2).sum(axis=1)
    else:
        seed = jnp.where(mask, seed, 0.0)
        squares = seed**2
    tuning = dataclasses.replace(
        tuning,
        num_chains=tuning.num_chains + valid.sum(dtype=mp_policy.count_dtype),
        seed_sum=tuning.seed_sum + seed.sum(axis=0),
        seed_square_sum=tuning.seed_square_sum + squares.sum(axis=0),
        count=tuning.count + jnp.where(mask, stats.count, 0).sum(axis=0),
        cost=tuning.cost + jnp.where(mask, stats.cost, 0).sum(axis=0),
        jump=tuning.jump + jnp.where(mask[:, :, None], stats.jump, 0.0).sum(axis=0),
    )
    return jax.lax.cond(tuning.num_chains >= WINDOW_CHAINS, _finish_window, lambda t: t, tuning)


def reflection_schedule(self, key, dimension, num_cycles, settings):
    # Keep velocity, coordinate order and adaptation on independent
    # streams. Packing evaluations must never change a chain's keys.
    levels = None
    if settings is not None and self.adapt_step_size:
        levels = random.randint(random.fold_in(key, 0x73746570), (num_cycles,), 0, 3)
    axes = None
    if self.coordinate_slices:
        count = num_cycles * self.slices_per_cycle
        sweeps = (count + dimension - 1) // dimension
        order_keys = random.split(random.fold_in(key, 0x61786573), sweeps)
        order = jax.vmap(lambda k: random.permutation(k, dimension))(order_keys)
        axes = order.reshape(-1)[:count].reshape(num_cycles, self.slices_per_cycle)
    return random.split(key, num_cycles), axes, levels


def reflection_inputs(self, cycle_key, level, dimension, dtype, settings):
    slice_key, velocity_key, time_key = random.split(cycle_key, 3)
    velocity = random.normal(velocity_key, (dimension,), dtype=dtype)
    step = self.step_size
    if level is not None:
        ratio = jnp.asarray(STEP_RATIO, dtype)
        step = settings.step_size.astype(dtype) * ratio ** (level - 1)
    step *= random.uniform(time_key, dtype=dtype, minval=0.8, maxval=1.2)
    return random.split(slice_key, self.slices_per_cycle), velocity, step


def reflection_direction(self, key, axis, dimension, dtype):
    direction_key, proposal_key = random.split(key)
    if self.coordinate_slices:
        # A single stiff axis otherwise limits every dense chord.
        v = jax.nn.one_hot(axis, dimension, dtype=dtype)
    else:
        v = random.normal(direction_key, (dimension,), dtype=dtype)
        v = v / jnp.linalg.norm(v)
    return proposal_key, v


def finish_reflection(self, x, log_l, y, value, contour, level, cost, totals):
    # The endpoint alone enters MH, even if a midpoint crossed the
    # contour. A rejected trajectory contributes zero displacement.
    accept = jnp.isfinite(value) & (value > contour)
    retained = jnp.where(accept, y, x)
    if level is not None:
        tag = jax.nn.one_hot(level, 3, dtype=mp_policy.count_dtype)
        counts, costs, jumps = totals
        totals = (
            counts + tag,
            costs + tag * cost,
            jumps + tag[:, None] * squared_jump(x, retained, self._periodic),
        )
    return retained, jnp.where(accept, value, log_l), totals
