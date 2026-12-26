"""Immutable request and response schemas shared by sampler runtimes."""

from __future__ import annotations

import dataclasses

from jax import numpy as jnp

from jaxns.pytree import PureDataclassPytree
from jaxns.samples import PhantomSamples, SeedPoint
from jaxns.sampling.covariance import DirectionContext
from jaxns.sampling.reflection import ReflectionStats
from jaxns.types import BoolArray, FloatArray, IntArray, PRNGKey, UType


@dataclasses.dataclass(slots=True, frozen=True)
class LikelihoodRequest(PureDataclassPytree):
    """Unit-hypercube points whose likelihoods must run on a worker."""

    U_samples: UType  # [S, ...] unit-hypercube pytree leaves


LikelihoodRequest.register_pytree()


@dataclasses.dataclass(slots=True, frozen=True)
class LikelihoodEvaluation(PureDataclassPytree):
    """Worker-computed likelihood values aligned with one request."""

    log_likelihoods: FloatArray  # [S]


LikelihoodEvaluation.register_pytree()


@dataclasses.dataclass(slots=True, frozen=True)
class ConstrainedSampleBatch(PureDataclassPytree):
    """Fixed-width output of concurrent constrained-sampler lanes."""

    U_samples: UType  # [S, ...] unit-hypercube pytree leaves
    log_likelihoods: FloatArray  # [S]
    num_likelihood_evaluations: IntArray  # [S]
    phantom_samples: PhantomSamples  # [S, P, ...]
    reflection_stats: ReflectionStats | None = None


ConstrainedSampleBatch.register_pytree()


@dataclasses.dataclass(slots=True, frozen=True)
class ConstrainedSampleRequest(PureDataclassPytree):
    """Self-contained worker input for one constrained-sampling batch.

    The model, arguments, parameters, and sampler configuration are registered
    once per worker session. A request therefore carries only data that can
    change between batches. Keeping seed coordinates in the request also means
    an in-flight task never points back into a coordinator device buffer.
    """

    keys: PRNGKey  # [S, 2]
    valid: BoolArray  # [S]
    # Derived from transient parent indices, never stored on sample rows.
    from_root: BoolArray  # [S]
    log_L_constraints: FloatArray  # [S]
    seed_points: SeedPoint  # U0 [S, ...], log_L0 [S]
    directions: DirectionContext | None = None
    seed_ids: IntArray | None = None  # [S] select the factor fitted without this seed's group

    @classmethod
    def unflatten(cls, aux_data, children):
        fields = children[0]
        if "sampler_data" in fields:
            fields = fields.copy()
            old_fit = fields.pop("sampler_data")
            if old_fit is not None:
                raise ValueError(
                    "This pending request uses retired GMM directions. Drain it with the "
                    "version that created the checkpoint before resuming here."
                )
            children = [fields]
        return cls.build_unflatten(aux_data, children)

    def seed_id_array(self) -> IntArray:
        if self.seed_ids is None:
            return jnp.full(self.valid.shape, -1, jnp.int32)
        return self.seed_ids


ConstrainedSampleRequest.register_pytree()
