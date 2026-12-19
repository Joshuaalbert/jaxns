import dataclasses
from functools import partial
from typing import TYPE_CHECKING

import jax.random
import jax.tree
import numpy as np
from jax import numpy as jnp
from jaxctx import CtxParams

from jaxns.algorithm.race_tree import LikelihoodOrder, build_block_state
from jaxns.algorithm.scheduler import ThreadSchedule
from jaxns.log_semiring import LogSpace, normalise_log_space
from jaxns.mixed_precision import mp_policy
from jaxns.model import Model
from jaxns.pytree import PureDataclassPytree
from jaxns.results import BlockData, NestedSamplerResults
from jaxns.samples import Samples, UType
from jaxns.sampling.covariance import ContourCovariance, DirectionContext
from jaxns.sampling.reflection import ReflectionTuning
from jaxns.shrinkage.classic import (
    classic_dirichlet_concentrations,
    dirichlet_probability_means,
    expected_evidence_summary,
    expected_log_posterior_weights,
    validate_lineage_capacity,
)
from jaxns.shrinkage.phantom import EvidenceSamples
from jaxns.stats_utils import effective_sample_size_kish
from jaxns.types import BoolArray, FloatArray, IntArray

if TYPE_CHECKING:
    from jaxns.constrained_sampler import AbstractSampler


@dataclasses.dataclass(slots=True, frozen=True)
class State(PureDataclassPytree):
    root_out_degree: IntArray  # []
    samples: Samples
    num_samples: IntArray  # []

    log_L_supremum: FloatArray  # [] maximum likelihood seen so far
    U_supremum: UType  # [...] one point in the unit-hypercube pytree

    termination_reason: IntArray  # [] zero or a hard-stop reason code

    model: Model
    args: tuple = ()
    params: CtxParams | None = None
    goal_loop_iter: IntArray = dataclasses.field(  # []
        default_factory=lambda: jnp.asarray(0, mp_policy.count_dtype)
    )
    # Allocation targets may advance several times inside one expected-depth
    # traversal (for example, to resolve a terminal plateau) without exposing
    # an intermediate state to the user goal.
    allocation_loop_iter: IntArray = dataclasses.field(  # []
        default_factory=lambda: jnp.asarray(0, mp_policy.count_dtype)
    )
    depth_loop_iter: IntArray = dataclasses.field(  # []
        default_factory=lambda: jnp.asarray(0, mp_policy.count_dtype)
    )
    likelihood_order: LikelihoodOrder | None = None
    random_key: jax.Array | None = None  # [2]
    # While growth interrupts a depth epoch, this preserves the already-split
    # key for the next Python goal boundary.
    goal_key: jax.Array | None = None  # [2]
    needs_growth: BoolArray = dataclasses.field(  # []
        default_factory=lambda: jnp.asarray(False, mp_policy.bool_dtype)
    )
    # True only at a Python goal boundary after the expected-depth cut is met.
    # Filling one allocation target without reaching that cut advances
    # allocation_loop_iter internally and remains invisible to the user goal.
    depth_reached: BoolArray = dataclasses.field(  # []
        default_factory=lambda: jnp.asarray(False, mp_policy.bool_dtype)
    )
    # A frozen schedule is present only while one planning round is incomplete.
    # It makes storage growth and checkpoint resume transparent without adding
    # parent identities to scientific samples or results.
    scheduler_data: ThreadSchedule | None = None
    covariance_data: ContourCovariance | None = None
    reflection_tuning: ReflectionTuning | None = None

    @classmethod
    def unflatten(cls, aux_data, children):
        # Older v3 checkpoints store the retired GMM fit separately from the
        # scientific race. Their samples remain valid when choosing a new kernel.
        fields = children[0]
        if "sampler_data" in fields:
            fields = fields.copy()
            del fields["sampler_data"]
            children = [fields]
        return cls.build_unflatten(aux_data, children)

    def direction_context(self, sampler: "AbstractSampler") -> DirectionContext | None:
        """Freeze geometry at dispatch, before any replacement in this batch."""
        if self.reflection_tuning is not None:
            return DirectionContext(reflection=self.reflection_tuning.settings)
        return sampler.direction_context(self.covariance_data, self.log_L_supremum)

    def with_sampler_geometry(self, sampler: "AbstractSampler", dimension: int) -> "State":
        """Preserve a compatible fit across resume, or initialise the selected policy."""
        tuning = sampler.initialise_reflection(dimension)
        if tuning is not None:
            if (
                self.reflection_tuning is not None
                and self.reflection_tuning.policy == tuning.policy
                and self.reflection_tuning.settings.velocity_scale.size == dimension
            ):
                return self
            return dataclasses.replace(self, reflection_tuning=tuning, covariance_data=None)
        desired = sampler.initialise_covariance(dimension)
        if self.reflection_tuning is not None:
            return dataclasses.replace(self, reflection_tuning=None, covariance_data=desired)
        if desired is None and self.covariance_data is None:
            return self
        if desired is None or self.covariance_data is None:
            return dataclasses.replace(self, covariance_data=desired)
        if self.covariance_data.context.crossfit_cholesky is None:
            # The experimental single-factor fit included the chain's own seed.
            # Refit on the next dispatch while preserving the previous race.
            return dataclasses.replace(self, covariance_data=desired)
        if (desired.context.donors is None) != (self.covariance_data.context.donors is None):
            return dataclasses.replace(self, covariance_data=desired)
        return self

    def merge(self, other: 'State') -> 'State':
        """Merge independent runs of the same model at a Python boundary.

        This is a static operation, outside JIT or other JAX transformations.
        Input values are transferred to NumPy for compatibility checks and
        only valid sample prefixes are retained. Model inputs must agree.

        Args:
            other: Independent state with the same model, args, and params.

        Returns:
            A compact state containing both runs' samples.
        """
        return _merge(self, other)

    def determine_parent_graph(self) -> np.ndarray:
        """
        Reconstruct one compatible parent graph from likelihoods and out-degrees.

        The graph is an optional derived view for inspection. Parent indices
        are not persistent state and are not needed for evidence calculation.
        Reconstruction runs on the host. Within an equal-likelihood block,
        the original parent identity is not identifiable, so any compatible
        assignment is returned. Indices refer to the stored sample order.

        Returns:
            NumPy array [num_samples, 2] of (parent_idx, child_idx) edges.
            A sentinel child has parent_idx = -1.
        """
        return _determine_parent_graph(self)

    def ensure_consistency(self):
        """
        Ensures the parent graph is consistent with the out-degrees, and that every non-root has a replacement child.

        Raises:
            AssertionError: if the parent graph is not consistent with the out-degrees, or if any non-root sample does not have a replacement child.
        """
        return _ensure_consistency(self)

    @property
    def expected_log_Z_mean(self) -> FloatArray:
        """Return the deterministic block-moment estimate of ``E[log Z]``.

        This goal-loop view uses only the immutable race-tree fields already
        maintained by the core. It intentionally avoids constructing the
        transformed samples and posterior arrays owned by :meth:`to_result`.
        """
        mean, _ = _expected_evidence_scalars(self)
        return mean

    @property
    def expected_log_Z_uncert(self) -> FloatArray:
        """Return the deterministic block-moment uncertainty approximation.

        The final user-facing uncertainty may instead be sampled with
        :meth:`sample_evidence`; this scalar exists for inexpensive Python
        goal conditions between compiled depth epochs.
        """
        _, uncertainty = _expected_evidence_scalars(self)
        return uncertainty

    @property
    def total_num_likelihood_evaluations(self) -> IntArray:
        """Return the logical likelihood work from valid classic rows only."""
        return _total_likelihood_evaluations(self)

    def sample_evidence(
            self,
            num_samples: int,
            *,
            phantom_conditioning: bool = False,
            key: jax.Array,
            num_phantoms: int | None = None,
            batch_size: int | None = None,
            C_min: float = 20,
            diagnostics: bool = False,
    ) -> EvidenceSamples:
        """Draw final evidence samples from this immutable state.

        This is a thin state-level forwarder to the same result implementation
        used after a run. Classic conditioning is the default. Phantom
        conditioning is opt-in and never changes the expectation-based
        summaries used by the goal condition.

        Args:
            num_samples: Number of evidence draws.
            phantom_conditioning: Whether to condition on retained phantom
                clusters. False uses only the classic race.
            key: Explicit JAX random key.
            num_phantoms: Number of retained states to use from the start of
                each phantom cluster. ``None`` uses every saved state.
            batch_size: Maximum simultaneous evidence draws. ``None`` uses
                the bounded result-level default.
            C_min: Minimum participating-cluster Kish count.
            diagnostics: Whether to retain full per-draw, per-block arrays.

        Returns:
            The evidence ensemble and its block-aligned summaries.
        """
        return self.to_result().trim().sample_evidence(
            num_samples=num_samples,
            phantom_conditioning=phantom_conditioning,
            key=key,
            num_phantoms=num_phantoms,
            batch_size=batch_size,
            C_min=C_min,
            diagnostics=diagnostics,
        )

    def to_result(self: "State") -> NestedSamplerResults:
        """Convert this state to user-facing samples and diagnostics.

        Returns:
            Immutable nested-sampling results.
        """
        _validate_evidence_block_capacity(self)
        return _to_result(self)

    def trim(self) -> "State":
        """Return a state whose sample buffers contain only valid samples."""
        return _trim(self)

    def resize(self, max_samples: int) -> "State":
        """Return a state with larger sample-indexed buffers.

        Control status and the continuation key are preserved. The Python
        runner, which owns the resize boundary, clears ``needs_growth`` only
        immediately before it resumes the interrupted depth epoch.

        Args:
            max_samples: New physical leading dimension.

        Returns:
            A state with every sample-indexed buffer grown consistently.

        Raises:
            ValueError: If ``max_samples`` would shrink existing storage.
        """
        current_size = self.samples.log_likelihoods.shape[0]
        if max_samples < current_size:
            raise ValueError(
                "State.resize only supports growth: "
                f"current size is {current_size}, requested {max_samples}."
            )
        if max_samples == current_size:
            return self
        return dataclasses.replace(
            self,
            samples=self.samples.resize(max_samples),
            likelihood_order=(
                None
                if self.likelihood_order is None
                else self.likelihood_order.resize(max_samples)
            ),
            scheduler_data=(
                None
                if self.scheduler_data is None
                else self.scheduler_data.resize(max_samples)
            ),
        )


State.register_pytree()


def _trim(self: State) -> State:
    num_samples = int(np.asarray(self.num_samples))
    scheduler_data = self.scheduler_data
    if scheduler_data is not None:
        if bool(np.asarray(scheduler_data.active)):
            scheduler_data = scheduler_data.resize(num_samples)
        else:
            scheduler_data = None
    return dataclasses.replace(
        self,
        samples=self.samples.slice(
            jnp.asarray(0, mp_policy.index_dtype),
            num_samples,
        ),
        num_samples=jnp.asarray(num_samples, mp_policy.count_dtype),
        likelihood_order=(
            None
            if self.likelihood_order is None
            else LikelihoodOrder(
                sample_indices=self.likelihood_order.sample_indices[
                    :num_samples
                ]
            )
        ),
        scheduler_data=scheduler_data,
    )


def _validate_evidence_block_capacity(self: State) -> None:
    block_state = build_block_state(
        self.samples,
        root_out_degree=self.root_out_degree,
        num_samples=self.num_samples,
        likelihood_order=self.likelihood_order,
        validate=True,
    )
    validate_lineage_capacity(block_state)


@partial(jax.jit, inline=True)
def _expected_evidence_scalars(
        self: State,
) -> tuple[FloatArray, FloatArray]:
    """Reduce a trusted immutable core state to its two goal-loop scalars."""
    # A completed Python goal boundary has published every accepted row into
    # likelihood_order. A single-iteration capacity return can expose an
    # active frozen schedule before that merge, so its diagnostic path must
    # reconstruct an exact order rather than silently omit committed rows.
    likelihood_order = (
        self.likelihood_order
        if self.scheduler_data is None
        else None
    )
    block_state = build_block_state(
        self.samples,
        root_out_degree=self.root_out_degree,
        num_samples=self.num_samples,
        likelihood_order=likelihood_order,
    )
    concentrations = classic_dirichlet_concentrations(block_state)
    summary = expected_evidence_summary(block_state, concentrations)
    return summary.log_Z_mean, summary.log_Z_uncert


@partial(jax.jit, inline=True)
def _total_likelihood_evaluations(self: State) -> IntArray:
    """Sum logical work without materialising a complete Results object."""
    sample_slots = jnp.arange(  # [N]
        self.samples.num_likelihood_evaluations.shape[0],
        dtype=mp_policy.index_dtype,
    )
    valid = sample_slots < self.num_samples  # [N]
    return jnp.sum(
        jnp.where(
            valid,
            self.samples.num_likelihood_evaluations,
            jnp.asarray(0, mp_policy.count_dtype),
        ),
        dtype=mp_policy.count_dtype,
    )


@partial(jax.jit, inline=True)
def _to_result(self: State) -> NestedSamplerResults:
    max_samples = self.samples.log_likelihoods.shape[0]
    if self.samples.phantom_samples.valid_mask.shape != (max_samples,):
        raise ValueError("Phantom validity must have one scalar per stored sample.")
    total_num_samples = self.num_samples.astype(mp_policy.count_dtype)
    sample_mask = jnp.arange(max_samples) < total_num_samples
    log_L = self.samples.log_likelihoods
    block_state = build_block_state(
        self.samples,
        root_out_degree=self.root_out_degree,
        num_samples=self.num_samples,
        likelihood_order=self.likelihood_order,
    )
    concentrations = classic_dirichlet_concentrations(block_state)
    evidence_summary = expected_evidence_summary(block_state, concentrations)
    log_Z_mean = evidence_summary.log_Z_mean
    log_Z_uncert = evidence_summary.log_Z_uncert
    log_dp = expected_log_posterior_weights(block_state, concentrations)
    log_dp = jnp.where(
        sample_mask,
        log_dp,
        jnp.asarray(-jnp.inf, mp_policy.measure_dtype),
    )
    dp_mean = normalise_log_space(LogSpace(log_dp))
    # ESS describes the posterior representation, so derive it only from the
    # classic posterior weights. Retained phantom states are not posterior
    # samples and therefore cannot increase this quantity.
    ess = effective_sample_size_kish(log_dp)
    # E[log(L) - log(Z)]
    log_l_for_h = jnp.where(
        jnp.isneginf(dp_mean.log_abs_val),
        0.0,
        self.samples.log_likelihoods,
    )
    H_mean = (
        (dp_mean * LogSpace.from_signed_value(log_l_for_h)).sum().value
        - log_Z_mean
    )
    U_samples = self.samples.U_samples
    X_samples = jax.vmap(
        lambda u: self.model.transform_to_X(
            u,
            args=self.args,
            params=self.params,
        )
    )(U_samples)
    X_samples = jax.tree.map(
        lambda x: jnp.where(
            sample_mask.reshape([-1] + [1] * (len(x.shape) - 1)),
            x,
            0.0,
        ),
        X_samples,
    )
    log_X_mean = jnp.where(sample_mask, evidence_summary.log_X_mean, -jnp.inf)
    log_posterior_density = log_L + jax.vmap(
        lambda u: self.model.log_prior(
            u,
            args=self.args,
            params=self.params,
        )
    )(U_samples) - log_Z_mean
    log_posterior_density = jnp.where(sample_mask, log_posterior_density, -jnp.inf)
    # Physical storage tail rows may contain ignored scheduler work or stale
    # overwritten batches. They are not classic samples and must contribute
    # neither a per-sample logical count nor the user-facing total.
    num_likelihood_evaluations_per_sample = (
        jnp.where(
            sample_mask,
            self.samples.num_likelihood_evaluations,
            jnp.asarray(0, mp_policy.count_dtype),
        ).astype(mp_policy.count_dtype)
    )
    # Phantom validity follows the same logical sample prefix; ignored static
    # lanes cannot create user-visible clusters merely because their storage
    # rows still contain a shaped phantom buffer.
    phantom_valid_mask = (
        self.samples.phantom_samples.valid_mask
        & sample_mask
    )
    num_phantom = self.samples.phantom_samples.log_L.shape[-1]
    total_phantom_samples = (
        jnp.sum(phantom_valid_mask, dtype=mp_policy.count_dtype) * num_phantom
    )
    total_num_likelihood_evaluations = jnp.sum(num_likelihood_evaluations_per_sample)
    log_efficiency = jnp.log(total_num_samples) - jnp.log(total_num_likelihood_evaluations)
    log_L_constraints = self.samples.log_L_constraints
    log_L_phantom = self.samples.phantom_samples.log_L
    # A completed chain contributes its entire retained prefix or none of it.
    valid_phantom = phantom_valid_mask & (num_phantom > 0)
    block_p_gt_mean, block_p_eq_mean, _ = dirichlet_probability_means(concentrations)

    X_supremum = self.model.transform_to_X(self.U_supremum, args=self.args, params=self.params)
    map_idx = jnp.argmax(log_posterior_density)
    log_L_map = log_L[map_idx]
    U_map = jax.tree.map(lambda u: u[map_idx], U_samples)
    X_map = jax.tree.map(lambda x: x[map_idx], X_samples)
    return NestedSamplerResults(
        U_samples=U_samples,
        X_samples=X_samples,
        log_L=log_L,
        log_dp=log_dp,
        log_X_mean=log_X_mean,
        log_posterior_density=log_posterior_density,
        num_likelihood_evaluations_per_sample=num_likelihood_evaluations_per_sample,
        log_Z_mean=log_Z_mean,
        log_Z_uncert=log_Z_uncert,
        ess=ess,
        H_mean=H_mean,
        total_num_samples=total_num_samples,
        total_phantom_samples=total_phantom_samples,
        total_num_likelihood_evaluations=total_num_likelihood_evaluations,
        log_efficiency=log_efficiency,
        termination_reason=self.termination_reason,
        log_L_supremum=self.log_L_supremum,
        U_supremum=self.U_supremum,
        X_supremum=X_supremum,
        log_L_map=log_L_map,
        U_map=U_map,
        X_map=X_map,
        log_L_constraints=log_L_constraints,
        log_L_phantom=log_L_phantom,
        valid_phantom=valid_phantom,
        block_data=BlockData(
            log_L=block_state.log_L_blocks,
            first_idx=block_state.block_first_idx,
            size=block_state.block_size,
            incoming_K=block_state.incoming_K,
            out_degree=block_state.block_out_degree,
            valid=block_state.valid,
            start=block_state.block_start,
            stop=block_state.block_stop,
            sample_indices=block_state.block_sample_indices,
            alpha_gt=concentrations.alpha_gt,
            alpha_eq=concentrations.alpha_eq,
            alpha_lt=concentrations.alpha_lt,
            epsilon=concentrations.epsilon,
            p_gt_mean=jnp.where(
                block_state.valid,
                block_p_gt_mean,
                jnp.nan,
            ),
            p_eq_mean=jnp.where(
                block_state.valid,
                block_p_eq_mean,
                jnp.nan,
            ),
            # Phantom count matrices are potentially large and are evaluated
            # lazily by result-level diagnostics or MC shrinkage.
        ),
    )


def _merge(self: State, other: State) -> 'State':
    for name, left, right in (
        ("model", self.model, other.model),
        ("args", self.args, other.args),
        ("params", self.params, other.params),
    ):
        if jax.tree.structure(left) != jax.tree.structure(right):
            raise ValueError(f"Cannot merge states with different {name} structures.")
        # Merging changes the scientific population and is deliberately a host
        # boundary. Matching shapes alone cannot establish a common likelihood.
        jax.tree.map(
            lambda x, y, name=name: np.testing.assert_allclose(
                np.asarray(x), np.asarray(y), rtol=0, atol=0,
                err_msg=f"Cannot merge states with different {name} values.",
            ),
            left, right,
        )
    return _merge_compact(self.trim(), other.trim())


@partial(jax.jit, inline=True)
def _merge_compact(self: State, other: State) -> State:
    termination_reason = jnp.bitwise_or(
        self.termination_reason,
        other.termination_reason,
    )
    terminal = termination_reason != 0
    needs_growth = jnp.logical_and(
        jnp.logical_not(terminal),
        jnp.logical_or(self.needs_growth, other.needs_growth),
    )
    # A merge is a completed Python-level operation. If neither input is
    # terminal nor requesting growth, the merged continuation is at a normal
    # depth boundary rather than an ambiguous all-false control state.
    depth_reached = jnp.logical_not(terminal | needs_growth)
    return State(
        root_out_degree=self.root_out_degree + other.root_out_degree,
        samples=self.samples.concat(other.samples),
        num_samples=self.num_samples + other.num_samples,
        log_L_supremum=jnp.maximum(self.log_L_supremum, other.log_L_supremum),
        U_supremum=jax.tree.map(lambda x, y: jnp.where(self.log_L_supremum >= other.log_L_supremum, x, y), self.U_supremum, other.U_supremum),
        termination_reason=termination_reason,
        model=self.model,
        args=self.args,
        params=self.params,
        goal_loop_iter=self.goal_loop_iter + other.goal_loop_iter,
        allocation_loop_iter=(
            self.allocation_loop_iter + other.allocation_loop_iter
        ),
        depth_loop_iter=self.depth_loop_iter + other.depth_loop_iter,
        # Merging changes append identities, so rebuild this optional cache on
        # first use instead of pretending either input ordering is still valid.
        likelihood_order=None,
        random_key=self.random_key,
        goal_key=self.goal_key,
        needs_growth=needs_growth,
        depth_reached=depth_reached,
        scheduler_data=None,
    )


def _determine_parent_graph(self: State):
    self.ensure_consistency()
    count = int(self.num_samples)
    likelihoods = np.asarray(self.samples.log_likelihoods[:count])
    constraints = np.asarray(self.samples.log_L_constraints[:count])
    degrees = np.r_[int(self.root_out_degree), self.samples.out_degree[:count]]
    parent_contours = np.r_[-np.inf, likelihoods]
    # Repeat only indices, not sample payloads. Each outgoing edge must match
    # one child's recorded generating contour. Stable sorting leaves sentinel
    # slots before real zero-likelihood parents, so zero arrivals use the root.
    slots = np.repeat(np.arange(-1, count), degrees)
    slots = slots[np.argsort(parent_contours[slots + 1], kind="stable")]
    children = np.lexsort((likelihoods, constraints))
    if slots.size != count or not np.array_equal(
            parent_contours[slots + 1], constraints[children],
    ):
        raise ValueError("Out-degrees cannot reproduce the recorded parent contours.")
    root = slots == -1
    if not np.all(root | (likelihoods[children] > parent_contours[slots + 1])):
        raise ValueError("No parent graph satisfies the strict likelihood contours.")
    # Return in child storage order rather than exposing the diagnostic sort.
    parents = np.empty(count, dtype=np.int64)
    parents[children] = slots
    return np.column_stack((parents, np.arange(count)))


def _ensure_consistency(self: State):
    num_samples = int(np.asarray(self.num_samples))
    max_samples = self.samples.log_likelihoods.shape[0]
    if num_samples < 0 or num_samples > max_samples:
        raise ValueError(
            f"num_samples={num_samples} is outside the available sample "
            f"range [0, {max_samples}]."
        )
    if num_samples == 0:
        return

    root_out_degree = int(np.asarray(self.root_out_degree))
    if root_out_degree <= 0:
        raise ValueError("root_out_degree must be positive for a non-empty race tree.")

    out_degree = np.asarray(self.samples.out_degree[:num_samples])
    if np.any(out_degree < 0):
        bad = np.where(out_degree < 0)[0][0]
        raise ValueError(f"Invalid race tree: out_degree[{bad}] is negative.")

    total_children = root_out_degree + int(np.sum(out_degree))
    if total_children != num_samples:
        raise ValueError(
            "Invalid race tree out-degree total: "
            f"root_out_degree + sum(out_degree) = {total_children}, "
            f"expected num_samples={num_samples}."
        )

    log_likelihoods = np.asarray(self.samples.log_likelihoods[:num_samples])
    constraints = np.asarray(self.samples.log_L_constraints[:num_samples])
    # Zero arrivals are direct prior draws from the negative sentinel.
    zero_root = np.isneginf(log_likelihoods) & np.isneginf(constraints)
    violations = (log_likelihoods <= constraints) & ~zero_root
    violations |= np.isnan(log_likelihoods) | np.isnan(constraints)
    if np.any(violations):
        bad = np.where(violations)[0][0]
        raise ValueError(
            "Strict contour violation for sample "
            f"{bad}: log_likelihood={log_likelihoods[bad]} must be greater "
            f"than log_L_constraint={constraints[bad]}."
        )

    build_block_state(
        samples=self.samples,
        root_out_degree=self.root_out_degree,
        num_samples=self.num_samples,
        validate=True,
    )
    return
