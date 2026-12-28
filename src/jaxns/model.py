import dataclasses
import inspect
import pickle
from collections.abc import Callable
from functools import partial
from types import FunctionType
from typing import Any, NamedTuple

import jax
import numpy as np
from jax import numpy as jnp
from jax.typing import DTypeLike
from jaxctx import CtxParams, transform
from jaxctx.context import TransformedFn

from jaxns.logging import jaxns_logger
from jaxns.pytree import PureDataclassPytree
from jaxns.types import FloatArray, PRNGKey, UType, XType

__all__ = [
    'Model'
]


class PriorMetadata(NamedTuple):
    """Static sampler inputs discovered together during model initialisation."""

    periodic: tuple[bool, ...]
    output_dtypes: tuple[tuple[str, np.dtype], ...]


@dataclasses.dataclass(slots=True, frozen=True)
class Model(PureDataclassPytree):
    """
    Represents a Bayesian model in terms of a generative prior, and likelihood function.

    Plain functions and ``functools.partial`` are supported. JIT wrappers are
    unwrapped before the JAXCTX transformation so prior realisations belong to
    the active model context. Prefer an unwrapped function: JAXNS compiles the
    transformed sampling and likelihood programs itself.

    Args:
        prior_model: Function that realises priors and returns a scalar log likelihood.
        base_dtype: Precision of unit-cube coordinates and unconstrained parameters.
            Defaults to ``jnp.float32``. Enable JAX x64 before requesting ``jnp.float64``.
            Priors and likelihood operations control their own output dtypes.
    """
    prior_model: Callable
    base_dtype: DTypeLike = dataclasses.field(default=jnp.float32, kw_only=True)

    def __post_init__(self):
        try:
            dtype = np.dtype(self.base_dtype)
        except (TypeError, ValueError) as exc:
            raise TypeError("base_dtype must be float32 or float64.") from exc
        if self.base_dtype is None or dtype not in (np.float32, np.float64):
            raise TypeError(f"base_dtype must be float32 or float64, got {self.base_dtype}.")
        # JAXCTX canonicalizes float64 to float32 when x64 is disabled. A
        # precision request must never silently produce a lower precision run.
        if jax.dtypes.canonicalize_dtype(dtype) != dtype:
            raise ValueError("Enable jax_enable_x64 before using base_dtype=float64.")
        object.__setattr__(self, 'base_dtype', dtype)
        if isinstance(self.prior_model, _HashableCallable):
            return
        object.__setattr__(self, 'prior_model', _HashableCallable(self.prior_model))

    @classmethod
    def flatten(cls, this) -> tuple[list[Any], tuple[Any, ...]]:
        # Two models using the same function can require different JAX traces.
        return cls.build_flatten(this, ['prior_model', 'base_dtype'])

    @classmethod
    def unflatten(cls, aux_data: tuple[Any, ...], children: list[Any]):
        return cls.build_unflatten(aux_data, children)

    def _transform(self) -> TransformedFn:
        """Use one coordinate dtype for every JAXCTX init and apply."""
        return transform(self.prior_model, base_dtype=self.base_dtype)

    def U_ndims(self, args=(), params=None) -> int:
        """
        Get the number of dimensions in flattened U-space.
        Will cause a problem if traced.

        Args:
            args: additional arguments for the model
            params: parameters of the model

        Returns:
            the number of dimensions in flattened U-space
        """
        return int(_U_ndims(self, args=args, params=params))

    def _prior_metadata(
            self,
            args=(),
            params=None,
    ) -> PriorMetadata:
        """Return cube topology and named prior output types in one trace.

        JAXCTX owns the scoped topology declaration. JAXNS expands each
        whole-prior declaration once because constrained sampling operates on
        scalar U-space directions rather than named prior variables.

        Args:
            args: Additional arguments for the model.
            params: Parameters of the model.

        Returns:
            Periodic flags in flattened U order and scoped X dtypes.
        """
        return _resolve_prior_metadata(
            self,
            args=args,
            params=params,
        )

    def sample_U(self, key: PRNGKey, args=(), params=None) -> UType:
        """
        Sample uniformly from the prior in U-space.

        Args:
            key: PRNGKey
            args: additional arguments for the sampling function
            params: parameters of the model

        Returns:
            U-space sample
        """
        return _sample_U(self, key, args=args, params=params)

    def init_params(self, key: PRNGKey, args=(), params=None):
        """
        Initialize the parameters of the model.

        Args:
            key: PRNGKey
            args: additional arguments for the sampling function
            params: parameters of the model

        Returns:
            initialized parameters
        """
        # The model is part of the transformed program identity. Forward it
        # explicitly so runtime args and an optional parameter initialisation
        # can stay outside the prior-model closure.
        return _init_params(self, key, args=args, params=params)

    def transform_to_X(self, U: UType, args=(), params=None) -> XType:
        """
        Compute the X-space sample corresponding to the U-space sample.

        Args:
            U: The U-space sample
            args: args for the model
            params: params of th emodel

        Returns:
            X-space sample
        """
        return _transform_to_X(self, U, args=args, params=params)

    def log_likelihood(self, U: UType, args=(), params=None) -> FloatArray:
        """
        Compute the log-likelihood, mapping NaN to zero likelihood (-inf).

        Run ``sanity_check`` before sampling to diagnose raw NaN outputs.

        Args:
            U: U-space sample
            args: additional arguments for the likelihood function
            params: parameters of the model

        Returns:
            log likelihood at the sample
        """
        return _log_likelihood(self, U, args=args, params=params)

    def log_prior(self, U: UType, args=(), params=None) -> FloatArray:
        """
        Computes the log-probability of the prior.

        Args:
            U: The U-space sample
            args: additional arguments for the prior function
            params: parameters of the model

        Returns:
            the log probability of prior
        """
        return _log_prior(self, U, args=args, params=params)

    def log_joint(self, U: UType, args=(), params=None) -> FloatArray:
        """
        Compute the log joint with NaN likelihoods mapped to zero likelihood.

        Args:
            U: The U-space sample
            args: additional arguments for the joint function
            params: parameters of the model

        Returns:
            the log joint probability of the model
        """
        return _log_joint(self, U, args=args, params=params)

    def sanity_check(
            self,
            key: PRNGKey,
            args=(),
            params=None,
            num_samples: int = 100,
    ) -> None:
        """Check sampled prior states for invalid model outputs.

        Recommended before sampling. This checks raw model outputs, before
        normal likelihood evaluation maps NaN to -inf, and reports NaN and
        positive infinity as errors. An explicit -inf is valid zero likelihood.
        A finite set of checked points cannot certify the whole prior domain.

        Args:
            key: PRNGKey
            args: additional arguments for the sanity check
            params: parameters of the model
            num_samples: Number of independent prior samples to check.

        Raises:
            ValueError: If ``num_samples`` is not positive, a transformed
                prior value is non-finite, or a likelihood is non-scalar,
                NaN, or positive infinity.
        """
        if num_samples <= 0:
            raise ValueError("num_samples must be positive.")

        jaxns_logger.info("Sanity check...")
        keys = jax.random.split(key, num_samples)
        u_samples, x_samples, log_likelihoods = (
            _sample_sanity_check_outputs(
                self,
                keys,
                args=args,
                params=params,
            )
        )
        jax.block_until_ready((x_samples, log_likelihoods))

        invalid_x = np.zeros(num_samples, dtype=bool)
        for leaf in jax.tree.leaves(x_samples):
            values = np.asarray(leaf)
            # The leading dimension is the sampled-prior axis introduced by
            # vmap. Collapse only the value axes so the reported index still
            # identifies the complete offending model state.
            finite_per_sample = np.all(
                np.isfinite(values).reshape(num_samples, -1),
                axis=1,
            )
            invalid_x |= np.logical_not(finite_per_sample)

        likelihood_values = np.asarray(log_likelihoods)
        invalid_likelihood = np.logical_or(
            np.isnan(likelihood_values),
            np.isposinf(likelihood_values),
        )
        invalid = np.logical_or(invalid_x, invalid_likelihood)
        if np.any(invalid):
            sample_index = int(np.flatnonzero(invalid)[0])
            u_sample = jax.tree.map(
                lambda value: value[sample_index],
                u_samples,
            )
            x_sample = jax.tree.map(
                lambda value: value[sample_index],
                x_samples,
            )
            raise ValueError(
                "Model sanity check found an invalid prior sample at index "
                f"{sample_index}:\n{u_sample} -> {x_sample}\n"
                f"log_likelihood: {likelihood_values[sample_index]}"
            )
        jaxns_logger.info("Sanity check passed")


Model.register_pytree()


def _freeze_callable_identity(value):
    if isinstance(value, dict):
        return ('dict', tuple(sorted((_freeze_callable_identity(key), _freeze_callable_identity(val))
                                     for key, val in value.items())))
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(_freeze_callable_identity(item) for item in value))
    if isinstance(value, set):
        return ('set', tuple(sorted(_freeze_callable_identity(item) for item in value)))
    if dataclasses.is_dataclass(value):
        return (
            'dataclass',
            value.__class__.__module__,
            value.__class__.__qualname__,
            tuple((field.name, _freeze_callable_identity(getattr(value, field.name)))
                  for field in dataclasses.fields(value))
        )
    try:
        hash(value)
    except TypeError:
        try:
            return ('pickle', pickle.dumps(value))
        except (pickle.PickleError, AttributeError, TypeError):
            return ('repr', type(value).__module__, type(value).__qualname__, repr(value))
    return value


@dataclasses.dataclass(frozen=True, slots=True)
class _HashableCallable:
    """
    Wraps a prior-model callable with content-based identity for JAX JIT caching.

    JAX treats the Model as a pytree and the prior model as static auxiliary
    data, so cache hits depend on a stable hash/equality relation for this
    callable. Plain function identity would make equivalent reconstructed
    callables look different to the JIT cache.
    """
    fn: Callable
    fingerprint: tuple[Any, ...] = dataclasses.field(init=False, repr=False)

    def __post_init__(self):
        # Stop at ordinary functions: a Python decorator may change the model's
        # likelihood, so stripping functools.wraps metadata would change science.
        fn = inspect.unwrap(
            self.fn, stop=lambda wrapped: type(wrapped) in (FunctionType, partial),
        )
        if type(fn) is partial:
            wrapped = _HashableCallable(fn.func)
            object.__setattr__(self, 'fn', partial(wrapped.fn, *fn.args, **fn.keywords))
            object.__setattr__(self, 'fingerprint', (
                'partial', wrapped.fingerprint,
                _freeze_callable_identity(fn.args),
                _freeze_callable_identity(fn.keywords),
            ))
            return
        if type(fn) is not FunctionType:
            raise TypeError(
                "prior_model must be a Python function, functools.partial, "
                "or a JIT-wrapped function."
            )
        # Prior.realise mutates the active tracing context. Unwrap before that
        # transformation, not just for hashing, or a cached inner JIT could
        # reuse a trace without collecting the current run's prior variables.
        object.__setattr__(self, 'fn', fn)
        closure = fn.__closure__ or ()
        code = fn.__code__
        fingerprint = (
            fn.__module__,
            fn.__qualname__,
            code.co_code,
            code.co_consts,
            code.co_names,
            code.co_varnames,
            _freeze_callable_identity(fn.__defaults__),
            _freeze_callable_identity(fn.__kwdefaults__),
            tuple(_freeze_callable_identity(cell.cell_contents) for cell in closure),
        )
        object.__setattr__(self, 'fingerprint', fingerprint)

    def __call__(self, *args, **kwargs):
        return self.fn(*args, **kwargs)

    def __hash__(self):
        return hash(self.fingerprint)

    def __eq__(self, other):
        if not isinstance(other, _HashableCallable):
            return False
        return self.fingerprint == other.fingerprint


def _make_model_collections(*, params, U: UType | None = None) -> dict[str, CtxParams]:
    if params is None:
        params = CtxParams()
    collections = {
        'params': params,
        'X': CtxParams(),
        'log_prob': CtxParams(),
    }
    if U is not None:
        collections['U'] = U
    else:
        collections['U'] = CtxParams()
    return collections


def _U_ndims(self: Model, args=(), params=None) -> int:
    u_example = jax.eval_shape(self.sample_U, jax.random.PRNGKey(0), args=args, params=params)
    U_ndims = sum(np.prod(x.shape) for x in jax.tree.leaves(u_example))
    return int(U_ndims)


def _resolve_prior_metadata(
        self: Model,
        args=(),
        params=None,
) -> PriorMetadata:
    # Prior metadata is static. Shape evaluation discovers it without
    # performing a scientific likelihood evaluation or placing masks on a
    # device. This happens once while the runner configures its sampler.
    def initialise(model_args, model_params):
        init_return = self._transform().init(
            {
                'params': jax.random.PRNGKey(0),
                'U': jax.random.PRNGKey(1),
            },
            _make_model_collections(params=model_params),
            *model_args,
        )
        return init_return

    init_return = jax.eval_shape(initialise, args, params)
    U = init_return.collections['U']
    # [...] each Boolean leaf has the shape of its corresponding U leaf.
    periodic = jax.tree.map(
        lambda value: np.zeros(value.shape, dtype=np.bool_),
        U,
    )
    periodic_dict = periodic.to_dict()
    for entry in init_return.meta.periodic:
        if entry.collection != 'U':
            continue
        node = periodic_dict
        for scope in entry.scope:
            node = node[scope]
        node[entry.name] = np.full(
            entry.base_shape,
            entry.periodic,
            dtype=np.bool_,
        )

    # [D] immutable scalar geometry used as JAX static auxiliary data.
    flattened = tuple(
        bool(value)
        for leaf in jax.tree.leaves(periodic)
        for value in np.ravel(leaf)
    )
    # A continuous U can produce a discrete X. Inspect realised outputs,
    # without evaluating the model again or assuming one scalar per prior.
    output_dtypes = tuple(
        (name, value.dtype) for name, value in init_return.collections['X'].iter_items()
    )
    return PriorMetadata(flattened, output_dtypes)


@partial(jax.jit, inline=True)
def _sample_U(self: Model, key: PRNGKey, args=(), params=None) -> UType:
    u_key, params_key = jax.random.split(key, 2)
    # JAXCTX takes runtime model arguments after its two control arguments.
    # Passing these controls by keyword would let the expanded model args bind
    # them positionally and fail as soon as a model accepts explicit data.
    init_return = self._transform().init(
        {'params': params_key, 'U': u_key},
        _make_model_collections(params=params),
        *args,
    )
    return init_return.collections['U']


@partial(jax.jit)
def _sample_sanity_check_outputs(
        self: Model,
        keys: PRNGKey,
        args=(),
        params=None,
):
    """Sample and evaluate each diagnostic state in one compiled program."""

    def sample_and_evaluate(key):
        U = _sample_U(self, key, args=args, params=params)
        # The transformed values and likelihood share one prior-model apply.
        # Keeping that work together avoids tracing and executing the model a
        # second time solely to diagnose the state that produced a bad value.
        # Read the raw output here: log_likelihood maps NaN to -inf, which
        # would hide the invalid evaluation this diagnostic must report.
        apply_return = self._transform().apply(
            None,
            _make_model_collections(params=params, U=U),
            *args,
        )
        likelihood_shape = jnp.shape(apply_return.fn_val)
        if likelihood_shape != ():
            raise ValueError(
                "Model prior_model must return a scalar log likelihood, got "
                f"shape {likelihood_shape}."
            )
        return U, apply_return.collections['X'], apply_return.fn_val

    return jax.vmap(sample_and_evaluate)(keys)


@partial(jax.jit, inline=True)
def _init_params(self: Model, key: PRNGKey, args=(), params=None) -> CtxParams:
    u_key, params_key = jax.random.split(key, 2)
    init_return = self._transform().init(
        {'params': params_key, 'U': u_key},
        _make_model_collections(params=params),
        *args,
    )
    return init_return.collections['params']


@partial(jax.jit, inline=True)
def _transform_to_X(self: Model, U: UType, args=(), params=None) -> XType:
    apply_return = self._transform().apply(
        None,
        _make_model_collections(params=params, U=U),
        *args,
    )
    return apply_return.collections['X']


@partial(jax.jit, inline=True)
def _log_likelihood(self: Model, U: UType, args=(), params=None) -> FloatArray:
    apply_return = self._transform().apply(
        None,
        _make_model_collections(params=params, U=U),
        *args,
    )
    log_likelihood = apply_return.fn_val
    # Own the policy here so every sampling path, including worker evaluations
    # and later constrained proposals, sees zero likelihood for a NaN output.
    return jnp.where(jnp.isnan(log_likelihood), -jnp.inf, log_likelihood)


@partial(jax.jit, inline=True)
def _log_prior(self: Model, U: UType, args=(), params=None) -> FloatArray:
    apply_return = self._transform().apply(
        None,
        _make_model_collections(params=params, U=U),
        *args,
    )
    log_prob_collection = apply_return.collections.get('log_prob', None)
    if log_prob_collection is None:
        raise ValueError("No log prior found in the model. Expected 'log_prior' collection.")
    log_prior = jax.tree.leaves(log_prob_collection)
    if len(log_prior) == 0:
        raise ValueError("No log prior found in the model. Ensure the prior model is correctly defined.")
    else:
        return sum(log_prior[1:], log_prior[0])


@partial(jax.jit, inline=True)
def _log_joint(self: Model, U: UType, args=(), params=None) -> FloatArray:
    return self.log_prior(U, args, params) + self.log_likelihood(U, args, params)
