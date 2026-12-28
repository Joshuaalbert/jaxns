[![Python](https://img.shields.io/pypi/pyversions/jaxns.svg)](https://badge.fury.io/py/jaxns)
[![PyPI](https://badge.fury.io/py/jaxns.svg)](https://badge.fury.io/py/jaxns)
[![Documentation Status](https://readthedocs.org/projects/jaxns/badge/?version=latest)](https://jaxns.readthedocs.io/en/latest/?badge=latest)

Main: ![Main tests](https://github.com/JoshuaAlbert/jaxns/actions/workflows/unittests.yml/badge.svg?branch=main)

Develop: ![Develop tests](https://github.com/JoshuaAlbert/jaxns/actions/workflows/unittests.yml/badge.svg?branch=develop)

![JAXNS](https://github.com/JoshuaAlbert/jaxns/raw/main/jaxns_logo.png)

## Mission: _To make nested sampling **faster, easier, and more powerful**_

# What is JAXNS?

JAXNS is a nested-sampling library and probabilistic programming interface built
with JAX. It is intended for scientific problems that need Bayesian evidence,
weighted posterior samples, or exploration of difficult constrained priors.

JAXNS v3 implements nested sampling as a race tree with dynamic lineage
allocation.

JAXNS can:

1. Estimate the Bayesian evidence of a model or hypothesis.
2. Produce weighted or resampled posterior samples.
3. Explore degenerate, multimodal posteriors.
4. Model continuous and discrete variables.
5. Scale from a laptop to a cluster of thousands of accelerators.

JAXNS v3 is described in
[Phantom-Conditioned Nested Sampling](https://arxiv.org/abs/2609.32120)
(Albert, 2026). Read and cite this preprint for the current algorithm, phantom
conditioning, and dynamic allocation schemes.

The previous
[Phantom-Powered Nested Sampling](https://arxiv.org/abs/2312.11330) paper is
redacted. The [original JAXNS paper](https://arxiv.org/abs/2012.15286) remains
valid as a reference for JAXNS's high performance, but its description of the
algorithm is superseded by the v3 paper.

# Install

JAXNS requires Python 3.10 or later. Install the default package from PyPI:

```bash
pip install jaxns
```

The distributed runtime has two additional dependencies and is opt-in:

```bash
pip install "jaxns[distributed]"
```

For development, clone the repository and install the test and example extras:

```bash
git clone https://www.github.com/JoshuaAlbert/jaxns.git
cd jaxns
pip install -e ".[tests,examples]"
```

# Quick start

## Define a model with JAXCTX

Define Bayesian variables with `Prior(...).realise()`, return a scalar log
likelihood, and pass observations or other runtime data through `args`.

```python
import jax
from jax import numpy as jnp
from jaxns.priors import Prior
from tensorflow_probability.substrates import jax as tfp

from jaxns.model import Model

tfpd = tfp.distributions


def prior_model(predictor, observations, measurement_uncertainty):
    intercept = Prior(
        tfpd.Normal(loc=0.0, scale=1.0),
        name="intercept",
    ).realise()
    slope = Prior(
        tfpd.Normal(loc=0.0, scale=2.0),
        name="slope",
    ).realise()
    prediction = intercept + slope * predictor
    return jnp.sum(
        tfpd.Normal(
            loc=prediction,
            scale=measurement_uncertainty,
        ).log_prob(observations)
    )


model = Model(prior_model=prior_model)
args = (
    jnp.linspace(0.0, 1.0, 6),
    jnp.asarray([0.15, 0.32, 0.83, 1.08, 1.52, 1.77]),
    jnp.asarray(0.15),
)
model.sanity_check(
    key=jax.random.PRNGKey(1),
    args=args,
)
```

The model exposes the same explicit `args` and `params` on its lower-level
operations, including `sample_U`, `transform_to_X`, `log_likelihood`,
`log_prior`, and `log_joint`.

We recommend running `model.sanity_check(...)` before sampling. Every normal
likelihood evaluation maps NaN log-likelihoods to `-inf` (zero likelihood),
including NaNs encountered later in local or distributed runs. The sanity
check reads raw model outputs and reports NaNs before this conversion. It also
checks for non-finite prior values, positive-infinite log-likelihoods, and
non-scalar outputs. A sampled check cannot validate every point in the prior.

**Change from v2:** v2 allowed NaN conversion to be bypassed with `allow_nan`.
In v3 the conversion is unconditional and that option is removed. Initial
and subsequently allocated root samples are unconditional prior draws, with
one likelihood evaluation each. Zero likelihoods, including mapped NaNs, are
retained without redrawing so their prior mass remains in the evidence.

## Declare continuous periodic parameters

Use `realise(periodic=True)` when the two endpoints of a continuous prior's
base coordinate represent the same physical point. For example, an angular
location can cross the `-pi`/`pi` chart seam:

```python
def angular_model(observed_angle, concentration):
    angle = Prior(
        tfpd.Uniform(low=-jnp.pi, high=jnp.pi),
        name="angle",
    ).realise(periodic=True)
    return concentration * jnp.cos(angle - observed_angle)
```

This is an endpoint-equivalence assertion, not a synonym for a bounded prior.
JAXNS keeps canonical samples in the half-open unit cube and draws an
independent random chart for every isotropic slice transition, allowing the
chain to move across an artificial seam without changing the prior measure.
The declaration applies to the complete realised prior; cyclic categorical
variables are not supported.

The default reflection sampler wraps periodic coordinates as it moves.
`UniDimSliceSampler` uses isotropic directions for periodic models.
On nonperiodic multidimensional models it whitens directions using the
covariance above the contour. Set
`whiten=False` for explicitly isotropic sampling. Exact-Hessian slice
directions and midpoint reflections support differentiable models.

## Run nested sampling locally

Both runners use `ReflectionSampler()` when you omit `sampler`. This requires
a log likelihood that JAX can differentiate in unit-cube coordinates.
Reflections use `max(18, D)` cycles for
`D` unit-cube coordinates, with one coordinate slice and ten midpoint steps
per cycle. The runner learns the step size and keeps unit velocity scales.
Set `adapt_velocity=True` to learn diagonal scales or `adapt_step_size=False`
to keep the initial central step.

For a model without usable gradients, pass
`sampler=UniDimSliceSampler(num_slices=5 * D)` to keep the previous slice
schedule. Reflection warns about integer, Boolean and other discrete prior
outputs. Their coordinates can still move, but gradients through the discrete
values cannot guide the trajectory.

For an expensive model, try `likelihood_batch_size=4` on `NestedSampler`.
Use one for scalar conditional likelihoods. Both samplers share this option.
The allocation increment `delta_K` defaults to the number of roots.
Exact-Hessian directions are opt-in through
`UniDimSliceSampler(num_slices=90, use_exact_hessian=True)`. The sampler
settings and derivative costs are described in the
[constrained sampler guide](docs/user-guide/constrained_samplers.rst).
The [benchmark examples](benchmarks/README.md) compare these defaults on
curved and multimodal likelihoods and show how to time a local or distributed run.

For a full multi-node experiment, [time a pulsar binary orbiting a spinning black
hole](showcase/pulsar/README.md). Fit 29 parameters across GPU and CPU workers,
check the evidence independently, then explore the orbits and posterior in a browser.

```python
from jaxns.core import NestedSampler

sampler = NestedSampler(
    model=model,
    collect_phantom_samples=True,
)
state = sampler.run(key=jax.random.PRNGKey(6), args=args)
results = state.to_result().trim()

results.summary()
results.plot_diagnostics()
results.plot_cornerplot(variables=["intercept", "slope"])
results.plot_evidence(
    num_samples=4096,
    conditionings=("classic", "phantom"),
    key=jax.random.PRNGKey(3),
    exact_log_Z=-0.274366,
)

# Reuse the same retained clusters with a shorter conditioning prefix.
prefix_evidence = results.sample_evidence(
    num_samples=4096,
    phantom_conditioning=True,
    num_phantoms=1,
    key=jax.random.PRNGKey(4),
)

# Classic expectation summaries remain on results.log_Z_mean/log_Z_uncert.
# This separate ensemble provides the Monte Carlo summaries.
classic_evidence = results.sample_evidence(4096, key=jax.random.PRNGKey(5))

# Resampling returns an equally weighted posterior with integration methods.
posterior = results.resample(1000, key=jax.random.PRNGKey(7))
mean_slope = posterior.integrate_fn_over_posterior(lambda x: x["slope"])
```

Leave phantom collection off (the default) for posterior samples or classic
evidence. Enable it before a run when you want to compare evidence estimates
from the same tree. Conditioning can improve the point estimate and can also
give optimistic error bars. Independent runs help assess the uncertainty.
The guide shows how to compare both estimates and when the extra storage is
worthwhile. [Phantom collection and evidence conditioning](docs/user-guide/phantom_conditioning.rst).

The [API migration note](docs/design/API_CLEANUP.md) covers the v2 names and
the model-independent sampler interface.

The [quick-start demo](cicd/demos/readme_quick_start.py) produced this
summary on CPU with JAX 0.11.1 and seed 6.

```text
--------
Run status:
No hard termination reason
--------
likelihood evals: 157035
classic samples: 606
phantom samples: 9282
likelihood evals / sample: 259.1
--------
logZ (classic expected)=-0.31 +- 0.28
max(logL)=5.31
H=4.68
posterior ESS (Kish)=238.5
likelihood evals / posterior ESS: 658.5
--------
intercept: mean +- std.dev. | MAP est. | max(L) est.
intercept: 0.09 +- 0.11 | 0.1 | 0.09
--------
slope: mean +- std.dev. | MAP est. | max(L) est.
slope: 1.71 +- 0.18 | 1.7 | 1.71
--------
```

| Nested-sampling diagnostics | Posterior corner plot |
|:---:|:---:|
| ![Nested-sampling diagnostics for the quick-start regression](docs/_static/readme_quick_start/diagnostics.png) | ![Posterior intercept and slope for the quick-start regression](docs/_static/readme_quick_start/cornerplot.png) |

![Classic and phantom-conditioned sampled log-evidence against the exact analytic value](docs/_static/readme_quick_start/evidence.png)

For this regression we can check the evidence analytically. Across 30 CPU
runs with reflection (seeds 0–29, 4,096 evidence draws per method per run),
conditioning on all 17 intermediate endpoints reduced the root mean square
error in log evidence from **0.308 to 0.113 nats**. The exact value fell within
two reported standard deviations in 28 of 30 classic runs and 29 of 30
conditioned runs. The [pulsar example](https://github.com/Joshuaalbert/jaxns/discussions/340)
shows why smaller error bars can be misleading on a different model.

Custom stopping goals, resumable checkpoints, posterior resampling, and
advanced sampler options are covered in the
[documentation](https://jaxns.readthedocs.io/en/latest/) and
[examples](docs/examples).

# Scale out

For expensive likelihoods, JAXNS can use a dynamic pool of CPU, GPU, and TPU
workers across one machine or a trusted cluster. Workers can join, leave, or
recover without restarting the scientific run. To try a real inference workflow,
[measure a gravitational lens time delay](showcase/quasar/README.md) from two
simulated quasar light curves and compare the fit with an independent calculation.

See the executable [run-pattern design](docs/design/interface/run_pattern.py)
for setup, configuration, recovery, and checkpoint examples.

# Documentation and support

Read the [JAXNS documentation](https://jaxns.readthedocs.io/en/latest/) and the
[repository examples](docs/examples). Likelihood and prior-model calculations
must use JAX-compatible operations.

For scientific questions, use the
[GitHub discussion forum](https://github.com/JoshuaAlbert/jaxns/discussions).
Bug reports and contributions are welcome through GitHub issues and pull
requests.

# Change Log

## JAXNS 3.1.0

### Sampling and precision

- Both runners now default to [`ReflectionSampler()`](https://github.com/Joshuaalbert/jaxns/discussions/205).
  It requires JAX gradients and warns about prior outputs whose dtype is
  neither floating nor complex. Each replacement uses `max(18, D)` cycles by
  default, with one coordinate slice and ten midpoint reflections per cycle.
  Step size adapts online. Velocity scaling is opt-in. Compatible checkpoints
  retain the learned settings and the unfinished tuning window.
- To keep the previous sampling schedule, pass
  `sampler=UniDimSliceSampler(num_slices=5 * D)` for `D` unit-cube coordinates.
  It whitens directions for multidimensional models without periodic coordinates.
  The covariance fit excludes the seed’s group and refreshes every e-fold of
  prior volume by default. Set `whiten=False` for isotropic directions.
- `UniDimSliceSampler(num_slices=90, use_exact_hessian=True)` corrects for the change
  in direction probability between endpoints. This option computes dense
  Hessians and eigendecompositions. See the [sampler guide](docs/user-guide/constrained_samplers.rst)
  for costs and settings.
- `Model(prior_model, base_dtype=jnp.float64)` selects float64 unit-cube
  coordinates and unconstrained optimization parameters when JAX x64 is
  enabled. The default stays float32. Priors and likelihoods control their
  own arithmetic. See [model precision](docs/user-guide/advanced_usage.rst).
- `allocation_target` accepts a single policy name or a dictionary of
  relative weights for `uniform`, `evidence_improving` and `posterior_improving`.
  Both runners now default `delta_K` to the root count for every policy.

### Likelihood evaluation and distributed runs

- The built-in samplers batch ready model evaluations across chains. The
  local `NestedSampler` automatically groups up to eight proposals or 32 prior
  draws. Set `likelihood_batch_size=1` to preserve scalar `jax.lax.cond`
  execution, or choose a larger limit for vectorization. Unused slots in
  partial batches do not contribute to results or reported evaluation counts.
- [Distributed workers](docs/user-guide/laptop_to_cluster.rst) can return
  completed chains and refill their slots while other chains keep running.
  Set `batch_size` for concurrent chains and `likelihood_batch_size` for
  simultaneous model inputs on each worker. Supplying one sets both, and
  omitting both selects one. New counters separate worker execution,
  compilation and coordinator activity.

### Fixes and examples

- Fixed slice bounds for seeds on cube faces and preserved the random batch
  when sample storage grows. Host validation now uses linear memory for tied
  likelihoods. Isotropic directions use a float64 Gaussian transform and
  normalization before rounding to the cube dtype.
- Added the 18D curved ridge to the standard tests. The [benchmark suite](benchmarks/README.md)
  compares evidence accuracy, posterior recovery, work and timings on the
  ridge, a weak mode and 256 modes. See [phantom conditioning](docs/user-guide/phantom_conditioning.rst)
  for interpreting evidence uncertainty across independent runs.
- The [pulsar triple](showcase/pulsar/README.md) and [lensed quasar](showcase/quasar/README.md)
  walkthroughs include heterogeneous worker configurations, independent
  numerical checks and offline interactive viewers.

### Upgrading from 3.0.0

- Remove `replacement_width` from `NestedSampler`. Use `likelihood_batch_size`
  to cap simultaneous local calls. Set `delta_K` explicitly to retain a particular
  allocation increment, especially for local evidence or posterior improvement.
- Remove `state.fit_gmm_directions()`, `state.gmm_directions()` and
  `state.iso_directions()`. Choose the direction strategy on the sampler.
- Finish existing runs with the version that wrote their checkpoints.
  Upgrade clients, coordinators and workers together to runtime protocol 8.
  Changes to direction generation, allocation and floating-point reductions
  can change the sample sequence for a given seed.

26 Aug, 2026 -- JAXNS 3.0.0. Major paper-driven core and public API update:

- Added race-tree nested sampling with dynamic lineage allocation, a Python
  user-goal loop, JIT-compiled depth epochs, and continuation-batched
  likelihood evaluation across replacement chains.
- Added opt-in, hourly full-state checkpoints with automatic local and
  distributed resume, atomic manifest publication, and corruption detection.
- Made model data and parameters explicit through JAXCTX `args` and `params`,
  and made scientific state and result objects immutable pytree dataclasses.
- Added plateau-correct shrinkage and bounded final Monte Carlo evidence draws,
  with explicit classic or phantom conditioning using retained early-chain
  phantom states.
- Added explicit state-owned GMM slice-direction fitting and transparent finite
  or explicitly unlimited sample-buffer growth.
- Added reversible random-chart slice sampling for continuous periodic prior
  coordinates declared with JAXCTX `realise(periodic=True)`; isotropic
  directions are required until toroidal GMM geometry is available.
- Added an opt-in asynchronous worker runtime and `jaxns-cli` for local IPC or
  trusted-network multi-node TCP pools with dynamic registration, restartable
  heartbeat leases, worker-only likelihood execution, scalar logical-thread
  dispatch, and device-local continuation batching.
- Removed v2-only APIs, including evidence maximisation. Public v3 classes are
  imported from their defining modules.

3 Aug, 2025 -- JAXNS 2.6.9 released. Fix sdist, and TFP dependency.

7 Dec, 2024 -- JAXNS 2.6.7 released. Fix pip dependencies install.

13 Nov, 2024 -- JAXNS 2.6.6 released. Minor improvements to plotting.

9 Nov, 2024 -- JAXNS 2.6.5 released. Added gradient guided nested sampling. Removed `num_parallel_workers` in favour
`devices`.

4 Nov, 2024 -- JAXNS 2.6.4 released. Resolved bias when using phantom points.

1 Oct, 2024 -- JAXNS 2.6.3 released. Enable pytrees in context.

25 Sep, 2024 -- JAXNS 2.6.2 released. Fixed some important (not so edge) cases. Made faster. Handle no seed scenarios.

24 Sep, 2024 -- JAXNS 2.6.1 released. Sharded parallel JAXNS. Rewrite of internals to support sharded parallelisation.

20 Aug, 2024 -- JAXNS 2.6.0 released. Removed haiku dependency. Implemented our own
context. `jaxns.framework.context.convert_external_params` enables interfacing with any external NN libary.

24 Jul, 2024 -- JAXNS 2.5.3 released. Replacing framework U-space with W-space. Maintained external API in U space.

23 Jul, 2024 -- JAXNS 2.5.2 released. Added explicit density prior. Sped up parametrisation. Scan associative
implemented.

27 May, 2024 -- JAXS 2.5.1 released. Fixed minor accuracy degradation introduced in 2.4.13.

15 May, 2024 -- JAXNS 2.5.0 released. Added ability to handle non-JAX likelihoods, e.g. if you have a simulation
framework with python bindings you can now use it for likelihoods in JAXNS. Small performance improvements.

22 Apr, 2024 -- JAXNS 2.4.13 released. Fixes bug where slice sampling not invariant to monotonic transforms of
likelihood.

20 Mar, 2024 -- JAXNS 2.4.12 released. Minor bug fixes, and readability improvements. Added Empirical special prior.

5 Mar, 2024 -- JAXNS 2.4.11/b released. Add `random_init` to parametrised variables. Enable special priors to be
parametrised.

23 Feb, 2024 -- JAXNS 2.4.10 released. Hotfix for import error.

21 Feb, 2024 -- JAXNS 2.4.9 released. Minor improvements to some priors, and bug fixes.

31 Jan, 2024 -- JAXNS 2.4.8 released. Improved global optimisation performance using gradient slicing.
Improved evidence maximisation.

25 Jan, 2024 -- JAXNS 2.4.6/7 released. Added logging. Use L-BFGS for Evidence Maximisation M-step. Fix bug in finetune.

24 Jan, 2024 -- JAXNS 2.4.5 released. Gradient based finetuning global optimisation using L-BFGS. Added ability to
simulate prior models without bulding model (for data generation.)

15 Jan, 2024 -- JAXNS 2.4.4 released. Fix performance issue for larger `max_samples`. Fixed bug in termination
conditions. Improved parallel performance.

10 Jan, 2024 -- JAXNS 2.4.2/3 released. Another performance boost, and experimental global optimiser.

9 Jan, 2024 -- JAXNS 2.4.1 released. Improve performance slightly for larger `max_samples`, still a performance issue.

8 Jan, 2024 -- JAXNS 2.4.0 released. Python 3.9+ becomes supported. Migrate parametrised models to stable.
All models are now default able to be parametrised, so you can use hk.Parameter anywhere in the model.

21 Dec, 2023 -- JAXNS 2.3.4 released. Correction for ESS and logZ uncert. `parameter_estimation` mode.

20 Dec, 2023 -- JAXNS 2.3.2/3 released. Improved default parameters. `difficult_model` mode. Improve plotting.

18 Dec, 2023 -- JAXNS 2.3.1 released. Paper open science release. Default parameters from paper.

11 Dec, 2023 -- JAXNS 2.3.0 released. Release of Phantom-Powered Nested Sampling algorithm.

5 Oct, 2023 -- JAXNS 2.2.6 released. Minor update to evidence maximisation.

3 Oct, 2023 -- JAXNS 2.2.5 released. Parametrised priors, and evidence maximisation added.

24 Sept, 2023 -- JAXNS 2.2.4 released. Add marginalising from saved U samples.

28 July, 2023 -- JAXNS 2.2.3 released. Bug fix for singular priors.

26 June, 2023 -- JAXNS 2.2.1 released. Multi-ellipsoidal sampler added back in. Adaptive refinement disabled, as a bias
has been detected in it.

15 June, 2023 -- JAXNS 2.2.0 released. Added support to allow TFP bijectors to defined transformed distributions. Other
minor improvements.

15 April, 2023 -- JAXNS 2.1.0 released. pmap used on outer-most loops allowing efficient device-device communication
during parallel runs.

8 March, 2023 -- JAXNS 2.0.1 released. Changed how we're doing annotations to support python 3.8 again.

3 January, 2023 -- JAXNS 2.0 released. Complete overhaul of components. New way to build models.

5 August, 2022 -- JAXNS 1.1.1 released. Pytree shaped priors.

2 June, 2022 -- JAXNS 1.1.0 released. Dynamic sampling takes advantage of adaptive refinement. Parallelisation. Bayesian
opt and global opt modules.

30 May, 2022 -- JAXNS 1.0.1 released. Improvements to speed, parallelisation, and structure of code.

9 April, 2022 -- JAXNS 1.0.0 released. Parallel sampling, dynamic search, and adaptive refinement. Global optimiser
released.

2 Jun, 2021 -- JAXNS 0.0.7 released.

13 May, 2021 -- JAXNS 0.0.6 released.

8 Mar, 2021 -- JAXNS 0.0.5 released.

8 Mar, 2021 -- JAXNS 0.0.4 released.

7 Mar, 2021 -- JAXNS 0.0.3 released.

28 Feb, 2021 -- JAXNS 0.0.2 released.

28 Feb, 2021 -- JAXNS 0.0.1 released.

1 January, 2021 -- Paper submitted

## Star History

<a href="https://star-history.com/#joshuaalbert/jaxns&Date">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=joshuaalbert/jaxns&type=Date&theme=dark" />
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=joshuaalbert/jaxns&type=Date" />
    <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=joshuaalbert/jaxns&type=Date" />
  </picture>
</a>
