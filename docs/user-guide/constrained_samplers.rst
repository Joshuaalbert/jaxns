Choosing a constrained sampler
==============================

Pass a sampler object to either runner. The sampler generates one replacement
from a stationary seed above its parent's log-likelihood contour. Allocation
controls where the runner requests replacements.

.. code-block:: python

   from jaxns.constrained_sampler import ReflectionSampler, UniDimSliceSampler
   from jaxns.core import NestedSampler

   runner = NestedSampler(
       model=model,
       sampler=UniDimSliceSampler(num_slices=90, refresh_efolds=1.0),
       allocation_target={"uniform": 1, "evidence_improving": 2, "posterior_improving": 1},
   )

Whitened and differential slice directions
------------------------------------------

The default sampler takes five times the cube dimension in full-chord slice
transitions per replacement. For a nonperiodic multidimensional model the
runner fits a mean and empirical covariance to equally weighted stored classic
points alive at the shallowest parent in the current dispatch. Their likelihood
must exceed that contour and their birth contour must be at or below it.
An isotropic variance of ``relative_regularisation * trace(covariance) / D``
(default relative factor ``1e-8``) keeps the factor full rank. A completely
collapsed population uses the prior variance ``1/12`` to scale the core.

A normalized Cholesky-transformed Gaussian direction in cube coordinates is
equivalent to a random direction in the whitened coordinates. The mean cancels
from a displacement. The first usable population supplies the initial factor.
The next fit occurs after the dispatch frontier moves by ``refresh_efolds``
in log prior volume on the last published race. The factor stays fixed within
each chain and survives checkpoints. One-dimensional and periodic models use
the isotropic direction law by default. Set ``whiten=False`` for an explicitly
isotropic reference in any dimension.

The directions depend on the sampled population. Freezing the factor gives a
fixed direction law during a chain. Successive replacements can still share
ancestry, so assess evidence coverage across independent runs.

Set ``differential_probability=0.25``, for example, to draw a quarter of the
directions from differences of two distinct points. Each refresh takes a
uniform subset of up to 32 classic points. Each chain excludes its seed and
requires both donors to be alive at its own parent contour. With fewer than two
eligible points or a zero difference it uses a whitened Gaussian direction.
The remaining Gaussian moves provide directions outside the span of the donor
pool. A point pair supplies a straight secant. A long secant can still cut
across a curved ridge. This option is available for nonperiodic multidimensional
cubes. See the `PolyChord whitening method <https://arxiv.org/abs/1506.00171>`_
and `Buchner's comparison of nested sampling step samplers <https://arxiv.org/abs/2211.09426>`_.

Exact Hessian directions
------------------------

.. code-block:: python

   kernel = UniDimSliceSampler(num_slices=90, use_exact_hessian=True)

This option differentiates the actual model log likelihood with respect to the
cube coordinates, including its prior transform. The runner freezes the largest
observed log likelihood at dispatch. Its difference from the parent contour
sets the curvature scale, twice the gap divided by ``D + 2``. Set
``hessian_dimension`` if a model has a known effective quadratic dimension.
A standalone scalar call has no race history and uses a fixed unit scale.

The negative Hessian is symmetrized and its scaled eigenvalues floored at 12.
A nonfinite Hessian gives an isotropic law at that endpoint. Each proposed
chord uses the ratio of the two normalized-direction densities. A rejected
proposal leaves the chain at its current position and counts as a transition.

**This can be expensive on realistic likelihoods.** A chain of S slices
requires S + 1 dense autodiff Hessians and symmetric eigendecompositions, in
addition to its ordinary likelihood calls. Each Hessian has quadratic storage
and the dense eigensolve has cubic cost in the cube dimension. Logical model
calls count each differentiated evaluation once. Timings on your model measure
the additional differentiation work.

Midpoint reflections
--------------------

.. code-block:: python

   kernel = ReflectionSampler(
       num_cycles=9, slices_per_cycle=1, num_bounces=10, step_size=0.003,
   )
   runner = NestedSampler(model=model, sampler=kernel, collect_phantom_samples=True)

Each cycle takes an ordinary chord, draws a fresh Gaussian velocity and runs
a fixed number of half-drift, midpoint-gradient reflection, half-drift steps.
The step size is jittered independently by up to 20 percent for the whole
path. Cube faces reflect the corresponding velocity component and periodic
coordinates wrap. The strict true likelihood at the endpoint determines
acceptance. Rejections retain the post-slice point. With phantom collection
enabled, the runner keeps each cycle endpoint preceding the final classic.

The defaults are the economical fixed setting tested on the 18-dimensional
ridge. The test improved evidence recovery while some ridge marginals remained
underdispersed. Each default replacement uses 90 gradient evaluations and nine
trajectory endpoint likelihood evaluations in addition to the nine slice moves.
`Reflection experiments and per-seed results <https://github.com/Joshuaalbert/jaxns/blob/c951616fe890a5c437a7d33c680d2761f3ed36dc/benchmarks/issue_312/REFLECTION_REPORT.md>`_.

With the supported sampler and 150 roots on the standard stiff ridge, classic
two-sigma intervals covered the known log evidence in 21 of 30 independent runs.
Conditioning on the eight intermediate cycle endpoints gave coverage in 13 of 30.
Both inert marginal widths were smaller than their known uniform width.

Migration from fitted GMM directions
------------------------------------

Choose the direction law on the sampler. Remove calls to
``state.fit_gmm_directions()``, ``state.iso_directions()`` and
``state.gmm_directions()`` from staged runs. To change kernels at a completed
depth, configure the next runner and call ``resume_until_goal`` with compatible
phantom capacity. Historical fitted GMM directions did not reliably recover
local ridge structure. `Tracking issue <https://github.com/Joshuaalbert/jaxns/issues/315>`_.
