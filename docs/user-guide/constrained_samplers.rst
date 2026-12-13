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
runner fits its directions from equally weighted classic points alive at the
shallowest parent in the current dispatch. Their likelihood must exceed that
contour and their birth contour must be at or below it. Each refresh randomly
partitions row identities into two groups. A chain uses the empirical
covariance of the group opposite its seed, centred on that group's own mean.
Including the seed in its own fit can pull even uniform samples towards the
centre of the cube. A group with fewer than two fitting points supplies an
isotropic direction law.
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

The group assignment and both factors stay fixed during a chain. Successive
replacements can still share ancestry, so assess evidence coverage across
independent runs.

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
       num_cycles=18, slices_per_cycle=1, num_bounces=10, step_size=0.003,
   )
   runner = NestedSampler(model=model, sampler=kernel, collect_phantom_samples=False)

Each cycle takes an ordinary chord, draws a fresh Gaussian velocity and runs
a fixed number of half-drift, midpoint-gradient reflection, half-drift steps.
The step size is jittered independently by up to 20 percent for the whole
path. Cube faces reflect the corresponding velocity component and periodic
coordinates wrap. The strict true likelihood at the endpoint determines
acceptance. Rejections retain the post-slice point. With phantom collection
enabled, the runner keeps each cycle endpoint preceding the final classic.

The default 18 cycles use 180 gradient evaluations and 18 endpoint evaluations
per replacement, plus the likelihood calls for 18 ordinary chords. With
phantom collection enabled, each replacement chain stores 17 intermediate
endpoints. Set ``num_cycles=9`` to reproduce the original reflection budget.

For models with stiff and flat axes, ``coordinate_slices=True`` takes the
ordinary chords along cube axes in random order. Every sweep visits each
axis once. The dense midpoint velocities can still follow oblique directions.
With one chord per cycle, a full sweep takes as many cycles as cube dimensions.
On the 18D ridge, ``ReflectionSampler(num_cycles=36, coordinate_slices=True)``
takes two sweeps. On 30 fresh runs at 150 roots and uniform allocation, the
classic Monte Carlo interval covered the known evidence on 30 runs and the
conditioned interval on 26. Their RMSEs were 0.371 and 0.280 nats. The
conditioned result uses the first 18 of 35 saved endpoints per chain.

On the same ridge using the default isotropic chords, 150 roots and phantoms
off, both classic two-sigma evidence intervals covered the truth on 29 of 30
fresh seeds at 18 cycles and on 20 of the same 30 seeds at nine cycles.
Classic evidence RMSE fell from 0.888 to 0.512 nats, and mean logical work rose
from 1.45 to 2.91 million model calls. The median ridge-coordinate width was
0.200 and the two inert widths were 0.240 and 0.224, compared with 0.289 for all
three in the exact posterior. At 36 cycles classic RMSE was 0.406 nats at
5.68 million calls. On seed 42 with 18 isotropic cycles the classic estimates passed,
while the phantom-conditioned estimate missed the truth by 2.23 quoted SD.
For guidance on retaining these endpoints and reporting evidence uncertainties,
see :doc:`phantom_conditioning`.

Migration from fitted GMM directions
------------------------------------

Choose the direction law on the sampler. Remove calls to
``state.fit_gmm_directions()``, ``state.iso_directions()`` and
``state.gmm_directions()`` from staged runs. To change kernels at a completed
depth, configure the next runner and call ``resume_until_goal`` with compatible
phantom capacity. Historical fitted GMM directions did not reliably recover
local ridge structure. `Tracking issue <https://github.com/Joshuaalbert/jaxns/issues/315>`_.
