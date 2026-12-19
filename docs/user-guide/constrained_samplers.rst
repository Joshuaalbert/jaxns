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

   kernel = ReflectionSampler()
   runner = NestedSampler(model=model, sampler=kernel, collect_phantom_samples=False)

The default runner uses ``UniDimSliceSampler``. Reflections require a differentiable
log likelihood. Each cycle draws an ordinary slice along a cube axis, then
draws a fresh Gaussian velocity and takes ten midpoint steps. Each step
drifts for half a step, reflects the velocity about the likelihood gradient
and drifts again. Cube faces reflect the corresponding velocity component
and periodic coordinates wrap. A trajectory whose endpoint misses the strict
likelihood constraint leaves the chain at its post-slice position.

By default, ``num_cycles=None`` selects ``max(18, D)`` cycles per replacement.
The runner counts the scalar unit-cube coordinates D for each run before
allocating storage. Each random sweep visits every axis once. With the
default one slice per cycle, this gives at least one sweep. Set an explicit
count to control the cost, for example ``num_cycles=36`` for two sweeps on
the 18D ridge. A smaller count than D gives a partial sweep. For a dense
random direction on each ordinary chord, set ``coordinate_slices=False``.
The reflection part always draws dense velocities.

With C cycles and the default settings, each replacement costs 10 × C gradient
evaluations, C endpoint evaluations and the likelihood calls for C ordinary
chords. With phantom collection enabled the runner retains C − 1 intermediate
cycle endpoints, giving 17 in 18D and 63 in 64D. Learning uses the same
evaluations with either collection policy.
See :doc:`phantom_conditioning` for guidance on evidence uncertainties.

How online tuning works
^^^^^^^^^^^^^^^^^^^^^^^

The runner freezes settings before dispatch. At the end of a batch that
brings the total to at least 150 completed replacement chains it updates the
settings, then starts a fresh window. Prior draws, padding and results
dispatched under an earlier setting cannot influence that update. A late
worker's valid sample still enters the tree.

* **Step size.** The central time per midpoint step, ``h``, starts at
  ``step_size=0.003``. Each cycle chooses one of ``h / 1.6``, ``h`` and ``1.6 * h``
  with equal probability. It then applies the usual independent uniform
  jitter of up to 20 percent for that path. The score uses the squared
  displacement from the end of the ordinary slice to the retained endpoint.
  A rejection scores zero. For each candidate, divide each axis's mean
  squared displacement by twice its seed variance and take the harmonic
  mean over axes. This gives more weight to slow axes. Divide by the
  candidate's mean model calls per cycle, counting each gradient once.
  After at least 16 cycles per candidate, move halfway toward the winner
  in log step size. With the default initial value, the central step stays
  between ``0.0001`` and ``0.12``.
* **Velocity.** Scales stay at one by default. With ``adapt_velocity=True``,
  the target scale for each axis is its seed standard
  deviation divided by the median across axes, clipped to the range
  1/8 to 8. Periodic coordinates use distances on a circle. Starting at
  one, each scale moves 10 percent toward its target in log space per
  window. For diagonal scale matrix ``D`` and standard normal velocity
  ``v``, the cube drifts along ``D v`` and reflects ``v`` about the scaled
  gradient ``D grad(log L)``. Both halves of each path use the same scales.

Inspect the current settings on a completed run or a checkpoint.

.. code-block:: python

   tuning = state.reflection_tuning
   if tuning is not None:
       print(tuning.settings.step_size, tuning.settings.velocity_scale)
       print(tuning.settings.generation, tuning.num_chains)

``generation`` counts updates and ``num_chains`` counts replacements in
the unfinished window. A compatible resume carries both the settings and
that window into the next depth, even when allocation revisits a lower
likelihood threshold. The runner keeps one set of settings for the run.
Direct calls without a run context use the initial step and unit scales.

Set ``adapt_step_size=False`` to retain the initial step with its usual
jitter. With both disabled, ``state.reflection_tuning`` is ``None``.
To reproduce the earlier fixed isotropic configuration, also set
``coordinate_slices=False`` and ``num_cycles=18``. Resuming requires the
saved phantom count. Changing the tuning policy starts a fresh tuning window.

Each fixed choice of scales yields a reversible midpoint move. Feedback
from earlier replacements can still affect later seeds and evidence
estimates. For evidence-sensitive work, compare independent runs with
and without tuning and check mode weights when possible. The
`bias study <https://github.com/Joshuaalbert/jaxns/tree/develop/benchmarks/issue_317>`_
compares fixed settings, online tuning and replay of independently learned
settings on six problems.

Migration from fitted GMM directions
------------------------------------

Choose the direction law on the sampler. Remove calls to
``state.fit_gmm_directions()``, ``state.iso_directions()`` and
``state.gmm_directions()`` from staged runs. To change kernels at a completed
depth, configure the next runner and call ``resume_until_goal`` with compatible
phantom capacity. Historical fitted GMM directions did not reliably recover
local ridge structure. `Tracking issue <https://github.com/Joshuaalbert/jaxns/issues/315>`_.
