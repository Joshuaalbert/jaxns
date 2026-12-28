Choosing a constrained sampler
==============================

Both runners use ``ReflectionSampler()`` when ``sampler`` is omitted or
``None``. Each replacement starts from a seed above its parent's log-likelihood
contour. Allocation controls where the runner requests replacements.

Use reflection when JAX can differentiate the log likelihood with respect
to unit-cube coordinates. If differentiation fails or the gradients are
uninformative, pass ``UniDimSliceSampler`` explicitly. For example, the
previous five slices per dimension give 90 slices in 18 dimensions.

.. code-block:: python

   from jaxns.constrained_sampler import ReflectionSampler, UniDimSliceSampler
   from jaxns.core import NestedSampler

   runner = NestedSampler(
       model=model,
       sampler=UniDimSliceSampler(num_slices=90, refresh_efolds=1.0),
       allocation_target={"uniform": 1, "evidence_improving": 2, "posterior_improving": 1},
   )

Choosing a likelihood batch size
--------------------------------

Choose the number of simultaneous model calls on the local runner.

.. code-block:: python

   runner = NestedSampler(
       model=model, sampler=ReflectionSampler(), likelihood_batch_size=4,
   )

The same option works for ordinary slices and exact Hessians. With ``None``
the local runner uses up to eight proposals per call and 32 for prior draws.
A positive integer caps each group, including gradients and Hessians.
Set it to one to call the model directly and keep ``jax.lax.cond`` branches
lazy. Larger groups use ``vmap``. Distributed workers own their execution
settings.

The planner reserves eligible seeds in a fixed order. Its internal window
of up to ten times the dimension preserves the seed selection schedule.
Independent chains progress through their own chords and differentiated
stages. A finished slot takes the next queued chain and the runner restores
the original order before committing results. With ten ready points and
a cap of four the device evaluates three groups
of four. The last two slots use the cube midpoint and their results are
discarded. Reported counts include only the ten requested evaluations.
Seeds, random streams, acceptance rules, phantom order and adaptation
windows are unchanged. Floating-point reductions can round differently at
different widths, especially close to a contour.

Compare warmed wall times on your model. Small batches reduce wasted calls
and temporary memory, but add indexing and loop work and may underuse a GPU.
Cheap models can run faster at full width. See the
`fixed-request benchmark <https://github.com/Joshuaalbert/jaxns/blob/develop/benchmarks/ready_proposals.md>`_.

Whitened slice directions
-------------------------

``UniDimSliceSampler`` takes ``num_slices`` full-chord transitions per
replacement. For a nonperiodic multidimensional model the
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

For isotropic directions, JAXNS transforms the cube's uniform draws to
Gaussian coordinates and normalizes the vector in float64. It rounds the
unit direction back to the cube dtype once. The model controls the
precision of its prior transform and likelihood. Casting a finished
likelihood to float64 cannot recover precision lost inside the model.
For a tight contour, use explicit dtypes in the model and check the
result across seeds. The same key can yield different trajectories after
a change in JAX, device, or arithmetic precision.

The group assignment and both factors stay fixed during a chain. Successive
replacements can still share ancestry, so assess evidence coverage across
independent runs. See the
`PolyChord whitening method <https://arxiv.org/abs/1506.00171>`_.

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

Each cycle draws an ordinary slice along a cube axis, then
draws a fresh Gaussian velocity and takes ten midpoint steps. Each step
drifts for half a step, reflects the velocity about the likelihood gradient
and drifts again. Cube faces reflect the corresponding velocity component
and periodic coordinates wrap. A trajectory whose endpoint misses the strict
likelihood constraint leaves the chain at its post-slice position.

When configuring reflections, both runners warn about named prior outputs
with neither floating-point nor complex dtype. This check uses the realised
prior values, independently of the model's cube precision. An integer or
Boolean output blocks gradients through that path. If the corresponding
gradient component is zero, the midpoint reflection leaves that velocity
component unchanged. The coordinate can still move across a discrete
threshold, and the endpoint test accepts or rejects the whole trajectory.
The ordinary slices still run. There is no automatic sampler switch.

A floating output can also hide a discontinuity, for example after rounding.
Check that gradients are useful and compare posterior category frequencies
across independent runs. A model containing operations that lack JAX
derivative rules can fail during compilation even if no warning appears.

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
`bias study <https://github.com/Joshuaalbert/jaxns/tree/fee9d3d5fdc67b4b4da3bf3ba3de7e3497314e00/benchmarks/issue_317>`_
compares fixed settings, online tuning and replay of independently learned
settings on six problems.

Migrating from earlier direction options
----------------------------------------

Remove ``differential_probability`` from calls to ``UniDimSliceSampler``.
Pair differences did not reliably improve exploration of the
`sinusoidal ridge <https://github.com/Joshuaalbert/jaxns/issues/321>`_.
Finish runs saved with the old sampler or direction state using the version
that created the checkpoint, even if the probability was zero.

Choose the direction law on the sampler. Remove calls to
``state.fit_gmm_directions()``, ``state.iso_directions()`` and
``state.gmm_directions()`` from staged runs. To change kernels at a completed
depth, configure the next runner and call ``resume_until_goal`` with compatible
phantom capacity. Historical fitted GMM directions did not reliably recover
local ridge structure. `Tracking issue <https://github.com/Joshuaalbert/jaxns/issues/315>`_.
