Phantom collection and evidence conditioning
============================================

Phantoms are intermediate states visited while a constrained sampler generates
a replacement. Their likelihoods supply extra information about how much prior
volume lies between likelihood contours. JAXNS can use that information when
estimating the evidence from a completed run.

When to collect phantoms
------------------------

* **For posterior samples or classic evidence**, leave
  ``collect_phantom_samples=False`` (the default). Posterior coordinates,
  weights and effective sample size come from the classic points. This choice
  also keeps run memory and checkpoints smaller.
* **To compare evidence estimates**, set ``collect_phantom_samples=True``
  before running. The sampler already evaluates these likelihoods. Saving
  them lets you compute classic and phantom-conditioned estimates from the
  same tree, at the cost of storage and extra evidence-processing work.
  Conditioning can help when the chains explore the important contours well.

Interpreting the two uncertainties
----------------------------------

Each Monte Carlo ``log_Z_uncert`` measures the spread of evidence draws under
its shrinkage model for the observed tree. Across 60 independent runs on the 18D
stiff ridge with fixed isotropic chords and online tuning disabled, using
all 17 reflection phantoms per replacement reduced the
observed log-evidence RMSE from 0.658 to 0.605 nats. The paired 95% interval
for the change spanned zero. The mean quoted uncertainty fell much more,
from 0.456 to 0.239 nats. Classic two-sigma intervals covered the known
evidence on 52 of 60 runs, and conditioned intervals covered it on 27.
The conditioned estimates varied by 0.607 nats (SD) across runs, exceeding
both average quoted uncertainties.
`Ridge comparison and per-run results <https://github.com/Joshuaalbert/jaxns/blob/93273d0/benchmarks/issue_312/reflection_defaults.md#does-conditioning-reduce-log-evidence-rmse-at-18-cycles>`_.

With two coordinate sweeps and online tuning disabled on the same ridge,
a separate 30-tree study gave
classic and conditioned RMSEs of 0.371 and 0.280 nats. The two-sigma
intervals covered on 30/30 and 26/30 trees respectively. These runs
conditioned on 18 of 35 saved endpoints per chain. The sampler settings and
the number of endpoints affect how informative a run's phantoms are.

For an evidence point estimate, use conditioning when repeat runs on a
representative problem with known evidence show a reduction in RMSE. On an
unfamiliar target, report the classic result alongside the conditioned one.
If the uncertainty affects a decision, repeat the nested run with independent
seeds and report the between-run spread. When a reference is available,
check how often each interval covers it. Both single-run uncertainties can
understate the error, especially when chains mix poorly or miss a mode.

Collecting intermediate states
------------------------------

Enable collection when constructing the runner.

.. code-block:: python

   import jax
   from jaxns.core import NestedSampler

   nested_sampler = NestedSampler(
       model=model,
       collect_phantom_samples=True,
   )
   state = nested_sampler.run(key=jax.random.PRNGKey(0))
   results = state.to_result().trim()

The final state of each chain is the classic replacement. With collection
enabled, ``UniDimSliceSampler`` retains the preceding ``num_slices - 1``
states. ``ReflectionSampler`` retains the preceding ``num_cycles - 1``
cycle endpoints. Both runners default to reflection. Its cycle count is ``max(18, D)`` for D scalar
unit-cube coordinates. Prior draws have no intermediate states. State and checkpoint
memory increase in proportion to the retained count.

The runner owns collection even when an explicit sampler is supplied.
It requests either all intermediate states or zero, according to
``collect_phantom_samples``. For direct low-level calls, the sampler accepts
``num_phantom_samples`` and validates that it lies between zero and
``num_slices - 1`` or ``num_cycles - 1``, respectively. Direct reflection
calls infer D from the seed. Specify ``num_cycles`` to query
``max_num_phantom()`` before a seed is available. A shorter evidence-time
prefix remains an independent choice.

Continuation requires the saved phantom width to match this policy. Older runs
that retained only a shorter prefix remain readable for analysis, but should be
continued with the code and collection settings that produced them. Missing
intermediate states cannot be reconstructed retrospectively.

Comparing estimates from one run
--------------------------------

Call ``sample_evidence`` twice on the same results. Use the same evidence key
and number of draws to make the comparison reproducible.

.. code-block:: python

   evidence_key = jax.random.PRNGKey(1)
   classic = results.sample_evidence(4096, key=evidence_key)
   conditioned = results.sample_evidence(
       4096, key=evidence_key, phantom_conditioning=True,
   )
   print("Classic", classic.log_Z_mean, classic.log_Z_uncert)
   print("Phantom-conditioned", conditioned.log_Z_mean, conditioned.log_Z_uncert)

The default ``num_phantoms=None`` uses all saved states for conditioning. To
reduce analysis cost, pass a positive prefix length up to the retained count
in the conditioned call. JAXNS slices ``log_L_phantom[:, :num_phantoms]``
before compiling the evidence kernel. Increasing the number of evidence draws
reduces Monte Carlo noise in the summary of this tree. Independent nested
runs measure how that summary varies with the sampled tree.

``state.expected_log_Z_mean`` and ``state.expected_log_Z_uncert`` provide the
classic expectation calculation for goal conditions. Results carry those
estimates in ``log_Z_mean`` and ``log_Z_uncert``. Calling
``sample_evidence`` leaves them unchanged and returns a separate ensemble
with its own Monte Carlo mean and uncertainty.

The JAXNS v3 paper describes the statistical model and its calibration
experiments. `Phantom-Conditioned Nested Sampling <https://arxiv.org/abs/2609.32120>`_.
