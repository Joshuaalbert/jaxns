# JAXNS performance benchmarks

Compare changes to the sampler and runners on three challenging 18D targets
with inexpensive analytic likelihoods. Both the accuracy and timing suites
run the four combinations of `uniform` and `evidence_improving` with the
`UniDimSliceSampler(num_slices=90)` and the default `ReflectionSampler()`. Leave every other sampler and
runner setting at its library default. For the current release that includes
whitening for slice sampling, online step adaptation for reflection sampling,
`30 * D` roots, the default remaining-evidence cutoff and no phantoms.

See the [CPU baseline](baseline.md) and [historical studies](history.md).
The [models](problems.py), [runner](run.py) and [report](report.py) are
separate so that a user can reuse just the sampling example.
For a complete science application, see the [pulsar timing showcase](../showcase/pulsar/README.md).

## A single run

Run from the checkout root with the package installed from this revision.
The following example uses the ridge from the standard tests.

```python
import jax

from benchmarks.problems import problem
from jaxns.constrained_sampler import ReflectionSampler, UniDimSliceSampler
from jaxns.core import NestedSampler

model = problem("ridge").model
model.sanity_check(jax.random.PRNGKey(42))
runner = NestedSampler(
    model=model,
    allocation_target="uniform",
    sampler=ReflectionSampler(),
)
state = runner.run(key=jax.random.PRNGKey(100))
result = state.to_result()
print(result.log_Z_mean, result.log_Z_uncert, result.total_num_likelihood_evaluations)

def precise(state):
    return bool(state.expected_log_Z_uncert <= 0.2)

if not int(state.termination_reason) and not precise(state):
    state = runner.resume_until_goal(state, precise)
if int(state.termination_reason) or not bool(state.depth_reached) or not precise(state):
    raise RuntimeError("The requested precision was not reached.")
print(state.expected_log_Z_mean, state.total_num_likelihood_evaluations)
```

Omitting `sampler` selects the same reflections. Set
`sampler=UniDimSliceSampler(num_slices=90)` for the slice comparison. Change
`allocation_target` to `"evidence_improving"` for the other allocation.
Starting with `run()` captures the ordinary result before any extra work.
If only the precision goal matters, use
`runner.run_until_goal(lambda s: int(s.goal_loop_iter) > 0 and precise(s), key=key)`
with an explicit random key. The iteration guard skips the initial roots.

## Accuracy and efficiency

```bash
python -m pip install -e '.[distributed]'
export JAX_ENABLE_X64=1
export PYTHONPATH="$PWD/src:$PWD"
export JAX_PLATFORMS=cpu
python -m benchmarks.run accuracy --output benchmarks/raw/accuracy --plots
python -m benchmarks.report benchmarks/raw/accuracy > benchmarks/raw/accuracy.csv
```

| Problem | Likelihood under a uniform cube prior | Posterior error per run |
| --- | --- | --- |
| `ridge` | 18D [sinusoidal ridge](../cicd/tests/stiff_ridge.py), width `1e-5`, 14 Gaussian coordinates and two inert coordinates | Largest absolute fractional width error over the ridge coordinate and the two inert coordinates |
| `weak` | 18D mixture with 95% at 0.30 and 5% at 0.70 on each axis, widths 0.065 and 0.055 | Estimated weak component mass minus 0.05, using posterior-weighted component probabilities |
| `many` | 18D product with two symmetric peaks on each of eight axes and ten Gaussian axes | Total variation distance, half the sum of absolute errors in the 256 orthant probabilities |

The Gaussian factors in the mixtures are normalized on the cube. The ridge
reference includes the small Gaussian tail correction. All three have log
evidence zero to the precision relevant here.

- The default cohort uses 30 independent seeds from 100 through 129. Start
  with `--problem many --seeds 2` for a short smoke test. Use a fresh output
  directory per revision. Each invocation creates files exclusively.
- For parallel jobs, split over `--problem`, `--allocation`, `--sampler` or
  disjoint `--start` and `--seeds` ranges. Pass all output directories to
  the report together. It checks paired seeds and a full four-way comparison
  for each included problem and execution mode.
- Bias is the mean signed error in log evidence. RMSE is the square root of
  the mean squared error. Both are in nats. The report also gives the mean
  quoted uncertainty, mean and sample standard deviation of errors divided by
  that uncertainty, and the fraction within two quoted standard deviations.
- `mean_evals` measures default work. `evals_to_target` includes the default
  run and any continuation to `--target` (default 0.2 nats). The check occurs
  at completed depth boundaries. A hard stop counts as a miss. If any seed
  misses, the report gives the success count and mean work spent and leaves
  cost to target and goal accuracy blank. Check `goal_rmse` alongside cost.
  Reaching a quoted uncertainty does not establish accuracy. Evaluation counts
  use JAXNS's logical work counter. Each reflection midpoint counts as a
  gradient evaluation and the endpoint as a likelihood evaluation. Their
  wall costs can differ substantially.
- `posterior_rmse` uses the per-run error in the table at the default stop.
  For the weak mode, `below_tenth` counts runs with less than one tenth of
  the true mass and `above_half` counts assignments above half the posterior.
- `--plots` writes a corner plot and shrinkage diagnostics for the first
  seed of each setting. To investigate an outlier, rerun its seed with
  `--start SEED --seeds 1 --plots` in a separate directory.

## Matched work on heterogeneous workers

[Measure quasar throughput](quasar_cost.py) on an idle pool after following the
[worker setup in the quasar showcase](../showcase/quasar/README.md#3-start-the-workers).
The model and full inference live in the showcase. This optional timing test
uses the lower-level worker protocol to submit exactly the same requests to
each layout. It has no accuracy or wall-time threshold.

```bash
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python -m benchmarks.quasar_cost --port 5556
```

Each draw starts at the injected parameters with the likelihood threshold eight
nats below the seed. There are 20 isotropic slices per draw. There is no live
population for fitting a covariance. Discard the 40 warm-up draws, then time
three groups of 40 including submission, delivery and acknowledgement. Check
that `compile_s` is zero and `calls_per_draw` agrees across layouts before
comparing wall time for equal work. If the counts differ, report both counts
and throughput. Use `--visits 32` for a smaller execution check.

## Wall time

Time the same ridge, weak-mode and 256-mode problems with seeds 100–104,
the first five seeds of the accuracy study. Each likelihood is inexpensive,
so the timings expose the cost of exploring a thin contour, finding small
components and moving between modes. Compare the evidence and posterior
errors alongside run time. Missing a mode can make a run finish early.

Run the local and distributed measurements separately on idle hardware.
The distributed example starts two real CPU worker processes on one host.
Choose a free port and an unused stack ID in [cpu.toml](cpu.toml).

```bash
python -m benchmarks.run timing --output benchmarks/raw/local
(
  set -e
  config=benchmarks/cpu.toml
  JAX_NUM_CPU_DEVICES=2 jaxns-cli --config "$config" up
  trap 'jaxns-cli --config "$config" down' EXIT
  python -m benchmarks.run timing --config "$config" --output benchmarks/raw/distributed
)
python -m benchmarks.report benchmarks/raw/local benchmarks/raw/distributed > benchmarks/raw/timing.csv
```

For a shorter comparison pass `--problem ridge`, `--problem weak` or
`--problem many` to both timing commands. The report checks for identical
seeds across the two runners for each problem. To compare all measurements
in one CSV, pass the accuracy directory as an additional argument to
`benchmarks.report`. The `suite` column distinguishes the two cohorts.

For an exclusively allocated GPU, substitute [mixed.toml](mixed.toml) and
set its GPU device to the allocated device. The coordinator stays on CPU.
Both worker types use the default batch size of one. Keep each topology in
its own report. The driver only observes the configured pool and submits
scientific work. It never manages its lifecycle.

To check for uneven work, inspect each worker's cumulative `elapsed_s`
using `jaxns-cli --config benchmarks/cpu.toml status` before and after
the run, while the pool is still up. For a cheap likelihood, one worker
may finish before the coordinator can keep the other worker busy.

Use the same model with a running coordinator in a user script as follows.

```python
from jaxns.distributed_core import DistributedNestedSampler

runner = DistributedNestedSampler(model=model, coordinator_port=5555)
finished = runner.run(key=jax.random.PRNGKey(100))
result = finished.to_result()
```

Each problem, allocation and sampler combination runs in a fresh client
process. This bounds the amount of compiled code kept in memory and makes
warm-up costs easier to interpret. The configured worker pool stays up
throughout. The driver runs the settings sequentially. Within a setting
all seeds share the same process and compiled programs.

The timer covers `run()` through synchronization of the scientific state,
including worker registration and transport. It excludes startup, model
validation, key construction, worker status queries, result conversion,
posterior diagnostics and any continuation to a precision goal. A separate
warm-up uses seed 2147483647. If JAX reports compilation
during a later run, the driver records the extra warm-up and repeats the
same seed up to three times. Repeated compilation fails the measurement.
The report gives median and quartiles in seconds. Compilation and warm-up
times include all warm-up attempts. Worker compile seconds sum across
processes and may overlap. Peak RSS is the client process high-water mark
in KiB, including warm-up and earlier seeds for that setting.

The run header records the OS, architecture, backend, worker platforms and batch sizes.
It omits hostnames, worker IDs, device selectors and path-valued XLA options.
Use a commit ID for the revision and keep raw logs private.

Compare revisions on the same host, devices, precision, seed set and
worker configuration. Inspect the recorded resolved budgets, particularly
`delta_K`, which defaults to the root degree for all allocation policies. Use `--revision` for a
source snapshot without Git metadata. Keep raw files and plots local under
`benchmarks/raw/`. Commit only reviewed aggregate comparisons. Shared CI
runs deterministic contract tests and has no wall-time threshold.
