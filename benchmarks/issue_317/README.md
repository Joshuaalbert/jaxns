# Does online reflection tuning bias nested sampling?

**The first tuning rule produced a reproducible negative log-evidence shift on Rosenbrock.**
Giving each new velocity estimate 70% of the weight in log space shifted the
mean by −0.098 nats against independent replay on 512 new seeds. With the
10% update in this PR the corresponding shift was +0.009 nats on 576 fresh
seeds, with a 95% interval of [−0.042, +0.059]. None of the six
online-minus-replay intervals for log evidence excluded zero at 10%.

The intervals still allow small effects. The correlated mixture also has
appreciable **absolute bias**, including under independent replay.
Check component weights and repeat difficult runs before relying on quoted
uncertainties. Better exploration of some coordinates does not establish
that every mode survived.

## Choosing the reflection defaults

`ReflectionSampler()` uses a random sweep of coordinate slices, learns the
central step size and keeps unit velocity scales. It uses `max(18, D)` cycles
to allow at least one ordinary slice along each of the D cube coordinates.
Set `adapt_velocity=True` to enable the diagonal update studied below.
The bias-study drivers set their cycle counts and velocity policy explicitly.

A separate stress test used the 64D Rosenbrock log likelihood
`-sum(100 * (x[1:] - x[:-1]**2)**2 + (1 - x[:-1])**2)` with independent
uniform priors on [−5, 5], 1,920 roots, uniform allocation, default depth
and phantoms off. Forward and backward quadrature of the adjacent-coordinate
factors gave a reference log evidence of −298.0541896754. With a learned
step size on six matched seeds
(2364000–2364005), learning the velocity scales increased log-evidence
RMSE from 2.688 to 13.113 nats at 18 cycles and from 0.472 to 7.084 nats
at 64 cycles. This is why diagonal scaling is opt-in.

On 16 additional matched seeds (2364100–2364115), we kept unit scales
and varied the cycle count. The mean error column gives the RMS error of
marginal means in reference standard deviations. Width error is the RMS
fractional error of marginal standard deviations. Both average over seeds
and coordinates. Calls count one gradient as one logical evaluation.

| Cycles | Central step | Log-evidence RMSE (nats) | Mean error | Width error | Two-sigma coverage | Mean calls |
|---:|---|---:|---:|---:|---:|---:|
| 18 | Fixed | 2.394 | 0.084 | 0.237 | 0/16 | 158.8M |
| 18 | Learned | 1.869 | 0.083 | 0.198 | 4/16 | 155.8M |
| 64 | Fixed | 0.644 | 0.015 | 0.043 | 12/16 | 555.6M |
| 64 | Learned | 0.735 | 0.016 | 0.042 | 12/16 | 555.0M |

Longer chains improved marginal means and widths at about 3.5 times the
cost. Neither step policy won consistently. With 64 cycles, the reference
evidence still fell outside twice the quoted uncertainty in four runs
for each policy. Use independent runs to check accuracy on hard problems.

## What the bias-study controls measure

The bias study used 150 roots, uniform allocation, the default replacement width
`min(150, 10 D)`, one depth with `dlogZ=log1p(1e-3)`, and coordinate slices.
Each replacement used 18 cycles of one ordinary chord and ten midpoint steps
unless explicitly stated below. The initial central step was 0.003 with
independent 20% jitter. No pilot is required in normal use.

- **Fixed** disables both adaptation flags and keeps the original jitter.
- **Online** learns from the same run. Every cycle draws a short, central
  or long step with equal probability. At a batch boundary after at least
  150 replacements, the central step moves toward the best normalised
  displacement per model call and the diagonal velocity scales move toward
  relative seed spreads. The [sampler guide](../../docs/user-guide/constrained_samplers.rst)
  describes the update and its limits.
- **Pilot** is an independent online run. We record its central step and
  velocity vector at each update, using the pilot seed equal to the paired
  seed plus 1,000,000. These pilots are used only for the study.
- **Replay** uses the same random seed as the paired online run, with the
  sequence of settings supplied by its independent pilot. The update index
  follows the replay's completed batches. A shorter run uses the prefix and
  a longer run holds the last setting. Replay retains the random step choices
  and jitter. It cannot learn from its own movements.

Online minus fixed measures the overall change in algorithm, including
the random short and long steps. **Online minus replay** more directly
measures the effect of learning from the same run. A frozen midpoint
path is reversible, but future seeds can be related to the points that
determined the settings. Replay breaks that feedback. It matches by update
index, so equivalent indices can correspond to different likelihood contours.

The unit of replication is one independent seed or matched seed pair.
Bias is the mean signed estimate minus the reference. RMSE is the square
root of the mean squared error and includes both bias and scatter.
Intervals are pointwise 95% Student t intervals for mean errors or paired
differences across seeds. They describe uncertainty about the *mean*.
Coverage is the fraction of individual runs whose own estimate was within
two quoted standard deviations of the reference. The intervals have no
multiple-testing correction. We used fresh seeds to check the initial
signals and kept each cohort separate.

## Why the velocity update changed

In the [initial 240 pairs per problem](initial.csv.gz), a 70% velocity
update gave online-minus-replay differences of −0.111 [−0.199, −0.023]
nats on Rosenbrock and −0.084 [−0.151, −0.017] on the ridge. The other four
intervals included zero. We then tested each control separately on
[512 new seeds per problem](controls.csv.gz).

| 70% update, mean signed log-evidence error in nats | Fixed | Step only | Velocity only | Both | Independent replay | Both minus replay, 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Rosenbrock 10D | +0.013 | +0.027 | −0.080 | −0.073 | +0.025 | −0.098 [−0.155, −0.040] |
| Curved ridge 18D | −0.022 | −0.017 | −0.026 | −0.002 | −0.003 | +0.001 [−0.051, +0.053] |

The ridge shift did not replicate. On Rosenbrock the two settings that
learned velocity showed similar negative errors. The probability of a
negative first coordinate was also 0.00188 higher with both controls than
under replay [0.00023, 0.00354]. We therefore slowed the velocity update
and kept the same step-size rule. We did not optimise this rate over a grid.

## Results with both controls enabled

The [fresh six-problem study](defaults.csv.gz) uses the 10% velocity update.
All evidence results below use the deterministic classic estimate, with
phantoms off. The final column gives mean logical model calls in millions
for fixed and online sampling. Each gradient counts as one model call.
Compilation, host time and evidence postprocessing are excluded.

| Problem | Pairs | Fixed bias | Online bias | Replay bias | Online minus replay, 95% interval (nats) | RMSE fixed → online | Online coverage | Calls fixed → online |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Curved ridge 18D | 240 | +0.021 | −0.005 | −0.020 | +0.014 [−0.058, +0.086] | 0.439 → 0.458 | 96.3% | 1.741 → 1.719 |
| Rosenbrock 10D | 576 | −0.064 | +0.017 | +0.009 | +0.009 [−0.042, +0.059] | 0.571 → 0.513 | 93.8% | 2.095 → 2.093 |
| Curved Gaussian 8D | 240 | +0.011 | +0.031 | −0.001 | +0.033 [−0.015, +0.080] | 0.328 → 0.347 | 94.2% | 0.969 → 0.965 |
| Periodic Jones | 240 | −0.008 | +0.006 | +0.009 | −0.003 [−0.030, +0.024] | 0.227 → 0.202 | 95.4% | 0.637 → 0.635 |
| Correlated mixture 8D | 240 | −0.066 | −0.104 | −0.132 | +0.027 [−0.064, +0.119] | 0.611 → 0.618 | 68.8% | 1.040 → 1.038 |
| Spike and slab 10D | 240 | +0.015 | +0.014 | +0.011 | +0.003 [−0.041, +0.048] | 0.384 → 0.387 | 90.4% | 0.886 → 0.878 |

The Rosenbrock online-minus-fixed difference was +0.082 [0.023, 0.140]
nats. The fixed arm itself averaged low on these seeds, while online, pilot
and replay each had intervals containing the truth. The largest absolute
bias was on the correlated mixture. Its online mean error was −0.104
[−0.182, −0.027] nats. Its replay error was −0.132 [−0.206, −0.058] nats.
The difference between them is imprecise. These data do not resolve the
cause of the missing component mass.

### Posterior checks

Each error is the posterior-weighted mean of the stated observable minus
its known expectation. For a mixture, the observable at each point is the
first component's likelihood contribution divided by the total likelihood.
Its expectation is the component's normalised contribution to the evidence.
For the ridge we centre the squared distance at the true mean so that
estimating a mean from the same tree cannot lower the result mechanically.

| Observable | Truth | Online bias | Online minus replay, 95% interval | RMSE fixed → online |
|---|---:|---:|---:|---:|
| Ridge, (x₁ − 0.5)² | 1/12 | +0.00004 | +0.00198 [−0.00336, +0.00732] | 0.02902 → 0.02883 |
| Rosenbrock, P(x₀ < 0) | 0.02523 | −0.00012 | −0.00097 [−0.00262, +0.00068] | 0.01509 → 0.01420 |
| Curved Gaussian, mean x₀ | 2.64448 | +0.00068 | −0.00209 [−0.00826, +0.00408] | 0.06807 → 0.03412 |
| Jones, mean cosine of phase | −0.01264 | −0.00281 | −0.00321 [−0.01190, +0.00548] | 0.12009 → 0.04636 |
| Correlated mixture, component mass | 0.56000 | −0.14945 | +0.00601 [−0.04382, +0.05583] | 0.32747 → 0.34045 |
| Spike and slab, component mass | 0.38882 | −0.05727 | −0.02452 [−0.05612, +0.00708] | 0.24893 → 0.24925 |

The 10D spike-and-slab mass difference against **fixed** was −0.03749
[−0.07337, −0.00160]. On [1,536 fresh pairs](mixture.csv.gz) that difference
was +0.00692 [−0.00780, +0.02164]. Online minus replay was +0.00487
[−0.00748, +0.01722]. The fixed, online and replay mass errors were
−0.05422, −0.04730 and −0.05217 respectively. Online minus replay log
evidence was +0.00757 [−0.00994, +0.02508] nats. This repeat supports
a persistent mass error common to the methods. A single observable per
problem cannot establish that every posterior direction mixes well.

### Ridge coverage with phantoms

[Thirty fresh paired trees](ridge_coverage.csv) used both 18 and 36
adaptive cycles. The Monte Carlo estimates use 1,000 draws, key 20260823,
and the first min(18, cycles − 1) of the saved intermediate endpoints for
conditioning. Each RMSE below is in nats. The width column is the median
posterior standard deviation of the ridge coordinate over trees.

| Cycles | Classic RMSE, coverage | Classic MC RMSE, coverage | Conditioned RMSE, coverage | Ridge width |
|---|---:|---:|---:|---:|
| 18 | 0.413, 30/30 | 0.414, 30/30 | 0.251, 29/30 | 0.210 |
| 36 | 0.447, 29/30 | 0.448, 28/30 | 0.242, 28/30 | 0.227 |

Both inert widths were near 0.289. The ridge coordinate should have the
same width. Its narrower spread shows a remaining mixing problem even
when the evidence looks accurate. On the separate regression seed 42 the
18-cycle classic estimate was +0.336 ± 0.457 nats. The conditioned estimate
missed the two-sigma target at both 18 cycles (+0.507 ± 0.233) and
36 cycles (+0.499 ± 0.214) on the local x86 CPU. The original fixed two-sweep
regression keeps its original settings, seed, and two-sigma gates for both
estimators. A separate test checks both classic estimates at the new defaults.

## Reproduction

The 25,152 full bias-study trees and 60 coverage trees ran on CPU on
dorrie (Linux arm64, one pinned core per process, Python 3.12.13, JAX
and jaxlib 0.10.0). All six models use float32 cube storage and float64
log likelihoods and evidence. Each run starts from the stated JAX PRNG
seed. The drivers fail on early termination. The reference calculations
use Gaussian integrals, the [normalised ridge](../../cicd/tests/stiff_ridge.py)
and [independent quadrature](references.py). The summary script checks
that all seeds pair exactly, including the pilot offset. The CSV files
contain one row per tree with signed errors, quoted classic uncertainty,
work, update count and final central step.

Run each driver in a separate process from the repository root. The replay
driver instruments the update function only inside that benchmark process.
It uses an ordered host callback to record or replay settings. The library
itself has no such callback.

```bash
export PYTHONPATH=src:. JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
python -m benchmarks.issue_317.references
python -m benchmarks.issue_317.summary benchmarks/issue_317/defaults.csv.gz
mkdir -p /tmp/reflection-runs
python -m benchmarks.issue_317.study rosen 7170000 576 /tmp/reflection-runs/runs.csv
python -m benchmarks.issue_317.replay rosen 7170000 576 /tmp/reflection-runs/replay.csv
python -m benchmarks.issue_317.summary /tmp/reflection-runs
python -m benchmarks.issue_312.check_reflection_coverage --online --coordinate-slices \
  --num-cycles 18 --start 9317000 --count 30 --output /tmp/coverage18.csv
```

| Archive | Ordered problem names | First seed per problem | Count per problem |
|---|---|---|---|
| `initial.csv.gz` | ridge, rosen, curve, jones, css, spike | 3170000 to 3220000 in increments of 10000 | 240 |
| `controls.csv.gz` | ridge, rosen | 5170000, 5180000 | 512 with `--separate` on the study driver |
| `defaults.csv.gz` | rosen, ridge, curve, jones, css, spike | 7170000, 7230000, 7240000, 7250000, 7260000, 7270000 | 576 for rosen, 240 for the others |
| `mixture.csv.gz` | spike | 10170000 | 1536 |

Use consecutive seeds starting at each first seed. For coverage, repeat the
last command at 36 cycles. The first two archives used the prototype's
0.7 weight on new log scales and 0.3 on previous log scales. They accumulated
per-cycle jumps after the scan. The final code uses a 0.1 weight and
accumulates the same three totals inside the scan to bound temporary storage.
Small floating-point differences can change individual nested trees.
