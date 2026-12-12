# Reflection defaults on the stiff ridge

The target is the original 18-dimensional sinusoidal ridge with stiff width `1e-5`. Every run used 150 roots, uniform allocation, the default replacement width and one depth epoch ending at `dlogZ=log1p(1e-3)`. The defaults study used `collect_phantom_samples=False`. The driver checked that both the allocated phantom width and the recorded phantom count were zero. [Likelihood](../../cicd/tests/stiff_ridge.py) and [coverage driver](check_reflection_coverage.py).

For each tree, we check the interval of two quoted standard deviations around the classic expectation and the corresponding interval around the mean of 1,000 classic shrinkage draws. Joint coverage requires both intervals to contain the known log evidence, effectively zero. All settings use the same seed for the shrinkage draws as the standard test. Each independent trial starts a fresh nested tree. The posterior widths use the classic evidence weights. The reference widths are 0.2887 for the ridge coordinate and both inert coordinates, and 0.0500 for the Gaussian control.

## Screening

Seeds 0–7 compare a fresh Gaussian velocity each cycle against more midpoint steps per velocity. Every cycle includes one full-chord isotropic slice. Step size has the kernel's independent 20% jitter. The initial eight settings vary the number of cycles, the number of steps and the nominal step size. Two follow-up settings bracket the 36-cycle result at 24 and 72 cycles with ten steps. The ten-step path gave a better combination of peak recovery, marginal widths and work than extending paths to 30 or 50 steps.

| Cycles | Midpoint steps | Step size | Both within two SD | Classic RMSE (nats) | Median peak gap (nats) | Mean calls (M) |
|---:|---:|---:|---:|---:|---:|---:|
| 9 | 10 | 0.003 | 7/8 | 0.513 | 1.08 | 1.45 |
| 9 | 30 | 0.003 | 6/8 | 0.656 | 2.79 | 2.40 |
| 9 | 50 | 0.0015 | 6/8 | 0.915 | 3.03 | 3.58 |
| 18 | 10 | 0.003 | 6/8 | 0.628 | 1.02 | 2.98 |
| 18 | 30 | 0.003 | 7/8 | 0.560 | 3.25 | 4.95 |
| 18 | 50 | 0.0015 | 6/8 | 0.659 | 2.48 | 7.28 |
| 24 | 10 | 0.003 | 7/8 | 0.581 | 1.14 | 3.83 |
| 36 | 10 | 0.003 | 8/8 | 0.294 | 1.26 | 5.70 |
| 36 | 30 | 0.003 | 8/8 | 0.280 | 2.85 | 10.00 |
| 72 | 10 | 0.003 | 7/8 | 0.467 | 0.93 | 11.80 |

## Independent comparison

On seeds 100–129 we compared the original nine cycles and the 24-, 36- and 72-cycle ten-step settings on matched initial populations. We also included 18 cycles as a lower-cost control after seeing the initial 36-cycle results. For default selection we looked for at least 27 of 30 trees passing both checks, improved classic RMSE and improved flat-coordinate widths relative to nine cycles. At this sample size 26/30 gives a 95% Wilson upper limit below nominal two-sigma coverage. We prefer the least expensive qualifying setting and check the existing release seed 42 separately. Seed 42 is excluded from all screening and comparison statistics.

| Cycles | Mean classic error (nats) | Classic / MC RMSE (nats) | Mean classic / MC SD (nats) | Joint coverage (95% Wilson) | Mean calls (M) |
|---:|---:|---:|---:|---:|---:|
| 9 | −0.246 | 0.888 / 0.889 | 0.461 / 0.456 | 20/30 (49–81%) | 1.450 |
| 18 | +0.095 | 0.512 / 0.512 | 0.459 / 0.457 | 29/30 (83–99%) | 2.909 |
| 24 | +0.012 | 0.503 / 0.504 | 0.460 / 0.457 | 28/30 (79–98%) | 3.906 |
| 36 | +0.010 | 0.406 / 0.404 | 0.460 / 0.455 | 29/30 (83–99%) | 5.680 |
| 72 | +0.068 | 0.387 / 0.387 | 0.459 / 0.455 | 30/30 (89–100%) | 11.678 |

| Cycles | Median width x1 (ridge) | x16 (inert) | x17 (inert) | x5 (Gaussian) | Median peak gap (nats) |
|---:|---:|---:|---:|---:|---:|
| 9 | 0.1409 | 0.1936 | 0.1802 | 0.0501 | 1.175 |
| 18 | 0.1995 | 0.2400 | 0.2240 | 0.0497 | 1.006 |
| 24 | 0.2133 | 0.2563 | 0.2419 | 0.0499 | 1.105 |
| 36 | 0.2365 | 0.2812 | 0.2568 | 0.0500 | 1.199 |
| 72 | 0.2765 | 0.2728 | 0.2794 | 0.0498 | 1.090 |

Eighteen cycles was the least expensive qualifying setting tested. Relative to nine cycles the reduction in classic RMSE was 0.376 nats (pointwise 95% paired bootstrap interval 0.159–0.585, 30,000 resamples of the 30 seeds, RNG seed 31236). The classic and MC intervals each covered on 29/30 trees. At nine cycles their counts were 21/30 and 20/30. The ridge and inert marginals still ran narrow at 18 cycles. Seventy-two cycles recovered all three median widths to within 6% of the reference at four times the work of 18 cycles.

Runs used JAX and jaxlib 0.11.1, Python 3.12.9 and one pinned logical CPU per process on an Intel Core i7-8750H. The production model uses float32 cube coordinates and float64 evidence arithmetic. Each gradient counts as one logical model call. The work column excludes compilation and evidence postprocessing. Raw rows preserve both estimators, their uncertainties, the peak gap, four marginal widths and the logical call count for each seed. [Per-seed results](reflection_defaults.csv).

## Standard seed 42

The 18-cycle default was chosen before running this seed. With phantoms off the unchanged pytest case passed. The classic expectation was +0.00986 ± 0.46066 nats and classic Monte Carlo gave −0.00516 ± 0.46855. The run used 2,868,608 logical calls and reached 1.070 nats below the analytic peak. With nine cycles the respective estimates missed by 2.31 and 2.38 quoted SD. [Standard test](../../cicd/tests/test_ns_standard_problems.py).

As a separate check, enabling phantom retention gave the same classic tree. The test conditioned on the 17 intermediate endpoints per replacement. Its estimate of −0.52020 ± 0.23379 missed the reference by 2.23 quoted SD. The 30-tree comparison above measures phantom-off coverage only.

## Does conditioning reduce log-evidence RMSE at 18 cycles?

Across 60 trees, conditioning reduced the observed RMSE by 8%, from 0.658 to 0.605 nats. The two cohorts moved in opposite directions. The paired 95% bootstrap interval for the combined difference spans zero. [Per-tree estimates and quoted uncertainties](reflection_phantom_18cycles.csv).

| Seeds | Classic MC RMSE (nats) | Conditioned MC RMSE (nats) | Conditioned minus classic RMSE, 95% interval (nats) | Classic within two SD | Conditioned within two SD |
|---|---:|---:|---:|---:|---:|
| 100–129, used to select the default | 0.512 | 0.562 | +0.049 [−0.095, +0.206] | 29/30 | 17/30 |
| 130–159, fresh | 0.777 | 0.646 | −0.131 [−0.268, +0.006] | 23/30 | 10/30 |
| All 60 | 0.658 | 0.605 | −0.053 [−0.155, +0.054] | 52/60 | 27/60 |

Each tree retained all 17 intermediate reflection endpoints per chain. We computed the MC mean of log evidence twice from that tree, using the same evidence key and 1,000 draws each time. Only the conditioning changed. On seeds 100–129, both classic evidence estimates, their quoted SDs, the peak gap, four marginal widths and the model-call count exactly matched the archived phantom-off runs. The intervals use 100,000 paired bootstrap resamples of whole trees (RNG seed 3121817), preserving 30 trees per cohort in the combined comparison.

The average quoted SD fell from 0.456 to 0.239 nats, substantially more than the observed RMSE. Across-tree SD fell from 0.663 to 0.607 nats and mean error moved from +0.028 to −0.065 nats. The conditioned two-SD interval covered the truth on 45% of trees.

## Reproduction

From the PR worktree run the following command. Set `--start 0 --count 8` and use the cycles, steps and step size from a screening row to reproduce that row. The original nine-cycle study with phantoms is still available through the driver's no-argument invocation.

```bash
PYTHONPATH=src:. JAX_PLATFORMS=cpu conda run -n jaxns_py python \
  -m benchmarks.issue_312.check_reflection_coverage \
  --no-phantoms --num-cycles 18 --num-bounces 10 --step-size 0.003 \
  --start 100 --count 30 --output /tmp/reflection-18.csv
```

For the paired conditioning comparison, omit `--no-phantoms` and use `--start 100 --count 60`. The output contains both estimates from each tree.
