# Curved-ridge sampler experiments

[Issue #312](https://github.com/Joshuaalbert/jaxns/issues/312) contains the original pRT report and the 18-dimensional analytic ridge. The experimental scripts, raw measurements, plots and reproduction instructions are preserved at [commit c951616](https://github.com/Joshuaalbert/jaxns/tree/c951616fe890a5c437a7d33c680d2761f3ed36dc/benchmarks/issue_312). This commit remains in the history of PR #314. Use that revision when reproducing an experimental result.

| Experiment | Measurements |
|---|---|
| Contour covariance and isotropic directions | [30-seed ridge comparison and straight controls](https://github.com/Joshuaalbert/jaxns/blob/c951616fe890a5c437a7d33c680d2761f3ed36dc/benchmarks/issue_312/REPORT.md) |
| Locally selected GMM directions | [100-iteration fit and angular-density correction](https://github.com/Joshuaalbert/jaxns/blob/c951616fe890a5c437a7d33c680d2761f3ed36dc/benchmarks/issue_312/LOCAL_GMM_REPORT.md) |
| Exact Hessian directions | [Known-peak analytic geometry, evidence and marginals](https://github.com/Joshuaalbert/jaxns/blob/c951616fe890a5c437a7d33c680d2761f3ed36dc/benchmarks/issue_312/HESSIAN_REPORT.md) |
| Fixed midpoint reflections | [30-seed evidence and posterior comparison](https://github.com/Joshuaalbert/jaxns/blob/c951616fe890a5c437a7d33c680d2761f3ed36dc/benchmarks/issue_312/REFLECTION_REPORT.md) |
| Adaptive midpoint reflections | [Online tuning, fixed and frozen comparisons](https://github.com/Joshuaalbert/jaxns/blob/c951616fe890a5c437a7d33c680d2761f3ed36dc/benchmarks/issue_312/REFLECTION_ONLINE_REPORT.md) |

The [supported sampler guide](../../docs/user-guide/constrained_samplers.rst) describes the production implementation. In particular, its Hessian scale uses the peak observed before dispatch. The historical analytic comparison used the known toy maximum.

## Production kernels on one fixed contour

[check_ridge_contour.py](check_ridge_contour.py) starts 512 chains at independent, exact draws ten log-likelihood units below the peak. The comparison uses a separate eligible donor population. Hessian scaling sees only the largest seed likelihood. The reflection row uses nine cycles of ten midpoint steps. All five configurations returned strict replacements.

| Kernel | Mean logical model calls per child | RMS change in ridge coordinate | RMS change in inert coordinate |
|---|---:|---:|---:|
| Isotropic slices | 1571 | 0.0041 | 0.0049 |
| Whitened slices | 1596 | 0.0089 | 0.0107 |
| Whitened slices with 25% differential directions | 1579 | 0.0073 | 0.0152 |
| Exact-Hessian slices | 491 | 0.0028 | 0.3060 |
| Midpoint reflections | 256 | 0.0305 | 0.0529 |

The 25% mixture moved farther in the inert coordinate and less far along the curve than whitening alone. The comparison measures displacement on one contour. Evidence accuracy and between-contour decorrelation require independent nested runs. A differentiated model call includes more computational work than an ordinary likelihood call.

## Standard reflection test and two-sigma coverage

The standard case `stiff_curved_ridge18` uses the reported 18D model, stiff width `1e-5`, 150 roots, uniform allocation, the default depth condition and `ReflectionSampler(num_cycles=36, coordinate_slices=True, adapt_step_size=False, adapt_velocity=False)`. Two random sweeps give every coordinate two full chords per replacement. Each chord is followed by the usual dense reflection trajectory. Its reference log evidence is approximately −2.13 × 10⁻²² after accounting for the fourteen Gaussian tails outside the cube. The suite runs with phantom collection on and off. The classic and Monte Carlo estimates must each enclose the reference within two quoted standard deviations. [Standard test](../../cicd/tests/test_ns_standard_problems.py) and [normalized likelihood](../../cicd/tests/stiff_ridge.py).

The following historical comparisons used fixed settings. The previous default used 18 isotropic chords and ten midpoint steps per cycle. See the [online tuning study](../issue_317/README.md) for the current defaults. The phantom-off case passes on seed 42. On 30 fresh seeds, joint two-sigma coverage rose from 20/30 to 29/30, with mean work increasing from 1.45M to 2.91M logical calls. With these settings the phantom-conditioned estimate on seed 42 missed at 2.23 quoted SD. [Default selection and coverage](reflection_defaults.md) and [per-seed measurements](reflection_defaults.csv).

### Coordinate sweeps and the 18-cycle default

These are paired CPU runs on 30 independent trees (seeds 300–329, JAX 0.12.1), at the same root budget and stopping condition. Both modes use the standard evidence key and 1,000 draws. The two-sweep run conditions on the first 18 of 35 endpoints. The 18-cycle run uses all 17 available endpoints. [Per-tree results](reflection_coordinate_validation.csv)

| Ordinary chords | Cycles | Mean model calls | Classic MC RMSE (nats) | Conditioned RMSE (nats) | Classic within 2 SD | Conditioned within 2 SD |
|---|---:|---:|---:|---:|---:|---:|
| Isotropic | 18 | 2.90M | 0.609 | 0.593 | 26/30 | 15/30 |
| Coordinate | 36 | 3.47M | 0.371 | 0.280 | 30/30 | 26/30 |

The eight-tree exploratory comparison used seeds 200–207. On those seeds two sweeps improved conditioned RMSE but increased classic RMSE, with classic coverage decreasing from 8/8 to 5/8. These historical controls keep online tuning disabled. Reproduce the validation comparison with `python -m benchmarks.issue_312.check_reflection_coverage --coordinate-slices --num-cycles 36 --start 300 --count 30` and with `--num-cycles 18 --start 300 --count 30` from the repository root with this checkout installed. [Additional controls](https://github.com/Joshuaalbert/jaxns/issues/315#issuecomment-7663917421)

### Original nine-cycle setting

On the standard seed 42 the classic estimate was −1.078 ± 0.466, the classic Monte Carlo estimate was −1.081 ± 0.454, and the phantom-conditioned estimate was −1.074 ± 0.260. Both collection modes missed the two-sigma target with nine cycles.

Thirty separate nested trees (seeds 0–29) gave the following coverage. Each tree retained eight cycle endpoints per chain and used 1,000 common-key evidence draws for each Monte Carlo estimate. The coverage denominator is the number of independent trees. The interval column is a 95% Wilson interval for the observed coverage fraction. [Per-seed results](reflection_coverage.csv).

| Estimate | Mean log evidence error (nats) | RMSE (nats) | Mean quoted SD (nats) | Within two sigma | Coverage interval |
|---|---:|---:|---:|---:|---:|
| Classic expectation | −0.303 | 0.868 | 0.462 | 21/30 (70%) | 52–83% |
| Classic Monte Carlo | −0.309 | 0.871 | 0.457 | 21/30 (70%) | 52–83% |
| Phantom-conditioned Monte Carlo | −0.565 | 1.141 | 0.270 | 13/30 (43%) | 27–61% |

Median peak gap was 1.13 nats. Median posterior widths for the ridge coordinate and the two inert coordinates were 0.142, 0.194 and 0.201, against the uniform value 0.289. The Gaussian control width was 0.0490 against 0.0500. A run used 1.45 million logical model calls on average, counting each differentiated evaluation once.

From the repository root, reproduce the coverage run with `PYTHONPATH=src:. JAX_PLATFORMS=cpu python -m benchmarks.issue_312.check_reflection_coverage`. The table uses the supported model's default cube precision and CPU execution. [Coverage driver](check_reflection_coverage.py).
