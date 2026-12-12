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

[check_ridge_contour.py](check_ridge_contour.py) starts 512 chains at independent, exact draws ten log-likelihood units below the peak. The comparison uses a separate eligible donor population. Hessian scaling sees only the largest seed likelihood. All five configurations returned strict replacements.

| Kernel | Mean logical model calls per child | RMS change in ridge coordinate | RMS change in inert coordinate |
|---|---:|---:|---:|
| Isotropic slices | 1571 | 0.0041 | 0.0049 |
| Whitened slices | 1596 | 0.0089 | 0.0107 |
| Whitened slices with 25% differential directions | 1579 | 0.0073 | 0.0152 |
| Exact-Hessian slices | 491 | 0.0028 | 0.3060 |
| Midpoint reflections | 256 | 0.0305 | 0.0529 |

The 25% mixture moved farther in the inert coordinate and less far along the curve than whitening alone. The comparison measures displacement on one contour. Evidence accuracy and between-contour decorrelation require independent nested runs. A differentiated model call includes more computational work than an ordinary likelihood call.
