# Earlier benchmark studies

The [current suite](README.md) measures the supported defaults. These links
preserve the scripts, measurements and reports at the last revision before
consolidation. Use that checkout to inspect historical data. For an experiment
that used an older API, follow its report to the original code revision.

| Study | Question or measurement |
| --- | --- |
| [gh117](https://github.com/Joshuaalbert/jaxns/tree/fee9d3d5fdc67b4b4da3bf3ba3de7e3497314e00/benchmarks/gh117) | Constant likelihood and very large sample capacity, testing allocation overhead. |
| [gh123](https://github.com/Joshuaalbert/jaxns/tree/fee9d3d5fdc67b4b4da3bf3ba3de7e3497314e00/benchmarks/gh123) | Gaussian information and evidence errors with and without phantom samples. |
| [gh136](https://github.com/Joshuaalbert/jaxns/tree/fee9d3d5fdc67b4b4da3bf3ba3de7e3497314e00/benchmarks/gh136) | Gradient-guided versus baseline sampling at 8D and 16D. Only the plots were retained. |
| [gh168](https://github.com/Joshuaalbert/jaxns/tree/fee9d3d5fdc67b4b4da3bf3ba3de7e3497314e00/benchmarks/gh168) | Gaussian evidence calibration, runtime and uncertainty before and after a sampler fix. |
| [difficult_problems](https://github.com/Joshuaalbert/jaxns/tree/fee9d3d5fdc67b4b4da3bf3ba3de7e3497314e00/benchmarks/difficult_problems) | Eggbox, Rastrigin, Rosenbrock and spike-and-slab examples. |
| [parallel_problems](https://github.com/Joshuaalbert/jaxns/tree/fee9d3d5fdc67b4b4da3bf3ba3de7e3497314e00/benchmarks/parallel_problems) | Multi-device parallel sampling of a Gaussian problem. |
| [#244](https://github.com/Joshuaalbert/jaxns/tree/fee9d3d5fdc67b4b4da3bf3ba3de7e3497314e00/benchmarks/issue_244) | Batched rejection loops, continuation scheduling, filler calls and end-to-end cost. |
| [#246](https://github.com/Joshuaalbert/jaxns/tree/fee9d3d5fdc67b4b4da3bf3ba3de7e3497314e00/benchmarks/issue_246) | Fitted Gaussian mixture directions, fit placement, isotropic controls and phantom conditioning. |
| [#247](https://github.com/Joshuaalbert/jaxns/tree/fee9d3d5fdc67b4b4da3bf3ba3de7e3497314e00/benchmarks/issue_247) | Matched v2 and v3 release runs over ten problems, with and without phantoms, including stationarity checks. |
| [#249](https://github.com/Joshuaalbert/jaxns/tree/fee9d3d5fdc67b4b4da3bf3ba3de7e3497314e00/benchmarks/issue_249) | Final evidence Monte Carlo batch size, memory and execution time. |
| [#267](https://github.com/Joshuaalbert/jaxns/tree/fee9d3d5fdc67b4b4da3bf3ba3de7e3497314e00/benchmarks/issue_267) | Local and distributed accuracy, worker topology, compilation and throughput. |
| [#270](https://github.com/Joshuaalbert/jaxns/tree/fee9d3d5fdc67b4b4da3bf3ba3de7e3497314e00/benchmarks/issue_270) | Checkpoint overhead during sampling, publication and recovery. |
| [#275](https://github.com/Joshuaalbert/jaxns/tree/fee9d3d5fdc67b4b4da3bf3ba3de7e3497314e00/benchmarks/issue_275) | Periodic charts, seam crossing and the independent Jones quadrature reference. |
| [#284](https://github.com/Joshuaalbert/jaxns/tree/fee9d3d5fdc67b4b4da3bf3ba3de7e3497314e00/benchmarks/issue_284) | Cost of conditioning on a prefix of retained phantoms. |
| [#290](https://github.com/Joshuaalbert/jaxns/tree/fee9d3d5fdc67b4b4da3bf3ba3de7e3497314e00/benchmarks/issue_290) | Frozen thread scheduling, stationary seed selection, geometry overhead and compilation. |
| [#307](https://github.com/Joshuaalbert/jaxns/tree/fee9d3d5fdc67b4b4da3bf3ba3de7e3497314e00/benchmarks/issue_307) | Hot path audit and calibration with full phantom retention. |
| [#312](https://github.com/Joshuaalbert/jaxns/tree/fee9d3d5fdc67b4b4da3bf3ba3de7e3497314e00/benchmarks/issue_312) | Curved ridge, whitening, exact Hessian, reflection settings and empirical two-sigma coverage. |
| [#317](https://github.com/Joshuaalbert/jaxns/tree/fee9d3d5fdc67b4b4da3bf3ba3de7e3497314e00/benchmarks/issue_317) | Online step and velocity tuning against independent replay, dimension scaling and posterior error. |

The [#246 per-seed records](https://github.com/Joshuaalbert/jaxns/tree/fee9d3d5fdc67b4b4da3bf3ba3de7e3497314e00/benchmarks/issue_246/raw)
reproduce both CSV summaries with the archived `summarise.py`.
The [#247 release report](https://github.com/Joshuaalbert/jaxns/tree/fee9d3d5fdc67b4b4da3bf3ba3de7e3497314e00/benchmarks/issue_247/REPORT.md)
includes the representative Spike–Slab
[corner plot](https://github.com/Joshuaalbert/jaxns/blob/fee9d3d5fdc67b4b4da3bf3ba3de7e3497314e00/benchmarks/issue_247/diagnostics/spike_slab_seed_16_cornerplot.png)
and [shrinkage diagnostics](https://github.com/Joshuaalbert/jaxns/blob/fee9d3d5fdc67b4b4da3bf3ba3de7e3497314e00/benchmarks/issue_247/diagnostics/spike_slab_seed_16_diagnostics.png).
The [test fixtures](../cicd/testing/README.md) retain only the measured columns
used by release regressions.

The historical [paper controls](paper_phantom_conditioning/README.md) remain
in this checkout for reproducibility and their dedicated tests.
