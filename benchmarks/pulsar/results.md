# What the three-node pulsar run measured

[Run the experiment](README.md) · [Understand the model](model.md)

The three machines reached the classic 0.2-nat uncertainty goal in **421.45 s**.
Adding two remote workers to the RTX 3090 reduced time to goal by **33%** in
these runs. A standalone GH200 still finished **12 s sooner** than the cluster.
A large pool of roots did not keep the remote GPU busy.

## Time to the same evidence goal

| Configuration | Seed | Rounds | Seconds | Classic samples | Likelihood calls | Calls/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Two GPUs and one CPU, distributed | 2709 | 2 | 421.45 | 73,350 | 28,067,150 | 66,597 |
| GH200, local batch 128 | 2709 | 3 | 409.42 | 94,489 | 36,201,305 | 88,420 |
| RTX 3090, one distributed worker | 2731 | 2 | 627.30 | 87,704 | 33,557,309 | 53,495 |

These are original measurements on the worker implementation at `78f674f`
with the model precision change from `31ac64f` and extra worker accounting.
All used the [same settings](README.md#4-fit-the-first-two-campaigns) and data.
Time includes compilation within sampling and checkpoint writes. It excludes
stack startup, response preparation, result conversion, evidence resampling
and direct orbit checks. Calls count logical likelihood evaluations including
initialization. Gradients and masked lanes can change the actual device work.

The cluster processed 1.24 times as many calls per second as the single
distributed worker. It also made fewer calls. Scheduling, seeds, allocation
rounds and compilation cache state varied, so the time ratio alone cannot
isolate hardware scaling. Use paired replicates and report both calls/s and
time to goal when comparing changes. For fixed-work timing see the
[regression suites](../README.md#regression-suites).

## Where the work went

| Worker role | Resident chains | Likelihood batch | Classic samples | Calls | Share | Refills |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Coordinator GPU, RTX 3090 | 96 | 64 | 55,079 | 21,407,232 | 76.27% | 7,525 |
| Remote GPU, GH200 | 256 | 128 | 17,044 | 6,186,704 | 22.04% | 2,999 |
| Remote CPU | 1 | 1 | 1,227 | 473,214 | 1.69% | 0 |

A refill assigns a new chain while others remain resident. Median active
widths were 35 and 20 on the two GPUs. Although the GH200 could hold 256
chains, it often had fewer than one full batch of likelihoods ready.

| Worker | Worker execution | Compilation | Assignment time minus worker elapsed | Mean GPU use | Peak total memory (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Coordinator GPU | 234.86 s | 21.20 s | 6.20 s | 43.9% | 2,036 / 24,576 |
| Remote GPU | 30.86 s | 13.79 s | 44.50 s | 5.5% | 1,221 / 97,871 |
| Remote CPU | 12.02 s | 4.20 s | 141.61 s | — | — |

The coordinator spent 8.80 s handling events. The assignment gap includes
transport, queueing and event handling. These intervals overlap across workers
and cannot be summed to estimate wall time lost to communication. GPU readings
were taken roughly every 1.5 s and include background allocations. The local
GH200 run averaged 52.2% GPU use.

The walkthrough records the public CLI counter differences and total calls.
The per-worker call and sample totals and median widths above required extra
instrumentation in the original run. GPU use and memory came from external
monitoring. Keep the raw logs private when publishing a comparison.

## Check the evidence before interpreting the fit

Log evidence is the natural logarithm of the likelihood averaged over the
prior. All three columns below use the fast timing response. The last two
use 1,024 evidence draws with seed 63. Each ± value is JAXNS's estimated
standard deviation in nats.

| Configuration | Classic expectation | Classic draws | Phantom-conditioned draws |
| --- | ---: | ---: | ---: |
| Three machines | 555.005 ± 0.183 | 555.014 ± 0.178 | 555.289 ± 0.090 |
| GH200 local | 554.935 ± 0.162 | 554.945 ± 0.160 | 554.726 ± 0.078 |
| RTX 3090 worker | 555.018 ± 0.168 | 555.028 ± 0.166 | 554.835 ± 0.085 |

A replacement chain contributes its last state to the classic samples. Here
the sampler also retains up to 28 intermediate cycle-end log likelihoods as
**phantoms**. The three-machine run kept 2,010,568 valid entries. Conditioning
uses that information in the evidence calculation. The posterior plots use
classic samples with the direct correction below.

[Independent integration](check.py) gave **555.02156** with a standard deviation
of 0.00038 across eight scrambled Sobol point sets. The preferred gap was
−166,288 turns relative to the nominal clock, with the closest competitor
52.8 nats lower. All classic expectations were within 0.087 nats. The conditioned
estimates were off by 3.0, 3.8 and 2.2 of their quoted standard deviations.
This is why the walkthrough stops on classic uncertainty. These three runs
cannot establish general uncertainty calibration.

## Check the timing approximation and forecast

Direct integration at 2,048 separate Sobol proposal points gave a log evidence
of **554.9584**. Reintegrating 3,072 samples from the distributed posterior
shifted the classic log evidence by −0.0674 to **554.9375**. Their normalized
importance weights had an effective sample size of 3,013. Refining 48 orbits
from 103 s to 64 s maximum steps changed log likelihoods by at most 0.0175.

| Source quantity | Injected | Posterior median | Central 95% interval |
| --- | ---: | ---: | ---: |
| Black-hole mass (solar masses) | 10,000 | 10,000.02 | 9,998.02–10,002.03 |
| Dimensionless spin | 0.7000 | 0.6994 | 0.6914–0.7073 |
| Spin tilt (degrees) | 45 | 45.005 | 44.794–45.228 |
| White dwarf spin period (hours) | 2 | 3.15 | 1.30–7.94 |
| Redshift | 0.0100 | 0.010001 | 0.009799–0.010203 |
| Dispersion measure (pc cm⁻³) | 100 | 100.002 | 99.981–100.023 |

The redshift uncertainty dominates the source mass error. The white dwarf
spin period remains weakly constrained. Of 29 displayed intervals, 28 included
the injection. The outer eccentricity lay just outside. This single synthetic
system gives no repeated-sampling coverage guarantee.

The 27 held-out phases had **0.318 ms** root mean square error, close to the
simulated 0.303 ms measurement noise. All 27 predictive intervals included
zero residual. The forecast wraps each residual to the nearest pulse. It
tests phase prediction but cannot certify the absolute pulse count over the
second gap.
