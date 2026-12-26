# CPU baseline for JAXNS 3.1.0

The four settings tell different stories about evidence and mode recovery.
On the ridge, uniform reflection reduced default log-evidence RMSE from 4.21
to 0.24 nats compared with uniform slice sampling. On the many-mode problem,
both gave small evidence bias, yet their posterior mass errors differed by
a factor of seven. Track both quantities over time.

## Accuracy and likelihood work

Each row uses the same 30 seeds (100–129). The first five scores refer to
the ordinary `run()` result. Bias, RMSE and mean quoted standard deviation
are in nats. Coverage counts estimates within two quoted standard deviations
of the known log evidence. Posterior error is the root mean square of the
[problem-specific discrepancy](README.md#accuracy-and-efficiency). Work is
the mean number of logical likelihood and gradient evaluations in millions.
Goal work includes the original run. All 360 runs reached 0.2 nats of
quoted uncertainty without a hard stop.

| Problem | Allocation | Sampler | Bias | RMSE | Mean SD | Coverage | Posterior error | Default work (M) | Goal work (M) | Goal bias | Goal RMSE |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ridge | uniform | slice | +2.393 | 4.213 | 0.232 | 7% | 0.868 | 22.15 | 47.35 | +2.456 | 4.202 |
| ridge | uniform | reflection | -0.022 | 0.244 | 0.244 | 97% | 0.115 | 6.17 | 13.16 | -0.039 | 0.163 |
| ridge | evidence_improving | slice | -3.645 | 4.975 | 0.263 | 10% | 0.904 | 19.84 | 33.86 | -2.783 | 4.126 |
| ridge | evidence_improving | reflection | +0.048 | 0.311 | 0.317 | 100% | 0.431 | 3.20 | 7.94 | +0.079 | 0.185 |
| weak | uniform | slice | +0.030 | 0.211 | 0.208 | 93% | 0.049 | 5.14 | 11.59 | +0.038 | 0.147 |
| weak | uniform | reflection | +0.062 | 0.180 | 0.208 | 97% | 0.047 | 4.55 | 9.90 | +0.006 | 0.148 |
| weak | evidence_improving | slice | -0.040 | 0.329 | 0.261 | 93% | 0.060 | 2.17 | 3.87 | -0.011 | 0.192 |
| weak | evidence_improving | reflection | +0.062 | 0.267 | 0.261 | 100% | 0.189 | 2.32 | 4.34 | +0.012 | 0.185 |
| many | uniform | slice | +0.012 | 0.243 | 0.193 | 87% | 0.743 | 4.94 | 4.94 | +0.012 | 0.243 |
| many | uniform | reflection | -0.005 | 0.195 | 0.193 | 93% | 0.105 | 4.11 | 4.11 | -0.005 | 0.195 |
| many | evidence_improving | slice | +0.047 | 0.233 | 0.238 | 100% | 0.930 | 2.29 | 3.43 | +0.040 | 0.178 |
| many | evidence_improving | reflection | +0.057 | 0.321 | 0.240 | 87% | 0.209 | 2.13 | 3.22 | +0.026 | 0.210 |

- On the ridge, evidence-improving reflection reached the goal in 7.94M
  evaluations, with RMSE of 0.185 nats. Both slice runs still had RMSE
  above 4 nats at the same quoted precision.
- On the weak-mode problem, the posterior assigned less than 0.5% mass
  to the true 5% component in 9 of 30 uniform reflection runs and 12 of
  30 uniform slice runs. Both evidence-improving settings did so in 26 of
  30 runs. Evidence-improving reflection also gave that component over
  half the mass twice. These errors partly cancel in the mean.
- For 256 modes, uniform reflection had the smallest error in the vector
  of mode probabilities. Even the slice run with 100% evidence coverage
  had 0.93 root mean square total variation distance.

## Cheap likelihood wall time

Each row uses seeds 0–4. Median and quartiles refer to synchronized runs
after warm-up. The evaluation count is the mean. The final three columns
show total time for all warm-up attempts and the recorded backend compilation
times in those attempts. These costs can overlap. The two allocation settings
for a given sampler can reuse compiled programs within a process. The
[measurement procedure](README.md#wall-time) records every extra warm-up.

| Execution | Allocation | Sampler | Median (s) | Quartiles (s) | Evaluations | Warm-up (s) | Client compile (s) | Worker compile (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| local | uniform | slice | 0.195 | 0.191–0.244 | 174,502 | 22.5 | 20.4 | 0.0 |
| local | uniform | reflection | 0.205 | 0.191–0.212 | 477,034 | 22.3 | 20.7 | 0.0 |
| local | evidence_improving | slice | 0.271 | 0.242–0.353 | 86,892 | 3.4 | 3.0 | 0.0 |
| local | evidence_improving | reflection | 0.300 | 0.217–0.317 | 297,644 | 3.5 | 3.1 | 0.0 |
| distributed | uniform | slice | 8.472 | 6.405–8.627 | 270,257 | 54.5 | 26.9 | 2.7 |
| distributed | uniform | reflection | 6.517 | 5.589–7.293 | 543,860 | 39.1 | 22.8 | 3.0 |
| distributed | evidence_improving | slice | 4.298 | 3.605–5.575 | 100,595 | 47.6 | 30.5 | 0.0 |
| distributed | evidence_improving | reflection | 3.808 | 3.529–5.667 | 346,430 | 38.3 | 28.6 | 0.0 |

The local process was faster for all four settings. Worker communication
and scheduling can dominate this inexpensive likelihood. The runners also
use different default allocation increments and perform different amounts
of work. These timings apply to this CPU topology. They do not predict
GPU performance or throughput for expensive likelihoods.

## Reproduction

Use the [benchmark commands](README.md) at this revision. The production
scheduler includes [the reservation rehash fix](https://github.com/Joshuaalbert/jaxns/commit/2405251a1bc582da3e26b1b653512260101e700b).
The initial pilot used seeds 0–2. A weak-component width of 0.040 produced
negligible mass for every pilot run. The reported cohort uses width 0.055
and independent seeds. Keep the latter problem and seed set for comparisons.

- The machine had 72 Arm Neoverse-V2 cores. Python 3.12.13, JAX and jaxlib
  0.10.0 ran on CPU with x64 enabled, float32 cube coordinates, float64
  evidence and no extra XLA flags. Each scientific process used one pinned
  core. Two worker processes used two logical CPU devices in a separate
  four-core CPU set, with one lane each. The distributed client ran on
  another core. Workers started before the first warm-up.
- This shared machine also ran an unrelated GPU job on a disjoint CPU set.
  Independent accuracy jobs and timing clients used separate cores. Treat
  these measurements as a starting point and repeat on an idle host before
  attributing small differences to code changes.
- The 18D cases used 540 roots, width 180 and 90 slices or 18 cycles.
  The 6D timing case used 180 roots, local width 60 and 30 slices or 18
  cycles. The allocation increment equals the root count except for local
  evidence improvement, which uses the width. Phantoms were off. All runs
  used `dlogZ=log1p(1e-3)` and otherwise default sampler settings.
- For the first distributed evidence-improving slice seed, two warm repeats
  previously spent 0.35 and 0.31 seconds recompiling the reservation loop.
  Both repeats after the change recorded zero backend compilation, with
  log evidence 0.07251128 and 112,623 evaluations in all four runs.
