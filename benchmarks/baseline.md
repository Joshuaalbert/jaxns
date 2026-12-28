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

## Wall time on the same three 18D problems

Each row uses seeds 100–104. Median and quartiles are synchronized wall
times for the default `run()`. Work is the mean number of logical evaluations
in millions. The error columns use **only those five timed runs**. Use the
30-seed results above for more stable accuracy estimates. Each of the 60
local timing runs reproduced its accuracy run's evidence, uncertainty,
posterior error, evaluation count and stop reason exactly.

The final three columns give total warm-up time and the client and worker
compilation times within those warm-ups, in seconds. These costs can overlap.
[The driver](README.md#wall-time) records a new warm-up whenever JAX compiles
on a measured seed and repeats that seed. All 120 reported times exclude
compilation. We recorded 24 initial warm-ups and 29 extra attempts.
No timed run hit a hard stop.

| Problem | Execution | Allocation | Sampler | Median (s) | Quartiles (s) | Work (M) | Bias | RMSE | Posterior error | Warm-up (s) | Client compile (s) | Worker compile (s) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ridge | local | uniform | slice | 13.78 | 13.63–16.71 | 23.83 | +0.358 | 4.682 | 0.816 | 83.6 | 49.6 | 0.0 |
| ridge | distributed | uniform | slice | 63.66 | 61.70–69.45 | 18.76 | +5.716 | 5.939 | 0.887 | 230.0 | 50.3 | 2.7 |
| ridge | local | uniform | reflection | 5.26 | 5.19–5.38 | 6.30 | -0.021 | 0.150 | 0.082 | 66.5 | 53.0 | 0.0 |
| ridge | distributed | uniform | reflection | 79.03 | 74.23–84.09 | 6.12 | +0.104 | 0.263 | 0.158 | 224.7 | 49.5 | 2.9 |
| ridge | local | evidence_improving | slice | 34.26 | 29.00–38.08 | 23.68 | -4.493 | 6.742 | 0.890 | 79.9 | 9.3 | 0.0 |
| ridge | distributed | evidence_improving | slice | 63.24 | 62.46–71.40 | 19.30 | +2.944 | 3.332 | 0.906 | 610.1 | 133.1 | 0.0 |
| ridge | local | evidence_improving | reflection | 6.95 | 6.37–7.55 | 2.94 | -0.138 | 0.333 | 0.384 | 24.5 | 9.0 | 0.0 |
| ridge | distributed | evidence_improving | reflection | 62.50 | 60.70–81.62 | 5.26 | +0.043 | 0.175 | 0.144 | 421.8 | 140.7 | 3.1 |
| weak | local | uniform | slice | 4.63 | 4.27–4.78 | 5.30 | -0.094 | 0.241 | 0.056 | 47.2 | 40.0 | 0.0 |
| weak | distributed | uniform | slice | 64.29 | 59.47–65.21 | 5.27 | -0.026 | 0.220 | 0.063 | 106.1 | 41.3 | 2.7 |
| weak | local | uniform | reflection | 3.10 | 3.09–3.33 | 4.68 | -0.149 | 0.226 | 0.039 | 46.7 | 41.1 | 0.0 |
| weak | distributed | uniform | reflection | 65.38 | 59.85–66.39 | 4.55 | +0.074 | 0.153 | 0.039 | 109.5 | 39.6 | 2.9 |
| weak | local | evidence_improving | slice | 5.41 | 5.31–5.45 | 2.35 | +0.003 | 0.224 | 0.097 | 10.3 | 5.5 | 0.0 |
| weak | distributed | evidence_improving | slice | 55.44 | 54.05–58.50 | 4.20 | -0.022 | 0.092 | 0.081 | 440.1 | 154.8 | 0.0 |
| weak | local | evidence_improving | reflection | 3.63 | 3.21–3.95 | 2.37 | +0.077 | 0.174 | 0.050 | 13.0 | 5.4 | 0.0 |
| weak | distributed | evidence_improving | reflection | 48.40 | 37.17–52.53 | 3.19 | -0.085 | 0.157 | 0.252 | 385.0 | 131.2 | 3.1 |
| many | local | uniform | slice | 4.95 | 4.67–5.02 | 5.19 | +0.050 | 0.152 | 0.733 | 47.2 | 39.6 | 0.0 |
| many | distributed | uniform | slice | 54.76 | 53.88–55.17 | 4.35 | +0.107 | 0.260 | 0.750 | 110.4 | 42.1 | 2.9 |
| many | local | uniform | reflection | 4.01 | 3.96–4.24 | 4.17 | +0.000 | 0.089 | 0.104 | 46.6 | 39.5 | 0.0 |
| many | distributed | uniform | reflection | 59.45 | 56.61–63.93 | 4.22 | -0.019 | 0.275 | 0.108 | 106.3 | 40.2 | 3.1 |
| many | local | evidence_improving | slice | 4.57 | 4.00–4.64 | 1.85 | +0.054 | 0.225 | 0.945 | 9.8 | 5.4 | 0.0 |
| many | distributed | evidence_improving | slice | 45.11 | 35.69–49.03 | 3.28 | +0.058 | 0.143 | 0.853 | 302.0 | 111.2 | 0.0 |
| many | local | evidence_improving | reflection | 4.83 | 4.50–6.05 | 2.28 | -0.048 | 0.208 | 0.199 | 9.7 | 5.4 | 0.0 |
| many | distributed | evidence_improving | reflection | 45.70 | 42.09–60.40 | 3.57 | -0.073 | 0.122 | 0.140 | 424.9 | 147.0 | 3.3 |

- Uniform reflection had the shortest local median for all three problems.
  On the ridge it used 6.30M evaluations in 5.26 s, compared with 23.83M
  in 13.78 s for uniform slice.
- On two CPU workers, the ridge comparison reversed in wall time. Uniform
  reflection used about a third of the logical work but took 79.03 s
  compared with 63.66 s. Its log-evidence RMSE was 0.26 nats compared with
  5.94 nats. On the 256-mode target the two distributed evidence-improving
  medians were within a second, yet slice sampling had six times the
  posterior error of reflection sampling.
- Local runs were faster under every setting. The runners do different
  amounts of work and the cheap likelihood makes coordination time visible.
  At a mid-run check, the first worker accounted for 98–99% of cumulative
  worker task time in each pool. The ridge pool reported 229.3 and 2.4 s,
  the weak-mode pool 204.9 and 2.0 s and the 256-mode pool 201.3 and 3.6 s.
  These are snapshots of the CLI's `elapsed_s` counters, including warm-up.
  This comparison measures end-to-end performance with two available CPU
  workers. It cannot establish scaling or predict GPU performance.

## Reproduction

Use the [benchmark commands](README.md). The sampler and scheduler are
from [2405251](https://github.com/Joshuaalbert/jaxns/commit/2405251a1bc582da3e26b1b653512260101e700b).
Replaying all 360 accuracy runs across the reservation rehash change gave
identical scientific results and work, both before and after continuation.
The initial pilot used seeds 0–2. A weak-component width of 0.040 produced
negligible mass for every pilot run. The reported cohort uses width 0.055
and independent seeds. Keep the latter problem and seed set for comparisons.

- The machine had 72 Arm Neoverse-V2 cores. Python 3.12.13, JAX and jaxlib
  0.10.0 ran on CPU with x64 enabled, float32 cube coordinates, float64
  evidence and no extra XLA flags. Each client used one pinned core. Each
  distributed pool used two worker processes on two logical CPU devices
  with one lane each, sharing a separate four-core CPU set with its coordinator.
- The local client and three distributed pools ran on disjoint CPU sets on
  a shared host. An unrelated GPU job used other cores. Repeat on an idle
  host before attributing small timing differences to code changes.
- The initial timing driver reused a client across settings. During the
  fourth distributed setting for each problem LLVM failed to allocate memory.
  The ridge client reached 65,529 memory mappings against a per-process
  limit of 65,530. All three failures preceded the first measured seed in
  that setting. We reran those whole settings with fresh clients and pools.
  The driver now starts a fresh client per setting. Recheck warm-up and
  compilation costs under that policy before comparing them across revisions.
- Every problem used 540 roots, local width 180 and 90 slices or 18 cycles.
  The allocation increment equals the root count except for local evidence
  improvement, which uses the width. Phantoms were off. All runs used
  `dlogZ=log1p(1e-3)` and otherwise default sampler settings.
