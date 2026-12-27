# Distributed worker cost

Use this diagnostic on a dedicated pool to distinguish transport costs,
worker execution and the cost of coordinating a run. [The standard suite](README.md)
remains the accuracy and default-run comparison. This diagnostic deliberately
stops after a fixed number of samples, before convergence.

## Reproduce

Start a coordinator and workers using the [cluster guide](../docs/user-guide/laptop_to_cluster.rst).
Wait for all the workers to show as ready. On the coordinator host, run the
following from an installed checkout. Set the port to match your coordinator.

```bash
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python -m benchmarks.worker_cost --port 5555
```

Use the same script on the baseline revision. Record the revision, JAX
version, hosts, device types, number of workers and each worker's batch size.
The JSON lines include raw times in seconds. Compare like-for-like pool
configurations, exclude the initial warm-up and repeat any measurements
with nonzero compilation time. For two jobs, use the slower job's wall
time. Each job has its own client, session, seed and run state. The jobs
share a Python process, so client CPU contention can affect this result.

The script first submits fixed requests directly through the runtime client.
It compares one isolated likelihood with an entire constrained draw. It then
measures a saturated queue of 1,024 likelihoods or 32 identical draws.
The main test runs `DistributedNestedSampler.run` with 48 roots and a
384-sample cap on the stiff 18D ridge with an added synthetic spectrum.
One branch computes eight sine transforms over 8,192 channels. The other
uses a scalar quadratic. The sampler uses 12 isotropic slices so the work
per draw varies with contour and branch. `client_thread_s` is the CPU time
of the calling thread, excluding native threads. Result conversion and
status queries run outside the timer.

## Continuous refill and scaling for issue #329

On Dorrie (Neoverse V2, Python 3.12, JAX 0.10.0), the clients and workers
shared a host using local IPC. The CPU affinity mask covered four cores for
a single worker and eight for larger pools. Each worker had one logical CPU
device. JAX x64 was enabled with the default float32 cube coordinates.
There was other CPU activity on the machine. No GPU or inter-node link
was involved.

For each pool, run these commands with the same environment as the workers.

```bash
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for sampler in "" "--reflection"; do
    for cost in "--cheap" ""; do
        python -m benchmarks.worker_cost --port 5555 --samples 192 --repeats 3 \
            --skip-probes $sampler $cost
    done
done
```

The cheap case uses the stiff ridge alone. The expensive case adds the
conditional spectrum described above. The reflection case uses four cycles
with five midpoint steps per cycle and step size adaptation disabled.
The short cap of 192 samples with 48 roots measures scheduling performance.
It cannot establish evidence accuracy. Each row uses a warm-up followed
by three repetitions of one job (seed 41) and two concurrent jobs (41 and
42). Times are median seconds, using the slower client for two jobs.
All timed runs recorded zero worker compilation time.

### Scalar workers

| Sampler and cost | One worker | Four workers | Speedup | Two jobs, one worker | Two jobs, four workers |
|---|---:|---:|---:|---:|---:|
| UniDim, cheap | 0.177 | 0.130 | 1.36× | 0.350 | 0.246 |
| UniDim, spectrum | 0.982 | 0.278 | 3.53× | 2.091 | 0.565 |
| Reflection, cheap | 0.148 | 0.122 | 1.21× | 0.299 | 0.244 |
| Reflection, spectrum | 2.136 | 0.560 | 3.81× | 4.925 | 1.274 |

For context, the same benchmark script on the previous PR revision
`885f264` gave one-job times of 0.415, 1.215, 0.389 and 2.647 seconds
with one worker, and 0.262, 0.412, 0.254 and 0.829 seconds with four.
The earlier scheduler selected seeds according to available capacity,
so its work differed. Seed 41 used 2,541 versus 2,595 UniDim evaluations
and 4,181 versus 4,132 reflection evaluations on one versus four workers.
The revised scheduler used 2,601 and 4,200 respectively on every pool.
Compare the columns of the table for equal-work scaling.

The following costs are medians for one job on four scalar workers.
Worker columns sum seconds across workers. Transport and wait is the
elapsed assignment time less worker service time. It includes queuing
and scheduling delays. Coordinator time measures active processing and
excludes the scientific client. The intervals overlap, so adding the
columns would overestimate wall time.

| Sampler and cost | Worker execution (s) | Transport and wait (s) | Coordinator (s) |
|---|---:|---:|---:|
| UniDim, cheap | 0.080 | 0.056 | 0.022 |
| UniDim, spectrum | 0.886 | 0.050 | 0.029 |
| Reflection, cheap | 0.043 | 0.052 | 0.021 |
| Reflection, spectrum | 2.033 | 0.050 | 0.030 |

### Keeping several chains on a worker

Each entry below is one job in seconds. The first two columns keep
eight chains resident on one worker and vary `likelihood_batch_size`.
The last column combines a scalar worker with a worker configured for
eight chains and four simultaneous model inputs.

| Sampler and cost | Eight chains, scalar | Eight chains, four inputs | Mixed pool |
|---|---:|---:|---:|
| UniDim, cheap | 0.161 | 0.157 | 0.126 |
| UniDim, spectrum | 0.970 | 0.788 | 0.457 |
| Reflection, cheap | 0.135 | 0.134 | 0.122 |
| Reflection, spectrum | 2.097 | 3.137 | 1.362 |

With four inputs, the worker refilled a median of 136 slots for UniDim
and 128 for reflection on the spectrum. Vectorization helped UniDim but
slowed reflection here. A batched `lax.cond` can execute both branches.
Start with a single input for branch-heavy likelihoods and measure on the
target device. Across all five layouts, the 40 jobs per layout including
warm-ups matched the scalar baseline in logical evaluation count. The
largest absolute difference in log evidence was 1.82 × 10⁻¹².

## Earlier transport measurements before continuous refill

Dorrie, Neoverse V2, Python 3.12, JAX 0.10.0, x64. Each scalar CPU
worker used one logical JAX device. The scientific clients used IPC and
the worker nodes used TCP loopback. Times are medians of three warm
repetitions at `94bf95a` against `bf93690`, before the additional root
transfer optimization. Compilation was zero in the timed runs. One node
supervisor managed up to four workers. The eight-worker test used four
node supervisors with two workers each on the same machine.

| Workers | One job, base → new (s) | Two jobs, base → new (s) | New, 32 fixed draws (s) |
|---|---:|---:|---:|
| 1 | 5.58 → 5.33 | 11.33 → 11.14 | 2.467 |
| 2 | 2.76 → 2.60 | 5.11 → 4.93 | 1.234 |
| 4 | 1.84 → 1.73 | 2.55 → 2.37 | 0.619 |
| 8 | 1.27 → 1.15 | 2.02 → 1.84 | 0.314 |

At each worker count both seeds retained their likelihood counts and
log evidence across revisions. Comparing 1 with 4 workers gives 3.99×
throughput on fixed draws and 3.08× on one full timed run. The latter
changes the number of in-flight tasks and work per run (12,726 versus
13,801 evaluations). With eight workers these factors reached 7.87× and
4.61× respectively, with 13,956 evaluations in the full run. This speedup
is specific to these seeds and costs.

A second four-worker trial split the workers between two node supervisors
on the same host. One job took 1.85 → 1.74 s, and two jobs 2.56 → 2.38 s.
A queue of 1,024 evaluations took 225 → 182 ms. In the isolated probe, a
single evaluation averaged 753 µs end to end, including 446 µs of synchronized
execution. The coordinator was active for 81 µs per request, with 123 µs
of transport plus wait on the worker leg. One complete draw averaged
77.8 ms with 76.9 ms of synchronized execution. Keeping proposals on the
worker amortizes each round trip over the full chain.

One job used about 50% of available worker time. Two simultaneous jobs used
about 85% (summed worker service divided by worker count and wall time).
Long tasks can delay refilling later slots because scientific commits follow
task IDs. A second job can fill some of those idle slots. The first idle
compatible worker is still preferred, so a sparse queue can load workers
unevenly. Results on physical networks, multiple accelerators or heterogeneous
workers will depend on latency, memory and likelihood costs. The counters
in the [cluster guide](../docs/user-guide/laptop_to_cluster.rst) help distinguish those effects.

### Independent clients

A separate test used the eight-worker pool with four persistent client
processes. Each process used its own session, the same model and sample
budget as above and a fixed seed from 41 to 44. Even client indices used
12 isotropic slices. Odd indices used four reflection cycles with three
midpoint steps. After warming all four processes, a barrier started the
first one, two or four clients together. The table reports the median
slowest client over three repetitions and the worker utilization on the
new revision. Likelihood counts and log evidence matched across revisions
and client counts for each seed.

| Clients | Base (s) | New (s) | Worker utilization |
|---|---:|---:|---:|
| 1 | 1.244 | 1.138 | 51% |
| 2 | 1.362 | 1.292 | 88% |
| 4 | 2.346 | 2.258 | 95% |

The extra clients fill idle slots, but each client takes longer as it shares
the workers. The four-client run used 16.87 worker-seconds for synchronized
execution and 0.50 worker-seconds for transport plus wait. The coordinator
was active for 0.33 seconds. These intervals overlap.
