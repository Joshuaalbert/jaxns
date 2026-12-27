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

## Measurements for issue #329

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
