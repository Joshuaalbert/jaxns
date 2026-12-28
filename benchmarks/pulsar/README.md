# Timing a pulsar binary across three machines

Can two observing campaigns constrain the spin of an intermediate-mass black hole
and predict when the pulses will arrive months later? In this synthetic follow-up,
a pulsar and a white dwarf orbit each other every 90 minutes. The pair circles a
10,000 solar mass black hole every three days.

The [three-node run](results.md) recovered a spin magnitude of **0.6994**
(central 95% interval 0.6914–0.7073) for an injected 0.7000. Its timing error on
27 withheld phases was **0.318 ms**. It finished in **421 seconds**. The coordinator
GPU alone took 627 seconds and the faster GPU on its own took 409 seconds.
Use this example to find out where your own workers spend their time.

This is a local inference problem with informative priors from a simulated earlier
observation. We integrate the three-body equations to build and check a fast timing
approximation. During sampling each likelihood call evaluates that approximation.
See the [physical model, priors and limitations](model.md) before changing them.

## 1. Prepare the same environment on each host

Run the commands from the **repository root** on Linux. Use the same checkout,
Python, JAX, jaxlib and numerical dependencies on each host. The example uses
the worker configuration in [#331](https://github.com/Joshuaalbert/jaxns/pull/331)
and the model precision option in [#333](https://github.com/Joshuaalbert/jaxns/pull/333).
The measured runs used Python 3.12 and JAX 0.10.0. Install the matching accelerator
backend on GPU hosts. In each shell, including the worker shells, set up the example
as follows.

```bash
python -m pip install -e '.[distributed]'
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export JAX_ENABLE_X64=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export EXAMPLE=benchmarks/pulsar OUT=benchmarks/raw/pulsar
```

The checkout on the Python path makes the example modules importable when a worker
receives the model. Only the scientific process needs the observations. No shared
filesystem is required.

## 2. Generate the data once

Build the small C++17 integrator on the host doing preparation and analysis.
It runs on CPUs. The sampling workers never load the shared library.

```bash
g++ -O3 -std=c++17 -march=native -ffp-contract=off -fPIC -shared \
  "$EXAMPLE/force.cpp" -o "$EXAMPLE/force.so"
python -m benchmarks.pulsar.prepare "$OUT/data.npz" --workers 4
python -m benchmarks.pulsar.check "$OUT/data.npz"
```

The preparation command generates the observations, `data.priors.csv` and a timing
response. It fits 189 orbits and validates 65 others. Expect a peak error near
0.00155 turns and a maximum combined error near 0.29 in units of the observation
noise. The independent check should return a log evidence near **555.02**. Keep
this same `data.npz` for the comparison runs. Generating the response separately
can give different rotations in poorly constrained directions.

## 3. Start the worker pool

Use an isolated, trusted network. The coordinator accepts connections from workers
and distributes executable Python models. Restrict access to participating hosts.
The scientific process runs as the same user on the coordinator over local IPC.
The coordinator can also host a GPU worker.

| Host role | Configuration | Maximum concurrent chains | Likelihood batch size |
| --- | --- | ---: | ---: |
| Coordinator and first GPU | [coordinator.toml](coordinator.toml) | 96 | 64 |
| Second GPU | [remote-gpu.toml](remote-gpu.toml) | 256 | 128 |
| Scalar CPU | [remote-cpu.toml](remote-cpu.toml) | 1 | 1 |

The `batch_size` setting limits the number of resident chains per worker.
`likelihood_batch_size` limits how many ready evaluations it vectorizes at once.
A worker can return finished chains and refill slots while other chains continue.
The CPU worker evaluates one point at a time. This also preserves scalar branching
for models that use `jax.lax.cond`.

First, on the coordinator, select an allocated GPU in the TOML and start the stack.

```bash
python -m jaxns.cli --config "$EXAMPLE/coordinator.toml" up
```

On **each remote host**, set `ROLE` to `remote-gpu` or `remote-cpu`. Use a local
copy for the real address. Replace `coordinator.example.org` below with a reachable
address on the trusted network. If using a secure tunnel to port 5555, use the local
end of that tunnel instead. Keep the node IDs distinct.

```bash
ROLE=remote-gpu
mkdir -p "$OUT"
COORDINATOR=coordinator.example.org
sed "s/coordinator.example.org/$COORDINATOR/" \
  "$EXAMPLE/$ROLE.toml" > "$OUT/$ROLE.toml"
python -m jaxns.cli --config "$OUT/$ROLE.toml" config validate
python -m jaxns.cli --config "$OUT/$ROLE.toml" up
```

Check all three workers are ready and the pool is idle on the coordinator.
Use a dedicated pool so that worker counters belong to this experiment.

```bash
python -m jaxns.cli --config "$EXAMPLE/coordinator.toml" status
```

For a CPU-only rehearsal on one host, use the existing
[CPU configuration](../cpu.toml) with `JAX_NUM_CPU_DEVICES=2` and skip the remote
nodes. Substitute that configuration in the coordinator commands throughout.
Use only one stack on the same port.

## 4. Fit the first two campaigns

On the coordinator, use the CPU for the scientific process and leave the GPUs
available to their workers.

```bash
JAX_PLATFORMS=cpu python -m benchmarks.pulsar.run "$OUT/data.npz" "$OUT/cluster" \
  --config "$EXAMPLE/coordinator.toml" --revision "$(git rev-parse HEAD)"
```

[The runner](run.py) uses the public `DistributedNestedSampler` and
`NestedSampler` interfaces. Both get the same settings.

```python
settings = {
    "model": Model(prior_model, base_dtype=jnp.float64),
    "sampler": ReflectionSampler(),
    "root_allocation_degree": 870,
    "allocation_target": "evidence_improving",
    "collect_phantom_samples": True,
}
```

The 29-dimensional model starts with 30 roots per dimension. The reflection
defaults here give 29 cycles per replacement, one coordinate slice and ten
midpoint steps per cycle, an initial step size of 0.003, online step adaptation
and unit velocity scales. After each allocation round, the goal checks whether
the **classic** log-evidence uncertainty is at most **0.2 nats**.

Repeat the status command during the run. On each GPU host, this optional command
reports device utilization and total memory in use every 1.5 seconds. Stop it with
Ctrl-C after sampling.

```bash
nvidia-smi -i 0 --query-gpu=utilization.gpu,memory.used,memory.total \
  --format=csv,nounits -lms 1500
```

`metrics.json` records sampling wall time, logical calls, uncertainties, phantom
count, coordinator time and worker counter differences. It omits host and process
identifiers. `results.pkl` preserves the JAXNS result with phantom log likelihoods.
`posterior.npz` contains the inputs for direct validation. Checkpoints are enabled
with a 60-second cadence. Use a new directory for each timed run to avoid resuming
a previous fit. Keep checkpoints, raw status, logs and results local.

## 5. Compare with one worker and a local GPU

Stop the two remote workers on their respective hosts.

```bash
python -m jaxns.cli --config "$OUT/$ROLE.toml" down
```

Restart the dedicated coordinator to clear the disconnected workers from its
status report. Verify that only its GPU remains. Run the same distributed
command with `"$OUT/one-worker"` as the output, then stop the coordinator.

```bash
python -m jaxns.cli --config "$EXAMPLE/coordinator.toml" down
python -m jaxns.cli --config "$EXAMPLE/coordinator.toml" up
python -m jaxns.cli --config "$EXAMPLE/coordinator.toml" status
JAX_PLATFORMS=cpu python -m benchmarks.pulsar.run "$OUT/data.npz" "$OUT/one-worker" \
  --config "$EXAMPLE/coordinator.toml" --revision "$(git rev-parse HEAD)"
python -m jaxns.cli --config "$EXAMPLE/coordinator.toml" down
```

For a single-process control, make the prepared `data.npz` available to the faster
GPU host. With that GPU free, use the local scheduler there.

```bash
JAX_PLATFORMS=cuda python -m benchmarks.pulsar.run "$OUT/data.npz" "$OUT/local" \
  --local --batch 128 --revision "$(git rev-parse HEAD)"
```

The default seed is 2709. Pair seeds across configurations and repeat with
`--seed` for a performance study. The [original comparison](results.md) used
2731 for the one-worker run. For a smaller CPU smoke test, use `JAX_PLATFORMS=cpu`
and `--local --batch 4 --roots 8 --target 2 --evidence-draws 16`. That checks the
workflow with much less precision.

## 6. Check the posterior and explore the orbits

Run these on the CPU analysis host with the shared library built in step 2.
Choose `--workers` to match the CPU cores you can use.

```bash
python -m benchmarks.pulsar.analyse "$OUT/cluster" --workers 4
python -m benchmarks.pulsar.check "$OUT/data.npz" --direct --workers 4
```

The first command re-integrates 3,072 posterior systems, corrects their weights
and predicts nine later visits. It also repeats 48 integrations with a finer step.
For a quick check use `--draws 32`. The second command independently evaluates
2,048 directly integrated orbits using a proposal fitted without JAXNS samples.

Open **`cluster/pulsar.html`** inside the output directory in a browser. The file
works offline. Select **Follow binary** to resolve the two stars, **Sweep** to slow
down the beam or **Posterior pairs** to choose an orbit from the joint posterior.
The plot uses all corrected weights. Up to 48 separately integrated orbits are
selectable. The injected orbit is shown separately. `summary.csv`,
`posterior.csv` and `holdout.csv` contain the intervals, joint draws and timing
residuals used in the viewer.
