# One quasar, two arrivals. Can we measure a 23-day delay?

Imagine spotting a quasar flaring in one image and watching the same event
unfold in another image weeks later. A foreground galaxy bends the light along
two paths. Their different lengths and gravitational delays let us watch the
same source at **two different times**.

```mermaid
flowchart LR
    Q((Quasar)) -->|"First path"| A["Image A"]
    Q -->|"Second path"| B["Image B"]
    A -->|"Source at t"| T["One observing night"]
    B -->|"Source at t − Δ"| T
```

Now take away the obvious flare. Leave irregular measurements, months without
observations and an extra brightness trend in one image. Which small dips are
really the same event?

We’ll simulate three observing seasons, estimate the delay with JAXNS and check
it with an independent calculation. The full fit took **117.81 seconds** using a
GPU and three CPU workers across three machines. Its posterior mean agreed with
the independent calculation to **eight minutes**. You can start on a laptop.
The example lives in `showcase/quasar`.

## What is being inferred?

The science is inspired by [Tak et al.](https://arxiv.org/abs/1602.01462).
We simulate one randomly varying source. The continuous brightness $F(t)$
in relative magnitudes follows an **Ornstein–Uhlenbeck process**, a Gaussian
process whose correlation decays exponentially with the time between observations.

```math
F\sim\mathcal{GP}(0,K),\quad
K(s,t)=\sigma_F^2\exp(-|s-t|/\tau),\quad
\sigma_F=0.16\ \mathrm{mag},\quad \tau=70\ \mathrm{days}.
```

We fix these source properties. Our four unknowns are the delay $\Delta$ in days
and three coefficients $\beta$ in magnitudes. They allow a constant offset
and slow changes in the second image such as those caused by microlensing.
The priors are independent.

```math
\Delta\sim\mathcal U(-60,60),\qquad
\beta\sim\mathcal N_3\left(0,\operatorname{diag}(0.30^2,0.10^2,0.08^2)\right).
```

At observing time $t_i$ in days, write $x_i=(t_i-460)/460$ and
$b_i=(1,x_i,(3x_i^2-1)/2)^\top$. Conditional on the same realization of $F$,

```math
\begin{aligned}
y_{Ai}&\sim\mathcal N\left(F(t_i),s_{Ai}^2\right),\\
y_{Bi}&\sim\mathcal N\left(F(t_i-\Delta)+b_i^\top\beta,s_{Bi}^2\right).
\end{aligned}
```

A positive delay means **B arrives later**. Move B to the left to line up the
events. The trend is evaluated at the original observing time. We use independent
measurement errors with known standard deviations drawn uniformly from
0.026 to 0.045 mag. [The simulation](model.py) uses seed 275, a true delay of
23.5 days and $\beta=(0.18,0.06,-0.045)^\top$. Each season covers 195 days,
starting on days 0, 365 and 730. The full data set has 256 visits per image.

This experiment measures a delay. Inferring a cosmological distance would
also require a model of the foreground mass and additional observations.

## How much does one likelihood evaluation cost?

Stack image A above B in a vector $y$ of length $n$. Stack the times in the
same order, shifting B by the trial delay to obtain $u=(t,t-\Delta)$.
The first half of the design matrix $H$ is zero and the second half has rows
$b_i^\top$. Integrating out the unobserved source gives a normalized Gaussian
likelihood with covariance $C$. Let $L$ be its lower Cholesky factor.

```math
\begin{aligned}
C_{ij}&=K(u_i,u_j)+s_i^2\delta_{ij},\quad LL^\top=C,\\
Lr&=y-H\beta,\\
\ln\mathcal L(\Delta,\beta)&=-\tfrac12(n\ln(2\pi)+r^\top r)-\sum_i\ln L_{ii}.
\end{aligned}
```

It is tempting to keep only the squared residuals. The determinant also
changes with the delay, particularly when the two sets of source times
nearly coincide. We need both terms. JAX evaluates a dense **512 × 512**
factorization per proposal. That makes the example useful for comparing
accelerator and CPU workers. Later we’ll exploit the exponential covariance
to solve the same statistical problem much more cheaply.

## 1. Start with a local fit

On Linux, use the same checkout and numerical dependencies on every machine.
The distributed configuration uses the worker batching in
[#331](https://github.com/Joshuaalbert/jaxns/pull/331). The original run used
Python 3.12 and JAX 0.10.0. Set these variables **in each shell from the
repository root** so workers can import the model. No shared filesystem is needed.

```bash
export PYTHONPATH="$PWD"
export JAX_ENABLE_X64=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export EXAMPLE=showcase/quasar OUT=showcase/quasar/raw
mkdir -p "$OUT"
```

For a local CPU run, start with 32 visits per image.

```bash
JAX_PLATFORMS=cpu python -m showcase.quasar.run --visits 32 --save "$OUT/local.npz"
python -m showcase.quasar.reference --visits 32 --cells 16384
python -m showcase.quasar.viewer "$OUT/local.npz"
```

Open `showcase/quasar/raw/local.html` in a browser. No server is needed. Try
aligning the curves by eye in the first season, then select **JAXNS mean**.
Switch seasons and toggle the trend correction. The histogram uses your
posterior weights. The line uses the independent solution below.

The small simulation has its own noise realization. Its reference delay is
**22.39 ± 2.99 days** and $\ln Z=60.34876$. Increasing the visit count
generates a new synthetic data set. The full-fit table applies to 256 visits.

## 2. See what the science process runs

The [model](model.py) uses `Prior(...).realise()` for the delay and the vector
of trend coefficients, then returns the scalar log likelihood. The [driver](run.py)
passes the four observation arrays as arguments to the model.

```python
import jax
import numpy as np
from scipy.special import softmax

from jaxns.constrained_sampler import UniDimSliceSampler
from jaxns.core import NestedSampler
from jaxns.model import Model
from showcase.quasar.model import observations, prior_model

args = observations(32)
settings = {
    "model": Model(prior_model),
    "root_allocation_degree": 120,
    "sampler": UniDimSliceSampler(num_slices=20),
}
runner = NestedSampler(**settings)
state = runner.run(key=jax.random.PRNGKey(0), args=args)
result = jax.block_until_ready(state.to_result().trim())
lag = np.asarray(result.X_samples["delay_days"])
weight = softmax(np.asarray(result.log_dp))
print("Posterior mean in days", lag @ weight)
print("Log evidence", float(result.log_Z_mean), float(result.log_Z_uncert))
```

The run starts with 120 roots. We select 20 one-dimensional slices per
replacement to reproduce the timings, leaving uniform allocation, the depth
condition and phantom collection at their defaults. The pilot used float64 likelihood arithmetic
and the default float32 unit-cube coordinates. The posterior weights matter
because different samples represent different amounts of prior probability.

Once the coordinator is ready, substitute the distributed runner and the full
observation set. The rest of the analysis is identical.

```python
from jaxns.distributed_core import DistributedNestedSampler

args = observations(256)
runner = DistributedNestedSampler(**settings, coordinator_port=5556)
```

## 3. Start the workers

Use a dedicated pool on a trusted network. Workers execute Python models
received from the coordinator. Limit access to the participating machines.
The driver uses local interprocess communication on the coordinator under the
same user. The two remote hosts need access to its worker port.

| Host | Worker | Resident chains | Likelihood batch size |
| --- | --- | ---: | ---: |
| Coordinator | RTX 3090 | 8 | 4 |
| Coordinator | CPU | 1 | 1 |
| Remote A | CPU | 1 | 1 |
| Remote B | CPU | 1 | 1 |

A chain can need several likelihood evaluations before it returns a replacement.
The GPU can keep eight chains in progress and vectorize four ready evaluations
at once. A finished chain frees its slot while the others continue. The three
CPU workers each handle one chain and evaluate one point at a time.

On the **coordinator**, select an available GPU in [coordinator.toml](coordinator.toml)
and start the pool.

```bash
python -m jaxns.cli --config "$EXAMPLE/coordinator.toml" config validate
python -m jaxns.cli --config "$EXAMPLE/coordinator.toml" up
```

On **remote A and remote B**, run this block with `ROLE=worker-a`
on A and `ROLE=worker-b` on B. Set `COORDINATOR` to the reachable coordinator
address, or to the local endpoint of a secure tunnel forwarding port 5556.
The placeholder in [remote-cpu.toml](remote-cpu.toml) stays in Git.

```bash
ROLE=worker-a
COORDINATOR=coordinator.example.org
sed -e "s/worker-a/$ROLE/" -e "s/coordinator.example.org/$COORDINATOR/" \
  "$EXAMPLE/remote-cpu.toml" > "$OUT/$ROLE.toml"
python -m jaxns.cli --config "$OUT/$ROLE.toml" config validate
python -m jaxns.cli --config "$OUT/$ROLE.toml" up
```

Back on the **coordinator**, look for four ready workers and an idle pool. Launch
the scientific process on CPU so the GPU stays available to its worker.

```bash
python -m jaxns.cli --config "$EXAMPLE/coordinator.toml" status
JAX_PLATFORMS=cpu python -m showcase.quasar.run --port 5556 \
  --visits 256 --seed 0 --save "$OUT/cluster.npz"
python -m jaxns.cli --config "$EXAMPLE/coordinator.toml" status
```

The driver times the run through materializing the result. Keep the two
status snapshots local. For each worker, subtract the initial counters
from the final ones. If the worker restarted, discard the comparison.

## 4. Compare equal work, then stop the pool

With all workers still connected, optionally run the separate [throughput
benchmark](../../benchmarks/quasar_cost.py) on the coordinator. It submits
identical requests with fixed seeds to an idle pool.

```bash
JAX_PLATFORMS=cpu python -m benchmarks.quasar_cost --port 5556
```

Run the following command on **remote B** to stop its worker. Repeat the benchmark
on the coordinator for three workers. Then stop **remote A** the same way and
repeat for two.

```bash
python -m jaxns.cli --config "$OUT/$ROLE.toml" down
```

If stopped workers are still listed, restart this dedicated pool with just the
desired nodes and confirm the ready count before timing. For the single-host
fit, run the next block on the **coordinator** with just its GPU and CPU
workers, then shut it down.

```bash
JAX_PLATFORMS=cpu python -m showcase.quasar.run --port 5556 \
  --visits 256 --seed 0 --save "$OUT/one-host.npz"
python -m jaxns.cli --config "$EXAMPLE/coordinator.toml" down
```

## 5. Check the answer with a different solver

```bash
python -m showcase.quasar.reference --visits 256 --cells 65536
python -m showcase.quasar.viewer "$OUT/cluster.npz" --cells 65536
```

Open `cluster.html` in `$OUT`. Select a point in the posterior plot to examine
that delay across all seasons. How far can you drag B before a feature that
lined up in one season no longer matches in the next?

The [reference calculation](reference.py) sorts the two sets of source times
for each trial delay. It uses the fact that, given the current source value,
a later value needs only the intervening time $\delta t$.

```math
a=e^{-\delta t/\tau},\quad
F_{j+1}\mid F_j\sim\mathcal N(aF_j,\sigma_F^2(1-a^2)).
```

### How the filter and the evidence integral work

If the current source has conditional mean $m$ and variance $P$, initialize
them at zero and $\sigma_F^2$ before the first observation. For each sorted
measurement propagate the state, compute the prediction error $e$ and its
variance $S$, then update the state.

```math
\begin{aligned}
m^-&=am,\quad P^-=a^2P+(1-a^2)\sigma_F^2,\\
e&=y_j-m^-,\quad S=P^-+s_j^2,\\
m&=m^-+\frac{P^-}{S}e,\quad P=\frac{s_j^2}{S}P^- .
\end{aligned}
```

We apply the same linear filter to $y$ and each column of the scaled design
matrix. Dividing the errors by $\sqrt S$ decorrelates the data. We can then
integrate out the Gaussian trend using a three-by-three linear solve.
Equivalently, for $B=\operatorname{Cov}(\beta)$ the integrated density is

```math
p(y\mid\Delta)=\mathcal N_n(y\mid 0,C+HBH^\top).
```

Only the delay remains. The prior is uniform, so the evidence is the
average of the integrated density over equal-width cells. We use midpoint
quadrature in log space.

```math
Z=\frac{1}{120}\int_{-60}^{60}p(y\mid\Delta)\,d\Delta
\ \simeq\ \frac{1}{M}\sum_{j=1}^M p(y\mid\Delta_j).
```

Doubling $M$ from 32,768 to 65,536 changed $\ln Z$ by **0.0000044 nats**.
The [tests](../../cicd/tests/test_quasar_showcase.py) compare the filter
to the dense marginal density even when the two images have identical times.

### Compare the delay and evidence

| 256 visits per image | Seconds | Logical calls | $\ln Z$ ± estimated error | Delay mean ± posterior SD |
| --- | ---: | ---: | ---: | ---: |
| Independent filter | — | — | 788.80855 | 23.71787 ± 0.22243 d |
| Coordinator GPU + CPU | 125.89 | 175,174 | 788.92931 ± 0.33370 | 23.73213 ± 0.22419 d |
| Add two remote CPUs | **117.81** | 199,905 | 788.90493 ± 0.33223 | 23.72345 ± 0.24042 d |

The independent central 95% interval is **23.183–24.112 days**. It contains
the simulated 23.5 days. The quoted eight minutes compare the fitted and
independent **means**. The posterior uncertainty is several hours. The
distributed fit’s log evidence is 0.0964 nats above the independent value
and its delay standard deviation is about 8% larger. A single seed cannot
establish uncertainty calibration.

## Where did the time go?

These measurements used the worker implementation at `78f674f`. The three-host
fit went first and includes compilation. The single-host fit reused compiled
worker programs. Both exclude pool startup. Even with the same seed,
different devices can follow slightly different numerical trajectories.
The call counts differ by almost 25,000.

The matched-work benchmark starts at the injected parameters and takes 20
isotropic slices per replacement on a fixed likelihood contour. It discards
40 warm-up replacements and times three groups of 40. The measured groups
had zero compilation time and identical call counts for **every draw**.

| Layout | Calls | Seconds | Calls/s | Relative throughput |
| --- | ---: | ---: | ---: | ---: |
| Coordinator GPU + CPU | 16,195 | 10.975 | 1,476 | 1.00× |
| Add remote CPU A | 16,195 | 8.827 | 1,835 | 1.24× |
| Add remote CPU B as well | 16,195 | 7.999 | 2,025 | **1.37×** |

This **37% gain** describes the fixed workload only. For the full fit the GPU
returned 1,142 partial results and refilled 963 chain slots while other chains
were active. The coordinator spent 0.969 seconds processing events.

| Worker | Result groups | Time inside worker | Assignment time outside worker |
| --- | ---: | ---: | ---: |
| GPU | 1,186 | 98.28 s | 0.34 s |
| Coordinator CPU | 482 | 96.13 s | 0.18 s |
| Remote CPU A | 456 | 91.06 s | 4.20 s |
| Remote CPU B | 278 | 68.78 s | 26.83 s |

The last column subtracts worker elapsed time from the assignment interval
seen by the coordinator. It includes transport, tunnel overhead, serialization
and scheduling delays. These intervals overlap across workers. The slower link
still contributed useful work here. On your own cluster, compare the matched
workload with and without that worker, then check time to a scientific answer
and posterior agreement on the full run.
