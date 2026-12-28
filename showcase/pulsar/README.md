# Can we time a pulsar through a four-month gap and measure a black hole’s spin?

A neutron star flashes roughly 100 times a second. It orbits a white dwarf every
90 minutes. Every three days the pair completes a much larger orbit around a
spinning black hole of 10,000 solar masses. Turn the telescope off for four
months and roughly **a billion rotations** pass before the next observation.
Can we recover the missing pulse count well enough to predict a third campaign?

```mermaid
flowchart LR
    A["Campaign A · day 0<br/>24 visits"] -->|"Unknown whole turns"| B["Campaign B · day 120<br/>24 visits"]
    A --> Fit["Fit 29 parameters<br/>with JAXNS"]
    B --> Fit
    Fit -->|"Predict before looking"| C["Campaign C · day 207<br/>9 visits"]
```

In this **synthetic follow-up** the answer for the third campaign is **0.318 ms**
root mean square error in pulse phase, close to the simulated noise of 0.303 ms.
The phase is measured modulo one rotation. We can check the prediction even
though campaign C cannot tell us the absolute count across the second gap.

We’ll build a timing model, fit the first two campaigns on a cluster, then replay
posterior orbits with the full numerical integrator. At the end you can follow
the binary in 3D and select an orbit from a pair plot. All the code is in
`showcase/pulsar`. For a short CPU rehearsal, use the reduced run in step 5.

## What did the telescope measure?

Each telescope visit gives three estimates of pulse phase in **turns**, one at each of
0.8, 1.4 and 2.0 GHz, plus a normalized peak and an angular width. We start
after the pulses have been detected. A change in orbital distance shifts all
three phases together. Interstellar electrons delay the low frequencies more.
This lets us fit the integrated electron column, called the **dispersion
measure** (DM), alongside the orbit.

We assume an earlier observation has already localized the source. If $q$ is
the vector of 29 timing parameters, our complete prior in sampling coordinates is

```math
w\sim\mathcal N_{29}(0,I),\qquad q=\mu+\operatorname{diag}(s)V^\top w,
\qquad V^\top V=I.
```

The rotation $V$ comes from the derivatives of the predicted observations at
the prior centre. It helps align proposals with the constrained directions.
It preserves the independent $q_j\sim\mathcal N(\mu_j,s_j^2)$ priors.
[The system definition](system.py) and the generated `data.priors.csv` give
every mean, scale and injected value. The distinction matters here. For example,
the prior for the redshifted black-hole mass has a standard deviation of only
0.08 solar masses.

| Parameters | Count | What varies |
| --- | ---: | --- |
| Masses | 3 | Redshifted neutron-star, white-dwarf and black-hole masses |
| Inner and outer orbits | 6 + 5 | Period, eccentricity, inclination, periapsis and initial mean anomaly for each, plus the relative node |
| Three spins | 3 + 3 + 3 | Black-hole spin vector, pulsar frequency and axis, log white-dwarf spin period and axis |
| Radio emission | 4 | Initial phase, frequency derivative, magnetic tilt and log beam width |
| Line of sight | 2 | Redshift and dispersion measure |

The external redshift measurement gives $z\sim\mathcal N(0.0100,0.0001^2)$.
We divide redshifted masses and periods by $1+z$ to recover source values.
The redshift uncertainty alone contributes about one solar mass of uncertainty
to the black-hole mass. Treating the redshift as exact would hide this effect.

## From three moving bodies to five observables

We evolve **all three bodies**, including black-hole recoil. Use geometric
units $G=c=1$. The Hamiltonian $H$ combines Newtonian motion, the first
post-Newtonian correction and leading spin–orbit coupling. With positions
$\mathbf x_i$, canonical momenta $\mathbf p_i$ and spins $\mathbf S_i$,

```math
\dot{\mathbf x}_i=\frac{\partial H}{\partial\mathbf p_i},\quad
\dot{\mathbf p}_i=-\frac{\partial H}{\partial\mathbf x_i},\quad
\dot{\mathbf S}_i=\frac{\partial H}{\partial\mathbf S_i}\times\mathbf S_i,\quad
\dot{\tau}=1-\tfrac12|\dot{\mathbf x}_{\rm NS}|^2-U_{\rm NS}.
```

Here $\tau$ is the pulsar clock and $U_{\rm NS}$ is the potential from its
two companions. The spin axes precess. As the radio beam sweeps the sightline,
its closest approach sets the phase and its miss angle sets the peak.

<details>
<summary>Expand the Hamiltonian and the numerical integration step</summary>

Write $\mathbf u_i=\mathbf p_i/m_i$, $r_{ij}=|\mathbf x_i-\mathbf x_j|$,
$\mathbf n_{ij}=(\mathbf x_i-\mathbf x_j)/r_{ij}$ and
$U_i=\sum_{j\ne i}m_j/r_{ij}$. The [reference Hamiltonian](reference.py) uses

```math
\begin{aligned}
H_{\rm N}&=\tfrac12\sum_i m_i u_i^2-\sum_{i<j}\frac{m_i m_j}{r_{ij}},\\
H_{\rm 1PN}&=\sum_i m_i\left(-\frac{u_i^4}{8}+\frac{U_i^2}{2}\right)\\
&+\sum_{i<j}\frac{m_i m_j}{2r_{ij}}\left[-3(u_i^2+u_j^2)+7\mathbf u_i\cdot\mathbf u_j
+(\mathbf n_{ij}\cdot\mathbf u_i)(\mathbf n_{ij}\cdot\mathbf u_j)\right],\\
H_{\rm SO}&=\sum_{i\ne j}\frac{m_j}{r_{ij}^2}\mathbf S_i\cdot
\left[\mathbf n_{ij}\times\left(\tfrac32\mathbf u_i-2\mathbf u_j\right)\right],\\
H&=H_{\rm N}+H_{\rm 1PN}+H_{\rm SO}.
\end{aligned}
```

The square $U_i^2$ includes interactions between the two companions.
See [Lousto & Nakano](https://arxiv.org/abs/0710.5542) and
[Hartung & Steinhoff](https://arxiv.org/abs/1011.1179) for the conventions.
This weak-field calculation omits radiation reaction, spin–spin interactions,
finite-size effects and higher post-Newtonian terms.

The [C++ integrator](force.cpp) advances the state $Y$ with derivatives $f(Y)$,
the twelve stages of the eighth-order DOP853 formula and bounded substeps $h$.
It integrates both forward and backward from the initial epoch.

```math
k_i=f\left(Y_n+h\sum_{j<i}a_{ij}k_j\right),\qquad
Y_{n+1}=Y_n+h\sum_{i=1}^{12}b_i k_i .
```

We compare the analytical derivatives to automatic differentiation of $H$
in the [tests](../../cicd/tests/test_pulsar_showcase.py). The [model notes](model.md)
give physical constants, initial conditions and clock conventions.

</details>

The receiver is inertial on the positive $z$ axis. We omit Solar System motion
and gravity. Let $D$ be the change since the reference epoch in geometric
light travel time plus the gravitational delay from each companion. The latter
is the **Shapiro delay**. For a scheduled arrival offset $d$ we correct the
emission time by one Newton step. Write $C=\tau(t)-t$ for the accumulated
clock offset and $v_z$ for line-of-sight speed.

```math
\delta t=\frac{d-D}{1-v_z},\qquad T=t+C+\delta t .
```

Define $F=100/1.01$ Hz as the nominal clock, $\nu_z$ as the fitted redshifted
frequency, $\lambda$ as the sightline longitude in turns in the precessing
star’s frame and $f$ as radio frequency in GHz. Our predicted residual phase is

```math
\phi_f=\phi_0+(\nu_z-F)t+\nu_z(C+\delta t)+\tfrac12\dot{\nu}_z T^2
-\lambda-F\,\frac{4.148808\times10^{-3}(\mathrm{DM}-100)}{f^2}.
```

The final term removes the residual plasma delay relative to a nominal DM
of 100 pc cm⁻³. See [Pennucci et al.](https://arxiv.org/abs/1402.1672)
for the wideband timing context. For magnetic tilt $\alpha$, sightline polar
angle $\beta$ and beam scale $\sigma_b$, the peak and width predictions are

```math
P=\exp\left[-\frac{(\beta-\alpha)^2}{2\sigma_b^2}\right],\qquad
W=\frac{\sigma_b}{\sqrt{\sin\alpha\sin\beta}}.
```

### One unknown pulse count changes the likelihood

Within each campaign we can count turns between visits. A has an absolute
reference. For B the same integer $k$ shifts **all 72 phase measurements**.
Let $r_{if}=\phi_{if}-y_{if}$ and $g_s(r)=\mathcal N(r\mid0,s^2)$.
With independent Gaussian measurement errors the [likelihood](model.py) is

```math
\begin{aligned}
\mathcal L(q)={}&\prod_{i\in A\cup B}g_{0.018}(P_i-y_i^P)\,
 g_{0.006}(W_i-y_i^W)\\
&\times\prod_{i\in A,f}g_{0.03}(r_{if})\,
 \sum_{k\in\mathbb Z}\prod_{i\in B,f}g_{0.03}(r_{if}-k).
\end{aligned}
```

The code sums the nearest integer to B’s mean residual and two neighbours
on either side. Further terms are negligible at this noise level. Wrapping
each measurement independently would discard the pulse count **within** B.

### Why this can run millions of times

We integrate the orbits once at a set of nearby parameter values. We fit a
quadratic approximation to five quantities at each visit, the clock offset,
delay, longitude, polar angle and radial speed. With $u=V^\top w$ and a
selected set $\mathcal I$ of interactions the approximation has the form

```math
\widehat O(u)=O_0+\sum_j L_j u_j+\sum_{(j,k)\in\mathcal I}Q_{jk}u_j u_k .
```

This is the differentiable function the sampler sees on each evaluation.
We check it on independent orbits before fitting and on posterior draws
afterwards. Its accuracy depends on the narrow discovery priors. A blind
search over different orbits or more pulse counts would need fresh validation.

## 1. Prepare the same environment on each host

Run the commands from the **repository root** on Linux. Use the same checkout,
Python, JAX, jaxlib and numerical dependencies on each host. The example uses
the worker configuration in [#331](https://github.com/Joshuaalbert/jaxns/pull/331)
and the model precision option in [#333](https://github.com/Joshuaalbert/jaxns/pull/333).
The measured runs used Python 3.12 and JAX 0.10.0. Install the matching accelerator
backend on GPU hosts. Run this setup in every shell before starting any worker.

```bash
python -m pip install -e '.[distributed]'
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export JAX_ENABLE_X64=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export EXAMPLE=showcase/pulsar OUT=showcase/pulsar/raw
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
python -m showcase.pulsar.prepare "$OUT/data.npz" --workers 4
python -m showcase.pulsar.check "$OUT/data.npz"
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

For a CPU-only rehearsal on one host, skip the pool and use the quick command
in step 5.

## 4. Fit the first two campaigns

On the coordinator, use the CPU for the scientific process and leave the GPUs
available to their workers.

```bash
JAX_PLATFORMS=cpu python -m showcase.pulsar.run "$OUT/data.npz" "$OUT/cluster" \
  --config "$EXAMPLE/coordinator.toml" --revision "$(git rev-parse HEAD)"
```

[The runner](run.py) uses the public `DistributedNestedSampler` and
`NestedSampler` interfaces. The command above also records counters
and writes everything needed by the viewer. Here is the essential science code
if you want to use the pool from a notebook instead. Run it once in a fresh
directory after step 3.

```python
from pathlib import Path

import jax
import jax.numpy as jnp
from jaxns.constrained_sampler import ReflectionSampler
from jaxns.distributed_core import DistributedNestedSampler
from jaxns.model import Model
from showcase.pulsar.model import prior_model
from showcase.pulsar.timing import load

data = load(Path("showcase/pulsar/raw/data.npz"))
settings = {
    "model": Model(prior_model, base_dtype=jnp.float64),
    "sampler": ReflectionSampler(),
    "root_allocation_degree": 870,
    "allocation_target": "evidence_improving",
    "collect_phantom_samples": True,
}
runner = DistributedNestedSampler(**settings, coordinator_port=5555)

def precise(state):
    return int(state.goal_loop_iter) > 0 and float(state.expected_log_Z_uncert) <= 0.2

state = runner.run_until_goal(
    precise, key=jax.random.PRNGKey(2709), args=(data,),
    checkpoint_dir=Path("showcase/pulsar/raw/notebook"), checkpoint_cadence=60,
)
result = jax.block_until_ready(state.to_state().to_result().trim())
print(float(result.log_Z_mean), float(result.log_Z_uncert))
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
JAX_PLATFORMS=cpu python -m showcase.pulsar.run "$OUT/data.npz" "$OUT/one-worker" \
  --config "$EXAMPLE/coordinator.toml" --revision "$(git rev-parse HEAD)"
python -m jaxns.cli --config "$EXAMPLE/coordinator.toml" down
```

For a single-process control, make the prepared `data.npz` available to the faster
GPU host. With that GPU free, use the local scheduler there.

```bash
JAX_PLATFORMS=cuda python -m showcase.pulsar.run "$OUT/data.npz" "$OUT/local" \
  --local --batch 128 --revision "$(git rev-parse HEAD)"
```

The default seed is 2709. Pair seeds across configurations and repeat with
`--seed` for a performance study. The [original comparison](results.md) used
2731 for the one-worker run. For a smaller CPU test you can go straight from
step 2 to the following commands. Use these eight roots only to check setup.
One eight-root distributed rehearsal gave $550.60\pm0.71$ for log evidence,
4.42 nats below the reference, even though its loose stopping rule passed.

```bash
JAX_PLATFORMS=cpu python -m showcase.pulsar.run "$OUT/data.npz" "$OUT/quick" \
  --local --batch 4 --roots 8 --target 2 --evidence-draws 16
python -m showcase.pulsar.analyse "$OUT/quick" --workers 4 --draws 32
```

Open `quick/pulsar.html` under `$OUT`. The following full analysis uses the
cluster output.

## 6. Check the posterior and explore the orbits

Run these on the CPU analysis host with the shared library built in step 2.
Choose `--workers` to match the CPU cores you can use.

```bash
python -m showcase.pulsar.analyse "$OUT/cluster" --workers 4
python -m showcase.pulsar.check "$OUT/data.npz" --direct --workers 4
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

## What did three machines buy us?

| Layout | Seed | Wall time | Logical evaluations | Calls/s | Classic $\ln Z$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two GPUs and one scalar CPU | 2709 | **421.45 s** | 28,067,150 | 66,597 | 555.005 ± 0.183 |
| RTX 3090 as the sole worker | 2731 | 627.30 s | 33,557,309 | 53,495 | 555.018 ± 0.168 |
| GH200, single process | 2709 | **409.42 s** | 36,201,305 | 88,420 | 554.935 ± 0.162 |

The cluster reached the evidence goal **33% sooner** than the coordinator
GPU alone. Only part of this came from throughput, which rose by 24%. The
runs also took different numbers of calls. Timers include compilation during
sampling and checkpoint writes. They exclude starting the pool, preparing
the response and analysing the posterior. The seed and compilation history
differed. These are single runs.

| Worker | Share of calls | Mean GPU use | Peak device memory | Chain refills |
| --- | ---: | ---: | ---: | ---: |
| Coordinator RTX 3090 | 76.27% | 43.9% | 2,036 MiB | 7,525 |
| Remote GH200 | 22.04% | 5.5% | 1,221 MiB | 2,999 |
| Remote CPU | 1.69% | — | — | 0 |

The fastest single device won by 12 seconds. Why? The remote GPU could
hold 256 chains, yet its median active count was only **20**. That left
little work for a batch of 128. It averaged 52.2% utilization on its own.
The coordinator spent 8.80 s handling events. Several worker timers overlap,
so adding them would overstate communication cost. The [measurement notes](results.md)
separate those counters and identify the extra instrumentation used to measure
each worker’s share. When sizing a pool, look at how much work is ready at once
and how fast each worker returns it.

## Did we find the right orbit?

The evidence $Z=\int\mathcal L(q)p(q)\,dq$ averages the likelihood over the prior.
An independent integration using scrambled Sobol points gave **$\ln Z=555.02156$**
for the fast model. It selected a gap correction of **−166,288 turns** relative
to the nominal clock. The next count was 52.8 log units behind.

The cluster saved **2,010,568 phantoms**, intermediate log likelihoods from
replacement chains. Conditioning on them gave $555.289\pm0.090$. This misses
the reference by about three reported standard deviations, despite the smaller
error bar. We used the final state of each chain for the classic estimate and
the posterior. Check both estimates against independent results before trusting
the narrower uncertainty.

For each of 3,072 resampled posterior draws we integrate the orbit again.
If $a_j=\mathcal L_{\rm direct}(q_j)/\mathcal L_{\rm fast}(q_j)$, the corrected
weights are $a_j/\sum_i a_i$ and the log-evidence correction is
$\ln(\sum_j a_j/3072)$. This gave **554.9375**, close to the separate
direct calculation of **554.9584**. Reweighting can only correct regions
represented in the sample.

| Source quantity | Simulated truth | Corrected median | Central 95% interval |
| --- | ---: | ---: | ---: |
| Black-hole mass in solar masses | 10,000 | 10,000.02 | 9,998.02–10,002.03 |
| Dimensionless spin magnitude | 0.7000 | 0.6994 | 0.6914–0.7073 |
| Spin tilt in degrees | 45 | 45.005 | 44.794–45.228 |
| White-dwarf spin period in hours | 2 | 3.15 | 1.30–7.94 |

In the viewer, pick two draws at opposite ends of the white-dwarf spin-period
distribution. Follow the binary and inspect the predicted arrival phases.
The data allow a wide range of stellar rotation periods even as they narrow the
black-hole spin. All 27 withheld phase residuals were compatible with zero
within their 95% predictive intervals. That last comparison tests the clock
on observations the sampler never saw.
