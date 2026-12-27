# Cost of ready model evaluations

This diagnostic isolates both built-in samplers. For evidence accuracy
and whole runs use the [standard suite](README.md). Here the 32 seeds
start at the centre of the [18D ridge](../cicd/tests/stiff_ridge.py).
The constraints range from 20 to 100 million below the peak to stress
unequal rejection lengths. The expensive version adds four differentiable
sine transforms over 1,024 channels. These artificial seeds cannot test
mixing or evidence.

Run from the repository root with JAXNS installed. The diagnostic uses
`--batch 0` for the complete-chain reference and `--batch -1` for the
direct sampler API. Use the latter alone with this script on the base
checkout. Positive values exercise the same continuation as the local
runner. In applications set `NestedSampler(..., likelihood_batch_size=4)`.

```bash
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
python -m benchmarks.ready_proposals --batch 1 4 8 --channels 0 --repeats 7
python -m benchmarks.ready_proposals --batch 1 4 8 --channels 1024 --repeats 7
python -m benchmarks.ready_proposals --batch 1 4 8 --channels 1024 --census
```

## Measurements for issue #328

Dorrie, one Neoverse V2 CPU core, Python 3.12, JAX 0.10.0, float64
coordinates and measures. UniDim used 32 slices. Reflection used eight
cycles with five midpoint steps each. Times are medians of seven warmed,
synchronized calls. The base is `bf93690`, which already continued long
UniDim chains across slice transitions. The base timings use its direct
sampler API. Using complete-chain vectorization as the baseline instead
would overstate the improvement for UniDim.

| Sampler | Width | Cheap ms | Spectrum ms | Spectrum physical calls | XLA temporary bytes, spectrum |
|---|---:|---:|---:|---:|---:|
| UniDim base | 32 | 8.51 | 639.8 | 16,192 | 458,128 |
| UniDim | 1 | 11.06 | 352.5 | 8,646 | 322,464 |
| UniDim | 4 | 11.03 | 356.1 | 8,740 | 322,464 |
| UniDim | 8 | 7.31 | 360.7 | 8,952 | 330,080 |
| Reflection base | 32 | 1.33 | 358.6 | 5,120 | 572,968 |
| Reflection | 1 | 2.32 | 239.6 | 2,125 | 189,600 |
| Reflection | 4 | 2.47 | 302.7 | 2,668 | 199,904 |
| Reflection | 8 | 2.04 | 359.1 | 3,128 | 295,456 |

A separate instrumented run counted each evaluated point including filler.
A gradient counts as one differentiated evaluation. Logical counts on the
spectrum remained 8,646 and 2,125 respectively. Temporary bytes are from
compiled memory analysis and exclude inputs, outputs and process memory.
At width eight lowering and compilation took 3.5 s for UniDim and 6.1 s
for reflection, versus 2.5 s and 3.1 s on the base.

The local automatic limit of eight helped UniDim on both models here.
Reflection on the cheap model paid for extra state handling even at eight.
For this CPU spectrum, scalar calls gave the lowest warmed times for both.
Measure a representative likelihood on the intended hardware before choosing
a width. The distributed study in PR #331 also measures the cost of
conditional branches on workers.
