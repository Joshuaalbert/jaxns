# Cost of ready model evaluations

This diagnostic isolates the sampler. Use the [standard suite](README.md)
for posterior quality, evidence accuracy and runner performance. The
diagnostic fixes the same 32 seeds at the centre of the 18D stiff ridge,
with log likelihood thresholds from 20 to 1e8 below the peak. A synthetic
spectrum adds four differentiable sine transforms of 1,024 channels.
These seeds stress different rejection lengths. They are not draws from a
constrained prior, so this test makes no mixing or evidence claims.

Run from the repository root with JAXNS installed. Use the same script
on both revisions and pass `--batch 0` alone for older releases. Zero in
this script selects the unchanged sampler defaults.

```bash
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
python -m benchmarks.ready_proposals --batch 0 1 4 8
python -m benchmarks.ready_proposals --batch 0 1 4 8 --census
python -m benchmarks.ready_proposals --batch 0 1 4 8 --channels 0 --repeats 11
```

## Measurements for issue #328

One Neoverse V2 CPU core on Dorrie, Python 3.12, JAX 0.10.0, x64, base
`bf93690`. The sampler used 32 slices or eight reflection cycles with five
midpoint steps each. Each row times five synchronized repetitions after
compilation and warm-up. A separate instrumented run counted each evaluated
point including unused slots. A gradient counts as one differentiated
evaluation. Temporary bytes come from XLA's compiled memory analysis
and exclude arguments, results and process memory.

| Kernel | Width | Logical calls | Physical calls | Median ms | Temporary bytes |
|---|---:|---:|---:|---:|---:|
| UniDim base | 32 | 8,646 | 16,192 | 636 | 458,128 |
| UniDim | 1 | 8,646 | 8,646 | 346 | 318,232 |
| UniDim | 4 | 8,646 | 9,344 | 373 | 318,232 |
| UniDim | 8 | 8,646 | 10,096 | 402 | 318,232 |
| Reflection base | 32 | 2,125 | 5,120 | 356 | 572,968 |
| Reflection | 1 | 2,125 | 2,125 | 238 | 47,400 |
| Reflection | 4 | 2,125 | 2,348 | 245 | 99,240 |
| Reflection | 8 | 2,125 | 2,648 | 256 | 168,424 |

At width four, lowering and compilation took 2.56 s for UniDim and
3.47 s for reflection, against 2.56 and 3.05 s on the base. With the
spectrum removed, the cheap ridge took 8.53 to 7.94 ms for UniDim and
1.33 to 1.53 ms for reflection. Packing is opt-in. Accelerator throughput
and the cost of the user's model determine the useful width.
