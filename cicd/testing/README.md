# CI/CD Test Support

This folder contains deterministic model builders and other support shared by
demos and designed system tests. It must not contain scientific assertions;
those belong in the caller.

## Historical release fixtures

The small CSV files in `data/` project the measurements in the
[study index](../../benchmarks/history.md) onto the columns used by
`test_package_requirements.py`. Preserve the recorded values and seed order.

- `spike_slab.csv` contains the four 30-seed Spike–Slab 8D series from #247
  (v2 and v3, phantoms off and on). V2 has no conditioning gate.
- `ridge_coverage.csv` keeps the 30 independent trees from #312.
- `ridge_defaults.csv` keeps the five independent validation cohorts and
  the separate standard run from #312. The pilot runs are excluded.
