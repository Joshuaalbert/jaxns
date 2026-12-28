# Maintained benchmarks

Use the [public API benchmark suite](../../benchmarks/README.md) for performance
reviews. It covers three 18D accuracy problems, likelihood work to a precision
goal and a cheap timed workload in local and distributed processes. Every case
crosses two allocation policies with two replacement samplers.

Run on controlled hardware. Record the source revision, environment, worker
configuration, resolved defaults and seeds. Report compilation separately from
steady-state timing. Compare each problem separately across paired seeds.
Wall-clock variability on shared CI workers does not determine test outcomes.

The [study index](../../benchmarks/history.md) links to earlier experiments,
including the matched v2 release comparison and the original ridge coverage
measurements. The standard-problem and paper tests keep their own protocols.
