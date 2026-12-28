"""Run one or all public-API benchmark cells. See benchmarks/README.md."""

import argparse
import itertools
import json
import math
import os
import platform
import re
import resource
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import jax
import numpy as np

from benchmarks.problems import PROBLEMS, posterior_error, problem
from jaxns.constrained_sampler import UniDimSliceSampler
from jaxns.core import NestedSampler
from jaxns.distributed_core import DistributedNestedSampler
from jaxns.model import Model
from jaxns.results import NestedSamplerResults
from jaxns.run_config import resolve_run_config
from jaxns.runtime.config import load_runtime_config

ALLOCATIONS = ("uniform", "evidence_improving")
SAMPLERS = ("slice", "reflection")


def make_runner(
    model: Model, allocation: str, sampler: str, port: int | None = None,
) -> NestedSampler | DistributedNestedSampler:
    """Use default reflection settings and compare with five slices per dimension."""
    kernel = None
    if sampler == "slice":
        kernel = UniDimSliceSampler(num_slices=5 * model.U_ndims())
    elif sampler != "reflection":
        raise ValueError(f"Unknown sampler {sampler!r}.")
    if port is None:
        return NestedSampler(model=model, allocation_target=allocation, sampler=kernel)
    return DistributedNestedSampler(
        model=model, coordinator_port=port, allocation_target=allocation, sampler=kernel,
    )


def budgets(runner: NestedSampler | DistributedNestedSampler, mode: str) -> dict:
    # Read the same dimension-dependent defaults as the runner, for reporting only.
    settings = resolve_run_config(
        execution=mode, model=runner.model, args=(), params=None, sampler=runner.sampler,
        root_allocation_degree=runner.root_allocation_degree, max_samples=runner.max_samples,
        collect_phantom_samples=runner.collect_phantom_samples,
        allocation_target=runner.allocation_target, delta_K=runner.delta_K,
        initial_capacity=runner.initial_capacity, unlimited_samples=runner.unlimited_samples,
    )
    return {
        "roots": settings.root_allocation_degree, "likelihood_batch_size": (
            runner.likelihood_batch_size if mode == "local" else None
        ),
        "delta_K": settings.delta_K, "max_samples": settings.max_samples,
        "initial_capacity": settings.initial_capacity, "dimension": settings.dimension,
        "kernel": repr(settings.sampler), "phantoms": settings.num_phantom_samples,
        "dlogZ": float(runner.depth_condition.dlogZ),
    }


def scores(name: str, result: NestedSamplerResults) -> dict:
    """Check the same scientific outputs for every run, outside the timer."""
    n = int(result.total_num_samples)
    x = np.asarray(result.X_samples["x"][:n], dtype=float)
    log_dp = np.asarray(result.log_dp[:n], dtype=float)
    return {
        "log_z": float(result.log_Z_mean),
        "sigma": float(result.log_Z_uncert),
        "posterior_error": posterior_error(name, x, log_dp),
        "evals": int(result.total_num_likelihood_evaluations),
        "stop": int(result.termination_reason),
    }


def accuracy(
    runner: NestedSampler, name: str, seed: int, target: float, plots: Path | None,
) -> dict:
    """Score run() first. Continue the same tree to measure all work to precision."""
    state = runner.run(key=jax.random.PRNGKey(seed))
    result = state.to_result()
    default = scores(name, result)
    if plots is not None:
        plots.mkdir(parents=True, exist_ok=True)
        result.plot_cornerplot(save_name=plots / "corner.png")
        result.plot_diagnostics(save_file=plots / "diagnostics.png")

    def precise(s):
        return bool(s.expected_log_Z_uncert <= target)

    if int(state.termination_reason) == 0 and not precise(state):
        state = runner.resume_until_goal(state, precise)
    reached = int(state.termination_reason) == 0 and bool(state.depth_reached) and precise(state)
    return {
        **default,
        "reached": reached,
        "goal_stop": int(state.termination_reason),
        "goal_evals": int(state.total_num_likelihood_evaluations),
        "goal_log_z": float(state.expected_log_Z_mean),
        "goal_sigma": float(state.expected_log_Z_uncert),
    }


def workers(config: Path | None) -> list[dict]:
    """Read the running pool outside the timed region. Never start or stop another stack."""
    if config is None:
        return []
    status = json.loads(subprocess.check_output(
        [sys.executable, "-m", "jaxns.cli", "--config", str(config), "status"], text=True,
    ))
    pool = sorted(status.get("workers", []), key=lambda w: w["worker_id"])
    if status.get("sessions") or not pool or not all(w["state"] == "ready" for w in pool):
        raise RuntimeError("Start an idle, dedicated worker pool before benchmarking.")
    return pool


def execution_metadata(pool: list[dict]) -> dict:
    """Keep the execution layout, without worker names, hostnames or flag paths."""
    # Pool identity still matters for the before/after consistency check in timing().
    # Device selectors can be UUIDs and free-form XLA options can include user paths.
    flags = os.environ.get("XLA_FLAGS", "").split()
    return {
        "machine": f"{platform.system()}-{platform.machine()}",
        "xla_flags": [f for f in flags if re.fullmatch(r"--[\w-]+(?:=(?:\d+|true|false))?", f)],
        "workers": [
            {k: w[k] for k in ("platform", "batch_size", "likelihood_batch_size")}
            for w in pool
        ],
    }


def timing(
    runner: NestedSampler | DistributedNestedSampler, name: str, config: Path | None, seed: int,
) -> dict:
    """Time the synchronized public run, including distributed dispatch and transport."""
    before = workers(config)
    compile_times = []

    def record(event, seconds, **metadata):
        if event == "/jax/core/compile/backend_compile_duration":
            compile_times.append(seconds)

    key = jax.random.PRNGKey(seed).block_until_ready()
    jax.monitoring.register_event_duration_secs_listener(record)
    try:
        start = time.perf_counter()
        state = runner.run(key=key)
        if config is not None:
            state = state.to_state()
        jax.block_until_ready(state)
        elapsed = time.perf_counter() - start
    finally:
        jax.monitoring.unregister_event_duration_listener(record)

    after = workers(config)
    for old, new in zip(before, after, strict=True):
        for field in ("worker_id", "process_id", "batch_size", "likelihood_batch_size"):
            if old[field] != new[field]:
                raise RuntimeError("Worker pool changed during the run.")
    worker_compile = sum(w["compile_s"] for w in after) - sum(w["compile_s"] for w in before)
    result = state.to_result()
    # Result conversion can dispatch asynchronously too. Drain it outside the timer.
    jax.block_until_ready(result)
    return {
        "seconds": elapsed, "compile_s": sum(compile_times), "worker_compile_s": worker_compile,
        **scores(name, result),
    }


def run_cell(args: argparse.Namespace, name: str, allocation: str, sampler: str) -> None:
    mode = "distributed" if args.config else "local"
    cell = f"{args.suite}-{name}-{mode}-{allocation}-{sampler}"
    output = args.output / f"{cell}-{args.start}.jsonl"
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory for {cell}.")
    case = problem(name)
    model = case.model
    model.sanity_check(jax.random.PRNGKey(42))
    port = None
    if args.config:
        port = load_runtime_config(args.config).network.port
        if port is None:
            raise ValueError("Use the coordinator configuration for distributed timing.")
    runner = make_runner(model, allocation, sampler, port)
    pool = workers(args.config)
    header = {
        "revision": args.revision, "problem": name, "reference": case.log_z, "start": args.start,
        "suite": args.suite, "mode": mode, "allocation": allocation, "sampler": sampler,
        "target": args.target, "seeds": args.seeds,
        "jaxns": version("jaxns"), "jax": jax.__version__, "jaxlib": jax.lib.__version__,
        "python": platform.python_version(),
        "device": jax.devices()[0].device_kind, "backend": jax.default_backend(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if sys.platform == "linux" else None,
        "x64": jax.config.x64_enabled,
        "cube_dtype": str(jax.tree.leaves(model.sample_U(jax.random.PRNGKey(0)))[0].dtype),
        **execution_metadata(pool),
        **budgets(runner, mode),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        print(json.dumps(header, allow_nan=False), file=stream, flush=True)
        if args.suite == "timing":
            # Compile and warm this specialization separately from every measured seed.
            warm = timing(runner, name, args.config, 2**31 - 1)
            print(json.dumps({"warmup": warm}, allow_nan=False), file=stream, flush=True)
            print(cell, "warmup", warm, flush=True)
        for seed in range(args.start, args.start + args.seeds):
            if args.suite == "timing":
                row = timing(runner, name, args.config, seed)
                # A new capacity or worker batch shape can compile even after warm-up.
                # Keep those attempts visible and repeat exactly the same seed.
                for _ in range(3):
                    if not row["compile_s"] and not row["worker_compile_s"]:
                        break
                    extra = {"seed": seed, "warmup": row}
                    print(json.dumps(extra, allow_nan=False), file=stream, flush=True)
                    row = timing(runner, name, args.config, seed)
                if row["compile_s"] or row["worker_compile_s"]:
                    raise RuntimeError(f"{cell} seed {seed} did not reach steady state.")
            else:
                plots = None
                if args.plots and seed == args.start:
                    plots = args.output / cell / str(seed)
                row = accuracy(runner, name, seed, args.target, plots)
            row["seed"] = seed
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            row["peak_rss_kib"] = rss // 1024 if sys.platform == "darwin" else rss
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            print(cell, row, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("accuracy", "timing"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--problem", choices=PROBLEMS)
    parser.add_argument("--allocation", choices=ALLOCATIONS)
    parser.add_argument("--sampler", choices=SAMPLERS)
    parser.add_argument("--seeds", type=int)
    parser.add_argument("--start", type=int, default=100, help="First seed (default 100)")
    parser.add_argument("--target", type=float, help="Accuracy goal in nats (default 0.2)")
    parser.add_argument("--config", type=Path, help="Running coordinator TOML for timing")
    parser.add_argument("--plots", action="store_true", help="Plot the first seed per problem")
    parser.add_argument("--revision", help="Source commit for runs outside a git checkout")
    args = parser.parse_args()
    if args.suite == "timing" and args.target is not None:
        parser.error("--target applies to accuracy only.")
    if args.suite == "accuracy" and args.target is None:
        args.target = 0.2
    if args.seeds is None:
        args.seeds = 30 if args.suite == "accuracy" else 5
    if args.start < 0 or args.start + args.seeds > 2**31 - 1:
        parser.error("Use seeds from 0 through 2**31 - 2. The last seed is reserved for warm-up.")
    if args.seeds <= 0:
        parser.error("Seed count must be positive.")
    if args.target is not None and (not math.isfinite(args.target) or args.target <= 0):
        parser.error("Uncertainty target must be positive and finite.")
    if args.config and args.suite != "timing":
        parser.error("--config applies to distributed timing only.")
    if args.suite == "timing" and args.plots:
        parser.error("--plots applies to accuracy only.")
    if args.revision is None:
        args.revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if args.problem and args.allocation and args.sampler:
        run_cell(args, args.problem, args.allocation, args.sampler)
        return

    # A long sweep can exhaust the process's memory mappings for LLVM code.
    # Start a fresh client per setting and keep the worker pool running.
    # Run sequentially to avoid contention between measurements.
    problems = (args.problem,) if args.problem else PROBLEMS
    for name, allocation, sampler in itertools.product(
        problems,
        (args.allocation,) if args.allocation else ALLOCATIONS,
        (args.sampler,) if args.sampler else SAMPLERS,
    ):
        command = [
            sys.executable, "-m", "benchmarks.run", args.suite,
            "--problem", name, "--allocation", allocation, "--sampler", sampler,
            "--output", str(args.output), "--start", str(args.start),
            "--seeds", str(args.seeds), "--revision", args.revision,
        ]
        if args.target is not None:
            command.extend(["--target", str(args.target)])
        if args.config:
            command.extend(["--config", str(args.config)])
        if args.plots:
            command.append("--plots")
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
