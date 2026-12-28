"""Time a fresh pulsar fit on a dedicated worker pool or one local device."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.pulsar.model import prior_model
from benchmarks.pulsar.system import DIM
from benchmarks.pulsar.timing import load
from jaxns.constrained_sampler import ReflectionSampler
from jaxns.core import NestedSampler
from jaxns.distributed_core import DistributedNestedSampler
from jaxns.model import Model
from jaxns.runtime.config import load_runtime_config
from jaxns.state import State


def snapshot(config: Path) -> dict:
    """Query the CLI outside the timer. Raw status is kept in memory only."""
    status = json.loads(
        subprocess.check_output(
            [sys.executable, "-m", "jaxns.cli", "--config", str(config), "status"],
            text=True,
        )
    )
    if (
        status["sessions"]
        or not status["workers"]
        or any(worker["state"] != "ready" for worker in status["workers"])
    ):
        raise RuntimeError("Use an idle, dedicated worker pool for comparable counters.")
    return status


def usage(before: dict, after: dict) -> dict:
    """Report worker counter differences without recording machine identifiers."""
    old = {w["worker_id"]: w for w in before["workers"]}
    new = {w["worker_id"]: w for w in after["workers"]}
    if old.keys() != new.keys() or before["process_id"] != after["process_id"]:
        raise RuntimeError("Pool changed during measurement.")
    rows = []
    for key in sorted(old):
        if old[key]["process_id"] != new[key]["process_id"]:
            raise RuntimeError("Worker restarted during measurement.")
        row = {
            field: new[key][field]
            for field in (
                "platform",
                "batch_size",
                "likelihood_batch_size",
            )
        }
        for field in (
            "compile_s",
            "execution_s",
            "elapsed_s",
            "assignment_s",
            "assignments",
            "partial_results",
            "refilled_lanes",
        ):
            row[field] = new[key][field] - old[key][field]
        rows.append(row)
    return {"coordination_s": after["coordination_s"] - before["coordination_s"], "workers": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path, help="New directory, unique to this run")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", type=Path, help="Running coordinator TOML")
    mode.add_argument("--local", action="store_true")
    parser.add_argument("--batch", type=int, help="Local likelihood batch size, default 128")
    parser.add_argument("--seed", type=int, default=2709)
    parser.add_argument("--revision", help="Source revision for comparisons, e.g. a Git commit")
    parser.add_argument("--roots", type=int, default=30 * DIM)
    parser.add_argument("--target", type=float, default=0.2)
    parser.add_argument("--evidence-draws", type=int, default=1024)
    opt = parser.parse_args()
    if opt.config and opt.batch is not None:
        parser.error("Set distributed batch sizes per worker in TOML.")
    if opt.roots < 2 or not 0 < opt.target < np.inf or opt.evidence_draws < 2:
        parser.error("Use at least two roots and evidence draws and a positive finite target.")
    data = load(opt.data)
    settings = {
        "model": Model(prior_model, base_dtype=jnp.float64),
        "sampler": ReflectionSampler(),
        "root_allocation_degree": opt.roots,
        "allocation_target": "evidence_improving",
        "collect_phantom_samples": True,
        "verbose": True,
    }
    if opt.local:
        batch = 128 if opt.batch is None else opt.batch
        runner = NestedSampler(**settings, likelihood_batch_size=batch)
    else:
        port = load_runtime_config(opt.config).network.port
        if port is None:
            parser.error("Use the coordinator TOML for --config.")
        runner = DistributedNestedSampler(**settings, coordinator_port=port)
        before = snapshot(opt.config)

    def done(state: State) -> bool:
        return int(state.goal_loop_iter) > 0 and float(state.expected_log_Z_uncert) <= opt.target

    # A checkpoint in an existing directory would silently resume a different timer.
    opt.output.mkdir(parents=True, exist_ok=False)
    key = jax.random.PRNGKey(opt.seed).block_until_ready()
    start = time.perf_counter()
    state = runner.run_until_goal(
        done,
        key=key,
        args=(data,),
        checkpoint_dir=opt.output / "checkpoint",
        checkpoint_cadence=60,
    )
    if not opt.local:
        state = state.to_state()
    jax.block_until_ready(state)
    elapsed = time.perf_counter() - start
    if not opt.local:
        after = snapshot(opt.config)
    results = jax.block_until_ready(state.to_result().trim())
    results.save(str(opt.output / "results.pkl"))
    # Store only the small set of arrays needed for direct replay. Keep the
    # original rotation and data with the fitted samples for a consistent check.
    with np.load(opt.data) as inputs:
        np.savez(
            opt.output / "posterior.npz",
            w=results.X_samples["w"],
            logdp=results.log_dp,
            ll=results.log_L,
            logz=results.log_Z_mean,
            rotation=data.rotation,
            schedule=inputs["schedule"],
            observed=inputs["observed"],
        )
    calls = int(results.total_num_likelihood_evaluations)
    metrics = {
        "mode": "local" if opt.local else "distributed",
        "jax": jax.__version__,
        "revision": opt.revision,
        "seed": opt.seed,
        "dimensions": DIM,
        "rounds": int(state.goal_loop_iter),
        "sampler": "reflection",
        "allocation_target": settings["allocation_target"],
        "base_dtype": "float64",
        "roots": opt.roots,
        "target": opt.target,
        "reached": done(state),
        "seconds": elapsed,
        "samples": int(results.total_num_samples),
        "calls": calls,
        "calls_per_second": calls / elapsed,
        "logz": float(results.log_Z_mean),
        "uncertainty": float(results.log_Z_uncert),
        "evidence_draws": opt.evidence_draws,
        "phantoms": int(np.sum(results.valid_phantom)) * results.log_L_phantom.shape[1],
    }
    if opt.local:
        metrics["likelihood_batch_size"] = batch
    else:
        metrics.update(usage(before, after))
    for flag in (False, True):
        draws = results.sample_evidence(
            opt.evidence_draws,
            key=jax.random.PRNGKey(63),
            phantom_conditioning=flag,
            batch_size=8,
        )
        metrics["conditioned" if flag else "classic_mc"] = {
            "logz": float(draws.log_Z_mean),
            "uncertainty": float(draws.log_Z_uncert),
        }
    text = json.dumps(metrics, indent=2, allow_nan=False)
    (opt.output / "metrics.json").write_text(text + "\n")
    print(text)
    if not metrics["reached"]:
        raise RuntimeError("Run ended before the requested evidence uncertainty was reached.")


if __name__ == "__main__":
    main()
