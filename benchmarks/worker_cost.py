"""Measure a dedicated running stack with a stiff, computationally costly model."""

import argparse
import json
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import jax
import jax.numpy as jnp
import numpy as np
from tensorflow_probability.substrates.jax import distributions as tfpd

from cicd.tests.stiff_ridge import DIMENSION, ridge_log_likelihood
from jaxns.constrained_sampler import (
    AbstractSampler,
    ReflectionSampler,
    UniDimSliceSampler,
)
from jaxns.distributed_core import DistributedNestedSampler
from jaxns.model import Model
from jaxns.priors import Prior
from jaxns.runtime.client import SupervisorClient
from jaxns.runtime.session import WorkerSession
from jaxns.samples import SeedPoint
from jaxns.sampling.protocol import ConstrainedSampleRequest, LikelihoodRequest


def cheap_ridge():
    """The same stiff geometry, without spectral transforms."""
    x = Prior(tfpd.Uniform(jnp.zeros(DIMENSION), jnp.ones(DIMENSION)), name="x").realise()
    return ridge_log_likelihood(x)


def spectral_ridge():
    """A curved degeneracy with a branch-dependent synthetic spectrum."""
    x = Prior(tfpd.Uniform(jnp.zeros(DIMENSION), jnp.ones(DIMENSION)), name="x").realise()

    def spectrum(u):
        frequency = jnp.arange(8192, dtype=u.dtype) * 0.001
        signal = jax.lax.fori_loop(
            0, 8, lambda i, f: jnp.sin(f + u[2 + i]) + f, frequency,
        )
        return -jnp.mean(signal**2)

    return ridge_log_likelihood(x) + jax.lax.cond(
        x[16] < 0.8, spectrum, lambda u: -u[2] ** 2, x,
    )


def costs(client: SupervisorClient, before: dict) -> dict:
    """Snapshot differences over a dedicated pool, in seconds across all workers."""
    after = client.status()
    rows = {row["worker_id"]: row for row in before["workers"]}
    workers = after["workers"]
    if len(workers) != len(rows) or any(
        w["worker_id"] not in rows
        or w["lease_generation"] != rows[w["worker_id"]]["lease_generation"]
        for w in workers
    ):
        raise RuntimeError("The pool changed during the measurement.")

    def delta(field):
        return [w[field] - rows[w["worker_id"]][field] for w in workers]

    result = {"worker_s": delta("elapsed_s"), "compile_s": sum(delta("compile_s"))}
    # Older baselines expose worker and compile durations only.
    if "coordination_s" in before:
        result.update(
            coordination_s=after["coordination_s"] - before["coordination_s"],
            assignments=sum(delta("assignments")), execution_s=sum(delta("execution_s")),
            transport_and_wait_s=sum(delta("assignment_s")) - sum(result["worker_s"]),
        )
    if "partial_results" in workers[0]:
        result.update(
            partial_results=sum(delta("partial_results")),
            refilled_lanes=sum(delta("refilled_lanes")),
        )
    return result


def probes(client: SupervisorClient, model: Model, sampler: AbstractSampler) -> None:
    """Isolate one in-flight request, then saturate the pool with known work."""
    sid = uuid4().hex
    client.register(sid, WorkerSession(model, sampler, (), None))
    try:
        measure_requests(client, sid, model)
    finally:
        client.release(sid)


def measure_requests(client: SupervisorClient, sid: str, model: Model) -> None:
    """Warm the registered workers before sending identical, retry-stable probes."""
    workers = client.status()["workers"]
    if not workers or any(not w["ready"] or w["draining"] for w in workers):
        raise RuntimeError("Wait for every worker on a dedicated stack to be ready.")
    capacity = sum(w["batch_size"] for w in workers)
    deadline = time.monotonic() + 60
    while client.capacity(sid) != capacity:
        if time.monotonic() > deadline:
            raise RuntimeError("The full pool did not register this session.")
        time.sleep(0.05)
    point = jax.tree.map(lambda x: np.full_like(x, 0.5), model.sample_U(jax.random.PRNGKey(0)))
    value = float(model.log_likelihood(point))
    seed = jax.tree.map(lambda x: x[None], point)
    work = ConstrainedSampleRequest(
        keys=np.array([[0, 3]], np.uint32), valid=np.ones(1, bool), from_root=np.zeros(1, bool),
        log_L_constraints=np.array([value - 20.0]), seed_points=SeedPoint(seed, np.array([value])),
        seed_ids=np.zeros(1, np.int64),
    )
    task_id = 0

    def submit(n, sample):
        nonlocal task_id
        request = work if sample else LikelihoodRequest(seed)
        tasks = tuple((i, request) for i in range(task_id, task_id + n))
        task_id += n
        start = time.perf_counter()
        if sample:
            client.submit_many(sid, tasks)
        else:
            client.evaluate_many(sid, tasks)
        remaining = n
        while remaining:
            for i, result in client.receive_group(sid):
                client.acknowledge(sid, i)
                remaining -= 1
        elapsed = time.perf_counter() - start
        if not np.isfinite(result.log_likelihoods[0]):
            raise RuntimeError("Fixed probe returned a nonfinite likelihood.")
        return elapsed

    for sample in (False, True):
        # A newly registered node may still be loading the program. Start
        # timing only after repeated full-capacity submissions have warmed it.
        group = 32 if sample else 1024
        submit(max(2 * capacity, group), sample)
        for n, repeats in [(1, 10 if sample else 100), (group, 3)]:
            before = client.status()
            elapsed = [submit(n, sample) for _ in range(repeats)]
            print(json.dumps(dict(
                op="sample" if sample else "likelihood", n=n, repeats=repeats,
                wall_s=sum(elapsed), median_s=statistics.median(elapsed),
                **costs(client, before),
            )), flush=True)


def run(
        port: int, roots: int, samples: int, repeats: int, cheap: bool,
        reflection: bool, skip_probes: bool,
) -> None:
    model = Model(cheap_ridge if cheap else spectral_ridge)
    sampler = (
        ReflectionSampler(num_cycles=4, num_bounces=5, adapt_step_size=False)
        if reflection else UniDimSliceSampler(12, whiten=False)
    )
    with SupervisorClient.from_port(port) as client:
        if client.status()["sessions"]:
            raise RuntimeError("Use a dedicated stack so counter deltas refer to this benchmark.")
        if not skip_probes:
            probes(client, model, sampler)
        workers = len(client.status()["workers"])
        print(json.dumps({
            "workers": workers, "roots": roots, "samples": samples,
            "cheap": cheap, "reflection": reflection,
        }), flush=True)

        def job(index: int):
            runner = DistributedNestedSampler(
                model=model, coordinator_port=port, sampler=sampler,
                root_allocation_degree=roots, max_samples=samples, initial_capacity=samples,
            )
            key = jax.random.PRNGKey(41 + index)
            barrier.wait(timeout=120)
            start = time.perf_counter()
            cpu = time.thread_time()
            state = runner.run(key=key)
            cpu = time.thread_time() - cpu
            elapsed = time.perf_counter() - start
            result = state.to_result()
            return {
                "seconds": elapsed, "client_thread_s": cpu, "n": int(result.total_num_samples),
                "evaluations": int(result.total_num_likelihood_evaluations),
                "log_z": float(result.log_Z_mean),
            }

        for trial, jobs in enumerate([1] + [1, 2] * repeats):
            barrier = threading.Barrier(jobs)
            before = client.status()
            with ThreadPoolExecutor(max_workers=jobs) as pool:
                records = list(pool.map(job, range(jobs)))
            print(json.dumps(dict(
                jobs=records, warmup=trial == 0, **costs(client, before),
            )), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--roots", type=int, default=48)
    parser.add_argument("--samples", type=int, default=384)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cheap", action="store_true")
    parser.add_argument("--reflection", action="store_true")
    parser.add_argument("--skip-probes", action="store_true")
    run(**vars(parser.parse_args()))
