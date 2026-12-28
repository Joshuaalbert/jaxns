"""Time identical groups of quasar replacements on an idle distributed pool."""

import argparse
import json
import time
from uuid import uuid4

import jax
import numpy as np
from scipy.special import ndtr

from jaxns.constrained_sampler import UniDimSliceSampler
from jaxns.model import Model
from jaxns.runtime.client import SupervisorClient
from jaxns.runtime.session import WorkerSession
from jaxns.samples import SeedPoint
from jaxns.sampling.protocol import ConstrainedSampleRequest
from showcase.quasar.model import (
    LAG_LIMIT,
    SCALES,
    TRUE_LAG,
    TRUE_TREND,
    observations,
    prior_model,
)

GROUP = 40


def prepare(visits: int) -> tuple[WorkerSession, list[ConstrainedSampleRequest]]:
    """Use one fixed contour and independent keys so all layouts get the same work."""
    args = observations(visits)
    model = Model(prior_model)
    # There is no live population from which to estimate a whitening matrix.
    sampler = UniDimSliceSampler(num_slices=20, whiten=False)
    leaves, tree = jax.tree.flatten(model.sample_U(jax.random.PRNGKey(1), args=args))
    if [x.shape for x in leaves] != [(), (3,)]:
        raise ValueError("The quasar prior has changed. Recheck the seed transform.")
    point = jax.tree.unflatten(
        tree,
        [
            np.asarray(0.5 + TRUE_LAG / (2 * LAG_LIMIT), leaves[0].dtype),
            ndtr(TRUE_TREND / SCALES).astype(leaves[1].dtype),
        ],
    )
    log_l = float(model.log_likelihood(point, args=args))
    seed = SeedPoint(jax.tree.map(lambda x: x[None], point), np.asarray([log_l]))
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(222), 4 * GROUP))
    requests = [
        ConstrainedSampleRequest(
            keys=key[None],
            valid=np.ones(1, bool),
            from_root=np.zeros(1, bool),
            log_L_constraints=np.array([log_l - 8.0]),
            seed_points=seed,
            seed_ids=np.zeros(1, np.int64),
        )
        for key in keys
    ]
    return WorkerSession(model, sampler, args, None), requests


def measure(client: SupervisorClient, visits: int) -> dict:
    """Include submission, transport and acknowledgments. Check results outside the timer."""
    session, work = prepare(visits)
    session_id = uuid4().hex
    status = client.status()
    pool = status["workers"]
    if status["sessions"] or not pool or not all(w["ready"] for w in pool):
        raise RuntimeError("Use an idle, dedicated pool with all workers ready.")
    capacity = sum(w["batch_size"] for w in pool)
    client.register(session_id, session)
    times, counts = [], []
    try:
        deadline = time.monotonic() + 60
        while client.capacity(session_id) != capacity:
            if time.monotonic() > deadline:
                raise TimeoutError("Some workers failed to register.")
            time.sleep(0.05)

        for first in range(0, len(work), GROUP):
            tasks = tuple(enumerate(work[first : first + GROUP], first))
            results = {}
            before = time.perf_counter()
            client.submit_many(session_id, tasks)
            while len(results) < GROUP:
                for index, result in client.receive_group(session_id):
                    if index in results or not first <= index < first + GROUP:
                        raise RuntimeError("Duplicate or unexpected result.")
                    results[index] = result
                    client.acknowledge(session_id, index)
            elapsed = time.perf_counter() - before
            for index, request in tasks:
                value = float(results[index].log_likelihoods[0])
                if not np.isfinite(value) or value <= request.log_L_constraints[0]:
                    raise ValueError("Replacement outside the requested contour.")
            if first == 0:
                warmup = elapsed
                baseline = client.status()
                continue
            times.append(elapsed)
            counts.extend(int(results[i].num_likelihood_evaluations[0]) for i, _ in tasks)
        final = client.status()
    except BaseException:
        client.release(session_id, cancel=True)
        raise
    else:
        client.release(session_id)

    # Reject a changed worker pool. Keep the identifiers in memory only.
    old = {w["worker_id"]: w for w in baseline["workers"]}
    new = {w["worker_id"]: w for w in final["workers"]}
    if old.keys() != new.keys() or any(
        old[k]["lease_generation"] != new[k]["lease_generation"] or not new[k]["ready"]
        for k in old
    ):
        raise RuntimeError("Pool changed during measurement.")
    return {
        "visits": visits,
        "workers": [
            {k: w[k] for k in ("platform", "batch_size", "likelihood_batch_size")} for w in pool
        ],
        "warmup_s": warmup,
        "groups_s": times,
        "wall_s": sum(times),
        "compile_s": sum(new[k]["compile_s"] - old[k]["compile_s"] for k in old),
        "coordinator_s": final["coordination_s"] - baseline["coordination_s"],
        "calls_per_draw": counts,
        "calls": sum(counts),
        "calls_per_second": sum(counts) / sum(times),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--visits", type=int, default=256)
    opts = parser.parse_args()
    if not jax.config.x64_enabled:
        parser.error("Set JAX_ENABLE_X64=1.")
    with SupervisorClient.from_port(opts.port) as client:
        print(json.dumps(measure(client, opts.visits), allow_nan=False))


if __name__ == "__main__":
    main()
