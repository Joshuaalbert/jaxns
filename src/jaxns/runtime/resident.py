"""Device-resident continuation for one compatible set of worker tasks."""

import dataclasses
import time

import jax
import jax.numpy as jnp
import numpy as np

from jaxns.runtime.session import WorkerSession
from jaxns.sampling.continuation import select_lanes
from jaxns.sampling.protocol import ConstrainedSampleBatch, ConstrainedSampleRequest


class ResidentProgram:
    """Cache fixed-shape programs separately from one assignment's chain state."""

    def __init__(self, session: WorkerSession, size: int):
        sampler = session.sampler
        kernel = sampler._continuation()

        def likelihood(u):
            return session.model.log_likelihood(u, args=session.args, params=session.params)

        def start(request):
            return kernel.start(sampler, request, False, likelihood, size)

        def advance(request, old, incoming):
            # A refill must not evaluate seed Hessians on surviving chains.
            def refill():
                new = start(dataclasses.replace(request, valid=incoming))
                return select_lanes(incoming, new, old)

            state = jax.lax.cond(jnp.any(incoming), refill, lambda: old)

            def running(s):
                return ~jnp.any(s.done & request.valid)

            state = jax.lax.while_loop(
                running, lambda s: kernel.advance(sampler, request, s, likelihood, size), state,
            )
            return state, request.valid & state.done, kernel.results(sampler, request, state)

        self.start = jax.jit(start)
        self.advance = jax.jit(advance)
        self.compiled = None

    def step(
            self, request: ConstrainedSampleRequest, state, incoming: np.ndarray,
    ) -> tuple[object, np.ndarray, ConstrainedSampleBatch, float, float]:
        """Return when any active chain finishes. Keep survivor state on the device."""
        compile_s = 0.0
        if self.compiled is None:
            start = time.perf_counter()
            init = self.start.lower(request).compile()
            shape = jax.eval_shape(self.start, request)
            advance = self.advance.lower(request, shape, incoming).compile()
            compile_s = time.perf_counter() - start
            self.compiled = init, advance
        init, advance = self.compiled
        start = time.perf_counter()
        if state is None:
            state = init(request)
            incoming = np.zeros_like(incoming)
        state, done, batch = advance(request, state, incoming)
        done, batch = jax.device_get((done, batch))
        return state, done, batch, compile_s, time.perf_counter() - start


class Residents:
    """Bind unfinished task IDs to fixed device slots across transport messages."""

    def __init__(self, session_id: str, width: int):
        self.session_id = session_id
        self.ids: list[int | None] = [None] * width
        self.requests: list[ConstrainedSampleRequest | None] = [None] * width
        self.state = None

    def admit(
            self, task_ids: list[int], retained: int, new: list[ConstrainedSampleRequest],
    ) -> tuple[list[ConstrainedSampleRequest], np.ndarray, np.ndarray]:
        survivors = {i for i in self.ids if i is not None}
        if (survivors != set(task_ids[:retained]) or len(survivors) != retained
                or len(task_ids) != len(set(task_ids))):
            raise ValueError("Worker and coordinator disagree on resident tasks.")
        free = iter(i for i, task in enumerate(self.ids) if task is None)
        incoming = np.zeros(len(self.ids), dtype=bool)
        for task, request in zip(task_ids[retained:], new, strict=True):
            i = next(free)
            self.ids[i] = task
            self.requests[i] = request
            incoming[i] = True
        # Inactive slots need well-shaped inputs only. The mask excludes them
        # before the first likelihood call, even on a short initial group.
        first = next(r for r in self.requests if r is not None)
        rows = [r if r is not None else first for r in self.requests]
        valid = np.asarray([task is not None for task in self.ids])
        return rows, valid, incoming

    def release(self, done: np.ndarray) -> tuple[list[int], list[int]]:
        indices = np.flatnonzero(done).tolist()
        ids = [self.ids[i] for i in indices]
        for i in indices:
            self.ids[i] = None
            self.requests[i] = None
        return ids, indices
