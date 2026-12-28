"""Scientific contracts at the asynchronous constrained-sampling boundary."""

import dataclasses
import pickle

import jax
import numpy as np
import pytest
from jax import numpy as jnp

from cicd.tests.core_fixtures import make_state
from cicd.tests.distributed_support import half_prior_model, make_toy_model
from jaxns.algorithm.allocation import AllocationPlan, VolumePath
from jaxns.algorithm.depth import (
    SEED_SOURCE_REFRESH_WINDOWS,
    CoreWorkBatch,
    _insert_seed_reservation,
    _new_thread_schedule,
    _seed_reservation_contains,
    _start_schedule_round,
)
from jaxns.algorithm.race_tree import build_block_state
from jaxns.constrained_sampler import (
    UniDimSliceSampler,
)
from jaxns.core import NestedSampler
from jaxns.depth_condition import DepthCondition
from jaxns.distributed_core import (
    DistributedNestedSampler,
    DistributedRunError,
    DistributedState,
    PendingTask,
    ReservationState,
    _accept_task,
    _change_reservations,
    _depth_status,
    _planning_state,
    _submit_pending,
)
from jaxns.model import Model
from jaxns.runtime.client import RuntimeUnavailableError
from jaxns.runtime.protocol import EVALUATE, SAMPLE, TASK, decode_header, encode_header
from jaxns.samples import PhantomSamples, SeedPoint
from jaxns.sampling.batching import (
    evaluate_request,
    sample_request,
)
from jaxns.sampling.protocol import (
    ConstrainedSampleBatch,
    ConstrainedSampleRequest,
    LikelihoodEvaluation,
    LikelihoodRequest,
)


def _local_checkpoint(
        runner: DistributedNestedSampler,
        key,
) -> DistributedState:
    """Build planning state without requiring the process-runtime boundary."""
    # These scheduler tests deliberately initialise a local fixture. The
    # production distributed runner evaluates its roots only on workers.
    config = runner._resolve_config(runner.model, (), None)
    state = NestedSampler(
        model=runner.model,
        root_allocation_degree=config.root_allocation_degree,
        max_samples=config.max_samples,
        initial_capacity=config.initial_capacity,
        unlimited_samples=runner.unlimited_samples,
        sampler=config.sampler,
        depth_condition=runner.depth_condition,
        allocation_target=runner.allocation_target,
        delta_K=config.delta_K,
    ).initialise(key)
    return DistributedState(
        state=state,
        reservations=ReservationState.empty(
            state.samples.log_likelihoods.shape[0]
        ),
        pending=(),
        next_task_id=0,
        session_id="unit-test",
        depth_active=False,
        goal_key=state.goal_key,
    )


@pytest.mark.requirement("REQ-016", "REQ-042", "REQ-147", "REQ-148", "REQ-213")
def test_distributed_resume_registers_the_checkpoint_model(monkeypatch):
    from jaxns.runtime.client import SupervisorClient

    runner = DistributedNestedSampler(
        model=make_toy_model(), coordinator_port=5555,
        root_allocation_degree=2, initial_capacity=4,
    )
    checkpoint = _local_checkpoint(runner, jax.random.PRNGKey(288))
    # Run settings may be reused, but resumption must evaluate the model in
    # the saved state, not a different likelihood now attached to the runner.
    runner.model = dataclasses.replace(runner.model, centre=0.75)
    registered = []

    class Client:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def register(self, session_id, session):
            registered.append(session)
            return (1,)

        def release(self, session_id):
            assert session_id == checkpoint.session_id

    monkeypatch.setattr(SupervisorClient, "from_port", lambda port: Client())
    completed = runner.resume_until_goal(checkpoint, goal_cond=lambda state: True)
    assert completed is checkpoint
    assert registered[0].model is checkpoint.state.model
    assert registered[0].args is checkpoint.state.args
    assert registered[0].params is checkpoint.state.params
    assert float(registered[0].model.log_likelihood(jnp.asarray(0.25))) == 0.0


@pytest.mark.requirement("REQ-026", "REQ-027", "REQ-148")
def test_local_distributed_handoff_preserves_state_and_keys(tmp_path):
    runner = NestedSampler(model=make_toy_model(), root_allocation_degree=3)
    state = runner.initialise(jax.random.PRNGKey(301))
    distributed = DistributedState.from_state(state)
    assert distributed.to_state() is state
    assert distributed.goal_key is state.goal_key
    assert distributed.session_id != DistributedState.from_state(state).session_id

    filename = str(tmp_path / "handoff.pkl")
    distributed.save(filename)
    restored = DistributedState.load(filename).to_state()
    for original, loaded in zip(
            jax.tree.leaves(state), jax.tree.leaves(restored), strict=True,
    ):
        np.testing.assert_array_equal(original, loaded)
    assert not distributed.pending
    assert int(distributed.reservations.num_reserved) == 0


@pytest.mark.requirement("REQ-027")
@pytest.mark.parametrize("change", [
    {"depth_reached": jnp.asarray(False)},
    {"needs_growth": jnp.asarray(True)},
    {"termination_reason": jnp.asarray(1)},
    {"random_key": None},
    {"goal_key": None},
])
def test_local_handoff_rejects_incomplete_continuation(change):
    state = NestedSampler(
        model=make_toy_model(), root_allocation_degree=3,
    ).initialise(jax.random.PRNGKey(301))
    with pytest.raises(ValueError, match="handoff requires"):
        DistributedState.from_state(dataclasses.replace(state, **change))


@pytest.mark.requirement("REQ-027", "REQ-058")
def test_distributed_to_state_rejects_unfinished_work():
    state = NestedSampler(
        model=make_toy_model(), root_allocation_degree=3,
    ).initialise(jax.random.PRNGKey(301))
    distributed = DistributedState.from_state(state)
    reservations = dataclasses.replace(
        distributed.reservations, num_reserved=jnp.asarray(1),
    )
    for unfinished in (
        dataclasses.replace(distributed, depth_active=True),
        dataclasses.replace(distributed, reservations=reservations),
    ):
        with pytest.raises(RuntimeError, match="pending|active"):
            unfinished.to_state()


@pytest.mark.requirement("REQ-004", "REQ-041", "REQ-223")
@pytest.mark.parametrize("zero_log_likelihood", [-jnp.inf, jnp.nan])
def test_distributed_initialisation_dispatches_every_likelihood(zero_log_likelihood):
    model = Model(half_prior_model)
    args = (zero_log_likelihood,)

    class Client:
        evaluations = 0

        def __init__(self):
            self.results = []

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            del exc_type, exc_value, traceback

        def register(self, session_id, session):
            del session_id, session
            return (2,)

        def evaluate_many(self, session_id, tasks):
            del session_id
            for task_id, request in tasks:
                Client.evaluations += 1
                self.results.append((
                    task_id,
                    evaluate_request(model, request, args=args),
                ))

        def receive_group(self, session_id, timeout_s):
            del session_id, timeout_s
            results = tuple(self.results)
            self.results.clear()
            return results

        def acknowledge(self, session_id, task_id):
            del session_id, task_id

        def release(self, session_id):
            del session_id

    runner = DistributedNestedSampler(
        model=model,
        coordinator_port=5555,
        root_allocation_degree=16,
        initial_capacity=32,
    )

    checkpoint = runner._initialise_connected(
        Client(),
        "initialisation-test",
        jax.random.PRNGKey(41),
        config=runner._resolve_config(model, args, None), args=args, params=None,
    )

    assert Client.evaluations == 16
    assert int(checkpoint.state.num_samples) == 16
    assert checkpoint.next_task_id == 16
    np.testing.assert_array_equal(
        checkpoint.state.samples.num_likelihood_evaluations[:16], 1,
    )
    likelihoods = np.asarray(checkpoint.state.samples.log_likelihoods[:16])
    assert np.any(np.isneginf(likelihoods))
    assert np.any(np.isfinite(likelihoods))
    # Match the unconditional draws exactly, including NaN-domain coordinates.
    init_key, _ = jax.random.split(jax.random.PRNGKey(41))
    expected_u = jax.vmap(lambda key: model.sample_U(key, args=args))(
        jax.random.split(init_key, 16),
    )
    for actual, expected in zip(
            jax.tree.leaves(checkpoint.state.samples.U_samples),
            jax.tree.leaves(expected_u),
    ):
        np.testing.assert_array_equal(actual[:16], expected)


@pytest.mark.requirement("REQ-032", "REQ-041", "REQ-048", "REQ-223")
def test_many_roots_fit_routing_headers_and_reassemble_replayed_groups():
    width = 3000
    start = 2**40
    points = np.arange(width) / width
    groups = []
    acknowledgements = []

    class Client:
        def evaluate_many(self, session_id, tasks):
            ids = [task_id for task_id, _ in tasks]
            tags = [EVALUATE] * len(ids)
            decode_header(encode_header(
                TASK, session_id=session_id, task_ids=ids, batch_groups=tags, operations=tags,
            ))
            groups.append([
                (task_id, LikelihoodEvaluation(-request.U_samples))
                for task_id, request in tasks
            ])

        def receive_group(self, session_id, timeout_s):
            # The last group arrives first and its first result is replayed.
            if not acknowledgements:
                assert sum(map(len, groups)) == width
                return [groups[-1][0]]
            return groups.pop()

        def acknowledge(self, session_id, task_id):
            acknowledgements.append(task_id)

    runner = DistributedNestedSampler(model=make_toy_model(), coordinator_port=5555)
    values, next_id = runner._evaluate_likelihoods(Client(), "roots", points, start)
    np.testing.assert_array_equal(values, -points)
    assert next_id == start + width
    assert len(acknowledgements) == width + 1
    assert not groups


@pytest.mark.requirement("REQ-032", "REQ-039", "REQ-048", "REQ-226")
def test_wide_pending_replay_preserves_ids_and_fits_routing_headers():
    submitted = []

    class Client:
        def submit_many(self, session_id, tasks):
            ids = [task_id for task_id, _ in tasks]
            decode_header(encode_header(
                TASK, session_id=session_id, task_ids=ids, batch_groups=["a" * 64] * len(ids),
                operations=[SAMPLE] * len(ids),
            ))
            submitted.extend(tasks)

    work = jax.tree.map(lambda x: x[:1], _work())
    request = ConstrainedSampleRequest(
        keys=jax.random.split(jax.random.PRNGKey(2), 1),
        valid=work.valid, from_root=jnp.zeros_like(work.valid),
        log_L_constraints=work.log_L_constraint,
        seed_points=SeedPoint(jnp.asarray([0.3]), jnp.asarray([1.0])),
    )
    task = PendingTask(0, jnp.asarray(0), jnp.asarray(2.0), work, request)
    pending = tuple(dataclasses.replace(task, task_id=2**61 + i) for i in range(2049))
    _submit_pending(Client(), "replay", pending)
    assert [i for i, _ in submitted] == [task.task_id for task in pending]
    assert all(value is request for _, value in submitted)


@pytest.mark.requirement("REQ-041", "REQ-049", "REQ-059", "REQ-163")
def test_distributed_completion_order_preserves_scientific_state():
    """Worker latency cannot choose a different committed race."""
    model = make_toy_model()
    sampler = UniDimSliceSampler(num_slices=2)
    runner = DistributedNestedSampler(
        model=model,
        coordinator_port=5555,
        root_allocation_degree=2,
        delta_K=2,
        max_samples=8,
        initial_capacity=8,
        sampler=sampler,
    )

    class ArrivalOrderClient:
        def __init__(self, reverse):
            self.reverse = reverse
            self.results = []
            self.submitted = []
            self.completion_order = []

        def capacity(self, session_id, timeout_s):
            del session_id, timeout_s
            return 8 if self.reverse else 1

        def submit_many(self, session_id, tasks):
            del session_id
            self.submitted.extend(tasks)
            self.results.extend(
                (task_id, sample_request(sampler, request, model=model))
                for task_id, request in tasks
            )

        def receive_group(self, session_id, timeout_s):
            del session_id, timeout_s
            # One topology returns scalar results. The other delivers
            # all available tasks in a single out-of-order packet.
            if self.reverse:
                group = tuple(reversed(self.results))
                self.results.clear()
                self.completion_order.extend(task for task, _ in group)
                return group
            result_idx = min(
                range(len(self.results)),
                key=lambda idx: self.results[idx][0],
            )
            result = self.results.pop(result_idx)
            self.completion_order.append(result[0])
            return (result,)

        def acknowledge(self, session_id, task_id):
            del session_id, task_id

    def goal(state):
        return int(state.goal_loop_iter) >= 1

    def run(reverse):
        client = ArrivalOrderClient(reverse)
        checkpoint = _local_checkpoint(runner, jax.random.PRNGKey(294))
        # Exercise k=1 so D_g^k=d_0+Delta K k exposes two simultaneous
        # root starts whose completion order can actually differ.
        checkpoint = dataclasses.replace(
            checkpoint,
            state=dataclasses.replace(
                checkpoint.state,
                allocation_loop_iter=jnp.asarray(1, dtype=jnp.int32),
            ),
        )
        completed = runner._run_connected(
            client,
            checkpoint,
            goal,
            DepthCondition(),
            checkpoint_manager=None,
            config=runner._resolve_config(runner.model, (), None),
        )
        return completed.state.trim(), client

    fifo_state, fifo_client = run(reverse=False)
    reversed_state, reversed_client = run(reverse=True)

    assert fifo_client.completion_order[:2] == [0, 1]
    assert reversed_client.completion_order[:2] == [1, 0]
    assert fifo_client.completion_order != reversed_client.completion_order

    # Both executions must have planned the same requests before their
    # completion latency can be treated as the only independent variable.
    assert [task_id for task_id, _ in fifo_client.submitted] == [
        task_id for task_id, _ in reversed_client.submitted
    ]
    for (_, fifo_request), (_, reversed_request) in zip(
        fifo_client.submitted,
        reversed_client.submitted,
        strict=True,
    ):
        assert jax.tree.structure(fifo_request) == jax.tree.structure(
            reversed_request
        )
        for fifo_leaf, reversed_leaf in zip(
            jax.tree.leaves(fifo_request),
            jax.tree.leaves(reversed_request),
            strict=True,
        ):
            np.testing.assert_array_equal(reversed_leaf, fifo_leaf)

    assert jax.tree.structure(fifo_state) == jax.tree.structure(
        reversed_state
    )
    for fifo_leaf, reversed_leaf in zip(
        jax.tree.leaves(fifo_state),
        jax.tree.leaves(reversed_state),
        strict=True,
    ):
        np.testing.assert_array_equal(reversed_leaf, fifo_leaf)


@pytest.mark.requirement("REQ-052", "REQ-225")
def test_worker_starvation_waits_until_results_or_capacity_recover():
    class ResultClient:
        def __init__(self):
            self.receive_calls = 0
            self.capacity_calls = 0

        def receive_group(self, session_id, timeout_s):
            del session_id, timeout_s
            self.receive_calls += 1
            if self.receive_calls == 1:
                raise RuntimeUnavailableError("no result yet")
            return ((7, "result"),)

        def capacity(self, session_id, timeout_s):
            del session_id, timeout_s
            self.capacity_calls += 1
            return 0

    class CapacityClient:
        def __init__(self):
            self.capacities = iter((0, 0, 2))

        def capacity(self, session_id, timeout_s):
            del session_id, timeout_s
            return next(self.capacities)

    runner = DistributedNestedSampler(
        model=make_toy_model(),
        coordinator_port=5555,
        root_allocation_degree=2,
        receive_timeout_s=0.01,
    )
    result_client = ResultClient()

    group = runner._receive_group_waiting_for_workers(
        result_client,
        "session",
    )

    assert group == ((7, "result"),)
    assert result_client.capacity_calls == 1
    runner._wait_for_worker_capacity(CapacityClient(), "session")


def _work() -> CoreWorkBatch:
    return CoreWorkBatch(
        valid=jnp.asarray([True, True, False]),
        parent_idx=jnp.asarray([0, -1, 0], dtype=jnp.int32),
        log_L_constraint=jnp.asarray([0.0, -jnp.inf, 0.0]),
        seed_idx=jnp.asarray([1, 0, 1], dtype=jnp.int32),
    )


def _batch() -> ConstrainedSampleBatch:
    return ConstrainedSampleBatch(
        U_samples=jnp.asarray([0.4, 0.6, 0.0]),
        log_likelihoods=jnp.asarray([0.5, 0.25, -jnp.inf]),
        num_likelihood_evaluations=jnp.asarray([3, 2, 0], dtype=jnp.int32),
        phantom_samples=PhantomSamples(
            U_samples=jnp.zeros((3, 0)),
            valid_mask=jnp.zeros((3,), dtype=bool),
            log_L=jnp.zeros((3, 0)),
        ),


    )


def _reservation_reference(capacity, parent_indices, valid, sign):
    parent_delta = np.zeros((capacity,), dtype=np.int64)
    root_delta = 0
    num_reserved = 0
    for parent, is_valid in zip(parent_indices, valid, strict=True):
        if not is_valid:
            continue
        num_reserved += sign
        if parent < 0:
            root_delta += sign
        else:
            parent_delta[parent] += sign
    return parent_delta, root_delta, num_reserved


@pytest.mark.requirement("REQ-044", "REQ-045", "REQ-070")
def test_reservations_match_linear_python_reference():
    work = CoreWorkBatch(
        valid=jnp.asarray([True, False, True, True, False]),
        parent_idx=jnp.asarray([2, 3, -1, 2, 0]),
        log_L_constraint=jnp.zeros((5,)),
        seed_idx=jnp.zeros((5,), dtype=jnp.int32),
    )
    reservations = ReservationState.empty(6)
    added = _change_reservations(reservations, work, 1)
    expected = _reservation_reference(
        6,
        np.asarray(work.parent_idx),
        np.asarray(work.valid),
        1,
    )
    np.testing.assert_array_equal(np.asarray(added.parent_delta), expected[0])
    assert int(added.root_delta) == expected[1]
    assert int(added.num_reserved) == expected[2]

    removed = _change_reservations(added, work, -1)
    np.testing.assert_array_equal(
        np.asarray(removed.parent_delta),
        np.zeros((6,), dtype=np.int64),
    )
    assert int(removed.root_delta) == 0
    assert int(removed.num_reserved) == 0


@pytest.mark.requirement("REQ-044", "REQ-045", "REQ-227")
def test_reservations_are_planning_data_until_once_only_acceptance():
    model = make_toy_model()
    state = NestedSampler(
        model=model,
        root_allocation_degree=2,
        max_samples=6,
        initial_capacity=6,
    ).initialise(jax.random.PRNGKey(1))
    batch = dataclasses.replace(
        _batch(),
        log_likelihoods=jnp.asarray([
            state.samples.log_likelihoods[0] + 1.0,
            state.samples.log_likelihoods[1] + 1.0,
            -jnp.inf,
        ]),
    )
    reservations = ReservationState.empty(6)
    reserved = _change_reservations(reservations, _work(), 1)

    # Pending work changes the planning lineage count, while the committed
    # state remains a valid two-sample race tree until a result exists.
    assert int(state.root_out_degree) == 2
    assert int(state.samples.out_degree[0]) == 0
    assert int(reserved.root_delta) == 1
    assert int(reserved.parent_delta[0]) == 1
    assert int(reserved.num_reserved) == 2
    provisional = _planning_state(state, reserved)
    assert int(provisional.root_out_degree) == 3
    assert int(provisional.samples.out_degree[0]) == 1

    accepted = _accept_task(
        state,
        reserved,
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(2.0),
        _work(),
        batch,
    )
    assert bool(accepted.accepted)
    assert int(accepted.state.num_samples) == 4
    assert int(accepted.state.root_out_degree) == 3
    assert int(accepted.state.samples.out_degree[0]) == 1
    assert int(accepted.reservations.num_reserved) == 0
    np.testing.assert_array_equal(
        np.asarray(accepted.reservations.parent_delta),
        np.zeros((6,), dtype=np.int32),
    )


@pytest.mark.requirement("REQ-036", "REQ-046")
def test_distributed_continuation_returns_to_heap_not_dispatch_window():
    state = NestedSampler(
        model=make_toy_model(),
        root_allocation_degree=2,
        max_samples=6,
        initial_capacity=6,
    ).initialise(jax.random.PRNGKey(33))
    state = _start_schedule_round(
        state,
        DepthCondition(),
        replacement_width=2,
        allocation_target="uniform",
        root_degree=2,
        delta_K=1,
    )
    work = CoreWorkBatch(
        valid=jnp.asarray([True]),
        parent_idx=jnp.asarray([0], dtype=jnp.int32),
        log_L_constraint=state.samples.log_likelihoods[0:1],
        seed_idx=jnp.asarray([1], dtype=jnp.int32),
    )
    accepted_log_L = state.samples.log_likelihoods[0] + 1.0
    batch = ConstrainedSampleBatch(
        U_samples=state.samples.U_samples[0:1],
        log_likelihoods=jnp.reshape(accepted_log_L, (1,)),
        num_likelihood_evaluations=jnp.asarray(
            [3],
            dtype=state.samples.num_likelihood_evaluations.dtype,
        ),
        phantom_samples=PhantomSamples(
            U_samples=jnp.zeros((1, 0)),
            valid_mask=jnp.zeros((1,), dtype=bool),
            log_L=jnp.zeros((1, 0)),
        ),


    )
    accepted = _accept_task(
        state,
        _change_reservations(ReservationState.empty(6), work, 1),
        jnp.asarray(7, dtype=jnp.int32),
        accepted_log_L + 1.0,
        work,
        batch,
    )

    assert bool(accepted.accepted)
    schedule = accepted.state.scheduler_data
    assert int(schedule.continuation_count) == 1
    assert int(schedule.continuation_parent_idx[0]) == 2
    assert int(schedule.continuation_thread_id[0]) == 7
    assert not bool(jnp.any(schedule.valid))


@pytest.mark.requirement("REQ-004", "REQ-044", "REQ-048", "REQ-058", "REQ-091", "REQ-226")
def test_distributed_checkpoint_preserves_unreturned_task_and_keys():
    state = make_state(
        root_out_degree=2,
        log_likelihoods=(0.0, 1.0),
        out_degree=(0, 0),
        max_samples=6,
    )
    work = _work()
    request = ConstrainedSampleRequest(
        keys=jax.random.split(jax.random.PRNGKey(2), 3),
        valid=work.valid,
        from_root=jnp.zeros_like(work.valid),
        log_L_constraints=work.log_L_constraint,
        seed_points=SeedPoint(
            U0=jnp.asarray([0.3, 0.7, 0.3]),
            log_L0=jnp.asarray([0.0, 1.0, 0.0]),
        ),
    )
    reservations = _change_reservations(
        ReservationState.empty(6),
        work,
        1,
    )
    checkpoint = DistributedState(
        state=state,
        reservations=reservations,
        pending=(PendingTask(
            task_id=7,
            thread_id=jnp.asarray(3, dtype=jnp.int32),
            terminal_log_L=jnp.asarray(2.0),
            work=work,
            request=request,
        ),),
        next_task_id=8,
        session_id="session",
        depth_active=True,
        goal_key=jax.random.PRNGKey(3),
    )
    restored = pickle.loads(pickle.dumps(checkpoint))

    assert restored.pending[0].task_id == 7
    assert restored.next_task_id == 8
    np.testing.assert_array_equal(
        np.asarray(restored.pending[0].request.keys),
        np.asarray(request.keys),
    )
    assert int(restored.state.num_samples) == 2
    assert int(restored.reservations.num_reserved) == 2
    try:
        restored.to_result()
    except RuntimeError as exc:
        assert "pending" in str(exc)
    else:  # pragma: no cover - defensive assertion form
        raise AssertionError("Pending work was exposed as a complete result.")


@pytest.mark.requirement("REQ-047", "REQ-081", "REQ-091")
def test_growth_preserves_pending_payload_and_logical_depth():
    model = make_toy_model()
    runner = DistributedNestedSampler(
        model=model,
        coordinator_port=5555,
        root_allocation_degree=2,
        delta_K=1,
        unlimited_samples=True,
        initial_capacity=2,
    )
    state = _local_checkpoint(runner, jax.random.PRNGKey(8)).state
    work = CoreWorkBatch(
        valid=jnp.asarray([True]),
        parent_idx=jnp.asarray([0], dtype=jnp.int32),
        log_L_constraint=state.samples.log_likelihoods[:1],
        seed_idx=jnp.asarray([1], dtype=jnp.int32),
    )
    request = ConstrainedSampleRequest(
        keys=jax.random.split(jax.random.PRNGKey(9), 1),
        valid=work.valid,
        from_root=jnp.zeros_like(work.valid),
        log_L_constraints=work.log_L_constraint,
        seed_points=SeedPoint(
            U0=state.samples.U_samples[1:2],
            log_L0=state.samples.log_likelihoods[1:2],
        ),
    )
    checkpoint = DistributedState(
        state=state,
        reservations=_change_reservations(
            ReservationState.empty(2),
            work,
            1,
        ),
        pending=(PendingTask(
            task_id=0,
            thread_id=jnp.asarray(0, dtype=jnp.int32),
            terminal_log_L=jnp.asarray(2.0),
            work=work,
            request=request,
        ),),
        next_task_id=1,
        session_id="session",
        depth_active=True,
        goal_key=state.goal_key,
    )
    grown = runner._grow(checkpoint, config=runner._resolve_config(runner.model, (), None))

    assert grown.state.samples.log_likelihoods.shape[0] == 4
    assert grown.reservations.parent_delta.shape == (4,)
    assert grown.depth_active
    np.testing.assert_array_equal(
        np.asarray(grown.pending[0].request.keys),
        np.asarray(request.keys),
    )


@pytest.mark.requirement("REQ-058", "REQ-091", "REQ-226")
def test_submit_failure_exposes_newest_resumable_checkpoint():
    class Client:
        def submit_many(self, session_id, tasks):
            del session_id, tasks
            raise RuntimeError("transport unavailable")

    model = make_toy_model()
    runner = DistributedNestedSampler(
        model=model,
        coordinator_port=5555,
        root_allocation_degree=2,
        delta_K=2,
        max_samples=8,
        initial_capacity=8,
    )
    checkpoint = _local_checkpoint(runner, jax.random.PRNGKey(11))
    try:
        runner._dispatch_threads(
            Client(),
            checkpoint,
            DepthCondition(),
            lane_capacity=1,
            config=runner._resolve_config(runner.model, (), None),
        )
    except DistributedRunError as exc:
        failed = exc.checkpoint
    else:  # pragma: no cover - defensive assertion form
        raise AssertionError("Transport failure did not expose a checkpoint.")

    assert len(failed.pending) == 1
    assert failed.pending[0].task_id == 0
    assert failed.next_task_id == 1
    assert int(failed.reservations.num_reserved) == 1
    assert int(failed.state.num_samples) == 2

    class UnavailableClient:
        def capacity(self, session_id, timeout_s):
            del session_id, timeout_s
            raise RuntimeError("coordinator unavailable")

    try:
        runner._dispatch_threads(
            UnavailableClient(),
            checkpoint,
            DepthCondition(),
            config=runner._resolve_config(runner.model, (), None),
        )
    except DistributedRunError as exc:
        unavailable = exc.checkpoint
    else:  # pragma: no cover - defensive assertion form
        raise AssertionError("Capacity failure did not expose a checkpoint.")

    assert unavailable.next_task_id == checkpoint.next_task_id
    assert unavailable.pending == checkpoint.pending
    assert int(unavailable.state.num_samples) == int(checkpoint.state.num_samples)


@pytest.mark.requirement("REQ-037", "REQ-047", "REQ-220")
def test_worker_slots_are_not_refilled_after_sample_budget_terminates():
    class Client:
        def __init__(self):
            self.submitted = 0

        def submit(self, session_id, task_id, request):
            del session_id, task_id, request
            self.submitted += 1

    model = make_toy_model()
    runner = DistributedNestedSampler(
        model=model,
        coordinator_port=5555,
        root_allocation_degree=2,
        delta_K=1,
        max_samples=2,
        initial_capacity=2,
    )
    checkpoint = _local_checkpoint(runner, jax.random.PRNGKey(12))
    client = Client()

    returned = runner._dispatch_threads(
        client,
        checkpoint,
        DepthCondition(),
        lane_capacity=2,
        config=runner._resolve_config(runner.model, (), None),
    )

    assert client.submitted == 0
    assert not returned.pending
    assert int(returned.reservations.num_reserved) == 0


@pytest.mark.requirement("REQ-026", "REQ-036", "REQ-044", "REQ-046", "REQ-163")
def test_distributed_dispatch_queues_scalar_threads_without_shell_barrier():
    class Client:
        def __init__(self):
            self.requests = []

        def submit_many(self, session_id, tasks):
            del session_id
            self.requests.extend(request for _, request in tasks)

    model = make_toy_model()
    runner = DistributedNestedSampler(
        model=model,
        coordinator_port=5555,
        root_allocation_degree=4,
        delta_K=1,
        max_samples=16,
        initial_capacity=12,
    )
    checkpoint = _local_checkpoint(runner, jax.random.PRNGKey(31))
    client = Client()

    queued = runner._dispatch_threads(
        client,
        checkpoint,
        DepthCondition(),
        lane_capacity=8,
        config=runner._resolve_config(runner.model, (), None),
    )

    assert len(client.requests) > 1
    assert len(client.requests) == len(queued.pending)
    assert queued.state.scheduler_data.valid.shape[0] == 8
    assert len(queued.pending) <= queued.state.scheduler_data.valid.shape[0]
    assert all(
        request.log_L_constraints.shape == (1,)
        for request in client.requests
    )


@pytest.mark.requirement("REQ-036", "REQ-037", "REQ-148")
def test_small_reservation_window_does_not_expand_to_allocation_gap():
    """A large compressed allocation gap must not manufacture seed lanes."""
    class Client:
        def submit_many(self, session_id, tasks):
            del session_id, tasks

    runner = DistributedNestedSampler(
        model=make_toy_model(),
        coordinator_port=5555,
        root_allocation_degree=2,
        delta_K=128,
        max_samples=32,
        initial_capacity=2,
    )
    checkpoint = _local_checkpoint(runner, jax.random.PRNGKey(32))

    queued = runner._dispatch_threads(
        Client(),
        checkpoint,
        DepthCondition(),
        lane_capacity=1,
        config=runner._resolve_config(runner.model, (), None),
    )

    assert queued.state.scheduler_data.valid.shape[0] == 1


@pytest.mark.requirement("REQ-097")
def test_distributed_seed_refresh_waits_for_no_pending_tasks():
    state = make_state(
        root_out_degree=2,
        log_likelihoods=(1.0, 2.0),
        log_L_constraints=(-np.inf, -np.inf),
        out_degree=(0, 0),
        max_samples=100,
    )
    state = _start_schedule_round(
        state,
        DepthCondition(),
        replacement_width=2,
        allocation_target="uniform",
        root_degree=2,
        delta_K=1,
    )
    schedule = state.scheduler_data
    assert schedule is not None
    refresh_rows = (
        schedule.seed_reservoir_idx.shape[0]
        * SEED_SOURCE_REFRESH_WINDOWS
    )
    state = dataclasses.replace(
        state,
        num_samples=state.num_samples + refresh_rows,
    )

    drained = _depth_status(
        state,
        ReservationState.empty(100),
        max_samples=None,
    )
    pending = _depth_status(
        state,
        dataclasses.replace(
            ReservationState.empty(100),
            num_reserved=jnp.asarray(1, dtype=jnp.int32),
        ),
        max_samples=None,
    )

    assert bool(drained.source_refresh_due)
    assert not bool(drained.schedule_drained)
    assert not bool(drained.has_work)
    assert not bool(pending.source_refresh_due)
    assert not bool(pending.schedule_drained)


@pytest.mark.requirement("REQ-047", "REQ-098")
def test_distributed_start_seed_storage_grows_without_losing_reservations():
    """The asynchronous boundary doubles exact same-contour coordination."""
    state = make_state(
        root_out_degree=2,
        log_likelihoods=(1.0, 2.0),
        log_L_constraints=(-np.inf, -np.inf),
        out_degree=(0, 0),
        max_samples=100,
    )
    state = _start_schedule_round(
        state,
        DepthCondition(),
        replacement_width=2,
        allocation_target="uniform",
        root_degree=2,
        delta_K=1,
    )
    schedule = state.scheduler_data
    assert schedule is not None
    seed_indices = tuple(range(7))
    for reservation_count, seed_idx in enumerate(seed_indices, start=1):
        reservation_idx, reservation_group = _insert_seed_reservation(
            jnp.asarray(seed_idx, dtype=jnp.int32),
            schedule.current_start_group,
            schedule.start_seed_reservation_idx,
            schedule.start_seed_reservation_group,
        )
        schedule = dataclasses.replace(
            schedule,
            start_seed_reservation_idx=reservation_idx,
            start_seed_reservation_group=reservation_group,
            num_start_seeds=jnp.asarray(
                reservation_count,
                dtype=jnp.int32,
            ),
            num_published_start_seeds=jnp.asarray(
                min(reservation_count, 2),
                dtype=jnp.int32,
            ),
        )
    state = dataclasses.replace(state, scheduler_data=schedule)
    distributed = DistributedState(
        state=state,
        reservations=ReservationState.empty(100),
        pending=(),
        next_task_id=0,
        session_id="unit-test",
        depth_active=True,
        goal_key=state.goal_key,
    )
    status = _depth_status(
        state,
        distributed.reservations,
        max_samples=None,
    )
    assert bool(status.needs_seed_growth)

    runner = DistributedNestedSampler(
        model=make_toy_model(),
        coordinator_port=5555,
        root_allocation_degree=2,
        max_samples=100,
    )
    grown = runner._grow_seed_storage(distributed)
    grown_schedule = grown.state.scheduler_data
    assert (
        grown_schedule.start_seed_reservation_idx.shape[0]
        == 2 * schedule.start_seed_reservation_idx.shape[0]
    )
    for seed_idx in seed_indices:
        assert bool(_seed_reservation_contains(
            grown_schedule.start_seed_reservation_idx,
            grown_schedule.start_seed_reservation_group,
            grown_schedule.current_start_group,
            jnp.asarray(seed_idx, dtype=jnp.int32),
        ))


@pytest.mark.requirement("REQ-066")
def test_distributed_dispatch_starts_evidence_utility_schedule():
    """Distributed dispatch must preserve the local utility target exactly."""
    class Client:
        def __init__(self):
            self.tasks = []

        def submit_many(self, session_id, tasks):
            del session_id
            self.tasks.extend(tasks)

    runner = DistributedNestedSampler(
        model=make_toy_model(),
        coordinator_port=5555,
        root_allocation_degree=4,
        allocation_target="evidence_improving",
        delta_K=3,
        max_samples=16,
        initial_capacity=12,
    )
    checkpoint = _local_checkpoint(runner, jax.random.PRNGKey(33))
    expected_state = _start_schedule_round(
        checkpoint.state,
        DepthCondition(),
        replacement_width=2,
        allocation_target="evidence_improving",
        root_degree=4,
        delta_K=3,
    )
    expected_schedule = expected_state.scheduler_data
    assert expected_schedule is not None
    client = Client()

    queued = runner._dispatch_threads(
        client,
        checkpoint,
        DepthCondition(),
        lane_capacity=2,
        config=runner._resolve_config(runner.model, (), None),
    )

    assert client.tasks
    assert len(queued.pending) == len(client.tasks)
    np.testing.assert_array_equal(
        np.asarray(queued.state.scheduler_data.target_K),
        np.asarray(expected_schedule.target_K),
    )


@pytest.mark.requirement("REQ-045", "REQ-098", "REQ-210")
def test_distributed_refill_reserves_pending_same_contour_seed():
    class Client:
        def submit_many(self, session_id, tasks):
            del session_id, tasks

    runner = DistributedNestedSampler(
        model=make_toy_model(),
        coordinator_port=5555,
        root_allocation_degree=2,
        delta_K=1,
        max_samples=8,
        initial_capacity=8,
    )
    state = make_state(
        root_out_degree=3,
        log_likelihoods=(0.0, 1.0, 2.0),
        log_L_constraints=(-np.inf,) * 3,
        out_degree=(0,) * 3,
        max_samples=8,
    )
    state = dataclasses.replace(
        state,
        allocation_loop_iter=jnp.asarray(1, dtype=jnp.int32),
        random_key=jax.random.PRNGKey(290),
        goal_key=jax.random.PRNGKey(291),
    )
    state = _start_schedule_round(
        state,
        DepthCondition(),
        replacement_width=2,
        allocation_target="uniform",
        root_degree=2,
        delta_K=1,
    )
    schedule = state.scheduler_data
    assert schedule is not None
    # Isolate refill behavior with two threads at a real contour. The
    # compressed queue is exhausted so only these equal-contour heads can be
    # dispatched across the two separate calls below.
    schedule = dataclasses.replace(
        schedule,
        parent_idx=jnp.zeros_like(schedule.parent_idx),
        thread_id=jnp.arange(2, dtype=schedule.thread_id.dtype),
        log_L_constraint=jnp.asarray([0.0, 0.0]),
        terminal_log_L=jnp.asarray([1.0, 1.0]),
        valid=jnp.asarray([True, True]),
        next_run=schedule.num_runs,
        remaining_in_run=jnp.asarray(
            0,
            dtype=schedule.remaining_in_run.dtype,
        ),
        next_thread_id=jnp.asarray(2, dtype=schedule.next_thread_id.dtype),
        active=jnp.asarray(True),
    )
    state = dataclasses.replace(state, scheduler_data=schedule)
    checkpoint = DistributedState(
        state=state,
        reservations=ReservationState.empty(8),
        pending=(),
        next_task_id=0,
        session_id="unit-test",
        depth_active=True,
        goal_key=state.goal_key,
    )

    first = runner._dispatch_threads(
        Client(),
        checkpoint,
        DepthCondition(),
        lane_capacity=1,
        config=runner._resolve_config(runner.model, (), None),
    )
    refilled = runner._dispatch_threads(
        Client(),
        first,
        DepthCondition(),
        lane_capacity=2,
        config=runner._resolve_config(runner.model, (), None),
    )

    assert len(refilled.pending) == 2
    first_work, second_work = (
        pending.work for pending in refilled.pending
    )
    assert float(first_work.log_L_constraint[0]) == float(
        second_work.log_L_constraint[0]
    )
    assert int(first_work.seed_idx[0]) != int(second_work.seed_idx[0])


@pytest.mark.requirement("REQ-046", "REQ-098", "REQ-210")
def test_distributed_refills_reserve_starts_beyond_worker_capacity():
    """Worker width two must spread six real-contour starts without replacement."""
    class Client:
        def submit_many(self, session_id, tasks):
            del session_id, tasks

    runner = DistributedNestedSampler(
        model=make_toy_model(),
        coordinator_port=5555,
        root_allocation_degree=7,
        delta_K=3,
        max_samples=12,
        initial_capacity=12,
    )
    state = make_state(
        root_out_degree=7,
        log_likelihoods=(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0),
        log_L_constraints=(-np.inf,) * 7,
        out_degree=(0,) * 7,
        max_samples=12,
    )
    # Six starts above the first real contour have six eligible seeds.
    # Width two requires three refills of the same stationary population.
    blocks = build_block_state(
        state.samples, state.root_out_degree, state.num_samples,
    )
    gap = jnp.zeros_like(blocks.incoming_K).at[1].set(6)
    plan = AllocationPlan(
        target_K=blocks.incoming_K + gap,
        current_K=blocks.incoming_K,
        unit_peak_utility=blocks.valid.astype(jnp.float64),
        log_L_blocks=blocks.log_L_blocks,
        valid=blocks.valid,
        volume_path=VolumePath(
            X_prev=jnp.ones(gap.shape),
            X=jnp.ones(gap.shape),
            shell_mass=jnp.zeros(gap.shape),
        ),
    )
    schedule = _new_thread_schedule(
        state, blocks, plan, blocks.valid,
        replacement_width=2,
        tail_K=jnp.asarray(0, dtype=jnp.int32),
    )
    state = dataclasses.replace(state, scheduler_data=schedule)
    checkpoint = DistributedState(
        state=state,
        reservations=ReservationState.empty(12),
        pending=(),
        next_task_id=0,
        session_id="unit-test",
        depth_active=True,
        goal_key=state.goal_key,
    )

    selected = []
    for _ in range(3):
        checkpoint = runner._dispatch_threads(
            Client(),
            checkpoint,
            DepthCondition(),
            lane_capacity=2,
            config=runner._resolve_config(runner.model, (), None),
        )
        selected.extend(
            int(task.work.seed_idx[0]) for task in checkpoint.pending
        )
        # This test isolates successive dispatch refills. Completed tasks are
        # intentionally omitted because only their persistent start-seed
        # reservation is under test here.
        checkpoint = dataclasses.replace(
            checkpoint,
            reservations=ReservationState.empty(12),
            pending=(),
        )

    assert set(selected) == set(range(1, 7))


@pytest.mark.requirement(
    "REQ-033", "REQ-040", "REQ-042", "REQ-064", "REQ-106", "REQ-161", "REQ-163",
)
def test_worker_request_uses_scalar_and_vmap_paths_above_strict_contour():
    model = make_toy_model()
    sampler = UniDimSliceSampler(num_slices=2)
    seed_u = jnp.asarray([0.2, 0.8])
    seed_log_likelihood = jax.vmap(model.log_likelihood)(seed_u)

    def run(width):
        request = ConstrainedSampleRequest(
            keys=jax.random.split(jax.random.PRNGKey(10), width),
            valid=jnp.ones((width,), dtype=bool),
            from_root=jnp.zeros((width,), dtype=bool),
            log_L_constraints=jnp.full((width,), -1.0),
            seed_points=SeedPoint(
                U0=seed_u[:width],
                log_L0=seed_log_likelihood[:width],
            ),
        )
        return jax.jit(
            lambda value: sample_request(sampler, value, model=model)
        )(request)

    scalar = run(1)
    vmapped = run(2)
    assert scalar.log_likelihoods.shape == (1,)
    assert vmapped.log_likelihoods.shape == (2,)
    assert np.all(np.asarray(scalar.log_likelihoods) > -1.0)
    assert np.all(np.asarray(vmapped.log_likelihoods) > -1.0)


@pytest.mark.requirement("REQ-033", "REQ-040", "REQ-041", "REQ-165")
def test_scalar_worker_selects_only_one_model_branch_per_evaluation():
    observed = []

    class BranchModel:
        def sample_U(self, key, args=(), params=None):
            return jax.random.uniform(key)

        def log_likelihood(self, u, args=(), params=None):
            def left(x):
                jax.debug.callback(lambda _: observed.append("left"), x)
                return x

            def right(x):
                jax.debug.callback(lambda _: observed.append("right"), x)
                return 1.0 - x

            return jax.lax.cond(u < 0.5, left, right, u)

    model = BranchModel()
    root = jax.jit(lambda u: evaluate_request(
        model, LikelihoodRequest(u), valid=jnp.array([True, False, False]),
        likelihood_batch_size=1,
    ))(jnp.array([0.1, 0.75, 0.8]))
    jax.block_until_ready(root)
    jax.effects_barrier()
    assert observed == ["left"]
    observed.clear()
    request = ConstrainedSampleRequest(
        keys=jax.random.split(jax.random.PRNGKey(329), 1),
        valid=jnp.array([True]), from_root=jnp.array([False]),
        log_L_constraints=jnp.array([0.45]),
        seed_points=SeedPoint(U0=jnp.array([0.5]), log_L0=jnp.array([0.5])),
    )
    result = jax.jit(lambda r: sample_request(UniDimSliceSampler(3), r, model=model))(request)
    jax.block_until_ready(result)
    jax.effects_barrier()
    assert len(observed) == int(result.num_likelihood_evaluations[0])
