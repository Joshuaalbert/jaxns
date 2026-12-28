"""Local-process lifecycle and real constrained-sampling integration."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jax
import numpy as np
import pytest
from jax import numpy as jnp

from cicd.tests.distributed_support import (
    half_prior_model,
    make_periodic_model,
    make_toy_model,
)
from jaxns.checkpoint import CheckpointManager
from jaxns.cli import _stop_started_process
from jaxns.constrained_sampler import (
    UniDimSliceSampler,
)
from jaxns.core import NestedSampler
from jaxns.depth_condition import DepthCondition
from jaxns.distributed_core import (
    DistributedNestedSampler,
    DistributedState,
)
from jaxns.model import Model
from jaxns.runtime.client import SupervisorClient
from jaxns.runtime.config import (
    WorkerConfig,
    load_runtime_config,
    worker_name,
)
from jaxns.runtime.coordinator import (
    SessionRecord,
    Supervisor,
    TaskRecord,
    WorkerRecord,
)
from jaxns.runtime.node import NodeSupervisor, NodeWorker
from jaxns.runtime.protocol import (
    ACK,
    CAPACITY,
    EVALUATE,
    MAX_HEADER_BYTES,
    NODE_HEARTBEAT,
    NODE_HEARTBEAT_ACK,
    NODE_RESTARTED,
    NODE_STATUS,
    PROTOCOL_VERSION,
    SAMPLE,
    STATUS,
    decode_header,
    decode_status,
    encode_header,
    encode_status,
)
from jaxns.runtime.session import WorkerSession
from jaxns.runtime.worker import (
    _combine_likelihood_requests,
    _combine_requests,
    _fence_process,
)
from jaxns.samples import SeedPoint
from jaxns.sampling.protocol import (
    ConstrainedSampleRequest,
    LikelihoodRequest,
)
from jaxns.state import State

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.requirement("REQ-041", "REQ-223")
@pytest.mark.parametrize("zero_log_likelihood", [-jnp.inf, jnp.nan])
def test_zero_plateau_evidence_in_real_worker_processes(tmp_path, zero_log_likelihood):
    config_path = tmp_path / "zero-plateau.toml"
    _write_batch_config(config_path)
    _cli(config_path, "up")
    try:
        config = load_runtime_config(config_path)
        runner = DistributedNestedSampler(
            model=Model(half_prior_model),
            coordinator_port=config.network.port,
            root_allocation_degree=64,
            delta_K=64,
            max_samples=512,
            initial_capacity=512,
            collect_phantom_samples=True,
            sampler=UniDimSliceSampler(
                num_slices=4,
                num_phantom_samples=3,
            ),
        )
        finished = runner.run_until_goal(
            lambda state: int(state.root_out_degree) >= 128,
            key=jax.random.PRNGKey(42),
            args=(zero_log_likelihood,),
        )
        state = finished.to_state()
        state.ensure_consistency()
        n = int(state.num_samples)
        roots = np.asarray(state.samples.num_likelihood_evaluations[:n]) == 1
        assert np.sum(roots) == int(state.root_out_degree)
        assert int(state.root_out_degree) >= 128
        assert np.any(~roots)
        assert np.any(np.isneginf(state.samples.log_likelihoods[:n]))
        np.testing.assert_array_equal(
            state.samples.phantom_samples.valid_mask[:n], ~roots,
        )
        for conditioning in (False, True):
            evidence = state.sample_evidence(
                64,
                key=jax.random.PRNGKey(43),
                phantom_conditioning=conditioning,
            )
            np.testing.assert_allclose(
                jnp.exp(evidence.log_Z_mean), 0.5, atol=0.15,
            )
    finally:
        _cli(config_path, "down")


def _free_tcp_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def _config_port(path: Path) -> int:
    if path.exists():
        port = load_runtime_config(path).network.port
        if port is not None:
            return port
    return _free_tcp_port()


def _write_config(path: Path, *, task_timeout_s: float = 30.0) -> None:
    port = _config_port(path)
    path.write_text(
        f"""
[runtime]
stack_id = "distributed-test"
runtime_dir = "runtime"
log_dir = "logs"
startup_timeout_s = 30
shutdown_timeout_s = 15
task_timeout_s = {task_timeout_s}

[network]
port = {port}

[[workers]]
platform = "cpu"
device = 0
batch_size = 2
""".strip()
        + "\n",
        encoding="utf-8",
    )


def _write_batch_config(path: Path) -> None:
    """Write one deterministic vmap worker for trajectory invariance tests."""
    port = _config_port(path)
    path.write_text(
        f"""
[runtime]
stack_id = "distributed-batch-test"
runtime_dir = "runtime"
log_dir = "logs"
startup_timeout_s = 30
shutdown_timeout_s = 15
task_timeout_s = 30

[network]
port = {port}

[[workers]]
platform = "cpu"
device = 0
batch_size = 2
""".strip() + "\n",
        encoding="utf-8",
    )


def _cli(config: Path, *args: str, check: bool = True):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "jaxns.cli",
            "--config",
            str(config),
            *args,
        ],
        cwd=REPO_ROOT,
        check=check,
        capture_output=True,
        text=True,
        timeout=45,
    )


def _status(config: Path) -> dict[str, object]:
    return json.loads(_cli(config, "status").stdout)


def _write_network_configs(directory: Path) -> tuple[Path, Path]:
    port = _free_tcp_port()
    endpoint = f"tcp://127.0.0.1:{port}"
    coordinator = directory / "coordinator.toml"
    coordinator.write_text(
        f"""
[runtime]
stack_id = "network-test"
node_id = "main"
runtime_dir = "runtime"
log_dir = "logs"
startup_timeout_s = 30
shutdown_timeout_s = 15
task_timeout_s = 30
heartbeat_interval_s = 0.25
missed_heartbeats = 2

[network]
port = {port}
""".strip() + "\n",
        encoding="utf-8",
    )
    node = directory / "node.toml"
    node.write_text(
        f"""
[runtime]
stack_id = "network-test"
node_id = "remote"
runtime_dir = "runtime"
log_dir = "logs"
startup_timeout_s = 30
shutdown_timeout_s = 15
task_timeout_s = 30
heartbeat_interval_s = 0.25
missed_heartbeats = 2

[network]
coordinator = "{endpoint}"

[[workers]]
platform = "cpu"
device = 0
batch_size = 2
""".strip() + "\n",
        encoding="utf-8",
    )
    return coordinator, node


@pytest.mark.requirement("REQ-028", "REQ-029", "REQ-034")
def test_config_expands_workers_and_fingerprints_resolved_behavior(tmp_path):
    config_path = tmp_path / "workers.toml"
    _write_config(config_path)
    config = load_runtime_config(config_path)

    assert config.stack_id == "distributed-test"
    assert [worker_name(worker) for worker in config.workers] == ["cpu-0"]
    assert [worker.batch_size for worker in config.workers] == [2]
    assert config.endpoint.startswith("ipc://")
    validated = json.loads(_cli(config_path, "config", "validate").stdout)
    assert validated["config_fingerprint"] == config.fingerprint

    equivalent_path = tmp_path / "equivalent.toml"
    equivalent_path.write_text(
        config_path.read_text(encoding="utf-8").replace(
            "task_timeout_s = 30.0",
            "task_timeout_s=30",
        ),
        encoding="utf-8",
    )
    equivalent = load_runtime_config(equivalent_path)
    # Default paths resolve relative to different config files only through
    # their common parent, so formatting changes cannot create false drift.
    assert equivalent.fingerprint == config.fingerprint

    malformed = tmp_path / "malformed.toml"
    malformed.write_text(
        config_path.read_text(encoding="utf-8").replace(
            "device = 0",
            'device = "../device"',
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-negative integer"):
        load_runtime_config(malformed)

    with pytest.raises(ValueError, match="header exceeds"):
        decode_header(b" " * (MAX_HEADER_BYTES + 1))


@pytest.mark.requirement("REQ-028", "REQ-032", "REQ-056")
@pytest.mark.parametrize("command", [STATUS, NODE_STATUS])
def test_large_worker_status_keeps_bounded_headers_and_round_trips(command):
    workers = [{"name": f"cpu-{i}", "execution_s": 0.1, "ready": True} for i in range(2048)]
    assert len(encode_header(command, workers=workers)) > MAX_HEADER_BYTES
    for rows in (workers[:3], workers):
        header, payload = encode_status(command, node_id="node", workers=rows)
        assert len(header) <= MAX_HEADER_BYTES
        assert bool(payload) == (len(rows) == len(workers))
        snapshot = decode_status(decode_header(header), payload)
        assert snapshot["workers"] == rows
        assert snapshot["node_id"] == "node"
        assert "worker_count" not in snapshot
    with pytest.raises(ValueError, match="worker status"):
        decode_status(decode_header(header), b"[]")


@pytest.mark.requirement("REQ-025", "REQ-026", "REQ-031")
def test_supervisor_and_config_validation_avoid_scientific_imports(tmp_path):
    config_path = tmp_path / "workers.toml"
    _write_config(config_path)
    supervisor = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import jaxns.runtime.coordinator; "
                "assert 'jax' not in sys.modules"
            ),
        ],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert supervisor.stderr == ""
    validation = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from jaxns.cli import main; "
                f"assert main(['--config', {str(config_path)!r}, "
                "'config', 'validate']) == 0; "
                "assert 'jax' not in sys.modules; "
                "assert 'zmq' not in sys.modules; "
                "assert 'cloudpickle' not in sys.modules"
            ),
        ],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert '"stack_id": "distributed-test"' in validation.stdout


@pytest.mark.requirement("REQ-028", "REQ-053")
def test_failed_cli_startup_forcibly_cleans_up_owned_supervisor():
    class Process:
        def __init__(self):
            self.returncode = None
            self.terminated = False
            self.killed = False
            self.waits = 0

        def poll(self):
            return self.returncode

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            del timeout
            self.waits += 1
            if self.waits == 1:
                raise subprocess.TimeoutExpired("supervisor", 0.1)
            self.returncode = -signal.SIGKILL
            return self.returncode

        def kill(self):
            self.killed = True

    process = Process()
    _stop_started_process(
        SimpleNamespace(shutdown_timeout_s=0.1),
        process,
    )

    assert process.terminated
    assert process.killed
    assert process.waits == 2


@pytest.mark.requirement("REQ-031", "REQ-048", "REQ-222")
def test_supervisor_deduplicates_task_identity_until_acknowledgement():
    supervisor = object.__new__(Supervisor)
    session = SessionRecord("session", "registration", b"model", b"client")
    supervisor.sessions = {"session": session}
    sent = []
    supervisor._send = lambda *frames: sent.append(frames)
    header = {
        "session_id": "session",
        "task_ids": [5, 6],
        "batch_groups": ["direction-state", "direction-state"],
        "operations": [SAMPLE, SAMPLE],
    }
    payloads = [b"request-five", b"request-six"]

    supervisor._queue_tasks(b"client", header, payloads)
    supervisor._queue_tasks(b"client", header, payloads)
    assert list(session.queue) == [5, 6]
    assert list(session.tasks) == [5, 6]

    for task_id in (5, 6):
        task = session.tasks[task_id]
        task.state = "completed"
        task.completion_group = "assignment"
        task.result_header = b"result-header"
        task.result_payload = f"result-{task_id}".encode()
    supervisor._queue_tasks(b"client", header, payloads)
    assert len(sent) == 1
    assert decode_header(sent[0][1])["task_ids"] == [5, 6]
    assert sent[0][2:] == (b"result-5", b"result-6")
    for task_id in (5, 6):
        supervisor._acknowledge(
            b"client",
            {"session_id": "session", "task_id": task_id},
        )
    assert not session.tasks


@pytest.mark.requirement("REQ-038", "REQ-048")
def test_supervisor_validates_atomic_task_group_before_queue_mutation():
    supervisor = object.__new__(Supervisor)
    session = SessionRecord("session", "registration", b"model", b"client")
    supervisor.sessions = {"session": session}
    supervisor._send = lambda *frames: None
    header = {
        "session_id": "session",
        "task_ids": [1, 2],
        "batch_groups": ["direction-state"],
        "operations": [SAMPLE, SAMPLE],
    }

    with pytest.raises(ValueError, match="disagree"):
        supervisor._queue_tasks(b"client", header, [b"one", b"two"])

    assert not session.tasks
    assert not session.queue

    header["batch_groups"] = ["direction-state", "direction-state"]
    header["task_ids"] = [1, 1]
    with pytest.raises(ValueError, match="unique"):
        supervisor._queue_tasks(b"client", header, [b"one", b"one"])

    assert not session.tasks
    assert not session.queue


@pytest.mark.requirement("REQ-004", "REQ-048", "REQ-050", "REQ-222")
def test_task_timeout_requeues_byte_identical_payload_on_compatible_worker():
    class Process:
        def __init__(self):
            self.returncode = None

        def terminate(self):
            self.returncode = -signal.SIGTERM

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            del timeout
            return self.returncode

        def kill(self):
            self.returncode = -signal.SIGKILL

    config = WorkerConfig("cpu", "0", 1)
    active = WorkerRecord(config, Process(), None, b"worker:first")
    active.ready = True
    active.task = (("session", 6),)
    active.started_s = time.monotonic() - 2.0
    spare_config = WorkerConfig("gpu", "0", 1)
    spare = WorkerRecord(spare_config, Process(), None, b"worker:second")
    spare.ready = True
    payload = b"scientific-request"
    task = TaskRecord(
        6,
        "direction-state",
        SAMPLE,
        hashlib.sha256(payload).hexdigest(),
        payload,
    )
    task.state = "running"
    task.worker = active.identity
    session = SessionRecord("session", "registration", b"model", b"client")
    session.tasks[6] = task

    supervisor = object.__new__(Supervisor)
    supervisor.config = SimpleNamespace(
        task_timeout_s=0.1,
    )
    supervisor.workers = {
        active.identity: active,
        spare.identity: spare,
    }
    supervisor.sessions = {"session": session}
    supervisor._expire_tasks()

    assert task.state == "queued"
    assert task.payload is payload
    assert task.fingerprint == hashlib.sha256(payload).hexdigest()
    assert list(session.queue) == [6]
    assert active.task is None
    assert active.dropped


@pytest.mark.requirement("REQ-050", "REQ-053", "REQ-054", "REQ-222")
def test_two_missed_heartbeats_fence_lease_and_requeue():
    worker_config = WorkerConfig("cpu", "0", 1)
    worker = WorkerRecord(worker_config, None, None, b"worker")
    worker.ready = True
    worker.last_heartbeat_s = time.monotonic() - 0.21
    worker.task = (("session", 4),)
    payload = b"retry-stable"
    task = TaskRecord(
        4,
        "direction-state",
        SAMPLE,
        hashlib.sha256(payload).hexdigest(),
        payload,
    )
    task.state = "running"
    session = SessionRecord("session", "registration", b"model", b"client")
    session.tasks[4] = task

    supervisor = object.__new__(Supervisor)
    supervisor.config = SimpleNamespace(
        heartbeat_interval_s=0.1,
        missed_heartbeats=2,
    )
    supervisor.workers = {worker.identity: worker}
    supervisor.sessions = {session.session_id: session}
    supervisor.restart_requests = {}
    supervisor._expire_workers()

    assert worker.dropped
    assert not worker.ready
    assert list(session.queue) == [4]
    assert task.payload == payload


@pytest.mark.requirement("REQ-051", "REQ-224")
def test_remote_restart_request_waits_for_node_heartbeat_and_acknowledgement():
    worker = WorkerRecord(
        WorkerConfig("cpu", "0", 1),
        None,
        None,
        b"worker:remote/cpu-0:old",
        node_id="remote",
        instance_id="old",
    )
    worker.ready = True
    worker.lease_generation = 3
    supervisor = object.__new__(Supervisor)
    supervisor.workers = {worker.identity: worker}
    supervisor.sessions = {}
    supervisor.restart_requests = {}
    sent = []
    supervisor._send = lambda *args, **kwargs: sent.append((args, kwargs))

    supervisor._drop_worker(worker, "missed heartbeat lease")

    requests = supervisor.restart_requests["remote"]
    assert len(requests) == 1
    request_id = next(iter(requests))
    supervisor._receive_node(
        object(),
        b"node:remote:heartbeat",
        NODE_HEARTBEAT,
        {"node_id": "remote"},
    )
    heartbeat = decode_header(sent[-1][0][1])
    assert heartbeat["command"] == NODE_HEARTBEAT_ACK
    assert heartbeat["restart_requests"] == [{
        "instance_id": "old",
        "lease_generation": 3,
        "reason": "missed heartbeat lease",
        "request_id": request_id,
        "worker_name": "cpu-0",
    }]

    supervisor._receive_node(
        object(),
        b"node:remote:heartbeat",
        NODE_RESTARTED,
        {"node_id": "remote", "request_ids": [request_id]},
    )
    acknowledged = decode_header(sent[-1][0][1])
    assert acknowledged["command"] == ACK
    assert supervisor.restart_requests == {}


@pytest.mark.requirement("REQ-050", "REQ-051", "REQ-054", "REQ-224")
def test_node_restart_request_fences_only_the_named_worker_instance():
    class Process:
        def __init__(self):
            self.terminated = False

        def poll(self):
            return -signal.SIGTERM if self.terminated else None

        def terminate(self):
            self.terminated = True

    class Coordinator:
        def __init__(self):
            self.messages = []

        def send_multipart(self, frames):
            self.messages.append(frames)

    process = Process()
    worker = NodeWorker(
        config=WorkerConfig("cpu", "0", 1),
        process=process,
        instance_id="old",
    )
    node = object.__new__(NodeSupervisor)
    node.config = SimpleNamespace(node_id="remote")
    node.workers = [worker]
    node.coordinator = Coordinator()
    request = {
        "request_id": "restart-1",
        "worker_name": "cpu-0",
        "instance_id": "old",
        "lease_generation": 3,
        "reason": "missed heartbeat lease",
    }

    node._handle_restart_requests([request])

    assert process.terminated
    acknowledgement = decode_header(node.coordinator.messages[-1][0])
    assert acknowledgement["command"] == NODE_RESTARTED
    assert acknowledgement["request_ids"] == ["restart-1"]

    # An acknowledgement may be lost. Replaying the old request after the
    # replacement has a new instance ID must not kill that replacement.
    replacement = Process()
    worker.process = replacement
    worker.instance_id = "new"
    node._handle_restart_requests([request])
    assert not replacement.terminated


@pytest.mark.requirement("REQ-050", "REQ-054", "REQ-224")
def test_fenced_worker_forces_process_exit_for_supervisor_restart():
    alive = threading.Event()
    alive.set()
    stopping = threading.Event()
    signals = []
    with patch(
        "jaxns.runtime.worker.os.kill",
        lambda process_id, process_signal: signals.append((
            process_id,
            process_signal,
        )),
    ):
        _fence_process(alive, stopping)

    assert not alive.is_set()
    assert signals == [(os.getpid(), signal.SIGTERM)]

    # An ordinary shutdown has already arranged process termination and must
    # not race it with a second signal from the heartbeat thread.
    alive.set()
    stopping.set()
    signals.clear()
    with patch("jaxns.runtime.worker.os.kill"):
        _fence_process(alive, stopping)
    assert not alive.is_set()
    assert signals == []


@pytest.mark.requirement("REQ-053", "REQ-054", "REQ-055", "REQ-224")
def test_fresh_worker_instance_supersedes_live_stale_lease():
    config = WorkerConfig("cpu", "0", 1)
    old = WorkerRecord(
        config,
        None,
        None,
        b"worker:node/cpu-0:old",
        node_id="node",
        instance_id="old",
    )
    old.ready = True
    old.lease_generation = 7
    old.task = (("session", 9),)
    task = TaskRecord(
        9,
        "direction-state",
        SAMPLE,
        "fingerprint",
        b"payload",
    )
    task.state = "running"
    task.worker = old.identity
    session = SessionRecord("session", "model", b"model", b"client")
    session.tasks[9] = task

    supervisor = object.__new__(Supervisor)
    supervisor.config = SimpleNamespace(
        heartbeat_interval_s=1.0,
        missed_heartbeats=2,
    )
    supervisor.workers = {old.identity: old}
    supervisor.worker_ids = {old.worker_id: old.identity}
    supervisor.sessions = {session.session_id: session}
    supervisor.restart_requests = {}
    supervisor._send = lambda *args, **kwargs: None

    new_identity = b"worker:node/cpu-0:new"
    supervisor._lease_worker(
        object(),
        new_identity,
        {
            "worker_id": "node/cpu-0",
            "node_id": "node",
            "configured_platform": "cpu",
            "configured_device": "0",
            "instance_id": "new",
            "batch_size": 1,
            "platform": "cpu",
            "device": "TFRT_CPU_0",
            "capabilities": {},
            "process_id": 123,
        },
    )

    replacement = supervisor.workers[new_identity]
    assert old.identity not in supervisor.workers
    assert replacement.ready
    assert replacement.lease_generation == 8
    assert supervisor.worker_ids[replacement.worker_id] == new_identity
    assert task.state == "queued"
    assert task.worker is None
    assert list(session.queue) == [9]


@pytest.mark.requirement("REQ-057")
def test_supervisor_rotates_dispatch_fairly_between_sessions():
    config = WorkerConfig("cpu", "0", 1)
    worker = WorkerRecord(config, object(), None, b"worker")
    worker.ready = True
    worker.registered.update(("first", "second"))
    first = SessionRecord("first", "one", b"model", b"client-one")
    second = SessionRecord("second", "two", b"model", b"client-two")
    for session, task_id in ((first, 1), (second, 2)):
        task = TaskRecord(
            task_id,
            "direction-state",
            SAMPLE,
            str(task_id),
            b"payload",
        )
        session.tasks[task_id] = task
        session.queue.append(task_id)

    supervisor = object.__new__(Supervisor)
    supervisor.session_order = deque(("first", "second"))
    supervisor.sessions = {"first": first, "second": second}
    supervisor.config = SimpleNamespace(batch_wait_s=0.0)
    selected_first = supervisor._next_tasks(worker)
    selected_second = supervisor._next_tasks(worker)

    assert selected_first[0].session_id == "first"
    assert selected_second[0].session_id == "second"


@pytest.mark.requirement("REQ-033", "REQ-039", "REQ-041", "REQ-042")
def test_scalar_worker_preserves_host_request_and_canonical_seed_ids():
    points = np.array([[0.2, 0.8]])
    request = LikelihoodRequest(points)
    assert _combine_likelihood_requests([request], LikelihoodRequest, jnp, jax) is request
    common = {
        "keys": np.array([[1, 0]], np.uint32), "seed_points": SeedPoint(points, np.zeros(1)),
        "valid": np.ones(1, bool), "from_root": np.zeros(1, bool), "log_L_constraints": -np.ones(1),
    }
    with_id = ConstrainedSampleRequest(**common, seed_ids=np.array([9], dtype=np.int32))
    without_id = ConstrainedSampleRequest(**common)

    def combine(*tasks):
        return _combine_requests(tasks, ConstrainedSampleRequest, SeedPoint, jnp, jax)

    assert combine(with_id) is with_id
    np.testing.assert_array_equal(combine(without_id).seed_ids, [-1])
    np.testing.assert_array_equal(combine(with_id, without_id).seed_ids, [9, -1])


@pytest.mark.requirement("REQ-038", "REQ-039", "REQ-048", "REQ-049", "REQ-057")
def test_group_selection_preserves_interleaved_retries_and_stops_at_capacity():
    session = SessionRecord("session", "one", b"model", b"client")
    # A requeued task may have a larger ID than the ordinary FIFO head.
    for index, group, operation in [
        (8, "a", SAMPLE), (3, "b", SAMPLE), (5, "a", EVALUATE), (2, "a", SAMPLE),
    ]:
        session.tasks[index] = TaskRecord(index, group, operation, str(index), b"payload")
        session.queue.append(index)
    supervisor = object.__new__(Supervisor)
    supervisor.session_order = deque(["session"])
    supervisor.sessions = {"session": session}
    supervisor.config = SimpleNamespace(batch_wait_s=1.0)
    worker = WorkerRecord(WorkerConfig("cpu", "0", 3), None, None, b"worker")
    worker.registered.add("session")
    with patch("jaxns.runtime.coordinator.time.monotonic", return_value=session.tasks[8].queued_s):
        assert supervisor._next_tasks(worker) is None
    assert list(session.queue) == [8, 3, 5, 2]
    supervisor.config.batch_wait_s = 0.0
    _, selected = supervisor._next_tasks(worker)
    assert [t.task_id for t in selected] == [8, 2]
    assert list(session.queue) == [3, 5]
    worker.config = WorkerConfig("cpu", "0", 1)
    # An invalid entry after the head is left unexamined on a scalar dispatch.
    session.queue.append(25)
    _, selected = supervisor._next_tasks(worker)
    assert [t.task_id for t in selected] == [3]
    assert list(session.queue) == [5, 25]


@pytest.mark.requirement("REQ-092")
def test_cancel_fences_busy_workers_without_discarding_other_sessions():
    interrupted = SessionRecord("stop", "one", b"model", b"client-one")
    other = SessionRecord("keep", "two", b"model", b"client-two")
    busy = WorkerRecord(
        WorkerConfig("cpu", "0", 1), None, None, b"busy",
        node_id="remote", instance_id="old",
    )
    idle = WorkerRecord(WorkerConfig("cpu", "1", 1), None, None, b"idle")
    busy.ready = idle.ready = True
    busy.registered.update(("stop", "keep"))
    idle.registered.update(("stop", "keep"))
    busy.task = (("stop", 7),)
    task = TaskRecord(7, "direction", SAMPLE, "fingerprint", b"payload")
    task.state = "running"
    interrupted.tasks[7] = task
    supervisor = object.__new__(Supervisor)
    supervisor.sessions = {"stop": interrupted, "keep": other}
    supervisor.session_order = deque(("stop", "keep"))
    supervisor.workers = {busy.identity: busy, idle.identity: idle}
    supervisor.restart_requests = {}
    supervisor._send = lambda *args, **kwargs: None
    with pytest.raises(RuntimeError, match="unacknowledged"):
        supervisor._release_client(b"client-one", {"session_id": "stop"})
    supervisor._release_client(
        b"client-one", {"session_id": "stop", "cancel": True},
    )
    assert supervisor.sessions == {"keep": other}
    assert list(supervisor.session_order) == ["keep"]
    assert busy.dropped and busy.task is None
    assert supervisor.restart_requests["remote"]
    assert idle.ready and not idle.dropped
    assert idle.registered == {"keep"}


@pytest.mark.requirement("REQ-032")
def test_incompatible_worker_is_rejected_before_model_registration():
    worker = WorkerRecord(
        WorkerConfig("cpu", "0", 1),
        None,
        None,
        b"worker",
    )
    worker.ready = True
    worker.capabilities = {
        "python": "3.12",
        "jaxns": "3.0.0",
        "jax": "0.10.0",
        "jaxlib": "0.10.0",
        "x64": True,
        "measure_dtype": "float64",
    }
    session = SessionRecord(
        "session",
        "registration",
        b"model",
        b"client",
        capabilities={**worker.capabilities, "jax": "0.11.0"},
    )
    supervisor = object.__new__(Supervisor)
    sent = []
    supervisor._send = lambda *args, **kwargs: sent.append((args, kwargs))

    assert not supervisor._compatible(worker, session)
    supervisor._send_registration(worker, session)
    assert sent == []

    # No worker is different from an incompatible worker: preserve a waiting
    # session so a node that joins later can complete registration.
    supervisor.config = SimpleNamespace(fingerprint="config")
    supervisor.sessions = {}
    supervisor.session_order = deque()
    supervisor.workers = {}
    supervisor._register_client(
        b"client",
        {
            "session_id": "waiting",
            "config_fingerprint": "config",
            "capabilities": session.capabilities,
        },
        b"model",
    )
    assert "waiting" in supervisor.sessions
    assert sent == []


@pytest.mark.requirement("REQ-037", "REQ-042", "REQ-055")
def test_capacity_counts_only_workers_registered_for_session():
    compatible = WorkerRecord(
        WorkerConfig("cpu", "0", 2),
        None,
        None,
        b"compatible",
    )
    compatible.ready = True
    compatible.registered.add("session")
    incompatible = WorkerRecord(
        WorkerConfig("gpu", "0", 8),
        None,
        None,
        b"incompatible",
    )
    incompatible.ready = True
    supervisor = object.__new__(Supervisor)
    supervisor.workers = {
        compatible.identity: compatible,
        incompatible.identity: incompatible,
    }
    sent = []
    supervisor._send = lambda *args, **kwargs: sent.append((args, kwargs))

    supervisor._receive_client(
        b"client",
        CAPACITY,
        {"session_id": "session"},
        b"",
    )

    header = decode_header(sent[0][0][1])
    assert header["lanes"] == 2
    assert header["workers"] == 1


@pytest.mark.requirement("REQ-033", "REQ-038", "REQ-040", "REQ-049", "REQ-059", "REQ-203")
def test_phantom_payload_does_not_change_vector_worker_trajectory(tmp_path):
    config_path = tmp_path / "batch-workers.toml"
    _write_batch_config(config_path)
    _cli(config_path, "up")
    try:
        model = make_toy_model()

        def run(collect_phantoms):
            sampler = UniDimSliceSampler(
                num_slices=2,
                num_phantom_samples=1 if collect_phantoms else 0,
            )
            runner = DistributedNestedSampler(
                model=model,
                coordinator_port=load_runtime_config(
                    config_path
                ).network.port,
                root_allocation_degree=4,
                delta_K=4,
                max_samples=16,
                initial_capacity=8,
                collect_phantom_samples=collect_phantoms,
                sampler=sampler,
            )
            return runner.run_until_goal(
                lambda state: int(state.goal_loop_iter) >= 2,
                depth_cond=DepthCondition(dlogZ=jnp.asarray(0.5)),
                key=jax.random.PRNGKey(52),
            ).state

        classic = run(False)
        phantom = run(True)
        classic_count = int(classic.num_samples)
        phantom_count = int(phantom.num_samples)

        # Phantom collection changes only retained intermediate states. The
        # same stable task IDs and random streams must create the same race.
        assert classic_count == phantom_count
        assert int(classic.root_out_degree) == int(phantom.root_out_degree)
        paired_fields = (
            (
                "log_L_constraints",
                classic.samples.log_L_constraints,
                phantom.samples.log_L_constraints,
            ),
            (
                "log_likelihoods",
                classic.samples.log_likelihoods,
                phantom.samples.log_likelihoods,
            ),
            (
                "U_samples",
                classic.samples.U_samples,
                phantom.samples.U_samples,
            ),
            (
                "out_degree",
                classic.samples.out_degree,
                phantom.samples.out_degree,
            ),
            (
                "num_likelihood_evaluations",
                classic.samples.num_likelihood_evaluations,
                phantom.samples.num_likelihood_evaluations,
            ),
        )
        for field, left, right in paired_fields:
            assert bool(jnp.array_equal(
                left[:classic_count],
                right[:phantom_count],
            )), field
        assert not bool(jnp.any(
            classic.samples.phantom_samples.valid_mask[:classic_count]
        ))
        assert bool(jnp.any(
            phantom.samples.phantom_samples.valid_mask[:phantom_count]
        ))
    finally:
        stopped = _cli(config_path, "down", check=False)
        assert stopped.returncode == 0, stopped.stderr


@pytest.mark.requirement("REQ-040", "REQ-059", "REQ-155", "REQ-264")
def test_periodic_sampler_executes_in_real_worker_processes(tmp_path):
    """Wire serialisation retains topology and the model's coordinate precision."""
    config_path = tmp_path / "periodic-workers.toml"
    _write_batch_config(config_path)
    _cli(config_path, "up")
    try:
        model = make_periodic_model(base_dtype=jnp.float64)
        runner = DistributedNestedSampler(
            model=model,
            coordinator_port=load_runtime_config(config_path).network.port,
            root_allocation_degree=4,
            delta_K=4,
            max_samples=12,
            initial_capacity=8,
            sampler=UniDimSliceSampler(num_slices=4),
        )

        checkpoint = runner.run_until_goal(
            lambda state: int(state.goal_loop_iter) >= 1,
            depth_cond=DepthCondition(dlogZ=jnp.asarray(0.5)),
            key=jax.random.PRNGKey(275),
        )

        config = runner._resolve_config(
            checkpoint.state.model, checkpoint.state.args, checkpoint.state.params,
        )
        assert config.sampler._periodic == (True,)
        assert int(checkpoint.state.num_samples) > 4
        num_samples = int(checkpoint.state.num_samples)
        for value in jax.tree.leaves(checkpoint.state.samples.U_samples):
            # [N, ...] workers always return the canonical half-open chart.
            value = value[:num_samples]
            assert value.dtype == jnp.float64
            assert jnp.all(value >= 0.0)
            assert jnp.all(value < 1.0)
    finally:
        stopped = _cli(config_path, "down", check=False)
        assert stopped.returncode == 0, stopped.stderr


@pytest.mark.requirement(
    "REQ-028", "REQ-029", "REQ-030", "REQ-033", "REQ-038", "REQ-043", "REQ-053", "REQ-056",
    "REQ-059", "REQ-161", "REQ-163", "REQ-215", "REQ-222", "REQ-227",
)
def test_real_pool_runs_scalar_vmap_retries_and_cli_lifecycle(tmp_path):
    config_path = tmp_path / "workers.toml"
    _write_config(config_path)
    _cli(config_path, "up")
    try:
        config = load_runtime_config(config_path)
        manifest = json.loads(config.manifest.read_text(encoding="utf-8"))
        assert manifest["protocol_version"] == PROTOCOL_VERSION
        assert manifest["transports"] == ["ipc", "tcp"]
        idempotent = json.loads(_cli(config_path, "up").stdout)
        assert idempotent["idempotent"] is True
        assert all(worker["ready"] for worker in idempotent["workers"])

        model = make_toy_model()
        sampler = UniDimSliceSampler(
            num_slices=2,
            num_phantom_samples=1,
        )
        distributed = DistributedNestedSampler(
            model=model,
            coordinator_port=config.network.port,
            root_allocation_degree=4,
            delta_K=2,
            max_samples=32,
            initial_capacity=8,
            collect_phantom_samples=True,
            sampler=sampler,
        )
        checkpoint_dir = tmp_path / "distributed-checkpoint"
        first_checkpoint = distributed.run_until_goal(
            lambda state: int(state.goal_loop_iter) >= 1,
            depth_cond=DepthCondition(dlogZ=jnp.asarray(0.5)),
            key=jax.random.PRNGKey(21),
            checkpoint_dir=checkpoint_dir,
        )
        checkpoint = distributed.run_until_goal(
            lambda state: int(state.goal_loop_iter) >= 2,
            depth_cond=DepthCondition(dlogZ=jnp.asarray(0.5)),
            # The persisted state owns the exact continuation stream.
            key=jax.random.PRNGKey(999),
            checkpoint_dir=checkpoint_dir,
        )

        assert int(first_checkpoint.state.goal_loop_iter) >= 1
        assert not checkpoint.pending
        assert int(checkpoint.reservations.num_reserved) == 0
        state = checkpoint.state
        assert int(state.num_samples) > 4
        assert int(state.root_out_degree) + int(jnp.sum(
            state.samples.out_degree[:state.num_samples]
        )) == int(state.num_samples)
        assert bool(jnp.any(
            state.samples.phantom_samples.valid_mask[4:state.num_samples]
        ))

        # Warm both scalar and two-lane programs before checking cache reuse.
        # Submitting individual tasks in a loop can leave one width untested
        # until reconnection, depending on worker and client timing.
        conformance_id = "worker-programs"
        # The local lambda proves one-time model/session registration supports
        # notebook and closure code rather than only importable module symbols.
        conformance = WorkerSession(
            model=model,
            sampler=sampler,
            args=(lambda value: value,),
            params=None,
        )
        requests = {}
        with SupervisorClient.from_config(config_path) as client:
            capacities = client.register(conformance_id, conformance)
            # Registration returns as soon as one worker is usable; later
            # workers register the same session without a pool-wide barrier.
            assert capacities
            for task_id in range(1, 7):
                request = ConstrainedSampleRequest(
                    keys=jax.random.split(jax.random.PRNGKey(30 + task_id), 1),
                    valid=jnp.ones((1,), dtype=bool),
                    from_root=jnp.zeros((1,), dtype=bool),
                    log_L_constraints=jnp.full((1,), -1.0),
                    seed_points=SeedPoint(
                        U0=jnp.full((1,), 0.5),
                        log_L0=jnp.full((1,), -0.0625),
                    ),
                )
                requests[task_id] = request
            client.submit(conformance_id, 1, requests[1])
            completed = {
                client.receive(conformance_id, timeout_s=30.0)[0],
            }
            client.submit_many(
                conformance_id, tuple(list(requests.items())[1:]),
            )
            completed.update(
                client.receive(conformance_id, timeout_s=30.0)[0]
                for _ in range(len(requests) - 1)
            )
            assert completed == set(requests)
            for task_id in completed:
                client.acknowledge(conformance_id, task_id)
            client.release(conformance_id)

        status = _status(config_path)
        assert status["coordination_s"] > 0
        workers = status["workers"]
        assert workers[0]["assignments"] > 0
        assert workers[0]["assignment_s"] >= workers[0]["elapsed_s"]
        assert 0 < workers[0]["execution_s"] <= workers[0]["elapsed_s"]
        assert workers[0]["compile_s"] > 0.0
        compile_before_resume = {
            worker["name"]: worker["compile_s"] for worker in workers
        }
        with SupervisorClient.from_config(config_path) as client:
            client.register(conformance_id, conformance)
            for task_id, request in requests.items():
                client.submit(conformance_id, task_id, request)
            resumed = {
                client.receive(conformance_id, timeout_s=30.0)[0]
                for _ in requests
            }
            for task_id in resumed:
                client.acknowledge(conformance_id, task_id)
            client.release(conformance_id)
        compile_after_resume = {
            worker["name"]: worker["compile_s"]
            for worker in _status(config_path)["workers"]
        }
        assert compile_after_resume == compile_before_resume

        # Register a new uncompiled session, kill its active worker, and
        # observe the unchanged task complete after an automatic replacement.
        session_id = "worker-loss"
        loss_sampler = UniDimSliceSampler(num_slices=50)
        session = WorkerSession(
            model=model,
            sampler=loss_sampler,
            args=(),
            params=None,
        )
        request = ConstrainedSampleRequest(
            keys=jax.random.split(jax.random.PRNGKey(22), 1),
            valid=jnp.asarray([True]),
            from_root=jnp.asarray([False]),
            log_L_constraints=jnp.asarray([-1.0]),
            seed_points=SeedPoint(
                U0=jnp.asarray([0.5]),
                log_L0=jnp.asarray([-0.0625]),
            ),
        )
        with SupervisorClient.from_config(config_path) as client:
            capacities = client.register(session_id, session)
            assert capacities
            client.submit(session_id, 91, request)
            busy = None
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and busy is None:
                for worker in _status(config_path)["workers"]:
                    if worker["busy"]:
                        busy = worker
                        break
                if busy is None:
                    time.sleep(0.01)
            assert busy is not None, "Task completed before worker loss was observed."
            os.kill(busy["process_id"], signal.SIGTERM)
            task_id, batch = client.receive(session_id, timeout_s=30.0)
            assert task_id == 91
            assert float(batch.log_likelihoods[0]) > -1.0
            client.acknowledge(session_id, task_id)
            client.release(session_id)

        healed = _status(config_path)
        assert len(healed["workers"]) == 1
        assert healed["workers"][0]["ready"]
        assert healed["workers"][0]["process_id"] != busy["process_id"]

        # A live stack rejects changed behavior rather than spawning another
        # owner, while `down` still finds the old endpoint through its manifest.
        _write_config(config_path, task_timeout_s=31.0)
        drift = _cli(config_path, "up", check=False)
        assert drift.returncode == 1
        assert "different configuration" in drift.stderr
    finally:
        stopped = _cli(config_path, "down", check=False)
        assert stopped.returncode == 0, stopped.stderr

    second_down = json.loads(_cli(config_path, "down").stdout)
    assert second_down["idempotent"] is True


@pytest.mark.requirement("REQ-027", "REQ-052")
def test_local_handoff_waits_for_workers_then_resumes_locally(tmp_path):
    """Continue saved scientific work through both execution topologies."""
    coordinator, node = _write_network_configs(tmp_path)
    settings = {
        "model": make_toy_model(), "root_allocation_degree": 3, "delta_K": 3,
        "sampler": UniDimSliceSampler(
            num_slices=2,
            num_phantom_samples=1,
        ),
        "collect_phantom_samples": True, "initial_capacity": 6,
        "unlimited_samples": True,
        "depth_condition": DepthCondition(dlogZ=jnp.asarray(0.5)),
    }
    local = NestedSampler(**settings)
    state = local.run_until_goal(
        lambda state: int(state.goal_loop_iter) >= 1,
        key=jax.random.PRNGKey(301),
    )
    filename = str(tmp_path / "laptop.pkl")
    state.save(filename)
    handoff = DistributedState.from_state(State.load(filename))
    distributed = DistributedNestedSampler(
        **settings,
        coordinator_port=load_runtime_config(coordinator).network.port,
    )
    outcome = {}

    def continue_on_cluster():
        try:
            outcome["completed"] = distributed.resume_until_goal(
                handoff,
                lambda state: int(state.goal_loop_iter) >= 2,
                checkpoint_dir=tmp_path / "cluster-checkpoints",
                checkpoint_cadence=0.0,
            )
        except BaseException as exc:  # noqa: BLE001
            outcome["error"] = exc

    science = threading.Thread(target=continue_on_cluster, daemon=True)
    _cli(coordinator, "up")
    try:
        science.start()
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            status = _status(coordinator)
            if status["sessions"] == 1:
                break
            time.sleep(0.02)
        assert status["sessions"] == 1
        assert status["workers"] == []
        assert science.is_alive()
        assert not outcome
        _cli(node, "up")
        science.join(timeout=60.0)
        assert not science.is_alive()
        assert "error" not in outcome, outcome.get("error")
        completed = outcome["completed"]
        returned = completed.to_state()
        assert int(returned.goal_loop_iter) == 2
        assert int(returned.num_samples) > int(state.num_samples)
        count = int(state.num_samples)
        # A topology change appends observations without replacing existing
        # classic or phantom samples. Parent out-degrees may legitimately grow.
        np.testing.assert_array_equal(
            returned.samples.log_likelihoods[:count],
            state.samples.log_likelihoods[:count],
        )
        np.testing.assert_array_equal(
            returned.samples.phantom_samples.log_L[:count],
            state.samples.phantom_samples.log_L[:count],
        )
        assert (tmp_path / "cluster-checkpoints" / "CHECKPOINT").is_file()
        resumed = distributed.resume_until_goal(
            handoff,
            lambda state: int(state.goal_loop_iter) >= 2,
            checkpoint_dir=tmp_path / "cluster-checkpoints",
        )
        np.testing.assert_array_equal(resumed.state.random_key, returned.random_key)
        final = local.resume_until_goal(
            returned, lambda state: int(state.goal_loop_iter) >= 3,
        )
        assert int(final.goal_loop_iter) == 3
        assert int(final.num_samples) > int(returned.num_samples)
    finally:
        _cli(node, "down", check=False)
        _cli(coordinator, "down", check=False)
        science.join(timeout=5.0)


@pytest.mark.requirement("REQ-092")
@pytest.mark.parametrize("checkpointing", [False, True])
def test_distributed_sigint_cancels_only_its_session(
        tmp_path, monkeypatch, checkpointing,
):
    coordinator, node = _write_network_configs(tmp_path)
    settings = {
        "model": make_toy_model(), "root_allocation_degree": 3, "delta_K": 3,
        "sampler": UniDimSliceSampler(num_slices=2), "max_samples": 128,
        "initial_capacity": 32,
        "depth_condition": DepthCondition(dlogZ=jnp.asarray(0.1)),
    }
    initial = NestedSampler(**settings).initialise(jax.random.PRNGKey(302))
    handoff = DistributedState.from_state(initial)
    runner = DistributedNestedSampler(
        **settings, coordinator_port=load_runtime_config(coordinator).network.port,
        verbose=True,
    )
    receive = DistributedNestedSampler._receive_group_waiting_for_workers
    received = 0

    def interrupt_after_a_commit(self, client, session_id):
        nonlocal received
        if received:
            signal.raise_signal(signal.SIGINT)
        received += 1
        return receive(self, client, session_id)

    checkpoint_dir = tmp_path / "checkpoints" if checkpointing else None
    _cli(coordinator, "up")
    _cli(node, "up")
    try:
        # An unrelated registered session must survive cancellation. Its worker
        # programs may be registered afresh when a busy process is replaced.
        with SupervisorClient.from_port(runner.coordinator_port) as other:
            other.register("other-session", WorkerSession(
                model=settings["model"], sampler=settings["sampler"],
                args=(), params=None,
            ))
            with monkeypatch.context() as patcher:
                patcher.setattr(
                    DistributedNestedSampler, "_receive_group_waiting_for_workers",
                    interrupt_after_a_commit,
                )
                with pytest.raises(KeyboardInterrupt):
                    runner.resume_until_goal(
                        handoff, lambda state: int(state.goal_loop_iter) >= 3,
                        checkpoint_dir=checkpoint_dir,
                    )
            status = _status(coordinator)
            assert status["sessions"] == 1
            assert status["queued"] == status["running"] == 0
            assert status["completed_unacknowledged"] == 0
            other.release("other-session")
        if checkpointing:
            with CheckpointManager[DistributedState](checkpoint_dir) as manager:
                saved = manager.load()
            assert saved.pending
            assert int(saved.state.num_samples) > int(initial.num_samples)
            count = int(saved.state.num_samples)
            resumed = runner.resume_until_goal(
                handoff, lambda state: int(state.goal_loop_iter) >= 3,
                checkpoint_dir=checkpoint_dir,
            )
            assert int(resumed.state.goal_loop_iter) == 3
            assert not resumed.pending
            np.testing.assert_array_equal(
                resumed.state.samples.log_likelihoods[:count],
                saved.state.samples.log_likelihoods[:count],
            )
        else:
            assert not (tmp_path / "checkpoints").exists()
    finally:
        _cli(node, "down", check=False)
        _cli(coordinator, "down", check=False)


@pytest.mark.requirement("REQ-091", "REQ-092")
def test_sigint_during_worker_registration_saves_handoff(tmp_path, monkeypatch):
    coordinator, _ = _write_network_configs(tmp_path)
    local = NestedSampler(model=make_toy_model(), root_allocation_degree=3)
    state = local.initialise(jax.random.PRNGKey(302))
    handoff = DistributedState.from_state(state)
    runner = DistributedNestedSampler(
        model=state.model, coordinator_port=load_runtime_config(coordinator).network.port,
    )
    receive = SupervisorClient._receive_until

    def stop_waiting(self, deadline):
        if deadline is None:
            signal.raise_signal(signal.SIGINT)
        return receive(self, deadline)

    _cli(coordinator, "up")
    try:
        monkeypatch.setattr(SupervisorClient, "_receive_until", stop_waiting)
        with pytest.raises(KeyboardInterrupt):
            runner.resume_until_goal(
                handoff, lambda state: False,
                checkpoint_dir=tmp_path / "checkpoints",
            )
        assert _status(coordinator)["sessions"] == 0
        with CheckpointManager[DistributedState](tmp_path / "checkpoints") as manager:
            saved = manager.load()
        assert saved.session_id == handoff.session_id
        np.testing.assert_array_equal(saved.state.random_key, state.random_key)
        assert not saved.pending
    finally:
        _cli(coordinator, "down", check=False)


@pytest.mark.requirement(
    "REQ-004", "REQ-028", "REQ-029", "REQ-030", "REQ-046", "REQ-050", "REQ-051",
    "REQ-055", "REQ-056", "REQ-224", "REQ-225",
)
def test_node_joins_runs_restarts_and_drains_over_tcp(tmp_path):
    coordinator, node = _write_network_configs(tmp_path)
    _cli(coordinator, "up")
    try:
        assert _status(coordinator)["workers"] == []
        _cli(node, "up")
        try:
            deadline = time.monotonic() + 15.0
            remote = None
            while time.monotonic() < deadline:
                workers = _status(coordinator)["workers"]
                remote = next(
                    (
                        worker for worker in workers
                        if worker["worker_id"] == "remote/cpu-0"
                        and worker["ready"]
                    ),
                    None,
                )
                if remote is not None:
                    break
                time.sleep(0.05)
            assert remote is not None

            # The node supervisor owns desired device state. An abrupt worker
            # loss creates a fresh instance with the same logical name, and
            # the coordinator advances the lease generation rather than
            # permanently starving that device from the pool.
            old_process_id = remote["process_id"]
            old_generation = remote["lease_generation"]
            os.kill(old_process_id, signal.SIGKILL)
            deadline = time.monotonic() + 15.0
            replacement = None
            while time.monotonic() < deadline:
                replacement = next(
                    (
                        worker
                        for worker in _status(coordinator)["workers"]
                        if worker["worker_id"] == "remote/cpu-0"
                        and worker["ready"]
                        and worker["process_id"] != old_process_id
                    ),
                    None,
                )
                if replacement is not None:
                    break
                time.sleep(0.05)
            assert replacement is not None
            assert replacement["lease_generation"] > old_generation

            model = make_toy_model()
            sampler = UniDimSliceSampler(num_slices=2)
            distributed = DistributedNestedSampler(
                model=model,
                coordinator_port=load_runtime_config(
                    coordinator
                ).network.port,
                root_allocation_degree=3,
                delta_K=3,
                max_samples=12,
                initial_capacity=6,
                sampler=sampler,
            )
            checkpoint = distributed.run_until_goal(
                lambda state: int(state.goal_loop_iter) >= 1,
                depth_cond=DepthCondition(dlogZ=jnp.asarray(0.5)),
                key=jax.random.PRNGKey(77),
            )
            assert not checkpoint.pending
            assert int(checkpoint.state.num_samples) > 3

            # Removing the only node is an operational pause, not a failed
            # scientific run. Keep the same thread and checkpoint alive beyond
            # its coordinator-health timeout, then let a fresh node instance
            # register and consume the coordinator's queued work.
            slow_sampler = UniDimSliceSampler(num_slices=100)
            starved = DistributedNestedSampler(
                model=model,
                coordinator_port=load_runtime_config(
                    coordinator
                ).network.port,
                root_allocation_degree=3,
                delta_K=3,
                max_samples=60,
                initial_capacity=12,
                sampler=slow_sampler,
                receive_timeout_s=0.1,
            )
            outcome = {}

            def run_while_capacity_changes():
                try:
                    outcome["checkpoint"] = starved.run_until_goal(
                        lambda state: int(state.goal_loop_iter) >= 3,
                        depth_cond=DepthCondition(
                            dlogZ=jnp.asarray(0.5)
                        ),
                        key=jax.random.PRNGKey(78),
                    )
                except BaseException as exc:  # noqa: BLE001
                    outcome["error"] = exc

            science = threading.Thread(
                target=run_while_capacity_changes,
                name="jaxns-starvation-test",
            )
            science.start()
            deadline = time.monotonic() + 15.0
            busy = False
            while time.monotonic() < deadline and not busy:
                busy = any(
                    worker["worker_id"] == "remote/cpu-0"
                    and worker["busy"]
                    for worker in _status(coordinator)["workers"]
                )
                if not busy:
                    time.sleep(0.02)
            assert busy, "Scientific work never reached the only remote node."

            stopped = _cli(node, "down", check=False)
            assert stopped.returncode == 0, stopped.stderr
            # This exceeds receive_timeout_s by a wide margin. The old path
            # raised here; the new path must retain and wait on queued tasks.
            time.sleep(0.5)
            assert science.is_alive()
            _cli(node, "up")
            science.join(timeout=45.0)
            assert not science.is_alive()
            assert "error" not in outcome
            recovered = outcome["checkpoint"]
            assert not recovered.pending
            assert int(recovered.state.goal_loop_iter) >= 3
        finally:
            stopped = _cli(node, "down", check=False)
            assert stopped.returncode == 0, stopped.stderr

        deadline = time.monotonic() + 5.0
        state = None
        while time.monotonic() < deadline:
            workers = _status(coordinator)["workers"]
            state = next(
                worker["state"]
                for worker in workers
                if worker["worker_id"] == "remote/cpu-0"
            )
            if state == "dropped":
                break
            time.sleep(0.05)
        assert state == "dropped"

    finally:
        stopped = _cli(coordinator, "down", check=False)
        assert stopped.returncode == 0, stopped.stderr


@pytest.mark.requirement("REQ-039", "REQ-040", "REQ-102", "REQ-105", "REQ-161", "REQ-262")
def test_gradient_and_population_samplers_run_on_real_workers(tmp_path):
    """The registered sampler and frozen request geometry survive transport."""
    from cicd.tests.test_core import TwoDimensionalModel
    from jaxns.constrained_sampler import ReflectionSampler

    config_path = tmp_path / "gradient-workers.toml"
    _write_batch_config(config_path)
    started = _cli(config_path, "up", check=False)
    assert started.returncode == 0, started.stderr
    try:
        for kernel in (
            UniDimSliceSampler(4),
            UniDimSliceSampler(3, use_exact_hessian=True),
            ReflectionSampler(num_cycles=3, num_bounces=2),
            ReflectionSampler(
                num_cycles=3, num_bounces=2, coordinate_slices=False,
                adapt_step_size=False, adapt_velocity=False,
            ),
        ):
            runner = DistributedNestedSampler(
                model=TwoDimensionalModel(),
                coordinator_port=load_runtime_config(config_path).network.port,
                root_allocation_degree=6, max_samples=18, sampler=kernel,
                allocation_target={"uniform": 1., "evidence_improving": 1.},
                collect_phantom_samples=True,
            )
            state = runner.run_until_goal(
                lambda s: int(s.goal_loop_iter) >= 1,
                depth_cond=DepthCondition(dlogZ=jnp.asarray(.01)),
                key=jax.random.PRNGKey(315),
            ).state
            n = int(state.num_samples)
            assert n > 6
            children = state.samples.phantom_samples.valid_mask[:n]
            assert bool(jnp.any(children))
            assert bool(jnp.all(jnp.where(children, state.samples.log_likelihoods[:n] >
                                          state.samples.log_L_constraints[:n], True)))
            if kernel.covariance_refresh() is not None:
                assert int(state.covariance_data.num_updates) >= 1
            if kernel.initialise_reflection(2) is not None:
                assert int(state.reflection_tuning.num_chains) == int(jnp.sum(children))
                assert int(state.reflection_tuning.count.sum()) == 3 * int(jnp.sum(children))
            else:
                assert state.reflection_tuning is None
    finally:
        _cli(config_path, "down")


@pytest.mark.requirement("REQ-033", "REQ-038", "REQ-056")
def test_worker_likelihood_batch_uses_local_configuration(tmp_path):
    path = tmp_path / "worker.toml"
    _write_batch_config(path)
    text = path.read_text()
    path.write_text(text + "likelihood_batch_size = 1\n")
    worker, = load_runtime_config(path).workers
    assert worker.batch_size == 2 and worker.likelihood_batch_size == 1
    path.write_text(text.replace("batch_size = 2", "likelihood_batch_size = 7"))
    worker, = load_runtime_config(path).workers
    assert worker.batch_size == worker.likelihood_batch_size == 7
    for invalid in ("0", "true", "-2", "3.5"):
        path.write_text(text + f"likelihood_batch_size = {invalid}\n")
        with pytest.raises(ValueError, match="likelihood_batch_size"):
            load_runtime_config(path)


@pytest.mark.requirement(
    "REQ-037", "REQ-038", "REQ-039", "REQ-046", "REQ-048", "REQ-049", "REQ-050",
    "REQ-054", "REQ-056", "REQ-222", "REQ-224",
)
def test_partial_result_refills_and_requeues_only_unfinished_tasks():
    supervisor = object.__new__(Supervisor)
    session = SessionRecord("s", "registration", b"model", b"client")
    supervisor.sessions = {"s": session}
    worker = WorkerRecord(WorkerConfig("cpu", "0", 2), None, None, b"worker")
    worker.registered.add("s")
    sent = []
    supervisor._send = lambda *frames, **kwargs: sent.append(frames)
    for i in range(4):
        group = "a" if i < 3 else "b"
        session.tasks[i] = TaskRecord(i, group, SAMPLE, str(i), bytes([i]))
    session.queue.extend((2, 3))
    supervisor._assign(worker, session, (session.tasks[0], session.tasks[1]), ())
    first = worker.assignment_id
    deadline_start = worker.started_s
    result = {"session_id": "s", "task_ids": [1], "assignment_id": first}
    supervisor._complete_tasks(worker, result, [b"one"])
    assert sent[1][0] == b"client" and sent[1][-1] == b"one"
    assert decode_header(sent[2][1])["task_ids"] == [0, 2]
    assert sent[2][2:] == (bytes([2]),)
    assert worker.partial_results == worker.refilled_lanes == 1
    assert worker.started_s == deadline_start
    second = worker.assignment_id
    assert second != first
    supervisor._complete_tasks(worker, result, [b"stale"])
    assert len(sent) == 3
    assert session.tasks[1].result_payload == b"one"
    # A new direction context cannot replace a slot in this residency.
    supervisor._complete_tasks(
        worker, {"session_id": "s", "task_ids": [2], "assignment_id": second}, [b"two"],
    )
    assert decode_header(sent[-1][1])["task_ids"] == [0]
    assert sent[-1][2:] == (b"",)
    supervisor._requeue(worker)
    assert list(session.queue) == [0, 3]
    assert [session.tasks[i].state for i in (1, 2)] == ["completed", "completed"]
    supervisor._replay_completed(session, (session.tasks[1], session.tasks[2]))
    assert [frame[-1] for frame in sent[-2:]] == [b"one", b"two"]


@pytest.mark.requirement(
    "REQ-033", "REQ-038", "REQ-039", "REQ-040", "REQ-046", "REQ-049", "REQ-056",
    "REQ-106", "REQ-107", "REQ-108", "REQ-222",
)
def test_streamed_chains(tmp_path):
    from cicd.tests.test_core import TwoDimensionalModel
    from jaxns.constrained_sampler import ReflectionSampler
    from jaxns.sampling.batching import sample_request

    path = tmp_path / "stream.toml"
    _write_batch_config(path)
    path.write_text(path.read_text().replace("distributed-batch-test", "stream-slots")
                    + "likelihood_batch_size = 1\n")
    model = TwoDimensionalModel()
    # One tight contour outlives the first loose chain. Subsequent requests
    # must inherit neither its history nor the previous occupant's key.
    tasks = tuple(
        (i, ConstrainedSampleRequest(
            keys=jax.random.split(jax.random.PRNGKey(i + 12), 1),
            valid=jnp.ones(1, bool), from_root=jnp.zeros(1, bool),
            log_L_constraints=jnp.asarray([threshold]),
            seed_points=SeedPoint(jnp.asarray([[0.3, 0.7]]), jnp.zeros(1)),
        ))
        for i, threshold in enumerate([-1e-12, -2., -2., -0.2, -0.1, -0.02])
    )
    started = _cli(path, "up", check=False)
    assert started.returncode == 0, started.stderr
    try:
        kernels = (
            UniDimSliceSampler(5, 4),
            UniDimSliceSampler(5, 4, use_exact_hessian=True),
            ReflectionSampler(5, num_bounces=2, num_phantom_samples=4, adapt_step_size=False),
        )
        with SupervisorClient.from_config(path) as client:
            for number, sampler in enumerate(kernels):
                sid = f"stream-{number}"
                client.register(sid, WorkerSession(model, sampler, (), None))
                before = client.status()["workers"][0]
                assert before["likelihood_batch_size"] == 1
                # Vary tail lengths on the same device. A one-task tail
                # must not trigger a separate device program.
                if number == 0:
                    points = jnp.asarray([[0.5, 0.5]])
                    for ids in ((101, 102), (103,)):
                        client.evaluate_many(sid, tuple(
                            (i, LikelihoodRequest(points)) for i in ids
                        ))
                        group = client.receive_group(sid, timeout_s=30)
                        assert tuple(i for i, _ in group) == ids
                        for i, result in group:
                            np.testing.assert_allclose(result.log_likelihoods, [-0.08])
                            client.acknowledge(sid, i)
                        compile_s = client.status()["workers"][0]["compile_s"]
                        if len(ids) == 2:
                            full_compile_s = compile_s
                        else:
                            assert compile_s == full_compile_s
                client.submit_many(sid, tasks)
                received = {}
                first = client.receive_group(sid, timeout_s=40)
                assert [i for i, _ in first] == [1]
                received.update(first)
                while len(received) < len(tasks):
                    group = client.receive_group(sid, timeout_s=40)
                    assert received.keys().isdisjoint(i for i, _ in group)
                    received.update(group)
                after = client.status()["workers"][0]
                assert after["refilled_lanes"] > before["refilled_lanes"]
                assert after["partial_results"] > before["partial_results"]
                reference = jax.jit(lambda r, s=sampler: sample_request(s, r, model=model))
                for i, request in tasks:
                    expected = reference(request)
                    for a, b in zip(jax.tree.leaves(received[i]), jax.tree.leaves(expected), strict=True):
                        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)
                    client.acknowledge(sid, i)
                client.release(sid)
    finally:
        _cli(path, "down", check=False)
