"""JAX-free framing constants for local IPC and cluster TCP."""

from __future__ import annotations

import json

PROTOCOL_VERSION = 7
MAX_HEADER_BYTES = 65_536
# Each routing entry has a decimal task ID and two strings. A 64-bit ID,
# operation and 64-character direction fingerprint fit in 100 bytes. Roots
# use the much shorter "evaluate" tag in place of the fingerprint.
SAMPLES_PER_MESSAGE = 512
ROOTS_PER_MESSAGE = 1024
ROLE = "role"
PING = "ping"
STATUS = "status"
SHUTDOWN = "shutdown"
READY = "ready"
REGISTER = "register"
REGISTERED = "registered"
RELEASE = "release"
RELEASED = "released"
TASK = "task"
RESULT = "result"
SAMPLE = "sample"
EVALUATE = "evaluate"
ACK = "ack"
CAPACITY = "capacity"
ERROR = "error"
STOP = "stop"
STOPPED = "stopped"
LEASED = "leased"
HEARTBEAT = "heartbeat"
HEARTBEAT_ACK = "heartbeat_ack"
DRAIN = "drain"
DRAINED = "drained"
NODE_STOPPED = "node_stopped"
NODE_STATUS = "node_status"
NODE_HEARTBEAT = "node_heartbeat"
NODE_HEARTBEAT_ACK = "node_heartbeat_ack"
NODE_RESTARTED = "node_restarted"


def encode_header(command: str, **fields) -> bytes:
    """Encode one small routing header without importing scientific code."""
    return json.dumps(
        {
            "protocol": PROTOCOL_VERSION,
            "command": command,
            **fields,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def decode_header(value: bytes) -> dict[str, object]:
    """Decode and validate one routing header."""
    if len(value) > MAX_HEADER_BYTES:
        raise ValueError("Runtime protocol header exceeds 65,536 bytes.")
    try:
        header = json.loads(value.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid runtime protocol header.") from exc
    if type(header) is not dict:
        raise ValueError("Runtime protocol header must be an object.")
    if header.get("protocol") != PROTOCOL_VERSION:
        raise ValueError("Unsupported runtime protocol version.")
    if type(header.get("command")) is not str:
        raise ValueError("Runtime protocol command is missing.")
    return header


def encode_status(command: str, *, workers: list[dict], **fields) -> tuple[bytes, bytes]:
    """Keep the usual header for small pools and move large worker lists to JSON data."""
    header = encode_header(command, workers=workers, **fields)
    if len(header) <= MAX_HEADER_BYTES:
        return header, b""
    return (
        encode_header(command, worker_count=len(workers), **fields),
        json.dumps(workers, separators=(",", ":")).encode("utf-8"),
    )


def decode_status(header: dict[str, object], payload: bytes) -> dict[str, object]:
    """Restore one status snapshot after the bounded routing header was checked."""
    if "worker_count" not in header:
        return header
    count = header["worker_count"]
    workers = json.loads(payload.decode("utf-8"))
    if (
        type(count) is not int or type(workers) is not list
        or len(workers) != count or any(type(row) is not dict for row in workers)
    ):
        raise ValueError("Invalid worker status payload.")
    snapshot = header.copy()
    del snapshot["worker_count"]
    snapshot["workers"] = workers
    return snapshot
