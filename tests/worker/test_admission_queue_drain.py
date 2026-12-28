"""Regression tests for draining and coalescing queued worker admissions."""

import ast
import pathlib
import queue as queue_mod
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch


_WORKER_PATH = (
    pathlib.Path(__file__).resolve().parents[2]
    / "batchgen"
    / "worker"
    / "engine"
    / "batchgen_worker.py"
)


def _load_poll_admissions(dist_mock):
    source = _WORKER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    method = next(
        node
        for cls in tree.body
        if isinstance(cls, ast.ClassDef) and cls.name == "BatchGenWorker"
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "_poll_admissions"
    )
    mod = ast.Module(body=[method], type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = {
        "queue_mod": queue_mod,
        "torch": torch,
        "dist": dist_mock,
        "LegacyInferenceDeprecated": RuntimeError,
    }
    exec(compile(mod, str(_WORKER_PATH), "exec"), ns)
    return ns["_poll_admissions"]


def _make_dist_mock():
    broadcast_objects = []

    def _broadcast_object_list(container, src=0):
        broadcast_objects.append(list(container))

    return (
        NS(
            broadcast=Mock(),
            broadcast_object_list=Mock(side_effect=_broadcast_object_list),
        ),
        broadcast_objects,
    )


def _make_worker(q, *, rank=0, take_side_effect=None):
    lifecycle = NS(shutdown_requested=False)
    lifecycle.set_shutdown_requested = lambda v: setattr(lifecycle, "shutdown_requested", bool(v))
    taken = []

    def _take(msg):
        taken.append(msg)
        if take_side_effect is not None:
            return take_side_effect(msg)
        return msg.get("type") == "admit"

    worker = NS(
        rank=rank,
        torch_device="cpu",
        _admission_queue=q,
        _worker_lifecycle_engine=lifecycle,
        _QUEUE_MESSAGE_TYPES=("admit", "debug_state"),
        _take_queue_message=Mock(side_effect=_take),
    )
    return worker, taken


def test_poll_admissions_drains_and_coalesces_burst_admit_messages():
    dist_mock, _ = _make_dist_mock()
    poll = _load_poll_admissions(dist_mock)

    q = queue_mod.Queue()
    original_msgs = [
        {"type": "admit", "entries": [{"request_id": f"r{i}"}]} for i in range(1, 6)
    ]
    for m in original_msgs:
        q.put(m)

    worker, taken = _make_worker(q)
    assert poll(worker) is True
    assert q.empty()
    assert len(taken) == 1
    assert taken[0] == {
        "type": "admit",
        "entries": [{"request_id": f"r{i}"} for i in range(1, 6)],
    }
    # Original queued dicts must not be mutated in place.
    assert [len(m["entries"]) for m in original_msgs] == [1, 1, 1, 1, 1]
    dist_mock.broadcast_object_list.assert_called_once()


def test_poll_admissions_preserves_order_across_debug_state_boundaries():
    dist_mock, _ = _make_dist_mock()
    poll = _load_poll_admissions(dist_mock)

    q = queue_mod.Queue()
    q.put({"type": "admit", "entries": [{"request_id": "a1"}]})
    q.put({"type": "admit", "entries": [{"request_id": "a2"}]})
    q.put({"type": "debug_state", "state": {"k": 1}})
    q.put({"type": "admit", "entries": [{"request_id": "a3"}]})
    q.put({"type": "admit", "entries": [{"request_id": "a4"}]})

    worker, taken = _make_worker(q)
    assert poll(worker) is True
    assert taken == [
        {"type": "admit", "entries": [{"request_id": "a1"}, {"request_id": "a2"}]},
        {"type": "debug_state", "state": {"k": 1}},
        {"type": "admit", "entries": [{"request_id": "a3"}, {"request_id": "a4"}]},
    ]


def test_poll_admissions_debug_state_only_returns_false():
    dist_mock, _ = _make_dist_mock()
    poll = _load_poll_admissions(dist_mock)

    q = queue_mod.Queue()
    q.put({"type": "debug_state", "state": {"flag": True}})

    worker, taken = _make_worker(q)
    assert poll(worker) is False
    assert taken == [{"type": "debug_state", "state": {"flag": True}}]


def test_poll_admissions_shutdown_sentinel_stops_drain_and_delivers_prior():
    dist_mock, _ = _make_dist_mock()
    poll = _load_poll_admissions(dist_mock)

    q = queue_mod.Queue()
    q.put({"type": "admit", "entries": [{"request_id": "before_1"}]})
    q.put({"type": "admit", "entries": [{"request_id": "before_2"}]})
    q.put(None)
    q.put({"type": "admit", "entries": [{"request_id": "after_shutdown"}]})

    worker, taken = _make_worker(q)
    assert poll(worker) is True
    assert worker._worker_lifecycle_engine.shutdown_requested is True
    assert taken == [
        {"type": "admit", "entries": [{"request_id": "before_1"}, {"request_id": "before_2"}]}
    ]
    # Sentinel terminated the drain loop before consuming messages after it.
    assert q.get_nowait()["entries"][0]["request_id"] == "after_shutdown"


def test_poll_admissions_empty_queue_skips_payload_broadcast():
    dist_mock, _ = _make_dist_mock()
    poll = _load_poll_admissions(dist_mock)

    q = queue_mod.Queue()
    worker, taken = _make_worker(q)
    assert poll(worker) is False
    assert taken == []
    dist_mock.broadcast.assert_called_once()
    dist_mock.broadcast_object_list.assert_not_called()


def test_poll_admissions_non_rank0_receives_broadcast_message_list():
    payload = [
        {"type": "admit", "entries": [{"request_id": "r1"}, {"request_id": "r2"}]},
        {"type": "debug_state", "state": {"x": 2}},
    ]

    def _broadcast_status(tensor, src=0):
        tensor[0] = 1
        tensor[1] = 0

    def _broadcast_payload(container, src=0):
        container[0] = payload

    dist_mock = NS(
        broadcast=Mock(side_effect=_broadcast_status),
        broadcast_object_list=Mock(side_effect=_broadcast_payload),
    )
    poll = _load_poll_admissions(dist_mock)
    worker, taken = _make_worker(None, rank=1)
    assert poll(worker) is True
    assert taken == payload


def test_generate_idle_wakeup_drains_remaining_admissions_before_prefill():
    source = _WORKER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    gen = next(
        node
        for cls in tree.body
        if isinstance(cls, ast.ClassDef) and cls.name == "BatchGenWorker"
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "generate"
    )
    poll_calls = [
        node.lineno
        for node in ast.walk(gen)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_poll_admissions"
    ]
    take_calls = [
        node.lineno
        for node in ast.walk(gen)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_take_queue_message"
    ]
    assert len(take_calls) == 1
    # Must poll admissions after the idle wakeup _take_queue_message before prefill.
    assert any(line > take_calls[0] for line in poll_calls)
