import ast
from dataclasses import FrozenInstanceError, fields
from inspect import signature
from pathlib import Path
from types import SimpleNamespace
from typing import get_type_hints
from unittest.mock import Mock

import pytest

from batchgen.worker import decode_engine
from batchgen.worker.decode_engine import (
    DecodeRoundDeps,
    DecodeRoundPrepOutcome,
    prepare_decode_round,
)
from batchgen.worker.gpu_residency import GpuResidencySet
from tests.worker.test_decode_round_deps import make_deps

_ENGINE_SOURCE = Path(decode_engine.__file__).resolve()


def _run_decoupled_gpu_decode_ast():
    tree = ast.parse(_ENGINE_SOURCE.read_text(), filename=str(_ENGINE_SOURCE))
    return next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "run_decoupled_gpu_decode"
    )


class RecordingMap(dict):
    def __init__(self, rows, trace):
        super().__init__(rows)
        self.trace = trace

    def get(self, local_idx):
        self.trace.append(("lookup", local_idx))
        return super().get(local_idx)


class RecordingResidency(GpuResidencySet):
    def __init__(self, resident_uuids, trace):
        super().__init__()
        for uuid in resident_uuids:
            super().mark_resident(uuid)
        self.trace = trace

    def __contains__(self, uuid):
        self.trace.append(("contains", uuid))
        return super().__contains__(uuid)

    def mark_resident(self, uuid):
        self.trace.append(("mark", uuid))
        super().mark_resident(uuid)


def normal_rows(trace):
    return (
        [7, 2, 9, 1, 4],
        RecordingMap({7: "fresh", 2: "resident", 1: "", 4: "fresh"}, trace),
        RecordingResidency(["resident"], trace),
    )


NORMAL_ROW_TRACE = [
    ("lookup", 7),
    ("contains", "fresh"),
    ("mark", "fresh"),
    ("lookup", 2),
    ("contains", "resident"),
    ("lookup", 9),
    ("lookup", 1),
    ("lookup", 4),
    ("contains", "fresh"),
]


def test_prepare_decode_round_contract_and_ordered_row_validation():
    parameters = signature(prepare_decode_round).parameters
    assert tuple(parameters) == ("deps", "batch")
    assert get_type_hints(prepare_decode_round) == {
        "deps": DecodeRoundDeps,
        "batch": list[int],
        "return": DecodeRoundPrepOutcome,
    }
    assert [field.name for field in fields(DecodeRoundPrepOutcome)] == [
        "pending_async_task",
        "pending_load_uuids",
        "pending_load_local",
        "pending_load_global",
    ]
    assert get_type_hints(DecodeRoundPrepOutcome) == {
        "pending_async_task": object | None,
        "pending_load_uuids": list[str],
        "pending_load_local": list[int],
        "pending_load_global": list[int],
    }

    trace = []
    batch, mapping, owner = normal_rows(trace)
    deps = make_deps(
        seq_table=SimpleNamespace(local_to_uuid=mapping),
        kv_state=SimpleNamespace(sequences_with_gpu_kv=owner),
    )
    first = prepare_decode_round(deps, batch=batch)
    assert trace == NORMAL_ROW_TRACE
    assert set(owner) == {"resident", "fresh"}
    second = prepare_decode_round(deps, batch=[])

    lists = []
    for outcome in (first, second):
        assert isinstance(outcome, DecodeRoundPrepOutcome)
        assert outcome.pending_async_task is None
        lists.extend((
            outcome.pending_load_uuids, outcome.pending_load_local, outcome.pending_load_global,
        ))
    assert all(type(value) is list and value == [] for value in lists)
    assert len({id(value) for value in lists}) == 6
    with pytest.raises(FrozenInstanceError):
        first.pending_async_task = object()


COUNTER_DEFAULTS = {
    "cumulative_decode_iterations": 0,
    "cumulative_decode_boundaries": 0,
    "cumulative_boundary_ms": 0.0,
    "cumulative_forward_ms": 0.0,
}


class RecordingDecodeState(SimpleNamespace):
    """Single-writer decode_state fake tracing counter reads and stores."""

    def __getattribute__(self, name):
        if name in COUNTER_DEFAULTS:
            self.trace.append(("read", name))
        return super().__getattribute__(name)

    def __setattr__(self, name, value):
        if name in COUNTER_DEFAULTS or name == "step_counters":
            self.trace.append(("store", name, value))
        super().__setattr__(name, value)

    def update_batch_sizing(self, *, tokens_unread):
        self.trace.append(("store", "tokens_unread", tokens_unread))
        super().__setattr__("decode_tokens_unread", tokens_unread)

    def publish_step_counters(self, counters):
        self.step_counters = counters

    def set_cumulative_iterations(self, iterations):
        self.cumulative_decode_iterations = iterations

    def record_boundary_timing(self, elapsed_ms):
        self.cumulative_boundary_ms += float(elapsed_ms)
        self.cumulative_decode_boundaries += 1

    def add_forward_time(self, elapsed_ms):
        self.cumulative_forward_ms += float(elapsed_ms)

    def invalidate_metadata_cache(self):
        self.decode_metadata_batch_key = None
        self.decode_metadata_cpu_seqlens = None


class RecordingSeqTable(SimpleNamespace):
    def __getattribute__(self, name):
        if name == "local_to_uuid":
            self.trace.append(("read", "local_to_uuid"))
        return super().__getattribute__(name)


class RecordingKVState(SimpleNamespace):
    def __getattribute__(self, name):
        if name == "sequences_with_gpu_kv":
            self.trace.append(("read", "sequences_with_gpu_kv"))
        return super().__getattribute__(name)


class EntrySentinel(Exception):
    pass


@pytest.fixture
def round_entry(monkeypatch):
    from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel

    trace = []
    stop_at_watchdog = EntrySentinel()
    step_counters = object()
    async_dma = DecodeRoundAsyncChannel()
    decode_state = RecordingDecodeState(
        trace=trace,
        decode_tokens_unread=True,
        step_counters=None,
        **COUNTER_DEFAULTS,
    )
    entry = SimpleNamespace(
        trace=trace, decode_state=decode_state, async_dma=async_dma,
        stop_at_watchdog=stop_at_watchdog,
        step_counters=step_counters, binder_error=None, cuda_available=False,
    )

    def bind(deps, *args):
        trace.append(("binder",))
        if entry.binder_error is not None:
            raise entry.binder_error

    def prepare(deps, *, batch):
        trace.append(("prepare",))
        assert deps is entry.deps
        assert batch is entry.batch
        entry.prep_outcome = prepare_decode_round(deps, batch=batch)
        return entry.prep_outcome

    def is_available():
        trace.append(("cuda_available",))
        return entry.cuda_available

    def mem_get_info(device):
        trace.append(("mem_get_info", device))
        return 12, 16

    def observe(deps, **kwargs):
        assert deps is entry.deps
        trace.append(("observability",))
        entry.obs_inputs = kwargs
        assert vars(decode_state)["decode_tokens_unread"] is True
        return Mock(step_counters=step_counters)

    monkeypatch.setattr(decode_engine, "bind_decode_entry_model_state", bind)
    monkeypatch.setattr(decode_engine, "prepare_decode_round", prepare)
    monkeypatch.setattr(decode_engine, "initialize_decode_round_observability", observe)
    monkeypatch.setattr(
        decode_engine, "decode_profile_capture_state",
        lambda deps: Mock(log_suffix=""),
    )
    monkeypatch.setattr(
        decode_engine, "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(is_available=is_available, mem_get_info=mem_get_info)
        ),
    )

    def run(batch, mapping, owner):
        entry.batch, entry.mapping, entry.owner = batch, mapping, owner
        deps = make_deps(
            decode_state=decode_state,
            async_dma=async_dma,
            seq_table=RecordingSeqTable(trace=trace, local_to_uuid=mapping),
            kv_state=RecordingKVState(
                trace=trace,
                gpu_paged_kv_cache_manager=object(),
                sequences_with_gpu_kv=owner,
            ),
            lifecycle=SimpleNamespace(
                enable_decode_watchdog=Mock(side_effect=stop_at_watchdog),
            ),
        )
        entry.deps = deps
        decode_engine.run_decoupled_gpu_decode(
            deps, ["unrelated-decode-uuid"], batch, object(),
        )

    entry.run = run
    return entry


ENTRY_START = [
    ("binder",),
    ("prepare",),
    ("read", "local_to_uuid"),
    ("read", "sequences_with_gpu_kv"),
]


@pytest.mark.parametrize("cuda_available", [False, True])
def test_empty_batch_defers_device_memory_query(round_entry, cuda_available):
    class UnexpectedRowAccess:
        def get(self, local_idx):
            raise AssertionError(f"Unexpected row lookup for {local_idx!r}")

        def __contains__(self, uuid):
            raise AssertionError(f"Unexpected residency check for {uuid!r}")

        def mark_resident(self, uuid):
            raise AssertionError(f"Unexpected residency mark for {uuid!r}")

    round_entry.cuda_available = cuda_available
    with pytest.raises(EntrySentinel) as caught:
        round_entry.run([], UnexpectedRowAccess(), UnexpectedRowAccess())
    assert caught.value is round_entry.stop_at_watchdog
    assert round_entry.prep_outcome == DecodeRoundPrepOutcome(None, [], [], [])
    assert round_entry.async_dma.pending_kv_append_tasks == ()
    assert round_entry.async_dma.pending_kv_append_tensors == ()
    assert round_entry.trace == [
        *ENTRY_START,
        ("cuda_available",),
        ("observability",),
        ("store", "tokens_unread", 0),
        ("store", "step_counters", round_entry.step_counters),
    ]

    query = round_entry.obs_inputs["device_memory_query"]
    if cuda_available:
        event_count = len(round_entry.trace)
        assert query() == (12, 16)
        assert round_entry.trace[event_count:] == [("mem_get_info", "cuda:0")]
    else:
        assert query is None


@pytest.mark.parametrize("counters_present", [False, True])
def test_caller_validates_batch_before_checking_and_publishing_counters(round_entry, counters_present):
    state = vars(round_entry.decode_state)
    if counters_present:
        state.update(zip(COUNTER_DEFAULTS, (8, 2, 12.5, None)))
        expected_counters = (8, 2, 12.5, None)
    else:
        expected_counters = (0, 0, 0.0, 0.0)

    batch, mapping, owner = normal_rows(round_entry.trace)
    with pytest.raises(EntrySentinel) as caught:
        round_entry.run(batch, mapping, owner)
    assert caught.value is round_entry.stop_at_watchdog
    assert round_entry.trace == [
        *ENTRY_START,
        *NORMAL_ROW_TRACE,
        ("cuda_available",),
        ("observability",),
        ("store", "tokens_unread", 0),
        ("store", "step_counters", round_entry.step_counters),
    ]
    assert tuple(state[name] for name in COUNTER_DEFAULTS) == expected_counters
    assert state["step_counters"] is round_entry.step_counters
    assert set(owner) == {"resident", "fresh"}


def test_later_lookup_failure_preserves_published_lists_and_first_mark(round_entry):
    sentinel = EntrySentinel("lookup")
    owner = RecordingResidency([], round_entry.trace)

    def lookup(local_idx):
        round_entry.trace.append(("lookup", local_idx))
        assert round_entry.async_dma.pending_kv_append_tasks == ()
        assert round_entry.async_dma.pending_kv_append_tensors == ()
        if local_idx == 9:
            raise sentinel
        return "fresh"

    with pytest.raises(EntrySentinel) as caught:
        round_entry.run([7, 9], SimpleNamespace(get=lookup), owner)
    assert caught.value is sentinel
    assert round_entry.trace == [
        *ENTRY_START,
        ("lookup", 7),
        ("contains", "fresh"),
        ("mark", "fresh"),
        ("lookup", 9),
    ]
    assert set(owner) == {"fresh"}


def test_binder_failure_precedes_both_list_stores_and_preparation(round_entry):
    old_task, old_tensor = object(), object()
    round_entry.async_dma.record_kv_append(old_task, old_tensor)
    round_entry.binder_error = EntrySentinel("binder")

    with pytest.raises(EntrySentinel) as caught:
        round_entry.run([], object(), object())
    assert caught.value is round_entry.binder_error
    assert round_entry.async_dma.pending_kv_append_tasks == (old_task,)
    assert round_entry.async_dma.pending_kv_append_tensors == (old_tensor,)
    assert round_entry.trace == [("binder",)]


def test_caller_has_one_straight_line_preparation_at_round_entry():
    run = _run_decoupled_gpu_decode_ast()
    calls = [
        node for node in ast.walk(run)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "prepare_decode_round"
    ]
    (prep_call,) = calls
    assert any(isinstance(stmt, ast.Assign) and stmt.value is prep_call for stmt in run.body)
    assert ast.unparse(prep_call) == "prepare_decode_round(deps, batch=batch)"
