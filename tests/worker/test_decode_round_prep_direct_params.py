import ast
import functools
from dataclasses import FrozenInstanceError, fields
from inspect import Parameter, getsource, signature
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace
from typing import Mapping, get_type_hints
from unittest.mock import Mock

import pytest

from batchgen.worker import decode_engine
from batchgen.worker.decode_engine import DecodeRoundPrepOutcome, prepare_decode_round
from batchgen.worker.gpu_residency import GpuResidencySet

_WORKER_SOURCE = Path(__file__).resolve().parents[2] / "batchgen" / "batchgen_worker.py"


_ENGINE_SOURCE = Path(decode_engine.__file__).resolve()


def _run_decoupled_gpu_decode_ast():
    tree = ast.parse(_ENGINE_SOURCE.read_text(), filename=str(_ENGINE_SOURCE))
    return next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "run_decoupled_gpu_decode"
    )


def _compile_run_decoupled_gpu_decode(**overrides):
    fn_ast = _run_decoupled_gpu_decode_ast()
    mod = ast.Module(body=[fn_ast], type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = {
        "functools": functools,
        "torch": decode_engine.torch,
        "Any": object,
        "List": list,
        "DecoupledDecodeContext": decode_engine.DecoupledDecodeContext,
        "DecoupledDecodeCallbacks": decode_engine.DecoupledDecodeCallbacks,
        "DecoupledDecodeOutcome": decode_engine.DecoupledDecodeOutcome,
        "prepare_decode_round": decode_engine.prepare_decode_round,
        "initialize_decode_round_observability": decode_engine.initialize_decode_round_observability,
    }
    ns.update(overrides)
    exec(compile(mod, str(_ENGINE_SOURCE), "exec"), ns)
    raw = ns["run_decoupled_gpu_decode"]

    class _LazyCtx:
        def __init__(self, worker):
            self._w = worker
            self._req = dict(decode_engine.DecoupledDecodeContext._REQUIRED_ATTRS)
            self._opt = {f: (a, d) for f, a, d in decode_engine.DecoupledDecodeContext._OPTIONAL_ATTRS}

        def __getattr__(self, name):
            if name in self._req:
                return getattr(self._w, self._req[name])
            if name in self._opt:
                attr, default = self._opt[name]
                return getattr(self._w, attr, default)
            raise AttributeError(name)

    class _LazyCbs:
        def __init__(self, worker):
            self._w = worker
            self._methods = dict(decode_engine.DecoupledDecodeCallbacks._METHOD_ATTRS)

        def on_round_obs_ready(self, sc):
            self._w._decode_tokens_unread = False
            self._w._step_counters = sc

        def on_cohort_shutdown(self, task):
            self._w._cohort_shutdown_observed = True
            self._w._quiesce_decode_for_cohort_shutdown(task)

        def __getattr__(self, name):
            if name in self._methods:
                return getattr(self._w, self._methods[name])
            raise AttributeError(name)

    def _adapter(worker, decode_uuids, batch, new_tokens, past_key_states=None, past_value_states=None, scale_dict=None, *, profile_capture):
        return raw(
            _LazyCtx(worker), _LazyCbs(worker), decode_uuids, batch, new_tokens,
            past_key_states=past_key_states, past_value_states=past_value_states,
            scale_dict=scale_dict, profile_capture=profile_capture,
        )

    return _adapter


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
    assert tuple(parameters) == ("batch", "local_to_uuid_map", "sequences_with_gpu_kv")
    assert all(
        param.kind is Parameter.KEYWORD_ONLY and param.default is Parameter.empty
        for param in parameters.values()
    )
    assert get_type_hints(prepare_decode_round) == {
        "batch": list[int],
        "local_to_uuid_map": Mapping[int, str],
        "sequences_with_gpu_kv": GpuResidencySet,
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
    first = prepare_decode_round(
        batch=batch, local_to_uuid_map=mapping, sequences_with_gpu_kv=owner,
    )
    assert trace == NORMAL_ROW_TRACE
    assert set(owner) == {"resident", "fresh"}
    second = prepare_decode_round(
        batch=[], local_to_uuid_map=mapping, sequences_with_gpu_kv=owner,
    )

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
    "_cumulative_decode_iterations": 0,
    "_cumulative_decode_boundaries": 0,
    "_cumulative_boundary_ms": 0.0,
    "_cumulative_forward_ms": 0.0,
}
KV_APPEND_LISTS = ("_pending_kv_append_tasks", "_pending_kv_append_tensors")
PREP_WORKER_INPUTS = ("_local_to_uuid_map", "_sequences_with_gpu_kv")


class RecordingWorker(SimpleNamespace):
    def __getattribute__(self, name):
        if name in COUNTER_DEFAULTS or name in PREP_WORKER_INPUTS:
            self.trace.append(("read", name))
        return super().__getattribute__(name)

    def __setattr__(self, name, value):
        if name in COUNTER_DEFAULTS or name in KV_APPEND_LISTS or name in (
            "_decode_tokens_unread", "_step_counters",
        ):
            self.trace.append(("store", name, value))
        super().__setattr__(name, value)


class EntrySentinel(Exception):
    pass


@pytest.fixture
def round_entry(monkeypatch):
    from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel
    trace = []
    stop_at_watchdog = EntrySentinel()
    step_counters = object()
    async_dma = DecodeRoundAsyncChannel()
    worker = RecordingWorker(
        trace=trace,
        gpu_paged_kv_cache_manager=object(),
        core_engine=SimpleNamespace(),
        _graph=SimpleNamespace(cuda_graph_adapter=None),
        _async_dma=async_dma,
        _ensure_async_dma=lambda: async_dma,
        _decode_tokens_unread=True,
        _cumulative_decode_iterations=0,
        _cumulative_decode_boundaries=0,
        _cumulative_boundary_ms=0.0,
        _cumulative_forward_ms=0.0,
        rank=1,
        torch_device="cuda:0",
        model=SimpleNamespace(parameters=Mock()),
        _host_capacity_due_all_ranks=Mock(),
        _sync_decode_moe_rank_counts=Mock(),
        enable_decode_watchdog=Mock(side_effect=stop_at_watchdog),
    )
    entry = SimpleNamespace(
        trace=trace, worker=worker, async_dma=async_dma,
        stop_at_watchdog=stop_at_watchdog,
        step_counters=step_counters, binder_error=None, cuda_available=False,
    )

    def bind(*args):
        trace.append(("binder",))
        if entry.binder_error is not None:
            raise entry.binder_error

    def prepare(**kwargs):
        trace.append(("prepare",))
        assert kwargs["batch"] is worker.global_batch
        assert kwargs["local_to_uuid_map"] is vars(worker)["_local_to_uuid_map"]
        assert kwargs["sequences_with_gpu_kv"] is vars(worker)["_sequences_with_gpu_kv"]
        entry.prep_outcome = prepare_decode_round(**kwargs)
        return entry.prep_outcome

    def is_available():
        trace.append(("cuda_available",))
        return entry.cuda_available

    def mem_get_info(device):
        trace.append(("mem_get_info", device))
        return 12, 16

    def observe(**kwargs):
        trace.append(("observability",))
        entry.obs_inputs = kwargs
        assert worker._decode_tokens_unread is True
        return Mock(step_counters=step_counters)

    def run(batch, mapping, owner):
        worker.global_batch = batch
        worker._local_to_uuid_map = mapping
        worker._sequences_with_gpu_kv = owner
        worker._bind_decode_entry_model_state = bind
        worker._read_decode_step_graph = Mock()
        run_fn = _compile_run_decoupled_gpu_decode(
            prepare_decode_round=prepare,
            initialize_decode_round_observability=observe,
            torch=SimpleNamespace(
                cuda=SimpleNamespace(is_available=is_available, mem_get_info=mem_get_info)
            ),
        )
        run_fn(
            worker, ["unrelated-decode-uuid"], batch, object(), profile_capture=object(),
        )

    entry.run = run
    return entry


ENTRY_START = [
    ("binder",),
    ("read", "_local_to_uuid_map"),
    ("read", "_sequences_with_gpu_kv"),
    ("prepare",),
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
        *(("read", name) for name in COUNTER_DEFAULTS),
        ("observability",),
        ("store", "_decode_tokens_unread", False),
        ("store", "_step_counters", round_entry.step_counters),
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
    worker_state = vars(round_entry.worker)
    if counters_present:
        worker_state.update(zip(COUNTER_DEFAULTS, (8, 2, 12.5, None)))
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
        *(("read", name) for name in COUNTER_DEFAULTS),
        ("observability",),
        ("store", "_decode_tokens_unread", False),
        ("store", "_step_counters", round_entry.step_counters),
    ]
    assert tuple(worker_state[name] for name in COUNTER_DEFAULTS) == expected_counters
    assert tuple(round_entry.obs_inputs[name[1:]] for name in COUNTER_DEFAULTS) == expected_counters
    assert worker_state["_step_counters"] is round_entry.step_counters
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


def assert_statements_match(statements, expected_source):
    expected = ast.parse(dedent(expected_source)).body
    assert [ast.dump(stmt) for stmt in statements] == [ast.dump(stmt) for stmt in expected]


def test_prepare_decode_round_matches_moved_statements():
    helper, = ast.parse(getsource(prepare_decode_round)).body
    assert_statements_match(helper.body, """
        pending_async_task = None
        pending_load_uuids = []
        pending_load_local = []
        pending_load_global = []
        for local_idx in batch:
            uuid = local_to_uuid_map.get(local_idx)
            if uuid and uuid not in sequences_with_gpu_kv:
                sequences_with_gpu_kv.mark_resident(uuid)
        return DecodeRoundPrepOutcome(
            pending_async_task=pending_async_task,
            pending_load_uuids=pending_load_uuids,
            pending_load_local=pending_load_local,
            pending_load_global=pending_load_global,
        )
    """)


def test_caller_has_one_straight_line_preparation_at_round_entry():
    run = _run_decoupled_gpu_decode_ast()
    prep_call, = (
        node for node in ast.walk(run)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "prepare_decode_round"
    )
    prep_index, = (
        index for index, stmt in enumerate(run.body)
        if isinstance(stmt, ast.Assign) and stmt.value is prep_call
    )
    assert_statements_match(run.body[prep_index - 6:prep_index + 13], """
        gpu_manager = ctx.gpu_paged_kv_cache_manager
        if gpu_manager is None:
            gpu_manager = getattr(ctx.core_engine, "gpu_paged_kv_manager", None)
        worker_view = getattr(ctx.core_engine, "host_paged_kv_worker_view", None)
        cbs.bind_decode_entry_model_state(
            gpu_manager, worker_view, scale_dict, past_key_states, past_value_states, batch,
        )
        async_dma = cbs.ensure_async_dma()
        async_dma.reset_round()
        _prep_out = prepare_decode_round(
            batch=batch,
            local_to_uuid_map=ctx.local_to_uuid_map,
            sequences_with_gpu_kv=ctx.sequences_with_gpu_kv,
        )
        pending_async_task = _prep_out.pending_async_task
        pending_load_uuids = _prep_out.pending_load_uuids
        pending_load_local = _prep_out.pending_load_local
        pending_load_global = _prep_out.pending_load_global
        _dev_mem_query = (
            functools.partial(torch.cuda.mem_get_info, ctx.torch_device)
            if torch.cuda.is_available()
            else None
        )
        cumulative_decode_iterations = ctx.cumulative_decode_iterations
        cumulative_decode_boundaries = ctx.cumulative_decode_boundaries
        cumulative_boundary_ms = ctx.cumulative_boundary_ms
        cumulative_forward_ms = ctx.cumulative_forward_ms
        _obs_out = initialize_decode_round_observability(
            rank=ctx.rank,
            batch=batch,
            global_batch=ctx.global_batch,
            cumulative_decode_iterations=cumulative_decode_iterations,
            cumulative_decode_boundaries=cumulative_decode_boundaries,
            cumulative_boundary_ms=cumulative_boundary_ms,
            cumulative_forward_ms=cumulative_forward_ms,
            host_capacity_due_all_ranks=cbs.host_capacity_due_all_ranks,
            sync_decode_moe_rank_counts=cbs.sync_decode_moe_rank_counts,
            model_parameters=ctx.model.parameters,
            torch_device=ctx.torch_device,
            device_memory_query=_dev_mem_query,
            step_counters=ctx.step_counters,
            probe=ctx.criticality_probe,
            probe_adapter=ctx.graph.cuda_graph_adapter,
            probe_round_request=ctx.criticality_probe_request,
            read_decode_step_graph=cbs.read_decode_step_graph,
        )
        cbs.on_round_obs_ready(_obs_out.step_counters)
        local_iteration = _obs_out.local_iteration
    """)
