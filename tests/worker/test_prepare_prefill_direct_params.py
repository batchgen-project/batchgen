"""CPU checks for explicit preparation inputs and deferred worker bindings."""

import ast
from operator import attrgetter
from types import SimpleNamespace
from typing import List

import pytest

from batchgen.sequence import SequenceStatus
from batchgen.worker.prefill import (
    PREFILL_CAP_SCHEDULING_POOL_EMPTY,
    PrefillAdmissionStalled,
    PrefillWaveCapRecord,
    record_prefill_binding_cap,
)
from tests.prefill_source import load_prepare_prefill
from tests.worker_method_source import (
    WORKER_SOURCE,
    load_worker_methods,
    prefill_engine_method_node,
)


DATA_INPUTS = [
    "core_engine",
    "enable_host_kv_eviction",
    "enable_prefix_cache",
    "global_batch",
    "local_rank",
    "prefix_cache_coordinator",
    "prefix_cache_debug_stats",
    "prefix_cache_runtime_config",
    "rank",
    "rank_ctx",
    "torch_device",
    "world_size",
    "prefill_wave_ordinal",
    "prefill_binding_cap_counts",
]
CALLABLE_INPUTS = [
    "assign_decode_dp_groups",
    "check_decode_dp_group_plan_identical",
    "describe_prefill_admission_blockers",
    "emit_prefix_cache_metric",
    "get_effective_chunk_size",
    "get_host_kv_free_pages",
    "get_host_kv_total_pages",
    "get_num_nodes",
    "host_views_by_group",
    "make_prefill_selection_request",
    "prefill_candidate_digest",
    "prefill_prefix_pool_enabled",
    "prefill_prefix_pressure",
    "prefill_sequence_limits",
    "prefix_host_resource_fields",
    "reject_unsatisfiable_prefill_requests",
    "trajectory_frontier_eviction_hook",
    "trajectory_tokens",
]
# Source-order census of the pre-conversion method; duplicates are significant.
# Includes every delegated worker call as well as every dist collective site.
CALL_ORDER_BEFORE = [
    "get_num_nodes",
    "get_effective_chunk_size",
    "prefill_sequence_limits",
    "get_host_kv_free_pages",
    "prefill_candidate_digest",
    "prefill_prefix_pressure",
    "get_host_kv_total_pages",
    "dist.all_gather",
    "assign_decode_dp_groups",
    "check_decode_dp_group_plan_identical",
    "make_prefill_selection_request",
    "reject_unsatisfiable_prefill_requests",
    "prefill_prefix_pool_enabled",
    "trajectory_tokens",
    "dist.all_reduce",
    "describe_prefill_admission_blockers",
    "trajectory_frontier_eviction_hook",
    "host_views_by_group",
    "get_host_kv_free_pages",
    "emit_prefix_cache_metric",
    "prefix_host_resource_fields",
    "dist.all_reduce",
    "dist.all_gather_object",
    "dist.all_gather",
    "describe_prefill_admission_blockers",
]
FIELDS = (
    "admission_state", "admission_selection", "admission_totals",
    "admission_live", "reservation_outcome", "wave_ordinal",
)


def _unexpected(*args, **kwargs):
    raise AssertionError("the empty-candidate path must not call a collaborator")


class EmptyBatch:
    def get_sequences_by_status(self, status):
        return []


def _inputs():
    values = {name: object() for name in DATA_INPUTS}
    values.update({name: _unexpected for name in CALLABLE_INPUTS})
    values.update(
        enable_host_kv_eviction=True, global_batch=EmptyBatch(),
        rank=1, prefill_wave_ordinal=0, prefill_binding_cap_counts={},
    )
    return values


def _runtime():
    return load_prepare_prefill({
        "SequenceStatus": SequenceStatus,
        "PrefillWaveCapRecord": PrefillWaveCapRecord,
        "PREFILL_CAP_SCHEDULING_POOL_EMPTY": PREFILL_CAP_SCHEDULING_POOL_EMPTY,
        "record_prefill_binding_cap": record_prefill_binding_cap,
    })


class StubEngine:
    def __init__(self, uuids, outcome):
        self.uuids = uuids
        self.outcome = outcome
        self.received = None

    def _prepare_prefill_batch(self, **kwargs):
        self.received = kwargs
        return self.uuids, self.outcome


class RecordingWorker(SimpleNamespace):
    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name.startswith("_prefill_"):
            self.writes.append(name)


def _worker(engine):
    inputs = _inputs()
    attrs = {}
    for name in DATA_INPUTS:
        attrs["_prefill_wave_ordinal" if name == "prefill_wave_ordinal" else name] = inputs[name]
    for name in CALLABLE_INPUTS:
        attrs["_" + name] = inputs[name]
    attrs.update({"_prefill_" + field: object() for field in FIELDS})
    return RecordingWorker(_prefill_engine=engine, writes=[], **attrs)


def _delegator(ns):
    return load_worker_methods(
        ["_prepare_prefill_batch"], {"List": List, "_UNSET": ns["_UNSET"]}
    )["_prepare_prefill_batch"]


def test_direct_inputs_empty_wave_returns_all_six_bindings():
    ns = _runtime()
    inputs = _inputs()
    uuids, outcome = ns["_prepare_prefill_batch"](object(), **inputs)
    assert uuids == []
    assert outcome == ns["PrepareOutcome"](None, None, None, False, None, 1)
    assert inputs["prefill_binding_cap_counts"] == {PREFILL_CAP_SCHEDULING_POOL_EMPTY: 1}
    assert inputs["prefill_wave_ordinal"] == 0


def test_all_unset_outcome_leaves_worker_untouched():
    ns = _runtime()
    outcome = ns["PrepareOutcome"]()
    assert all(getattr(outcome, field) is ns["_UNSET"] for field in FIELDS)
    engine = StubEngine(["candidate"], outcome)
    worker = _worker(engine)
    before = vars(worker).copy()
    result = _delegator(ns)(worker)
    assert result is engine.uuids
    assert vars(worker) == before
    assert worker.writes == []
    assert set(engine.received) == set(DATA_INPUTS + CALLABLE_INPUTS)
    for name in DATA_INPUTS:
        attr = "_prefill_wave_ordinal" if name == "prefill_wave_ordinal" else name
        assert engine.received[name] is getattr(worker, attr)
    for name in CALLABLE_INPUTS:
        assert engine.received[name] is getattr(worker, "_" + name)


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("value", [None, "written"])
def test_delegator_binds_exactly_the_written_field(field, value):
    ns = _runtime()
    engine = StubEngine([], ns["PrepareOutcome"](**{field: value}))
    worker = _worker(engine)
    before = {name: getattr(worker, "_prefill_" + name) for name in FIELDS}
    assert _delegator(ns)(worker) is engine.uuids
    assert worker.writes == ["_prefill_" + field]
    for name in FIELDS:
        expected = value if name == field else before[name]
        assert getattr(worker, "_prefill_" + name) is expected


def test_stall_propagates_without_binding_worker_state():
    # generate has no try/except enclosing its prepare call; generate_persistent
    # propagates it. The server caller logs and re-raises to the fatal boundary,
    # so no next iteration consumes these deferred values after a raise.
    from tests.unit.test_prefill_admission_reclaim import (
        FakeHostPool, FakePrefixCoordinator, FakeWorker, NEED, PROMPT, _seq,
    )

    pool = FakeHostPool(NEED - 1)
    worker = FakeWorker(
        pool=pool, coordinator=FakePrefixCoordinator(pool), slot_limit=8,
        sequences=[_seq("re", 0, PROMPT, status=SequenceStatus.EVICTED)],
    )
    worker.enable_host_kv_eviction = True
    # The worker's total-pages read is a direct call on its KV capacity
    # engine; this stand-in answers it from the node view exactly as
    # KVCapacityEngine._get_host_kv_total_pages does, without importing the
    # engine's CUDA-only kv_cache dependencies (triton).
    worker._kv_capacity_engine = SimpleNamespace(
        _get_host_kv_total_pages=lambda: int(pool.get_stats().num_total_pages),
    )
    before = {"_prefill_" + field: object() for field in FIELDS[:-1]}
    for name, value in before.items():
        setattr(worker, name, value)
    before["_prefill_wave_ordinal"] = worker._prefill_wave_ordinal
    with pytest.raises(PrefillAdmissionStalled, match="fits the total Host KV pool"):
        worker._prepare_prefill_batch()
    for name, value in before.items():
        assert getattr(worker, name) is value
    assert worker.prefill_binding_cap_counts == {}


def test_scheduler_preparation_raise_has_no_local_recovery():
    tree = ast.parse(WORKER_SOURCE.read_text())
    worker = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BatchGenWorker")
    method = next(n for n in worker.body if isinstance(n, ast.FunctionDef) and n.name == "generate")
    parents = {child: node for node in ast.walk(method) for child in ast.iter_child_nodes(node)}
    calls = [n for n in ast.walk(method) if isinstance(n, ast.Call) and ast.unparse(n.func) == "self._prepare_prefill_batch"]
    assert len(calls) == 1
    node = calls[0]
    while node in parents:
        node = parents[node]
        assert not isinstance(node, ast.Try)


def test_collective_and_delegated_call_order_is_unchanged():
    method = prefill_engine_method_node("_prepare_prefill_batch")
    calls = sorted(
        (n for n in ast.walk(method) if isinstance(n, ast.Call)),
        key=attrgetter("lineno", "col_offset"),
    )
    names = [ast.unparse(call.func) for call in calls]
    actual = [name for name in names if name.startswith("dist.") or name in CALLABLE_INPUTS]
    assert actual == CALL_ORDER_BEFORE
    assert [a.arg for a in method.args.args] == ["self"]
    assert [a.arg for a in method.args.kwonlyargs] == DATA_INPUTS + CALLABLE_INPUTS
    # The only lambdas are the two pre-existing sort keys, kept verbatim;
    # they capture no worker state (coordinator ruling, 2026-11-30).
    lambda_dests = sorted(
        ast.unparse(call.func)
        for call in ast.walk(method)
        if isinstance(call, ast.Call)
        and any(isinstance(kw.value, ast.Lambda) for kw in call.keywords)
    )
    assert lambda_dests == ["evicted_uuids.sort", "queueing_uuids.sort"]
    assert sum(isinstance(n, ast.Lambda) for n in ast.walk(method)) == 2
    assert not any(isinstance(n, ast.Name) and n.id in {"self", "worker"}
                   for statement in method.body for n in ast.walk(statement))


def test_recorder_returns_the_next_ordinal():
    counts = {}
    record = PrefillWaveCapRecord(
        cap=PREFILL_CAP_SCHEDULING_POOL_EMPTY, candidates_offered=0,
        candidates_admitted=0, admitted_prompt_tokens=0,
    )
    ordinal = record_prefill_binding_cap(
        wave_ordinal=0, binding_cap_counts=counts, rank=1, record=record,
    )
    assert ordinal == 1
    ordinal = record_prefill_binding_cap(
        wave_ordinal=ordinal, binding_cap_counts=counts, rank=1, record=record,
    )
    assert ordinal == 2
    assert counts == {PREFILL_CAP_SCHEDULING_POOL_EMPTY: 2}
