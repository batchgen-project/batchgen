"""CPU checks for ``PrefillEngine._prepare_prefill_batch`` direct state-owner bindings."""

import ast
from operator import attrgetter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from batchgen.sequence import SequenceStatus
from batchgen.worker import prefill_engine as prefill_engine_mod
from batchgen.worker.prefill import (
    PREFILL_CAP_SCHEDULING_POOL_EMPTY,
    PrefillAdmissionStalled,
    PrefillScheduler,
    PrefillWaveCapRecord,
    record_prefill_binding_cap,
)
from batchgen.worker.prefill_engine import PrefillDeploymentConfig, PrefillEngine
from batchgen.worker.prefill_state import PrefillRuntimeState
from batchgen.worker.prefix_reuse_state import PrefixReuseState
from batchgen.worker.rank_context import RankContext

_ROOT = Path(__file__).resolve().parents[2]
WORKER_SOURCE = _ROOT / "batchgen" / "batchgen_worker.py"
_PREFILL_ENGINE_SOURCE = _ROOT / "batchgen" / "worker" / "prefill_engine.py"


def _prefill_engine_method_node(name: str) -> ast.FunctionDef:
    tree = ast.parse(_PREFILL_ENGINE_SOURCE.read_text(encoding="utf-8"))
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "PrefillEngine"
    )
    return next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


CALLABLE_INPUTS = [
    "assign_decode_dp_groups",
    "check_decode_dp_group_plan_identical",
    "describe_prefill_admission_blockers",
    "get_effective_chunk_size",
    "get_host_kv_free_pages",
    "get_host_kv_total_pages",
    "make_prefill_selection_request",
    "prefill_candidate_digest",
    "prefill_prefix_pressure",
    "prefill_sequence_limits",
    "reject_unsatisfiable_prefill_requests",
    "emit_prefix_cache_metric",
    "prefix_host_resource_fields",
    "host_views_by_group",
    "trajectory_frontier_eviction_hook",
    "trajectory_tokens",
]
# Source-order census of delegated collaborator calls, self._prefill_prefix_pool_enabled,
# and dist collectives inside _prepare_prefill_batch; duplicates are significant.
CALL_ORDER_EXPECTED = [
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
    "self._prefill_prefix_pool_enabled",
    "dist.all_reduce",
    "describe_prefill_admission_blockers",
    "trajectory_frontier_eviction_hook",
    "get_host_kv_free_pages",
    "prefix_host_resource_fields",
    "emit_prefix_cache_metric",
    "dist.all_reduce",
    "dist.all_gather_object",
    "dist.all_gather",
    "describe_prefill_admission_blockers",
]
FIELDS = (
    "admission_state",
    "admission_selection",
    "admission_totals",
    "admission_live",
    "reservation_outcome",
    "wave_ordinal",
)


def _unexpected(*args, **kwargs):
    raise AssertionError("the empty-candidate path must not call a collaborator")


class EmptyBatch:
    def get_sequences_by_status(self, status):
        return []


def _callables():
    return {name: _unexpected for name in CALLABLE_INPUTS}


def _make_engine(
    *,
    global_batch=None,
    rank=1,
    world_size=1,
    local_rank=0,
    enable_host_kv_eviction=True,
    enable_prefix_cache=False,
    prefill_state=None,
    prefix_reuse=None,
    engine_config=None,
):
    cfg = PrefillDeploymentConfig(
        enable_host_kv_eviction=enable_host_kv_eviction,
        enable_prefix_cache=enable_prefix_cache,
        torch_device=torch.device("cpu"),
    )
    state = prefill_state if prefill_state is not None else PrefillRuntimeState()
    prefix = prefix_reuse if prefix_reuse is not None else PrefixReuseState(rank=rank, world_size=world_size)
    rank_ctx = RankContext(
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        local_world_size=max(1, world_size),
        decode_group_size=1,
    )
    return PrefillEngine(
        config=cfg,
        prefill_state=state,
        prefix_reuse=prefix,
        rank_ctx=rank_ctx,
        global_batch=global_batch if global_batch is not None else EmptyBatch(),
        core_engine=SimpleNamespace(),
        engine_config=engine_config
        or SimpleNamespace(
            Module_Batching_Config=SimpleNamespace(prefill_prefix_pool_workspace_bytes=0)
        ),
        parallel_manager=SimpleNamespace(),
    )


def test_direct_inputs_empty_wave_commits_all_six_fields_in_place():
    state = PrefillRuntimeState()
    state.update_admission_state(
        state=("stale",),
        selection="stale",
        totals=(99,),
        live=True,
        reservation_outcome="stale",
    )
    engine = _make_engine(prefill_state=state)
    uuids = engine._prepare_prefill_batch(**_callables())
    assert uuids == []
    assert state.admission_state is None
    assert state.admission_selection is None
    assert state.admission_totals is None
    assert state.admission_live is False
    assert state.reservation_outcome is None
    assert state.wave_ordinal == 1
    assert state.binding_cap_counts == {PREFILL_CAP_SCHEDULING_POOL_EMPTY: 1}


def test_stall_propagates_without_mutating_prefill_state(monkeypatch):
    """PrefillAdmissionStalled must leave PrefillRuntimeState untouched."""
    from batchgen.worker.prefill import PrefillCandidate, PrefillSelectionRequest

    class _FakeDist:
        ReduceOp = SimpleNamespace(MAX="max", MIN="min")

        @staticmethod
        def all_gather(out, tensor):
            for slot in out:
                slot.copy_(tensor)

        @staticmethod
        def all_reduce(tensor, op=None):
            return None

    monkeypatch.setattr(prefill_engine_mod, "dist", _FakeDist)
    seq = SimpleNamespace(
        uuid="re",
        global_idx=0,
        prompt_length=128,
        status=SequenceStatus.EVICTED,
        total_decoded_before_eviction=10,
        kv_token_budget=256,
        PAGE_SIZE=16,
    )

    class _Batch:
        def get_sequences_by_status(self, status):
            return ["re"] if status == SequenceStatus.EVICTED else []

        def get_sequence(self, uuid):
            return seq

        def has_prefilled(self):
            return False

        def has_in_decode(self):
            return False

        def has_on_hold(self):
            return False

    state = PrefillRuntimeState()
    sentinels = {
        "admission_state": object(),
        "admission_selection": object(),
        "admission_totals": object(),
        "admission_live": True,
        "reservation_outcome": object(),
    }
    state.update_admission_state(
        state=sentinels["admission_state"],
        selection=sentinels["admission_selection"],
        totals=sentinels["admission_totals"],
        live=sentinels["admission_live"],
        reservation_outcome=sentinels["reservation_outcome"],
    )
    state.record_wave(wave_ordinal=7)

    prefix = PrefixReuseState(rank=0, world_size=1)
    prefix.update_prefix_cache_state(
        coordinator=SimpleNamespace(count_releasable_pages=lambda g: 0),
        runtime_config=SimpleNamespace(group_specs=()),
    )
    engine = _make_engine(
        global_batch=_Batch(),
        rank=0,
        world_size=1,
        local_rank=0,
        enable_host_kv_eviction=True,
        enable_prefix_cache=True,
        prefill_state=state,
        prefix_reuse=prefix,
    )

    def _make_req(uuids, free, num_nodes, chunk_size, **kw):
        cand = PrefillCandidate(
            uuid="re",
            assigned_rank=0,
            node_id=0,
            global_idx=0,
            prompt_length=128,
            kv_token_budget=256,
            page_size=16,
            is_evicted=True,
            total_decoded_before_eviction=10,
        )
        return PrefillSelectionRequest(
            candidates=(cand,),
            per_node_host_free=tuple(free),
            num_nodes=num_nodes,
            chunk_size=chunk_size,
            gpus_per_node=1,
            initial_gpu_page_buffer=0,
        )

    with pytest.raises(PrefillAdmissionStalled, match="fits the total Host KV pool"):
        engine._prepare_prefill_batch(
            assign_decode_dp_groups=lambda uuids: None,
            check_decode_dp_group_plan_identical=lambda uuids: None,
            describe_prefill_admission_blockers=lambda sel, totals: "blocked",
            get_effective_chunk_size=lambda: 64,
            get_host_kv_free_pages=lambda: 2,
            get_host_kv_total_pages=lambda: 4,
            make_prefill_selection_request=_make_req,
            prefill_candidate_digest=lambda uuids: 42,
            prefill_prefix_pressure=lambda: (0, 0, 0),
            prefill_sequence_limits=lambda: {},
            reject_unsatisfiable_prefill_requests=lambda sel, totals, req: [],
        )

    assert state.admission_state is sentinels["admission_state"]
    assert state.admission_selection is sentinels["admission_selection"]
    assert state.admission_totals is sentinels["admission_totals"]
    assert state.admission_live is True
    assert state.reservation_outcome is sentinels["reservation_outcome"]
    assert state.wave_ordinal == 7
    assert state.binding_cap_counts == {}


def test_scheduler_preparation_raise_has_no_local_recovery():
    tree = ast.parse(WORKER_SOURCE.read_text())
    worker = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BatchGenWorker"
    )
    methods = {n.name: n for n in worker.body if isinstance(n, ast.FunctionDef)}
    for owner_name, target_call in (
        ("generate", "self._run_prefill_wave_prepare"),
        ("_run_prefill_wave_prepare", "self._prefill_engine._prepare_prefill_batch"),
    ):
        method = methods[owner_name]
        parents = {
            child: node for node in ast.walk(method) for child in ast.iter_child_nodes(node)
        }
        calls = [
            n
            for n in ast.walk(method)
            if isinstance(n, ast.Call) and ast.unparse(n.func) == target_call
        ]
        assert len(calls) == 1, (owner_name, target_call)
        node = calls[0]
        while node in parents:
            node = parents[node]
            assert not isinstance(node, ast.Try), (owner_name, target_call)


def test_collective_and_delegated_call_order_is_unchanged():
    method = _prefill_engine_method_node("_prepare_prefill_batch")
    calls = sorted(
        (n for n in ast.walk(method) if isinstance(n, ast.Call)),
        key=attrgetter("lineno", "col_offset"),
    )
    names = [ast.unparse(call.func) for call in calls]
    tracked = set(CALLABLE_INPUTS) | {"self._prefill_prefix_pool_enabled"}
    actual = [name for name in names if name.startswith("dist.") or name in tracked]
    assert actual == CALL_ORDER_EXPECTED
    assert [a.arg for a in method.args.args] == ["self"]
    assert [a.arg for a in method.args.kwonlyargs] == CALLABLE_INPUTS + ["attn_group_size"]
    lambda_dests = sorted(
        ast.unparse(call.func)
        for call in ast.walk(method)
        if isinstance(call, ast.Call)
        and any(isinstance(kw.value, ast.Lambda) for kw in call.keywords)
    )
    assert lambda_dests == ["evicted_uuids.sort", "queueing_uuids.sort"]
    assert sum(isinstance(n, ast.Lambda) for n in ast.walk(method)) == 2
    assert not any(
        isinstance(n, ast.Name) and n.id == "worker"
        for statement in method.body
        for n in ast.walk(statement)
    )


def test_recorder_returns_the_next_ordinal():
    counts = {}
    record = PrefillWaveCapRecord(
        cap=PREFILL_CAP_SCHEDULING_POOL_EMPTY,
        candidates_offered=0,
        candidates_admitted=0,
        admitted_prompt_tokens=0,
    )
    ordinal = record_prefill_binding_cap(
        wave_ordinal=0,
        binding_cap_counts=counts,
        rank=1,
        record=record,
    )
    assert ordinal == 1
    ordinal = record_prefill_binding_cap(
        wave_ordinal=ordinal,
        binding_cap_counts=counts,
        rank=1,
        record=record,
    )
    assert ordinal == 2
    assert counts == {PREFILL_CAP_SCHEDULING_POOL_EMPTY: 2}
