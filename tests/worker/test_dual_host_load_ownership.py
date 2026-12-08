"""CPU regressions for primary-load ownership across partial dual launches."""

from __future__ import annotations

import ast
import logging
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.sequence import SequenceStatus
from batchgen.worker.async_dma_channel import (
    DecodeRoundAsyncChannel,
    quiesce_decode_for_cohort_shutdown,
)
from batchgen.worker.indexing import IndexLookupRequest, IndexManager
from batchgen.worker.rank_sync_engine import QuiesceContext
from tests.kv_capacity_source import method_node
from tests.test_dual_host_kv_coordinator import _load_coordinator_type
from tests.worker_method_source import load_worker_methods

ROOT = Path(__file__).resolve().parents[2]


def _launch_runtime(*, aux_failure, registered):
    channel = DecodeRoundAsyncChannel()
    events = []
    ready = [False]
    primary = SimpleNamespace(
        done=lambda: ready[0], wait=lambda: events.append("primary wait"),
    )
    auxiliary = SimpleNamespace(done=lambda: True, wait=lambda: events.append("aux wait"))
    pointers = SimpleNamespace(
        sequence_tensor=torch.tensor([17]),
        primary_page_counts=torch.tensor([2]), aux_page_counts=torch.tensor([2]),
        primary_k_ptrs=object(), primary_v_ptrs=object(),
        aux_k_ptrs=object(), aux_v_ptrs=object(),
    )
    failure = RuntimeError("aux launch failed")

    def primary_launch(**kwargs):
        events.append("primary launch")
        assert kwargs["k_device_ptrs"] is pointers.primary_k_ptrs
        return primary

    def aux_launch(**kwargs):
        events.append("aux launch")
        if registered:
            assert channel.pending_async_load_task is primary
            assert channel.async_load_tensors == (pointers,)
        else:
            assert not channel.has_pending_async_load()
        if aux_failure:
            raise failure
        return auxiliary

    coordinator_type = _load_coordinator_type()
    host = coordinator_type(
        SimpleNamespace(async_load_layer_paged_kv_to_device=primary_launch),
        SimpleNamespace(async_load_layer_paged_kv_to_device=aux_launch),
    )
    node = method_node("_launch_dual_host_kv_load")
    ns = {"DualHostKVCoordinator": coordinator_type}
    exec(compile(ast.Module(body=[node], type_ignores=[]), node.name, "exec"), ns)
    engine = SimpleNamespace()
    engine._launch_dual_host_kv_load = ns[node.name].__get__(engine)
    return SimpleNamespace(
        channel=channel, events=events, ready=ready, primary=primary, auxiliary=auxiliary,
        pointers=pointers, failure=failure, host=host, engine=engine,
    )


def _boundary_call(runtime, monkeypatch, *, upgrade):
    """Run the real facade, executor and engine launch with CPU allocators."""
    source = ROOT / "batchgen/worker/admission/boundary_executor.py"
    tree = ast.parse(source.read_text())
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
             and n.name in {"BoundaryExecutor", "_index_request"}]

    class DualGPU:
        is_initialized = True

        def free_page_count_fast(self):
            return 8

    ns = dict(
        time=time, logging=logging, IndexLookupRequest=IndexLookupRequest,
        IndexManager=IndexManager, SequenceStatus=SequenceStatus,
        DualKVCacheCoordinator=DualGPU, BATCHGEN_CB_DEBUG=False,
    )
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), ns)
    seqs = {
        "live": SimpleNamespace(global_idx=11),
        "pending": SimpleNamespace(global_idx=17, get_gpu_pages_for_two_page_buffer=lambda **kwargs: 2),
    }
    ctx = SimpleNamespace(
        facts=SimpleNamespace(rank=0, world_size=1, page_size=64,
                              max_step_tokens=1, crossing_reserve_pages=1,
                              rank_ctx=SimpleNamespace(owns_sequence=lambda seq: True)),
        sched=SimpleNamespace(
            seq_table=SimpleNamespace(local_to_uuid={0: "live", 1: "pending"},
                                      uuid_to_local={"live": 0, "pending": 1}),
            pool=SimpleNamespace(get_sequence=seqs.get, get_sequences_by_status=lambda status: []),
        ),
        host_view=runtime.host, lifecycle_observer=None,
    )
    decisions = SimpleNamespace(
        completed_uuids=[], active_uuids=["live"], host_evicted_uuids=[],
        onhold_uuids=[], growth_feasible=False, seqs_needing_extension=[],
        new_load_uuids=["pending"],
    )
    engine = runtime.engine
    engine._prepare_dual_kv_load_pointers = Mock(return_value=runtime.pointers)
    engine._collective_gpu_kv_allocation_preflight = Mock(return_value=True)
    engine._allocate_gpu_pages_with_host_identity = Mock()
    args = (decisions, ["live"], [0], DualGPU(), runtime.host, {}, 64, SimpleNamespace(), 0., 0.)
    if not upgrade:
        return ns["BoundaryExecutor"]().apply(
            ctx, object(), *args,
            register_async_load=runtime.channel.register_async_load,
            kv_capacity_engine=engine,
        )

    monkeypatch.setitem(sys.modules, "batchgen.worker.admission.boundary_executor",
                        SimpleNamespace(BoundaryExecutor=ns["BoundaryExecutor"], CompletionIO=SimpleNamespace))
    worker = SimpleNamespace(
        _ensure_async_dma=lambda: runtime.channel,
        _decode_phase_context=lambda: ctx,
        _completion_outlet=lambda ctx: SimpleNamespace(gather_completed_tokens=None, report_completion=None),
        _kv_capacity_engine=engine,
    )
    method = load_worker_methods(["_apply_boundary_decisions"], {})["_apply_boundary_decisions"]
    return method(worker, *args)


@pytest.mark.parametrize("upgrade", [False, True])
@pytest.mark.parametrize("aux_failure", [False, True])
def test_boundary_dual_launch_ownership(monkeypatch, upgrade, aux_failure):
    runtime = _launch_runtime(aux_failure=aux_failure, registered=upgrade)
    if aux_failure:
        with pytest.raises(RuntimeError) as caught:
            _boundary_call(runtime, monkeypatch, upgrade=upgrade)
        assert caught.value is runtime.failure
        assert runtime.channel.has_pending_async_load() is upgrade
        if upgrade:
            assert runtime.channel.pending_async_load_task is runtime.primary
            assert runtime.channel.async_load_tensors == (runtime.pointers,)
        assert runtime.events == ["primary launch", "aux launch"] + ([] if upgrade else ["primary wait"])
    else:
        result = _boundary_call(runtime, monkeypatch, upgrade=upgrade)
        task = result[2]
        assert runtime.channel.pending_async_load_task is task
        assert runtime.channel.async_load_tensors == (runtime.pointers,)
        assert task.primary_task is runtime.primary and task.aux_task is runtime.auxiliary
        assert task.tensors is runtime.pointers
        assert not task.done()
        runtime.ready[0] = True
        assert task.done()
        task.wait()
        assert runtime.events == ["primary launch", "aux launch", "primary wait", "aux wait"]


def test_partial_primary_load_uses_bounded_quiesce_after_aux_failure(monkeypatch):
    runtime = _launch_runtime(aux_failure=True, registered=True)
    with pytest.raises(RuntimeError, match="aux launch failed"):
        _boundary_call(runtime, monkeypatch, upgrade=True)
    channel = runtime.channel
    probes = SimpleNamespace(
        record_quiesce_device_event=lambda ctx: SimpleNamespace(query=lambda: True),
        pending_kv_appends_done=lambda **kw: True,
        poll_until=lambda **kw: kw["ready"](),
    )

    def quiesce():
        return quiesce_decode_for_cohort_shutdown(
            probes, QuiesceContext(rank=0, torch_device="cpu", pending_kv_append_tasks=()),
            pending_async_task=channel.pending_async_load_task,
            on_async_load_drained=channel.clear_async_load,
            wait_pending_kv_append_tasks=lambda **kw: pytest.fail("no append task"),
            disable_decode_watchdog=lambda: None,
            take_deferred_wait_errors=channel.take_deferred_wait_errors,
        )

    assert quiesce().self_exit_required
    assert "primary wait" not in runtime.events
    assert channel.async_load_tensors == (runtime.pointers,)
    runtime.ready[0] = True
    assert not quiesce().self_exit_required
    assert runtime.events[-1] == "primary wait"
    assert not channel.has_pending_async_load()
