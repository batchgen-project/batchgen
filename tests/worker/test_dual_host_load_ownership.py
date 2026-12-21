"""CPU regressions for primary-load ownership across partial dual launches."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.worker.admission.boundary_executor import BoundaryExecutor
from batchgen.worker.async_dma_channel import (
    DecodeRoundAsyncChannel,
    quiesce_decode_for_cohort_shutdown,
)
from batchgen.worker.kv_capacity_engine import KVCapacityEngine
from tests.test_dual_host_kv_coordinator import _load_coordinator_type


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
    engine = KVCapacityEngine()
    return SimpleNamespace(
        channel=channel, events=events, ready=ready, primary=primary, auxiliary=auxiliary,
        pointers=pointers, failure=failure, host=host, engine=engine,
    )


def _boundary_call(runtime, monkeypatch, *, upgrade, extra=0):
    """Run the real facade, executor and engine launch with CPU allocators."""
    monkeypatch.setitem(
        sys.modules, "batchgen.kv_cache.dual_host_kv_coordinator",
        SimpleNamespace(DualHostKVCoordinator=type(runtime.host)),
    )

    class DualGPU:
        is_initialized = True

        def free_page_count_fast(self):
            return 8

        def extend_pages_for_sequence(self, gid, tokens):
            assert (gid, tokens) == (17, (2 + extra) * 64)
            return extra

    monkeypatch.setitem(
        sys.modules, "batchgen.kv_cache.dual_kv_cache_coordinator",
        SimpleNamespace(DualKVCacheCoordinator=DualGPU),
    )
    seqs = {
        "live": SimpleNamespace(global_idx=11),
        "pending": SimpleNamespace(global_idx=17, kv_token_budget=512, record_gpu_lookahead=Mock(),
                                   get_gpu_pages_for_initial_load=lambda **kwargs: 2),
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
        new_load_uuids=["pending"], load_pages={"pending": 2 + extra},
        extension_pages={}, trim_pages={},
    )
    engine = runtime.engine
    engine._prepare_dual_kv_load_pointers = Mock(return_value=runtime.pointers)
    engine._collective_gpu_kv_allocation_preflight = Mock(return_value=True)
    engine._allocate_gpu_pages_with_host_identity = Mock()
    args = (decisions, ["live"], [0], DualGPU(), runtime.host, {}, 64, SimpleNamespace(), 0., 0.)
    if not upgrade:
        return BoundaryExecutor().apply(
            ctx, object(), *args,
            register_async_load=runtime.channel.register_async_load,
            kv_capacity_engine=engine,
        )

    return BoundaryExecutor().apply(
        ctx,
        SimpleNamespace(gather_completed_tokens=None, report_completion=None),
        *args,
        async_dma=runtime.channel,
        kv_engine=engine,
    )


def test_dual_load_copies_only_mandatory_pages_from_both_host_pools(monkeypatch):
    runtime = _launch_runtime(aux_failure=False, registered=True)
    runtime.pointers.primary_page_counts = runtime.pointers.aux_page_counts = torch.tensor([6])
    _boundary_call(runtime, monkeypatch, upgrade=True, extra=4)
    assert runtime.pointers.primary_page_counts.tolist() == [2]
    assert runtime.pointers.aux_page_counts.tolist() == [2]
    assert runtime.pointers.primary_page_counts.dtype == torch.int32
    assert runtime.engine._allocate_gpu_pages_with_host_identity.call_args.args[-1] == [2 * 64]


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
        record_quiesce_device_event=lambda **kw: SimpleNamespace(query=lambda: True),
        pending_kv_appends_done=lambda **kw: True,
        poll_until=lambda **kw: kw["ready"](),
    )

    def quiesce():
        return quiesce_decode_for_cohort_shutdown(
            probes, rank=0, torch_device="cpu", pending_kv_append_tasks=(),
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
