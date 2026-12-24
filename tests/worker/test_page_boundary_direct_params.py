from __future__ import annotations

import functools
import sys
from inspect import Parameter, signature
from itertools import count
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from batchgen.sequence import SequenceStatus
from batchgen.worker import decode_engine, kv_capacity_engine
from batchgen.worker.admission import boundary_executor
from batchgen.worker.admission.boundary_executor import page_boundary_fast
from batchgen.worker.admission.context import WaitOutcome
from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel
from batchgen.worker.bounded_collective import BoundedCollectiveShutdown
from batchgen.worker.decode_engine import (
    PageBoundaryOutcome,
    dispatch_page_boundary,
    finalize_async_load_minimal,
    require_decode_tokens_read,
)
from batchgen.worker.decode_state import DecodeRuntimeState
from batchgen.worker.deferred_readback import DeferredTokenReadbackError
from batchgen.worker.engine.continuous_batching import FastBoundaryTimingStats
from batchgen.worker.indexing import IndexLookupRequest, IndexManager
from batchgen.worker.state.sequence_table import SequenceTable


@pytest.fixture
def actions(monkeypatch):
    actions = Mock()
    actions.wait_pending_kv_append_tasks.return_value = 2

    def gather(outputs, value):
        outputs[:] = [value] * len(outputs)

    actions.all_gather_object.side_effect = gather
    actions.global_batch.get_sequences_by_status.return_value = []
    actions.get_local_indices_for_uuids.return_value = [1]
    actions.check_host_kv_watermark_trigger.return_value = True
    monkeypatch.setattr(
        decode_engine, "dist",
        SimpleNamespace(all_gather_object=actions.all_gather_object, barrier=actions.barrier),
    )
    monkeypatch.setattr(decode_engine.torch.cuda, "synchronize", actions.synchronize)
    monkeypatch.setattr(
        decode_engine, "time", SimpleNamespace(perf_counter=count(1.0, 0.001).__next__)
    )
    return actions


@pytest.fixture
def inputs(actions):
    return dict(
        decode_uuids=["live"],
        batch=[1],
        gpu_manager=None,
        pending_async_load_task=None,
        pending_load_uuids=[],
        pending_load_local_indices=[],
        pending_load_global_ids=[],
        rank=0,
        world_size=2,
        torch_device="cpu",
        core_engine=object(),
        global_batch=actions.global_batch,
        local_to_uuid_map={1: "live"},
        cb_debug=False,
        require_decode_tokens_read=actions.require_decode_tokens_read,
        wait_pending_kv_append_tasks=actions.wait_pending_kv_append_tasks,
        finalize_async_load_minimal=actions.finalize_async_load_minimal,
        rebuild_page_table_for_batch=actions.rebuild_page_table_for_batch,
        indices=IndexLookupRequest(0, {1: "live"}, {"live": 1}, actions.global_batch),
        plan_boundary=actions.plan_boundary,
        apply_boundary_decisions=actions.apply_boundary_decisions,
        sync_decode_moe_rank_counts=actions.sync_decode_moe_rank_counts,
        advance_boundary_count=actions.advance_boundary_count,
        kv_engine=actions.kv_capacity_engine,
        ctx=object(),
        check_host_kv_watermark_trigger=actions.check_host_kv_watermark_trigger,
        timing=FastBoundaryTimingStats(),
    )


def test_all_dispatch_parameters_are_required_and_keyword_only(inputs):
    parameters = signature(dispatch_page_boundary).parameters
    assert tuple(parameters) == (*inputs, "deadline_check", "shutdown_probe")
    assert all(
        parameter.kind is Parameter.KEYWORD_ONLY and parameter.default is (
            Parameter.empty if name in inputs else None
        )
        for name, parameter in parameters.items()
    )
    assert PageBoundaryOutcome.__dataclass_params__.frozen


def test_unread_tokens_raise_before_timing_or_any_other_effect(
    inputs, actions, monkeypatch,
):
    decode_state = DecodeRuntimeState()
    decode_state.decode_tokens_unread = True
    deps = SimpleNamespace(rank_ctx=SimpleNamespace(rank=0), decode_state=decode_state)
    actions.require_decode_tokens_read.side_effect = functools.partial(
        require_decode_tokens_read, deps
    )
    monkeypatch.setattr(
        decode_engine, "time", SimpleNamespace(perf_counter=actions.perf_counter)
    )

    with pytest.raises(DeferredTokenReadbackError, match="_page_boundary_fast.*host tokens"):
        dispatch_page_boundary(**inputs)

    assert actions.mock_calls == [call.require_decode_tokens_read("_page_boundary_fast")]


def _assert_empty_outcome(outcome, decode_uuids, batch):
    assert isinstance(outcome, PageBoundaryOutcome)
    assert outcome.decode_uuids is decode_uuids
    assert outcome.batch is batch
    assert outcome.new_async_task is None
    empty_lists = outcome.new_load_uuids, outcome.new_load_local, outcome.new_load_global
    assert all(type(items) is list and not items for items in empty_lists)
    assert len({id(items) for items in empty_lists}) == 3
    assert outcome.watermark_triggered is False


def test_empty_entry_gathers_uuid_agreement_and_returns_before_planning(inputs, actions):
    inputs.update(decode_uuids=[], batch=[])

    outcome = dispatch_page_boundary(**inputs)

    _assert_empty_outcome(outcome, inputs["decode_uuids"], inputs["batch"])
    assert isinstance(outcome.timing, FastBoundaryTimingStats)
    assert outcome.timing.total_ms > 0
    assert outcome.timing.num_kv_append_tasks == 2
    assert actions.mock_calls == [
        call.require_decode_tokens_read("_page_boundary_fast"),
        call.wait_pending_kv_append_tasks(sync_distributed_errors=True),
        call.all_gather_object([(), ()], ()),
    ]
    repeated = dispatch_page_boundary(**inputs)
    assert outcome.new_load_uuids is not repeated.new_load_uuids
    assert outcome.new_load_local is not repeated.new_load_local
    assert outcome.new_load_global is not repeated.new_load_global


@pytest.mark.parametrize("has_task", [True, False])
def test_pending_load_waits_and_finalizes_before_entry_empty_check(inputs, actions, has_task):
    task = actions.task if has_task else None
    inputs.update(
        pending_async_load_task=task,
        pending_load_uuids=["pending"],
        pending_load_local_indices=[3],
        pending_load_global_ids=[17],
    )
    empty_uuids, empty_batch = [], []
    actions.finalize_async_load_minimal.return_value = empty_uuids, empty_batch

    outcome = dispatch_page_boundary(**inputs)

    _assert_empty_outcome(outcome, empty_uuids, empty_batch)
    wait_calls = [call.task.done(), call.task.result()] if has_task else []
    assert actions.mock_calls == [
        call.require_decode_tokens_read("_page_boundary_fast"),
        call.wait_pending_kv_append_tasks(sync_distributed_errors=True),
        call.all_gather_object([("live",), ("live",)], ("live",)),
        *wait_calls,
        call.barrier(),
        call.finalize_async_load_minimal(task, ["pending"], [3], [17], ["live"], [1], None),
    ]


def test_executor_empty_returns_its_rows_and_timing_without_final_steps(inputs, actions):
    actions.plan_boundary.return_value = "decisions", "seq-state", "view", 64, 3.0
    empty_uuids, empty_batch = [], []

    def apply(decisions, decode_uuids, batch, manager, view, seq_state, chunk, timing, start, t0):
        timing.total_ms = 123.0
        return empty_uuids, empty_batch, object(), ["unused"], [2], [4], True

    actions.apply_boundary_decisions.side_effect = apply
    outcome = dispatch_page_boundary(**inputs)

    _assert_empty_outcome(outcome, empty_uuids, empty_batch)
    assert outcome.timing is actions.plan_boundary.call_args.args[2]
    assert outcome.timing.total_ms == 123.0
    assert actions.mock_calls == [
        call.require_decode_tokens_read("_page_boundary_fast"),
        call.wait_pending_kv_append_tasks(sync_distributed_errors=True),
        call.all_gather_object([("live",), ("live",)], ("live",)),
        call.plan_boundary(["live"], None, outcome.timing, 1.001),
        call.apply_boundary_decisions(
            "decisions", ["live"], [1], None, "view", "seq-state", 64, outcome.timing, 1.0, 3.0,
        ),
    ]


def test_count_is_published_before_debug_summary_and_raising_watermark(
    inputs, actions, caplog, monkeypatch,
):
    monkeypatch.setattr(
        IndexManager, "local_indices_to_global_seq_ids", actions.local_indices_to_global_seq_ids
    )
    monkeypatch.setattr(
        IndexManager, "get_local_indices_for_uuids", actions.get_local_indices_for_uuids
    )
    decode_state = DecodeRuntimeState()
    decode_state.boundary_count = 9

    def advance_count():
        decode_state.boundary_count += 1
        return decode_state.boundary_count

    actions.advance_boundary_count.side_effect = advance_count
    actions.plan_boundary.return_value = "decisions", None, None, 64, 3.0
    actions.apply_boundary_decisions.return_value = ["live"], [1], None, [], [], [], False
    actions.local_indices_to_global_seq_ids.return_value = [11]
    actions.global_batch.get_sequence.return_value = SimpleNamespace(host_pages_allocated=4)
    actions.kv_capacity_engine._get_effective_chunk_size.return_value = 64

    def get_stats():
        assert decode_state.boundary_count == 10
        return SimpleNamespace(num_total_pages=10, num_free_pages=6)

    def watermark():
        assert decode_state.boundary_count == 10
        assert any("[HOST_KV_SUMMARY][Iter 10]" in message for message in caplog.messages)
        raise RuntimeError("watermark check failed")

    actions.get_stats.side_effect = get_stats
    actions.check_host_kv_watermark_trigger.side_effect = watermark
    inputs.update(
        cb_debug=True, core_engine=SimpleNamespace(
            host_paged_kv_worker_view=SimpleNamespace(get_stats=actions.get_stats)
        ),
    )

    with caplog.at_level("INFO"), pytest.raises(RuntimeError, match="watermark check failed"):
        dispatch_page_boundary(**inputs)

    timing = actions.plan_boundary.call_args.args[2]
    assert timing.total_ms > 0
    assert decode_state.boundary_count == 10
    assert actions.mock_calls == [
        call.require_decode_tokens_read("_page_boundary_fast"),
        call.wait_pending_kv_append_tasks(sync_distributed_errors=True),
        call.all_gather_object([("live",), ("live",)], ("live",)),
        call.plan_boundary(["live"], None, timing, 1.001),
        call.apply_boundary_decisions("decisions", ["live"], [1], None, None, None, 64, timing, 1.0, 3.0),
        call.local_indices_to_global_seq_ids(inputs["indices"], [1]),
        call.rebuild_page_table_for_batch([1], None),
        call.sync_decode_moe_rank_counts([1], reason="page_boundary"),
        call.barrier(),
        call.global_batch.get_sequences_by_status(SequenceStatus.PREFILLED),
        call.global_batch.get_sequences_by_status(SequenceStatus.COMPLETED),
        call.get_local_indices_for_uuids(inputs["indices"], ["live"]),
        call.advance_boundary_count(),
        call.get_stats(),
        *(call.global_batch.get_sequences_by_status(status) for status in SequenceStatus),
        call.global_batch.get_sequence("live"),
        call.kv_capacity_engine._get_effective_chunk_size(inputs["ctx"]),
        call.check_host_kv_watermark_trigger(),
    ]


def test_worker_tuple_projection_preserves_the_load_bundle_until_finalize(
    inputs, actions, monkeypatch,
):
    channel = DecodeRoundAsyncChannel()
    decode_state = DecodeRuntimeState()
    seq_table = SequenceTable()
    seq_table.bind("live", 1)
    seq_table.bind("pending", 3)

    decode_uuids, batch, task = ["live"], [1], actions.task
    pending_uuids, pending_local, pending_global = ["pending"], [3], [17]
    pointer_bundle = object()
    pending_seq = Mock(assigned_rank=0, global_idx=17, gpu_lookahead_pages=2)
    pending_seq.get_gpu_pages_for_initial_load.return_value = 3
    context = SimpleNamespace(
        lifecycle_observer=None,
        facts=SimpleNamespace(rank=0, local_rank=0, attn_tp_size=1, world_size=1, device="cpu", max_step_tokens=1, crossing_reserve_pages=1),
        core_engine=inputs["core_engine"],
        sched=SimpleNamespace(
            seq_table=seq_table,
            pool=SimpleNamespace(
                get_sequences_by_status=lambda status: [],
                get_sequence={"live": SimpleNamespace(global_idx=11), "pending": pending_seq}.get,
            ),
        ),
        gpu_resident=actions.gpu_resident,
    )
    actions.plan_boundary.return_value = "decisions", None, None, 64, 3.0

    def apply(*args, async_dma=None, register_async_load=None, **kwargs):
        reg = register_async_load if register_async_load is not None else async_dma.register_async_load
        reg(task, pointer_bundle)
        return (decode_uuids, batch, task, pending_uuids, pending_local,
                pending_global, False, pointer_bundle)

    actions.apply.side_effect = apply
    monkeypatch.setattr(boundary_executor.BoundaryExecutor, "apply", actions.apply)

    def check_load_at_barrier():
        assert channel.pending_async_load_task is task
        assert channel.async_load_tensors == (pointer_bundle,)

    actions.barrier.side_effect = check_load_at_barrier
    outcome = page_boundary_fast(
        context,
        decode_uuids,
        batch,
        None,
        None,
        [],
        [],
        [],
        timing=FastBoundaryTimingStats(),
        dispatch_page_boundary=dispatch_page_boundary,
        kv_engine=actions.kv_capacity_engine,
        decode_state=decode_state,
        async_dma=channel,
        completion=SimpleNamespace(
            gather_completed_tokens=actions.gather_completed_tokens,
            report_completion=actions.report_completion,
        ),
        query_book={},
        require_decode_tokens_read=functools.partial(
            require_decode_tokens_read,
            SimpleNamespace(rank_ctx=SimpleNamespace(rank=0), decode_state=decode_state),
        ),
        wait_pending_kv_append_tasks=inputs["wait_pending_kv_append_tasks"],
        finalize_async_load_minimal=actions.finalize_async_load_minimal,
        rebuild_page_table_for_batch=inputs["rebuild_page_table_for_batch"],
        plan_boundary=inputs["plan_boundary"],
        sync_decode_moe_rank_counts=inputs["sync_decode_moe_rank_counts"],
        check_host_kv_watermark_trigger=inputs["check_host_kv_watermark_trigger"],
    )

    assert type(outcome) is tuple and len(outcome) == 8
    timing = actions.plan_boundary.call_args.args[2]
    expected = decode_uuids, batch, task, pending_uuids, pending_local, pending_global, timing, True
    assert all(actual is expected_item for actual, expected_item in zip(outcome, expected))
    assert channel.async_load_tensors == (pointer_bundle,)
    assert decode_state.boundary_count == 1

    def apply_status(*args):
        assert channel.async_load_tensors == (pointer_bundle,)

    monkeypatch.setitem(
        sys.modules, "batchgen.kv_cache.dual_kv_cache_coordinator",
        SimpleNamespace(DualKVCacheCoordinator=type("Dual", (), {})),
    )
    monkeypatch.setitem(
        sys.modules, "batchgen.kv_cache.dual_host_kv_coordinator",
        SimpleNamespace(DualAsyncKVTask=type("DualAsyncKVTask", (), {})),
    )
    monkeypatch.setattr(kv_capacity_engine, "update_batch_status", apply_status)
    engine = kv_capacity_engine.KVCapacityEngine()
    before_epoch = seq_table.row_epoch
    deps = SimpleNamespace(
        kv_engine=engine,
        phase_ctx=context,
        query_book={},
        async_dma=channel,
        seq_table=seq_table,
    )
    updated = finalize_async_load_minimal(deps, *outcome[2:6], *outcome[:2], None)

    assert updated == (["live", "pending"], [1, 3])
    pending_seq.grant_gpu_pages.assert_called_once_with(5, initial=True)
    pending_seq.validate_metadata.assert_called_once()
    assert not channel.has_pending_async_load()
    assert seq_table.row_epoch == before_epoch + 1


def test_dispatch_inputs_are_required_and_wait_hooks_optional(inputs):
    parameters = signature(dispatch_page_boundary).parameters
    assert tuple(parameters) == (*inputs, "deadline_check", "shutdown_probe")
    assert all(parameter.kind is Parameter.KEYWORD_ONLY for parameter in parameters.values())
    assert all(parameters[name].default is Parameter.empty for name in inputs)
    assert parameters["deadline_check"].default is None
    assert parameters["shutdown_probe"].default is None
    assert PageBoundaryOutcome.__dataclass_params__.frozen


@pytest.mark.parametrize("hooks", ["deadline", "shutdown", "both"])
@pytest.mark.parametrize("outcome", [3, WaitOutcome(3)])
def test_dispatch_bounded_kv_drain_accepts_counts_and_outcomes(inputs, actions, hooks, outcome):
    deadline = Mock() if hooks != "shutdown" else None
    shutdown = Mock(return_value=False) if hooks != "deadline" else None
    actions.wait_pending_kv_append_tasks.return_value = outcome
    inputs.update(decode_uuids=[], batch=[], world_size=1,
                  deadline_check=deadline, shutdown_probe=shutdown)

    result = dispatch_page_boundary(**inputs)

    assert result.timing.num_kv_append_tasks == 3
    actions.wait_pending_kv_append_tasks.assert_called_once_with(
        sync_distributed_errors=True, defer_errors=True,
        deadline_check=deadline, cohort_shutdown_probe=shutdown,
    )


def test_dispatch_bounded_kv_drain_accepts_retired_offload_channel(inputs):
    inputs.update(decode_uuids=[], batch=[], world_size=1,
                  wait_pending_kv_append_tasks=DecodeRoundAsyncChannel().require_retired_offloads,
                  deadline_check=Mock(), shutdown_probe=Mock(return_value=False))
    assert dispatch_page_boundary(**inputs).timing.num_kv_append_tasks == 0


@pytest.mark.parametrize("abort", ["shutdown", "deadline"])
def test_dispatch_kv_drain_abort_precedes_all_collectives(inputs, actions, monkeypatch, abort):
    deadline = Mock()
    shutdown = Mock(return_value=False)
    gather = Mock(side_effect=AssertionError("gather after aborted drain"))
    monkeypatch.setattr(decode_engine, "bounded_all_gather_object", gather)
    if abort == "shutdown":
        actions.wait_pending_kv_append_tasks.return_value = WaitOutcome(2, aborted_for_shutdown=True)
        error, message = BoundedCollectiveShutdown, "cohort shutdown during KV append drain"
    else:
        actions.wait_pending_kv_append_tasks.side_effect = TimeoutError("KV deadline")
        error, message = TimeoutError, "KV deadline"

    with pytest.raises(error, match=message):
        dispatch_page_boundary(**inputs, deadline_check=deadline, shutdown_probe=shutdown)

    actions.wait_pending_kv_append_tasks.assert_called_once_with(
        sync_distributed_errors=True, defer_errors=True,
        deadline_check=deadline, cohort_shutdown_probe=shutdown,
    )
    actions.all_gather_object.assert_not_called()
    gather.assert_not_called()
    actions.plan_boundary.assert_not_called()
