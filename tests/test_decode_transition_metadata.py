import ast
from pathlib import Path

import pytest

from batchgen.sequence import SequenceEntry, SequenceStatus
from batchgen.worker.prefill import compute_prefill_host_reservation
from tests.kv_capacity_source import (
    SOURCE as KV_CAPACITY_SOURCE,
    method_node as kv_method_node,
)


ROOT = Path(__file__).resolve().parents[1]
DECODE_ENGINE = ROOT / "batchgen/worker/decode_engine.py"


def test_prefill_to_decode_metadata_sync_brackets_status_transition():
    source = DECODE_ENGINE.read_text()
    block_start = source.index("def configure_decode_wave_local_rows_and_graphs(")
    block_end = source.index("def finalize_decode_wave_interval(", block_start)
    block = source[block_start:block_end]

    pre_config_sync = block.index("sync_sequence_metadata(decode_uuids)")
    config_decode = block.index("config_decoding_for_batch(decode_uuids, local_decode_indices)")
    mark_in_decode = block.index(
        "update_batch_status(decode_uuids, SequenceStatus.IN_DECODE, decode_entry_edge)"
    )
    post_status_sync = block.index(
        "sync_sequence_metadata(decode_uuids)",
        mark_in_decode,
    )

    assert pre_config_sync < config_decode < mark_in_decode < post_status_sync


def test_initial_host_kv_capacity_is_page_rounded_before_metadata_validation():
    seq = SequenceEntry("seq", global_idx=24, prompt_length=6087, max_decode_length=4096)
    pages, rounded_capacity = compute_prefill_host_reservation(
        prompt_length=seq.prompt_length,
        kv_token_budget=seq.kv_token_budget,
        page_size=seq.PAGE_SIZE,
        chunk_size=0,
        initial_gpu_page_buffer=0,
    )
    assert (pages, rounded_capacity) == (96, 96 * seq.PAGE_SIZE)

    seq.status = SequenceStatus.PREFILLED
    seq.assigned_rank = 1
    seq.host_pages_allocated = pages
    seq.host_owned_pages = pages
    seq.host_token_capacity = 6087

    with pytest.raises(RuntimeError, match="host_token_capacity=6087"):
        seq.validate_metadata("unit")

    seq.host_token_capacity = rounded_capacity
    seq.validate_metadata("unit")


def test_worker_prefill_plan_delegates_page_rounding_to_shared_helper():
    method = kv_method_node("_prefill_host_reservation_plan")
    assert any(
        isinstance(call.func, ast.Name)
        and call.func.id == "compute_prefill_host_reservation"
        for call in ast.walk(method)
        if isinstance(call, ast.Call)
    )


def test_terminal_decode_boundary_allows_only_the_final_capacity_gap():
    """EOS/length completion is released before another forward is issued."""
    seq = SequenceEntry("seq", global_idx=25, prompt_length=100, max_decode_length=4000)
    seq.status = SequenceStatus.IN_DECODE
    seq.assigned_rank = 1
    seq.decoded_length = 3357
    seq.current_context_length = 3457
    seq.host_pages_allocated = 54
    seq.host_owned_pages = 54
    seq.host_token_capacity = 3456
    seq.gpu_pages_allocated = 54
    seq.eos_reached = True

    with pytest.raises(RuntimeError, match="host_token_capacity=3456"):
        seq.validate_metadata("unit")
    seq.validate_metadata("unit", allow_terminal_capacity_gap=True)

    seq.eos_reached = False
    with pytest.raises(RuntimeError, match="host_token_capacity=3456"):
        seq.validate_metadata("unit", allow_terminal_capacity_gap=True)


def test_unified_trajectory_eviction_does_not_require_legacy_token_tensor():
    seq = SequenceEntry("seq", global_idx=24, prompt_length=100, max_decode_length=900)
    seq.status = SequenceStatus.EVICTED
    seq.assigned_rank = 1
    seq.prompt_length = 110
    seq.original_prompt_length = 100
    seq.decoded_length = 10
    seq.current_context_length = 110
    seq.total_decoded_before_eviction = 10
    seq.reentry_decoded_baseline = 0
    seq._buffer_slot = 3

    seq.validate_metadata("unit")


def test_synchronous_host_to_gpu_load_uses_dual_dsa_path():
    # S10c: the load runs in KVCapacityEngine; its source segment is located
    # by AST, not by tab delimiters.
    body = ast.get_source_segment(
        KV_CAPACITY_SOURCE.read_text(), kv_method_node("_load_host_kv_to_gpu")
    )
    assert body is not None

    dual_branch = body.index("if isinstance(manager, DualKVCacheCoordinator):")
    # D6.4: the load takes the decode phase context and hands the SAME context
    # to the two siblings that were already context-shaped.
    dual_prepare = body.index(
        "pointers = self._prepare_dual_kv_load_pointers(ctx, manager, global_sequence_ids)"
    )
    dual_launch = body.index("load_task = self._launch_dual_host_kv_load(ctx, pointers)")
    primary_only_call = body.index("k_ptrs, v_ptrs = manager.get_padded_3d_page_pointers()")

    assert dual_branch < dual_prepare < dual_launch < primary_only_call
    assert "async_load_layer_paged_kv_to_device_dual" not in body
    assert "host_paged_kv_worker_view_aux" not in body
