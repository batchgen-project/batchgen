"""CPU checks for the frozen decode admission context."""

from __future__ import annotations

import dataclasses
import inspect
from types import SimpleNamespace

import pytest

from batchgen.worker.admission.context import (
    DecodePhaseContext,
    RankFacts,
    SchedulingState,
)
from batchgen.worker.gpu_residency import GpuResidencySet
from tests.worker_method_source import load_worker_methods


_build_context = load_worker_methods(
    ["_build_decode_phase_context"],
    {
        "DecodePhaseContext": DecodePhaseContext,
        "RankFacts": RankFacts,
        "SchedulingState": SchedulingState,
    },
)["_build_decode_phase_context"]


class _Worker:
    rank = 2
    world_size = 4
    local_rank = 0
    local_world_size = 2
    rank_ctx = SimpleNamespace()
    torch_device = "cpu"
    PAGE_SIZE = 64
    page_size = 64
    max_step_tokens = 1
    crossing_reserve_pages = 0
    draft_kv_pages_per_seq = 0
    decode_lifecycle_observer = None
    DECISION_INTERVAL = 128
    enable_prefix_cache = True
    enable_host_kv_eviction = True
    host_kv_chunk_size = 256
    prefix_cache_debug_stats = False
    _kv_stats_native = True
    _kv_stats_compare = False
    shared_prefix_admission = True
    global_batch = object()
    seq_table = object()
    _traj = object()
    _prefix = object()
    gpu_paged_kv_cache_manager = object()
    host_paged_kv_worker_view = object()
    core_engine = object()
    _sequences_with_gpu_kv = GpuResidencySet()
    prefix_cache_coordinator = object()
    prefix_cache_runtime_config = object()
    adaptive_chunk_sizer = None
    parallel_manager = SimpleNamespace(attn_tp_size=2)

    def _decode_attn_tp_size(self):
        return self.parallel_manager.attn_tp_size


def _all_field_values(value):
    if dataclasses.is_dataclass(value):
        for field in dataclasses.fields(value):
            field_value = getattr(value, field.name)
            yield field_value
            yield from _all_field_values(field_value)


def test_context_is_frozen_and_does_not_capture_worker_or_bound_methods():
    worker = _Worker()
    context = _build_context(worker)

    assert isinstance(context, DecodePhaseContext)
    assert isinstance(context.facts, RankFacts)
    assert isinstance(context.sched, SchedulingState)
    for dataclass_type in (RankFacts, SchedulingState, DecodePhaseContext):
        assert dataclasses.is_dataclass(dataclass_type)
        assert dataclass_type.__dataclass_params__.frozen
        instance = context if dataclass_type is DecodePhaseContext else getattr(
            context, "facts" if dataclass_type is RankFacts else "sched"
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            instance.__setattr__(dataclasses.fields(dataclass_type)[0].name, None)

    for value in _all_field_values(context):
        assert value is not worker
        assert not (inspect.ismethod(value) and value.__self__ is worker)


def test_context_carries_the_auxiliary_host_view():
    """The Host page release reads the auxiliary region from the context."""
    worker = _Worker()
    assert _build_context(worker).host_view_aux is None
    worker.host_paged_kv_worker_view_aux = object()
    assert _build_context(worker).host_view_aux is worker.host_paged_kv_worker_view_aux


def test_context_carries_the_prefix_state_object():
    """The pool-segment release reads the prefix-reuse state from the context."""
    worker = _Worker()
    context = _build_context(worker)
    assert context.sched.prefix is worker._prefix


def test_context_has_no_legacy_kv_stats_dual_path_flags():
    """K9 single canonical path: legacy KV_STATS_NATIVE/COMPARE flags are retired."""
    worker = _Worker()
    context = _build_context(worker)
    assert not hasattr(context.facts, "kv_stats_native")
    assert not hasattr(context.facts, "kv_stats_compare")
