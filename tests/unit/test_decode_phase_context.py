"""CPU checks for the frozen decode admission context.

The worker-side AST builder lift is retired with the Wave 3/4 shells: the
context is now pinned directly on the real ``batchgen.worker.admission.context``
types. The original invariant — the built context is a frozen snapshot that
captures state objects only, never the worker or a bound worker method — is
restated at the engine level as: the three context types are frozen
dataclasses with a pinned field inventory and no behaviour of their own.
"""

from __future__ import annotations

import dataclasses

import pytest

from batchgen.worker.admission.context import (
    DecodePhaseContext,
    RankFacts,
    SchedulingState,
)
from batchgen.worker.gpu_residency import GpuResidencySet


def _make_context(**overrides) -> DecodePhaseContext:
    """A real context built from distinct plain state objects."""
    values = dict(
        facts=RankFacts(
            rank=2,
            world_size=4,
            local_rank=0,
            local_world_size=2,
            rank_ctx=None,
            attn_tp_size=2,
            device="cpu",
            page_size=64,
            enable_prefix_cache=True,
            enable_host_kv_eviction=True,
            host_kv_chunk_size=256,
        ),
        sched=SchedulingState(
            pool=object(),
            seq_table=object(),
            trajectories=object(),
            prefix=object(),
        ),
        gpu_kv=object(),
        host_view=object(),
        core_engine=object(),
        gpu_resident=GpuResidencySet(),
        prefix_coordinator=object(),
        prefix_runtime=object(),
        chunk_sizer=None,
        parallel_manager=object(),
    )
    values.update(overrides)
    return DecodePhaseContext(**values)


def test_context_types_are_frozen():
    context = _make_context()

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


def test_context_types_hold_state_only_and_pin_their_field_inventory():
    """The context carries state objects only, never a bound worker method.

    The retired worker builder was pinned not to capture the worker or its
    bound methods; the engine-level equivalent is that the frozen types
    declare no behaviour of their own and their field inventories are exact.
    """
    for dataclass_type in (RankFacts, SchedulingState, DecodePhaseContext):
        behaviour = [
            name
            for name, value in vars(dataclass_type).items()
            if callable(value) and not name.startswith("__")
        ]
        assert behaviour == [], (
            f"{dataclass_type.__name__} must hold state only; the decode "
            f"engines own the behaviour, found {behaviour}"
        )

    assert tuple(f.name for f in dataclasses.fields(RankFacts)) == (
        "rank",
        "world_size",
        "local_rank",
        "local_world_size",
        "rank_ctx",
        "attn_tp_size",
        "device",
        "page_size",
        "enable_prefix_cache",
        "enable_host_kv_eviction",
        "host_kv_chunk_size",
        "prefix_cache_debug_stats",
        "shared_prefix_admission",
        "max_step_tokens",
        "crossing_reserve_pages",
        "draft_kv_pages_per_seq",
    )
    assert tuple(f.name for f in dataclasses.fields(SchedulingState)) == (
        "pool",
        "seq_table",
        "trajectories",
        "prefix",
    )
    assert tuple(f.name for f in dataclasses.fields(DecodePhaseContext)) == (
        "facts",
        "sched",
        "gpu_kv",
        "host_view",
        "core_engine",
        "gpu_resident",
        "prefix_coordinator",
        "prefix_runtime",
        "chunk_sizer",
        "lifecycle_observer",
        "parallel_manager",
        "host_view_aux",
    )


def test_context_carries_the_auxiliary_host_view():
    """The Host page release reads the auxiliary region from the context."""
    assert _make_context().host_view_aux is None
    aux = object()
    assert _make_context(host_view_aux=aux).host_view_aux is aux


def test_context_carries_the_prefix_state_object():
    """The pool-segment release reads the prefix-reuse state from the context."""
    prefix = object()
    context = _make_context(
        sched=SchedulingState(
            pool=object(), seq_table=object(), trajectories=object(), prefix=prefix
        )
    )
    assert context.sched.prefix is prefix


def test_context_has_no_legacy_kv_stats_dual_path_flags():
    """K9 single canonical path: legacy KV_STATS_NATIVE/COMPARE flags are retired."""
    field_names = {f.name for f in dataclasses.fields(RankFacts)}
    assert "kv_stats_native" not in field_names
    assert "kv_stats_compare" not in field_names
    context = _make_context()
    assert not hasattr(context.facts, "kv_stats_native")
    assert not hasattr(context.facts, "kv_stats_compare")
