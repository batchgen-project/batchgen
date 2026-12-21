"""Run ``BoundaryExecutor.apply`` on CPU from a hand-built decode context.

Every earlier test of the boundary carry-out is a source-level (AST) check.
This file is the first that EXECUTES ``apply``: a real ``DecodePhaseContext``
is assembled by hand — a real ``SequenceBatch`` pool, a real ``SequenceTable``
and a real ``TrajectoryStore`` — and the executor runs against it with no
stand-in worker object anywhere. Only the device-side collaborators are
recording fakes: the GPU paged-KV manager, the host paged-KV worker view and
the ``torch.distributed`` namespace (single rank, world_size 1, so no
collective may ever be reached — the fake records any call so the tests can
assert none happened).

Covered boundary outcomes, one test each:

* completion: tokens gathered and reported once, GPU pages freed, host pages
  released, the row leaves the returned decode set;
* on-hold: GPU pages freed, host pages kept, scalars zeroed;
* GPU page extension failure after a passing preflight (the branch a GPU run
  cannot produce by configuration): the row goes ON_HOLD with an
  ``extension_failed`` event and its pages freed;
* all rows completed: the early-return tuple shape.
"""

from __future__ import annotations

import importlib
import sys
import time
import types
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.triton_cpu_stub import install_triton_cpu_stub

install_triton_cpu_stub()


def _install_native_loader_stub() -> None:
    """Serve ``batchgen.runtime.native_loader`` when the compiled runtime is absent.

    ``kv_capacity_engine`` imports the dual host-KV coordinator, which imports
    the native core engine at module scope. On a CPU-only box without the
    compiled extension that import chain needs a stand-in; no native call ever
    runs in these tests. Nothing is installed when the real module imports.
    """
    if "batchgen.runtime.native_loader" in sys.modules:
        return
    try:
        importlib.import_module("batchgen.runtime.native_loader")
    except Exception:
        stub = types.ModuleType("batchgen.runtime.native_loader")
        stub.core_engine = SimpleNamespace()
        sys.modules["batchgen.runtime.native_loader"] = stub


_install_native_loader_stub()

import batchgen.sequence.lifespan as lifespan  # noqa: E402
import batchgen.worker.admission.boundary_executor as boundary_executor_module  # noqa: E402
import batchgen.worker.kv_capacity_engine as kv_capacity_engine_module  # noqa: E402
from batchgen.sequence import SequenceBatch, SequenceEntry, SequenceStatus  # noqa: E402
from batchgen.sequence.lifespan import SeqEvent  # noqa: E402
from batchgen.worker.admission.boundary_executor import (  # noqa: E402
    BoundaryExecutor,
    CompletionIO,
)
from batchgen.worker.admission.context import (  # noqa: E402
    DecodePhaseContext,
    RankFacts,
    SchedulingState,
)
from batchgen.worker.admission.plan import (  # noqa: E402
    StatusEdge,
    Transition,
    TransitionPlan,
    apply_or_raise,
)
from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel  # noqa: E402
from batchgen.worker.engine.continuous_batching import (  # noqa: E402
    BoundaryDecisions,
    FastBoundaryTimingStats,
)
from batchgen.worker.gpu_residency import GpuResidencySet  # noqa: E402
from batchgen.worker.rank_context import RankContext  # noqa: E402
from batchgen.worker.state.sequence_table import SequenceTable  # noqa: E402
from batchgen.worker.state.trajectory_store import TrajectoryStore  # noqa: E402

PAGE = SequenceEntry.PAGE_SIZE

UUID_A = "seq-a"
UUID_B = "seq-b"
GID_A = 100
GID_B = 101


def _residency(*uuids):
    """A seeded owner, exactly as the worker's allocation path builds one."""
    owner = GpuResidencySet()
    for uuid in uuids:
        owner.mark_resident(uuid)
    return owner


# --------------------------------------------------------------------------- #
#  Fakes: device-side collaborators only, each recording its calls            #
# --------------------------------------------------------------------------- #


class FakeGpuManager:
    """Stands in for the GPU paged-KV cache manager (``ctx.gpu_kv`` and the
    ``gpu_manager`` argument — one object in the real worker)."""

    is_initialized = True

    def __init__(self, num_free_pages=100, extend_raises=False):
        self.num_free_pages = num_free_pages
        self.extend_raises = extend_raises
        self.freed = []      # one list of global ids per free_pages_for_sequences
        self.rebuilds = []   # one list of global ids per rebuild_page_table
        self.extends = []    # (global_id, total_tokens) per extend_pages_for_sequence
        self.pages = {GID_A: 2, GID_B: 2}
        self.trims = []

    def free_page_count_fast(self):
        return self.num_free_pages

    def get_stats(self):
        return SimpleNamespace(num_free_pages=self.num_free_pages)

    def free_pages_for_sequences(self, global_ids):
        self.freed.append(list(global_ids))
        for gid in global_ids:
            self.num_free_pages += self.pages.pop(gid)

    def allocate_pages_for_sequences(self, global_ids, tokens):
        for gid, count in zip(global_ids, tokens, strict=True):
            assert gid not in self.pages
            self.pages[gid] = count // PAGE
            self.num_free_pages -= self.pages[gid]

    def rebuild_page_table(self, global_ids):
        self.rebuilds.append(list(global_ids))

    def extend_pages_for_sequence(self, global_id, total_tokens):
        self.extends.append((int(global_id), int(total_tokens)))
        if self.extend_raises:
            raise RuntimeError("allocator rejected the extension")
        added = total_tokens // PAGE - self.pages[global_id]
        assert 0 < added <= self.num_free_pages
        self.num_free_pages -= added
        self.pages[global_id] += added
        return added

    def trim_sequence_pages(self, global_id, count):
        self.trims.append((global_id, count))
        self.pages[global_id] -= count
        self.num_free_pages += count


class FakeHostView:
    """Stands in for the host paged-KV worker view (``ctx.host_view`` and the
    ``worker_view`` argument)."""

    def __init__(self):
        self.released = []       # one list of global ids per release_sequence_pages
        self.unregistered = []   # one list of global ids per unregister_sequences

    def release_sequence_pages(self, global_ids):
        self.released.append(list(global_ids))

    def unregister_sequences(self, global_ids):
        self.unregistered.append(list(global_ids))


class FakeDist:
    """Stands in for ``torch.distributed`` in the executor and the KV engine.

    world_size is 1 in every test, so no collective may be reached; each
    method records so the tests can assert the single-rank path stayed
    collective-free.
    """

    def __init__(self):
        self.calls = []

    def is_initialized(self):
        self.calls.append("is_initialized")
        return False

    def all_reduce(self, *args, **kwargs):
        self.calls.append("all_reduce")

    def barrier(self, *args, **kwargs):
        self.calls.append("barrier")

    def all_gather_object(self, *args, **kwargs):
        self.calls.append("all_gather_object")

    def broadcast_object_list(self, *args, **kwargs):
        self.calls.append("broadcast_object_list")


class RecordingCompletion:
    """The two ``CompletionIO`` callables, recording their calls."""

    def __init__(self, texts):
        self._texts = texts
        self.gather_calls = []   # one list of uuids per gather_completed_tokens
        self.reports = []        # (uuid, gathered_text) per report_completion

    def gather(self, completed_uuids):
        self.gather_calls.append(list(completed_uuids))
        return {uuid: self._texts[uuid] for uuid in completed_uuids}

    def report(self, uuid, gathered_text=None):
        self.reports.append((uuid, gathered_text))


# --------------------------------------------------------------------------- #
#  Context assembly                                                           #
# --------------------------------------------------------------------------- #


def _make_decoding_seq(pool, table, uuid, global_idx):
    """A real pool row walked to IN_DECODE with one decoded page on GPU."""
    seq = SequenceEntry(
        uuid=uuid,
        global_idx=global_idx,
        prompt_length=PAGE,
        max_decode_length=3 * PAGE,
    )
    pool.add_sequence(seq)
    pool.assign_rank(uuid, 0)
    for status in (
        SequenceStatus.IN_PREFILL,
        SequenceStatus.PREFILLED,
        SequenceStatus.IN_DECODE,
    ):
        apply_or_raise(
            pool, TransitionPlan(StatusEdge.DECODE_ENTRY, (Transition(uuid, status),))
        )
    seq.decoded_length = PAGE
    seq.current_context_length = 2 * PAGE
    seq.gpu_pages_allocated = 2
    seq.had_initial_gpu_reservation = True
    seq.host_pages_allocated = 4
    seq.host_owned_pages = 4
    seq.host_token_capacity = 4 * PAGE
    table.bind(uuid)
    return seq


def _harness(monkeypatch, *, gpu_free=100, extend_raises=False):
    """Two decoding rows on rank 0 of a world of 1, all collaborators fakes."""
    fake_dist = FakeDist()
    monkeypatch.setattr(boundary_executor_module, "dist", fake_dist)
    monkeypatch.setattr(kv_capacity_engine_module, "dist", fake_dist)

    pool = SequenceBatch()
    table = SequenceTable()
    seq_a = _make_decoding_seq(pool, table, UUID_A, GID_A)
    seq_b = _make_decoding_seq(pool, table, UUID_B, GID_B)

    gpu = FakeGpuManager(num_free_pages=gpu_free, extend_raises=extend_raises)
    view = FakeHostView()
    facts = RankFacts(
        rank=0,
        world_size=1,
        local_rank=0,
        local_world_size=1,
        rank_ctx=RankContext(
            rank=0, world_size=1, local_rank=0, local_world_size=1,
            decode_group_size=1,
        ),
        attn_tp_size=1,
        device="cpu",
        page_size=PAGE,
        enable_prefix_cache=False,
        enable_host_kv_eviction=False,
        host_kv_chunk_size=PAGE,
    )
    sched = SchedulingState(
        pool=pool, seq_table=table, trajectories=TrajectoryStore(), prefix=None
    )
    ctx = DecodePhaseContext(
        facts=facts,
        sched=sched,
        gpu_kv=gpu,
        host_view=view,
        core_engine=None,
        gpu_resident=_residency(UUID_A, UUID_B),
        prefix_coordinator=None,
        prefix_runtime=None,
        chunk_sizer=None,
    )
    completion = RecordingCompletion({UUID_A: "text-a", UUID_B: "text-b"})
    return SimpleNamespace(
        pool=pool, table=table, ctx=ctx, gpu=gpu, view=view, dist=fake_dist,
        completion=completion, seq_a=seq_a, seq_b=seq_b, async_dma=DecodeRoundAsyncChannel(),
    )


def _decisions(**overrides):
    base = dict(
        completed_uuids=[],
        active_uuids=[],
        host_growth_uuids=[],
        host_growth_pages=[],
        growth_feasible=False,
        host_evicted_uuids=[],
        onhold_uuids=[],
        seqs_needing_extension=[],
        new_load_uuids=[],
        decode_uuids_final=[],
    )
    base.update(overrides)
    return BoundaryDecisions(**base)


def _apply(h, decisions):
    """Call ``apply`` the way the boundary does: pre-decision decode set in."""
    decode_uuids = [
        uuid for uuid in (UUID_A, UUID_B)
        if h.pool.get_sequence(uuid).status == SequenceStatus.IN_DECODE
    ]
    batch = [h.table.uuid_to_local[uuid] for uuid in decode_uuids]
    timing = FastBoundaryTimingStats()
    now = time.perf_counter()
    result = BoundaryExecutor().apply(
        h.ctx,
        CompletionIO(
            gather_completed_tokens=h.completion.gather,
            report_completion=h.completion.report,
        ),
        decisions,
        decode_uuids,
        batch,
        gpu_manager=h.gpu,
        worker_view=h.view,
        register_async_load=h.async_dma.register_async_load,
        global_seq_state={},
        chunk_size=PAGE,
        timing=timing,
        kv_engine=kv_capacity_engine_module.KVCapacityEngine(),
        boundary_start=now,
        t0=now,
    )
    return result, timing


# --------------------------------------------------------------------------- #
#  1. Completion                                                              #
# --------------------------------------------------------------------------- #


def test_completion_releases_pages_and_reports_once(monkeypatch):
    h = _harness(monkeypatch)
    result, timing = _apply(h, _decisions(
        completed_uuids=[UUID_A],
        active_uuids=[UUID_B],
        decode_uuids_final=[UUID_B],
    ))

    # Completion outlet: one gather of the completed set, one report per row,
    # carrying the gathered text.
    assert h.completion.gather_calls == [[UUID_A]]
    assert h.completion.reports == [(UUID_A, "text-a")]

    # Pool statuses: the completed row moved, the other stayed decoding.
    assert h.seq_a.status == SequenceStatus.COMPLETED
    assert h.seq_b.status == SequenceStatus.IN_DECODE

    # GPU pages freed on the fake manager; host pages released on the fake
    # view; the survivor's page table rebuilt from the remaining decode set.
    assert h.gpu.freed == [[GID_A]]
    assert h.view.released == [[GID_A]]
    assert h.gpu.rebuilds == [[GID_B]]

    # Per-sequence scalars zeroed on the completed row only.
    assert h.seq_a.gpu_pages_allocated == 0
    assert h.seq_a.host_pages_allocated == 0
    assert h.seq_a.host_owned_pages == 0
    assert h.seq_a.host_token_capacity == 0
    assert h.seq_b.gpu_pages_allocated == 2
    assert h.seq_b.host_pages_allocated == 4
    assert h.ctx.gpu_resident == {UUID_B}

    # Returned tuple: the completed row left the decode set; no load launched.
    decode_uuids, batch, task, loads, ll, lg, no_rows_left, tensors = result
    assert decode_uuids == [UUID_B]
    assert batch == [h.table.uuid_to_local[UUID_B]]
    assert (task, loads, ll, lg, no_rows_left, tensors) == (
        None, [], [], [], False, None
    )
    assert timing.total_completed_cumulative == 1

    # Single rank: no collective was reached.
    assert h.dist.calls == []


# --------------------------------------------------------------------------- #
#  2. On-hold                                                                 #
# --------------------------------------------------------------------------- #


def test_onhold_frees_gpu_pages_but_keeps_host_pages(monkeypatch):
    h = _harness(monkeypatch)
    result, _ = _apply(h, _decisions(
        active_uuids=[UUID_A, UUID_B],
        onhold_uuids=[UUID_A],
        decode_uuids_final=[UUID_B],
    ))

    assert h.seq_a.status == SequenceStatus.ON_HOLD
    assert h.seq_a.gpu_pages_allocated == 0
    # GPU pages freed through the manager's bulk path...
    assert h.gpu.freed == [[GID_A]]
    # ...but the host-side KV stays: nothing released or unregistered.
    assert h.view.released == []
    assert h.view.unregistered == []
    assert h.seq_a.host_pages_allocated == 4
    assert h.seq_a.host_owned_pages == 4
    # Off the GPU-resident set; the survivor remains.
    assert h.ctx.gpu_resident == {UUID_B}
    assert h.seq_b.status == SequenceStatus.IN_DECODE

    decode_uuids, batch, task, loads, ll, lg, no_rows_left, tensors = result
    assert decode_uuids == [UUID_B]
    assert batch == [h.table.uuid_to_local[UUID_B]]
    assert no_rows_left is False
    assert (task, loads, ll, lg, tensors) == (None, [], [], [], None)
    assert h.completion.reports == []
    assert h.dist.calls == []


# --------------------------------------------------------------------------- #
#  3. GPU page extension failure                                              #
# --------------------------------------------------------------------------- #


def test_exact_extension_grants_and_reclaim_before_next_write(monkeypatch):
    h = _harness(monkeypatch, gpu_free=4)
    h.seq_b.decoded_length -= 1
    h.seq_b.current_context_length -= 1
    rows = [UUID_A, UUID_B]
    _apply(h, _decisions(
        active_uuids=rows, decode_uuids_final=rows, seqs_needing_extension=[UUID_A],
        extension_pages={UUID_A: 2, UUID_B: 2},
    ))
    assert h.gpu.extends == [(GID_A, 4 * PAGE), (GID_B, 4 * PAGE)]
    assert h.gpu.pages == {GID_A: 4, GID_B: 4}
    assert (h.seq_a.gpu_lookahead_pages, h.seq_b.gpu_lookahead_pages) == (1, 2)
    for seq in (h.seq_a, h.seq_b):
        seq.validate_metadata("after lookahead")
        assert seq.gpu_pages_allocated == 4
    assert h.gpu.num_free_pages == 0

    # Return B's last two unused pages so that A can keep decoding.
    _apply(h, _decisions(active_uuids=rows, decode_uuids_final=rows,
                         trim_pages={UUID_B: 2}))
    assert h.gpu.trims == [(GID_B, 2)]
    assert (h.seq_b.gpu_pages_allocated, h.seq_b.gpu_lookahead_pages) == (2, 0)
    h.seq_b.validate_metadata("after trim")
    assert h.gpu.num_free_pages == 2


def test_optional_grant_is_rolled_back_on_failed_mandatory_extension(monkeypatch):
    h = _harness(monkeypatch)
    h.seq_b.current_context_length -= 1
    h.seq_b.decoded_length -= 1
    extend = h.gpu.extend_pages_for_sequence

    def fail_second(gid, tokens):
        if gid == GID_A:
            raise RuntimeError("allocator rejected the extension")
        return extend(gid, tokens)

    h.gpu.extend_pages_for_sequence = fail_second
    result, _ = _apply(h, _decisions(
        active_uuids=[UUID_B, UUID_A], seqs_needing_extension=[UUID_A],
        extension_pages={UUID_B: 2, UUID_A: 1},
    ))
    assert result[0] == [UUID_B]
    assert h.gpu.trims == [(GID_B, 2)]
    assert h.gpu.pages == {GID_B: 2}
    assert h.seq_a.status == SequenceStatus.ON_HOLD
    assert h.seq_b.status == SequenceStatus.IN_DECODE
    assert (h.seq_b.gpu_pages_allocated, h.seq_b.gpu_lookahead_pages) == (2, 0)


@pytest.mark.parametrize("pages", [0, -1, True, 1.5, 3])
def test_invalid_extension_plan_is_fatal_before_allocator_mutation(monkeypatch, pages):
    h = _harness(monkeypatch)
    with pytest.raises(RuntimeError, match="invalid GPU extension"):
        _apply(h, _decisions(
            active_uuids=[UUID_A, UUID_B], seqs_needing_extension=[UUID_A, UUID_B],
            extension_pages={UUID_A: 1, UUID_B: pages},
        ))
    assert h.gpu.extends == h.gpu.freed == []


def test_allocator_count_mismatch_cannot_trigger_recoverable_hold(monkeypatch):
    h = _harness(monkeypatch)
    h.gpu.extend_pages_for_sequence = lambda *_args: 0
    with pytest.raises(RuntimeError, match="allocator added 0 pages, expected 1"):
        _apply(h, _decisions(
            active_uuids=[UUID_A, UUID_B], seqs_needing_extension=[UUID_A, UUID_B],
            extension_pages={UUID_A: 1, UUID_B: 1},
        ))
    assert h.gpu.freed == []
    assert h.seq_a.status == SequenceStatus.IN_DECODE


def test_remote_invalid_plan_reaches_every_rank_through_the_preflight(monkeypatch):
    h = _harness(monkeypatch)
    ctx = replace(h.ctx, facts=replace(h.ctx.facts, world_size=2))
    h.dist.is_initialized = lambda: True
    h.dist.ReduceOp = SimpleNamespace(MIN=object())

    def peer_rejects(vote, op):
        assert op is h.dist.ReduceOp.MIN and vote.item() == 1
        vote.fill_(-1)

    h.dist.all_reduce = peer_rejects
    with pytest.raises(RuntimeError, match="a peer reported"):
        kv_capacity_engine_module.KVCapacityEngine()._collective_gpu_kv_allocation_preflight(ctx, 1, 1)


def test_dual_pool_trim_validates_both_private_tails_before_any_release():
    from batchgen.kv_cache.dual_kv_cache_coordinator import (
        DualKVCacheCoordinator,
    )
    from batchgen.kv_cache.gpu_paged_kv_manager import (
        GPUPagedKVCacheManager,
        _SequenceState,
        _TensorStack,
    )

    def pool():
        obj = object.__new__(GPUPagedKVCacheManager)
        obj._is_initialized = True
        obj._free_pages = _TensorStack(3)
        obj._sequences = {GID_A: _SequenceState(obj._free_pages.pop(3))}
        obj._gpu_page_refcounts = {2: 2, 1: 1, 0: 1}
        obj._gpu_page_to_shared_key = {2: 42}
        obj._cached_decode_write_plan = object()
        return obj

    dual = object.__new__(DualKVCacheCoordinator)
    dual.primary, dual.auxiliary = pool(), pool()
    dual._keyed_pages_assigned = True
    dual.auxiliary._gpu_page_to_shared_key[1] = 9
    with pytest.raises(RuntimeError, match="not a private"):
        dual.trim_sequence_pages(GID_A, 2)
    del dual.auxiliary._gpu_page_to_shared_key[1]
    dual.auxiliary._gpu_page_refcounts[1] = 2
    with pytest.raises(RuntimeError, match="not a private"):
        dual.trim_sequence_pages(GID_A, 2)
    for manager in (dual.primary, dual.auxiliary):
        assert manager._sequences[GID_A].pages.tolist() == [2, 1, 0]
        assert manager._free_pages.size == 0
    dual.auxiliary._gpu_page_refcounts[1] = 1
    dual.trim_sequence_pages(GID_A, 2)
    for manager in (dual.primary, dual.auxiliary):
        assert manager._sequences[GID_A].pages.tolist() == [2]
        assert manager._gpu_page_refcounts == {2: 2}
        assert manager._gpu_page_to_shared_key == {2: 42}
        assert manager._free_pages.size == 2
        assert manager._cached_decode_write_plan is None


def test_last_completion_can_fund_a_load_with_private_unwritten_pages(monkeypatch):
    h = _harness(monkeypatch, gpu_free=0)
    _apply(h, _decisions(active_uuids=[UUID_A, UUID_B], onhold_uuids=[UUID_B],
                         decode_uuids_final=[UUID_A]))
    h.seq_b.host_pages_allocated = h.seq_b.host_owned_pages = 3
    h.seq_b.host_token_capacity = 3 * PAGE
    h.gpu.get_padded_3d_page_pointers = lambda: (object(), object())
    h.view.async_load_layer_paged_kv_to_device = Mock(return_value=object())
    result, timing = _apply(h, _decisions(
        completed_uuids=[UUID_A], active_uuids=[],
        new_load_uuids=[UUID_B], load_pages={UUID_B: 4},
    ))
    rows, batch, task, loads, local, gids, empty, tensors = result
    assert (rows, batch, loads, gids, empty) == ([], [], [UUID_B], [GID_B], False)
    assert timing.num_loaded == 1
    assert h.gpu.extends == [(GID_B, 4 * PAGE)]
    assert h.gpu.pages == {GID_B: 4}
    assert h.seq_b.gpu_pages_allocated == 0
    assert h.seq_b.status == SequenceStatus.ON_HOLD
    assert tensors["active_page_counts"].tolist() == [3]
    assert tensors["active_page_counts"] is (
        h.view.async_load_layer_paged_kv_to_device.call_args.kwargs["active_page_counts"]
    )
    assert task is h.async_dma.pending_async_load_task
    resumed = kv_capacity_engine_module.KVCapacityEngine()._finalize_async_load_minimal(
        h.ctx, task, loads, local, gids, rows, batch, h.gpu, {}, lambda: None,
    )
    assert resumed == ([UUID_B], local)
    assert h.seq_b.status == SequenceStatus.IN_DECODE
    assert (h.seq_b.gpu_pages_allocated, h.seq_b.gpu_lookahead_pages) == (4, 1)
    assert UUID_B in h.ctx.gpu_resident
    h.seq_b.validate_metadata("integrated load")


def test_extension_failure_moves_sequence_on_hold(monkeypatch):
    """The allocator rejects after a passing stats preflight.

    The stats snapshot shows enough free pages, so the collective preflight
    passes; ``extend_pages_for_sequence`` then raises. The executor must
    convert that into ON_HOLD with pages freed, never leave the row decoding
    with ``cache_seqlens`` beyond its allocation.
    """
    monkeypatch.setattr(lifespan, "ENABLED", True)
    h = _harness(monkeypatch, extend_raises=True)
    result, _ = _apply(h, _decisions(
        active_uuids=[UUID_A, UUID_B],
        seqs_needing_extension=[UUID_A],
        extension_pages={UUID_A: 1},
        decode_uuids_final=[UUID_A, UUID_B],
    ))

    # The exact next-write endpoint crosses into one new page: three total.
    assert h.gpu.extends == [(GID_A, 3 * PAGE)]

    # The failed row is ON_HOLD with zeroed GPU scalars and freed pages.
    assert h.seq_a.status == SequenceStatus.ON_HOLD
    assert h.seq_a.gpu_pages_allocated == 0
    assert h.gpu.freed == [[GID_A]]
    assert UUID_A not in h.ctx.gpu_resident

    # The ON_HOLD event carries the extension-failure trigger.
    onhold_events = [
        record for record in h.seq_a._lifespan_log
        if record.event == SeqEvent.ON_HOLD
    ]
    assert [record.detail for record in onhold_events] == [
        "trigger=extension_failed"
    ]

    # Host pages stay; the row can re-enter decode from host KV later.
    assert h.view.released == []
    assert h.seq_a.host_pages_allocated == 4

    # The other sequence keeps decoding and the failed row left the batch.
    assert h.seq_b.status == SequenceStatus.IN_DECODE
    decode_uuids, batch, task, loads, ll, lg, no_rows_left, tensors = result
    assert decode_uuids == [UUID_B]
    assert batch == [h.table.uuid_to_local[UUID_B]]
    assert no_rows_left is False
    assert (task, loads, ll, lg, tensors) == (None, [], [], [], None)
    assert h.dist.calls == []


# --------------------------------------------------------------------------- #
#  4. No decode rows left                                                     #
# --------------------------------------------------------------------------- #


def test_all_completed_takes_early_return_shape(monkeypatch):
    h = _harness(monkeypatch)
    result, timing = _apply(h, _decisions(
        completed_uuids=[UUID_A, UUID_B],
        active_uuids=[],
        decode_uuids_final=[],
    ))

    assert result == ([], [], None, [], [], [], True, None)
    assert timing.total_completed_cumulative == 2

    # Both rows fully completed and released.
    assert h.seq_a.status == SequenceStatus.COMPLETED
    assert h.seq_b.status == SequenceStatus.COMPLETED
    assert h.gpu.freed == [[GID_A, GID_B]]
    assert h.view.released == [[GID_A, GID_B]]
    # No remaining rows: no page-table rebuild.
    assert h.gpu.rebuilds == []
    assert h.ctx.gpu_resident == set()
    assert h.completion.gather_calls == [[UUID_A, UUID_B]]
    assert sorted(h.completion.reports) == [
        (UUID_A, "text-a"), (UUID_B, "text-b"),
    ]
    assert h.dist.calls == []


def test_page_table_failure_after_launch_preserves_task_and_pointers(monkeypatch):
    h = _harness(monkeypatch)
    task, keys, values = object(), object(), object()
    h.gpu.allocate_pages_for_sequences = lambda ids, tokens: None
    h.gpu.get_padded_3d_page_pointers = lambda: (keys, values)
    h.gpu.export_active_sequence_page_counts = lambda: (2,)
    launched = False

    def launch(**kwargs):
        nonlocal launched
        launched = True
        return task

    h.view.async_load_layer_paged_kv_to_device = launch
    rebuild = h.gpu.rebuild_page_table

    def rebuild_until_load_launched(ids):
        if launched:
            raise RuntimeError("page table restore failed")
        rebuild(ids)

    h.gpu.rebuild_page_table = rebuild_until_load_launched
    with pytest.raises(RuntimeError, match="page table restore failed"):
        _apply(h, _decisions(
            active_uuids=[UUID_A], new_load_uuids=[UUID_B], load_pages={UUID_B: 3},
        ))
    assert h.async_dma.pending_async_load_task is task
    assert h.async_dma.async_load_tensors[:2] == (keys, values)


def test_boundary_requires_kv_before_touching_rank_state():
    from batchgen.worker.admission.boundary_executor import page_boundary_fast
    from batchgen.worker.admission.boundary_planner import BoundaryPlanner

    with pytest.raises(ValueError, match="requires kv_engine"):
        BoundaryPlanner().plan(None, None, 0, [], None, None, 0, kv_engine=None)
    with pytest.raises(ValueError, match="requires kv_engine"):
        BoundaryExecutor().apply(
            None, None, None, [], [], None, None, {}, 0, None, 0, 0, kv_engine=None,
        )
    with pytest.raises(ValueError, match="requires kv_engine"):
        page_boundary_fast(
            None, [], [], None, None, [], [], [], timing=None,
            dispatch_page_boundary=None, kv_engine=None,
        )


def test_page_boundary_fast_direct_owners_checks_unread_and_advances_boundary_count(monkeypatch):
    import batchgen.worker.decode_engine as decode_engine_module
    from batchgen.worker.admission.boundary_executor import page_boundary_fast
    from batchgen.worker.decode_state import DecodeRuntimeState
    from batchgen.worker.deferred_readback import DeferredTokenReadbackError
    from batchgen.worker.kv_capacity_state import KVCapacityState
    from batchgen.worker.phase_runtime import PhaseRuntime

    h = _harness(monkeypatch)
    h.gpu.page_table_gpu_table = None
    h.gpu.page_table_slot_order = None
    monkeypatch.setattr(decode_engine_module, "dist", h.dist)
    decode_state = DecodeRuntimeState()
    kv_state = KVCapacityState(gpu_residency_set=h.ctx.gpu_resident)
    kv_state.update_host_kv_views(worker_view=h.view)
    kv_state.update_gpu_pool_state(manager=h.gpu)
    phase_runtime = PhaseRuntime()

    kv_engine = SimpleNamespace(
        _wait_pending_kv_append_tasks=lambda ctx, *, async_dma, **kw: 0,
        _finalize_async_load_minimal=lambda *a, **kw: ([], []),
        rebuild_page_table_for_batch=lambda *a, **kw: None,
        _get_effective_chunk_size=lambda ctx: PAGE,
        _check_host_kv_watermark_trigger=lambda **kw: False,
        _get_host_kv_utilization=lambda ctx: {},
        _credit_reclaimable_prefix_pages=lambda ctx, stats: stats,
    )
    rank_sync = SimpleNamespace(
        sync_decode_moe_rank_counts=lambda ctx, batch, *, reason, decode_state: 0
    )
    planner = SimpleNamespace(
        plan=lambda ctx, is_done, max_bsz, uuids, gpu, timing, t0, **kw: (
            _decisions(active_uuids=[UUID_A], decode_uuids_final=[UUID_A]),
            {},
            h.view,
            PAGE,
            t0,
        )
    )
    completion = CompletionIO(
        gather_completed_tokens=h.completion.gather,
        report_completion=h.completion.report,
    )

    # Unread deferred tokens fail loud directly off decode_state.
    decode_state.decode_tokens_unread = True
    with pytest.raises(DeferredTokenReadbackError, match="sampled-token readback"):
        page_boundary_fast(
            h.ctx,
            [UUID_A],
            [h.table.uuid_to_local[UUID_A]],
            h.gpu,
            None,
            [],
            [],
            [],
            timing=FastBoundaryTimingStats(),
            decode_state=decode_state,
            kv_state=kv_state,
            async_dma=h.async_dma,
            rank_sync=rank_sync,
            dispatch_page_boundary=decode_engine_module.dispatch_page_boundary,
            kv_engine=kv_engine,
            phase_runtime=phase_runtime,
            boundary_planner=planner,
            boundary_executor=BoundaryExecutor(),
            completion=completion,
            is_sequence_completed=lambda _s: False,
        )

    # Clear unread flag -> runs full direct-owner path and increments boundary_count.
    decode_state.decode_tokens_unread = False
    assert decode_state.boundary_count == 0
    out = page_boundary_fast(
        h.ctx,
        [UUID_A],
        [h.table.uuid_to_local[UUID_A]],
        h.gpu,
        None,
        [],
        [],
        [],
        timing=FastBoundaryTimingStats(),
        decode_state=decode_state,
        kv_state=kv_state,
        async_dma=h.async_dma,
        rank_sync=rank_sync,
        dispatch_page_boundary=decode_engine_module.dispatch_page_boundary,
        kv_engine=kv_engine,
        phase_runtime=phase_runtime,
        boundary_planner=planner,
        boundary_executor=BoundaryExecutor(),
        completion=completion,
        is_sequence_completed=lambda _s: False,
    )
    assert out[0] == [UUID_A]
    assert out[7] is False
    assert decode_state.boundary_count == 1
