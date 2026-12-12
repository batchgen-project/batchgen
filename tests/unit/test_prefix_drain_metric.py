"""The prefix_drain metric row records active_attachments once per drain.

Every completion path reports through the completion outlet after the sequence
reached COMPLETED and its Host pages and prefix attachments were released, so
that is where the step-observability engine observes the live set draining to
empty. The row is edge-triggered: one per drain, re-armed by admission.

Exercised against the real Wave 3/4 owners: ``StepObservabilityEngine``
emits the row over a real ``DecodePhaseContext``, ``IntakePolicy`` re-arms
the real ``PrefixReuseState`` on admission, and ``CompletionOutlet`` is the
single completion funnel.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from batchgen.query_book import release_query_book_slot
from batchgen.sequence import SequenceBatch, SequenceStatus
from batchgen.worker.admission.context import (
    DecodePhaseContext,
    RankFacts,
    SchedulingState,
)
from batchgen.worker.admission.intake import IntakePolicy
from batchgen.worker.admission.plan import (
    StatusEdge,
    Transition,
    TransitionPlan,
    apply_or_raise,
)
from batchgen.worker.completion import CompletionContext, CompletionOutlet
from batchgen.worker.step_observability_engine import StepObservabilityEngine
from tests.worker.worker_fakes import (
    attach_identity,
    attach_prefix_state,
    attach_trajectory_state,
)

WORKER_DIR = Path(__file__).resolve().parents[2] / "batchgen" / "worker"


class _RecordingObs(StepObservabilityEngine):
    """The real engine with its two collaborator seams pinned for the test:
    metric emission is recorded, and the Host resource snapshot is scripted."""

    def __init__(self, harness):
        super().__init__()
        self._harness = harness

    def _emit_prefix_cache_metric(self, ctx, phase, **fields):
        self._harness.emitted.append((phase, fields))

    def _prefix_host_resource_fields(self, ctx):
        return {
            "active_attachments": self._harness.active_attachments,
            "resident_nodes": 3,
        }


class _Harness:
    rank = 1
    world_size = 1
    _response_queue = None

    def __init__(self, *, enable_prefix_cache=True, debug_stats=True):
        self.enable_prefix_cache = enable_prefix_cache
        self.prefix_cache_debug_stats = debug_stats
        attach_trajectory_state(self)
        attach_prefix_state(self)
        self.global_batch = SequenceBatch()
        attach_identity(self, rank=self.rank, world_size=self.world_size,
                        local_world_size=self.world_size)
        self.query_book = {}
        self.active_attachments = 0
        # M3 Slice 2: a run that never turned the trajectory flag on has no
        # restorer, so the drain row carries no trajectory fields. Slice 3a
        # adds the session -> owning-group map, which is None on that same run.
        self._traj.trajectory_restorer = None
        self._traj.trajectory_session_groups = None
        self.emitted = []
        self.obs = _RecordingObs(self)

    def _decode_ctx(self) -> DecodePhaseContext:
        return DecodePhaseContext(
            facts=RankFacts(
                rank=self.rank,
                world_size=self.world_size,
                local_rank=self.rank_ctx.local_rank,
                local_world_size=self.world_size,
                rank_ctx=self.rank_ctx,
                attn_tp_size=1,
                device=torch.device("cpu"),
                page_size=1,
                decision_interval=1,
                enable_prefix_cache=self.enable_prefix_cache,
                enable_host_kv_eviction=False,
                host_kv_chunk_size=1,
                prefix_cache_debug_stats=self.prefix_cache_debug_stats,
            ),
            sched=SchedulingState(
                pool=self.global_batch,
                seq_table=self.seq_table,
                trajectories=self._traj,
                prefix=self._prefix,
            ),
            gpu_kv=None,
            host_view=None,
            core_engine=None,
            gpu_resident=None,
            prefix_coordinator=None,
            prefix_runtime=None,
            chunk_sizer=None,
        )

    def _report_completion(self, uuid, gathered_text=None):
        outlet = CompletionOutlet(
            decode_ctx=self._decode_ctx(),
            completion_ctx=CompletionContext(
                eos_token_ids=frozenset(),
                model_context_length=4096,
                rank=self.rank,
            ),
            query_book=self.query_book,
            tokenizer=None,
            pad_token_id=0,
            detokenization_include_special_tokens=False,
            response_queue=self._response_queue,
            kv_capacity_engine=SimpleNamespace(
                _release_completed_trajectory_slot=lambda ctx, slot: (
                    ctx.sched.trajectories.trajectory_book.release(slot)
                    if slot is not None
                    else None
                ),
                _release_completed_slot_index=lambda ctx, seq, uuid, query_book: (
                    seq.release_buffer_slot(),
                    release_query_book_slot(uuid, query_book=query_book, table=ctx.sched.seq_table),
                ),
            ),
            step_observability_engine=self.obs,
        )
        outlet.report_completion(uuid, gathered_text=gathered_text)

    def _admit_sequences_from_message(self, msg):
        def _bind_prompts(uuids, prompt_ids):
            # Prompt binding and query-book binding are out of scope; the
            # drain edge only needs the sequences to enter global_batch.
            for uuid in uuids:
                self.global_batch.get_sequence(uuid).prompt_length = 4

        IntakePolicy.admit_sequences_from_message(
            None,
            msg,
            rank_ctx=self.rank_ctx,
            pool=self.global_batch,
            prefix_reuse=self._prefix,
            bind_prompts=_bind_prompts,
            update_group_uuids=lambda uuids: None,
            update_max_input_length=lambda length: None,
            build_local_query_book=lambda uuids: None,
        )


def _admit(harness, *request_ids):
    harness._admit_sequences_from_message({"entries": [
        {"request_id": rid, "input_ids": np.zeros(4, dtype=np.int32), "batch_id": "b",
         "max_tokens": 64}
        for rid in request_ids
    ]})


_EDGE_FOR = {
    SequenceStatus.IN_PREFILL: StatusEdge.PREFILL,
    SequenceStatus.PREFILLED: StatusEdge.PREFILL,
    SequenceStatus.IN_DECODE: StatusEdge.DECODE_ENTRY,
    SequenceStatus.ON_HOLD: StatusEdge.BOUNDARY,
    SequenceStatus.EVICTED: StatusEdge.BOUNDARY,
    SequenceStatus.COMPLETED: StatusEdge.COMPLETION,
}


def _move(batch, uuid, status):
    """Move one sequence through ``SequenceBatch.apply``; a rejection raises."""
    apply_or_raise(batch, TransitionPlan(_EDGE_FOR[status], (Transition(uuid, status),)))


def _to_status(harness, uuid, *path):
    for status in path:
        _move(harness.global_batch, uuid, status)


def _complete(harness, uuid):
    """Mirror every completion site: status first, then the report funnel."""
    _to_status(
        harness, uuid,
        SequenceStatus.IN_PREFILL,
        SequenceStatus.PREFILLED,
        SequenceStatus.COMPLETED,
    )
    harness._report_completion(uuid)


def _drain_rows(harness):
    return [fields for phase, fields in harness.emitted if phase == "prefix_drain"]


def test_drain_emits_once_per_edge_and_rearms_on_admission():
    harness = _Harness()
    _admit(harness, "a", "b")

    # (a) a live sequence remains -> no row.
    _complete(harness, "a")
    assert _drain_rows(harness) == []

    # (b) the last live sequence completes -> exactly one row, carrying the
    # Host resource snapshot (active_attachments included) and nothing more.
    _complete(harness, "b")
    assert harness.emitted == [
        ("prefix_drain", {"active_attachments": 0, "resident_nodes": 3})
    ]

    # (c) further completion reports while still drained -> no second row.
    harness._report_completion("a")
    harness._report_completion("b")
    assert len(_drain_rows(harness)) == 1

    # (d) admission re-arms; the next drain emits a second row.
    _admit(harness, "c")
    assert len(_drain_rows(harness)) == 1
    harness.active_attachments = 2
    _complete(harness, "c")
    assert _drain_rows(harness) == [
        {"active_attachments": 0, "resident_nodes": 3},
        {"active_attachments": 2, "resident_nodes": 3},
    ]


def test_every_non_completed_status_counts_as_live():
    for path in (
        (),
        (SequenceStatus.IN_PREFILL,),
        (SequenceStatus.IN_PREFILL, SequenceStatus.PREFILLED),
        (SequenceStatus.IN_PREFILL, SequenceStatus.PREFILLED, SequenceStatus.IN_DECODE),
        (
            SequenceStatus.IN_PREFILL, SequenceStatus.PREFILLED,
            SequenceStatus.IN_DECODE, SequenceStatus.ON_HOLD,
        ),
        (
            SequenceStatus.IN_PREFILL, SequenceStatus.PREFILLED,
            SequenceStatus.IN_DECODE, SequenceStatus.EVICTED,
        ),
    ):
        harness = _Harness()
        _admit(harness, "done", "live")
        _to_status(harness, "live", *path)
        _complete(harness, "done")
        assert _drain_rows(harness) == [], path


def test_empty_admission_does_not_rearm():
    harness = _Harness()
    _admit(harness, "a")
    _complete(harness, "a")
    harness._admit_sequences_from_message({"entries": []})
    harness._report_completion("a")
    assert len(_drain_rows(harness)) == 1


def test_no_row_without_prefix_cache_or_debug_stats():
    for kwargs in (
        {"enable_prefix_cache": False},
        {"debug_stats": False},
    ):
        harness = _Harness(**kwargs)
        _admit(harness, "a")
        _complete(harness, "a")
        assert harness.emitted == [], kwargs
        # The emitted latch lives on the single owner, PrefixReuseState.
        assert harness._prefix.prefix_drain_metric_emitted is False


def _calls(node, attr):
    return sorted(
        call.lineno for call in ast.walk(node)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == attr
    )


def test_every_completion_site_releases_before_reporting():
    """The completion outlet is the single completion funnel: each caller has
    released the completed sequences' Host pages (which drops their prefix
    attachments) before its report loop, so the drain row sees the released
    state."""
    completion = ast.parse((WORKER_DIR / "completion.py").read_text())
    finish = next(node for node in completion.body if isinstance(node, ast.FunctionDef)
                  and node.name == "finish_prefill_completed_sequences")
    (release,) = _calls(finish, "_release_host_kv_pages_for_batch")
    (report,) = _calls(finish, "report_completion")
    assert release < report

    # The decode-wave site was extracted into decode_engine.
    decode_engine_tree = ast.parse(
        (WORKER_DIR / "decode_engine.py").read_text()
    )
    for fn_name in (
        "select_and_sync_decode_wave_batch",
    ):
        fn = next(
            node for node in decode_engine_tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == fn_name
        )
        fn_releases = sorted(
            call.lineno for call in ast.walk(fn)
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
            and call.func.id == "release_host_kv_pages_for_batch"
        )
        fn_reports = sorted(
            call.lineno for call in ast.walk(fn)
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
            and call.func.id == "report_completion"
        )
        assert fn_reports and fn_releases, fn_name
        assert any(line < fn_reports[0] for line in fn_releases), fn_name

    # The fourth site is the page boundary. Its carry-out is
    # BoundaryExecutor.apply, which reports through the completion outlet
    # handed to it (completion.report_completion is the outlet's own).
    executor = ast.parse(
        (WORKER_DIR / "admission" / "boundary_executor.py").read_text()
    )
    apply = next(
        node for node in ast.walk(executor)
        if isinstance(node, ast.FunctionDef) and node.name == "apply"
    )
    # Only the outlet's calls: the chunk sizer has a method of the same name.
    reports = sorted(
        call.lineno for call in ast.walk(apply)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
        and call.func.attr == "report_completion"
        and isinstance(call.func.value, ast.Name) and call.func.value.id == "completion"
    )
    releases = _calls(apply, "_release_host_kv_pages_for_batch")
    assert reports and releases
    previous_report = 0
    for report in reports:
        assert any(previous_report < line < report for line in releases), report
        previous_report = report
    # The wiring moved to the decode engine (Wave 4): the boundary dispatch
    # builds the completion outlet and hands its report_completion to the
    # executor's CompletionIO.
    wiring = next(
        node for node in decode_engine_tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "page_boundary_fast_for_round"
    )
    wiring_text = ast.unparse(wiring)
    assert "outlet = deps.completion_outlet_factory()" in wiring_text
    assert "report_completion=outlet.report_completion" in wiring_text


def test_the_drain_row_carries_the_trajectory_attachment_counter():
    """M3 Slice 2: post-drain live attachments are evidence, not a guess.

    The row is the place the gate reads "post-drain attachments == 0" from,
    for the trajectory path beside the coordinator's own active_attachments.
    """

    class _Restorer:
        def counters(self):
            return {
                "trajectory_lookups": 4,
                "trajectory_hits": 2,
                "trajectory_restores": 1,
                "trajectory_live_attachments": 0,
                "trajectory_declines": 1,
            }

    harness = _Harness()
    harness._traj.trajectory_restorer = _Restorer()
    _admit(harness, "a")
    _complete(harness, "a")

    rows = _drain_rows(harness)
    assert len(rows) == 1
    assert rows[0]["active_attachments"] == 0
    assert rows[0]["trajectory_live_attachments"] == 0
    assert rows[0]["trajectory_restores"] == 1
    assert rows[0]["trajectory_declines"] == 1
    # No session map on this run, so the residency placement counters stays absent.
    assert "trajectory_group_honored_on_owner" not in rows[0]


def test_the_drain_row_splits_session_residency_placement_counts():
    """M3 Slice 3a: how many sequences the session map placed.

    Reported from the map itself, so a rank that placed sequences but holds no
    restorer still accounts for both placement outcomes.
    """

    class _Index:
        honored_on_owner = 3
        placed_offgroup = 2

    harness = _Harness()
    harness._traj.trajectory_session_groups = _Index()
    _admit(harness, "a")
    _complete(harness, "a")

    rows = _drain_rows(harness)
    assert len(rows) == 1
    assert rows[0]["trajectory_group_honored_on_owner"] == 3
    assert rows[0]["trajectory_group_placed_offgroup"] == 2
    # No restorer on this rank: the placement counters do not depend on one.
    assert "trajectory_lookups" not in rows[0]
