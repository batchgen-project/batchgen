"""The prefix_drain metric row records active_attachments once per drain.

Every completion path reports through _report_completion after the sequence
reached COMPLETED and its Host pages and prefix attachments were released, so
that is where the worker observes the live set draining to empty. The row is
edge-triggered: one per drain, re-armed by admission.

batchgen_worker imports the whole engine, so the completion, drain and
admission methods are compiled in isolation against a fake worker.
"""

import ast
import copy
import logging
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from batchgen.query_book import release_query_book_slot
from batchgen.sequence import SequenceBatch, SequenceEntry, SequenceStatus
from batchgen.worker.admission.plan import StatusEdge, Transition, TransitionPlan, apply_or_raise
from batchgen.worker.completion import CompletionContext, CompletionOutlet
from tests.worker.worker_fakes import attach_identity, attach_prefix_state, attach_trajectory_state
from tests.worker_method_source import load_worker_shaped_methods

WORKER = Path(__file__).resolve().parents[2] / "batchgen" / "batchgen_worker.py"
TREE = ast.parse(WORKER.read_text())


def _method(name):
    return next(
        node for node in ast.walk(TREE)
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


_NAMESPACE = {
    "SequenceEntry": SequenceEntry,
    "logging": logging,
    "release_query_book_slot": release_query_book_slot,
    "_release_tokenizer_arenas": lambda **_: None,
    "np": np,
    "torch": torch,
    "time": time,
}
exec(compile(ast.fix_missing_locations(ast.Module(
    body=[
        copy.deepcopy(_method(name)) for name in (
            "_admit_sequences_from_message",
            "_admitted_prompt_ids",
        )
    ],
    type_ignores=[],
)), str(WORKER), "exec"), _NAMESPACE)
_NAMESPACE.update(load_worker_shaped_methods(
    ["_maybe_emit_prefix_drain_metric"],
    _NAMESPACE,
))


class _Worker:
    rank = 1
    world_size = 1
    max_input_length = 1 << 20
    max_decoding_length = 64
    _response_queue = None

    _maybe_emit_prefix_drain_metric = _NAMESPACE["_maybe_emit_prefix_drain_metric"]
    _admit_sequences_from_message = _NAMESPACE["_admit_sequences_from_message"]

    def _report_completion(self, uuid, gathered_text=None):
        decode_ctx = SimpleNamespace(
            facts=SimpleNamespace(
                rank=self.rank,
                world_size=self.world_size,
                rank_ctx=self.rank_ctx,
            ),
            sched=SimpleNamespace(
                pool=self.global_batch,
                seq_table=self.seq_table,
                trajectories=self._traj,
                prefix=self._prefix,
            ),
        )
        outlet = CompletionOutlet(
            decode_ctx=decode_ctx,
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
            step_observability_engine=SimpleNamespace(
                _maybe_emit_prefix_drain_metric=lambda _ctx: self._maybe_emit_prefix_drain_metric()
            ),
        )
        outlet.report_completion(uuid, gathered_text=gathered_text)

    def __init__(self, *, enable_prefix_cache=True, debug_stats=True):
        self.enable_prefix_cache = enable_prefix_cache
        self.prefix_cache_debug_stats = debug_stats
        attach_trajectory_state(self)
        attach_prefix_state(self)
        self._prefix.prefix_drain_metric_emitted = False
        self.global_batch = SequenceBatch()
        self._group_uuids = set()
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

    def _publish_trajectory_pool_capacity(self):
        pass

    def _emit_prefix_cache_metric(self, phase, **fields):
        self.emitted.append((phase, fields))

    def _prefix_host_resource_fields(self):
        return {"active_attachments": self.active_attachments, "resident_nodes": 3}

    # Admission collaborators: prompt binding and query-book binding are out of
    # scope; the drain edge only needs the sequences to enter global_batch.
    def _bind_admitted_prompts(self, uuids, prompt_ids):
        for uuid in uuids:
            self.global_batch.get_sequence(uuid).prompt_length = 4

    def _update_config_after_tokenization(self):
        pass

    def _build_local_query_book_for_admitted(self, uuids):
        pass


def _admit(worker, *request_ids):
    worker._admit_sequences_from_message({"entries": [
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


def _to_status(worker, uuid, *path):
    for status in path:
        _move(worker.global_batch, uuid, status)


def _complete(worker, uuid):
    """Mirror every completion site: status first, then _report_completion."""
    _to_status(
        worker, uuid,
        SequenceStatus.IN_PREFILL,
        SequenceStatus.PREFILLED,
        SequenceStatus.COMPLETED,
    )
    worker._report_completion(uuid)


def _drain_rows(worker):
    return [fields for phase, fields in worker.emitted if phase == "prefix_drain"]


def test_drain_emits_once_per_edge_and_rearms_on_admission():
    worker = _Worker()
    _admit(worker, "a", "b")

    # (a) a live sequence remains -> no row.
    _complete(worker, "a")
    assert _drain_rows(worker) == []

    # (b) the last live sequence completes -> exactly one row, carrying the
    # Host resource snapshot (active_attachments included) and nothing more.
    _complete(worker, "b")
    assert worker.emitted == [
        ("prefix_drain", {"active_attachments": 0, "resident_nodes": 3})
    ]

    # (c) further completion reports while still drained -> no second row.
    worker._report_completion("a")
    worker._report_completion("b")
    assert len(_drain_rows(worker)) == 1

    # (d) admission re-arms; the next drain emits a second row.
    _admit(worker, "c")
    assert len(_drain_rows(worker)) == 1
    worker.active_attachments = 2
    _complete(worker, "c")
    assert _drain_rows(worker) == [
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
        worker = _Worker()
        _admit(worker, "done", "live")
        _to_status(worker, "live", *path)
        _complete(worker, "done")
        assert _drain_rows(worker) == [], path


def test_empty_admission_does_not_rearm():
    worker = _Worker()
    _admit(worker, "a")
    _complete(worker, "a")
    worker._admit_sequences_from_message({"entries": []})
    worker._report_completion("a")
    assert len(_drain_rows(worker)) == 1


def test_no_row_without_prefix_cache_or_debug_stats():
    for kwargs in (
        {"enable_prefix_cache": False},
        {"debug_stats": False},
    ):
        worker = _Worker(**kwargs)
        _admit(worker, "a")
        _complete(worker, "a")
        assert worker.emitted == [], kwargs
        # migrated: worker._prefix_drain_metric_emitted -> worker._prefix.prefix_drain_metric_emitted, same owner object.
        assert worker._prefix.prefix_drain_metric_emitted is False


def _calls(node, attr):
    return sorted(
        call.lineno for call in ast.walk(node)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == attr
    )


def test_every_completion_site_releases_before_reporting():
    """_report_completion is the single completion funnel: each caller has
    released the completed sequences' Host pages (which drops their prefix
    attachments) before its report loop, so the drain row sees the released
    state."""
    callers = {
        node.name: node for node in ast.walk(TREE)
        if isinstance(node, ast.FunctionDef)
        and node.name != "_report_completion"
        and _calls(node, "_report_completion")
    }
    assert set(callers) == {
        "_finish_prefill_completed_sequences",
    }
    for name, node in callers.items():
        releases = _calls(node, "_release_host_kv_pages_for_batch")
        previous_report = 0
        for report in _calls(node, "_report_completion"):
            assert any(previous_report < line < report for line in releases), (
                name, report,
            )
            previous_report = report

    # The decode-wave site was extracted into decode_engine.
    decode_engine_tree = ast.parse(
        (WORKER.parent / "worker" / "decode_engine.py").read_text()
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
    # BoundaryExecutor.apply, which reports through the completion outlet the
    # worker hands it (completion.report_completion is _report_completion).
    executor = ast.parse(
        (WORKER.parent / "worker" / "admission" / "boundary_executor.py").read_text()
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
    wiring = next(
        node for node in ast.walk(TREE)
        if isinstance(node, ast.FunctionDef) and node.name == "_apply_boundary_decisions"
    )
    assert "outlet = self._completion_outlet(decode_ctx)" in ast.unparse(wiring)
    assert "report_completion=outlet.report_completion" in ast.unparse(wiring)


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

    worker = _Worker()
    worker._traj.trajectory_restorer = _Restorer()
    _admit(worker, "a")
    _complete(worker, "a")

    rows = _drain_rows(worker)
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

    worker = _Worker()
    worker._traj.trajectory_session_groups = _Index()
    _admit(worker, "a")
    _complete(worker, "a")

    rows = _drain_rows(worker)
    assert len(rows) == 1
    assert rows[0]["trajectory_group_honored_on_owner"] == 3
    assert rows[0]["trajectory_group_placed_offgroup"] == 2
    # No restorer on this rank: the placement counters do not depend on one.
    assert "trajectory_lookups" not in rows[0]
