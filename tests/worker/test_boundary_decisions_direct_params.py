"""CPU checks for the post-page-boundary decisions and their caller."""

import ast
from copy import deepcopy
from dataclasses import FrozenInstanceError, fields
import hashlib
import inspect
import logging
from pathlib import Path
from queue import Empty
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from batchgen.continuous_batching import FastBoundaryTimingStats
from batchgen.lifespan import SeqEvent
from batchgen.sequence import SequenceBatch, SequenceEntry, SequenceStatus
from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel
from batchgen.worker import decode_engine
from batchgen.worker.bounded_collective import BoundedCollectiveShutdown, make_wait_probe
from batchgen.worker.admission.context import MoeCountsOutcome, WaitOutcome
from batchgen.worker.admission.plan import StatusEdge, Transition, TransitionPlan, apply_or_raise

_ROOT = Path(__file__).resolve().parents[2]
_ENGINE_SOURCE = Path(decode_engine.__file__).resolve()
_WORKER_SOURCE = _ROOT / "batchgen" / "batchgen_worker.py"
_CAPACITY_SOURCE = _ENGINE_SOURCE.with_name("kv_capacity_engine.py")
_RANK_SYNC_SOURCE = _ENGINE_SOURCE.with_name("rank_sync_engine.py")

# Baseline AST fixtures transcribed from BatchGen commit
# 1a610e5e709fb615adf987362091b079862a1d0c, at the git path for _ENGINE_SOURCE.
# Keep these snapshots independent of the worktree under test.
_CALLER_PREFIX = """
if _pending_step is not None:
    _finish = self._finish_deferred_decode_step(
        _pending_step, _readback_ring, overlapped=False,
        deadline_check=_check_step_wait_deadline,
    )
    _pending_step = None
    if _finish != _DECODE_WAIT_COMPLETED:
        self._cohort_shutdown_observed = True
        self._quiesce_decode_for_cohort_shutdown(pending_async_task)
        _step_timer.finish(_step_split)
        return decode_uuids, batch
    if _bad_rows_drain_due:
        _bad_rows_drain_due = False
        self._warn_sampling_bad_rows(_sampling_residency)
_step_timer.mark("bookkeeping")
step_control.deliver(self._cumulative_decode_iterations, _control_sequences, self._completion_outlet())
_step_timer.mark("completion")
while async_dma.has_pending_offload_slots() or (pending_async_task is not None and not pending_async_task.done()):
    if self._cohort_shutdown_requested():
        self._cohort_shutdown_observed = True
        self._quiesce_decode_for_cohort_shutdown(pending_async_task)
        _step_timer.finish(_step_split)
        return decode_uuids, batch
    _check_step_wait_deadline("boundary DMA drain")
    async_dma.poll_retired_offloads()
step_control.begin_boundary_fence(self._cumulative_decode_iterations, pending_async_task)
while not step_control.poll_boundary_fence(self._cumulative_decode_iterations):
    if self._cohort_shutdown_requested():
        self._cohort_shutdown_observed = True
        self._quiesce_decode_for_cohort_shutdown(pending_async_task)
        _step_timer.finish(_step_split)
        return decode_uuids, batch
    _check_step_wait_deadline("boundary fence poll")
_step_timer.mark("boundary")
if step_control.flush_completions(
    deadline_check=_check_step_wait_deadline,
    shutdown_probe=self._cohort_shutdown_requested,
) is False:
    self._cohort_shutdown_observed = True
    self._quiesce_decode_for_cohort_shutdown(pending_async_task)
    _step_timer.finish(_step_split)
    return decode_uuids, batch
_step_timer.mark("completion")
async_dma.require_retired_offloads()
force_host_boundary = False

from batchgen.worker.bounded_collective import BoundedCollectiveShutdown
try:
    (decode_uuids, batch,
     pending_async_task, pending_load_uuids,
     pending_load_local, pending_load_global,
     timing, watermark_triggered) = self._page_boundary_fast(
        decode_uuids, batch, gpu_manager,
        pending_async_task, pending_load_uuids,
        pending_load_local, pending_load_global,
        deadline_check=_check_step_wait_deadline,
        shutdown_probe=self._cohort_shutdown_requested,
    )
except BoundedCollectiveShutdown:
    self._cohort_shutdown_observed = True
    self._quiesce_decode_for_cohort_shutdown(pending_async_task)
    _step_timer.finish(_step_split)
    return decode_uuids, batch
# `batch` has been rebound to a new ordered row list; anything
# keyed to the previous rows (the resident sampling tensors) is
# now stale.
self._bump_decode_row_epoch()

self._cumulative_boundary_ms += timing.total_ms
self._cumulative_decode_boundaries += 1

# Batch may have changed - need to verify page table
_page_table_verified_this_batch = False

_follow_up_out = verify_boundary_page_table(
    batch=batch,
    gpu_manager=gpu_manager,
    local_indices_to_global_seq_ids=self._local_indices_to_global_seq_ids,
)
_page_table_verified_this_batch = _follow_up_out.page_table_verified_this_batch
"""

_BASELINE_REGION = """
# Check if watermark triggered - interrupt decode for prefill
if watermark_triggered:
    # CRITICAL FIX: Wait for pending KV append tasks BEFORE going ON_HOLD!
    # Without this, KV data may not be fully written to host when sequences
    # are later resumed, causing KV corruption and gibberish output.
    num_waited = self._wait_pending_kv_append_tasks(sync_distributed_errors=True)
    if num_waited > 0:
        logging.info(
            f"[WATERMARK-KV-SYNC] Rank {self.rank}: Waited for {num_waited} pending KV append tasks "
            f"before putting sequences ON_HOLD"
        )

    # An in-flight boundary load must be integrated before the
    # hold: its rows are not in decode_uuids yet, but they
    # already hold GPU pages with registered shared-page keys.
    # Dropping them here strands those pages and the row's
    # next load trips the writable-page sharing guard
    # (cohort-fatal SCHED_INVARIANT).
    if pending_load_uuids:
        decode_uuids, batch = self._integrate_pending_async_load(
            pending_async_task, pending_load_uuids,
            pending_load_local, pending_load_global,
            decode_uuids, batch, gpu_manager,
        )
        pending_async_task = None
        pending_load_uuids = []
        pending_load_local = []
        pending_load_global = []

    logging.info(
        f"[WATERMARK] Rank {self.rank}: Decode interrupted - putting {len(decode_uuids)} "
        f"sequences ON_HOLD, will trigger prefill"
    )
    # Put all remaining sequences ON_HOLD
    self._put_sequences_on_hold(decode_uuids)
    # Exit decode loop - will return to generate() which will trigger prefill
    break

# Poll for new admissions at each page boundary.
# New batches may have been submitted during decode — drain them
# and break for prefill if QUEUEING sequences arrive.
if self._admission_queue is not None:
    admitted = self._poll_admissions()
    if admitted and self.rank == 0:
        logging.info(
            f"[DECODE] Mid-decode admission at iter {self._cumulative_decode_iterations}, "
            f"total in batch: {len(self.global_batch)}"
        )
    has_q = self.global_batch.has_queueing()
    if BATCHGEN_MULTI_BATCH_DIAG and self.rank == 0 and has_q:
        num_q = len(self.global_batch.get_sequences_by_status(SequenceStatus.QUEUEING))
        logging.info(
            f"[MULTI_DIAG] has_queueing={has_q} num_q={num_q} "
            f"watermark={watermark_triggered} admitted={admitted}"
        )
    if has_q and watermark_triggered:
        if self.rank == 0:
            logging.info("[DECODE] Breaking for new batch prefill (watermark triggered)")
        break

# Detailed logging at every boundary (only rank 0)
if self.rank == 0:
    # Get status counts
    # - in_decode: sequences currently in decode batch (IN_DECODE status)
    # - onhold: sequences paused with host KV (ON_HOLD status)
    # - prefilled: sequences prefilled but not yet decoding (PREFILLED status)
    # - host_kv_total: total sequences with host KV = prefilled + onhold + in_decode
    num_in_decode = timing.total_active
    num_onhold = len(self.global_batch.get_sequences_by_status(SequenceStatus.ON_HOLD))
    num_prefilled = timing.total_prefilled
    num_completed_total = timing.total_completed_cumulative
    num_host_kv_total = num_prefilled + num_onhold + num_in_decode

    # Get page stats if available
    page_info = ""
    if hasattr(self, '_host_kv_page_stats') and self._host_kv_page_stats:
        ps = self._host_kv_page_stats
        page_info = f" | Host KV: {ps['used']}/{ps['total']} pages ({ps['free_percent']}% free)"

    if BATCHGEN_CB_DEBUG:
        # Detailed timing log when debug is enabled
        logging.info(
            f"[Decode Interval {self._cumulative_decode_boundaries}] "
            f"iter={self._cumulative_decode_iterations}, "
            f"total={timing.total_ms:.1f}ms | "
            f"wait_kv={timing.wait_kv_append_ms:.1f}({timing.num_kv_append_tasks}), "
            f"wait_async={timing.wait_async_load_ms:.1f}, "
            f"finalize={timing.finalize_load_ms:.1f}, "
            f"sync_uuids={timing.sync_decode_uuids_ms:.1f}, "
            f"gather={timing.gather_ms:.1f}, "
            f"proc={timing.process_ms:.1f}, "
            f"ext={timing.extension_ms:.1f}, "
            f"load_sel={timing.load_select_ms:.1f}, "
            f"load_alloc={timing.load_alloc_ms:.1f}, "
            f"load_launch={timing.load_launch_ms:.1f}, "
            f"rebuild={timing.rebuild_ms:.1f}, "
            f"moe_buf={timing.moe_buffer_update_ms:.1f}, "
            f"barrier={timing.barrier_ms:.1f}ms | "
            f"STATUS: in_decode={num_in_decode}, onhold={num_onhold}, prefilled={num_prefilled}, "
            f"host_kv_total={num_host_kv_total}, completed={num_completed_total}/{global_batch_size}, "
            f"Δ completed={timing.num_completed}, loaded={timing.num_loaded}, onhold={timing.num_onhold}"
            f"{page_info}"
        )
    else:
        # Minimal log without timing details
        logging.info(
            f"[Decode {self._cumulative_decode_boundaries}] iter={self._cumulative_decode_iterations} | "
            f"STATUS: in_decode={num_in_decode}, onhold={num_onhold}, prefilled={num_prefilled}, "
            f"host_kv_total={num_host_kv_total}, completed={num_completed_total}/{global_batch_size}, "
            f"Δ completed={timing.num_completed}, loaded={timing.num_loaded}, onhold={timing.num_onhold}"
            f"{page_info}"
        )

if not decode_uuids:
    # Check for pending loads
    if pending_load_uuids:
        decode_uuids, batch = self._integrate_pending_async_load(
            pending_async_task, pending_load_uuids,
            pending_load_local, pending_load_global,
            decode_uuids, batch, gpu_manager,
        )
        self._rebuild_page_table_for_batch(batch, gpu_manager)
        self._sync_decode_moe_rank_counts(
            batch,
            reason="post_pending_load_finalize",
        )

        if batch:
            new_tokens = self._rebuild_input_tokens(batch)

        pending_async_task = None
        pending_load_uuids = []
        pending_load_local = []
        pending_load_global = []

        if decode_uuids:
            force_host_boundary = self._host_capacity_due_all_ranks(batch)
            continue
    break

# Newly loaded ON_HOLD/PREFILLED rows may have a reservation that
# ends exactly at their current context.  Run the planner once more
# before forward; the check is collective but boundary-rate, not
# token-rate.
force_host_boundary = self._host_capacity_due_all_ranks(batch)
if force_host_boundary:
    continue

new_tokens = self._rebuild_input_tokens(batch)
# DEBUG: Log tokens rebuild after boundary
if new_tokens.shape[0] != len(batch):
    logging.error(
        f"Rank {self.rank}: POST-BOUNDARY new_tokens mismatch! "
        f"batch_size={len(batch)}, new_tokens.shape={new_tokens.shape}"
    )
"""

_FORWARD_PREFIX = """
_step_timer.mark("loop")
_step_plan = step_control.plan(self._cumulative_decode_iterations)
_step_timer.mark("scheduler")
# Forward pass
forward_start = time.perf_counter()

_step_prep = prepare_decode_step_forward_metadata(
    rank=self.rank,
    batch=batch,
    decode_uuids=decode_uuids,
    global_batch=self.global_batch if batch else None,
    local_to_uuid_map=self._local_to_uuid_map if batch else None,
    debug_sequences_for_decode_uuids=self._debug_sequences_for_decode_uuids,
    read_decode_step_model_metadata=self._read_decode_step_model_metadata,
    probe_adapter=_probe_adapter,
    probe_round_request=_probe_round_request,
    probe_mismatch_logged=_probe_mismatch_logged,
    decode_assert_enabled=BATCHGEN_DECODE_ASSERT,
    page_size=self.page_size,
    max_step_tokens=self.max_step_tokens,
)
batch_sequences = _step_prep.batch_sequences
_probe_mismatch_logged = _step_prep.probe_mismatch_logged
del _step_prep
"""

_ROUND_FINISH = """
_teardown_deadline = self._make_step_wait_deadline(self._cumulative_decode_iterations)
if self._completion_delivery.drain(
    deadline_check=_teardown_deadline, shutdown_probe=self._cohort_shutdown_requested,
) is False:
    self._cohort_shutdown_observed = True
    self._quiesce_decode_for_cohort_shutdown(pending_async_task)
    return decode_uuids, batch
finish_decode_round(
    rank=self.rank,
    pending_step=_pending_step,
    wait_pending_kv_append_tasks=self._wait_pending_kv_append_tasks,
    pending_async_task=pending_async_task,
    on_async_load_complete=self._ensure_async_dma().clear_async_load_tensors,
    torch_device=self.torch_device,
    step_counters=_step_counters,
    step_counters_interval_s=STEP_COUNTERS_INTERVAL_S,
    step_split=_step_split,
    fwd_ring=_fwd_ring,
    profile_capture=profile_capture,
    probe=_probe,
    teardown_decode_model_state=self._teardown_decode_model_state,
    cumulative_decode_boundaries=self._cumulative_decode_boundaries,
    cumulative_decode_iterations=self._cumulative_decode_iterations,
    cumulative_forward_ms=self._cumulative_forward_ms,
    cumulative_boundary_ms=self._cumulative_boundary_ms,
    cb_debug=BATCHGEN_CB_DEBUG,
    disable_decode_watchdog=self.disable_decode_watchdog,
    deadline_check=_teardown_deadline,
    shutdown_probe=self._cohort_shutdown_requested,
)
if self._cohort_shutdown_requested():
    self._cohort_shutdown_observed = True
    self._quiesce_decode_for_cohort_shutdown(pending_async_task)
else:
    self._decode_step_scheduler = None
return decode_uuids, batch
"""


_CALLER_ARGUMENTS = {
    "watermark_triggered": "watermark_triggered",
    "timing": "timing",
    "decode_uuids": "decode_uuids",
    "batch": "batch",
    "pending_async_task": "pending_async_task",
    "pending_load_uuids": "pending_load_uuids",
    "pending_load_local": "pending_load_local",
    "pending_load_global": "pending_load_global",
    "gpu_manager": "gpu_manager",
    "force_host_boundary": "force_host_boundary",
    "new_tokens": "new_tokens",
    "rank": "self.rank",
    "global_batch_size": "global_batch_size",
    "admission_queue": "self._admission_queue",
    "global_batch": "self.global_batch",
    "host_kv_page_stats": 'getattr(self, "_host_kv_page_stats", None)',
    "cumulative_decode_iterations": "self._cumulative_decode_iterations",
    "cumulative_decode_boundaries": "self._cumulative_decode_boundaries",
    "wait_pending_kv_append_tasks": "async_dma.require_retired_offloads",
    "integrate_pending_async_load": "self._integrate_pending_async_load",
    "put_sequences_on_hold": "self._put_sequences_on_hold",
    "poll_admissions": "self._poll_admissions",
    "rebuild_page_table_for_batch": "self._rebuild_page_table_for_batch",
    "sync_decode_moe_rank_counts": "self._sync_decode_moe_rank_counts",
    "rebuild_input_tokens": "self._rebuild_input_tokens",
    "host_capacity_due_all_ranks": "self._host_capacity_due_all_ranks",
    "deadline_check": "_check_step_wait_deadline",
    "shutdown_probe": "self._cohort_shutdown_requested",
}
_RESULT_LOCALS = (
    "decode_uuids", "batch", "pending_async_task", "pending_load_uuids",
    "pending_load_local", "pending_load_global", "force_host_boundary", "new_tokens",
)
_PENDING = _RESULT_LOCALS[2:6]


def _tree(path):
    return ast.parse(path.read_text(), filename=str(path))


def _named(body, kind, name):
    (node,) = [node for node in body if isinstance(node, kind) and node.name == name]
    return node


def _method(tree, owner, name):
    return _named(_named(tree.body, ast.ClassDef, owner).body, ast.FunctionDef, name)


def _calls(node, name):
    return [call for call in ast.walk(node)
            if isinstance(call, ast.Call) and ast.unparse(call.func) == name]


def _boundary(tree):
    run = _method(tree, "BatchGenWorker", "_run_decoupled_gpu_decode")
    (loop,) = [node for node in run.body
               if isinstance(node, ast.While) and ast.unparse(node.test) == "decode_uuids"]
    (guard,) = [node for node in loop.body if isinstance(node, ast.If) and ast.unparse(node.test) ==
                "_resolution.commit.action_flags & STEP_BOUNDARY_ACTIONS"]
    return run, loop, guard


def _assert_statements(actual, expected):
    assert [ast.dump(node) for node in actual] == [ast.dump(node) for node in expected]


def _assert_caller(tree):
    run, loop, guard = _boundary(tree)
    prefix = ast.parse(_CALLER_PREFIX).body
    _assert_statements(guard.body[:len(prefix)], prefix)
    guarded_call, *after = guard.body[len(prefix):]
    assert isinstance(guarded_call, ast.Try)
    (call,) = guarded_call.body
    (handler,) = guarded_call.handlers
    assert ast.unparse(handler.type) == "BoundedCollectiveShutdown"
    _assert_statements(handler.body, ast.parse("""
self._cohort_shutdown_observed = True
self._quiesce_decode_for_cohort_shutdown(pending_async_task)
_step_timer.finish(_step_split)
return decode_uuids, batch
""").body)
    assert not guarded_call.orelse and not guarded_call.finalbody
    assert isinstance(call, ast.Assign)
    assert [ast.unparse(target) for target in call.targets] == ["_decision"]
    assert _calls(run, "decide_after_page_boundary") == [call.value]
    assert not call.value.args
    assert [(kw.arg, ast.dump(kw.value)) for kw in call.value.keywords] == [
        (name, ast.dump(ast.parse(expression, mode="eval").body))
        for name, expression in _CALLER_ARGUMENTS.items()
    ]
    rebinds = "".join(f"{name} = _decision.{name}\n" for name in _RESULT_LOCALS)
    _assert_statements(after, ast.parse(rebinds + """
_control = _decision.control
del _decision
_step_timer.mark("boundary")
if _control == _BOUNDARY_BREAK:
    _step_timer.finish(_step_split)
    break
from batchgen.worker.spec_serving_stepper import BoundaryGatherShutdown
try:
    step_control.bind(
        [self.global_batch.get_sequence(self._local_to_uuid_map[i]) for i in batch],
        model_context_length=self.model_context_length,
        deadline_check=_check_step_wait_deadline,
        shutdown_probe=self._cohort_shutdown_requested,
    )
except BoundaryGatherShutdown:
    self._cohort_shutdown_observed = True
    self._quiesce_decode_for_cohort_shutdown(pending_async_task)
    _step_timer.finish(_step_split)
    return decode_uuids, batch
if _control == _BOUNDARY_CONTINUE:
    _step_timer.finish(_step_split)
    continue
""").body)
    start = loop.body.index(guard) + 1
    forward = ast.parse(_FORWARD_PREFIX).body
    _assert_statements(loop.body[start:start + len(forward)], forward)
    _assert_statements(run.body[run.body.index(loop) + 1:], ast.parse(_ROUND_FINISH).body)


def _outcome_return(control):
    bindings = ", ".join(f"{name}={name}" for name in _RESULT_LOCALS)
    return ast.parse(f"return BoundaryDecisionOutcome(control={control}, {bindings})").body[0]


class _BoundaryBody(ast.NodeTransformer):
    def visit_Call(self, node):
        node = self.generic_visit(node)
        if ast.unparse(node.func) == "wait_pending_kv_append_tasks":
            return ast.parse("""_drain_kv_append_tasks_bounded(
                wait_pending_kv_append_tasks,
                deadline_check=deadline_check, shutdown_probe=shutdown_probe)
            """).body[0].value
        if ast.unparse(node.func) in {
            "integrate_pending_async_load", "put_sequences_on_hold", "poll_admissions",
            "sync_decode_moe_rank_counts", "host_capacity_due_all_ranks",
        }:
            node.keywords.append(ast.keyword(arg=None, value=ast.Name(id="wait_kwargs", ctx=ast.Load())))
        return node

    def visit_Attribute(self, node):
        replacement = _WORKER_SPELLINGS.get(ast.unparse(node))
        if replacement is None:
            return self.generic_visit(node)
        return ast.copy_location(ast.Name(id=replacement, ctx=node.ctx), node)

    def visit_If(self, node):
        if ast.unparse(node.test) == "hasattr(self, '_host_kv_page_stats') and self._host_kv_page_stats":
            node.test = ast.Name(id="host_kv_page_stats", ctx=ast.Load())
        return self.generic_visit(node)

    def visit_Break(self, node):
        return _outcome_return("_BOUNDARY_BREAK")

    def visit_Continue(self, node):
        return _outcome_return("_BOUNDARY_CONTINUE")


_WORKER_SPELLINGS = {
    value: key for key, value in _CALLER_ARGUMENTS.items() if value.startswith("self.")
} | {"self._host_kv_page_stats": "host_kv_page_stats", "self._wait_pending_kv_append_tasks": "wait_pending_kv_append_tasks"}


def _assert_body(tree):
    helper = _named(tree.body, ast.FunctionDef, "decide_after_page_boundary")
    baseline = ast.parse(_BASELINE_REGION)
    groups = [sum(isinstance(node, ast.stmt) for node in ast.walk(stmt)) for stmt in baseline.body]
    assert groups[:4] + [sum(groups[4:])] == [13, 12, 13, 15, 6]
    expected = _BoundaryBody().visit(baseline).body
    expected[:0] = ast.parse("""
wait_kwargs = (dict(deadline_check=deadline_check, shutdown_probe=shutdown_probe)
               if deadline_check is not None or shutdown_probe is not None else {})
""").body
    expected.append(_outcome_return("_BOUNDARY_FALL_THROUGH"))
    body = helper.body[1:] if ast.get_docstring(helper) else helper.body
    _assert_statements(body, expected)

    arguments = helper.args
    assert not (arguments.posonlyargs or arguments.args or arguments.vararg or arguments.kwarg)
    assert [argument.arg for argument in arguments.kwonlyargs] == list(_CALLER_ARGUMENTS)
    assert arguments.kw_defaults[:-2] == [None] * (len(_CALLER_ARGUMENTS) - 2)
    assert all(ast.literal_eval(value) is None for value in arguments.kw_defaults[-2:])
    assert ast.unparse(helper.returns) == "BoundaryDecisionOutcome"
    assert not any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda))
        or isinstance(node, ast.Name) and node.id in {"self", "worker"}
        for statement in body for node in ast.walk(statement)
    )
    (local_rows,) = [node for node in ast.walk(helper)
                     if isinstance(node, ast.If) and ast.unparse(node.test) == "batch"]
    stored_for_rows = {node.id for node in ast.walk(local_rows)
                       if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
    assert stored_for_rows == {"new_tokens"}
    assert stored_for_rows <= {argument.arg for argument in arguments.kwonlyargs}

    controls = {"_BOUNDARY_BREAK": "break", "_BOUNDARY_CONTINUE": "continue",
                "_BOUNDARY_FALL_THROUGH": "fall_through"}
    assignments = {
        statement.targets[0].id: ast.literal_eval(statement.value)
        for statement in tree.body if isinstance(statement, ast.Assign)
        and len(statement.targets) == 1 and isinstance(statement.targets[0], ast.Name)
        and statement.targets[0].id in controls
    }
    assert assignments == controls


def test_boundary_decision_caller_order_and_wiring():
    _assert_caller(_tree(_WORKER_SOURCE))


@pytest.fixture
def watermark_inputs():
    return dict(
        watermark_triggered=True, timing=FastBoundaryTimingStats(),
        decode_uuids=["live"], batch=[0], pending_async_task=None,
        pending_load_uuids=[], pending_load_local=[], pending_load_global=[],
        gpu_manager=None, force_host_boundary=False, new_tokens=torch.empty((1, 1)),
        rank=1, global_batch_size=1, admission_queue=None, global_batch=Mock(),
        host_kv_page_stats=None, cumulative_decode_iterations=1, cumulative_decode_boundaries=1,
        wait_pending_kv_append_tasks=Mock(), integrate_pending_async_load=Mock(),
        put_sequences_on_hold=Mock(), poll_admissions=Mock(), rebuild_page_table_for_batch=Mock(),
        sync_decode_moe_rank_counts=Mock(), rebuild_input_tokens=Mock(),
        host_capacity_due_all_ranks=Mock(),
    )


def test_full_host_reservation_allows_final_speculative_step(watermark_inputs):
    from tests.kv_capacity_source import load_kv_capacity

    engine = load_kv_capacity({})["KVCapacityEngine"]()
    seq = SequenceEntry("live", 0, 5179, 5)
    seq.decoded_length = 1
    seq.current_context_length = 5180
    seq.host_token_capacity = 5184
    assert seq.kv_token_budget == 5184
    assert not seq.needs_host_kv_growth(64, max_step_tokens=7)
    assert seq.get_host_growth_pages(64) == 0
    ctx = SimpleNamespace(
        facts=SimpleNamespace(world_size=1, max_step_tokens=7),
        sched=SimpleNamespace(
            seq_table=SimpleNamespace(local_to_uuid={0: seq.uuid}),
            pool=SimpleNamespace(get_sequence={seq.uuid: seq}.get),
        ),
    )

    def due(batch, **kwargs):
        return engine._host_capacity_due_all_ranks(
            ctx, batch, _is_sequence_completed=lambda row: False, **kwargs,
        )

    watermark_inputs.update(
        watermark_triggered=False, host_capacity_due_all_ranks=due,
        rebuild_input_tokens=lambda batch: torch.empty((len(batch), 1)),
    )
    outcome = decode_engine.decide_after_page_boundary(**watermark_inputs)
    assert outcome.control == decode_engine._BOUNDARY_FALL_THROUGH
    assert not outcome.force_host_boundary


@pytest.mark.parametrize("hooks", ["deadline", "shutdown", "both"])
@pytest.mark.parametrize("outcome", [3, WaitOutcome(3)])
def test_watermark_bounded_kv_drain_extracts_task_count(watermark_inputs, caplog, hooks, outcome):
    deadline = Mock() if hooks != "shutdown" else None
    shutdown = Mock(return_value=False) if hooks != "deadline" else None
    watermark_inputs["wait_pending_kv_append_tasks"].return_value = outcome
    with caplog.at_level(logging.INFO):
        result = decode_engine.decide_after_page_boundary(
            **watermark_inputs, deadline_check=deadline, shutdown_probe=shutdown,
        )
    assert result.control == decode_engine._BOUNDARY_BREAK
    assert "Waited for 3 pending KV append tasks" in caplog.text
    watermark_inputs["wait_pending_kv_append_tasks"].assert_called_once_with(
        sync_distributed_errors=True, defer_errors=True,
        deadline_check=deadline, cohort_shutdown_probe=shutdown,
    )
    watermark_inputs["put_sequences_on_hold"].assert_called_once_with(
        ["live"], deadline_check=deadline, shutdown_probe=shutdown,
    )


@pytest.mark.parametrize("abort", ["shutdown", "deadline"])
def test_watermark_kv_drain_abort_precedes_hold_and_collectives(watermark_inputs, monkeypatch, abort):
    wait = watermark_inputs["wait_pending_kv_append_tasks"]
    deadline, shutdown = Mock(), Mock(return_value=False)
    gather = Mock(side_effect=AssertionError("gather after aborted drain"))
    monkeypatch.setattr(decode_engine.dist, "all_gather_object", gather)
    if abort == "shutdown":
        wait.return_value = WaitOutcome(2, aborted_for_shutdown=True)
        error, message = BoundedCollectiveShutdown, "cohort shutdown during KV append drain"
    else:
        wait.side_effect = TimeoutError("KV deadline")
        error, message = TimeoutError, "KV deadline"
    with pytest.raises(error, match=message):
        decode_engine.decide_after_page_boundary(
            **watermark_inputs, deadline_check=deadline, shutdown_probe=shutdown,
        )
    wait.assert_called_once_with(sync_distributed_errors=True, defer_errors=True,
                                 deadline_check=deadline, cohort_shutdown_probe=shutdown)
    gather.assert_not_called()
    for name in ("integrate_pending_async_load", "put_sequences_on_hold", "poll_admissions"):
        watermark_inputs[name].assert_not_called()


@pytest.mark.parametrize("case", ["hold", "pending", "admission", "active"])
@pytest.mark.parametrize("abort", [None, "deadline", "shutdown"])
def test_boundary_decisions_forward_wait_hooks(case, abort):
    from unittest.mock import Mock
    from batchgen.worker.bounded_collective import BoundedCollectiveShutdown
    deadline = Mock()
    shutdown = Mock(return_value=False)
    hooks = dict(deadline_check=deadline, shutdown_probe=shutdown)
    seen = []
    def callback(name, result):
        def run(*args, **kwargs):
            assert kwargs.pop("reason", None) == ("post_pending_load_finalize" if name == "counts" else None)
            assert kwargs == hooks
            seen.append(name)
            if abort:
                raise (TimeoutError(name) if abort == "deadline" else BoundedCollectiveShutdown(name))
            return result
        return run
    pool = SimpleNamespace(get_sequences_by_status=lambda status: [], has_queueing=lambda: False)
    kwargs = dict(
        watermark_triggered=case == "hold", timing=FastBoundaryTimingStats(),
        decode_uuids=[] if case == "pending" else ["row"], batch=[0],
        pending_async_task=None, pending_load_uuids=["load"] if case in {"hold", "pending"} else [],
        pending_load_local=[0], pending_load_global=[1], gpu_manager=None,
        force_host_boundary=False, new_tokens=torch.empty((1, 1)), rank=1, global_batch_size=1,
        admission_queue=object() if case == "admission" else None, global_batch=pool,
        host_kv_page_stats=None, cumulative_decode_iterations=1, cumulative_decode_boundaries=1,
        wait_pending_kv_append_tasks=lambda **kw: 0,
        integrate_pending_async_load=callback("integrate", (["loaded"], [0])),
        put_sequences_on_hold=callback("hold", None), poll_admissions=callback("admit", False),
        rebuild_page_table_for_batch=Mock(), sync_decode_moe_rank_counts=callback("counts", 1),
        rebuild_input_tokens=lambda batch: torch.empty((len(batch), 1)),
        host_capacity_due_all_ranks=callback("capacity", False), **hooks,
    )
    if abort:
        with pytest.raises(TimeoutError if abort == "deadline" else BoundedCollectiveShutdown):
            decode_engine.decide_after_page_boundary(**kwargs)
        assert len(seen) == 1
    else:
        outcome = decode_engine.decide_after_page_boundary(**kwargs)
        expected = {"hold": ["integrate", "hold"], "pending": ["integrate", "counts", "capacity"],
                    "admission": ["admit", "capacity"], "active": ["capacity"]}
        assert seen == expected[case]
        assert outcome.control == {"hold": "break", "pending": "continue"}.get(case, "fall_through")


def test_boundary_decision_body_equivalence_and_signature():
    _assert_body(_tree(_ENGINE_SOURCE))
    parameters = inspect.signature(decode_engine.decide_after_page_boundary).parameters
    assert list(parameters) == list(_CALLER_ARGUMENTS)
    assert all(parameter.kind is inspect.Parameter.KEYWORD_ONLY
               and parameter.default is (None if name in {"deadline_check", "shutdown_probe"}
                                         else inspect.Parameter.empty)
               for name, parameter in parameters.items())

    outcome_type = decode_engine.BoundaryDecisionOutcome
    assert [field.name for field in fields(outcome_type)] == ["control", *_RESULT_LOCALS]
    pending = object()
    outcome = outcome_type(
        control=decode_engine._BOUNDARY_BREAK, decode_uuids=[], batch=[],
        pending_async_task=pending, pending_load_uuids=[], pending_load_local=[],
        pending_load_global=[], force_host_boundary=False, new_tokens=torch.empty((0, 1)),
    )
    assert outcome.pending_async_task is pending
    with pytest.raises(FrozenInstanceError):
        outcome.control = decode_engine._BOUNDARY_CONTINUE


def _run_boundary(worker, *, helper=decode_engine.decide_after_page_boundary):
    """Execute the real guarded caller statements and stop at the first loop action."""
    _, _, guard = _boundary(_tree(_WORKER_SOURCE))
    if isinstance(worker.pending[0], SimpleNamespace) and not hasattr(worker.pending[0], "done"):
        worker.pending[0].done = lambda: True
    driver = ast.parse("""
def run(self, decode_uuids, batch, gpu_manager, new_tokens, global_batch_size):
    _pending_step = _readback_ring = _sampling_residency = None
    _step_timer = SimpleNamespace(mark=lambda *a: None, finish=lambda *a: None)
    _step_split = []
    STEP_BOUNDARY_ACTIONS = 63
    _resolution = SimpleNamespace(commit=SimpleNamespace(action_flags=True))
    async_dma = SimpleNamespace(
        has_pending_offload_slots=lambda: False,
        poll_retired_offloads=lambda: (),
        require_retired_offloads=lambda **kwargs: self._wait_pending_kv_append_tasks(**kwargs) if kwargs else 0,
    )
    _control_sequences = ()
    _check_step_wait_deadline = lambda phase: None
    step_control = SimpleNamespace(flush_completions=lambda **kw: None, begin_boundary_fence=lambda *a: None, poll_boundary_fence=lambda *a: True, bind=lambda *a, **kw: None, deliver=lambda *a: None)
    _bad_rows_drain_due = False
    local_iteration, last_boundary, force_host_boundary = 1, 0, True
    pending_async_task, pending_load_uuids, pending_load_local, pending_load_global = self.pending
    visited = False
    action = "break"
    while decode_uuids or visited:
        if visited:
            action = "continue"
            break
        visited = True
        pass
        action = "forward"
        break
    return action, locals()
""")
    loop = next(node for node in driver.body[0].body if isinstance(node, ast.While))
    (placeholder,) = [index for index, statement in enumerate(loop.body)
                      if isinstance(statement, ast.Pass)]
    loop.body[placeholder] = guard
    outcomes = []

    def decide(**kwargs):
        # These legacy equivalence traces exercise the public no-probe API.
        # Bounded transport and abort propagation have dedicated regressions.
        kwargs["deadline_check"] = kwargs["shutdown_probe"] = None
        outcome = helper(**kwargs)
        outcomes.append(outcome)
        return outcome

    scope = {
        "SimpleNamespace": SimpleNamespace,
        "decide_after_page_boundary": decide,
        "verify_boundary_page_table": decode_engine.verify_boundary_page_table,
        "_BOUNDARY_BREAK": decode_engine._BOUNDARY_BREAK,
        "_BOUNDARY_CONTINUE": decode_engine._BOUNDARY_CONTINUE,
    }
    exec(compile(ast.fix_missing_locations(driver), str(_ENGINE_SOURCE), "exec"), scope)
    action, caller = scope["run"](worker, ["entry"], [], worker.manager, worker.input_tokens, 9)
    (outcome,) = outcomes
    assert "_decision" not in caller
    assert caller["_control"] == outcome.control
    for name in _RESULT_LOCALS:
        assert caller[name] is getattr(outcome, name), name
    return action, outcome


class _Pool(SequenceBatch):
    def __init__(self, events):
        super().__init__()
        self.events = events

    def add_sequence(self, seq):
        self.events.append(("add", seq.uuid))
        super().add_sequence(seq)

    def __len__(self):
        result = super().__len__()
        self.events.append(("pool length", result))
        return result

    def has_queueing(self):
        result = super().has_queueing()
        self.events.append(("queueing", result))
        return result

    def get_sequences_by_status(self, status):
        self.events.append(("status", status))
        return super().get_sequences_by_status(status)


class _BoundaryWorker:
    def _cohort_shutdown_requested(self):
        return False

    _spec_settings = None
    model_context_length = 10000

    def _completion_outlet(self):
        return None
    _cumulative_boundary_ms = 10.0
    _cumulative_decode_boundaries = 3
    _cumulative_decode_iterations = 17
    _admission_queue = None

    def __init__(self, *, rank=1, uuids=None, rows=None, watermark=False, pending=None):
        self.events = []
        self.rank = rank
        self.global_batch = _Pool(self.events)
        self.uuids = [] if uuids is None else uuids
        self.rows = [] if rows is None else rows
        self._local_to_uuid_map = dict.fromkeys(range(100))
        self.watermark = watermark
        self.pending = (None, [], [], []) if pending is None else pending
        self.manager = None
        self.input_tokens = torch.empty((0, 1), dtype=torch.long)
        self.timing = FastBoundaryTimingStats(total_ms=2.5, total_active=len(self.uuids))

    def _page_boundary_fast(self, uuids, batch, manager, *pending, deadline_check=None, shutdown_probe=None):
        assert manager is self.manager
        assert all(value is original for value, original in zip(pending, self.pending, strict=True))
        return self.uuids, self.rows, *self.pending, self.timing, self.watermark

    def _bump_decode_row_epoch(self):
        self.events.append("epoch")

    def unexpected(self, *args, **kwargs):
        raise AssertionError("unexpected boundary collaborator")

    _local_indices_to_global_seq_ids = unexpected
    _wait_pending_kv_append_tasks = unexpected
    _integrate_pending_async_load = unexpected
    _put_sequences_on_hold = unexpected
    _poll_admissions = unexpected
    _rebuild_page_table_for_batch = unexpected
    _sync_decode_moe_rank_counts = unexpected
    _rebuild_input_tokens = unexpected
    _host_capacity_due_all_ranks = unexpected


def _assert_pending(outcome, worker, *, cleared):
    values = tuple(getattr(outcome, field) for field in _PENDING)
    if cleared:
        assert values == (None, [], [], [])
        assert len({id(value) for value in values[1:]}) == 3
        assert not any(value is old for value in values[1:] for old in worker.pending[1:])
    else:
        assert all(value is old for value, old in zip(values, worker.pending, strict=True))


def test_boundary_decision_exit_traces(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(decode_engine, "BATCHGEN_CB_DEBUG", False)
    monkeypatch.setattr(decode_engine, "BATCHGEN_MULTI_BATCH_DIAG", True)

    def run_case(path, action, events, *, watermark=False, rank=1, active=False, task=False,
                 load=False, local=False, integrated_empty=False, vote=False, mismatch=False):
        caplog.clear()
        uuids, rows = (["active"], [2]) if active else ([], [])
        load_rows = [4] if local else []
        pending = (SimpleNamespace(done=lambda: True) if task else None, ["load"] if load else [], load_rows, [40] if local else [])
        worker = _BoundaryWorker(rank=rank, uuids=uuids, rows=rows, watermark=watermark,
                                 pending=pending)
        integrated = ([], load_rows) if integrated_empty else (uuids + ["load"], rows + load_rows)
        final_uuids, final_rows = integrated if load else (uuids, rows)
        tokens = torch.empty((len(final_rows) + int(mismatch), 1), dtype=torch.long)

        def wait(*, sync_distributed_errors):
            assert sync_distributed_errors is True
            worker.events.append("append wait")
            return 1

        def integrate(*args):
            assert all(value is original for value, original in
                       zip(args, (*pending, uuids, rows, worker.manager), strict=True))
            worker.events.append("integrate")
            return integrated

        def hold(current):
            assert current is final_uuids
            worker.events.append("hold")

        def rebuild(current, manager):
            assert current is final_rows and manager is worker.manager
            worker.events.append("rebuild")

        def counts(current, *, reason):
            assert current is final_rows and reason == "post_pending_load_finalize"
            worker.events.append("counts")

        def rebuild_tokens(current):
            assert current is final_rows
            worker.events.append("tokens")
            return tokens

        def capacity(current):
            assert current is final_rows
            worker.events.append("vote")
            return vote

        worker._wait_pending_kv_append_tasks = wait
        worker._integrate_pending_async_load = integrate
        worker._put_sequences_on_hold = hold
        worker._rebuild_page_table_for_batch = rebuild
        worker._sync_decode_moe_rank_counts = counts
        worker._rebuild_input_tokens = rebuild_tokens
        worker._host_capacity_due_all_ranks = capacity
        if watermark:
            # Even when this live pool has queued work, X1 wins before poll.
            worker._admission_queue = object()
            worker.global_batch.add_sequence(SequenceEntry("queued", 0, 0, 1))
            assert worker.global_batch.has_queueing()
            worker.events.clear()

        actual, outcome = _run_boundary(worker)
        assert actual == action, path
        assert outcome.control == {"break": "break", "continue": "continue",
                                   "forward": "fall_through"}[action]
        assert outcome.decode_uuids is final_uuids and outcome.batch is final_rows
        assert outcome.force_host_boundary is vote
        assert outcome.new_tokens is (tokens if "tokens" in events else worker.input_tokens)
        _assert_pending(outcome, worker, cleared=load)
        assert worker.events == ["epoch", *events], path
        assert sum("POST-BOUNDARY new_tokens mismatch!" in msg for msg in caplog.messages) == mismatch

    run_case("X1 empty hold", "break", ["append wait", "hold"], watermark=True)
    run_case("X1 active", "break", ["append wait", "hold"], watermark=True, active=True)
    for local in (False, True):
        run_case("X1 load", "break", ["append wait", "integrate", "hold"],
                 watermark=True, active=True, load=True, local=local, task=local)
        for vote in (False, True):
            run_case("X3", "continue", ["integrate", "rebuild", "counts",
                                       *(["tokens"] if local else []), "vote"],
                     load=True, local=local, task=local, vote=vote)
    run_case("X4", "break", [])
    run_case("X4 after integration", "break", ["integrate", "rebuild", "counts"],
             load=True, integrated_empty=True)
    run_case("X5", "continue", ["vote"], active=True, vote=True)
    for mismatch in (False, True):
        run_case("X6", "forward", ["vote", "tokens"], active=True, mismatch=mismatch)

    # On rank 0, verify the pages are read only at the log site, with the
    # same formatting in both logging modes. An absent field projects None.
    worker = _BoundaryWorker(rank=0)
    worker._host_capacity_due_all_ranks = worker.unexpected
    for debug, stats in ((False, None), (True, {"used": 12, "total": 20, "free_percent": 40})):
        caplog.clear()
        monkeypatch.setattr(decode_engine, "BATCHGEN_CB_DEBUG", debug)
        if stats is not None:
            worker._host_kv_page_stats = stats
        action, _ = _run_boundary(worker)
        assert action == "break"
        (message,) = caplog.messages
        if debug:
            assert message.startswith("[Decode Interval 5] iter=17, total=2.5ms |")
            assert message.endswith(" | Host KV: 12/20 pages (40% free)")
        else:
            assert message.startswith("[Decode 4] iter=17 | STATUS:")
            assert "Host KV:" not in message
    worker._host_kv_page_stats = None
    caplog.clear()
    _run_boundary(worker)
    assert not any("Host KV:" in message for message in caplog.messages)


def _compile_source(path, node, namespace):
    # The worker module imports the GPU runtime. Run the unchanged method
    # bodies directly against CPU state and scripted collectives.
    future, = ast.parse("from __future__ import annotations").body
    module = ast.Module(body=[future, deepcopy(node)], type_ignores=[])
    scope = dict(namespace)
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), scope)
    return scope[node.name]


def _bind(worker, path, node, namespace):
    setattr(worker, node.name, MethodType(_compile_source(path, node, namespace), worker))


def _worker_method(tree, name):
    return _method(tree, "BatchGenWorker", name)


class _AdmissionWorker(_BoundaryWorker):
    _QUEUE_MESSAGE_TYPES = ("admit", "debug_state")
    _shutdown_requested = False
    _pending_debug_state = None
    torch_device = "cpu"
    world_size = 2
    model_context_length = 32
    max_input_length = 32

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name in {"_shutdown_requested", "_pending_debug_state"}:
            self.events.append((name, getattr(value, "generation", value)))


def _admission_trace(case, rank, *, poll=None, helper=decode_engine.decide_after_page_boundary):
    from batchgen.config.model_registry import DEBUG_KEY_REGISTRY

    worker = _AdmissionWorker(rank=rank, uuids=["active"], rows=[1] if rank == 0 else [])
    events = worker.events
    pool = worker.global_batch
    worker._host_capacity_due_all_ranks = lambda rows: False
    worker._rebuild_input_tokens = lambda rows: torch.empty((len(rows), 1))
    worker._group_uuids = set()
    worker._prefix = SimpleNamespace(rearm_drain_metric=lambda: events.append("rearm"))
    worker._prefill_prefix_pool_enabled = lambda: case.startswith("packing")
    worker._prefix_rank_packing_mode = lambda seqs: case.startswith("packing")
    worker._prefix_rank_cost_profile_disabled = lambda seqs: False
    worker._cached_prefix_rank_cost_profile = lambda disabled: None
    worker._stamp_prefix_prefill_order = lambda uuids: events.append(("prefix order", uuids))
    worker.prefix_cache_runtime_config = SimpleNamespace(group_specs=[SimpleNamespace(raw_page_tokens=2)])
    worker._server_prefill_token_cap = lambda: 32
    worker._response_queue = None
    worker.query_book = {}
    tokens_by_slot = {}
    worker._traj = SimpleNamespace(trajectory_book=SimpleNamespace(
        bind_batch=lambda uuids, capacities: [0],
        write_prompt=lambda slot, ids: tokens_by_slot.__setitem__(slot, ids),
    ))
    worker._trajectory_tokens = lambda seq, *, length: tokens_by_slot[seq._buffer_slot][:length]
    worker._publish_trajectory_pool_capacity = lambda: events.append("publish trajectory capacity")

    def build_query_book(uuids):
        events.append("build query book")
        for uuid in uuids:
            if pool.get_sequence(uuid).assigned_rank == rank:
                worker.query_book[uuid] = object()

    worker._build_local_query_book_for_admitted = build_query_book
    if case == "debug":
        debug_state = DEBUG_KEY_REGISTRY.empty.changed(set={"glm5_graph_path_log": True})
        message = {"type": "debug_state", "state": debug_state.to_wire()}
    elif case == "admit" or case.startswith("packing"):
        message = {"type": "admit", "entries": [{
            "request_id": "queued",
            "input_ids": torch.tensor([3, 4, 5], dtype=torch.int32).numpy(),
            "max_tokens": 4,
        }]}
    else:
        message = None

    def dequeue():
        assert rank == 0
        events.append("dequeue")
        if case == "empty":
            raise Empty
        return message

    if case != "no queue":
        worker._admission_queue = SimpleNamespace(get_nowait=dequeue)

    def broadcast(status, *, src):
        assert src == 0
        value = [int(message is not None), int(case == "shutdown")]
        if rank == 0:
            assert status.tolist() == value
        status.copy_(torch.tensor(value, dtype=status.dtype))
        events.append("dist.broadcast")

    def broadcast_object_list(payload, *, src):
        assert src == 0 and events[-1] == ("_shutdown_requested", False)
        if rank == 0:
            assert payload[0] is message
        payload[0] = message
        events.append("dist.broadcast_object_list")

    def all_gather(outputs, value):
        events.append("dist.all_gather")
        for output in outputs:
            output.copy_(value)
        if case == "packing placement mismatch":
            outputs[1][1] += 1
        if case == "packing input mismatch":
            outputs[1][0] += 1
            if events.count("dist.all_gather") == 1:
                outputs[1][1] += 1

    source = _tree(_WORKER_SOURCE)
    namespace = dict(
        torch=torch, np=np, hashlib=hashlib, logging=logging,
        SequenceStatus=SequenceStatus, SequenceEntry=SequenceEntry,
        DEBUG_KEY_REGISTRY=DEBUG_KEY_REGISTRY,
        time=SimpleNamespace(time=lambda: 1.0),
        dist=SimpleNamespace(broadcast=broadcast, broadcast_object_list=broadcast_object_list,
                             all_gather=all_gather),
    )
    namespace["_admitted_prompt_ids"] = _compile_source(
        _WORKER_SOURCE, _named(source.body, ast.FunctionDef, "_admitted_prompt_ids"), namespace,
    )
    for name in (
        "_take_queue_message", "receive_debug_state", "_admit_sequences_from_message",
        "_bind_admitted_prompts", "_assign_admitted_sequences_to_ranks", "_assign_ranks_for_prefix_sharing",
    ):
        _bind(worker, _WORKER_SOURCE, _worker_method(source, name), namespace)
    _bind(worker, _WORKER_SOURCE, poll or _worker_method(source, "_poll_admissions"), namespace)

    if case.endswith("mismatch"):
        error = "inputs differ across ranks" if case == "packing input mismatch" else "packer non-determinism"
        with pytest.raises(RuntimeError, match=error):
            _run_boundary(worker, helper=helper)
    else:
        action, _ = _run_boundary(worker, helper=helper)
        assert action == "forward"  # A live, true queueing result cannot take X2 with watermark false.
    assert worker.global_batch is pool
    return worker, events


def _assert_admission(case, rank, *, poll=None, helper=decode_engine.decide_after_page_boundary):
    worker, events = _admission_trace(case, rank, poll=poll, helper=helper)
    expected = ["epoch"]
    collectives = []
    if case != "no queue":
        if rank == 0:
            expected.append("dequeue")
            if case == "shutdown":
                expected.append(("_shutdown_requested", True))
        expected += ["dist.broadcast", ("_shutdown_requested", case == "shutdown")]
        collectives.append("dist.broadcast")
        if case not in {"empty", "shutdown"}:
            expected.append("dist.broadcast_object_list")
            collectives.append("dist.broadcast_object_list")
    admitted = case == "admit" or case.startswith("packing")
    if admitted:
        expected += ["rearm", ("add", "queued"), "publish trajectory capacity"]
    if case == "debug":
        expected.append(("_pending_debug_state", 1))
        assert worker._pending_debug_state.generation == 1
    if case.startswith("packing"):
        expected += [("prefix order", ["queued"]), "dist.all_gather"]
        collectives.append("dist.all_gather")
    if case == "packing input mismatch":
        expected.append("dist.all_gather")
        collectives.append("dist.all_gather")
    if not case.endswith("mismatch"):
        if admitted:
            expected.append("build query book")
            if rank == 0:
                expected += [("pool length", 1), ("pool length", 1)]
        if case != "no queue":
            expected.append(("queueing", admitted))
            if admitted and rank == 0:
                expected.append(("status", SequenceStatus.QUEUEING))
        if rank == 0:
            expected.append(("status", SequenceStatus.ON_HOLD))
    assert worker._shutdown_requested is (case == "shutdown")
    assert events == expected
    if admitted:
        seq = worker.global_batch.get_sequence("queued")
        assert seq.status is SequenceStatus.QUEUEING
        if not case.endswith("mismatch"):
            assert seq.prompt_length == 3
            assert list(worker.query_book) == (["queued"] if seq.assigned_rank == rank else [])
    assert [event for event in events if isinstance(event, str) and event.startswith("dist.")] == collectives
    return collectives


def test_boundary_decision_admission_collective_trace(monkeypatch):
    monkeypatch.setattr(decode_engine, "BATCHGEN_MULTI_BATCH_DIAG", True)
    monkeypatch.setattr(decode_engine, "BATCHGEN_CB_DEBUG", False)
    for case in ("no queue", "empty", "shutdown", "debug", "admit", "packing",
                 "packing placement mismatch", "packing input mismatch"):
        assert _assert_admission(case, 0) == _assert_admission(case, 1)


_COUNT_STORES = (
    "_decode_local_count_tensor", "_decode_all_rank_counts", "_current_decode_local_batch_size",
    "_current_decode_max_rank_batch_size", "_current_decode_rank_token_counts",
)
_COUNT_OUTCOMES = ("local_count_tensor", "all_rank_counts", "current_local_batch_size",
                   "max_batch_size", "rank_token_counts")


def _assert_protocol_source(worker):
    finalize = _worker_method(worker, "_finalize_async_load_minimal")
    (call,) = _calls(finalize, "engine._finalize_async_load_minimal")
    kwargs = {kw.arg: ast.unparse(kw.value) for kw in call.keywords}
    assert kwargs["on_async_load_complete"] == "self._ensure_async_dma().clear_async_load_tensors"
    _assert_statements(finalize.body[-2:], ast.parse("""
self._bump_decode_row_epoch()
return updated_uuids, updated_batch
""").body)
    counts = _worker_method(worker, "_sync_decode_moe_rank_counts")
    assert _calls(counts, "self._rank_sync_engine._sync_decode_moe_rank_counts") == [counts.body[1].value]
    stores = "\n".join(f"self.{field} = outcome.{value}"
                       for field, value in zip(_COUNT_STORES, _COUNT_OUTCOMES, strict=True))
    _assert_statements(counts.body[:1], ast.parse("if self._spec_settings is not None:\n    return len(batch)").body)
    _assert_statements(counts.body[2:], ast.parse(stores + "\nreturn outcome.max_batch_size").body)

    for name, keyword, value in (
        ("_integrate_pending_async_load", "_finalize_async_load_minimal", "self._finalize_async_load_minimal"),
        ("_put_sequences_on_hold", "_sync_sequence_metadata", "self._sync_sequence_metadata"),
        ("_host_capacity_due_all_ranks", "_is_sequence_completed", "self._is_sequence_completed"),
    ):
        delegate = _worker_method(worker, name)
        (call,) = _calls(delegate, f"engine.{name}")
        assert delegate.body[-1].value is call
        assert [ast.unparse(kw.value) for kw in call.keywords if kw.arg == keyword] == [value]


class _PublicationWorker(_BoundaryWorker):
    _decode_row_epoch = 8

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name in _COUNT_STORES:
            self.events.append(name)

    def _bump_decode_row_epoch(self):
        self._decode_row_epoch += 1
        self.events.append(("epoch", self._decode_row_epoch))


def _assert_publications(case, rank, *, vote=False, capacity_tree=None, sync_tree=None,
                         helper=decode_engine.decide_after_page_boundary):
    local_rows = [5] if rank == 0 else []
    uuids = ["active"] if case in {"hold", "forward vote"} else []
    worker = _PublicationWorker(rank=rank, uuids=uuids, watermark=case == "hold")
    events = worker.events
    if case == "forward vote":
        worker.rows = local_rows
        worker.timing.total_active = 1
    else:
        local_task = SimpleNamespace(wait=lambda: events.append("task.wait")) if rank == 0 else None
        worker.pending = (local_task, ["loaded"], local_rows, [50] if rank == 0 else [])

    old_holder = object()
    channel = DecodeRoundAsyncChannel()
    channel.hold_async_load_tensors(old_holder)
    worker._async_dma = channel
    object.__setattr__(worker, "_decode_local_count_tensor", torch.zeros(1, dtype=torch.int64))
    object.__setattr__(worker, "_decode_all_rank_counts", torch.zeros(2, dtype=torch.int64))
    worker.query_book = {}
    worker.world_size = 2
    worker._decode_attn_tp_size = lambda: 1
    worker._uuid_to_local_map = {}  # No owned metadata payload is needed for the hold gather.
    worker._traj = SimpleNamespace(trajectory_book=None)
    worker._owns_host_kv = worker.unexpected
    worker._sync_trajectory_metadata = worker.unexpected
    worker._is_sequence_completed = worker.unexpected
    added_uuids = [*uuids, "loaded"]
    failure = RuntimeError("finalize failed")
    scope_worker = _tree(_WORKER_SOURCE)

    def finalize(ctx, *args, query_book, on_async_load_complete):
        assert query_book is worker.query_book
        assert channel.async_load_tensors == (old_holder,)
        assert all(value is expected for value, expected in
                   zip(args, (*worker.pending, worker.uuids, worker.rows, worker.manager), strict=True))
        events.append("finalize")
        on_async_load_complete()
        events.append("clear load keepalive")
        if case == "failure":
            raise failure
        return added_uuids, local_rows

    def gather_object(out, value):
        if value is None:
            events.append("dist.append_errors")
            return
        assert value == {}
        assert channel.async_load_tensors is None and worker._decode_row_epoch == 10
        events.append("dist.hold_metadata")

    def gather_into_tensor(output, local):
        assert local.tolist() == [len(local_rows)]
        output.copy_(torch.tensor([1, 0]))
        events.append("dist.moe_counts")

    def reduce(flag, *, op):
        assert op is max_op
        assert flag.tolist() == [int(vote and rank == 0)]
        flag.fill_(int(vote))
        events.append("dist.capacity_max")

    max_op = object()
    dist = SimpleNamespace(
        all_gather_object=gather_object, all_gather_into_tensor=gather_into_tensor,
        all_reduce=reduce, ReduceOp=SimpleNamespace(MAX=max_op),
        barrier=lambda: events.append("dist.barrier"),
    )

    def record_attention(wrapper, *, cur_batch):
        assert wrapper is attn
        assert channel.async_load_tensors is None and worker._decode_row_epoch == 10
        assert cur_batch == ([50] if local_rows else [])
        events.append("bind attention rows")

    attn = object()
    worker.manager = SimpleNamespace(
        is_initialized=True, _gpu_page_table_manager=None, page_table_slot_order=None, _sequences={50: object()},
        clear_page_table=lambda: events.append("clear page table"),
        rebuild_page_table=lambda ids: events.append(("rebuild page table", ids)),
        free_pages_for_sequences=lambda ids: events.append(("free pages", ids)),
    )
    worker._local_indices_to_global_seq_ids = lambda rows: [50]
    worker_namespace = dict(
        dist=dist, logging=logging, phase_state=SimpleNamespace(bind_step=record_attention),
        Attn_Wrapper=attn, host_kv_owner_reports=lambda all_states, group_size: {},
    )
    for name in (
        "_ensure_async_dma",
        "_wait_pending_kv_append_tasks", "_integrate_pending_async_load",
        "_finalize_async_load_minimal", "_put_sequences_on_hold", "_sync_sequence_metadata",
        "_sync_decode_moe_rank_counts", "_rebuild_page_table_for_batch", "_host_capacity_due_all_ranks",
    ):
        _bind(worker, _WORKER_SOURCE, _worker_method(scope_worker, name), worker_namespace)

    def local_due(ctx, batch, *, _is_sequence_completed):
        assert batch is local_rows
        assert _is_sequence_completed == worker._is_sequence_completed
        events.append("local vote")
        return bool(batch) and vote

    worker._kv_capacity_engine = SimpleNamespace(
        _finalize_async_load_minimal=finalize, _host_capacity_due_local=local_due,
    )
    capacity_namespace = dict(
        make_wait_probe=make_wait_probe,
        dist=dist, logging=logging, SeqEvent=SeqEvent, WaitOutcome=WaitOutcome,
        SequenceStatus=SequenceStatus, StatusEdge=StatusEdge, Transition=Transition,
        TransitionPlan=TransitionPlan, apply_or_raise=apply_or_raise,
        torch=SimpleNamespace(
            tensor=torch.tensor, int32=torch.int32,
            cuda=SimpleNamespace(synchronize=lambda device: events.append(("cuda.synchronize", device))),
        ),
    )
    if capacity_tree is None:
        capacity_tree = _tree(_CAPACITY_SOURCE)
    for name in ("_wait_pending_kv_append_tasks", "_integrate_pending_async_load",
                 "_put_sequences_on_hold", "_host_capacity_due_all_ranks"):
        _bind(worker._kv_capacity_engine, _CAPACITY_SOURCE,
              _method(capacity_tree, "KVCapacityEngine", name), capacity_namespace)
    if sync_tree is None:
        sync_tree = _tree(_RANK_SYNC_SOURCE)
    worker._rank_sync_engine = SimpleNamespace()
    _bind(worker._rank_sync_engine, _RANK_SYNC_SOURCE,
          _method(sync_tree, "RankSyncEngine", "_sync_decode_moe_rank_counts"),
          dict(torch=torch, dist=dist, MoeCountsOutcome=MoeCountsOutcome, BATCHGEN_MULTI_BATCH_DIAG=False,
               make_wait_probe=make_wait_probe))

    def transition(plan):
        assert [(t.uuid, t.to) for t in plan.transitions] == [
            (uuid, SequenceStatus.ON_HOLD) for uuid in added_uuids
        ]
        events.append("transition ON_HOLD")
        return ()

    held_sequences = {
        uuid: SimpleNamespace(
            global_idx=50 if uuid == "loaded" else 20,
            release_gpu_pages=lambda uuid=uuid: events.append(("release", uuid)),
            log_event=lambda event, owner, note: None,
        )
        for uuid in added_uuids
    }
    worker._decode_phase_context = lambda: SimpleNamespace(
        lifecycle_observer=None,
        facts=SimpleNamespace(rank=rank, world_size=2, device="cpu"),
        sched=SimpleNamespace(
            pool=SimpleNamespace(get_sequence=held_sequences.get, apply=transition),
            seq_table=SimpleNamespace(uuid_to_local={"loaded": 5} if rank == 0 else {}),
        ),
        gpu_kv=worker.manager,
        gpu_resident=SimpleNamespace(drop=lambda uuid: events.append(("drop", uuid))),
        parallel_manager=SimpleNamespace(
            set_num_tokens_per_rank=lambda n: events.append(("manager token unit", n)),
            set_rank_token_counts=lambda counts: events.append(("manager counts", counts.tolist())),
        ),
    )
    tokens = torch.empty((len(local_rows), 1))

    def rebuild_tokens(batch):
        assert batch is local_rows
        assert worker._current_decode_local_batch_size == len(local_rows)
        assert worker._current_decode_rank_token_counts is worker._decode_all_rank_counts
        assert worker._current_decode_max_rank_batch_size == 1
        events.append("tokens")
        return tokens

    worker._rebuild_input_tokens = rebuild_tokens
    expected = [("epoch", 9)]
    if case == "hold":
        expected.append("dist.append_errors")
    if case != "forward vote":
        if rank == 0:
            expected += ["task.wait", ("cuda.synchronize", "cpu")]
        expected += ["dist.barrier", "finalize", "clear load keepalive"]
    if case == "failure":
        outcomes = []

        def observe(**kwargs):
            result = helper(**kwargs)
            outcomes.append(result)
            return result

        with pytest.raises(RuntimeError) as caught:
            _run_boundary(worker, helper=observe)
        assert caught.value is failure and not outcomes
        assert channel.async_load_tensors is None and worker._decode_row_epoch == 9
    else:
        action, outcome = _run_boundary(worker, helper=helper)
        if case == "forward vote":
            assert vote and action == "continue" and outcome.force_host_boundary is True
            assert outcome.new_tokens is worker.input_tokens
            expected += ["local vote", "dist.capacity_max"]
        else:
            assert channel.async_load_tensors is None and worker._decode_row_epoch == 10
            assert outcome.decode_uuids is added_uuids and outcome.batch is local_rows
            _assert_pending(outcome, worker, cleared=True)
            expected.append(("epoch", 10))
            if case == "hold":
                assert action == "break"
                expected.append("dist.hold_metadata")
                if rank == 0:
                    expected += [("free pages", [50]), ("drop", "loaded")]
                expected += [("release", "active"), ("release", "loaded"),
                             "transition ON_HOLD", "dist.barrier"]
            else:
                assert action == "continue" and outcome.force_host_boundary is vote
                assert outcome.new_tokens is (tokens if rank == 0 else worker.input_tokens)
                expected += ([("rebuild page table", [50]), "bind attention rows"] if rank == 0 else
                             ["bind attention rows", "clear page table"])
                expected += ["dist.moe_counts", ("manager token unit", 1), ("manager counts", [1, 0]),
                             *_COUNT_STORES]
                if rank == 0:
                    expected.append("tokens")
                expected += ["local vote", "dist.capacity_max"]
    if rank == 0 and case != "hold":
        expected.insert(1, ("status", SequenceStatus.ON_HOLD))
    assert events == expected
    return [event for event in events if isinstance(event, str) and event.startswith("dist.")]


def test_boundary_decision_worker_publications_and_collectives():
    _assert_protocol_source(_tree(_WORKER_SOURCE))
    for case, vote in (("hold", False), ("retry", False), ("retry", True),
                       ("forward vote", True), ("failure", False)):
        assert _assert_publications(case, 0, vote=vote) == _assert_publications(case, 1, vote=vote)


def _statement_site(node, spelling):
    matches = [
        (body, index)
        for parent in ast.walk(node)
        for _, body in ast.iter_fields(parent)
        if isinstance(body, list)
        for index, statement in enumerate(body)
        if isinstance(statement, ast.stmt) and ast.unparse(statement) == spelling
    ]
    (site,) = matches
    return site


def _remove_statement(node, spelling):
    body, index = _statement_site(node, spelling)
    del body[index]
    if not body:
        body.append(ast.Pass())


def test_boundary_decision_mutations_are_rejected(monkeypatch):
    worker_tree = _tree(_WORKER_SOURCE)
    engine = _tree(_ENGINE_SOURCE)
    _assert_caller(worker_tree)
    _assert_body(engine)
    prefix_length = len(ast.parse(_CALLER_PREFIX).body)
    for mutation in ("swap cumulative publications", "helper before flag rebind",
                     "break before local rebinding"):
        mutant = deepcopy(worker_tree)
        _, _, guard = _boundary(mutant)
        body = guard.body
        if mutation == "swap cumulative publications":
            left, right = (next(i for i, node in enumerate(body)
                                if ast.unparse(node).startswith(f"self.{field} +="))
                           for field in ("_cumulative_boundary_ms", "_cumulative_decode_boundaries"))
            body[left], body[right] = body[right], body[left]
        elif mutation == "helper before flag rebind":
            body[prefix_length - 1], body[prefix_length] = body[prefix_length], body[prefix_length - 1]
        else:
            control_index = next(i for i, node in enumerate(body)
                                 if ast.unparse(node) == "_control = _decision.control")
            control, release, timing, break_branch, *rebind, continue_branch = body[control_index:]
            rebinds = body[prefix_length + 1:control_index]
            body[prefix_length + 1:] = [control, break_branch, *rebinds, release, timing, continue_branch]
        with pytest.raises(AssertionError):
            _assert_caller(mutant)

    for mutation in ("drop append drain", "make X3 conditional on vote", "return before hold"):
        mutant = deepcopy(engine)
        helper = _named(mutant.body, ast.FunctionDef, "decide_after_page_boundary")
        if mutation == "drop append drain":
            # Leave a valid mutant so the comparison fails on the missing drain.
            site, index = _statement_site(
                helper, "num_waited = _drain_kv_append_tasks_bounded(wait_pending_kv_append_tasks, "
                "deadline_check=deadline_check, shutdown_probe=shutdown_probe)"
            )
            site[index] = ast.parse("num_waited = 0").body[0]
        elif mutation == "make X3 conditional on vote":
            (retry,) = [node for node in ast.walk(helper) if isinstance(node, ast.If)
                        and ast.unparse(node.test) == "decode_uuids"]
            retry.body[-1] = ast.If(test=ast.Name(id="force_host_boundary", ctx=ast.Load()),
                                    body=[retry.body[-1]], orelse=[])
        else:
            body, index = _statement_site(helper, "put_sequences_on_hold(decode_uuids, **wait_kwargs)")
            body[index:index + 2] = [body[index + 1], body[index]]
        with pytest.raises(AssertionError):
            _assert_body(mutant)

    monkeypatch.setattr(decode_engine, "BATCHGEN_MULTI_BATCH_DIAG", True)
    monkeypatch.setattr(decode_engine, "BATCHGEN_CB_DEBUG", False)
    _assert_admission("admit", 0)
    worker = _tree(_WORKER_SOURCE)
    mutant_poll = deepcopy(_worker_method(worker, "_poll_admissions"))
    _remove_statement(mutant_poll, "dist.broadcast(status, src=0)")
    with pytest.raises(AssertionError):
        _assert_admission("admit", 0, poll=mutant_poll)

    mutant_helper = deepcopy(_named(engine.body, ast.FunctionDef, "decide_after_page_boundary"))
    body, index = _statement_site(mutant_helper, "has_q = global_batch.has_queueing()")
    body.insert(0, body.pop(index))
    snapshot = _compile_source(_ENGINE_SOURCE, mutant_helper, vars(decode_engine))
    with pytest.raises(AssertionError):
        _assert_admission("admit", 0, helper=snapshot)

    _assert_protocol_source(worker)
    mutant_worker = deepcopy(worker)
    finalize = _worker_method(mutant_worker, "_finalize_async_load_minimal")
    body, index = _statement_site(finalize, "self._bump_decode_row_epoch()")
    body[index - 1], body[index] = body[index], body[index - 1]
    with pytest.raises(AssertionError):
        _assert_protocol_source(mutant_worker)

    for left in range(len(_COUNT_STORES)):
        for right in range(left + 1, len(_COUNT_STORES)):
            mutant_worker = deepcopy(worker)
            counts = _worker_method(mutant_worker, "_sync_decode_moe_rank_counts")
            body = counts.body
            body[left + 2], body[right + 2] = body[right + 2], body[left + 2]
            with pytest.raises(AssertionError):
                _assert_protocol_source(mutant_worker)

    _assert_publications("retry", 0)
    for path, owner, name, drop, argument in (
        (_CAPACITY_SOURCE, "KVCapacityEngine", "_integrate_pending_async_load",
         "dist.barrier()", "capacity_tree"),
        (_RANK_SYNC_SOURCE, "RankSyncEngine", "_sync_decode_moe_rank_counts",
         "dist.all_gather_into_tensor(all_rank_counts, local_count_tensor)", "sync_tree"),
        (_CAPACITY_SOURCE, "KVCapacityEngine", "_host_capacity_due_all_ranks",
         "dist.all_reduce(flag, op=dist.ReduceOp.MAX)", "capacity_tree"),
    ):
        mutant_protocol = _tree(path)
        _remove_statement(_method(mutant_protocol, owner, name), drop)
        with pytest.raises(AssertionError):
            _assert_publications("retry", 0, **{argument: mutant_protocol})

    _assert_publications("hold", 0)
    mutant_helper = deepcopy(_named(engine.body, ast.FunctionDef, "decide_after_page_boundary"))
    body, index = _statement_site(mutant_helper, "put_sequences_on_hold(decode_uuids, **wait_kwargs)")
    pending_index = next(i for i, statement in enumerate(body)
                         if isinstance(statement, ast.If) and ast.unparse(statement.test) == "pending_load_uuids")
    body.insert(pending_index, body.pop(index))
    premature_hold = _compile_source(_ENGINE_SOURCE, mutant_helper, vars(decode_engine))
    with pytest.raises(AssertionError):
        _assert_publications("hold", 0, helper=premature_hold)
