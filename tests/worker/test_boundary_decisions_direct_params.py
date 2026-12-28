"""CPU checks for the post-page-boundary decisions and their caller."""

import ast
import hashlib
import inspect
import logging
import queue as queue_mod
from copy import deepcopy
from dataclasses import FrozenInstanceError, fields
from pathlib import Path
from queue import Empty
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from batchgen.worker.engine.continuous_batching import FastBoundaryTimingStats
from batchgen.sequence.lifespan import SeqEvent
from batchgen.worker.state.query_slots import ensure_query_book
from batchgen.sequence import SequenceBatch, SequenceEntry, SequenceStatus
from batchgen.worker import decode_engine
from batchgen.worker.admission import intake as _intake_mod
from batchgen.worker.admission.context import WaitOutcome
from batchgen.worker.admission.plan import (
    StatusEdge,
    Transition,
    TransitionPlan,
    apply_or_raise,
)
from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel
from batchgen.worker.bounded_collective import BoundedCollectiveShutdown
from batchgen.worker.decode_state import DecodeRuntimeState
from batchgen.worker.rank_context import RankContext
from batchgen.worker.rank_sync_engine import (
    sync_sequence_metadata as _sync_sequence_metadata_collective,
)
from batchgen.worker.state.sequence_table import SequenceTable
from tests.worker.test_boundary_follow_up_direct_params import (
    _assert_caller_order,
)
from tests.worker.test_decode_round_deps import make_deps

_ROOT = Path(__file__).resolve().parents[2]
_ENGINE_SOURCE = Path(decode_engine.__file__).resolve()
_WORKER_SOURCE = _ROOT / "batchgen" / "worker" / "engine" / "batchgen_worker.py"
_CAPACITY_SOURCE = _ENGINE_SOURCE.with_name("kv_capacity_engine.py")
_RANK_SYNC_SOURCE = _ENGINE_SOURCE.with_name("rank_sync_engine.py")



# Decision order from 1a610e5e709fb615adf987362091b079862a1d0c,
# with the calls expressed through the corresponding direct owners.
_BASELINE_REGION = """
# Check if watermark triggered - interrupt decode for prefill
if watermark_triggered:
    # CRITICAL FIX: Wait for pending KV append tasks BEFORE going ON_HOLD!
    # Without this, KV data may not be fully written to host when sequences
    # are later resumed, causing KV corruption and gibberish output.
    num_waited = _drain_kv_append_tasks_bounded(deps.async_dma.require_retired_offloads, deadline_check=deadline_check, shutdown_probe=shutdown_probe)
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
        decode_uuids, batch = deps.kv_engine._integrate_pending_async_load(
            deps.phase_ctx, pending_async_task, pending_load_uuids,
            pending_load_local, pending_load_global,
            decode_uuids, batch, gpu_manager,
            _finalize_async_load_minimal=lambda *args, **kwargs: finalize_async_load_minimal(deps, *args, **kwargs), **wait_kwargs,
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
    deps.kv_engine._put_sequences_on_hold(
        deps.phase_ctx, decode_uuids,
        _sync_sequence_metadata=lambda uuids, **kwargs: sync_decode_sequence_metadata(deps, uuids, **kwargs), **wait_kwargs,
    )
    # Exit decode loop - will return to generate() which will trigger prefill
    break

# Poll for new admissions at each page boundary.
# New batches may have been submitted during decode — drain them
# and break for prefill if QUEUEING sequences arrive.
if self._admission_queue is not None:
    admitted = deps.poll_admissions(**wait_kwargs)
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
        decode_uuids, batch = deps.kv_engine._integrate_pending_async_load(
            deps.phase_ctx, pending_async_task, pending_load_uuids,
            pending_load_local, pending_load_global,
            decode_uuids, batch, gpu_manager,
            _finalize_async_load_minimal=lambda *args, **kwargs: finalize_async_load_minimal(deps, *args, **kwargs), **wait_kwargs,
        )
        deps.kv_engine.rebuild_page_table_for_batch(
            batch, gpu_manager, rank=deps.rank_ctx.rank, global_batch=deps.global_batch,
            phase_state=deps.phase_state_mod, attn_wrapper=deps.attn_wrapper, seq_table=deps.seq_table,
        )
        deps.rank_sync.sync_decode_moe_rank_counts(
            deps.phase_ctx, batch, reason="post_pending_load_finalize", decode_state=deps.decode_state, **wait_kwargs,
        )

        if batch:
            new_tokens = rebuild_input_tokens(deps, batch)

        pending_async_task = None
        pending_load_uuids = []
        pending_load_local = []
        pending_load_global = []

        if decode_uuids:
            force_host_boundary = deps.kv_engine._host_capacity_due_all_ranks(
                deps.phase_ctx, batch,
                _is_sequence_completed=lambda seq: CompletionHandler.is_sequence_completed(deps.completion_ctx, seq), **wait_kwargs,
            )
            continue
    break

# Newly loaded ON_HOLD/PREFILLED rows may have a reservation that
# ends exactly at their current context.  Run the planner once more
# before forward; the check is collective but boundary-rate, not
# token-rate.
force_host_boundary = deps.kv_engine._host_capacity_due_all_ranks(
    deps.phase_ctx, batch,
    _is_sequence_completed=lambda seq: CompletionHandler.is_sequence_completed(deps.completion_ctx, seq), **wait_kwargs,
)
if force_host_boundary:
    continue

new_tokens = rebuild_input_tokens(deps, batch)
# DEBUG: Log tokens rebuild after boundary
if new_tokens.shape[0] != len(batch):
    logging.error(
        f"Rank {self.rank}: POST-BOUNDARY new_tokens mismatch! "
        f"batch_size={len(batch)}, new_tokens.shape={new_tokens.shape}"
    )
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
    "global_batch_size": "global_batch_size",
    "deadline_check": "_check_step_wait_deadline",
    "shutdown_probe": "deps.rank_sync._cohort_shutdown_requested",
}
_BASELINE_WORKER_SPELLINGS = {
    "self.rank": "rank",
    "self._admission_queue": "admission_queue",
    "self.global_batch": "global_batch",
    "self._host_kv_page_stats": "host_kv_page_stats",
    "self._cumulative_decode_iterations": "cumulative_decode_iterations",
    "self._cumulative_decode_boundaries": "cumulative_decode_boundaries",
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
    run = _named(tree.body, ast.FunctionDef, "run_decoupled_gpu_decode")
    (loop,) = [node for node in run.body
               if isinstance(node, ast.While) and ast.unparse(node.test) == "decode_uuids"]
    (guard,) = [node for node in loop.body if isinstance(node, ast.If) and ast.unparse(node.test) ==
                "_resolution.commit.action_flags & STEP_BOUNDARY_ACTIONS"]
    return run, loop, guard


def _assert_statements(actual, expected):
    assert [ast.dump(node) for node in actual] == [ast.dump(node) for node in expected]


def _assert_caller(tree):
    run, loop, guard = _boundary(tree)
    _assert_caller_order(tree)
    publications = [ast.unparse(node.func) for stmt in guard.body for node in ast.walk(stmt)
                    if isinstance(node, ast.Call) and ast.unparse(node.func) in
                    {"deps.seq_table.bump_row_epoch", "deps.decode_state.record_boundary_timing"}]
    assert publications == ["deps.seq_table.bump_row_epoch", "deps.decode_state.record_boundary_timing"]
    (decision,) = [node for node in guard.body if isinstance(node, ast.Try)
                   and _calls(node, "decide_after_page_boundary")]
    call, = decision.body
    after = guard.body[guard.body.index(decision) + 1:]
    assert ast.unparse(guard.body[guard.body.index(decision) - 1]) == "_page_table_verified_this_batch = _follow_up_out.page_table_verified_this_batch"
    assert isinstance(call, ast.Assign)
    assert [ast.unparse(target) for target in call.targets] == ["_decision"]
    assert _calls(run, "decide_after_page_boundary") == [call.value]
    assert [ast.unparse(arg) for arg in call.value.args] == ["deps"]
    assert [(kw.arg, ast.dump(kw.value)) for kw in call.value.keywords] == [
        (name, ast.dump(ast.parse(expression, mode="eval").body))
        for name, expression in _CALLER_ARGUMENTS.items()
    ]
    rebinds = "".join(f"{name} = _decision.{name}\n" for name in _RESULT_LOCALS)
    _assert_statements(after[:len(_RESULT_LOCALS) + 2], ast.parse(rebinds + """
_control = _decision.control
del _decision
""").body)
    assert [ast.unparse(n.test) for n in after if isinstance(n, ast.If)] == [
        "_control == _BOUNDARY_BREAK", "_control == _BOUNDARY_CONTINUE"]
    assert _calls(run, "finish_decode_round")[0].lineno > loop.end_lineno


def _outcome_return(control):
    bindings = ", ".join(f"{name}={name}" for name in _RESULT_LOCALS)
    return ast.parse(f"return BoundaryDecisionOutcome(control={control}, {bindings})").body[0]


class _BoundaryBody(ast.NodeTransformer):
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


_WORKER_SPELLINGS = _BASELINE_WORKER_SPELLINGS


def _assert_body(tree):
    helper = _named(tree.body, ast.FunctionDef, "decide_after_page_boundary")
    baseline = ast.parse(_BASELINE_REGION)
    groups = [sum(isinstance(node, ast.stmt) for node in ast.walk(stmt)) for stmt in baseline.body]
    assert groups[:4] + [sum(groups[4:])] == [13, 12, 13, 15, 6]
    expected = ast.parse("""
wait_kwargs = dict(deadline_check=deadline_check, shutdown_probe=shutdown_probe) if deadline_check or shutdown_probe else {}
rank = deps.rank_ctx.rank
admission_queue = deps.admission_queue
global_batch = deps.global_batch
host_kv_page_stats = deps.kv_state.host_kv_page_stats
cumulative_decode_iterations = deps.decode_state.cumulative_decode_iterations
cumulative_decode_boundaries = deps.decode_state.cumulative_decode_boundaries
""").body
    expected.extend(_BoundaryBody().visit(baseline).body)
    expected.append(_outcome_return("_BOUNDARY_FALL_THROUGH"))
    body = helper.body[1:] if ast.get_docstring(helper) else helper.body
    _assert_statements(body, expected)

    arguments = helper.args
    assert not (arguments.posonlyargs or arguments.vararg or arguments.kwarg)
    assert [argument.arg for argument in arguments.args] == ["deps"]
    assert [argument.arg for argument in arguments.kwonlyargs] == list(_CALLER_ARGUMENTS)
    assert arguments.kw_defaults[:-2] == [None] * (len(_CALLER_ARGUMENTS) - 2)
    assert all(ast.literal_eval(d) is None for d in arguments.kw_defaults[-2:])
    assert ast.unparse(helper.returns) == "BoundaryDecisionOutcome"
    assert not any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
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
    _assert_caller(_tree(_ENGINE_SOURCE))


def test_boundary_decision_body_equivalence_and_signature():
    _assert_body(_tree(_ENGINE_SOURCE))
    parameters = inspect.signature(decode_engine.decide_after_page_boundary).parameters
    assert list(parameters) == ["deps", *_CALLER_ARGUMENTS]
    assert all(parameter.kind is inspect.Parameter.KEYWORD_ONLY
               and parameter.default is inspect.Parameter.empty
               for parameter in list(parameters.values())[1:-2])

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


def _run_boundary(worker, *, owners=None, helper=decode_engine.decide_after_page_boundary):
    """Execute the real guarded caller statements and stop at the first loop action."""
    _, _, guard = _boundary(_tree(_ENGINE_SOURCE))
    driver = ast.parse("""
def run(self, decode_uuids, batch, gpu_manager, new_tokens, global_batch_size, deps):
    _pending_step = _readback_ring = _sampling_residency = None
    _bad_rows_drain_due = False
    local_iteration, last_boundary, force_host_boundary = 1, 0, True
    pending_async_task, pending_load_uuids, pending_load_local, pending_load_global = self.pending
    visited = False
    _step_timer = step_control = Mock()
    _control_sequences = _step_split = _check_step_wait_deadline = None
    _resolution = Mock()
    _resolution.commit.action_flags = STEP_BOUNDARY_ACTIONS
    async_dma = Mock()
    async_dma.has_pending_offload_slots.return_value = False
    action = "break"
    while decode_uuids or visited:
        if visited:
            action = "continue"
            break
        visited = True
        pass
        action = "forward"
        break
    self._cumulative_boundary_ms = deps.decode_state.cumulative_boundary_ms
    self._cumulative_decode_boundaries = deps.decode_state.cumulative_decode_boundaries
    return action, locals()
""")
    loop = next(node for node in driver.body[0].body if isinstance(node, ast.While))
    (placeholder,) = [index for index, statement in enumerate(loop.body)
                      if isinstance(statement, ast.Pass)]
    # The fixture supplies an already completed load to the real boundary.
    loop.body[placeholder] = guard
    outcomes = []

    def decide(bundle, **kwargs):
        assert bundle is deps
        outcome = helper(bundle, **kwargs)
        outcomes.append(outcome)
        return outcome

    if owners is None:
        ds = DecodeRuntimeState()
        ds.update_counters(
            cumulative_decode_iterations=worker._cumulative_decode_iterations,
            cumulative_decode_boundaries=worker._cumulative_decode_boundaries,
            cumulative_boundary_ms=worker._cumulative_boundary_ms,
        )
        owners = dict(
            rank_ctx=SimpleNamespace(rank=worker.rank),
            seq_table=SimpleNamespace(bump_row_epoch=worker._bump_decode_row_epoch),
            decode_state=ds,
            kv_engine=SimpleNamespace(
                _wait_pending_kv_append_tasks=lambda ctx, **kw: SimpleNamespace(
                    num_tasks=worker._wait_pending_kv_append_tasks(
                        sync_distributed_errors=kw["sync_distributed_errors"]
                    )
                ),
                _integrate_pending_async_load=lambda ctx, *a, **kw: worker._integrate_pending_async_load(*a),
                _put_sequences_on_hold=lambda ctx, uuids, **kw: worker._put_sequences_on_hold(uuids),
                rebuild_page_table_for_batch=lambda *a, **kw: worker._rebuild_page_table_for_batch(*a),
                _host_capacity_due_all_ranks=lambda ctx, batch, **kw: worker._host_capacity_due_all_ranks(batch),
            ),
            rank_sync=SimpleNamespace(
                sync_decode_moe_rank_counts=lambda ctx, batch, *, reason, decode_state:
                worker._sync_decode_moe_rank_counts(batch, reason=reason)
            ),
        )

    owners["rank_sync"]._cohort_shutdown_requested = None
    owners["completion_ctx"] = SimpleNamespace(model_context_length=8192)
    if not hasattr(owners["seq_table"], "local_to_uuid"):
        owners["seq_table"].local_to_uuid = {}
    for idx in range(16):
        owners["seq_table"].local_to_uuid.setdefault(idx, "loaded" if idx == 5 else "active")
    owners.setdefault("async_dma", SimpleNamespace(
        require_retired_offloads=lambda **kw: worker._wait_pending_kv_append_tasks(sync_distributed_errors=True)))
    deps = make_deps(
        **owners,
        boundary_planner=Mock(),
        boundary_executor=Mock(page_boundary_fast=lambda ctx, *a, **kw: worker._page_boundary_fast(*a)),
        admission_queue=worker._admission_queue,
        global_batch=worker.global_batch,
        kv_state=SimpleNamespace(host_kv_page_stats=getattr(worker, "_host_kv_page_stats", None)),
        poll_admissions=worker._poll_admissions,
    )
    scope = dict(vars(decode_engine), decide_after_page_boundary=decide, Mock=Mock, STEP_BOUNDARY_ACTIONS=1)
    exec(compile(ast.fix_missing_locations(driver), str(_ENGINE_SOURCE), "exec"), scope)
    with pytest.MonkeyPatch.context() as patch:
        # Mutated decision functions have their own compiled globals.
        patch.setitem(helper.__globals__, "rebuild_input_tokens",
                      lambda bundle, rows: worker._rebuild_input_tokens(rows))
        action, caller = scope["run"](worker, ["entry"], [], worker.manager, worker.input_tokens, 9, deps)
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
        self.watermark = watermark
        self.pending = (None, [], [], []) if pending is None else pending
        self.manager = None
        self.input_tokens = torch.empty((0, 1), dtype=torch.long)
        self.timing = FastBoundaryTimingStats(total_ms=2.5, total_active=len(self.uuids))

    def _page_boundary_fast(self, uuids, batch, manager, *pending):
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
    _pending_debug_state = None
    torch_device = "cpu"
    world_size = 2
    model_context_length = 32
    max_input_length = 32

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name == "_pending_debug_state":
            self.events.append((name, getattr(value, "generation", value)))


class _LifecycleEngineFake:
    """Single-writer shutdown flag owner, publishing writes into the trace."""

    def __init__(self, events):
        self._events = events
        self.shutdown_requested = False

    def set_shutdown_requested(self, requested):
        self.shutdown_requested = bool(requested)
        self._events.append(("_shutdown_requested", self.shutdown_requested))


class _RecordingSeqTable(SequenceTable):
    def __init__(self, events):
        super().__init__()
        self._events = events

    def bind(self, uuid, local_idx=None):
        self._events.append("build query book")
        return super().bind(uuid, local_idx)


def _admission_trace(case, rank, *, poll=None, helper=decode_engine.decide_after_page_boundary):
    from batchgen.config.model_registry import DEBUG_KEY_REGISTRY

    worker = _AdmissionWorker(rank=rank, uuids=["active"], rows=[1] if rank == 0 else [])
    events = worker.events
    worker._worker_lifecycle_engine = _LifecycleEngineFake(events)
    pool = worker.global_batch
    worker.rank_ctx = RankContext(
        rank=rank, world_size=2, local_rank=rank, local_world_size=2, decode_group_size=1
    )
    worker.seq_table = _RecordingSeqTable(events)
    worker._host_capacity_due_all_ranks = lambda rows: False
    worker._rebuild_input_tokens = lambda rows: torch.empty((len(rows), 1))
    worker._decode_state = DecodeRuntimeState()
    worker._prefix = SimpleNamespace(
        rearm_drain_metric=lambda: events.append("rearm"),
        prefix_cache_runtime_config=SimpleNamespace(
            group_specs=[SimpleNamespace(raw_page_tokens=2)]
        ),
        stamp_prefix_prefill_order=lambda uuids, **kwargs: events.append(
            ("prefix order", list(uuids))
        ),
    )
    worker._prefill_engine = SimpleNamespace(
        bind_runtime=lambda **kwargs: None,
        _prefill_prefix_pool_enabled=lambda: case.startswith("packing"),
        _prefix_rank_packing_mode=lambda seqs: case.startswith("packing"),
        prefix_rank_cost_profile_for_seqs=lambda seqs: None,
    )
    worker._server_prefill_token_cap = lambda: 32
    worker._assign_decode_dp_groups = lambda uuids: None
    worker._update_max_input_length_after_admit = lambda max_prompt: None
    worker._response_queue = None
    worker.query_book = {}
    tokens_by_slot = {}
    worker._traj = SimpleNamespace(
        trajectory_book=SimpleNamespace(
            bind_batch=lambda uuids, capacities: [0],
            write_prompt=lambda slot, ids: tokens_by_slot.__setitem__(slot, ids),
        ),
        tokens=lambda seq, *, length: tokens_by_slot[seq._buffer_slot][:length],
        publish_pool_capacity=lambda **kwargs: events.append("publish trajectory capacity"),
    )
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

    dequeued = False

    def dequeue():
        nonlocal dequeued
        assert rank == 0
        events.append("dequeue")
        if case == "empty" or dequeued:
            raise Empty
        dequeued = True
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
            assert payload[0] == [message]
        payload[0] = [message]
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
        queue_mod=queue_mod,
        torch=torch, np=np, hashlib=hashlib, logging=logging,
        SequenceStatus=SequenceStatus, SequenceEntry=SequenceEntry,
        get_debug_key_registry=lambda: DEBUG_KEY_REGISTRY,
        ensure_query_book=ensure_query_book,
        _intake_mod=_intake_mod,
        time=SimpleNamespace(time=lambda: 1.0),
        dist=SimpleNamespace(broadcast=broadcast, broadcast_object_list=broadcast_object_list,
                             all_gather=all_gather),
    )
    for name in (
        "_take_queue_message", "receive_debug_state", "_assign_admitted_sequences_to_ranks",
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
            elif case != "empty":
                expected.append("dequeue")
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
            seq = worker.global_batch.get_sequence("queued")
            if seq.assigned_rank == rank:
                expected.append("build query book")
            if rank == 0:
                expected += [("pool length", 1), ("pool length", 1)]
        if case != "no queue":
            expected.append(("queueing", admitted))
            if admitted and rank == 0:
                expected.append(("status", SequenceStatus.QUEUEING))
        if rank == 0:
            expected.append(("status", SequenceStatus.ON_HOLD))
    assert worker._worker_lifecycle_engine.shutdown_requested is (case == "shutdown")
    assert events == expected
    if admitted:
        seq = worker.global_batch.get_sequence("queued")
        assert seq.status is SequenceStatus.QUEUEING
        if not case.endswith("mismatch"):
            assert seq.prompt_length == 3
            assert set(worker.seq_table.uuid_to_local) == ({"queued"} if seq.assigned_rank == rank else set())
            assert len(worker.query_book) == (1 if seq.assigned_rank == rank else 0)
    assert [event for event in events if isinstance(event, str) and event.startswith("dist.")] == collectives
    return collectives


def test_boundary_decision_admission_collective_trace(monkeypatch):
    monkeypatch.setattr(decode_engine, "BATCHGEN_MULTI_BATCH_DIAG", True)
    monkeypatch.setattr(decode_engine, "BATCHGEN_CB_DEBUG", False)
    for case in ("no queue", "empty", "shutdown", "debug", "admit", "packing",
                 "packing placement mismatch", "packing input mismatch"):
        assert _assert_admission(case, 0) == _assert_admission(case, 1)


def _assert_protocol_source(engine):
    finalize = _named(engine.body, ast.FunctionDef, "finalize_async_load_minimal")
    (call,) = _calls(finalize, "deps.kv_engine._finalize_async_load_minimal")
    kwargs = {kw.arg: ast.unparse(kw.value) for kw in call.keywords}
    assert kwargs["on_async_load_complete"] == "deps.async_dma.clear_async_load_tensors"
    _assert_statements(finalize.body[-2:], ast.parse("""
deps.seq_table.bump_row_epoch()
return updated_uuids, updated_batch
""").body)
    counts = _named(engine.body, ast.FunctionDef, "decide_after_page_boundary")
    (call,) = _calls(counts, "deps.rank_sync.sync_decode_moe_rank_counts")
    assert [ast.unparse(kw.value) for kw in call.keywords if kw.arg == "decode_state"] == ["deps.decode_state"]

    for engine_method, keyword, value, count in (
        ("_integrate_pending_async_load", "_finalize_async_load_minimal",
         "lambda *args, **kwargs: finalize_async_load_minimal(deps, *args, **kwargs)", 2),
        ("_put_sequences_on_hold", "_sync_sequence_metadata",
         "lambda uuids, **kwargs: sync_decode_sequence_metadata(deps, uuids, **kwargs)", 1),
        ("_host_capacity_due_all_ranks", "_is_sequence_completed",
         "lambda seq: CompletionHandler.is_sequence_completed(deps.completion_ctx, seq)", 2),
    ):
        calls = _calls(counts, f"deps.kv_engine.{engine_method}")
        assert len(calls) == count
        for call in calls:
            assert [ast.unparse(kw.value) for kw in call.keywords if kw.arg == keyword] == [value]


class _PublicationWorker(_BoundaryWorker):
    _decode_row_epoch = 8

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
        local_task = SimpleNamespace(done=lambda: True, wait=lambda: events.append("task.wait")) if rank == 0 else None
        worker.pending = (local_task, ["loaded"], local_rows, [50] if rank == 0 else [])

    old_holder = object()
    channel = DecodeRoundAsyncChannel()
    channel.hold_async_load_tensors(old_holder)
    worker._async_dma = channel
    worker._decode_state = DecodeRuntimeState()
    worker._decode_state.decode_local_count_tensor = torch.zeros(1, dtype=torch.int64)
    worker._decode_state.decode_all_rank_counts = torch.zeros(2, dtype=torch.int64)
    worker.query_book = {}
    worker.world_size = 2
    added_uuids = [*uuids, "loaded"]
    failure = RuntimeError("finalize failed")

    def finalize(ctx, *args, on_async_load_complete):
        *load_args, query_book = args
        assert query_book is worker.query_book
        assert channel.async_load_tensors == (old_holder,)
        assert all(value is expected for value, expected in
                   zip(load_args, (*worker.pending, worker.uuids, worker.rows, worker.manager), strict=True))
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
    worker.seq_table = SimpleNamespace(
        local_to_uuid={}, uuid_to_local={}, bump_row_epoch=worker._bump_decode_row_epoch,
    )
    worker._local_indices_to_global_seq_ids = lambda rows: [50]

    def local_due(ctx, batch, *, _is_sequence_completed):
        assert batch is local_rows
        assert callable(_is_sequence_completed)
        events.append("local vote")
        return bool(batch) and vote

    worker._kv_capacity_engine = SimpleNamespace(
        _finalize_async_load_minimal=finalize, _host_capacity_due_local=local_due,
    )
    capacity_namespace = dict(
        dist=dist, logging=logging, SeqEvent=SeqEvent, WaitOutcome=WaitOutcome,
        SequenceStatus=SequenceStatus, StatusEdge=StatusEdge, Transition=Transition,
        TransitionPlan=TransitionPlan, apply_or_raise=apply_or_raise,
        IndexManager=SimpleNamespace(
            local_indices_to_global_seq_ids=lambda request, rows: [50],
        ),
        IndexLookupRequest=lambda **kwargs: None,
        torch=SimpleNamespace(
            tensor=torch.tensor, int32=torch.int32,
            cuda=SimpleNamespace(synchronize=lambda device: events.append(("cuda.synchronize", device))),
        ),
    )
    if capacity_tree is None:
        capacity_tree = _tree(_CAPACITY_SOURCE)
    for name in ("_wait_pending_kv_append_tasks", "_integrate_pending_async_load",
                 "_put_sequences_on_hold", "_host_capacity_due_all_ranks",
                 "rebuild_page_table_for_batch"):
        _bind(worker._kv_capacity_engine, _CAPACITY_SOURCE,
              _method(capacity_tree, "KVCapacityEngine", name), capacity_namespace)
    if sync_tree is None:
        sync_tree = _tree(_RANK_SYNC_SOURCE)
    worker._rank_sync_engine = SimpleNamespace()
    _bind(worker._rank_sync_engine, _RANK_SYNC_SOURCE,
          _method(sync_tree, "RankSyncEngine", "sync_decode_moe_rank_counts"),
          dict(torch=torch, dist=dist, logging=logging, BATCHGEN_MULTI_BATCH_DIAG=False, make_wait_probe=lambda *a, **k: None))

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
    phase_ctx = SimpleNamespace(
        facts=SimpleNamespace(rank=rank, world_size=2, device="cpu", max_step_tokens=1), lifecycle_observer=None,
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
    owners = dict(
        rank_ctx=SimpleNamespace(
            rank=rank, world_size=2, decode_group_size=1, owns_host_kv=worker.unexpected,
        ),
        phase_ctx=phase_ctx,
        decode_state=worker._decode_state,
        async_dma=channel,
        seq_table=worker.seq_table,
        query_book=worker.query_book,
        kv_engine=worker._kv_capacity_engine,
        rank_sync=worker._rank_sync_engine,
        traj_store=SimpleNamespace(trajectory_book=None, sync_seq_metadata=worker.unexpected),
        sync_seq_metadata_collective=_sync_sequence_metadata_collective,
        host_kv_owner_reports=lambda all_states, group_size: {},
        phase_state_mod=SimpleNamespace(bind_step=record_attention),
        attn_wrapper=attn,
    )
    tokens = torch.empty((len(local_rows), 1))

    def rebuild_tokens(batch):
        assert batch is local_rows
        state = worker._decode_state
        assert state.current_decode_local_batch_size == len(local_rows)
        assert state.current_decode_rank_token_counts is state.decode_all_rank_counts
        assert state.current_decode_max_rank_batch_size == 1
        events.append("tokens")
        return tokens

    worker._rebuild_input_tokens = rebuild_tokens
    expected = [("epoch", 9)]

    if case != "forward vote":
        if rank == 0:
            expected += ["task.wait", ("cuda.synchronize", "cpu")]
        expected += ["dist.barrier", "finalize", "clear load keepalive"]
    if case == "failure":
        outcomes = []

        def observe(bundle, **kwargs):
            result = helper(bundle, **kwargs)
            outcomes.append(result)
            return result

        with pytest.raises(RuntimeError) as caught:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(decode_engine, "dist", dist)
                _run_boundary(worker, helper=observe, owners=owners)
        assert caught.value is failure and not outcomes
        assert channel.async_load_tensors is None and worker._decode_row_epoch == 9
    else:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(decode_engine, "dist", dist)
            action, outcome = _run_boundary(worker, helper=helper, owners=owners)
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
                expected += ["dist.moe_counts", ("manager token unit", 1), ("manager counts", [1, 0])]
                if rank == 0:
                    expected.append("tokens")
                expected += ["local vote", "dist.capacity_max"]
    if rank == 0 and case != "hold":
        expected.insert(1, ("status", SequenceStatus.ON_HOLD))
    assert events == expected
    return [event for event in events if isinstance(event, str) and event.startswith("dist.")]


def test_boundary_decision_worker_publications_and_collectives():
    _assert_protocol_source(_tree(_ENGINE_SOURCE))
    for case, vote in (("hold", False), ("retry", False), ("retry", True),
                       ("forward vote", True), ("failure", False)):
        assert _assert_publications(case, 0, vote=vote) == _assert_publications(case, 1, vote=vote)


_HOLD_CALL = (
    "deps.kv_engine._put_sequences_on_hold(deps.phase_ctx, decode_uuids, "
    "_sync_sequence_metadata=lambda uuids, **kwargs: sync_decode_sequence_metadata(deps, uuids, **kwargs), **wait_kwargs)"
)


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
    body[index] = ast.Pass()


def test_boundary_decision_mutations_are_rejected(monkeypatch):
    engine = _tree(_ENGINE_SOURCE)
    _assert_caller(engine)
    _assert_body(engine)

    for mutation in ("swap cumulative publications", "helper before flag rebind",
                     "break before local rebinding"):
        mutant = deepcopy(engine)
        _, _, guard = _boundary(mutant)
        body = guard.body
        prefix_length = next(i for i, n in enumerate(body) if isinstance(n, ast.Try) and _calls(n, "decide_after_page_boundary"))
        if mutation == "swap cumulative publications":
            left, right = (next(i for i, node in enumerate(body)
                                if ast.unparse(node).startswith(prefix))
                           for prefix in ("deps.seq_table.bump_row_epoch(", "deps.decode_state.record_boundary_timing("))
            body[left], body[right] = body[right], body[left]
        elif mutation == "helper before flag rebind":
            body[prefix_length - 1], body[prefix_length] = body[prefix_length], body[prefix_length - 1]
        else:
            control_index = next(i for i, node in enumerate(body)
                                 if ast.unparse(node) == "_control = _decision.control")
            body.insert(prefix_length + 1, body.pop(control_index))
        with pytest.raises(AssertionError):
            _assert_caller(mutant)

    for mutation in ("drop append drain", "make X3 conditional on vote", "return before hold"):
        mutant = deepcopy(engine)
        helper = _named(mutant.body, ast.FunctionDef, "decide_after_page_boundary")
        if mutation == "drop append drain":
            # Leave a valid mutant so the comparison fails on the missing drain.
            site, index = _statement_site(
                helper, "num_waited = _drain_kv_append_tasks_bounded(deps.async_dma.require_retired_offloads, deadline_check=deadline_check, shutdown_probe=shutdown_probe)"
            )
            site[index] = ast.parse("num_waited = 0").body[0]
        elif mutation == "make X3 conditional on vote":
            (retry,) = [node for node in ast.walk(helper) if isinstance(node, ast.If)
                        and ast.unparse(node.test) == "decode_uuids"]
            retry.body[-1] = ast.If(test=ast.Name(id="force_host_boundary", ctx=ast.Load()),
                                    body=[retry.body[-1]], orelse=[])
        else:
            body, index = _statement_site(helper, _HOLD_CALL)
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

    _assert_protocol_source(engine)
    mutant_engine = deepcopy(engine)
    finalize = _named(mutant_engine.body, ast.FunctionDef, "finalize_async_load_minimal")
    body, index = _statement_site(finalize, "deps.seq_table.bump_row_epoch()")
    body[index - 1], body[index] = body[index], body[index - 1]
    with pytest.raises(AssertionError):
        _assert_protocol_source(mutant_engine)

    # Forwarding the sync without the single-owner decode state is rejected.
    mutant_engine = deepcopy(engine)
    counts = _named(mutant_engine.body, ast.FunctionDef, "decide_after_page_boundary")
    (call,) = _calls(counts, "deps.rank_sync.sync_decode_moe_rank_counts")
    call.keywords = [kw for kw in call.keywords if kw.arg != "decode_state"]
    with pytest.raises(AssertionError):
        _assert_protocol_source(mutant_engine)

    _assert_publications("retry", 0)
    for path, owner, name, drop, argument in (
        (_CAPACITY_SOURCE, "KVCapacityEngine", "_integrate_pending_async_load",
         "dist.barrier()", "capacity_tree"),
        (_RANK_SYNC_SOURCE, "RankSyncEngine", "sync_decode_moe_rank_counts",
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
    body, index = _statement_site(mutant_helper, _HOLD_CALL)
    pending_index = next(i for i, statement in enumerate(body)
                         if isinstance(statement, ast.If) and ast.unparse(statement.test) == "pending_load_uuids")
    body.insert(pending_index, body.pop(index))
    premature_hold = _compile_source(_ENGINE_SOURCE, mutant_helper, vars(decode_engine))
    with pytest.raises(AssertionError):
        _assert_publications("hold", 0, helper=premature_hold)


def test_full_host_reservation_allows_final_speculative_step(monkeypatch):
    from batchgen.worker.kv_capacity_engine import KVCapacityEngine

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
    from batchgen.worker.completion import CompletionContext
    deps = make_deps(
        phase_ctx=ctx, kv_engine=KVCapacityEngine(), admission_queue=None,
        decode_state=DecodeRuntimeState(), kv_state=SimpleNamespace(host_kv_page_stats=None),
        completion_ctx=CompletionContext(frozenset(), 8192, 1),
    )
    monkeypatch.setattr(decode_engine, "rebuild_input_tokens", lambda deps, batch: torch.empty((len(batch), 1)))
    outcome = decode_engine.decide_after_page_boundary(
        deps, watermark_triggered=False, timing=FastBoundaryTimingStats(),
        decode_uuids=[seq.uuid], batch=[0], pending_async_task=None,
        pending_load_uuids=[], pending_load_local=[], pending_load_global=[],
        gpu_manager=None, force_host_boundary=False, new_tokens=None, global_batch_size=1,
    )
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
            **_direct_decision(watermark_inputs), deadline_check=deadline, shutdown_probe=shutdown,
        )
    assert result.control == decode_engine._BOUNDARY_BREAK
    assert "Waited for 3 pending KV append tasks" in caplog.text
    watermark_inputs["wait_pending_kv_append_tasks"].assert_called_once_with(
        sync_distributed_errors=True, defer_errors=True,
        deadline_check=deadline, cohort_shutdown_probe=shutdown,
    )
    hold = watermark_inputs["put_sequences_on_hold"]
    hold.assert_called_once()
    assert hold.call_args.args[1] == ["live"]
    assert hold.call_args.kwargs["deadline_check"] is deadline
    assert hold.call_args.kwargs["shutdown_probe"] is shutdown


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
            **_direct_decision(watermark_inputs), deadline_check=deadline, shutdown_probe=shutdown,
        )
    wait.assert_called_once_with(sync_distributed_errors=True, defer_errors=True,
                                 deadline_check=deadline, cohort_shutdown_probe=shutdown)
    gather.assert_not_called()
    for name in ("integrate_pending_async_load", "put_sequences_on_hold", "poll_admissions"):
        watermark_inputs[name].assert_not_called()


@pytest.mark.parametrize("case", ["hold", "pending", "admission", "active"])
@pytest.mark.parametrize("abort", [None, "deadline", "shutdown"])
def test_boundary_decisions_forward_wait_hooks(case, abort, monkeypatch):
    from unittest.mock import Mock
    from batchgen.worker.bounded_collective import BoundedCollectiveShutdown
    deadline = Mock()
    shutdown = Mock(return_value=False)
    hooks = dict(deadline_check=deadline, shutdown_probe=shutdown)
    seen = []
    def callback(name, result):
        def run(*args, **kwargs):
            assert kwargs.pop("reason", None) == ("post_pending_load_finalize" if name == "counts" else None)
            for key in ("_finalize_async_load_minimal", "_sync_sequence_metadata", "decode_state", "_is_sequence_completed"):
                kwargs.pop(key, None)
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
    monkeypatch.setattr(decode_engine, "rebuild_input_tokens", lambda deps, batch: torch.empty((len(batch), 1)))
    kwargs = _direct_decision(kwargs)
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


def _direct_decision(inputs):
    kw = dict(inputs)
    kv = SimpleNamespace(
        _integrate_pending_async_load=kw.pop("integrate_pending_async_load"),
        _put_sequences_on_hold=kw.pop("put_sequences_on_hold"),
        rebuild_page_table_for_batch=kw.pop("rebuild_page_table_for_batch"),
        _host_capacity_due_all_ranks=kw.pop("host_capacity_due_all_ranks"),
    )
    kw.pop("rebuild_input_tokens")
    kw["deps"] = make_deps(
        kv_engine=kv, rank_ctx=SimpleNamespace(rank=kw.pop("rank")),
        async_dma=SimpleNamespace(require_retired_offloads=kw.pop("wait_pending_kv_append_tasks")),
        rank_sync=SimpleNamespace(sync_decode_moe_rank_counts=kw.pop("sync_decode_moe_rank_counts")),
        admission_queue=kw.pop("admission_queue"), poll_admissions=kw.pop("poll_admissions"),
        global_batch=kw.pop("global_batch"), kv_state=SimpleNamespace(host_kv_page_stats=kw.pop("host_kv_page_stats")),
        decode_state=SimpleNamespace(cumulative_decode_iterations=kw.pop("cumulative_decode_iterations"),
                                        cumulative_decode_boundaries=kw.pop("cumulative_decode_boundaries")),
    )
    return kw
