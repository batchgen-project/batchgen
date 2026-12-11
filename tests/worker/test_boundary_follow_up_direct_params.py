"""CPU tests for the decode boundary verifier and its caller."""

import ast
import inspect
from dataclasses import FrozenInstanceError, fields
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from batchgen.worker import decode_engine
from batchgen.worker.decode_engine import BoundaryFollowUpOutcome, verify_boundary_page_table


_BEFORE_DISPATCH = """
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
"""

_DISPATCH_THROUGH_REBIND = """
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
self._bump_decode_row_epoch()
self._cumulative_boundary_ms += timing.total_ms
self._cumulative_decode_boundaries += 1
_page_table_verified_this_batch = False
_follow_up_out = verify_boundary_page_table(
    batch=batch,
    gpu_manager=gpu_manager,
    local_indices_to_global_seq_ids=self._local_indices_to_global_seq_ids,
)
_page_table_verified_this_batch = _follow_up_out.page_table_verified_this_batch
"""

_VERIFIER_BODY = """
if batch and gpu_manager and gpu_manager.is_initialized:
    post_boundary_slot_order = gpu_manager.page_table_slot_order
    if post_boundary_slot_order is not None:
        post_boundary_batch_global_ids = local_indices_to_global_seq_ids(batch)
        if post_boundary_slot_order != post_boundary_batch_global_ids:
            gpu_manager.rebuild_page_table(post_boundary_batch_global_ids)
_page_table_verified_this_batch = True
return BoundaryFollowUpOutcome(page_table_verified_this_batch=_page_table_verified_this_batch)
"""


def _worker_tree():
    path = Path(__file__).resolve().parents[2] / "batchgen" / "batchgen_worker.py"
    return ast.parse(path.read_text(), filename=str(path))


def _boundary(tree):
    worker_cls = next(node for node in tree.body
                      if isinstance(node, ast.ClassDef) and node.name == "BatchGenWorker")
    run = next(node for node in worker_cls.body
               if isinstance(node, ast.FunctionDef) and node.name == "_run_decoupled_gpu_decode")
    loop = next(node for node in run.body
                if isinstance(node, ast.While) and ast.unparse(node.test) == "decode_uuids")
    (boundary,) = [
        node for node in loop.body
        if isinstance(node, ast.If)
        and ast.unparse(node.test)
        == "_resolution.commit.action_flags & STEP_BOUNDARY_ACTIONS"
    ]
    return run, boundary


def _assert_caller_order(tree):
    run, boundary = _boundary(tree)
    dispatch = [
        node for node in ast.walk(run)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "self._page_boundary_fast"
    ]
    verifier = [
        node for node in ast.walk(run)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "verify_boundary_page_table"
    ]
    mapper_refs = [
        node for node in ast.walk(run)
        if isinstance(node, ast.Attribute)
        and ast.unparse(node) == "self._local_indices_to_global_seq_ids"
    ]
    assert len(dispatch) == 1
    assert len(verifier) == 1

    before_dispatch = ast.parse(_BEFORE_DISPATCH).body
    through_rebind = ast.parse(_DISPATCH_THROUGH_REBIND).body
    assert [ast.dump(node) for node in boundary.body[:len(before_dispatch)]] == [
        ast.dump(node) for node in before_dispatch
    ]
    start = len(before_dispatch)
    end = start + len(through_rebind)
    assert [ast.dump(node) for node in boundary.body[start:end]] == [
        ast.dump(node) for node in through_rebind
    ]
    assert boundary.body[start + 1].body[0].value is dispatch[0]
    assert boundary.body[end - 2].value is verifier[0]
    assert mapper_refs == [verifier[0].keywords[2].value]
    (decision,) = [
        node for node in ast.walk(run)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "decide_after_page_boundary"
    ]
    guarded_decision = boundary.body[end]
    assert isinstance(guarded_decision, ast.Try)
    assert ast.unparse(guarded_decision.body[0].targets[0]) == "_decision"
    assert guarded_decision.body[0].value is decision
    assert ast.unparse(guarded_decision.handlers[0].type) == "BoundedCollectiveShutdown"
    assert {keyword.arg: ast.unparse(keyword.value) for keyword in decision.keywords} == {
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
        "host_kv_page_stats": "getattr(self, '_host_kv_page_stats', None)",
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
    (helper,) = [node for node in _engine_tree().body if isinstance(node, ast.FunctionDef)
                 and node.name == "decide_after_page_boundary"]
    (watermark,) = [node for node in helper.body if isinstance(node, ast.If)
                   and ast.unparse(node.test) == "watermark_triggered"]
    assert isinstance(watermark, ast.If)
    assert ast.unparse(watermark.test) == "watermark_triggered"
    assert ast.unparse(watermark.body[0]) == (
        "num_waited = _drain_kv_append_tasks_bounded(wait_pending_kv_append_tasks, "
        "deadline_check=deadline_check, shutdown_probe=shutdown_probe)"
    )


def _engine_tree():
    return ast.parse(Path(decode_engine.__file__).read_text())


class _PageTable:
    def __init__(self, slots, events):
        self.slots = slots
        self.events = events

    @property
    def slot_to_seq_id(self):
        self.events.append("read slots")
        return self.slots


class _Manager:
    def __init__(self, events, *, initialized=True, page_table=None, repair=None):
        self.events = events
        self.initialized = initialized
        self.page_table = page_table
        self.repair = repair

    def __bool__(self):
        self.events.append("manager truthiness")
        return True

    @property
    def is_initialized(self):
        self.events.append("check initialization")
        return self.initialized

    @property
    def page_table_slot_order(self):
        self.events.append("get page table")
        if not self.page_table:
            return None
        slots = self.page_table.slot_to_seq_id
        return list(slots) if slots else []

    def rebuild_page_table(self, ids):
        self.events.append(("rebuild", ids))
        if self.repair is not None:
            self.repair(ids)
        self.page_table.slots[:] = ids


def test_required_keyword_contract_and_equal_order():
    helper = next(node for node in _engine_tree().body
                  if isinstance(node, ast.FunctionDef) and node.name == "verify_boundary_page_table")
    assert [ast.dump(node) for node in helper.body] == [
        ast.dump(node) for node in ast.parse(_VERIFIER_BODY).body
    ]

    events = []
    batch = [2, 1]
    manager = _Manager(events, page_table=_PageTable([20, 10], events))

    def mapper(rows):
        assert rows is batch
        assert events[-1] == "read slots"
        events.append("map rows")
        return [20, 10]

    kwargs = dict(batch=batch, gpu_manager=manager, local_indices_to_global_seq_ids=mapper)
    parameters = inspect.signature(verify_boundary_page_table).parameters
    assert list(parameters) == list(kwargs)
    assert all(parameter.kind is inspect.Parameter.KEYWORD_ONLY
               and parameter.default is inspect.Parameter.empty
               for parameter in parameters.values())
    for name in kwargs:
        with pytest.raises(TypeError):
            verify_boundary_page_table(**{key: value for key, value in kwargs.items() if key != name})
    with pytest.raises(TypeError):
        verify_boundary_page_table(*kwargs.values())

    outcome = verify_boundary_page_table(**kwargs)
    assert type(outcome) is BoundaryFollowUpOutcome
    assert [field.name for field in fields(outcome)] == ["page_table_verified_this_batch"]
    with pytest.raises(TypeError):
        BoundaryFollowUpOutcome()
    with pytest.raises(FrozenInstanceError):
        outcome.page_table_verified_this_batch = False
    assert outcome.page_table_verified_this_batch is True
    assert events == [
        "manager truthiness", "check initialization", "get page table",
        "read slots", "map rows",
    ]


@pytest.mark.parametrize(
    "case, expected",
    [
        ("empty batch", []),
        ("no manager", []),
        ("uninitialized manager", ["manager truthiness", "check initialization"]),
        ("missing page table", ["manager truthiness", "check initialization", "get page table"]),
        ("falsey page table", ["manager truthiness", "check initialization", "get page table"]),
        ("empty slots", [
            "manager truthiness", "check initialization", "get page table",
            "read slots", ("rebuild", [20]),
        ]),
    ],
)
def test_boundary_and_empty_paths(case, expected):
    events = []
    table = None
    if case == "empty slots":
        table = _PageTable([], events)
    elif case == "falsey page table":
        table = False
    manager = _Manager(events, initialized=case != "uninitialized manager", page_table=table)
    batch = [] if case == "empty batch" else [2]
    mapper = Mock(return_value=[20])

    result = verify_boundary_page_table(
        batch=batch,
        gpu_manager=None if case == "no manager" else manager,
        local_indices_to_global_seq_ids=mapper,
    )
    assert result.page_table_verified_this_batch is True
    assert events == expected
    if case == "empty slots":
        mapper.assert_called_once_with(batch)
        assert table.slots == [20]
    else:
        mapper.assert_not_called()


class _BoundaryWorker:
    def _cohort_shutdown_requested(self):
        return False

    rank = 0
    _decode_row_epoch = 8
    _cumulative_boundary_ms = 10.0
    _cumulative_decode_boundaries = 3
    _cohort_shutdown_observed = False

    def __init__(self, completed, failure):
        self.events = []
        self.completed = completed
        self.failure = failure
        self.pending = object()
        self.ring = object()
        self.sampling = object()
        self.initial_uuids = ["old"]
        self.initial_batch = [1]
        self.task = object()
        self.load_lists = (["load"], [7], [70])
        self.new_uuids = ["new"]
        self.new_batch = [2]

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name in {"_cumulative_boundary_ms", "_cumulative_decode_boundaries",
                    "_cohort_shutdown_observed"}:
            self.events.append((name, value))

    def _finish_deferred_decode_step(self, step, ring, *, overlapped, deadline_check=None):
        assert step is self.pending and ring is self.ring and overlapped is False
        self.events.append("drain")
        if self.completed:
            return decode_engine._DECODE_WAIT_COMPLETED
        return decode_engine._DECODE_WAIT_ABANDONED

    def _quiesce_decode_for_cohort_shutdown(self, task):
        assert task is self.task and self._cohort_shutdown_observed is True
        self.events.append("quiesce")

    def _warn_sampling_bad_rows(self, sampling):
        assert sampling is self.sampling
        self.events.append("warn rows")

    def _page_boundary_fast(self, uuids, batch, manager, task, *load_lists, deadline_check=None, shutdown_probe=None):
        assert uuids is self.initial_uuids and batch is self.initial_batch
        assert manager is self.manager and task is self.task
        assert all(actual is expected for actual, expected in zip(load_lists, self.load_lists, strict=True))
        self.events.append("dispatch")
        return self.new_uuids, self.new_batch, None, [], [], [], SimpleNamespace(total_ms=2.5), True

    def _bump_decode_row_epoch(self):
        self._decode_row_epoch += 1
        self.events.append(("row epoch", self._decode_row_epoch))

    def _assert_published(self):
        assert self._decode_row_epoch == 9
        assert self._cumulative_boundary_ms == 12.5
        assert self._cumulative_decode_boundaries == 4

    def _local_indices_to_global_seq_ids(self, rows):
        self._assert_published()
        assert rows is self.new_batch
        self.events.append("map rows")
        if isinstance(self.failure, KeyError):
            raise self.failure
        return [20]

    def rebuild(self, ids):
        self._assert_published()
        assert ids == [20]
        self.events.append("repair callback")
        if self.failure is not None:
            raise self.failure

    def _wait_pending_kv_append_tasks(
        self, *, sync_distributed_errors, defer_errors, deadline_check, cohort_shutdown_probe,
    ):
        assert sync_distributed_errors is True
        assert defer_errors is True
        assert callable(deadline_check)
        assert cohort_shutdown_probe == self._cohort_shutdown_requested
        self.events.append("watermark")
        return 0

    def _put_sequences_on_hold(self, uuids, *, deadline_check=None, shutdown_probe=None):
        assert uuids is self.new_uuids
        assert callable(deadline_check)
        assert shutdown_probe == self._cohort_shutdown_requested
        self.events.append("hold")


def _execute_boundary(worker):
    _, boundary = _boundary(_worker_tree())
    entry = ast.parse("""
def execute(self, gpu_manager):
    decode_uuids, batch = self.initial_uuids, self.initial_batch
    _resolution = SimpleNamespace(commit=SimpleNamespace(action_flags=True))
    STEP_BOUNDARY_ACTIONS = 63
    _step_timer = SimpleNamespace(mark=lambda *a: None, finish=lambda *a: None)
    _step_split = []
    async_dma = SimpleNamespace(has_pending_offload_slots=lambda: False,
        require_retired_offloads=lambda **kwargs: self._wait_pending_kv_append_tasks(**kwargs) if kwargs else 0,
        poll_retired_offloads=lambda: ())
    _control_sequences = ()
    _check_step_wait_deadline = lambda phase: None
    step_control = SimpleNamespace(flush_completions=lambda **kw: None, begin_boundary_fence=lambda *a: None, poll_boundary_fence=lambda *a: True, deliver=lambda *a: None, bind=lambda *a, **kw: None)
    new_tokens = None
    global_batch_size = len(decode_uuids)
    pending_async_task = self.task
    pending_load_uuids, pending_load_local, pending_load_global = self.load_lists
    _pending_step, _readback_ring = self.pending, self.ring
    _sampling_residency, _bad_rows_drain_due = self.sampling, True
    local_iteration, last_boundary, force_host_boundary = 2, 1, True
    while decode_uuids:
        pass
        raise AssertionError("expected the watermark branch to exit the loop")
    return _page_table_verified_this_batch, _pending_step, _bad_rows_drain_due
""")
    entry.body[0].body[-2].body[0] = boundary

    def verifier(**kwargs):
        assert kwargs["batch"] is worker.new_batch
        assert kwargs["gpu_manager"] is worker.manager
        assert kwargs["local_indices_to_global_seq_ids"] == worker._local_indices_to_global_seq_ids
        worker.events.append("verify")
        outcome = verify_boundary_page_table(**kwargs)
        worker.events.append("outcome")
        return outcome

    scope = dict(SimpleNamespace=SimpleNamespace, verify_boundary_page_table=verifier,
                 decide_after_page_boundary=decode_engine.decide_after_page_boundary,
                 _BOUNDARY_BREAK=decode_engine._BOUNDARY_BREAK,
                 _BOUNDARY_CONTINUE=decode_engine._BOUNDARY_CONTINUE,
                 _DECODE_WAIT_COMPLETED=decode_engine._DECODE_WAIT_COMPLETED,
                 logging=Mock())
    exec(compile(ast.fix_missing_locations(entry), decode_engine.__file__, "exec"), scope)
    worker.manager = _Manager(worker.events, page_table=_PageTable([10], worker.events),
                              repair=worker.rebuild)
    worker._completion_outlet = lambda: None
    worker._cumulative_decode_iterations = 2
    worker.global_batch = SimpleNamespace(get_sequence=lambda uid: None)
    worker.task = SimpleNamespace(done=lambda: True)
    worker.model_context_length = 10000
    worker._local_to_uuid_map = dict.fromkeys(range(100))
    return scope["execute"](worker, worker.manager)


_SUCCESS_THROUGH_LOOKUP = [
    "drain", "warn rows", "dispatch", ("row epoch", 9), ("_cumulative_boundary_ms", 12.5),
    ("_cumulative_decode_boundaries", 4), "verify", "manager truthiness", "check initialization",
    "get page table", "read slots", "map rows",
]


@pytest.mark.parametrize("failure", [KeyError("unmapped row"), RuntimeError("rebuild failed")],
                         ids=["unmapped-row", "rebuild-failed"])
def test_invalid_input_and_failing_repair_publish_counters_first(failure):
    worker = _BoundaryWorker(completed=True, failure=failure)
    with pytest.raises(type(failure)) as raised:
        _execute_boundary(worker)
    assert type(raised.value) is type(failure)
    assert raised.value is failure
    expected = list(_SUCCESS_THROUGH_LOOKUP)
    if isinstance(failure, RuntimeError):
        expected += [("rebuild", [20]), "repair callback"]
    assert worker.events == expected


@pytest.mark.parametrize(
    "slots, mutate_during_lookup",
    [([10, 20], True), ([20], False)],
    ids=["misordered-snapshot", "slot-count-mismatch"],
)
def test_recovery_rebuilds_once_from_the_pre_mapper_snapshot(slots, mutate_during_lookup):
    events = []
    batch = [2, 1]
    ordered_ids = [20, 10]
    table = _PageTable(list(slots), events)
    manager = _Manager(events, page_table=table)

    def mapper(rows):
        assert rows is batch
        if mutate_during_lookup:
            table.slots[:] = ordered_ids
        return ordered_ids

    kwargs = dict(batch=batch, gpu_manager=manager, local_indices_to_global_seq_ids=mapper)
    assert verify_boundary_page_table(**kwargs).page_table_verified_this_batch is True
    (rebuilt_ids,) = [event[1] for event in events if event[0] == "rebuild"]
    assert rebuilt_ids is ordered_ids
    assert table.slots == ordered_ids
    events.clear()
    assert verify_boundary_page_table(**kwargs).page_table_verified_this_batch is True
    assert not any(event[0] == "rebuild" for event in events)


def test_boundary_wiring_preserves_dispatch_and_shutdown_order():
    _assert_caller_order(_worker_tree())

    def unexpected(*args, **kwargs):
        raise AssertionError("unexpected post-boundary collaborator")

    worker = _BoundaryWorker(completed=True, failure=None)
    worker._cumulative_decode_iterations = 2
    worker._admission_queue = None
    worker.global_batch = object()
    worker._integrate_pending_async_load = unexpected
    worker._poll_admissions = unexpected
    worker._rebuild_page_table_for_batch = unexpected
    worker._sync_decode_moe_rank_counts = unexpected
    worker._rebuild_input_tokens = unexpected
    worker._host_capacity_due_all_ranks = unexpected
    assert _execute_boundary(worker) == (True, None, False)
    assert worker.events == _SUCCESS_THROUGH_LOOKUP + [
        ("rebuild", [20]), "repair callback", "outcome", "watermark", "hold",
    ]

    worker = _BoundaryWorker(completed=False, failure=None)
    uuids, batch = _execute_boundary(worker)
    assert uuids is worker.initial_uuids and batch is worker.initial_batch
    assert worker.events == ["drain", ("_cohort_shutdown_observed", True), "quiesce"]


@pytest.mark.parametrize("shutdown", [False, True])
def test_post_boundary_abort_reaches_live_worker_handler(shutdown):
    from batchgen.worker.bounded_collective import BoundedCollectiveShutdown
    worker = _BoundaryWorker(completed=True, failure=None)
    worker._admission_queue = None
    for name in ("_integrate_pending_async_load", "_poll_admissions", "_rebuild_page_table_for_batch",
                 "_sync_decode_moe_rank_counts", "_rebuild_input_tokens", "_host_capacity_due_all_ranks"):
        setattr(worker, name, Mock(side_effect=AssertionError("unexpected callback")))
    error = BoundedCollectiveShutdown("hold") if shutdown else TimeoutError("hold")
    worker._put_sequences_on_hold = Mock(side_effect=error)
    worker._quiesce_decode_for_cohort_shutdown = Mock()
    if shutdown:
        assert _execute_boundary(worker) == (worker.new_uuids, worker.new_batch)
        assert worker._cohort_shutdown_observed is True
        worker._quiesce_decode_for_cohort_shutdown.assert_called_once_with(None)
    else:
        with pytest.raises(TimeoutError) as raised:
            _execute_boundary(worker)
        assert raised.value is error
        assert worker._cohort_shutdown_observed is False
        worker._quiesce_decode_for_cohort_shutdown.assert_not_called()
    hooks = worker._put_sequences_on_hold.call_args.kwargs
    assert callable(hooks["deadline_check"])
    assert hooks["shutdown_probe"] == worker._cohort_shutdown_requested
