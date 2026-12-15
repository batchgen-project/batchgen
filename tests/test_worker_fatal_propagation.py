"""Distributed worker fatals must fail active pool batches with the traceback."""

import ast
import asyncio
import copy
import logging
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
MAIN_LOOP = ROOT / "batchgen" / "worker" / "engine" / "server_worker_main_loop.py"
SCHEDULER = ROOT / "batchgen" / "server" / "batch_scheduler.py"
WORKER_MANAGER = ROOT / "batchgen" / "server" / "worker_manager.py"


def _function(path, name, class_name=None):
    tree = ast.parse(path.read_text(), filename=str(path))
    body = tree.body
    if class_name is not None:
        body = next(
            node for node in body
            if isinstance(node, ast.ClassDef) and node.name == class_name
        ).body
    return copy.deepcopy(next(
        node for node in body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == name
    ))


def _isolated_functions(path, names, globals_):
    module = ast.Module(
        body=[_function(path, name) for name in names],
        type_ignores=[],
    )
    namespace = dict(globals_)
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return [namespace[name] for name in names]


def _isolated_scheduler():
    methods = [
        _function(SCHEDULER, "_fail_all_active_batches", "BatchScheduler"),
        _function(SCHEDULER, "_discard_failed_batch", "BatchScheduler"),
        _function(SCHEDULER, "_pool_completion_listener", "BatchScheduler"),
    ]
    module = ast.Module(
        body=[ast.ClassDef(
            name="IsolatedBatchScheduler",
            bases=[],
            keywords=[],
            body=methods,
            decorator_list=[],
        )],
        type_ignores=[],
    )
    namespace = {
        "asyncio": asyncio,
        "logger": logging.getLogger(__name__),
        "BatchStatus": SimpleNamespace(FAILED="failed"),
    }
    exec(compile(ast.fix_missing_locations(module), str(SCHEDULER), "exec"), namespace)
    return namespace["IsolatedBatchScheduler"]


def test_first_python_fatal_is_published_atomically(monkeypatch):
    class FakeStore:
        def __init__(self):
            self.calls = []

        def compare_set(self, key, expected, desired):
            self.calls.append((key, expected, desired))
            return desired.encode()

    store = FakeStore()
    import torch.distributed.distributed_c10d as c10d
    monkeypatch.setattr(c10d, "_get_default_store", lambda: store)
    (publish,) = _isolated_functions(
        MAIN_LOOP,
        ["_publish_worker_fatal_to_store"],
        {
            "logging": logging,
            "_WORKER_FATAL_STORE_KEY": "batchgen_worker_fatal_v1",
        },
    )

    publish("rank-8 traceback")

    assert store.calls == [
        ("batchgen_worker_fatal_v1", "", "rank-8 traceback")
    ]


def test_pool_mode_exception_reaches_outer_fatal_boundary():
    impl = _function(MAIN_LOOP, "_server_worker_main_impl")
    pool_guard = next(
        node for node in ast.walk(impl)
        if isinstance(node, ast.If)
        and "Pool mode init received" in ast.unparse(node)
    )
    handler = next(
        handler for node in ast.walk(pool_guard)
        if isinstance(node, ast.Try)
        for handler in node.handlers
        if "Error in pool mode" in ast.unparse(handler)
    )

    assert any(isinstance(node, ast.Raise) for node in handler.body)
    assert "response_queue.put" not in ast.unparse(handler)


def test_pool_shutdown_error_fails_storage_before_acknowledgement():
    trace = []
    tracker = SimpleNamespace(is_complete=False, is_failed=False, error=None)

    class Worker:
        def report_worker_fatal(self, error, persisted=False):
            trace.append(("worker_ack", error, persisted))

    scheduler_type = _isolated_scheduler()
    scheduler = scheduler_type()
    # The listener loops until the scheduler stops; end it once the
    # shutdown item has been acknowledged.
    scheduler._stopped = SimpleNamespace(
        is_set=lambda: any(item[0] == "worker_ack" for item in trace)
    )
    scheduler.worker = Worker()
    scheduler._pump_generation = 0
    scheduler._completion_inbox = asyncio.Queue()
    scheduler._completion_inbox.put_nowait(
        (0, {"type": "pool_shutdown", "error": "rank 8\nTraceback"})
    )
    scheduler._scheduling_pool = SimpleNamespace(
        _batch_trackers={"batch-1": tracker},
        remove_batch_tracker=lambda batch_id: None,
        clear_active_slots=lambda: trace.append(("slots_cleared",)),
    )
    scheduler._intake_pool = SimpleNamespace(
        remove_batch_entries=lambda batch_id: 0,
        remove_batch_info=lambda batch_id: None,
    )
    scheduler._pool_request_meta = {}
    scheduler._fail_pending_turns = lambda error_msg: None
    scheduler.storage = SimpleNamespace(
        update_batch_status=lambda batch_id, status, **kwargs: trace.append(
            ("storage", batch_id, {"status": status, **kwargs})
        ),
    )

    asyncio.run(scheduler._pool_completion_listener())

    assert tracker.error == "rank 8\nTraceback"
    storage_index = next(i for i, item in enumerate(trace) if item[0] == "storage")
    ack_index = next(i for i, item in enumerate(trace) if item[0] == "worker_ack")
    assert storage_index < ack_index
    assert trace[storage_index][1] == "batch-1"
    assert trace[storage_index][2] == {
        "status": "failed",
        "error": "worker_fatal: rank 8\nTraceback",
    }
    # The scheduler persisted the fatal itself, so the ack must say so.
    assert trace[ack_index][2] is True


def test_worker_manager_acknowledges_before_requesting_shutdown():
    method = _function(WORKER_MANAGER, "report_worker_fatal", "WorkerManager")
    module = ast.Module(
        body=[ast.ClassDef(
            name="IsolatedWorkerManager",
            bases=[],
            keywords=[],
            body=[method],
            decorator_list=[],
        )],
        type_ignores=[],
    )
    namespace = {}
    exec(
        compile(ast.fix_missing_locations(module), str(WORKER_MANAGER), "exec"),
        namespace,
    )
    manager = namespace["IsolatedWorkerManager"]()
    trace = []
    manager._fatal_ack_event = SimpleNamespace(
        set=lambda: trace.append("ack")
    )
    manager._handle_worker_failure = lambda reason, exc: trace.append(
        ("shutdown", reason, exc)
    )

    manager.report_worker_fatal("exact traceback")

    assert trace == ["ack", ("shutdown", "exact traceback", None)]
