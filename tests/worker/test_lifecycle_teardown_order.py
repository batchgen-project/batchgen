"""Direct CPU tests for WorkerLifecycleEngine ordered teardown and supervisor seam."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from batchgen.worker.worker_lifecycle_engine import (
    MODULE_CONTRACT,
    RuntimeTeardownTargets,
    WorkerLifecycleEngine,
    teardown_runtime_resources,
)

ROOT = Path(__file__).resolve().parents[2]


def test_worker_lifecycle_engine_imports_cleanly_on_cpu_without_torch() -> None:
    code = (
        "import sys\n"
        "import batchgen.worker.worker_lifecycle_engine\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'triton' not in sys.modules\n"
        "assert 'batchgen.core_engine' not in sys.modules\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr or res.stdout


def test_worker_lifecycle_engine_declares_k15_four_element_contract() -> None:
    for key in ("purpose", "state_lifetime", "owned_mutable_state", "allowed_collaborators"):
        assert key in MODULE_CONTRACT
    assert MODULE_CONTRACT["state_lifetime"] == "process"


def test_teardown_runtime_resources_enforces_exact_order() -> None:
    events: list[str] = []
    engine = SimpleNamespace(terminate=lambda: events.append("core_engine.terminate"))
    from batchgen.worker.graph_runtime import CapturedGraphOwner, GraphRuntime

    graph = GraphRuntime()
    runtime = SimpleNamespace(has_captured_verify_graphs=True)

    def release():
        events.append("release_verify_graphs")
        runtime.has_captured_verify_graphs = False

    runtime.release_verify_graphs = release
    graph.record_capture(CapturedGraphOwner.verify("verify", runtime))

    elapsed = teardown_runtime_resources(
        RuntimeTeardownTargets(
            rank=0,
            core_engine=engine,
            graph=graph,
            drop_model_and_kv=lambda: events.append("drop_model_and_kv"),
            drop_buffers_and_state=lambda: events.append("drop_buffers_and_state"),
            drop_engine_refs=lambda: events.append("drop_engine_refs"),
            drop_weights_storage=lambda: events.append("drop_weights_storage"),
            collect_garbage=lambda: events.append("gc.collect"),
        )
    )
    assert elapsed >= 0.0
    assert events == [
        "core_engine.terminate",
        "release_verify_graphs",
        "drop_model_and_kv",
        "drop_buffers_and_state",
        "drop_engine_refs",
        "gc.collect",
        "drop_weights_storage",
        "gc.collect",
    ]


def test_teardown_runtime_resources_fails_closed_without_unmapping_weights() -> None:
    events: list[str] = []

    def _boom() -> None:
        events.append("core_engine.terminate")
        raise RuntimeError("native terminate failed")

    with pytest.raises(RuntimeError, match="native terminate failed"):
        teardown_runtime_resources(
            RuntimeTeardownTargets(
                rank=3,
                core_engine=SimpleNamespace(terminate=_boom),
                graph=SimpleNamespace(
                    drop_refs_for_shutdown=lambda: events.append("graph.drop")
                ),
                drop_model_and_kv=lambda: events.append("drop_model_and_kv"),
                drop_buffers_and_state=lambda: events.append("drop_buffers_and_state"),
                drop_engine_refs=lambda: events.append("drop_engine_refs"),
                drop_weights_storage=lambda: events.append("drop_weights_storage"),
                collect_garbage=lambda: events.append("gc.collect"),
            )
        )
    assert events == ["core_engine.terminate"]


def test_worker_lifecycle_engine_watchdogs_start_disabled() -> None:
    engine = WorkerLifecycleEngine()
    fed: list[int] = []
    run_wd = SimpleNamespace(feed=lambda: fed.append(1))
    activation = []
    decode_wd = SimpleNamespace(set_active=activation.append)

    engine.set_watchdog(watchdog=run_wd)
    engine.set_decode_watchdog(watchdog=decode_wd)
    assert activation == [False]
    engine.feed_watchdog()
    assert fed == [1]
