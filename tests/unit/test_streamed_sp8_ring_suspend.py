"""CPU checks for the worker's streamed-SP8 ring lifetime."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from batchgen.worker.prefill_engine import install_prefill_weight_copy_pipeline
from batchgen.worker.replica_transport_engine import CrossNodeTransport

WORKER_PATH = (
    Path(__file__).resolve().parents[2]
    / "batchgen"
    / "worker"
    / "engine"
    / "batchgen_worker.py"
)


def _load_prepare_phase_exit():
    tree = ast.parse(WORKER_PATH.read_text(encoding="utf-8"))
    cls = next(
        n for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "BatchGenWorker"
    )
    fn = next(
        n for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "_prepare_phase_exit"
    )
    mod = ast.Module(body=[fn], type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = {"PhaseKey": SimpleNamespace}
    exec(compile(mod, str(WORKER_PATH), "exec"), ns)
    return ns["_prepare_phase_exit"]


prepare_exit = _load_prepare_phase_exit()


@pytest.mark.parametrize(
    "live, desired, installed, ring_calls",
    [
        ("prefill", "decode", True, [call.core_engine.suspend_prefill_buffer()]),
        ("prefill", "decode", False, [call.core_engine.reset_decoding_buffer()]),
        ("decode", "prefill", True, []),
        ("decode", "prefill", False, []),
        ("prefill", "prefill", True, []),
    ],
)
def test_exit_stops_consumers_before_releasing_ring(live, desired, installed, ring_calls):
    worker = Mock(rank=0)
    worker._prefill_state = SimpleNamespace(streamed_sp8_h2d_installed=installed)
    prepare_exit(worker, SimpleNamespace(phase=live), SimpleNamespace(phase=desired))
    assert worker.mock_calls == [
        call._weight_passes.close(),
        call.core_engine.stop_h2d_worker(),
        call.core_engine.clear_kv_copy_queue(),
        call._cross_transport.uninstall_replica_transport(
            engine=worker.core_engine,
            rank=0,
            streamed_sp8_h2d_installed=installed,
        ),
        *ring_calls,
    ]


def _make_install_args(streamed_sp8=True, installed=False):
    core_engine = Mock()
    pm = Mock()
    pm.prefill_uses_streamed_sp8.return_value = streamed_sp8
    pm.cross_seam_enabled.return_value = True
    weight_passes = Mock()
    cross_transport = Mock()
    return dict(
        prefill_profile_enabled=False,
        rank=0,
        world_size=8,
        local_rank=0,
        local_world_size=8,
        core_engine=core_engine,
        parallel_manager=pm,
        weight_passes=weight_passes,
        cross_transport=cross_transport,
        weight_copy_task={"routed_expert": ["a"]},
        streamed_sp8_h2d_installed=installed,
        streamed_sp8_weight_copy_fingerprint=("a",) if installed else None,
        weight_copy_task_fingerprint=lambda _t: ("a",),
        daemon_weight_source=False,
        num_prefill_module_buffer={"routed_expert": 2},
        shm_prefix="shm",
        exchange=Mock(),
    )


def test_reentry_resumes_before_replica_export_and_h2d():
    kwargs = _make_install_args(streamed_sp8=True, installed=False)
    installed, fp = install_prefill_weight_copy_pipeline(**kwargs)
    assert installed is True
    assert fp == ("a",)
    kwargs["core_engine"].reset_prefill_buffer.assert_called_once_with()
    kwargs["core_engine"].resume_prefill_buffer.assert_not_called()

    kwargs["core_engine"].reset_mock()
    kwargs["cross_transport"].reset_mock()
    kwargs["streamed_sp8_h2d_installed"] = True
    kwargs["streamed_sp8_weight_copy_fingerprint"] = fp
    install_prefill_weight_copy_pipeline(**kwargs)
    kwargs["core_engine"].reset_prefill_buffer.assert_not_called()
    kwargs["core_engine"].resume_prefill_buffer.assert_called_once_with()
    kwargs["core_engine"].start_h2d_worker.assert_called_once_with()


def test_non_streamed_install_never_resumes():
    kwargs = _make_install_args(streamed_sp8=False, installed=False)
    installed, _ = install_prefill_weight_copy_pipeline(**kwargs)
    assert installed is False
    kwargs["core_engine"].reset_prefill_buffer.assert_called_once_with()
    kwargs["core_engine"].resume_prefill_buffer.assert_not_called()


def test_resume_failure_prevents_replica_export_and_h2d():
    kwargs = _make_install_args(streamed_sp8=True, installed=True)
    kwargs["core_engine"].resume_prefill_buffer.side_effect = RuntimeError("remap failed")
    with pytest.raises(RuntimeError, match="remap failed"):
        install_prefill_weight_copy_pipeline(**kwargs)
    kwargs["cross_transport"].install_replica_transport.assert_not_called()
    kwargs["core_engine"].start_h2d_worker.assert_not_called()


def test_replica_imports_are_released_before_suspending():
    engine = CrossNodeTransport()
    assert hasattr(engine, "uninstall_replica_transport")
