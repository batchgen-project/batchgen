"""Runtime topology and communication ranges must remain lane-scoped."""

from __future__ import annotations

import ast
import copy
import gc
import json
import logging
import os
import pickle
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Optional
import pytest

from tests.worker_method_source import worker_shaped_method_node

from batchgen.models.openai.gpt_oss_120b.converted_ckpt_plan import (
    check_converted_ckpt_format,
    plan_converted_ckpt_load,
)


ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "batchgen" / "batchgen_worker.py"
WORKER_MANAGER = ROOT / "batchgen" / "server" / "worker_manager.py"
HTTP_SERVER = ROOT / "batchgen" / "server" / "http_server.py"
GPT_OSS_PARAMETER_SERVER = (
    ROOT
    / "batchgen"
    / "models"
    / "openai"
    / "gpt_oss_120b"
    / "gpt_oss_parameter_server.py"
)
GPT_OSS_PS_MODULE = "batchgen.models.openai.gpt_oss_120b.gpt_oss_parameter_server"
MIXTRAL_PS_MODULE = "batchgen.models.mixtral.mixtral_parameter_server"

_RUN_PREFIX = "batchgen_lane-0_" + "0" * 32
# What _stop_workers needs of args to name this run's leftovers.
_FAKE_RUN_ARGS = SimpleNamespace(
    runtime_identity=SimpleNamespace(
        shm_prefix=f"{_RUN_PREFIX}.",
        runtime_dir=Path(tempfile.gettempdir()) / _RUN_PREFIX,
    )
)
_ABNORMAL_EXIT_WARNING = "Workers exited abnormally"


def _top_level_function(path: Path, name: str, globals_=None):
    tree = ast.parse(path.read_text(), filename=str(path))
    function = copy.deepcopy(
        next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == name
        )
    )
    module = ast.Module(body=[function], type_ignores=[])
    namespace = dict(globals_ or {})
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[name]


def _worker_method(name: str, globals_=None):
    # S8: a RankSync method resolves to its RankSyncEngine body, in the
    # worker's shape (the worker keeps only a same-name delegator).
    method = worker_shaped_method_node(name)
    module = ast.Module(
        body=[
            ast.ClassDef(
                name="IsolatedWorker",
                bases=[],
                keywords=[],
                body=[method],
                decorator_list=[],
            )
        ],
        type_ignores=[],
    )
    namespace = dict(globals_ or {})
    exec(compile(ast.fix_missing_locations(module), str(WORKER), "exec"), namespace)
    return namespace["IsolatedWorker"]


def _worker_manager_method(name: str, globals_=None):
    tree = ast.parse(WORKER_MANAGER.read_text(), filename=str(WORKER_MANAGER))
    manager = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "WorkerManager"
    )
    method = copy.deepcopy(
        next(
            node
            for node in manager.body
            if isinstance(node, ast.FunctionDef) and node.name == name
        )
    )
    module = ast.Module(
        body=[
            ast.ClassDef(
                name="IsolatedManager",
                bases=[],
                keywords=[],
                body=[method],
                decorator_list=[],
            )
        ],
        type_ignores=[],
    )
    namespace = {
        "logging": logging,
        "time": time,
        "_WORKER_SENTINEL_GRACE_S": 20.0,
        "_PRE_RENDEZVOUS_SENTINEL_GRACE_S": 2.0,
        "_WORKER_KILL_REAP_TIMEOUT_S": 5.0,
        "_WORKER_EXIT_PATH_SIGNAL": "signal",
        "list_run_named_objects": lambda shm_prefix, runtime_dir: [],
        **(globals_ or {}),
    }
    exec(
        compile(ast.fix_missing_locations(module), str(WORKER_MANAGER), "exec"),
        namespace,
    )
    return namespace["IsolatedManager"]


def _isolated_class(path: Path, class_name: str, method_names, globals_=None):
    tree = ast.parse(path.read_text(), filename=str(path))
    source_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    methods = [
        copy.deepcopy(
            next(
                node
                for node in source_class.body
                if isinstance(node, ast.FunctionDef) and node.name == method_name
            )
        )
        for method_name in method_names
    ]
    module = ast.Module(
        body=[
            ast.ClassDef(
                name="Isolated",
                bases=[],
                keywords=[],
                body=methods,
                decorator_list=[],
            )
        ],
        type_ignores=[],
    )
    namespace = dict(globals_ or {})
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace["Isolated"]


def _gpt_oss_parameter_server(convert_hook, cpp_init_calls, converted_ckpt_dir="/tmp/converted"):
    fake_cpp = SimpleNamespace(
        Init=lambda *args: cpp_init_calls.append(args),
        get_skeleton_state_dict=lambda: {"model.norm.weight": 1},
    )
    server_type = _isolated_class(
        GPT_OSS_PARAMETER_SERVER,
        "GptOss_Parameter_Server",
        ("Init",),
        {
            "logging": SimpleNamespace(
                info=lambda *args, **kwargs: None,
                debug=lambda *args, **kwargs: None,
                warning=lambda *args, **kwargs: None,
                error=lambda *args, **kwargs: None,
            ),
            "os": os,
            "torch": SimpleNamespace(
                cuda=SimpleNamespace(mem_get_info=lambda: (1 << 40, 1 << 40))
            ),
            "uuid": uuid,
            "Parameter_Server": lambda *args: fake_cpp,
            "native_log_level": lambda: 0,
            "select_weight_files": lambda ckpt_dir, hf_config: (["non_layer.json"], []),
            "weight_reservation_bytes": lambda byte_size, ckpt_dir, files: byte_size,
            # The load-plan checks Init runs before the C++ loader.
            "check_converted_ckpt_format": check_converted_ckpt_format,
            "plan_converted_ckpt_load": plan_converted_ckpt_load,
        },
    )
    server = server_type()
    server.shm_name = None
    server.tensor_meta_shm_name = None
    server.enable_hugetlbfs = False
    server.enable_thp = False
    server.converted_ckpt_dir = converted_ckpt_dir
    server.num_layers = 36
    server.num_layers_full = 36
    server.hf_config = SimpleNamespace()
    server.state_dict_name_map = {}
    server._parse_state_dict = lambda: None
    server._convert_checkpoint = convert_hook
    return server


def test_gpt_oss_init_generates_its_own_model_labels(tmp_path):
    """Nothing reserves a name any more: both regions are anonymous memfds."""
    (tmp_path / "non_layer.json").write_text(
        json.dumps(
            {
                "file_name": "non_layer.bin",
                "state_dict": {
                    "model.norm.weight": {
                        "dtype": "bfloat16",
                        "shape": [8],
                        "offset": 0,
                        "byte_size": 16,
                    }
                },
                "total_byte_size": 16,
            }
        )
    )
    converted_with = []
    cpp_init_calls = []
    server = _gpt_oss_parameter_server(
        lambda: converted_with.append(
            (server.shm_name, server.tensor_meta_shm_name)
        ),
        cpp_init_calls,
        converted_ckpt_dir=str(tmp_path),
    )

    shm_name, tensor_meta_shm_name = server.Init()

    assert shm_name.startswith("/shm_")
    assert tensor_meta_shm_name.startswith("/shm_")
    assert shm_name != tensor_meta_shm_name
    # The labels are fixed before the long checkpoint conversion.
    assert converted_with == [(shm_name, tensor_meta_shm_name)]
    assert cpp_init_calls[0][:2] == (shm_name, tensor_meta_shm_name)


def test_gpt_oss_parameter_server_has_no_name_reservation_api():
    source = GPT_OSS_PARAMETER_SERVER.read_text()

    assert "reserve_shm_names" not in source
    assert "shm_creation_attempted" not in source


def _local_load_manager(runtime_dir, model, tmp_path):
    manager_type = _worker_manager_method(
        "_load_model_locally",
        {
            "logger": SimpleNamespace(
                info=lambda *args, **kwargs: None,
                warning=lambda *args, **kwargs: None,
                error=lambda *args, **kwargs: None,
            ),
            "os": os,
            "Path": Path,
            "tempfile": tempfile,
            "torch": SimpleNamespace(save=lambda obj, path: None),
        },
    )
    manager = manager_type()
    manager.parameter_server_instance = None
    manager.model_info = {}
    manager._store_skeleton_state_dict = lambda skeleton_state_dict: None
    manager.args = SimpleNamespace(
        model=model,
        cache_dir=tmp_path / "cache",
        enable_hugetlbfs=False,
        fast_init=False,
        runtime_identity=SimpleNamespace(runtime_dir=runtime_dir),
    )
    return manager


def _stop_partial_local_manager(manager):
    # No model region is named in any mode, so the release path only has to
    # drop the C++ owner; there is nothing left whose absence it could prove.
    stop_type = _worker_manager_method(
        "stop",
        {
            "gc": gc,
            "Path": Path,
            "release_run_lock": lambda file_obj: None,
            "logger": SimpleNamespace(
                info=lambda *args, **kwargs: None,
                error=lambda *args, **kwargs: None,
            ),
        },
    )
    manager._stopping = False
    manager.started = False
    manager._runtime_dir_created = True
    manager._runtime_namespace_owned = False
    manager._runtime_locks = None
    manager._lane_lease = None
    manager._run_lock = None
    manager.worker_process = None
    manager.distributed_weight_daemon = None
    manager.skeleton_state_dict_file = None
    manager._monitor_stop_event = SimpleNamespace(set=lambda: None)
    manager._monitor_thread = None
    manager._close_skeleton_memfd = lambda: None
    manager._stop_startup_phase_watchdog = lambda: None
    manager._publish_restart_stopping = lambda: None
    manager._restart_coordinator = SimpleNamespace(close=lambda: None)
    manager._release_staged_weight_store = lambda: None
    return stop_type.stop(manager)


def test_local_gpt_oss_load_needs_no_name_reservation(tmp_path, monkeypatch):
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir()

    class FakeGptOssParameterServer:
        def __init__(self, *args, **kwargs):
            self.parameter_server = SimpleNamespace(
                byte_size=lambda: 1234,
                get_skeleton_state_dict=lambda: {"model.norm.weight": 1},
            )

        def Init(self):
            return "/shm_weights", "/shm_meta"

    module = ModuleType(GPT_OSS_PS_MODULE)
    module.GptOss_Parameter_Server = FakeGptOssParameterServer
    monkeypatch.setitem(sys.modules, GPT_OSS_PS_MODULE, module)

    manager = _local_load_manager(runtime_dir, "openai/gpt-oss-120b", tmp_path)
    manager._load_model_locally(tmp_path / "hf", tmp_path / "converted")

    assert manager.model_info["shm_name"] == "/shm_weights"
    assert manager.parameter_server_instance is not None
    # The labels name nothing on disk, so the run writes no provenance record.
    assert list(runtime_dir.iterdir()) == []


def test_local_gpt_oss_init_failure_closes_an_empty_run(tmp_path, monkeypatch):
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir()

    class FakeGptOssParameterServer:
        def __init__(self, *args, **kwargs):
            pass

        def Init(self):
            raise ValueError("checkpoint absent")

    module = ModuleType(GPT_OSS_PS_MODULE)
    module.GptOss_Parameter_Server = FakeGptOssParameterServer
    monkeypatch.setitem(sys.modules, GPT_OSS_PS_MODULE, module)
    manager = _local_load_manager(runtime_dir, "openai/gpt-oss-120b", tmp_path)

    with pytest.raises(ValueError, match="checkpoint absent"):
        manager._load_model_locally(tmp_path / "hf", tmp_path / "converted")

    assert manager.parameter_server_instance is None
    _stop_partial_local_manager(manager)
    assert not runtime_dir.exists()


def test_local_gpt_oss_post_init_failure_still_releases_the_owner(
    tmp_path, monkeypatch
):
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir()
    released = []

    class FakeGptOssParameterServer:
        def __init__(self, *args, **kwargs):
            self.parameter_server = SimpleNamespace(byte_size=self._fail_size)

        def __del__(self):
            released.append(True)

        def _fail_size(self):
            raise RuntimeError("size failed")

        def Init(self):
            return "/shm_weights", "/shm_meta"

    module = ModuleType(GPT_OSS_PS_MODULE)
    module.GptOss_Parameter_Server = FakeGptOssParameterServer
    monkeypatch.setitem(sys.modules, GPT_OSS_PS_MODULE, module)
    manager = _local_load_manager(runtime_dir, "openai/gpt-oss-120b", tmp_path)

    with pytest.raises(RuntimeError, match="size failed"):
        manager._load_model_locally(tmp_path / "hf", tmp_path / "converted")

    # Init already created the regions, so the owner must be reachable for the
    # rollback that follows.
    assert manager.parameter_server_instance is not None
    _stop_partial_local_manager(manager)
    assert released == [True]
    assert not runtime_dir.exists()


def test_local_other_model_writes_no_shm_provenance(tmp_path, monkeypatch):
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir()

    class FakeMixtralParameterServer:
        def __init__(self, *args, **kwargs):
            self.parameter_server = SimpleNamespace(
                byte_size=lambda: 1234,
                get_skeleton_state_dict=lambda: {"model.norm.weight": 1},
            )

        def Init(self):
            return "/shm_mixtral_weights", "/shm_mixtral_meta"

    module = ModuleType(MIXTRAL_PS_MODULE)
    module.Mixtral_Parameter_Server = FakeMixtralParameterServer
    monkeypatch.setitem(sys.modules, MIXTRAL_PS_MODULE, module)

    manager = _local_load_manager(
        runtime_dir, "mistralai/Mixtral-8x7B-Instruct-v0.1", tmp_path
    )

    manager._load_model_locally(tmp_path / "hf", tmp_path / "converted")

    assert manager.model_info["shm_name"] == "/shm_mixtral_weights"
    assert manager.model_info["tensor_meta_shm_name"] == "/shm_mixtral_meta"
    assert list(runtime_dir.iterdir()) == []


def test_local_world_size_requires_exact_division_and_visibility():
    resolve = _top_level_function(WORKER_MANAGER, "_resolve_local_world_size")

    assert resolve(8, 1, 8) == 8
    assert resolve(8, 2, 8) == 4
    assert resolve(8, 4, 2, require_exact_visibility=True) == 2
    assert resolve(8, 8, 1, require_exact_visibility=True) == 1

    with pytest.raises(ValueError, match="divisible"):
        resolve(7, 2, 8)
    with pytest.raises(ValueError, match="only 1 GPUs are visible"):
        resolve(4, 1, 1)
    with pytest.raises(ValueError, match="exactly 2 visible GPUs"):
        resolve(4, 2, 8, require_exact_visibility=True)


def _host_kv_memfd_getters():
    namespace = {"os": SimpleNamespace(getpid=lambda: 4242)}
    return tuple(
        _worker_manager_method(name, namespace)
        for name in ("_get_kv_memfd_pid", "_get_kv_memfd_fd", "_get_kv_aux_memfd_fd")
    )


@pytest.mark.parametrize("fast_init", [False, True])
def test_host_kv_memfd_identity_is_published_in_every_mode(fast_init):
    """Workers attach through /proc, so the creator identity is never optional."""
    pid_type, fd_type, aux_type = _host_kv_memfd_getters()
    manager = pid_type()
    manager.args = SimpleNamespace(fast_init=fast_init)
    manager.host_kv_manager = SimpleNamespace(memfd_fd=lambda: 17)
    manager.host_kv_aux_manager = SimpleNamespace(memfd_fd=lambda: 18)

    assert pid_type._get_kv_memfd_pid(manager) == 4242
    assert fd_type._get_kv_memfd_fd(manager) == 17
    assert aux_type._get_kv_aux_memfd_fd(manager) == 18


def test_host_kv_memfd_identity_is_absent_without_a_local_region():
    pid_type, fd_type, aux_type = _host_kv_memfd_getters()
    manager = pid_type()
    manager.args = SimpleNamespace(fast_init=True)

    assert pid_type._get_kv_memfd_pid(manager) == -1
    assert fd_type._get_kv_memfd_fd(manager) == -1
    assert aux_type._get_kv_aux_memfd_fd(manager) == -1


def test_pynccl_search_never_leaves_assigned_range():
    calls = []

    def _find_available_port(host, start_port, max_attempts):
        calls.append((host, start_port, max_attempts))
        return start_port

    from tests.test_rank_sync_engine_source import load_rank_sync

    namespace = load_rank_sync({})
    namespace["_find_available_port"] = _find_available_port
    engine = namespace["RankSyncEngine"](pynccl_port_base=21000, pynccl_port_span=4)

    assert engine.find_available_pynccl_port(host="127.0.0.1", start_port=20900) == 21000
    assert calls[-1] == ("127.0.0.1", 21000, 4)
    assert engine.find_available_pynccl_port(host="127.0.0.1", start_port=21003) == 21003
    assert calls[-1] == ("127.0.0.1", 21003, 1)

    with pytest.raises(RuntimeError, match="range exhausted"):
        engine.find_available_pynccl_port(host="127.0.0.1", start_port=21004)


def test_worker_rank_math_uses_configured_local_world_size():
    main_loop = (
        ROOT / "batchgen" / "server_worker_main_loop.py"
    ).read_text()
    worker_source = WORKER.read_text()

    assert "args.local_world_size * args.nnode_rank" in main_loop
    assert "NUM_GPUS_PER_NODE" not in worker_source


def test_worker_runtime_shutdown_orders_engine_before_weights_storage():
    shutdown = _top_level_function(
        ROOT / "batchgen" / "server_worker_main_loop.py",
        "_shutdown_worker_runtime",
        {"gc": gc, "logging": logging, "time": time},
    )
    events = []

    class Engine:
        def terminate(self):
            events.append("engine_terminate")

    class Worker:
        rank = 0
        core_engine = Engine()
        initializer = object()
        weights_storage = object()
        model = object()
        parallel_manager = object()
        _runtime_shutdown_complete = False

        def __setattr__(self, name, value):
            if name in {"initializer", "core_engine", "weights_storage"}:
                if value is None:
                    events.append(f"{name}_none")
            object.__setattr__(self, name, value)

    worker = Worker()
    shutdown(worker)

    assert events.index("engine_terminate") < events.index("core_engine_none")
    assert events.index("core_engine_none") < events.index("weights_storage_none")
    assert worker.weights_storage is None
    shutdown(worker)
    assert events.count("engine_terminate") == 1


def test_http_shutdown_has_no_host_global_cleanup_fallback():
    http_source = HTTP_SERVER.read_text()
    manager_source = WORKER_MANAGER.read_text()

    assert "shm_prefix=None" not in http_source
    assert "clean_hugepages=True" not in http_source
    assert "if self._runtime_namespace_owned:" in manager_source
    assert "cleanup_shm_files(self.args.runtime_identity.shm_prefix)" in manager_source
    assert "self.args.runtime_identity.shm_prefix" in manager_source
    assert "cleanup_resources" not in manager_source
    assert "clean_hugepages" not in manager_source
    assert http_source.index("worker._acquire_runtime_admission()") < (
        http_source.rindex("StorageManager(server_args.storage_path)")
    )


def test_runtime_namespace_preflight_does_not_claim_longer_instance_id(tmp_path):
    run_id = "a" * 32
    prefix = f"batchgen_lane_{run_id}"
    shm_dir = tmp_path / "shm"
    shm_dir.mkdir()
    neighbor = shm_dir / f"{prefix}_b_{'b' * 32}_host_kv"
    neighbor.touch()
    runtime_dir = tmp_path / "runtime"
    locked = []
    manager_type = _worker_manager_method(
        "_prepare_runtime_dir",
        {
            "Path": lambda value: shm_dir if value == "/dev/shm" else Path(value),
            "hold_run_lock": lambda directory, *, create: locked.append(
                (directory, create)
            ),
        },
    )
    manager = manager_type()
    manager.args = SimpleNamespace(
        runtime_identity=SimpleNamespace(
            shm_prefix=f"{prefix}.", runtime_dir=runtime_dir
        )
    )
    manager._runtime_dir_created = False
    manager._runtime_namespace_owned = False
    manager._run_lock = None

    manager._prepare_runtime_dir()

    assert manager._runtime_namespace_owned
    assert neighbor.exists()
    # The run lock is created in the new runtime dir, by the server alone.
    assert locked == [(runtime_dir, True)]


def test_worker_stop_does_not_clean_longer_instance_id(tmp_path):
    run_id = "a" * 32
    prefix = f"batchgen_lane_{run_id}"
    own = tmp_path / f"{prefix}.host_kv"
    neighbor = tmp_path / f"{prefix}_b_{'b' * 32}.host_kv"
    own.touch()
    neighbor.touch()

    def cleanup_shm_files(shm_prefix):
        for entry in tmp_path.iterdir():
            if entry.name.startswith(shm_prefix):
                entry.unlink()

    fake_logger = SimpleNamespace(
        info=lambda *args, **kwargs: None,
        error=lambda *args, **kwargs: None,
    )
    manager_type = _worker_manager_method(
        "stop",
        {
            "cleanup_shm_files": cleanup_shm_files,
            "release_run_lock": lambda file_obj: None,
            "logger": fake_logger,
        },
    )
    manager = manager_type()
    manager.args = SimpleNamespace(
        runtime_identity=SimpleNamespace(
            shm_prefix=f"{prefix}.", runtime_dir=tmp_path / "unused"
        )
    )
    manager._stopping = False
    manager.started = True
    manager._runtime_dir_created = False
    manager._runtime_namespace_owned = True
    manager._runtime_locks = None
    manager._lane_lease = None
    manager._run_lock = None
    manager.worker_process = None
    manager.distributed_weight_daemon = None
    manager.parameter_server_instance = None
    manager.model_info = {}
    manager.skeleton_state_dict_file = None
    manager._monitor_stop_event = SimpleNamespace(set=lambda: None)
    manager._monitor_thread = None
    manager._close_skeleton_memfd = lambda: None
    manager._stop_startup_phase_watchdog = lambda: None
    manager._publish_restart_stopping = lambda: None
    manager._restart_coordinator = SimpleNamespace(close=lambda: None)
    manager._release_staged_weight_store = lambda: None

    manager.stop()

    assert not own.exists()
    assert neighbor.exists()


@pytest.mark.parametrize("local_owner", [False, True])
def test_worker_stop_releases_only_locally_owned_model_shm(tmp_path, local_owner):
    """Dropping the C++ owner is the whole release; nothing is unlinked here."""
    released = []

    class Owner:
        def __del__(self):
            released.append(True)

    fake_logger = SimpleNamespace(
        info=lambda *args, **kwargs: None,
        error=lambda *args, **kwargs: None,
    )
    manager_type = _worker_manager_method(
        "stop",
        {
            "gc": gc,
            "Path": Path,
            "release_run_lock": lambda file_obj: None,
            "logger": fake_logger,
        },
    )
    manager = manager_type()
    manager.args = SimpleNamespace(
        runtime_identity=SimpleNamespace(runtime_dir=tmp_path / "unused"),
        enable_hugetlbfs=False,
    )
    manager._stopping = False
    manager.started = True
    manager._runtime_dir_created = False
    manager._runtime_namespace_owned = False
    manager._runtime_locks = None
    manager._lane_lease = None
    manager._run_lock = None
    manager.worker_process = None
    manager.distributed_weight_daemon = None
    manager.parameter_server_instance = Owner() if local_owner else None
    manager.model_info = {
        "shm_name": "/shm_weight",
        "tensor_meta_shm_name": "/shm_metadata",
    }
    manager.skeleton_state_dict_file = None
    manager._monitor_stop_event = SimpleNamespace(set=lambda: None)
    manager._monitor_thread = None
    manager._close_skeleton_memfd = lambda: None
    manager._stop_startup_phase_watchdog = lambda: None
    manager._publish_restart_stopping = lambda: None
    manager._restart_coordinator = SimpleNamespace(close=lambda: None)
    manager._release_staged_weight_store = lambda: None

    manager.stop()

    # A borrowed region (remote parameter server, distributed store) is never
    # released here; only the label is dropped.
    assert released == ([True] if local_owner else [])
    assert "shm_name" not in manager.model_info
    assert "tensor_meta_shm_name" not in manager.model_info


def test_worker_start_rolls_back_partial_startup_before_reraising():
    events = []
    manager_type = _worker_manager_method(
        "start",
        {"logger": type("Logger", (), {"exception": lambda *args: None})()},
    )
    manager = manager_type()
    manager.started = False
    manager.generation = 1
    manager._worker_exit_state = SimpleNamespace(is_failed=lambda: False)
    manager._restart_coordinator = SimpleNamespace(
        close=lambda: None, publish_down=lambda *a, **k: None
    )

    def fail_start():
        events.append("start")
        raise RuntimeError("startup failed")

    manager._start_impl = fail_start
    manager.stop = lambda: events.append("stop")

    with pytest.raises(RuntimeError, match="startup failed"):
        manager.start()
    assert events == ["start", "stop"]


def test_worker_stop_preserves_artifacts_and_locks_for_live_owned_pid(
    tmp_path,
):
    events = []
    fake_logger = SimpleNamespace(
        info=lambda *args, **kwargs: None,
        warning=lambda *args, **kwargs: None,
        error=lambda *args, **kwargs: None,
    )
    manager_type = _worker_manager_method(
        "stop",
        {
            "cleanup_shm_files": lambda prefix: events.append("cleanup"),
            "logger": fake_logger,
        },
    )
    manager = manager_type()
    manager._stopping = False
    manager.started = True
    manager._runtime_dir_created = True
    manager._runtime_namespace_owned = True
    manager._runtime_locks = SimpleNamespace(
        close=lambda: events.append("runtime-lock-close")
    )
    manager._lane_lease = SimpleNamespace(
        close=lambda: events.append("lane-lease-close")
    )
    manager._run_lock = SimpleNamespace(
        close=lambda: events.append("run-lock-close")
    )
    manager.worker_process = SimpleNamespace(processes=[SimpleNamespace(pid=123)])
    manager.distributed_weight_daemon = None
    manager.model_info = {}
    manager.skeleton_state_dict_file = None
    manager._monitor_stop_event = SimpleNamespace(set=lambda: None)
    manager._monitor_thread = None
    manager._stop_workers = lambda: (_ for _ in ()).throw(
        RuntimeError("worker teardown left live owned PIDs")
    )
    manager.request_queue = SimpleNamespace(put=lambda value: None)
    manager._join_lock = nullcontext()
    manager._close_skeleton_memfd = lambda: None
    manager._stop_startup_phase_watchdog = lambda: None
    manager._publish_restart_stopping = lambda: None
    manager._restart_coordinator = SimpleNamespace(close=lambda: None)
    manager._release_staged_weight_store = lambda: None
    manager.args = SimpleNamespace(
        runtime_identity=SimpleNamespace(
            shm_prefix="batchgen_lane-0_run.",
            runtime_dir=tmp_path / "runtime",
        )
    )

    with pytest.raises(RuntimeError, match="live owned PIDs"):
        manager.stop()

    assert "cleanup" not in events
    assert "runtime-lock-close" not in events
    assert "lane-lease-close" not in events
    # A surviving worker still holds the run lock; releasing this process's share
    # would let the next run of this instance reclaim a live run's resources.
    assert "run-lock-close" not in events
    assert manager._runtime_dir_created
    assert manager._runtime_namespace_owned
    assert manager._runtime_locks is not None
    assert manager._lane_lease is not None
    assert manager._run_lock is not None


@pytest.mark.parametrize("exits_after_term", [True, False])
def test_worker_stop_signals_only_original_child_handles(exits_after_term):
    events = []

    class Child:
        pid = 123
        exitcode = None

        def join(self, timeout):
            events.append(("join", timeout))
            if exits_after_term and ("signal", 9, 15) in events:
                self.exitcode = 0

    child = Child()
    fake_os = SimpleNamespace(
        pidfd_open=lambda pid: events.append(("open", pid)) or 9,
        close=lambda fd: events.append(("close", fd)),
    )
    fake_signal = SimpleNamespace(
        SIGTERM=15,
        SIGKILL=9,
        pidfd_send_signal=lambda fd, sig: events.append(("signal", fd, sig)),
    )
    fake_logger = SimpleNamespace(warning=lambda *args, **kwargs: None)
    manager_type = _worker_manager_method(
        "_stop_workers",
        {
            "logger": fake_logger,
            "os": fake_os,
            "signal": fake_signal,
            "time": __import__("time"),
        },
    )
    manager = manager_type()
    manager.args = _FAKE_RUN_ARGS
    manager.worker_process = SimpleNamespace(processes=[child])
    manager._join_lock = nullcontext()
    manager._cohort_shutdown_flag = None
    manager._cohort_past_rendezvous = lambda: True
    manager.request_queue = SimpleNamespace(put=lambda value: events.append("poison"))

    if exits_after_term:
        manager._stop_workers()
        assert ("signal", 9, 9) not in events
    else:
        with pytest.raises(RuntimeError, match="live owned PIDs"):
            manager._stop_workers()
        assert ("signal", 9, 9) in events
    assert events[0] == ("open", 123)
    assert events.index("poison") < events.index(("signal", 9, 15))
    assert events[-1] == ("close", 9)


@pytest.mark.parametrize("exits_after_term", [True, False])
def test_worker_stop_without_pidfd_support_still_sends_sentinel_then_signals(
    exits_after_term,
):
    """Python builds without os.pidfd_open (conda) must not skip the sentinel."""
    events = []

    class Child:
        pid = 123
        exitcode = None

        def join(self, timeout):
            events.append(("join", timeout))
            if exits_after_term and "terminate" in events:
                self.exitcode = 0

        def terminate(self):
            events.append("terminate")

        def kill(self):
            events.append("kill")

    child = Child()
    fake_os = SimpleNamespace(close=lambda fd: events.append(("close", fd)))
    fake_signal = SimpleNamespace(SIGTERM=15, SIGKILL=9)
    manager_type = _worker_manager_method(
        "_stop_workers",
        {
            "logger": SimpleNamespace(warning=lambda *args, **kwargs: None),
            "os": fake_os,
            "signal": fake_signal,
            "time": __import__("time"),
        },
    )
    manager = manager_type()
    manager.args = _FAKE_RUN_ARGS
    manager.worker_process = SimpleNamespace(processes=[child])
    manager._join_lock = nullcontext()
    manager._cohort_shutdown_flag = None
    manager._cohort_past_rendezvous = lambda: True
    manager.request_queue = SimpleNamespace(put=lambda value: events.append("poison"))

    if exits_after_term:
        manager._stop_workers()
        assert "kill" not in events
    else:
        with pytest.raises(RuntimeError, match="live owned PIDs"):
            manager._stop_workers()
        assert events.index("terminate") < events.index("kill")
    assert events.index("poison") < events.index("terminate")
    assert not any(isinstance(e, tuple) and e[0] == "close" for e in events)


def test_worker_stop_allows_idle_child_to_exit_from_sentinel():
    events = []

    class Child:
        pid = 123
        exitcode = None

        def join(self, timeout):
            events.append(("join", timeout))
            if "poison" in events:
                self.exitcode = 0

    child = Child()
    fake_os = SimpleNamespace(
        pidfd_open=lambda pid: events.append(("open", pid)) or 9,
        close=lambda fd: events.append(("close", fd)),
    )
    fake_signal = SimpleNamespace(
        SIGTERM=15,
        SIGKILL=9,
        pidfd_send_signal=lambda fd, sig: events.append(("signal", fd, sig)),
    )
    manager_type = _worker_manager_method(
        "_stop_workers",
        {
            "logger": SimpleNamespace(warning=lambda *args, **kwargs: None),
            "os": fake_os,
            "signal": fake_signal,
            "time": __import__("time"),
        },
    )
    manager = manager_type()
    manager.args = _FAKE_RUN_ARGS
    manager.worker_process = SimpleNamespace(processes=[child])
    manager._join_lock = nullcontext()
    manager._cohort_shutdown_flag = None
    manager._cohort_past_rendezvous = lambda: True
    manager.request_queue = SimpleNamespace(put=lambda value: events.append("poison"))

    manager._stop_workers()

    assert events[0] == ("open", 123)
    assert "poison" in events
    assert not any(event == ("signal", 9, 15) for event in events)
    assert not any(event == ("signal", 9, 9) for event in events)
    assert events[-1] == ("close", 9)


def _stop_workers_warnings(*, exits_on_sentinel: bool, leftovers=()):
    """Drive _stop_workers with fake children and capture its warnings."""
    events = []
    warnings = []

    def record(message, *args, **kwargs):
        warnings.append(message % args if args else message)

    class Child:
        pid = 123
        exitcode = None

        def join(self, timeout):
            if exits_on_sentinel or "terminate" in events:
                self.exitcode = 0

        def terminate(self):
            events.append("terminate")

        def kill(self):
            events.append("kill")

    manager_type = _worker_manager_method(
        "_stop_workers",
        {
            "logger": SimpleNamespace(warning=record),
            "os": SimpleNamespace(close=lambda fd: None),
            "signal": SimpleNamespace(SIGTERM=15, SIGKILL=9),
            "list_run_named_objects": (
                lambda shm_prefix, runtime_dir: list(leftovers)
            ),
        },
    )
    manager = manager_type()
    manager.args = _FAKE_RUN_ARGS
    manager.worker_process = SimpleNamespace(processes=[Child()])
    manager._join_lock = nullcontext()
    manager._cohort_shutdown_flag = None
    manager._cohort_past_rendezvous = lambda: True
    manager.request_queue = SimpleNamespace(put=lambda value: None)

    manager._stop_workers()
    return warnings


def test_stop_workers_names_what_an_abnormal_exit_leaves_behind():
    leftover_shm = f"/dev/shm/{_RUN_PREFIX}.host_kv"
    leftover_dir = str(_FAKE_RUN_ARGS.runtime_identity.runtime_dir)
    warnings = _stop_workers_warnings(
        exits_on_sentinel=False, leftovers=(leftover_shm, leftover_dir)
    )

    abnormal = [w for w in warnings if _ABNORMAL_EXIT_WARNING in w]
    assert len(abnormal) == 1
    assert leftover_shm in abnormal[0]
    # stop() removes the runtime dir after this warning, so it is not a leftover.
    assert leftover_dir not in abnormal[0]


def test_stop_workers_abnormal_exit_warning_states_when_nothing_remains():
    warnings = _stop_workers_warnings(exits_on_sentinel=False)

    abnormal = [w for w in warnings if _ABNORMAL_EXIT_WARNING in w]
    assert len(abnormal) == 1
    assert "Nothing named remains for this run" in abnormal[0]
    assert "anonymous memfds" in abnormal[0]


def test_stop_workers_ordered_exit_logs_no_abnormal_exit_warning():
    warnings = _stop_workers_warnings(exits_on_sentinel=True)

    assert not [w for w in warnings if _ABNORMAL_EXIT_WARNING in w]


@pytest.mark.skipif(
    not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"),
    reason="Linux PIDFD support required",
)
def test_worker_stop_real_child_pidfd():
    child_process = subprocess.Popen(["sleep", "30"])

    class Child:
        pid = child_process.pid

        @property
        def exitcode(self):
            return child_process.poll()

        def join(self, timeout):
            try:
                child_process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                pass

    manager_type = _worker_manager_method(
        "_stop_workers",
        {
            "logger": SimpleNamespace(warning=lambda *args, **kwargs: None),
            "os": os,
            "signal": signal,
            "time": time,
        },
    )
    manager = manager_type()
    manager.args = _FAKE_RUN_ARGS
    manager.worker_process = SimpleNamespace(processes=[Child()])
    manager._join_lock = nullcontext()
    manager._cohort_shutdown_flag = None
    manager._cohort_past_rendezvous = lambda: True
    manager.request_queue = SimpleNamespace(put=lambda value: None)
    try:
        manager._stop_workers()
        assert child_process.poll() is not None
    finally:
        if child_process.poll() is None:
            child_process.kill()
        child_process.wait()


def test_worker_monitor_does_not_invoke_context_auto_kill():
    events = []

    class StopEvent:
        stopped = False

        def is_set(self):
            return self.stopped

        def wait(self, timeout):
            self.stopped = True

    manager_type = _worker_manager_method("_monitor_worker_processes")
    manager = manager_type()
    manager._monitor_stop_event = StopEvent()
    manager.worker_process = SimpleNamespace(
        processes=[SimpleNamespace(join=lambda timeout: events.append("child-join"))],
        join=lambda timeout: events.append("context-join"),
    )
    manager._join_lock = nullcontext()
    manager._monitor_interval_s = 1
    manager._collect_worker_exit_reason = lambda: None
    manager._distributed_weight_failure_reason = lambda: None

    manager._monitor_worker_processes()

    assert events == ["child-join"]


def test_worker_exit_reason_preserves_python_traceback(tmp_path):
    error_file = tmp_path / "worker-error.pickle"
    error_file.write_bytes(pickle.dumps("Traceback: worker ValueError"))
    manager_type = _worker_manager_method(
        "_collect_worker_exit_reason",
        {"Optional": Optional, "os": os, "pickle": pickle},
    )
    manager = manager_type()
    manager._attribute_host_oom = lambda pids: None
    manager.worker_process = SimpleNamespace(
        processes=[SimpleNamespace(pid=123, exitcode=1)],
        error_files=[str(error_file)],
    )

    reason = manager._collect_worker_exit_reason()

    assert "idx=0 pid=123 exitcode=1" in reason
    assert "Traceback: worker ValueError" in reason
