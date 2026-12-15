"""CPU coverage of decode EPLB launch propagation and startup refusal."""

import ast
import logging
import math
import os
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional
from unittest.mock import Mock

import pytest
import torch

from batchgen.config.config import BasicConfig, EngineConfig
from batchgen.config.max_model_len import resolve_max_model_len
from tests.test_server_args import server_args_module

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "batchgen/worker/engine/batchgen_worker.py"
MANAGER = ROOT / "batchgen/server/worker_manager.py"


def _load_definitions(path, names, namespace, *, class_name=None):
    """Execute complete production definitions without native GPU imports."""
    nodes = ast.parse(path.read_text()).body
    if class_name:
        nodes = next(
            node for node in nodes
            if isinstance(node, ast.ClassDef) and node.name == class_name
        ).body
    selected = [
        node for node in nodes
        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
        and node.name in names
    ]
    assert len(selected) == len(names)
    scope = {"__name__": __name__, **namespace}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), scope)
    return scope


@pytest.fixture(scope="module")
def worker_types():
    return _load_definitions(
        WORKER, {"InputArguments", "BatchGenWorkerArgs"},
        {"dataclass": dataclass, "Optional": Optional, "Dict": Dict, "List": List},
    )


@pytest.fixture
def launch(tmp_path, monkeypatch):
    monkeypatch.setattr(server_args_module, "_ensure_local_port_free", lambda *a: None)
    monkeypatch.chdir(tmp_path)

    def parse(*flags):
        return server_args_module.prepare_server_args([
            "--model", "openai/gpt-oss-120b",
            "--host-kv-cache-size", "1",
            "--world-size", "1",
            "--gpu-arch", "hopper",
            "--storage-path", str(tmp_path / "storage"),
            *flags,
        ])

    return parse


def _spawn_args(launch_args, worker_types):
    """Run the real spawn method up to construction of its worker args."""
    captured = []

    class CapturedArgs(Exception):
        pass

    def capture(**kwargs):
        captured.append(worker_types["BatchGenWorkerArgs"](**kwargs))
        raise CapturedArgs

    spawn = _load_definitions(
        MANAGER, {"_spawn_workers"},
        {
            "torch": SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 1)),
            "logger": logging.getLogger(__name__),
            "eventlog_process": SimpleNamespace(current_run=lambda: SimpleNamespace(
                run_id="test", run_started_at=0,
            )),
            "BatchGenWorkerArgs": capture,
            "os": os,
        },
        class_name="WorkerManager",
    )["_spawn_workers"]
    manager = Mock(
        args=launch_args, args_dict={"host_kv_cache_size_per_rank": 1},
        _local_world_size=1, _spawning_epoch=0,
        model_info={"shm_name": "weights", "tensor_meta_shm_name": "meta",
                    "parameter_server_size": 0},
        skeleton_state_dict_file=None,
    )
    with pytest.raises(CapturedArgs):
        spawn(manager)
    return captured[0]


def _startup(args, worker_types, capability):
    """Use fake resources while executing the entire real startup method."""
    args = replace(args, local_rank=0, global_rank=0, device=0)
    engine_config = EngineConfig()
    core_engine = SimpleNamespace()
    model_config = SimpleNamespace(max_position_embeddings=4096)
    received_inputs = []
    received_configs = []

    class Initializer:
        def __init__(self, inputs):
            received_inputs.append(inputs)

        def Init(self, weights):
            return core_engine, engine_config, model_config, model_config

    class Manager:
        def __init__(self, loaded, config, *rest):
            basic = config.Basic_Config
            received_configs.append((basic.decode_eplb_mode, basic.decode_eplb_map))

    if capability is not None:
        Manager.supports_decode_eplb = Mock(return_value=capability)

    worker = Mock(
        args=args, huggingface_ckpt_name=args.model_name,
        rank=0, max_input_length=128, max_decoding_length=16,
        skeleton_state_dict={}, host_paged_kv_worker_view=None,
        _spec_settings=None,
    )
    for name, value in vars(args).items():
        setattr(worker, name, value)
    initialize = _load_definitions(
        WORKER,
        {"_initialize_core_components"},
        {
            "logging": logging, "math": math, "torch": torch,
            "config_torch_module_initializer": Mock(),
            "load_model_config": lambda name: model_config,
            "resolve_max_model_len": resolve_max_model_len,
            "load_model_tokenizer": lambda name: SimpleNamespace(eos_token_id=2),
            "reset_query_book": Mock(), "get_model_initializer": lambda name: Initializer,
            "InputArguments": worker_types["InputArguments"],
            "require_layer_truncation_applied": Mock(), "_WeightPasses": Mock(),
            "DualHostKVCoordinator": type("DualHostKVCoordinator", (), {}),
            "require_cuda_graph_flag_supported": Mock(),
            "any_cuda_graph_requested": Mock(return_value=False),
            "get_model_parallel_strategy_manager": lambda name: Manager,
            "verify_manager_phase_contract": Mock(),
            "verify_manager_model_hooks": Mock(),
        },
        class_name="BatchGenWorker",
    )["_initialize_core_components"]
    return worker, lambda: initialize(worker, 1), received_inputs, received_configs, Manager


def test_defaults(launch, worker_types):
    server = launch()
    worker_args = _spawn_args(server, worker_types)
    inputs = worker_types["InputArguments"]("model", gpu_arch="hopper")
    for config in (server, worker_args, inputs, BasicConfig()):
        assert config.decode_eplb_mode == "off"
        assert config.decode_eplb_map is None


@pytest.mark.parametrize("with_map", [False, True])
def test_fixed_reaches_initializer_and_manager(launch, tmp_path, worker_types, with_map):
    flags = ["--decode-eplb-mode", "fixed"]
    expected_map = None
    if with_map:
        path = tmp_path / "placement.json"
        path.write_text("{}")
        flags += ["--decode-eplb-map", path.name]
        expected_map = str(path)
    server = launch(*flags)
    assert server.decode_eplb_mode == "fixed"
    assert server.decode_eplb_map == (Path(expected_map) if with_map else None)
    worker_args = _spawn_args(server, worker_types)
    assert worker_args.decode_eplb_map == expected_map
    worker, initialize, inputs, configs, manager = _startup(worker_args, worker_types, True)
    initialize()
    assert (inputs[0].decode_eplb_mode, inputs[0].decode_eplb_map) == ("fixed", expected_map)
    assert configs == [("fixed", expected_map)]
    basic = worker.engine_config.Basic_Config
    assert (basic.decode_eplb_mode, basic.decode_eplb_map) == ("fixed", expected_map)
    assert "decode_eplb_mode: fixed" in str(basic)
    assert f"decode_eplb_map: {expected_map}" in str(basic)
    manager.supports_decode_eplb.assert_called_once_with()
    worker._initialize_trajectory_book.assert_called_once_with()


@pytest.mark.parametrize("mode_flags", [[], ["--decode-eplb-mode", "off"]])
def test_map_requires_fixed(launch, tmp_path, mode_flags):
    path = tmp_path / "placement.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="--decode-eplb-map.*--decode-eplb-mode fixed"):
        launch(*mode_flags, "--decode-eplb-map", str(path))


@pytest.mark.parametrize("kind", ["missing", "directory"])
def test_map_must_be_a_file(launch, tmp_path, kind):
    path = tmp_path / "placement.json"
    if kind == "directory":
        path.mkdir()
    with pytest.raises(ValueError, match="--decode-eplb-map.*file"):
        launch("--decode-eplb-mode", "fixed", "--decode-eplb-map", str(path))


def test_invalid_mode_is_refused(launch):
    with pytest.raises(SystemExit):
        launch("--decode-eplb-mode", "dynamic")
    args = launch()
    args.decode_eplb_mode = "dynamic"
    with pytest.raises(ValueError, match="--decode-eplb-mode"):
        server_args_module.validate_server_args(args)


def test_programmatic_string_path_is_normalized(tmp_path):
    path = tmp_path / "placement.json"
    args = server_args_module.ServerArgs(
        model="model", decode_eplb_mode="fixed", decode_eplb_map=str(path),
    )
    args.resolve_paths()
    assert args.decode_eplb_map == path


@pytest.mark.parametrize("capability", [None, False])
def test_unsupported_manager_refuses_before_binding(launch, worker_types, capability):
    args = _spawn_args(launch("--decode-eplb-mode", "fixed"), worker_types)
    worker, initialize, _, configs, _ = _startup(args, worker_types, capability)
    with pytest.raises(ValueError, match="--decode-eplb-mode fixed.*Manager"):
        initialize()
    assert configs == [("fixed", None)]
    worker._traj.bind_parallel_manager.assert_not_called()
    worker._resolve_server_layout.assert_not_called()
    worker._initialize_trajectory_book.assert_not_called()


@pytest.mark.parametrize("capability", [None, False, True])
def test_off_skips_capability_probe(launch, worker_types, capability):
    args = _spawn_args(launch(), worker_types)
    worker, initialize, _, configs, manager = _startup(args, worker_types, capability)
    if capability is not None:
        manager.supports_decode_eplb.side_effect = AssertionError("off must not probe")
    initialize()
    assert configs == [("off", None)]
    worker._initialize_trajectory_book.assert_called_once_with()
