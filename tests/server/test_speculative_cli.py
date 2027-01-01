"""CPU launch-contract tests from the HTTP parser through worker startup.

Native imports and process spawning are replaced at their boundaries; the
parser, worker argument constructor and worker initializer are the real code.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from batchgen.worker.engine import composition_root
from tests.test_server_args import server_args_module
from tests.integration.test_live_serving_worker_spec_wiring import checkpoint, startup

ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    "eagle3": "openai/gpt-oss-120b",
    "dflash": "openai/gpt-oss-120b",
    "mtp": "zai-org/GLM-5.3",
    "dfly": "HY4-A49B",
    "dspark": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
}


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(server_args_module, "_ensure_local_port_free", lambda *a: None)
    def forbidden(*args, **kwargs):
        pytest.fail("CLI tests must not initialize CUDA or spawn workers")
    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    monkeypatch.setattr(torch.cuda, "init", forbidden)


def launch_args(tmp_path, name=None):
    args = ["--model", MODELS.get(name, "openai/gpt-oss-120b"),
            "--host-kv-cache-size", "1", "--storage-path", str(tmp_path / "storage"),
            "--world-size", "1", "--decode-page-crossing-reserve", "1"]
    if name is not None:
        args += ["--speculative-algorithm", name, "--speculative-num-tokens",
                 "15" if name == "dflash" else "1"]
    if name in ("eagle3", "dflash"):
        args += ["--speculative-draft-model", checkpoint(tmp_path, name)]
    return args


def capture_worker_args(server_args):
    """Execute the spawn method until its real argument dataclass is built."""
    worker_source = ROOT / "batchgen/worker/engine/batchgen_worker.py"
    tree = ast.parse(worker_source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BatchGenWorkerArgs")
    namespace = {"dataclass": dataclass, "__name__": __name__}
    module = ast.Module([ast.ImportFrom("__future__", [ast.alias("annotations")], 0), cls], [])
    exec(compile(ast.fix_missing_locations(module), str(worker_source), "exec"), namespace)
    args_class = namespace["BatchGenWorkerArgs"]

    class Captured(Exception):
        def __init__(self, args):
            self.args_value = args

    def capture(**kwargs):
        raise Captured(args_class(**kwargs))

    source = ROOT / "batchgen/server/worker_manager.py"
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "WorkerManager")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_spawn_workers")
    namespace = dict(torch=NS(cuda=NS(device_count=lambda: 1)), logger=logging.getLogger(__name__),
                     detect_gpu_arch=lambda: "test", os=os, BatchGenWorkerArgs=capture,
                     eventlog_process=NS(current_run=lambda: NS(run_id="test", run_started_at=0)))
    exec(compile(ast.Module([method], []), str(source), "exec"), namespace)
    manager = Mock(args=server_args, args_dict={}, _local_world_size=1,
                   model_info=dict(shm_name="test", tensor_meta_shm_name="test", parameter_server_size=1),
                   skeleton_state_dict_file=None, _spawning_epoch=0)
    manager._get_kda_record_map_memfd_fd.return_value = -1
    with pytest.raises(Captured) as result:
        namespace["_spawn_workers"](manager)
    return result.value.args_value


def test_every_registered_algorithm_is_covered():
    assert set(MODELS) == set(composition_root.list_spec_algorithms())
    parser = server_args_module._build_parser()
    action = next(a for a in parser._actions if a.dest == "speculative_algorithm")
    assert set(action.choices) == set(MODELS)


@pytest.mark.parametrize("name", [None, *MODELS])
def test_cli_to_worker_and_serving_settings(tmp_path, monkeypatch, name):
    server_args = server_args_module.prepare_server_args(launch_args(tmp_path, name))
    worker_args = capture_worker_args(server_args)
    for field in ("speculative_algorithm", "speculative_draft_model", "speculative_num_tokens",
                  "decode_page_crossing_reserve", "speculative_kda_checkpoint_budget_bytes"):
        assert getattr(worker_args, field) == getattr(server_args, field)
    # Per-rank placeholders are normally filled by server_worker_main.
    worker_args.local_rank = worker_args.global_rank = worker_args.device = 0
    worker = startup(monkeypatch, worker_args=worker_args)
    assert worker.crossing_reserve_pages == 1
    assert worker.max_step_tokens == (1 if name is None else worker_args.speculative_num_tokens + 1)
    settings = worker._spec_settings
    if name is None:
        assert settings is None
        assert worker.spec_tap_store.capture_layer_indices == ()
    else:
        assert settings.model_name == worker_args.model_name
        assert settings.algorithm == name
        assert settings.draft_path == worker_args.speculative_draft_model
        assert settings.num_tokens == worker_args.speculative_num_tokens
        if name == "dfly":
            assert worker.spec_tap_store is None and not settings.capture_layer_indices
        else:
            assert worker.spec_tap_store.capture_layer_indices == settings.capture_layer_indices
        assert (settings.config is None) == (name in ("mtp", "dfly"))
        assert composition_root.native_spec_manager_options(settings) == (
            {"load_mtp_layer": True} if name == "mtp" else
            {"load_dfly": True} if name == "dfly" else
            {"max_draft_k": settings.num_tokens} if name in ("eagle3", "dflash") else {})


@pytest.mark.parametrize("name", list(MODELS))
@pytest.mark.parametrize("depth", [None, "0", "-1"])
def test_cli_requires_positive_explicit_draft_depth(tmp_path, name, depth):
    args = launch_args(tmp_path, name)
    i = args.index("--speculative-num-tokens")
    del args[i:i + 2]
    if depth is not None:
        args += ["--speculative-num-tokens", depth]
    with pytest.raises(ValueError, match="speculative_num_tokens"):
        server_args_module.prepare_server_args(args)


@pytest.mark.parametrize("flag,value", [("--speculative-num-tokens", "1"),
                                        ("--speculative-draft-model", "draft")])
def test_vanilla_rejects_orphan_spec_options(tmp_path, flag, value):
    with pytest.raises(ValueError, match="require speculative_algorithm"):
        server_args_module.prepare_server_args(launch_args(tmp_path) + [flag, value])


@pytest.mark.parametrize("name", ["eagle3", "dflash"])
@pytest.mark.parametrize("failure", ["no-path", "missing-path", "no-config", "no-weights", "no-taps", "depth"])
def test_external_draft_validation_precedes_worker_start(tmp_path, name, failure):
    args = launch_args(tmp_path, name)
    if failure == "no-path":
        del args[-2:]
    elif failure == "missing-path":
        args[-1] = str(tmp_path / "absent")
    elif failure == "no-config":
        (tmp_path / "config.json").unlink()
    elif failure == "no-weights":
        (tmp_path / "model.safetensors").unlink()
    elif failure == "no-taps":
        cfg = tmp_path / "config.json"
        values = json.loads(cfg.read_text())
        del values["hidden_state_layers"]
        cfg.write_text(json.dumps(values))
    else:
        args[args.index("--speculative-num-tokens") + 1] = "100"
    with pytest.raises(ValueError):
        server_args_module.prepare_server_args(args)
    assert not (tmp_path / "storage").exists()


@pytest.mark.parametrize("name", ["mtp", "dfly"])
def test_native_heads_reject_external_checkpoint(tmp_path, name):
    with pytest.raises(ValueError, match="native speculative heads use the target checkpoint"):
        server_args_module.prepare_server_args(
            launch_args(tmp_path, name) + ["--speculative-draft-model", str(tmp_path)])


@pytest.mark.parametrize("name,model", [("mtp", "openai/gpt-oss-120b"),
                                       ("dfly", "zai-org/GLM-5.3"),
                                       ("eagle3", "moonshotai/Kimi-K3"),
                                       ("dflash", "moonshotai/Kimi-K3")])
def test_unsupported_model_algorithm_is_refused(tmp_path, name, model):
    args = launch_args(tmp_path, name)
    args[1] = model
    with pytest.raises(ValueError, match="unsupported speculative model/algorithm"):
        server_args_module.prepare_server_args(args)


def test_unknown_algorithm_is_rejected_by_cli(tmp_path):
    with pytest.raises(SystemExit):
        server_args_module.prepare_server_args(
            launch_args(tmp_path) + ["--speculative-algorithm", "unknown"])


@pytest.mark.parametrize("options", [dict(draft_path="draft", num_tokens=None),
                                     dict(draft_path=None, num_tokens=1)])
def test_direct_vanilla_settings_reject_orphan_options(options):
    with pytest.raises(ValueError, match="require speculative_algorithm"):
        composition_root.resolve_serving_spec_settings(
            model_name="gpt-oss-120b", algorithm=None, **options)


@pytest.mark.parametrize("name", ["eagle3", "dflash"])
def test_kimi_checkpoint_budget_reaches_worker_and_settings(tmp_path, monkeypatch, name):
    args = launch_args(tmp_path, name)
    args[1] = "moonshotai/Kimi-K3.1-Pro"
    args += ["--speculative-kda-checkpoint-budget-bytes", "123456"]
    server_args = server_args_module.prepare_server_args(args)
    worker_args = capture_worker_args(server_args)
    assert worker_args.speculative_kda_checkpoint_budget_bytes == 123456
    worker_args.local_rank = worker_args.global_rank = worker_args.device = 0
    worker = startup(monkeypatch, worker_args=worker_args)
    assert worker._spec_settings.kda_checkpoint_budget_bytes == 123456


@pytest.mark.parametrize("name,budget,message", [
    (None, "1", "require speculative_algorithm"),
    ("eagle3", "-1", "nonnegative integer"),
    ("eagle3", "1", "requires a KDA speculative target"),
])
def test_invalid_checkpoint_budget_fails_before_worker_start(tmp_path, name, budget, message):
    with pytest.raises(ValueError, match=message):
        server_args_module.prepare_server_args(launch_args(tmp_path, name) +
            ["--speculative-kda-checkpoint-budget-bytes", budget])


def test_cli_dfly_fp8_ds_mla_allowed_only_for_flash(tmp_path):
    flash_args = [
        "--model", "tencent/Hy4-flash-FP8",
        "--host-kv-cache-size", "1",
        "--storage-path", str(tmp_path / "flash-storage"),
        "--world-size", "1",
        "--decode-page-crossing-reserve", "1",
        "--speculative-algorithm", "dfly",
        "--speculative-num-tokens", "5",
        "--kv-dtype", "fp8_ds_mla",
    ]
    parsed = server_args_module.prepare_server_args(flash_args)
    assert parsed.kv_dtype == "fp8_ds_mla"
    assert parsed.speculative_algorithm == "dfly"
    a49b_args = launch_args(tmp_path, "dfly") + ["--kv-dtype", "fp8_ds_mla"]
    with pytest.raises(ValueError, match="kv_dtype"):
        server_args_module.prepare_server_args(a49b_args)
