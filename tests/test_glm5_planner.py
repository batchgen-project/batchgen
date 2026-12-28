import ast
import sys
import types
import importlib.util
from pathlib import Path

import pytest

_config_path = Path(__file__).resolve().parents[1] / "batchgen" / "config" / "config.py"
_config_pkg = types.ModuleType("batchgen.config")
_config_pkg.__path__ = [str(_config_path.parent)]
sys.modules.setdefault("batchgen.config", _config_pkg)
_config_spec = importlib.util.spec_from_file_location("batchgen.config.config", _config_path)
_config_module = importlib.util.module_from_spec(_config_spec)
sys.modules.setdefault("batchgen.config.config", _config_module)
assert _config_spec.loader is not None
_config_spec.loader.exec_module(_config_module)
EngineConfig = _config_module.EngineConfig

from batchgen.models.glm.glm5.planner import GLM5Planner


def test_glm5_planner_consumes_mode_without_writing_it():
    source_path = _config_path.parents[1] / "models" / "glm" / "glm5" / "planner.py"
    tree = ast.parse(source_path.read_text())
    assert not [
        node for node in ast.walk(tree)
        if isinstance(node, (ast.Attribute, ast.Name))
        and isinstance(node.ctx, ast.Store)
        and (node.attr if isinstance(node, ast.Attribute) else node.id) == "attn_mode"
    ]


def _plan(world_size: int, available_gpu_gib: float = 96 * 0.85) -> EngineConfig:
    config = EngineConfig()
    config.Basic_Config.attn_mode = 1
    config.Basic_Config.kv_dtype = "bfloat16"
    config.Basic_Config.set_max_prompt_length(8192)
    config.Basic_Config.max_decoding_length = 16
    config.Basic_Config.world_size = world_size
    planner = GLM5Planner("zai-org/GLM-5-FP8")
    planner._available_gpu_memory_gb = lambda: available_gpu_gib
    return planner.generate_config(config, "glm_moe_dsa")


def test_glm5_planner_rejects_single_node_with_h20_memory_budget():
    with pytest.raises(RuntimeError, match="requires all local MoE experts"):
        _plan(world_size=8)


def test_glm5_planner_keeps_full_persistent_single_node_h200_decode():
    config = _plan(world_size=8, available_gpu_gib=144 * 0.85)

    assert config.Basic_Config.attn_mode == 3
    assert config.EP_Config.num_local_expert_per_layer == 32
    assert config.GPU_Buffer_Config.num_decoding_module_buffer["routed_expert"] == 0
    assert config.GPU_Buffer_Config.num_prefill_module_buffer["routed_expert"] == 512
    assert config.GPU_Buffer_Config.num_prefill_module_buffer["shared_expert"] == 2
    assert config.GPU_Buffer_Config.num_prefill_module_buffer["attn"] == 2



def test_glm5_planner_memory_query_failure_raises(monkeypatch):
    """A failed device query raises instead of planning on a hardcoded
    96 GB (silent-fallback audit 2026-11-26, C7)."""
    import torch

    planner = GLM5Planner("zai-org/GLM-5-FP8")
    planner.config = types.SimpleNamespace(
        Basic_Config=types.SimpleNamespace(device_torch=0)
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def _boom(device):
        raise RuntimeError("device handle is invalid")

    monkeypatch.setattr(torch.cuda, "get_device_properties", _boom)
    with pytest.raises(RuntimeError, match=r"get_device_properties\(0\)"):
        planner._available_gpu_memory_gb()


def test_glm5_planner_without_cuda_raises(monkeypatch):
    import torch

    planner = GLM5Planner("zai-org/GLM-5-FP8")
    planner.config = types.SimpleNamespace(
        Basic_Config=types.SimpleNamespace(device_torch=None)
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="is_available"):
        planner._available_gpu_memory_gb()


def test_glm5_planner_keeps_full_persistent_two_node_decode():
    config = _plan(world_size=16)

    assert config.Basic_Config.attn_mode == 3
    assert config.EP_Config.num_local_expert_per_layer == 16
    assert config.GPU_Buffer_Config.num_decoding_module_buffer["routed_expert"] == 0
    assert config.GPU_Buffer_Config.num_prefill_module_buffer["routed_expert"] == 512
    assert config.GPU_Buffer_Config.num_prefill_module_buffer["shared_expert"] == 2
    assert config.GPU_Buffer_Config.num_prefill_module_buffer["attn"] == 2


def test_glm5_normalized_decode_attn_mode_uses_continuous_path():
    # The GLM family declares its single decode path at its planner (the
    # registration seam); the shared owner applies it after validating raw.
    from batchgen.config.decode_strategy import normalize_attn_mode
    from batchgen.planner.base_planner import BasePlanner

    assert GLM5Planner.FORCED_DECODE_MODE == 3
    assert BasePlanner.FORCED_DECODE_MODE is None
    assert normalize_attn_mode(1, GLM5Planner.FORCED_DECODE_MODE) == 3
    assert normalize_attn_mode(0, GLM5Planner.FORCED_DECODE_MODE) == 3
    assert normalize_attn_mode(1, BasePlanner.FORCED_DECODE_MODE) == 1
