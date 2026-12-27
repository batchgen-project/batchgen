"""Regression: KDA prepared state-slot buffers stay writable across inference_mode."""

import importlib.util
import sys
import types
from pathlib import Path

import torch


def _load_kda_state_module():
    kv_dir = Path(__file__).resolve().parents[1] / "batchgen" / "kv_cache"
    if "batchgen.kv_cache" not in sys.modules:
        bg_pkg = sys.modules.setdefault("batchgen", types.ModuleType("batchgen"))
        bg_pkg.__path__ = [str(kv_dir.parent)]
        kv_pkg = types.ModuleType("batchgen.kv_cache")
        kv_pkg.__path__ = [str(kv_dir)]
        sys.modules["batchgen.kv_cache"] = kv_pkg
    if "batchgen.kv_cache.gpu_paged_kv_manager" not in sys.modules:
        gp_mod = types.ModuleType("batchgen.kv_cache.gpu_paged_kv_manager")
        gp_mod._normalize_device = lambda d: torch.device(d)
        gp_mod._normalize_gpu_layer_mapping = lambda m, n: (tuple(range(n)), {i: i for i in range(n)})
        gp_mod._TensorStack = object
        sys.modules["batchgen.kv_cache.gpu_paged_kv_manager"] = gp_mod
    path = kv_dir / "kda_state_gpu_manager.py"
    spec = importlib.util.spec_from_file_location("batchgen.kv_cache.kda_state_gpu_manager", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_prepared_state_slots_allocated_in_inference_mode_writable_outside():
    mod = _load_kda_state_module()
    mgr = mod.KDAStateGPUManager.__new__(mod.KDAStateGPUManager)
    mgr.config = types.SimpleNamespace(cuda_graph_max_slots=16)
    mgr.device = torch.device("cpu")
    mgr._prepared_state_slots = None
    mgr._prepared_state_slots_host = None
    mgr._prepared_state_slot_count = 0
    mgr._prepared_state_slots_last = None
    with torch.inference_mode():
        mgr._write_prepared_state_slots([0, 1, 2])
    assert not mgr._prepared_state_slots.is_inference()
    # Outside inference_mode: must not raise RuntimeError on inplace update.
    mgr._write_prepared_state_slots([3, 4])
    assert mgr._prepared_state_slots[:2].tolist() == [3, 4]
    assert mgr._prepared_state_slots[2].item() == -1
    shifted = mgr._prepared_state_slots_plus1
    address = shifted.data_ptr()
    assert shifted[:3].tolist() == [4, 5, 0]
    mgr._write_prepared_state_slots([3, 4], live_count=1)
    assert shifted[:2].tolist() == [4, 0]
    mgr._write_prepared_state_slots([3, 4], live_count=0)
    assert shifted[:2].tolist() == [0, 0]
    mgr._write_prepared_state_slots([-1, 0])
    assert shifted[:2].tolist() == [0, 1]
    assert shifted.data_ptr() == address
