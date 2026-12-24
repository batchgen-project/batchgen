"""CPU-only checks for creator-side NUMA placement."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from batchgen.contracts.kv_profile import HostKVModelProfile
from batchgen.contracts.parameter_server import LocalParameterServerRequest
from batchgen.models.composition import create_local_parameter_server


@pytest.mark.parametrize("nodes", [(), (2, 65)])
def test_parameter_server_nodes(monkeypatch, tmp_path, nodes):
    factory = Mock()
    monkeypatch.setitem(
        sys.modules, "batchgen.models.mixtral.mixtral_parameter_server",
        SimpleNamespace(Mixtral_Parameter_Server=factory),
    )
    request = LocalParameterServerRequest("mixtral", None, tmp_path, False, True,
                                          allowed_numa_nodes=nodes)
    create_local_parameter_server(request)
    assert factory.call_args.kwargs["allowed_numa_nodes"] == nodes


def test_host_kv_creator_nodes(monkeypatch):
    native = SimpleNamespace(HostPagedKVConfig=SimpleNamespace)
    monkeypatch.setitem(sys.modules, "batchgen.runtime.native_loader",
                        SimpleNamespace(core_engine=native))
    monkeypatch.setitem(sys.modules, "batchgen.kv_cache.gpu_paged_kv_manager",
                        SimpleNamespace(GPUPagedKVConfig=object))

    def load(name):
        path = Path(__file__).resolve().parents[2] / "batchgen" / "kv_cache" / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"batchgen.kv_cache.{name}", path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        return module

    single = load("host_kv_mananger_config")
    dual = load("dual_host_kv_coordinator")
    profile = HostKVModelProfile(num_layers=1, num_k_heads=1, k_head_dim=64)
    monkeypatch.setattr(single, "_resolve_profile", lambda model, **kwargs: profile)
    monkeypatch.setattr(single, "is_dsa_model", lambda model: True)
    monkeypatch.setattr(dual, "_compute_dual_page_count", lambda *args: (profile, profile, 2))
    nodes = (2, 65)
    config = single.build_server_host_kv_config("model", 16384, allowed_numa_nodes=nodes)
    monkeypatch.setattr(dual.DualHostKVCoordinator, "_initialize_managers",
                        staticmethod(lambda configs, thp: configs))
    primary, aux = dual.create_dual_host_kv_managers(
        "model", 32768, allowed_numa_nodes=nodes,
    )
    assert config.allowed_numa_nodes == primary.allowed_numa_nodes == aux.allowed_numa_nodes == nodes
