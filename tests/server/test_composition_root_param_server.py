"""Unit tests for composition_root local parameter-server dispatch and WorkerManager rollback ownership."""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from batchgen.worker.engine.composition_root import create_local_parameter_server
from batchgen.contracts.parameter_server import LocalParameterServerRequest


def _install_fake_module(monkeypatch: pytest.MonkeyPatch, dotted_name: str, attrs: dict) -> None:
    parts = dotted_name.split(".")
    for i in range(1, len(parts)):
        pkg_name = ".".join(parts[:i])
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = []
            monkeypatch.setitem(sys.modules, pkg_name, pkg)
    mod = types.ModuleType(dotted_name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, dotted_name, mod)


@pytest.mark.parametrize(
    "model_name,target_mod,cls_name,expects_hugetlb,expects_debug_layers",
    [
        (
            "deepseek-ai/DeepSeek-V4-Flash",
            "batchgen.models.deepseek.deepseekv4_flash.deepseekv4_flash_parameter_server",
            "DeepSeekV4Flash_Parameter_Server",
            True,
            False,
        ),
        (
            "deepseek-ai/DeepSeek-R1",
            "batchgen.models.deepseek.deepseek_parameter_server",
            "DeepSeek_Parameter_Server",
            True,
            False,
        ),
        (
            "mistralai/Mixtral-8x22B-Instruct-v0.1",
            "batchgen.models.mixtral.mixtral_parameter_server",
            "Mixtral_Parameter_Server",
            False,
            False,
        ),
        (
            "openai/gpt-oss-120b",
            "batchgen.models.openai.gpt_oss_120b.gpt_oss_parameter_server",
            "GptOss_Parameter_Server",
            True,
            True,
        ),
        (
            "moonshotai/Kimi-K3",
            "batchgen.models.moonshotai.kimi_linear.kimi_parameter_server",
            "KimiLinear_Parameter_Server",
            True,
            True,
        ),
        (
            "moonshotai/Kimi-Linear-48B-A3B-Instruct",
            "batchgen.models.moonshotai.kimi_linear.kimi_parameter_server",
            "KimiLinear_Parameter_Server",
            True,
            True,
        ),
        (
            "moonshotai/Kimi-K2.5",
            "batchgen.models.moonshotai.kimi_k25.kimi_parameter_server",
            "KimiK25_Parameter_Server",
            True,
            False,
        ),
        (
            "MiniMaxAI/MiniMax-M2.5",
            "batchgen.models.minimax.minimax_m25.minimax_m25_parameter_server",
            "MiniMaxM25_Parameter_Server",
            True,
            False,
        ),
        (
            "zai-org/GLM-5.2-FP8",
            "batchgen.models.glm.glm5.glm5_parameter_server",
            "GLM5_Parameter_Server",
            True,
            True,
        ),
        (
            "tencent/hy4",
            "batchgen.models.hy.hy_v4.hy_v4_parameter_server",
            "HyV4NativeParameterServer",
            True,
            True,
        ),
        (
            "tencent/hy4-fp8",
            "batchgen.models.hy.hy_v4.hy_v4_parameter_server",
            "HyV4NativeParameterServer",
            True,
            True,
        ),
        (
            "hy4-a49b",
            "batchgen.models.hy.hy_v4.hy_v4_parameter_server",
            "HyV4NativeParameterServer",
            True,
            True,
        ),
    ],
)
def test_create_local_parameter_server_dispatch_and_signatures(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    target_mod: str,
    cls_name: str,
    expects_hugetlb: bool,
    expects_debug_layers: bool,
) -> None:
    recorded = {}

    class _FakePS:
        def __init__(self, *args, **kwargs):
            recorded["args"] = args
            recorded["kwargs"] = kwargs
            self.init_called = False

        def Init(self):
            self.init_called = True
            return ("shm", "meta")

    _install_fake_module(monkeypatch, target_mod, {cls_name: _FakePS})

    req = LocalParameterServerRequest(
        model_name=model_name,
        cache_dir=Path("/tmp/cache"),
        converted_ckpt_dir=Path("/tmp/converted"),
        enable_hugetlbfs=True,
        enable_thp=True,
        debug_num_layers=4,
    )
    ps = create_local_parameter_server(req)
    assert isinstance(ps, _FakePS)
    # Factory must NOT call Init() — WorkerManager owns Init() and post-Init rollback.
    assert ps.init_called is False
    if expects_hugetlb:
        assert recorded["args"] == (model_name, Path("/tmp/cache"), Path("/tmp/converted"), True)
    else:
        assert recorded["args"] == (model_name, Path("/tmp/cache"), Path("/tmp/converted"))
    assert recorded["kwargs"]["enable_thp"] is True
    if expects_debug_layers:
        assert recorded["kwargs"]["debug_num_layers"] == 4
    else:
        assert "debug_num_layers" not in recorded["kwargs"]


@pytest.mark.parametrize("unknown", ["unknown/model", "tencent/hy4-extra", "foo-bar"])
def test_create_local_parameter_server_rejects_unknown_models(unknown: str) -> None:
    req = LocalParameterServerRequest(
        model_name=unknown,
        cache_dir=None,
        converted_ckpt_dir=Path("/tmp/converted"),
        enable_hugetlbfs=False,
        enable_thp=False,
    )
    with pytest.raises(NotImplementedError, match="not supported"):
        create_local_parameter_server(req)


def test_worker_manager_publishes_owner_immediately_after_init_before_post_init_failure(
    monkeypatch,
) -> None:
    """AST-isolated test of WorkerManager._load_model_locally rollback ownership invariant."""
    import batchgen.worker.engine.composition_root as composition_root

    wm_path = Path(__file__).resolve().parents[2] / "batchgen" / "server" / "worker_manager.py"
    tree = ast.parse(wm_path.read_text(encoding="utf-8"), filename=str(wm_path))

    # Extract _load_model_locally cleanly on CPU without importing torch/FastAPI.
    method_node = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "WorkerManager":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "_load_model_locally":
                    method_node = item
                    break
    assert method_node is not None

    class _InnerPS:
        def byte_size(self) -> int:
            raise RuntimeError("boom after Init")

        def get_skeleton_state_dict(self):
            return {}

    created = []

    class _FakePS:
        def __init__(self):
            self.parameter_server = _InnerPS()
            self.inited = False

        def Init(self):
            self.inited = True
            return ("shm_test", "meta_test")

    def _fake_create(req: LocalParameterServerRequest):
        ps = _FakePS()
        created.append((req, ps))
        return ps

    monkeypatch.setattr(composition_root, "create_local_parameter_server", _fake_create)

    ns = {
        "Path": Path,
        "logger": SimpleNamespace(debug=lambda *a, **k: None, info=lambda *a, **k: None),
    }
    mod = ast.Module(body=[method_node], type_ignores=[])
    exec(compile(mod, str(wm_path), "exec"), ns)
    load_locally = ns["_load_model_locally"]

    mgr = SimpleNamespace(
        args=SimpleNamespace(
            model="tencent/hy4-fp8",
            cache_dir=Path("/tmp/cache"),
            enable_hugetlbfs=True,
            fast_init=True,
            debug_num_layers=2,
        ),
        parameter_server_instance=None,
    )

    with pytest.raises(RuntimeError, match="boom after Init"):
        load_locally(mgr, Path("/tmp/hf"), Path("/tmp/converted"))

    assert len(created) == 1
    req, ps = created[0]
    assert req.model_name == "tencent/hy4-fp8"
    assert req.debug_num_layers == 2
    assert ps.inited is True
    # Owner MUST already be published on mgr so startup rollback releases the regions!
    assert mgr.parameter_server_instance is ps
