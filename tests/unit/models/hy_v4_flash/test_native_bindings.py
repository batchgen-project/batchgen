"""Check the serving boundary even on hosts without a built extension."""

import ast
import importlib
import re
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import pytest

from batchgen.models.hy.hy_v4 import hy_v4_native
from batchgen.models.hy.hy_v4_flash import native as hy_v4_flash_native
from batchgen.models.hy.hy_v4_flash.hy_v4_flash_initializer import (
    HyV4FlashInitializer,
)

ROOT = Path(__file__).resolve().parents[4]
WORKER = "worker/engine/batchgen_worker.py"
SERVER = "server/worker_manager.py"
KV = "kv_cache/host_kv_mananger_config.py"
DUAL = "kv_cache/dual_host_kv_coordinator.py"
PREFIX = "prefix_reuse/config.py"
FLASH = "models/hy/hy_v4_flash"


def cpp(name):
    return re.sub(
        r"//[^\n]*|/\*.*?\*/",
        "",
        (ROOT / "core" / name).read_text(),
        flags=re.S,
    )


BINDINGS = cpp("batchgen_Binding.cpp")


def binding(name):
    pattern = rf'py::class_<[^>]+>\(\s*m,\s*"{name}"\)(.*?);'
    match = re.search(pattern, BINDINGS, re.S)
    assert match, name
    return match[1]


@lru_cache(maxsize=None)
def syntax_tree(path):
    return ast.parse((ROOT / "batchgen" / path).read_text())


def nodes(path, kind):
    tree = syntax_tree(path)
    return [node for node in ast.walk(tree) if isinstance(node, kind)]


def calls(path, target):
    result = [n for n in nodes(path, ast.Call) if ast.unparse(n.func) == target]
    assert result, (path, target)
    return result


def writes(path, *owners):
    return {
        n.attr
        for n in nodes(path, ast.Attribute)
        if isinstance(n.ctx, ast.Store) and ast.unparse(n.value) in owners
    }


def writable(name):
    return set(
        re.findall(r'\.def_(?:property|readwrite)\(\s*"(\w+)"', binding(name))
    )


def test_native_constructors_and_attachment_arguments(monkeypatch):
    assert "py::init<py::object, py::object, Weights_Storage&>()" in binding(
        "batchgen"
    )
    assert "py::init<int, const std::string&>()" in binding("Weights_Storage")
    assert (
        "py::init<const std::string&, bool, bool, std::vector<int>>()"
        in binding("Parameter_Server")
    )
    assert (
        'py::arg("enable_thp") = false'
        in binding("Parameter_Server").split('.def("Init"')[0]
    )
    assert 'py::arg("allowed_numa_nodes") = std::vector<int>{}' in binding(
        "Parameter_Server"
    )

    # Exercise both constructor forms used by the publisher on both HY4 modules.
    received = []
    native = SimpleNamespace(
        Parameter_Server=lambda *args: received.append(args)
    )
    for native_mod in (hy_v4_native, hy_v4_flash_native):
        monkeypatch.setattr(
            native_mod, "load_core_engine", lambda operation: native
        )
        for numa in ((), (0, 1)):
            native_mod.NativeParameterServer(False, True, numa)
            level, *rest = received.pop()
            assert isinstance(level, str)
            assert rest == [False, True] + ([numa] if numa else [])

    for path, target, expected in (
        (
            "models/hy/hy_v4/hy_v4_native.py",
            "native.batchgen",
            "config model_config storage",
        ),
        (
            f"{FLASH}/native.py",
            "native.batchgen",
            "config model_config storage",
        ),
        (
            WORKER,
            "core_engine.Weights_Storage",
            "self.local_rank args.log_level",
        ),
    ):
        for call in calls(path, target):
            assert [ast.unparse(arg) for arg in call.args] == expected.split()
            assert not call.keywords

    for name, path, target in (
        ("Weights_Storage", WORKER, "self.weights_storage.Init"),
        (
            "Parameter_Server",
            f"{FLASH}/hy_v4_flash_parameter_server.py",
            "owner.Init",
        ),
    ):
        init = binding(name).split('.def("Init",')[1].split(".def(")[0]
        params = re.findall(r'py::arg\("(\w+)"\)', init)
        for call in calls(path, target):
            # The publisher expands the pair of shared-memory labels.
            count = sum(
                2 if isinstance(arg, ast.Starred) else 1 for arg in call.args
            )
            assert count <= len(params)
            assert sorted(k.arg for k in call.keywords) == sorted(
                params[count:]
            )


def test_engine_properties_and_flash_identity():
    properties = writable("batchgen")
    assert {"host_paged_kv_worker_view", "gpu_paged_kv_manager"} <= properties
    assert writes(WORKER, "self.core_engine") <= properties
    methods = set(re.findall(r'\.def\(\s*"(\w+)"', binding("batchgen")))
    for call in nodes(WORKER, ast.Call):
        if (
            isinstance(call.func, ast.Attribute)
            and ast.unparse(call.func.value) == "self.core_engine"
        ):
            assert call.func.attr in methods
    assert "Init" in methods
    assert "void Init();" in cpp("batchgen.h")
    # Optional slots on Python engines are unreachable on the native object.
    capacity = "worker/kv_capacity_engine.py"
    guarded = set()
    for branch in nodes(capacity, ast.If):
        test = branch.test
        if isinstance(test, ast.Call) and ast.unparse(test.func) == "hasattr":
            owner, key = test.args
            if ast.unparse(owner) == "core_engine" and isinstance(
                key, ast.Constant
            ):
                guarded.update(
                    n
                    for stmt in branch.body
                    for n in ast.walk(stmt)
                    if isinstance(n, ast.Attribute) and n.attr == key.value
                )
    for n in nodes(capacity, ast.Attribute):
        if (
            isinstance(n.ctx, ast.Store)
            and ast.unparse(n.value) == "core_engine"
        ):
            assert n.attr in properties or n in guarded
    identity = "flash_host_pages_memfd_identity"
    assert identity in writes(WORKER, "self.engine_config.Basic_Config")
    reads = [
        ast.unparse(n.value)
        for n in nodes(f"{FLASH}/worker_runtime.py", ast.Attribute)
        if n.attr == identity
    ]
    assert reads == ["self.owner.engine_config.Basic_Config"]


def test_host_config_bindings():
    paged = writes(KV, "config") | writes(
        DUAL, "config", "primary_config", "aux_config"
    )
    paged |= writes(WORKER, "worker_kv_config") | writes(SERVER, "config")
    for name, fields in (
        ("HostPagedKVConfig", paged),
        ("HostPrefixCacheConfig", writes(PREFIX, "config")),
        ("HostKVGroupSpec", writes(PREFIX, "core_spec")),
    ):
        assert "py::init<>()" in binding(name)
        assert fields and fields <= writable(name)
    assert "py::init<kv::HostPrefixCacheConfig>()" in binding(
        "HostPrefixCacheCoordinator"
    )
    for path, target, arity in (
        (KV, "bg_lib.HostPagedKVConfig", 0),
        (DUAL, "bg_lib.HostPagedKVConfig", 0),
        (PREFIX, "core_engine_module.HostPrefixCacheConfig", 0),
        (PREFIX, "core_engine_module.HostPrefixCacheCoordinator", 1),
        (DUAL, "bg_lib.MLAHostPagedKVManager", 1),
        (SERVER, "bg_lib.MLAHostPagedKVManager", 1),
        (SERVER, "bg_lib.MHAHostPagedKVManager", 1),
        (KV, "view_cls", 1),
    ):
        for call in calls(path, target):
            assert len(call.args) == arity and not call.keywords


MANAGERS = [f"{mode}HostPagedKVManager" for mode in ("Default", "MLA", "MHA")]
VIEWS = [
    f"{mode}HostPagedKVWorkerView"
    for mode in ("Default", "MLA", "MappedDefault", "MappedMLA")
]


def test_host_manager_and_view_overloads():
    for helper, names in (
        ("BindHostPagedManager", MANAGERS),
        ("BindHostPagedWorkerView", VIEWS),
    ):
        body = BINDINGS.split(f"void {helper}(")[1].split("\n}")[0]
        assert "py::init<kv::HostPagedKVConfig>()" in body
        for name in names:
            assert re.search(
                rf'{helper}<kv::{name}>\(\s*m, "{name}"\)', BINDINGS
            )
    assert re.search(
        r'&WorkerView::Initialize,\s*py::arg\("device_index"\),\s*'
        r'py::arg\("create_region"\) = false',
        BINDINGS,
    )
    assert '&Manager::Initialize, py::arg("create_region")' in BINDINGS


@pytest.fixture
def initializer(tmp_path):
    source = Path(__file__).with_name("hf_config_tencent_hy4_flash.json")
    (tmp_path / "config.json").write_bytes(source.read_bytes())
    return HyV4FlashInitializer(
        SimpleNamespace(
            world_size=4,
            decode_moe_ep=4,
            cache_dir=tmp_path,
            gpu_arch="sm120",
            enable_cuda_graph=True,
        )
    )


def test_native_parser_inputs(initializer):
    engine = initializer.engine_config
    assert engine.Basic_Config.flash_host_pages_memfd_identity is None
    assert not engine.Basic_Config.enable_cuda_graphs
    assert (
        engine.EP_Config.num_local_expert_per_layer * 4
        == initializer.loaded_model_config.n_routed_experts
    )
    parser = cpp("utils.cpp")
    objects = {"model_config": initializer.model_config}
    for local, field in re.findall(
        r'(\w+)\s*=\s*engine_config.attr\("(\w+)"\)', parser
    ):
        objects[local] = getattr(engine, field)
    assert objects["basic_config_obj"] is engine.Basic_Config
    types = {
        "std::string": str,
        "int64_t": int,
        "std::vector<std::string>": list,
        "py::dict": dict,
        "std::unordered_map<std::string, int64_t>": dict,
    }
    casts = re.findall(r'(\w+)\.attr\("(\w+)"\)\s*\.cast<([^;]+?)>\(\)', parser)
    assert {(local, field) for local, field, _ in casts} == {
        (local, field)
        for local, field in re.findall(r'(\w+)\.attr\("(\w+)"\)', parser)
        if local != "engine_config"
    }
    assert ("model_config", "num_local_experts") in {
        (local, field) for local, field, _ in casts
    }
    for local, field, cast in casts:
        assert isinstance(getattr(objects[local], field), types[cast]), (
            local,
            field,
            cast,
        )


def test_compiled_bindings_if_available():
    try:
        native = importlib.import_module("batchgen.core_engine")
    except ModuleNotFoundError as exc:
        if exc.name != "batchgen.core_engine":
            raise
        pytest.skip("batchgen.core_engine is not built")
    native.Parameter_Server("info", False, False, (0,))
    native.Weights_Storage(0, "info")
    for name in (
        "HostPagedKVConfig",
        "HostPrefixCacheConfig",
        "HostKVGroupSpec",
    ):
        config = getattr(native, name)()
        for field in writable(name):
            setattr(config, field, getattr(config, field))
    for name in MANAGERS + VIEWS:
        assert "HostPagedKVConfig" in getattr(native, name).__init__.__doc__
    # Constructing the full engine allocates device resources.
    assert re.search(
        r"\(self: [^,]+, arg0: [^,]+, arg1: [^,]+, arg2: [\w.]*Weights_Storage\)",
        native.batchgen.__init__.__doc__,
    )
    assert not native.batchgen.__dictoffset__
    for field in writable("batchgen"):
        assert getattr(native.batchgen, field).fset is not None
