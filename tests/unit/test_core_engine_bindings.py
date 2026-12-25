"""Check worker startup against the native source even on CPU-only builders."""

import ast
import importlib.machinery
import inspect
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]


def cpp(name):
    source = (ROOT / "core" / name).read_text()
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.S)


BINDINGS = cpp("batchgen_Binding.cpp")


def binding(name):
    match = re.search(r'py::class_<[^>]+>\(m, "' + name + r'"\)(.*?);', BINDINGS, re.S)
    assert match, name
    return match[1]


def writable(name):
    return set(re.findall(r'\.def_(?:readwrite|property)\(\s*"(\w+)"', binding(name)))


def test_startup_signatures():
    expected = {
        "Parameter_Server": ("const std::string&, bool, bool, std::vector<int>",
                             "log_level enable_hugetlbfs enable_thp allowed_numa_nodes", 2),
        "Weights_Storage": ("int, const std::string&", "device_id log_level", 0),
        "batchgen": ("py::object, py::object, Weights_Storage&", "", 0),
        "HostPagedKVConfig": ("", "", 0),
        "HostPrefixCacheConfig": ("", "", 0),
    }
    for name, (types, names, defaults) in expected.items():
        init = binding(name).split(".def(")[1]
        assert init.startswith(f"py::init<{types}>()"), name
        assert re.findall(r'py::arg\("(\w+)"\)', init) == names.split()
        assert init.count("=") == defaults
    assert "dynamic_attr" not in binding("batchgen")
    assert '.def("Init", &BatchGen::Init)' in binding("batchgen")
    assert "void Init();" in cpp("batchgen.h")


def test_host_overloads():
    for helper, suffix, extra in [
        ("HostPagedManager", "Manager", ""),
        ("HostPagedWorkerView", "WorkerView", ""),
        ("SWAHostPagedWorkerView", "WorkerView", ", std::size_t"),
    ]:
        body = BINDINGS.split(f"void Bind{helper}(", 1)[1].split("\n}", 1)[0]
        assert re.findall(r"py::init<(.*?)>\(\)", body) == [
            "EngineConfig, ModelConfig" + extra, "kv::HostPagedKVConfig" + extra
        ]
        names = re.findall(r'Bind' + helper + r'<\s*kv::\w+>\(\s*m, "(\w+)"', BINDINGS)
        modes = ["Default", "MLA"]
        if suffix == "Manager":
            modes.append("MHA")
        else:
            modes += ["MappedDefault", "MappedMLA"]
        prefix = "SWA" if extra else ""
        assert {prefix + mode + "HostPagedKV" + suffix for mode in modes} <= set(names)


def test_python_startup_calls():
    # Pin parameter kinds as well as arity. The native engine has no py::arg names.
    signatures = {
        "Parameter_Server": inspect.signature(lambda log_level, enable_hugetlbfs,
                                              enable_thp=False, allowed_numa_nodes=(): None),
        "Weights_Storage": inspect.signature(lambda device_id, log_level: None),
        "batchgen": inspect.signature(lambda engine, model, storage, /: None),
        "HostPagedKVConfig": inspect.signature(lambda: None),
        "HostPrefixCacheConfig": inspect.signature(lambda: None),
    }
    seen = set()
    paths = [*ROOT.glob("batchgen/**/*.py"), ROOT / "scripts/lane_runtime.py"]
    for path in paths:
        source = path.read_text()
        if not any(token in source for token in ("core_engine", "bg_lib", "Parameter_Server")):
            continue
        for node in ast.walk(ast.parse(source, filename=str(path))):
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
                if isinstance(node.value, ast.Attribute) and node.value.attr == "core_engine":
                    assert node.attr in writable("batchgen"), (path, node.lineno)
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if name == "core_engine":
                name = "batchgen"
            if name in signatures:
                seen.add(name)
                try:
                    signatures[name].bind(*node.args, **{k.arg: k.value for k in node.keywords})
                except TypeError as exc:
                    pytest.fail(f"{path}:{node.lineno} {name}: {exc}")
            elif name in {"MLAHostPagedKVManager", "MHAHostPagedKVManager",
                          "DefaultHostPagedKVManager", "view_cls"}:
                assert len(node.args) == 1 and not node.keywords, (path, node.lineno)
            elif name == "Init" and isinstance(node.func, ast.Attribute):
                if getattr(node.func.value, "attr", None) == "core_engine":
                    assert not node.args and not node.keywords, (path, node.lineno)
    assert seen == signatures.keys()


@pytest.mark.parametrize("nodes", [(), (0, 1)])
def test_indirect_parameter_server(monkeypatch, nodes):
    from batchgen.models.hy.hy_v4 import hy_v4_native

    def construct(log_level, enable_hugetlbfs, enable_thp=False, allowed_numa_nodes=()):
        return enable_hugetlbfs, enable_thp, allowed_numa_nodes

    native = SimpleNamespace(Parameter_Server=construct)
    monkeypatch.setattr(hy_v4_native, "load_core_engine", lambda operation: native)
    owner = hy_v4_native.NativeParameterServer(False, True, nodes)
    assert owner._owner == (False, True, nodes)


def test_config_fields():
    from batchgen.config.config import EngineConfig, ModelConfig

    engine = EngineConfig()
    utils = cpp("utils.cpp")
    sections = re.findall(r'(\w+_obj)\s*=\s*engine_config.attr\("(\w+)"\)', utils)
    assert {section for _, section in sections} == {
        "Basic_Config", "GPU_Buffer_Config", "KV_Storage_Config", "Module_Batching_Config"
    }
    for var, section in sections:
        config = getattr(engine, section)
        fields = re.findall(var + r'\.attr\("(\w+)"\)', utils)
        assert set(fields) <= vars(config).keys(), section
    worker = (ROOT / "batchgen/worker/engine/batchgen_worker.py").read_text()
    assert "self.engine_config.Basic_Config.flash_host_pages_memfd_identity =" in worker
    assert 'engine_config.attr("EP_Config")' not in utils
    assert {
        "enable", "num_local_expert_per_layer", "enable_offloading", "offloading_ratio"
    } <= vars(engine.EP_Config).keys()
    fields = set(re.findall(r'model_config\.attr\("(\w+)"\)', utils))
    # Only the two compressed model types supply this additional field.
    assert fields - vars(ModelConfig()).keys() == {"compressed_kv_dim"}
    for file, name in [
        ("kv_cache/host_kv_mananger_config.py", "HostPagedKVConfig"),
        ("kv_cache/dual_host_kv_coordinator.py", "HostPagedKVConfig"),
        ("prefix_reuse/config.py", "HostPrefixCacheConfig"),
    ]:
        source = (ROOT / "batchgen" / file).read_text()
        writes = re.findall(r"^\s*(?:primary_|aux_)?config\.(\w+)\s*=(?!=)", source, re.M)
        assert writes and set(writes) <= writable(name), file


def test_compiled_startup_bindings():
    # Inspect the extension itself without allocating a GPU or publishing weights.
    try:
        native = importlib.import_module("batchgen.core_engine")
    except ModuleNotFoundError as exc:
        if exc.name != "batchgen.core_engine":
            raise
        pytest.skip("native extension not built")
    assert inspect.ismodule(native) and native.__file__
    assert any(native.__file__.endswith(ext) for ext in importlib.machinery.EXTENSION_SUFFIXES)
    for name in ("HostPagedKVConfig", "HostPrefixCacheConfig"):
        config = getattr(native, name)()
        for field in writable(name):
            setattr(config, field, getattr(config, field))
    for name in ("Parameter_Server", "Weights_Storage", "batchgen"):
        cls = getattr(native, name)
        doc = cls.__init__.__doc__
        params = doc.split("__init__(", 1)[1].split(")", 1)[0].split(", ")[1:]
        assert len(params) == {"Parameter_Server": 4, "Weights_Storage": 2, "batchgen": 3}[name]
        for arg in re.findall(r'py::arg\("(\w+)"\)', binding(name).split(".def(")[1]):
            assert f"{arg}:" in doc
        if name == "batchgen":
            assert "Weights_Storage" in doc and cls.__dictoffset__ == 0
            assert writable(name) <= vars(cls).keys()
    for name in re.findall(r'm, "(\w+HostPagedKV(?:Manager|WorkerView))"', BINDINGS):
        assert "HostPagedKVConfig" in getattr(native, name).__init__.__doc__
