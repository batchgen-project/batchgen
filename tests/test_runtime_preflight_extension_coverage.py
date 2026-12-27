"""Every AOT extension a model's code can load is in its preflight contract.

A partial ``batchgen_kernels`` build used to pass the runtime preflight
because each contract listed only a hand-picked subset of the extensions its
generation path imports; the missing one surfaced minutes into decode.  This
test derives the set statically from the model's own package (imports and
``batchgen_kernels.<pkg>._C_<name>`` string literals, followed transitively
through shared ``batchgen``/``batchgen_kernels`` modules) and requires the
contract to cover it, so adding a new extension use to a model path without
declaring it fails CI instead of failing a deployment.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

import batchgen.runtime.runtime_preflight as preflight

REPO = Path(__file__).resolve().parents[1]
_EXT = re.compile(r"^batchgen_kernels\.\w+\._C_\w+$")

# The model packages that implement each contract's generation path.
_MODEL_PACKAGES = {
    "gpt_oss": ("batchgen.models.openai.gpt_oss_120b",),
    "hy_v4_vl": ("batchgen.models.hy.hy_v4",),
    "hy_v4_flash": ("batchgen.models.hy.hy_v4_flash",),
    "glm_moe_dsa": ("batchgen.models.glm.glm5",),
    "glm_moe_dsa_5_2": ("batchgen.models.glm.glm5",),
    "glm_moe_dsa_5_3": ("batchgen.models.glm.glm5",),
    "deepseek_v2": ("batchgen.models.deepseek.deepseekv2",),
    "deepseek_v3": ("batchgen.models.deepseek.deepseekv3",),
    "deepseek_v41": ("batchgen.models.deepseek.deepseekv41_flash",),
    "deepseek_v4": (
        "batchgen.models.deepseek.deepseekv4_flash",
        "batchgen.models.deepseek.deepseekv4_pro",
    ),
    "mixtral": ("batchgen.models.mixtral",),
    "minimax_m25": ("batchgen.models.minimax.minimax_m25",),
    "kimi_linear": (
        "batchgen.models.moonshotai.kimi_linear",
        "batchgen.models.moonshotai.kimi_k3",
    ),
    "kimi_k3": (
        "batchgen.models.moonshotai.kimi_linear",
        "batchgen.models.moonshotai.kimi_k3",
    ),
    "kimi_k31": (
        "batchgen.models.moonshotai.kimi_linear",
        "batchgen.models.moonshotai.kimi_k3",
    ),
    "kimi_k25": ("batchgen.models.moonshotai.kimi_k25",),
}

# Extensions the package's code can reach that the model type's serving path
# provably never loads. Kimi-Linear, Kimi-K3 and Kimi-K3.1 share one package;
# the DSA indexer kernels run only for Kimi-K3.1, whose route-B path loads
# exactly dsa_runtime.K31_DSA_AOT_EXTENSIONS (held to the code by
# tests/test_kimi_k31_dsa_runtime.py); the rest are GLM-5 indexer kernels in
# the shared indexer package. Each entry must stay reachable (checked below),
# so a stale exclusion fails.
_GLM5_ONLY_INDEXER = {
    "batchgen_kernels.attention._C_fast_hadamard_transform",
    "batchgen_kernels.attention._C_fused_rope_hadamard",
    "batchgen_kernels.attention._C_indexer_kv_proj_wgmma",
    "batchgen_kernels.attention._C_fused_indexer_k_write_fp8",
}
_K31_ONLY_INDEXER = {
    "batchgen_kernels.attention._C_fused_indexer_k_norm_rope_write_fp8",
    "batchgen_kernels.attention._C_dsa_fast_topk",
}
# The default contracts below are Hopper contracts. These separately versioned
# kernels are selected only by arch_major == 10 (or optional DCP/sampling paths).
_BLACKWELL_NORM_QUANT = {"batchgen_kernels.attention._C_add_rmsnorm_fp8_quant_ue8m0"}
_DCP_NVLINK = {"batchgen_kernels.attention._C_dcp_nvlink"}
_SAMPLING_CUDA_ROUTING = {
    "batchgen_kernels.moe._C_routing",
    "batchgen_kernels.moe._C_routing_wgmma",
}
_BLACKWELL_KIMI_KERNELS = {
    "batchgen_kernels.attention._C_attn_res_rmsnorm",
    "batchgen_kernels.attention._C_strided_gated_rmsnorm",
    "batchgen_kernels.common._C_situ_and_mul",
    "batchgen_kernels.conv1d._C_kda_qkv_conv1d",
    "batchgen_kernels.moe._C_mxfp4_decode_sm100",
    "batchgen_kernels.moe._C_prefill_nvls_rs",
}
_OFF_PATH = {
    "deepseek_v3": _DCP_NVLINK,
    "deepseek_v4": _DCP_NVLINK,
    "deepseek_v41": _SAMPLING_CUDA_ROUTING,
    "glm_moe_dsa": _BLACKWELL_NORM_QUANT | _DCP_NVLINK,
    "glm_moe_dsa_5_2": _BLACKWELL_NORM_QUANT | _DCP_NVLINK,
    "glm_moe_dsa_5_3": _BLACKWELL_NORM_QUANT | _DCP_NVLINK,
    # HY4 uses its own projections and no Hadamard transform; these are
    # GLM-only exports of the shared DSA package, as for Kimi-K3.1.
    "hy_v4_vl": _GLM5_ONLY_INDEXER | _SAMPLING_CUDA_ROUTING,
    "hy_v4_flash": _GLM5_ONLY_INDEXER,
    "kimi_k25": _DCP_NVLINK,
    "minimax_m25": _DCP_NVLINK,
    "kimi_linear": _GLM5_ONLY_INDEXER | _K31_ONLY_INDEXER | _DCP_NVLINK | _BLACKWELL_KIMI_KERNELS,
    "kimi_k3": _GLM5_ONLY_INDEXER | _K31_ONLY_INDEXER | _DCP_NVLINK | _BLACKWELL_KIMI_KERNELS,
    "kimi_k31": _GLM5_ONLY_INDEXER | _BLACKWELL_KIMI_KERNELS,
}

# Shared model-layer modules a model package may import; every other
# ``batchgen.models.*`` package belongs to a different contract.
_SHARED_MODEL_MODULES = (
    "batchgen.models.wrappers",
    "batchgen.models.base_embedding",
    "batchgen.models.weight_reconciler",
)

# Not followed: the dev-mode JIT table names every extension, and the worker,
# server and converter are shared by all models.
_NOT_FOLLOWED = (
    "batchgen_kernels._jit_registry",
    "batchgen.worker.engine.batchgen_worker",
    "batchgen.server",
    "batchgen.launch_http_server",
    "batchgen.ckpt_converter",
)


def _module_index() -> dict[str, Path]:
    index = {}
    for top in ("batchgen", "batchgen_kernels"):
        for path in (REPO / top).rglob("*.py"):
            rel = path.relative_to(REPO)
            if "3rd" in rel.parts or rel.name == "setup.py":
                continue
            parts = list(rel.with_suffix("").parts)
            if parts[-1] == "__init__":
                parts = parts[:-1]
            index[".".join(parts)] = path
    return index


def _under(name: str, prefixes) -> bool:
    return any(name == p or name.startswith(p + ".") for p in prefixes)


def _scan(name: str, path: Path, index) -> tuple[set[str], set[str]]:
    tree = ast.parse(path.read_text())
    package = name if path.name == "__init__.py" else name.rsplit(".", 1)[0]
    imported, extensions = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")[: len(package.split(".")) - node.level + 1]
                module = ".".join(base + ([node.module] if node.module else []))
            else:
                module = node.module or ""
            imported.add(module)
            imported.update(f"{module}.{alias.name}" for alias in node.names)
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and _EXT.match(node.value)
        ):
            extensions.add(node.value)
    extensions.update(name for name in imported if _EXT.match(name))
    return {name for name in imported if name in index}, extensions


def _reachable_extensions(packages, index) -> set[str]:
    todo = [m for m in index if _under(m, packages)]
    seen, found = set(), set()
    while todo:
        module = todo.pop()
        if module in seen:
            continue
        seen.add(module)
        edges, extensions = _scan(module, index[module], index)
        found |= extensions
        for nxt in edges:
            if _under(nxt, _NOT_FOLLOWED):
                continue
            if _under(nxt, ("batchgen.models",)) and not (
                _under(nxt, packages) or _under(nxt, _SHARED_MODEL_MODULES)
            ):
                continue
            todo.append(nxt)
    return found


def _built_extensions(*, sm120=False) -> tuple[set[str], set[str]]:
    """(architecture-specific, every-arch) extension names from batchgen_kernels/setup.py."""

    tree = ast.parse((REPO / "batchgen_kernels" / "setup.py").read_text())
    lists = {}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in {"_sm90a_extensions", "_sm80_extensions"}
        ):
            names = set()
            for call in ast.walk(node.value):
                if isinstance(call, ast.Call):
                    for kw in call.keywords:
                        if kw.arg == "name" and isinstance(kw.value, ast.Constant):
                            names.add(kw.value.value)
            lists[node.targets[0].id] = names
    if sm120:
        # setup.py retargets only these declarations from the sm90a list.
        generic = next(
            node.value for node in tree.body
            if isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "_SM103A_GENERIC_NAMES"
        )
        return lists["_sm90a_extensions"] & ast.literal_eval(generic.args[0]), lists["_sm80_extensions"]
    # The attention decode kernel ships prebuilt for sm_90a as package data.
    sm90a = lists["_sm90a_extensions"] | {
        "batchgen_kernels.attention._C_gqa_mha_decode_bf16"
    }
    return sm90a, lists["_sm80_extensions"]


@pytest.fixture(scope="module")
def index():
    return _module_index()


def test_every_contract_has_a_model_package():
    assert set(_MODEL_PACKAGES) == set(preflight._CONTRACTS)


@pytest.mark.parametrize("model_type", sorted(preflight._CONTRACTS))
def test_contract_covers_every_reachable_extension(model_type, index):
    contract = preflight._CONTRACTS[model_type]
    reachable = _reachable_extensions(_MODEL_PACKAGES[model_type], index)
    declared = set(contract.extensions) | set(contract.hopper_extensions)
    off_path = _OFF_PATH.get(model_type, set())
    assert off_path <= reachable, sorted(off_path - reachable)
    assert not off_path & declared, sorted(off_path & declared)
    missing = sorted(reachable - declared - off_path)
    assert not missing, (
        f"{model_type}: extensions its model code loads are absent from the "
        f"runtime contract, so a partial kernel build would pass preflight: {missing}"
    )


@pytest.mark.parametrize("model_type", sorted(preflight._CONTRACTS))
def test_hopper_only_extensions_are_sm90a_builds(model_type, index):
    sm90a, every_arch = _built_extensions()
    contract = preflight._CONTRACTS[model_type]
    declared = set(contract.extensions) | set(contract.hopper_extensions)
    assert declared <= sm90a | every_arch, sorted(declared - sm90a - every_arch)
    # Conditioning an every-arch extension on the device would let a partial
    # build pass on a non-Hopper GPU.
    assert not set(contract.hopper_extensions) & every_arch, sorted(
        set(contract.hopper_extensions) & every_arch
    )


def _run_with_device(monkeypatch, model_type, capability):
    imported = []
    site = Path("/opt/conda/lib/python3.11/site-packages")
    monkeypatch.setattr(preflight, "_check_torch", lambda: None)
    monkeypatch.setattr(preflight, "_resolve_model_type", lambda _: model_type)
    monkeypatch.setattr(preflight, "_check_tokenizer", lambda _: None)
    monkeypatch.setattr(preflight, "_check_core_engine", lambda: None)
    monkeypatch.setattr(preflight, "_check_deepgemm", lambda required_symbols: None)
    # Version acceptance is covered by test_flashinfer_runtime_version; this
    # fixture substitutes imports to exercise the extension-selection contract.
    monkeypatch.setattr(preflight, "check_flashinfer_version", lambda module: None)
    monkeypatch.setattr(preflight, "_check_ucx", lambda _: None)
    monkeypatch.setattr(preflight, "_batchgen_root", lambda: site)
    monkeypatch.setattr(preflight.torch.cuda, "is_available", lambda: capability is not None)
    monkeypatch.setattr(preflight.torch.cuda, "get_device_capability", lambda *a: capability)
    monkeypatch.setattr(preflight.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        preflight.torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(multi_processor_count=132),
    )

    def fake_import(name, *, origin=None):
        imported.append(name)
        return SimpleNamespace(__file__=str(site / "m.so"), attention_decode_bf16=lambda: None)

    monkeypatch.setattr(preflight, "_import_required", fake_import)
    preflight.run_runtime_preflight(SimpleNamespace(model="m"))
    return imported


def test_hopper_device_imports_hopper_extensions(monkeypatch):
    imported = _run_with_device(monkeypatch, "gpt_oss", (9, 0))
    assert "batchgen_kernels.moe._C_expert_mxfp4_wgmma" in imported
    assert "batchgen_kernels.moe._C_mxfp4_dequant_cute" in imported


@pytest.mark.parametrize("capability", [(9, 0), (12, 0)])
def test_hy4_flash_imports_only_the_selected_runtime(monkeypatch, capability):
    imported = _run_with_device(monkeypatch, "hy_v4_flash", capability)
    hopper = capability == (9, 0)
    assert "hy_v4_flash" not in preflight._BLACKWELL_CONTRACTS
    contract = (preflight._CONTRACTS if hopper else preflight._SM120_CONTRACTS)["hy_v4_flash"]
    assert set(contract.modules + contract.extensions) <= set(imported)
    assert ("flash_attn_interface" in imported) == hopper
    assert ("batchgen_kernels.triton.sm120_fp8_moe" in imported) == (not hopper)
    assert "flash_mla" not in imported


@pytest.mark.parametrize("capability", [(10, 0), (10, 3), (10, 2), (12, 1), (9, 1), (8, 0)])
def test_hy4_flash_refuses_undeclared_capabilities(monkeypatch, capability):
    arch = f"sm{capability[0]}{capability[1]}"
    reason = f"hy_v4_flash.*{arch}.*not yet implemented"
    with pytest.raises(preflight.RuntimePreflightError, match=reason):
        preflight._contract_for_capability("hy_v4_flash", capability)
    with pytest.raises(preflight.RuntimePreflightError, match=reason):
        _run_with_device(monkeypatch, "hy_v4_flash", capability)


def test_hy4_flash_requires_an_actual_device(monkeypatch):
    with pytest.raises(preflight.RuntimePreflightError, match="hy_v4_flash.*CUDA"):
        _run_with_device(monkeypatch, "hy_v4_flash", None)


def test_non_hopper_device_skips_only_hopper_extensions(monkeypatch):
    imported = _run_with_device(monkeypatch, "gpt_oss", (10, 0))
    assert "batchgen_kernels.moe._C_expert_mxfp4_wgmma" not in imported
    assert "batchgen_kernels.moe._C_mxfp4_dequant_cute" in imported


@pytest.mark.parametrize("capability", [(10, 0), (10, 3)])
@pytest.mark.parametrize("model_type", sorted(preflight._BLACKWELL_CONTRACTS))
def test_blackwell_imports_selected_extensions(monkeypatch, model_type, capability):
    if model_type == "deepseek_v41" and capability == (10, 3):
        with pytest.raises(preflight.RuntimePreflightError, match="unsupported capability"):
            _run_with_device(monkeypatch, model_type, capability)
        return
    imported = _run_with_device(monkeypatch, model_type, capability)
    contract = preflight._contract_for_capability(model_type, capability)
    assert set(contract.modules) <= set(imported)
    assert {name for name in imported if _EXT.match(name)} == set(contract.extensions)
    assert "flash_attn_interface" not in imported
    assert "batchgen_kernels.attention._C_gqa_mha_decode_bf16" not in imported


@pytest.mark.parametrize("model_type", ["gpt_oss", "hy_v4_vl", "glm_moe_dsa_5_3"])
def test_blackwell_checks_deepgemm(monkeypatch, model_type):
    _run_with_device(monkeypatch, model_type, (10, 3))
    calls = []
    monkeypatch.setattr(preflight, "_check_deepgemm", lambda symbols: calls.append(symbols))
    preflight.run_runtime_preflight(SimpleNamespace(model="m"))
    assert calls == [preflight._BLACKWELL_CONTRACTS[model_type].deepgemm_symbols]


def test_missing_moe_extension_fails_preflight(monkeypatch):
    """The GLM-5.3 MoE GEMM extension missing from a Hopper build is refused."""

    def broken(name, *, origin=None):
        if name == "batchgen_kernels.moe._C_fp8_blockwise_gemm":
            raise preflight.RuntimePreflightError(f"required runtime module {name!r} failed")
        return SimpleNamespace(__file__="/x.so", attention_decode_bf16=lambda: None)

    _run_with_device(monkeypatch, "glm_moe_dsa_5_3", (9, 0))
    monkeypatch.setattr(preflight, "_import_required", broken)
    with pytest.raises(preflight.RuntimePreflightError, match="_C_fp8_blockwise_gemm"):
        preflight.run_runtime_preflight(SimpleNamespace(model="zai-org/GLM-5.3-FP8"))


def test_blackwell_norm_quant_is_required_only_on_blackwell():
    for capability in ((10, 0), (10, 3)):
        contract = preflight._contract_for_capability("glm_moe_dsa_5_3", capability)
        assert _BLACKWELL_NORM_QUANT <= set(contract.extensions)
    hopper = preflight._contract_for_capability("glm_moe_dsa_5_3", (9, 0))
    assert not _BLACKWELL_NORM_QUANT & set(hopper.extensions)


@pytest.mark.parametrize("model_type, extra", [
    ("glm_moe_dsa_5_3", (
        "attention._C_add_rmsnorm_fp8_quant",
        "attention._C_fast_hadamard_transform",
        "attention._C_fused_rope_hadamard",
        "attention._C_fused_q_split",
        "moe._C_fp8_blockwise_ops",
        "moe._C_routing",
        "moe._C_dispatch_scatter_3d",
        "common._C_spin_delay",
    )),
    ("kimi_k31", ("conv1d._C_causal_conv1d",)),
    ("hy_v4_vl", ("common._C_mgn_ops",)),
])
def test_sm120_dsa_imports_match_build(monkeypatch, model_type, extra):
    retargeted, portable = _built_extensions(sm120=True)
    expected = preflight._ext("attention._C_fused_ops", *extra) + tuple(sorted(_K31_ONLY_INDEXER))
    contract = preflight._contract_for_capability(model_type, (12, 0))
    assert sorted(contract.extensions) == sorted(expected)
    assert set(contract.extensions) <= retargeted | portable
    imported = _run_with_device(monkeypatch, model_type, (12, 0))
    assert imported == list(contract.modules + contract.extensions)
