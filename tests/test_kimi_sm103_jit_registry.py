"""Pure-CPU architecture-declaration tests for the JIT dev registry.

``_jit_registry.get_registry()`` resolves build flags from the active CUDA
capability at import time. These tests load the module fresh under a mocked
``torch.cuda`` for each supported capability — Hopper (9, 0) and Blackwell
(10, 0) / (10, 3) / (12, 0) — and pin the architecture declarations:

* genuine Hopper-only kernels (wgmma.* / Hopper-TMA SASS) keep the fixed
  ``arch=compute_90a,code=sm_90a`` gencode on every device, never retargeted;
* architecture-generic extensions compile exactly the active capability,
  mirroring setup.py's BUILD_ARCH lanes (sm90a / sm100 / sm103a / sm120), and the
  generic/Hopper-only split matches setup.py's ``_SM103A_GENERIC_NAMES``;
* the Marlin grouped GEMM carries ``-DBATCHGEN_DISABLE_MARLIN_V3`` on
  Blackwell only, mirroring setup.py's ``_clone_for_blackwell``;
* every flag list declares an explicit gencode (SASS-only: no PTX embed,
  no ``-arch=`` shorthand);
* an unsupported capability fails fast at import.

No GPU is needed: ``torch.cuda`` is mocked and nothing is compiled.
"""

from __future__ import annotations

import ast
import importlib.util
import pathlib
from unittest import mock

import pytest
import torch

_KERNELS_ROOT = pathlib.Path(__file__).resolve().parents[1] / "batchgen_kernels"
_REGISTRY_PATH = _KERNELS_ROOT / "_jit_registry.py"
_SETUP_PATH = _KERNELS_ROOT / "setup.py"

HOPPER = (9, 0)
SM100 = (10, 0)
SM103 = (10, 3)
SM120 = (12, 0)
SUPPORTED = (HOPPER, SM100, SM103, SM120)

SM90A_TARGET = "arch=compute_90a,code=sm_90a"
EXPECTED_TARGET = {
    HOPPER: SM90A_TARGET,
    SM100: "arch=compute_100,code=sm_100",
    SM120: "arch=compute_120,code=sm_120",
    SM103: "arch=compute_103,code=sm_103",
}

MARLIN = "batchgen_kernels.moe._C_marlin_grouped_gemm"
MARLIN_V3_MACRO = "-DBATCHGEN_DISABLE_MARLIN_V3"


def _load_registry_module(capability):
    """Load _jit_registry.py fresh under a mocked torch.cuda.

    ``capability=None`` mocks a CPU-only host; the module must then not query
    the device at all.
    """
    if capability is None:
        available = mock.patch.object(
            torch.cuda, "is_available", return_value=False
        )
        device_cap = mock.patch.object(
            torch.cuda,
            "get_device_capability",
            side_effect=AssertionError("CPU-only path must not query the device"),
        )
    else:
        available = mock.patch.object(
            torch.cuda, "is_available", return_value=True
        )
        device_cap = mock.patch.object(
            torch.cuda, "get_device_capability", return_value=capability
        )
    with available, device_cap:
        spec = importlib.util.spec_from_file_location(
            "_jit_registry_sm103_audit", _REGISTRY_PATH
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


def _registry(capability):
    return _load_registry_module(capability).get_registry()


def _gencode_targets(flags: list[str]) -> list[str]:
    return [
        flags[index + 1]
        for index, flag in enumerate(flags)
        if flag == "-gencode" and index + 1 < len(flags)
    ]


# ── Kernel classification, read from setup.py (the AOT source of truth).
# setup.py imports torch and resolves CUDA_HOME at module scope, so it is
# parsed with ast instead of being imported. ──


def _setup_name_sets() -> tuple[set[str], set[str]]:
    """(names in _sm90a_extensions, names in _SM103A_GENERIC_NAMES)."""
    tree = ast.parse(_SETUP_PATH.read_text())
    sm90a: set[str] = set()
    generic: set[str] = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        if target.id == "_sm90a_extensions":
            for call in ast.walk(node.value):
                if (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Name)
                    and call.func.id == "CUDAExtension"
                ):
                    keywords = {kw.arg: kw.value for kw in call.keywords}
                    sm90a.add(keywords["name"].value)
        elif target.id == "_SM103A_GENERIC_NAMES":
            for const in ast.walk(node.value):
                if isinstance(const, ast.Constant) and isinstance(const.value, str):
                    generic.add(const.value)
    assert sm90a, "setup.py has no _sm90a_extensions list"
    assert generic, "setup.py has no _SM103A_GENERIC_NAMES set"
    assert generic <= sm90a, (
        "every SM103 generic name must be a declared SM90a-lane extension"
    )
    return sm90a, generic


_SM90A_NAMES, _SM103A_GENERIC_NAMES = _setup_name_sets()

# Hopper-only = declared in setup.py's SM90a lane and not retargeted by its
# sm103a lane. Everything else in the registry is architecture-generic.
HOPPER_ONLY = frozenset(_SM90A_NAMES - _SM103A_GENERIC_NAMES)


def test_the_hopper_only_set_is_the_expected_wgmma_kernels():
    assert HOPPER_ONLY == {
        "batchgen_kernels.moe._C_expert_mxfp4_wgmma",
        "batchgen_kernels.moe._C_grouped_mxfp4_wgmma",
        "batchgen_kernels.moe._C_grouped_int4_wgmma",
        "batchgen_kernels.moe._C_single_expert_int4_wgmma",
        "batchgen_kernels.moe._C_fused_int4_wgmma_grouped",
        "batchgen_kernels.moe._C_fp8_blockwise_gemm",
        "batchgen_kernels.moe._C_marlin_transform",
        "batchgen_kernels.moe._C_routing_wgmma",
        "batchgen_kernels.moe._C_fp8_wgmma_grouped_gemm",
        "batchgen_kernels.moe._C_fp8_wgmma_quant_ops",
        "batchgen_kernels.attention._C_qkv_wgmma",
        "batchgen_kernels.attention._C_indexer_kv_proj_wgmma",
    }


@pytest.mark.parametrize("capability", SUPPORTED)
def test_hopper_only_kernels_keep_the_fixed_sm90a_declaration(capability):
    registry = _registry(capability)
    for name in HOPPER_ONLY:
        targets = _gencode_targets(registry[name]["nvcc_flags"])
        assert targets == [SM90A_TARGET], (name, capability, targets)


@pytest.mark.parametrize("capability", SUPPORTED)
def test_generic_extensions_compile_exactly_the_active_capability(capability):
    registry = _registry(capability)
    generic_names = set(registry) - HOPPER_ONLY
    assert _SM103A_GENERIC_NAMES <= generic_names, (
        "the registry's generic set must cover setup.py's SM103 generic names"
    )
    for name in sorted(generic_names):
        targets = _gencode_targets(registry[name]["nvcc_flags"])
        assert targets == [EXPECTED_TARGET[capability]], (name, capability, targets)


@pytest.mark.parametrize("capability", SUPPORTED)
def test_every_flag_list_declares_an_explicit_gencode(capability):
    for name, config in _registry(capability).items():
        assert _gencode_targets(config["nvcc_flags"]), (
            f"{name} has no explicit -gencode; torch would then inject its own "
            "arch flags from GPU detection / TORCH_CUDA_ARCH_LIST"
        )


def test_marlin_v3_macro_is_disabled_on_blackwell_only():
    assert MARLIN_V3_MACRO not in _registry(HOPPER)[MARLIN]["nvcc_flags"]
    for capability in (SM100, SM103, SM120):
        flags = _registry(capability)[MARLIN]["nvcc_flags"]
        assert flags.count(MARLIN_V3_MACRO) == 1, (capability, flags)


@pytest.mark.parametrize("capability", SUPPORTED)
def test_the_marlin_macro_never_leaks_into_other_extensions(capability):
    for name, config in _registry(capability).items():
        if name == MARLIN:
            continue
        assert MARLIN_V3_MACRO not in config["nvcc_flags"], name


@pytest.mark.parametrize("capability", SUPPORTED)
def test_no_ptx_embeds_and_no_arch_shorthand(capability):
    for name, config in _registry(capability).items():
        for flag in config["nvcc_flags"]:
            assert "code=compute_" not in flag, (name, flag)
            assert not flag.startswith("-arch"), (name, flag)


@pytest.mark.parametrize("capability", [(8, 0), (8, 9), (10, 1), (12, 1)])
def test_unsupported_capabilities_fail_fast_at_import(capability):
    with pytest.raises(RuntimeError, match="Unsupported CUDA compute capability"):
        _load_registry_module(capability)


def test_cpu_only_hosts_get_the_hopper_declarations():
    # Declaration tests run on CPU-only hosts; the runtime path always has a
    # CUDA device before JIT compilation.
    registry = _registry(None)
    for name, config in registry.items():
        assert _gencode_targets(config["nvcc_flags"]) == [SM90A_TARGET], name
    assert MARLIN_V3_MACRO not in registry[MARLIN]["nvcc_flags"]
