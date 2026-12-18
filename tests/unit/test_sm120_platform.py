"""CPU checks for SM120 detection and explicit runtime contracts."""

import os
import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import batchgen_kernels
from batchgen.config.config import detect_gpu_arch
from batchgen.ops.attention.flashinfer_plan import is_blackwell
from batchgen.runtime import runtime_preflight as preflight


def test_sm120_detection(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (12, 0))
    assert detect_gpu_arch() == "blackwell"
    assert is_blackwell()
    assert batchgen_kernels.get_device_arch() == "sm120"


def test_sm120_requires_its_own_contract(monkeypatch):
    sm120 = preflight.RuntimeContract(modules=("flashinfer",))
    base = preflight.RuntimeContract(blackwell=preflight.RuntimeContract(), sm120=sm120)
    monkeypatch.setitem(preflight._CONTRACTS, "example", base)
    assert preflight._contract_for_capability("example", (12, 0)) is sm120
    assert preflight._decode_backend_for_capability((12, 0), 110) == "flashinfer"
    monkeypatch.setitem(preflight._CONTRACTS, "example", preflight.RuntimeContract(blackwell=base.blackwell))
    with pytest.raises(preflight.RuntimePreflightError, match="sm_120"):
        preflight._contract_for_capability("example", (12, 0))


def test_sm120_build_targets_only_portable_extensions():
    setup_path = Path(batchgen_kernels.__file__).with_name("setup.py")
    with (
        patch.dict(os.environ, BUILD_ARCH="sm120", CUDA_HOME="/unused"),
        patch.object(torch._C, "_GLIBCXX_USE_CXX11_ABI", True),
        patch("torch.utils.cpp_extension.CUDAExtension", SimpleNamespace),
        patch("setuptools.setup") as setup,
    ):
        runpy.run_path(str(setup_path))
    modules = setup.call_args.kwargs["ext_modules"]
    flags = {ext.name: ext.extra_compile_args["nvcc"] for ext in modules}
    assert "-DBATCHGEN_DISABLE_MARLIN_V3" in flags["batchgen_kernels.moe._C_marlin_grouped_gemm"]
    assert not any("wgmma" in name for name in flags)
    for name, args in flags.items():
        targets = [flag for flag in args if flag.startswith("arch=")]
        assert targets == ["arch=compute_120,code=sm_120"], name
