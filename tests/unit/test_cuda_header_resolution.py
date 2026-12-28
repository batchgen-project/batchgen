"""CUDA development headers must be reachable on an image that ships them only
as pip wheels.

Some container images ship Torch cu130 and the CUDA 13 headers under
<site-packages>/nvidia/cu13/include, while /usr/local/cuda/include has no
cusparse.h. Torch derives the compile-time CUDA root from the system path, so
before this resolver every translation unit that includes
ATen/cuda/CUDAContextLight.h failed on a missing cusparse.h."""

import os
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

builder = pytest.importorskip(
    "op_builder.builder", reason="op_builder imports torch"
)


def test_a_system_toolkit_with_headers_supplies_its_own_include(monkeypatch, tmp_path):
    # The host compiler of a CppExtension build gets no CUDA include from
    # Torch, so the resolver must hand back the toolkit's own directory, not
    # an empty list (otherwise core_engine .cpp units fail on cuda.h when
    # CUDA_HOME points at a non-default toolkit).
    include = tmp_path / "include"
    include.mkdir()
    (include / "cusparse.h").write_text("/* stub */\n")
    monkeypatch.setattr(
        "torch.utils.cpp_extension.CUDA_HOME", str(tmp_path), raising=False
    )
    assert builder.cuda_wheel_include_paths() == [str(include)]


def test_the_wheel_layout_is_used_when_the_toolkit_has_no_header(monkeypatch, tmp_path):
    import torch

    monkeypatch.setattr(
        "torch.utils.cpp_extension.CUDA_HOME", str(tmp_path), raising=False
    )
    if not getattr(torch.version, "cuda", None):
        pytest.skip("this environment's Torch is CPU-only, so there is no CUDA layout")
    site = pathlib.Path(os.path.dirname(os.path.dirname(os.path.abspath(torch.__file__))))
    wheel_include = site / "nvidia" / f"cu{torch.version.cuda.split('.')[0]}" / "include"
    if not wheel_include.is_dir():
        pytest.skip("this environment has no nvidia wheel include layout")
    paths = builder.cuda_wheel_include_paths()
    assert str(wheel_include) in paths


def test_require_cuda_headers_names_every_candidate_when_none_has_the_header(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        "torch.utils.cpp_extension.CUDA_HOME", str(tmp_path), raising=False
    )
    monkeypatch.setattr(builder, "cuda_wheel_include_paths", lambda: [])
    with pytest.raises(RuntimeError, match="no CUDA development headers found"):
        builder.require_cuda_headers("unit test")


def test_every_include_assembly_site_adds_the_wheel_paths():
    """Three sites assemble include_dirs (the C++ extension, the JIT load and
    the CUDA extension); a site that forgets the resolver fails only on an
    image without toolkit headers, which is exactly the hard case to debug."""
    source = (ROOT / "op_builder" / "builder.py").read_text()
    # definition + the loud check + four host-compiler argument sites. The
    # wheel includes go to the HOST compiler only: handing them to nvcc put a
    # different CUDA minor's headers ahead of the toolkit's own and its
    # generated stub failed with "__cudaLaunch was not declared".
    assert source.count("cuda_wheel_include_paths()") >= 5
    assert "] + cuda_wheel_include_paths()" not in source  # never in include_dirs


def test_the_resolver_has_exactly_one_definition():
    """The resolver lives in batchgen_kernels/_cuda_include.py and every reader
    imports it: op_builder had its own copy, so the kernels extensions (built
    by their own setup.py) still failed on cusparse.h after op_builder was
    fixed -- the same "one policy, several copies" defect as the Torch pin."""
    shared = (ROOT / "batchgen_kernels" / "_cuda_include.py").read_text()
    assert shared.count("def cuda_wheel_include_paths(") == 1
    assert shared.count("def require_cuda_headers(") == 1
    assert "import torch" in shared  # torch only, never a batchgen import
    for line in shared.splitlines():
        assert not line.startswith("from batchgen")
        assert not line.startswith("import batchgen")
    builder_source = (ROOT / "op_builder" / "builder.py").read_text()
    assert "def cuda_wheel_include_paths(" not in builder_source
    assert "_cuda_include import" in builder_source


def test_the_kernels_build_adds_the_wheel_paths_for_every_extension():
    """One seam in the kernels setup.py: ~30 CUDAExtension entries, and future
    ones, must all get the resolved include directories, so the fix cannot be
    a per-extension list that the next extension forgets."""
    setup_source = (ROOT / "batchgen_kernels" / "setup.py").read_text()
    assert "_cuda_include.cuda_wheel_include_paths()" in setup_source
    assert "_CUDA_WHEEL_INCLUDES" in setup_source
    build_ext = setup_source[setup_source.index("def build_extension(self, ext)"):]
    assert "ext.include_dirs.append(directory)" in build_ext


# --- the architecture list follows the active toolkit ------------------------ #
def test_the_arch_list_is_read_from_nvcc(monkeypatch):
    """CUDA 13 dropped Maxwell, Pascal and Volta, while the inherited default
    list starts at 6.0, so every .cu unit fails with "Unsupported gpu
    architecture 'compute_60'" on a CUDA 13 image without filtering."""
    import subprocess

    class _Out:
        stdout = "compute_75\ncompute_80\ncompute_90\ncompute_100\ncompute_103\n"

    monkeypatch.setattr(builder, "_NVCC_ARCHS", None, raising=False)
    monkeypatch.delattr(builder, "_NVCC_ARCHS", raising=False)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Out())
    archs = builder.nvcc_supported_compute_capabilities()
    assert archs == ("7.5", "8.0", "9.0", "10.0", "10.3")
    assert "6.0" not in archs


def test_an_unreachable_nvcc_disables_filtering(monkeypatch):
    import subprocess

    monkeypatch.delattr(builder, "_NVCC_ARCHS", raising=False)
    def _boom(*a, **k):
        raise OSError("no nvcc here")
    monkeypatch.setattr(subprocess, "run", _boom)
    assert builder.nvcc_supported_compute_capabilities() == ()


def test_the_filter_is_wired_into_the_arch_arguments():
    source = (ROOT / "op_builder" / "builder.py").read_text()
    assert "nvcc_supported_compute_capabilities()" in source
    # An explicit request for an unsupported arch must raise, not be dropped.
    assert "this CUDA toolkit cannot build" in source


def test_a_defaulted_arch_is_dropped_but_a_requested_one_raises():
    """The distinction that broke the first attempt: the inherited DEFAULT list
    must be prunable, while an arch the caller or the environment actually asked
    for must raise, because dropping it would build something else."""
    source = (ROOT / "op_builder" / "builder.py").read_text()
    assert "requested_explicitly" in source
    assert "cross_compile_archs is not None" in source
