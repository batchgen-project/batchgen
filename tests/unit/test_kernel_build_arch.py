"""The kernel build architecture follows the visible GPUs.

Regression: a kernel rebuild on an 8x B300 node ran without BUILD_ARCH, took
the ``sm90a`` default and replaced the nine extensions B300 uses (the K3 KDA
decode among them) with Hopper-only images. They imported cleanly; the server
died at decode-graph capture with "no kernel image is available for execution
on the device".
"""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "_kernel_build_arch_under_test", ROOT / "batchgen_kernels" / "_build_arch.py")
build_arch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(build_arch)


@pytest.mark.parametrize("device, expected", [
    ("sm90a", "sm90a"), ("sm100", "sm100"), ("sm103a", "sm103a"), ("sm120", "sm120"),
])
def test_an_unset_build_arch_takes_the_visible_gpus(device, expected):
    assert build_arch.resolve_build_arch(None, device) == expected


def test_the_hopper_default_on_a_b300_node_is_refused_by_name():
    with pytest.raises(build_arch.BuildArchError, match="BUILD_ARCH=sm103a"):
        build_arch.resolve_build_arch("sm90a", "sm103a")


@pytest.mark.parametrize("requested, device", [
    ("all", "sm103a"), ("sm100", "sm103a"), ("sm103a", "sm100"),
])
def test_a_request_without_device_code_for_the_gpus_is_refused(requested, device):
    with pytest.raises(build_arch.BuildArchError, match="no device code"):
        build_arch.resolve_build_arch(requested, device)


@pytest.mark.parametrize("requested, device", [
    ("sm103a", "sm103a"), ("all", "sm90a"), ("all", "sm100"),
])
def test_a_request_that_covers_the_gpus_is_kept(requested, device):
    assert build_arch.resolve_build_arch(requested, device) == requested


def test_a_build_host_without_a_gpu_keeps_the_request_or_the_default():
    assert build_arch.resolve_build_arch(None, None) == "sm90a"
    assert build_arch.resolve_build_arch("sm103a", None) == "sm103a"


def test_an_unknown_request_is_refused():
    with pytest.raises(build_arch.BuildArchError, match="unsupported"):
        build_arch.resolve_build_arch("sm89", None)


def _fake_torch(capabilities):
    cuda = SimpleNamespace(
        is_available=lambda: bool(capabilities),
        device_count=lambda: len(capabilities),
        get_device_capability=lambda index: capabilities[index],
    )
    return SimpleNamespace(cuda=cuda)


def test_visible_b300_gpus_resolve_to_sm103a(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch([(10, 3)] * 8))
    assert build_arch.visible_device_build_arch() == "sm103a"


def test_no_visible_gpu_resolves_to_none(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch([]))
    assert build_arch.visible_device_build_arch() is None


def test_mixed_or_unknown_gpus_are_refused(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch([(9, 0), (10, 3)]))
    with pytest.raises(build_arch.BuildArchError, match="different"):
        build_arch.visible_device_build_arch()
    monkeypatch.setitem(sys.modules, "torch", _fake_torch([(8, 9)]))
    with pytest.raises(build_arch.BuildArchError, match="8.9"):
        build_arch.visible_device_build_arch()


def test_setup_uses_the_resolver():
    setup = (ROOT / "batchgen_kernels" / "setup.py").read_text()
    assert 'os.environ.get("BUILD_ARCH", "sm90a")' not in setup
    resolved = setup.index("_build_arch = resolve_from_environment()")
    assert resolved < setup.index('os.path.join(_this_dir, "_version.py")')
    assert 'os.environ["BUILD_ARCH"] = _build_arch' in setup
