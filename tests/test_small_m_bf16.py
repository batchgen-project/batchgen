"""Unit and contract tests for small-M BF16 GEMM dispatch."""

from __future__ import annotations

import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from batchgen.ops.gemm import small_m_bf16 as sm


@pytest.fixture
def cold_cache(monkeypatch, tmp_path):
    flashinfer = ModuleType("flashinfer")
    flashinfer.__version__ = "0.6.0"
    monkeypatch.setitem(sys.modules, "flashinfer", flashinfer)
    monkeypatch.setattr(sm, "_COLD_L2_CACHE_DIRS", {})
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    capability = Mock(return_value=(10, 0))
    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    cleanup = Mock()
    monkeypatch.setattr(sm.atexit, "register", cleanup)
    return flashinfer, capability, cleanup


@pytest.mark.parametrize("cache_home", ["override", "unset", "empty"])
def test_cold_l2_cache_persists_across_worker_restarts(
    monkeypatch, tmp_path, cold_cache, cache_home
):
    _, capability, cleanup = cold_cache
    default_root = tmp_path / "default-cache"
    expanduser = Mock(return_value=str(default_root))
    monkeypatch.setattr(sm.os.path, "expanduser", expanduser)
    if cache_home == "unset":
        monkeypatch.delenv("XDG_CACHE_HOME")
    elif cache_home == "empty":
        monkeypatch.setenv("XDG_CACHE_HOME", "")
    root = tmp_path / "xdg" if cache_home == "override" else default_root
    expected = root / "batchgen" / "small_m_bf16_cold_l2" / "sm100_0.6.0"
    temporary = Mock(side_effect=AssertionError("persistent cache should be writable"))
    monkeypatch.setattr(sm.tempfile, "mkdtemp", temporary)
    device = torch.device("cuda", 1)
    assert sm._get_cold_l2_cache_dir(device) == str(expected)
    capability.assert_called_once_with(device)
    if cache_home == "override":
        expanduser.assert_not_called()
    else:
        expanduser.assert_called_once_with("~/.cache")
    assert expected.is_dir() and list(expected.iterdir()) == []
    marker = expected / "tactic.json"
    marker.write_text("cached tactic")
    # A new worker has no process-local memoization but reuses disk entries.
    sm._COLD_L2_CACHE_DIRS.clear()
    assert sm._get_cold_l2_cache_dir(device) == str(expected)
    assert marker.read_text() == "cached tactic"
    assert list(expected.iterdir()) == [marker]
    cleanup.assert_not_called()
    temporary.assert_not_called()


def test_cold_l2_cache_separates_device_capability_and_version(cold_cache):
    flashinfer, capability, cleanup = cold_cache
    first = sm._get_cold_l2_cache_dir(torch.device("cuda", 0))
    assert sm._get_cold_l2_cache_dir(torch.device("cuda", 1)) == first
    capability.return_value = (10, 3)
    second = sm._get_cold_l2_cache_dir(torch.device("cuda", 2))
    assert Path(second).name == "sm103_0.6.0" and second != first
    flashinfer.__version__ = "0.6.1"
    third = sm._get_cold_l2_cache_dir(torch.device("cuda", 2))
    assert Path(third).name == "sm103_0.6.1" and third != second
    cleanup.assert_not_called()


@pytest.mark.parametrize("failure", ["mkdir", "probe"])
def test_cold_l2_cache_unwritable_warns_and_cleans_only_temporary(
    monkeypatch, tmp_path, cold_cache, caplog, failure
):
    _, _, cleanup = cold_cache
    persistent = tmp_path / "xdg" / "batchgen" / "small_m_bf16_cold_l2" / "sm100_0.6.0"
    if failure == "mkdir":
        monkeypatch.setattr(sm.os, "makedirs", Mock(side_effect=PermissionError("read only")))
    else:
        persistent.mkdir(parents=True)
        monkeypatch.setattr(
            sm.tempfile, "NamedTemporaryFile", Mock(side_effect=PermissionError("write denied"))
        )
    temporary = Mock(wraps=sm.tempfile.mkdtemp)
    monkeypatch.setattr(sm.tempfile, "mkdtemp", temporary)
    with caplog.at_level("WARNING", logger=sm.logger.name):
        path = sm._get_cold_l2_cache_dir(torch.device("cuda", 0))
        assert sm._get_cold_l2_cache_dir(torch.device("cuda", 0)) == path
    try:
        assert Path(path).is_dir() and path != str(persistent)
        temporary.assert_called_once_with(prefix="batchgen_fi_small_m_bf16_")
        cleanup.assert_called_once_with(sm.shutil.rmtree, path, ignore_errors=True)
        warnings = [r for r in caplog.records if r.name == sm.logger.name]
        assert len(warnings) == 1 and warnings[0].levelname == "WARNING"
        assert str(persistent) in warnings[0].message and path in warnings[0].message
        assert "falling back to temporary cache" in warnings[0].message
    finally:
        sm.shutil.rmtree(path, ignore_errors=True)
    if failure == "probe":
        assert persistent.is_dir()


@pytest.mark.parametrize("m,group", [
    (1, 0), (4, 0), (5, 1), (8, 1), (9, 2), (16, 2), (17, 3), (32, 3), (33, 4), (64, 4),
    (65, 5), (128, 5), (129, 6), (256, 6),
])
@pytest.mark.parametrize("n,k,backends", [
    (2112, 7168, ("cute-dsl", "cute-dsl", "cute-dsl", "cute-dsl", "cute-dsl", "cute-dsl", "cute-dsl")),
    (2496, 7168, ("cute-dsl", "cute-dsl", "cute-dsl", "cute-dsl", "tgv", "cute-dsl", None)),
    (2880, 7168, ("cute-dsl", "cute-dsl", "cute-dsl", "cute-dsl", "tgv", "cublaslt", None)),
    (3776, 7168, ("cute-dsl", "cute-dsl", "cute-dsl", "cute-dsl", "tgv", "cublaslt", "cublaslt")),
    (3808, 7168, ("cute-dsl", "cute-dsl", "cute-dsl", "cute-dsl", "tgv", None, "tgv")),
    (6160, 7168, ("cute-dsl", "cute-dsl", "cute-dsl", "tgv", "tgv", "cute-dsl", "cublaslt")),
    (6288, 7168, ("cute-dsl", "cute-dsl", "cute-dsl", "tgv", "tgv", "cute-dsl", "cublaslt")),
    (7168, 4224, ("cute-dsl", "cute-dsl", None, None, None, None, None)),
    (7168, 1536, ("cute-dsl", "cute-dsl", "cute-dsl", "tgv", "tgv", None, "cublaslt")),
    (6400, 1536, ("cute-dsl", "cute-dsl", "cute-dsl", "tgv", "tgv", None, "cublaslt")),
    (2048, 1536, ("cute-dsl", "cute-dsl", "cute-dsl", "cute-dsl", "tgv", None, None)),
    (2560, 1536, ("cute-dsl", "cute-dsl", "cute-dsl", None, None, None, None)),
    (7168, 768, ("cute-dsl", "cute-dsl", "cute-dsl", "tgv", "tgv", None, None)),
    (7168, 1024, ("cute-dsl", "cute-dsl", "cute-dsl", "tgv", None, "cublaslt", None)),
    (7168, 2048, ("cute-dsl", "cute-dsl", None, "tgv", "cute-dsl", None, None)),
    (896, 3584, ("cute-dsl", "cute-dsl", "cute-dsl", "cute-dsl", "tgv", "tgv", "cublaslt")),
    (7168, 384, ("cute-dsl", "cute-dsl", None, None, None, None, None)),
    (128, 7168, ("cute-dsl", "cute-dsl", "cute-dsl", "cute-dsl", "cute-dsl", "cublaslt", "cute-dsl")),
    (1536, 128, ("cute-dsl", "cute-dsl", "cute-dsl", "cute-dsl", "cute-dsl", "cute-dsl", "cute-dsl")),
    (8448, 7168, ("cute-dsl", "cute-dsl", "cute-dsl", "tgv", "tgv", "cute-dsl", "cublaslt")),
    (20480, 7168, ("cute-dsl", None, "cute-dsl", "cublaslt", "tgv", "cute-dsl", "cublaslt")),
    (7168, 448, (None, None, None, None, None, None, None)),
])

def test_calibrated_backends(monkeypatch, m, group, n, k, backends):
    device = torch.device("cuda", 1)
    monkeypatch.setattr(sm, "small_m_bf16_available", lambda d: d == device)
    expected = backends[group]
    assert sm.select_small_m_bf16_backend(m, n, k, device) == expected
    assert sm.use_small_m_bf16(m, n, k, device) == (expected is not None)


@pytest.mark.parametrize("m,n,k,expected", [
    # The first two buckets use weight-size limits only.
    (4, 20480, 8192, "cute-dsl"), (4, 20496, 8192, None),
    (5, 8192, 8192, "cute-dsl"), (8, 8208, 8192, None),
    (4, 6384, 1536, "cute-dsl"), (4, 6400, 1536, "cute-dsl"),
    (4, 131072, 1536, None), (5, 6400, 1536, "cute-dsl"),
    # Exact K matches and N endpoints in the next two buckets.
    (16, 6144, 7168, None), (16, 6160, 7168, "cute-dsl"), (16, 6160, 7040, None),
    (16, 2480, 7168, "cute-dsl"), (16, 2496, 7168, "cute-dsl"),
    (16, 3072, 7168, "cute-dsl"), (16, 4096, 7168, "cute-dsl"),
    (16, 6384, 1536, None), (16, 6400, 1536, "cute-dsl"),
    (16, 4096, 3584, "cute-dsl"), (16, 4112, 3584, None), (16, 4096, 3456, None),
    (16, 7168, 768, "cute-dsl"), (16, 7152, 768, None), (16, 7184, 768, None),
    (16, 2560, 1536, "cute-dsl"), (16, 2576, 1536, None),
    (32, 6144, 7168, None), (32, 6160, 7168, "tgv"),
    (32, 6384, 1536, None), (32, 6400, 1536, "tgv"),
    (32, 7168, 768, "tgv"), (32, 7152, 768, None),
    (32, 4096, 7168, "cute-dsl"), (32, 4112, 7168, None),
    (32, 1024, 3584, "cute-dsl"), (32, 1040, 3584, None),
    (32, 1024, 512, "cute-dsl"), (32, 1040, 512, None), (32, 1024, 640, None),
    (32, 1536, 1536, "cute-dsl"),
    # Cold-L2 calibrated dispatch across middle and wide projections.
    (64, 2240, 7168, "cute-dsl"), (64, 2256, 7168, None), (64, 2480, 7168, None),
    (64, 2496, 7168, "tgv"), (64, 4096, 7168, "tgv"), (64, 4112, 7168, None),
    (64, 6144, 7168, None), (64, 6160, 7168, "tgv"),
    (64, 1024, 3584, "tgv"), (64, 1040, 3584, None),
    (64, 6384, 1536, None), (64, 6400, 1536, "tgv"),
    (64, 256, 7168, "cute-dsl"),
    (64, 7168, 768, "tgv"), (64, 7184, 768, None),
    (64, 7168, 1024, None), (64, 7168, 2048, "cute-dsl"),
    (64, 7152, 1024, None), (64, 7184, 2048, None), (64, 2048, 128, "cute-dsl"),
    (64, 2064, 128, None),
    # M=128 selects TGV on front projections, cuBLASLt on wide shapes, and CuTe DSL on narrow shapes.
    (128, 1024, 3584, "tgv"), (128, 1040, 3584, None),
    (128, 2480, 7168, None), (128, 2496, 7168, "cute-dsl"),
    (128, 2880, 7168, "cublaslt"), (128, 3072, 7168, "cublaslt"), (128, 3088, 7168, None),
    (128, 7168, 1024, "cublaslt"), (128, 7168, 1536, None),
    (128, 7152, 1024, None), (128, 6384, 1536, None), (128, 7168, 2048, None),
    (128, 2048, 7168, "tgv"), (128, 2240, 7168, "cute-dsl"), (128, 2256, 7168, None),
    (128, 2048, 128, "cute-dsl"), (128, 2064, 128, None),
    # The final bucket selects cuBLASLt for wide projections.
    (256, 1024, 3584, "cublaslt"), (256, 1040, 3584, None),
    (256, 7168, 896, "cublaslt"),
    (256, 6144, 7168, None), (256, 6160, 7168, "cublaslt"),
    (256, 3760, 7168, None), (256, 3776, 7168, "cublaslt"), (256, 3808, 7168, "tgv"), (256, 3824, 7168, None),
    (256, 2240, 7168, "cute-dsl"), (256, 2256, 7168, None),
    (256, 6384, 1536, None), (256, 6400, 1536, "cublaslt"), (256, 6416, 1536, "cublaslt"),
    (256, 2048, 128, "cute-dsl"), (256, 2064, 128, None),
    (257, 2048, 128, None), (0, 16, 128, None), (-1, 16, 128, None),
    (1, 0, 128, None), (1, -16, 128, None), (1, 15, 128, None),
    (1, 16, 64, None), (1, 16, 192, None),
])

def test_crossover_envelope_boundaries(monkeypatch, m, n, k, expected):
    monkeypatch.setattr(sm, "small_m_bf16_available", lambda device=None: True)
    assert sm.select_small_m_bf16_backend(m, n, k) == expected
    assert sm.use_small_m_bf16(m, n, k) == (expected is not None)


@pytest.mark.parametrize("with_out", [False, True])
@pytest.mark.parametrize("m,n,k,expected", [
    (1, 6400, 1536, "cute-dsl"),
    (8, 7168, 1536, "cute-dsl"),
    (16, 2880, 7168, "cute-dsl"),
    (16, 7168, 768, "cute-dsl"),
    (32, 7168, 768, "tgv"),
    (64, 7168, 1536, "tgv"),
    (64, 7168, 448, None),
    (128, 7168, 1024, "cublaslt"),
    (128, 7168, 1536, None),
    (128, 6400, 1536, None),
    (128, 2880, 7168, "cublaslt"),
    (256, 1536, 128, "cute-dsl"),
    (256, 6160, 7168, "cublaslt"),
    (256, 896, 3584, "cublaslt"),
    (257, 1536, 128, None),
])

def test_linear_backend_and_output(monkeypatch, m, n, k, expected, with_out):
    # Exercise the call contract on CPU as well as on supported CUDA devices.
    native = sm.small_m_bf16_available()
    device = torch.device("cuda" if native else "cpu")
    rng = torch.Generator(device=device).manual_seed(42)
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device, generator=rng) * 0.125
    weight = torch.randn(n, k, dtype=torch.bfloat16, device=device, generator=rng) * 0.125
    out = torch.empty(m, n, dtype=torch.bfloat16, device=device) if with_out else None
    ref = F.linear(x, weight)
    calls = []
    mm_bf16 = sm._get_mm_bf16()

    def record_call(a, b, *, out, backend, pdl):
        assert a is x
        assert b.data_ptr() == weight.data_ptr() and b.stride() == weight.t().stride()
        calls.append((backend, pdl))
        if native:
            return mm_bf16(a, b, out=out, backend=backend, pdl=pdl)
        return torch.mm(a, b, out=out)

    if not native:
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
        monkeypatch.setattr(sm, "small_m_bf16_available", lambda device=None: True)
    monkeypatch.setattr(sm, "_get_mm_bf16", lambda: record_call)
    got = sm.small_m_bf16_linear(x, weight, out=out)
    assert calls == ([(expected, expected in ("cute-dsl", "tgv"))] if expected else [])
    if with_out:
        assert got is out
    assert got.dtype == torch.bfloat16
    assert (got.float() - ref.float()).abs().max().item() < 0.1


def test_cpu_fallback_matches_linear_and_mm():
    x = torch.randn(4, 128, dtype=torch.bfloat16)
    w = torch.randn(64, 128, dtype=torch.bfloat16)

    got = sm.small_m_bf16_linear(x, w)
    ref = F.linear(x, w)
    assert torch.equal(got, ref)

    out = torch.empty(4, 64, dtype=torch.bfloat16)
    got_out = sm.small_m_bf16_linear(x, w, out=out)
    assert got_out.data_ptr() == out.data_ptr()
    assert torch.equal(got_out, torch.mm(x, w.t()))


@contextmanager
def _forbid_fallback_detours(monkeypatch):
    """Fail if the out= fallback touches F.linear, allocates, or copies."""
    mm_calls = []
    real_mm = torch.mm

    def spy_mm(a, b, *, out=None):
        mm_calls.append((a, b, out))
        return real_mm(a, b, out=out)

    monkeypatch.setattr(torch, "mm", spy_mm)
    monkeypatch.setattr(
        sm.F, "linear", Mock(side_effect=AssertionError("out= fallback must not use F.linear"))
    )
    monkeypatch.setattr(
        torch, "empty", Mock(side_effect=AssertionError("out= fallback must not allocate"))
    )
    monkeypatch.setattr(
        torch.Tensor, "copy_", Mock(side_effect=AssertionError("out= fallback must not copy"))
    )
    yield mm_calls


def test_out_fallback_calls_torch_mm_directly_and_preserves_strided_x(monkeypatch):
    base = torch.randn(8, 256, dtype=torch.bfloat16)
    x = base[:, ::2]  # non-contiguous [8, 128] view
    assert not x.is_contiguous()
    w = torch.randn(64, 128, dtype=torch.bfloat16)
    out = torch.empty(8, 64, dtype=torch.bfloat16)
    ref = torch.mm(x.contiguous(), w.t())
    with _forbid_fallback_detours(monkeypatch) as mm_calls:
        got = sm.small_m_bf16_linear(x, w, out=out)
    assert got is out
    [(a, b, mm_out)] = mm_calls
    assert a is x and a.stride() == x.stride() and not a.is_contiguous()
    assert b.data_ptr() == w.data_ptr() and b.stride() == w.t().stride()
    assert mm_out is out
    assert torch.equal(got, ref)


def test_out_fallback_on_deselected_shape_uses_torch_mm(monkeypatch):
    # (16, 7168, 384) is inside the alignment guard but excluded by the selector,
    # so even a backend-capable device must take the direct torch.mm out= path.
    x = torch.randn(16, 384, dtype=torch.bfloat16)
    w = torch.randn(7168, 384, dtype=torch.bfloat16)
    out = torch.zeros(16, 7168, dtype=torch.bfloat16)
    ref = torch.mm(x, w.t())
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(sm, "small_m_bf16_available", lambda device=None: True)
    monkeypatch.setattr(
        sm, "_get_mm_bf16",
        lambda: Mock(side_effect=AssertionError("deselected shape must not use mm_bf16")),
    )
    with _forbid_fallback_detours(monkeypatch) as mm_calls:
        got = sm.small_m_bf16_linear(x, w, out=out)
    assert got is out
    [(a, b, mm_out)] = mm_calls
    assert a is x and mm_out is out
    assert torch.equal(got, ref)


@pytest.mark.parametrize("shape", [(1, 1536, 7168), (1, 6400, 1536), (128, 7168, 1024)])
def test_unavailable_device_never_uses_small_m(monkeypatch, shape):
    monkeypatch.setattr(sm, "_get_mm_bf16", lambda: None)
    assert sm.small_m_bf16_available(torch.device("cpu")) is False
    assert sm.select_small_m_bf16_backend(*shape, torch.device("cpu")) is None
    assert sm.use_small_m_bf16(*shape, torch.device("cpu")) is False
    assert sm.prewarm_small_m_bf16([shape], torch.device("cpu")) == 0


def test_all_calibrated_backends_are_selected(monkeypatch):
    monkeypatch.setattr(sm, "small_m_bf16_available", lambda device=None: True)
    selected = {
        sm.select_small_m_bf16_backend(m, n, k)
        for m in range(1, 258)
        for n in (16, 576, 896, 1024, 2112, 4096, 6288, 7168, 8448, 20480)
        for k in (128, 384, 512, 768, 1536, 2560, 3584, 4224, 7168, 8192)
    }
    assert selected == {None, "cute-dsl", "tgv", "cublaslt"}


@pytest.mark.parametrize("has_autotuner", [True, False])
def test_prewarm_deduplicates_filters_and_autotunes_shapes(monkeypatch, has_autotuner):
    calls = []
    tuning = False

    @contextmanager
    def autotune(enabled):
        nonlocal tuning
        tuning = enabled
        try:
            yield
        finally:
            tuning = False

    def record_call(x, wt, *, out, backend, pdl):
        m, k = x.shape
        assert wt.shape[0] == k and wt.stride() == (1, k)
        assert out.shape == (m, wt.shape[1])
        assert pdl == (backend in ("cute-dsl", "tgv"))
        calls.append(((m, wt.shape[1], k), backend, tuning))
        return out

    tuner = ModuleType("flashinfer.autotuner")
    tuner.autotune = autotune
    monkeypatch.setitem(sys.modules, "flashinfer.autotune_cache", None)
    monkeypatch.setitem(sys.modules, "flashinfer.autotuner", tuner if has_autotuner else None)
    monkeypatch.setattr(sm, "small_m_bf16_available", lambda device=None: True)
    monkeypatch.setattr(sm, "_get_mm_bf16", lambda: record_call)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    expected = [
        ((1, 2032, 4096), "cute-dsl", True),
        ((1, 6400, 1536), "cute-dsl", True),
        ((4, 20480, 8192), "cute-dsl", True),
        ((8, 6288, 7168), "cute-dsl", True),
        ((16, 2880, 7168), "cute-dsl", True),
        ((16, 6400, 1536), "cute-dsl", True),
        ((16, 7168, 1024), "cute-dsl", True),
        ((32, 7168, 1024), "tgv", True),
        ((32, 2048, 1536), "cute-dsl", True),
        ((32, 2112, 7168), "cute-dsl", True),
        ((32, 7168, 768), "tgv", True),
        ((64, 2112, 7168), "cute-dsl", True),
        ((64, 7168, 768), "tgv", True),
        ((64, 3776, 7168), "tgv", True),
        ((64, 2048, 1536), "tgv", True),
        ((128, 7168, 1024), "cublaslt", True),
        ((128, 2880, 7168), "cublaslt", True),
        ((128, 896, 3584), "tgv", True),
        ((256, 1536, 128), "cute-dsl", True),
        ((256, 6160, 7168), "cublaslt", True),
        ((256, 896, 3584), "cublaslt", True),
    ]
    shapes = [shape for shape, _, _ in expected]
    shapes.extend(shapes)
    shapes.extend([
        (0, 16, 128), (8, 9472, 7168), (16, 6384, 1536), (32, 2048, 4096),
        (64, 7168, 448), (64, 7168, 1024), (64, 2064, 128), (128, 6384, 1536),
        (128, 3088, 7168), (128, 7168, 2048), (256, 1024, 512), (257, 6160, 7168),
    ])
    warmed = sm.prewarm_small_m_bf16(shapes, torch.device("meta"))
    assert warmed == len(expected)
    assert calls == [(shape, backend, tune and has_autotuner) for shape, backend, tune in expected]


@pytest.mark.parametrize("shape,backend", [
    ((1, 6288, 7168), "cute-dsl"),
    ((1, 6400, 1536), "cute-dsl"),
    ((8, 6288, 7168), "cute-dsl"),
    ((16, 2880, 7168), "cute-dsl"),
    ((16, 6288, 7168), "cute-dsl"),
    ((32, 896, 3584), "cute-dsl"),
    ((64, 896, 3584), "tgv"),
    ((128, 7168, 1024), "cublaslt"),
    ((256, 6160, 7168), "cublaslt"),
    ((256, 1536, 128), "cute-dsl"),
])
def test_prewarm_uses_cold_l2_and_restores_process_group(monkeypatch, shape, backend):
    events = []
    pg_sentinel = object()
    prev_pg_sentinel = object()
    active_pg = prev_pg_sentinel
    cache_dir = Mock(return_value="cold-l2-cache")
    monkeypatch.setattr(sm, "_get_cold_l2_cache_dir", cache_dir)

    class _Policy:
        def __init__(self, *, cold_l2=None):
            self.cold_l2 = cold_l2

    @contextmanager
    def _autotune_v2(*, mode, persistent_cache, cache_root, measurement_policy):
        assert cache_root == "cold-l2-cache"
        events.append(("v2_enter", mode, persistent_cache, bool(cache_root), measurement_policy.cold_l2))
        try:
            yield
        finally:
            events.append(("v2_exit",))

    def _get_pg():
        return active_pg

    def _set_pg(pg):
        nonlocal active_pg
        events.append(("set_pg", pg))
        active_pg = pg

    def _record_call(x, wt, *, out, backend, pdl):
        assert active_pg is pg_sentinel
        events.append(("call", (x.shape[0], wt.shape[1], x.shape[1]), backend, pdl))
        return out

    cache_mod = ModuleType("flashinfer.autotune_cache")
    cache_mod.MeasurementPolicy = _Policy
    cache_mod.autotune_v2 = _autotune_v2
    tuner_mod = ModuleType("flashinfer.autotuner")
    tuner_mod.autotune = lambda enabled: nullcontext()
    tuner_mod.get_autotune_process_group = _get_pg
    tuner_mod.set_autotune_process_group = _set_pg
    monkeypatch.setitem(sys.modules, "flashinfer.autotune_cache", cache_mod)
    monkeypatch.setitem(sys.modules, "flashinfer.autotuner", tuner_mod)
    monkeypatch.setattr(sm, "small_m_bf16_available", lambda device=None: True)
    monkeypatch.setattr(sm, "_get_mm_bf16", lambda: _record_call)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)

    def gather_shapes(out_list, rank_shapes, group):
        assert group is pg_sentinel
        assert rank_shapes == [(*shape, backend)]
        assert active_pg is prev_pg_sentinel
        out_list[:] = [rank_shapes, rank_shapes]

    gather = Mock(side_effect=gather_shapes)
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)

    warmed = sm.prewarm_small_m_bf16(
        [shape], torch.device("meta"), process_group=pg_sentinel
    )
    assert warmed == 1
    gather.assert_called_once()
    cache_dir.assert_called_once_with(torch.device("meta"))
    assert active_pg is prev_pg_sentinel
    assert events[1:-1] == [
        ("v2_enter", "tune", True, True, True),
        ("call", shape, backend, backend in ("cute-dsl", "tgv")),
        ("v2_exit",),
    ]
    assert events[0] == ("set_pg", pg_sentinel)
    assert events[-1] == ("set_pg", prev_pg_sentinel)


def test_prewarm_fails_fast_when_process_group_api_missing(monkeypatch):
    tuner = ModuleType("flashinfer.autotuner")
    tuner.autotune = lambda enabled: nullcontext()
    monkeypatch.setitem(sys.modules, "flashinfer.autotune_cache", None)
    monkeypatch.setitem(sys.modules, "flashinfer.autotuner", tuner)
    monkeypatch.setattr(sm, "small_m_bf16_available", lambda device=None: True)
    with pytest.raises(RuntimeError, match="set_autotune_process_group"):
        sm.prewarm_small_m_bf16(
            [(1, 6288, 7168)], torch.device("meta"), process_group=object()
        )


def test_prewarm_logs_warning_when_cold_l2_fallback_occurs(monkeypatch, caplog):
    tuner = ModuleType("flashinfer.autotuner")
    tuner.autotune = lambda enabled: nullcontext()
    monkeypatch.setitem(sys.modules, "flashinfer.autotune_cache", None)
    monkeypatch.setitem(sys.modules, "flashinfer.autotuner", tuner)
    monkeypatch.setattr(sm, "small_m_bf16_available", lambda device=None: True)
    monkeypatch.setattr(sm, "_get_mm_bf16", lambda: (lambda x, wt, *, out, backend, pdl: out))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    with caplog.at_level("WARNING", logger=sm.logger.name):
        sm.prewarm_small_m_bf16([(1, 6288, 7168)], torch.device("meta"))
    assert any("MeasurementPolicy(cold_l2=True) unavailable" in r.message for r in caplog.records)


@pytest.mark.parametrize("shape", [(1, 6288, 7168), (1, 6400, 1536), (128, 7168, 1024)])
def test_prewarm_fails_fast_on_cross_rank_shape_mismatch(monkeypatch, shape):
    pg_sentinel = object()
    cache_mod = ModuleType("flashinfer.autotune_cache")
    cache_mod.MeasurementPolicy = lambda *, cold_l2=None: object()
    cache_mod.autotune_v2 = lambda **kw: nullcontext()
    tuner_mod = ModuleType("flashinfer.autotuner")
    tuner_mod.autotune = lambda enabled: nullcontext()
    tuner_mod.get_autotune_process_group = lambda: None
    tuner_mod.set_autotune_process_group = lambda pg: None
    monkeypatch.setitem(sys.modules, "flashinfer.autotune_cache", cache_mod)
    monkeypatch.setitem(sys.modules, "flashinfer.autotuner", tuner_mod)
    monkeypatch.setattr(sm, "small_m_bf16_available", lambda device=None: True)
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)

    def _fake_gather(out_list, obj, group=None):
        out_list[0] = obj
        out_list[1] = []

    monkeypatch.setattr(torch.distributed, "all_gather_object", _fake_gather)
    with pytest.raises(RuntimeError, match="shape mismatch across ranks"):
        sm.prewarm_small_m_bf16(
            [shape], torch.device("meta"), process_group=pg_sentinel
        )
