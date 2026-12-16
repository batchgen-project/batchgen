"""V4.1 decode dispatch contracts and CUDA parity for HC and block FP8."""

import ast
from pathlib import Path

import pytest
import torch

MODULE_CONTRACT = {
    "purpose": "Check V4.1 dense FP8 and shifted HC dispatch and parity.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.models.deepseek.deepseekv41_flash.serving_csa2",
        "batchgen.models.deepseek.deepseekv41_flash.serving_hc",
        "batchgen.models.deepseek.deepseekv41_flash.serving_mxfp8",
        "batchgen_kernels.triton.dsv41_hc",
        "batchgen_kernels.triton.dsv41_mxfp8",
    ),
}

_ROOT = Path(__file__).resolve().parents[2] / "batchgen_kernels" / "triton"
_SHAPES = (
    (1792, 5120),
    (576, 5120),
    (5120, 1024),
    (32768, 1536),
    (4608, 5120),
    (1280, 5120),
    (32768, 1280),
    (512, 5120),
    (5120, 8192),
    (4096, 1280),
    (2304, 5120),
    (5120, 2304),
    (25600, 6144),
)
_BATCHES = (0, 1, 2, 4, 8, 16, 32, 64, 128, 512)
_CUDA = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


def _dispatch(module, name):
    # Load just the pure Python selector on hosts without Triton.
    path = _ROOT / f"dsv41_{module}.py"
    tree = ast.parse(path.read_text())
    tree.body = [
        fn
        for fn in tree.body
        if isinstance(fn, ast.FunctionDef) and fn.name == name
    ]
    namespace = {}
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace[name]


@pytest.mark.parametrize("module", ["hc", "mxfp8"])
def test_module_contract(module):
    source = (_ROOT / f"dsv41_{module}.py").read_text()
    private = "hp" + "c"
    assert private not in source.lower()
    assert private not in Path(__file__).read_text().lower()
    tree = ast.parse(source)
    contract = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]) == "MODULE_CONTRACT"
    )
    assert contract["purpose"]
    assert contract["state_lifetime"] == "stateless"
    assert contract["owned_mutable_state"] == ()
    assert contract["allowed_collaborators"] == (
        () if module == "hc" else ("batchgen_kernels.triton.ue8m0",)
    )
    forbidden = {
        "item", "cpu", "tolist", "numpy", "nonzero", "synchronize", "atomic_add"
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(a.name.split(".")[0] != "batchgen" for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "batchgen"
        elif isinstance(node, ast.Call) and isinstance(
            node.func, ast.Attribute
        ):
            assert node.func.attr not in forbidden
        elif isinstance(node, ast.FunctionDef) and any(
            ast.unparse(d) == "triton.jit" for d in node.decorator_list
        ):
            for part in ast.walk(node):
                assert not isinstance(
                    part,
                    (
                        ast.Try,
                        ast.With,
                        ast.Lambda,
                        ast.comprehension,
                        ast.Import,
                        ast.ImportFrom,
                        ast.Yield,
                        ast.Await,
                    ),
                )
                if isinstance(part, ast.Slice):
                    assert part.step is None
                if isinstance(part, ast.Call):
                    func = ast.unparse(part.func)
                    assert not func.startswith(("torch.", "math."))


def test_hc_dispatch():
    select = _dispatch("hc", "_hc_mixes_split_k")
    for split, batches in (
        (1, (0,)),
        (64, (1, 2, 4)),
        (32, (5, 8, 9, 16, 17, 32)),
        (16, (33, 64)),
        (8, (65, 128, 512)),
    ):
        for m in batches:
            assert select(m) == split
        assert 20480 % split == 0


@pytest.mark.parametrize("n,k", (*_SHAPES, (96, 96), (160, 160), (32, 32)))
def test_fp8_dispatch(n, k):
    select = _dispatch("mxfp8", "_select_fp8_gemm_config")
    for m in (*range(17), 17, 32, 33, 64, 65, 128, 512):
        mode, bm, bn, split, warps, stages = select(m, n, k)
        assert split in (1, 2, 4, 8, 16) and split <= k // 32
        assert warps == 4
        if m == 1 and n >= 512 and k % 128 == 0:
            assert (mode, bm, bn, stages) == ("gemv", 1, 64, 3)
            assert split <= min(16, k // 128)
            if (n, k) == (5120, 1024):
                assert split == 8
            else:
                assert (n // 64) * split >= 128 or 2 * split > min(16, k // 128)
                assert split == 1 or (n // 64) * (split // 2) < 128
            continue
        assert stages == (4 if k >= 128 else 2)
        if not m:
            assert split == 1
            continue
        pinned = {
            (1792, 5120): (64, 16),
            (576, 5120): (64, 16),
            (512, 5120): (128, 16),
            (5120, 8192): (128, 16),
            (4608, 5120): (128, 16),
            (2304, 5120): (128, 16),
            (5120, 2304): (128, 16 if m <= 8 else 8),
        }
        if m <= 16 and (n, k) in pinned:
            assert (mode, bm, bn, split) == ("gemm", 16, *pinned[n, k])
            continue
        if m <= 16:
            assert (mode, bm, bn) == ("gemm", 16, 64)
            limit, target = 16, 256
        elif m <= 64:
            assert mode == "gemm"
            assert bm == (16 if m <= 16 else 32)
            assert bn == (128 if m > 32 and n > 15 * 128 else 64)
            limit, target = 8, 256 if m > 16 and k >= 2048 else 128
        else:
            assert (mode, bm, bn) == ("gemm", 64, 64 if n <= 2048 else 128)
            limit, target = 8, 256
        tiles = ((m + bm - 1) // bm) * ((n + bn - 1) // bn)
        assert split <= limit
        assert tiles * split >= target or 2 * split > min(limit, k // 32)
        assert split == 1 or tiles * (split // 2) < target


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
@pytest.mark.parametrize("copies", [1, 4])
def test_hc_pre_rms(device, copies):
    from batchgen.models.deepseek.deepseekv41_flash import serving_hc as hc
    from batchgen.models.deepseek.deepseekv41_flash.serving_csa2 import rms

    gen = torch.Generator(device=device).manual_seed(41)
    x = torch.randn(2, 3, copies, 5120, generator=gen, device=device)
    x = x.bfloat16().expand(2, 3, 4, 5120)
    pre = torch.rand(2, 3, 4, generator=gen, device=device)
    weight = torch.randn(5120, generator=gen, device=device)
    expected = rms(hc.reference_hc_pre(x, pre), weight, 1e-6)
    actual = hc.hc_pre_rms(x, pre, weight, 1e-6)
    if x.is_cuda:
        # The five tile sums may change rounding by one BF16 step.
        assert torch.equal(torch.nextafter(expected, actual), actual)
    else:
        assert torch.equal(actual, expected)


@pytest.fixture
def cuda_inputs():
    # Use IEEE FP32 for the eager oracle even when other tests enable TF32.
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield torch.Generator(device="cuda").manual_seed(4101)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def _hc_inputs(gen, m, expanded):
    def rand(*shape):
        return torch.randn(*shape, device="cuda", generator=gen)

    x = rand(m, 1 if expanded else 4, 5120).bfloat16()
    if expanded:
        x = x.expand(m, 4, 5120)
        assert x.stride(1) == 0
    return x, rand(24, 20480) / 20480**0.5, rand(3), rand(24)


def _fp8_inputs(gen, m, n, k):
    def data(rows):
        return torch.randn(rows, k, device="cuda", generator=gen).to(
            torch.float8_e4m3fn
        )

    def scale(rows):
        raw = torch.randint(
            122, 128, (rows, k // 32), device="cuda", dtype=torch.uint8,
            generator=gen,
        )
        return raw.view(torch.float8_e8m0fnu)

    return data(m), scale(m), data(n), scale(n // 32)


@_CUDA
@pytest.mark.parametrize("n,k", [
    (32768, 1536), (5120, 8192), (4608, 5120), (2304, 5120), (5120, 2304),
    (5120, 1024), (1792, 5120), (576, 5120),
])
def test_gemv_splitk_parity(cuda_inputs, n, k, monkeypatch):
    from batchgen_kernels.triton import dsv41_mxfp8 as kernel

    args = _fp8_inputs(cuda_inputs, 1, n, k)
    actual = kernel.dsv41_fp8_block32_gemm(*args)
    split = kernel._select_fp8_gemm_config(1, n, k)[3]
    monkeypatch.setattr(kernel, "_select_fp8_gemm_config",
                        lambda *_: ("gemm", 16, 64, split, 4, 4))
    expected = kernel.dsv41_fp8_block32_gemm(*args)
    cosine = torch.nn.functional.cosine_similarity(actual.float(), expected.float())
    assert cosine.min() >= 0.99999
    ulp = torch.nextafter(expected.abs(), torch.full_like(expected, torch.inf)) - expected.abs()
    assert ((actual.float() - expected.float()).abs() / ulp.float()).mean() <= 0.05


@_CUDA
@pytest.mark.parametrize("m", _BATCHES[:-1])
@pytest.mark.parametrize("expanded", [False, True])
def test_hc_cuda(cuda_inputs, m, expanded):
    from batchgen.models.deepseek.deepseekv41_flash.serving_hc import (
        reference_hc_mixes,
    )
    from batchgen_kernels.triton.dsv41_hc import dsv41_hc_mixes

    args = _hc_inputs(cuda_inputs, m, expanded)
    torch.testing.assert_close(
        dsv41_hc_mixes(*args), reference_hc_mixes(*args), atol=1e-5, rtol=1e-5
    )


@_CUDA
@pytest.mark.parametrize("m", _BATCHES)
@pytest.mark.parametrize("n,k", (*_SHAPES, (96, 96), (160, 160), (32, 32)))
def test_fp8_cuda(cuda_inputs, m, n, k):
    from batchgen.models.deepseek.deepseekv41_flash.serving_mxfp8 import (
        reference_fp8_block32_gemm,
    )
    from batchgen_kernels.triton.dsv41_mxfp8 import dsv41_fp8_block32_gemm

    args = _fp8_inputs(cuda_inputs, m, n, k)
    torch.testing.assert_close(
        dsv41_fp8_block32_gemm(*args), reference_fp8_block32_gemm(*args),
        atol=1e-2, rtol=1e-2,
    )


@_CUDA
@pytest.mark.parametrize("m", [1, 16])
@pytest.mark.parametrize("n,k", [(512, 5120), (5120, 8192)])
def test_graph_replay(cuda_inputs, m, n, k):
    from batchgen.models.deepseek.deepseekv41_flash.serving_csa2 import rms
    from batchgen.models.deepseek.deepseekv41_flash.serving_hc import (
        hc_pre,
        hc_pre_rms,
        reference_hc_mixes,
    )
    from batchgen.models.deepseek.deepseekv41_flash.serving_mxfp8 import (
        reference_fp8_block32_gemm,
    )
    from batchgen_kernels.triton.dsv41_hc import dsv41_hc_mixes
    from batchgen_kernels.triton.dsv41_mxfp8 import dsv41_fp8_block32_gemm

    hc = _hc_inputs(cuda_inputs, m, False)
    weight = torch.randn(5120, device="cuda", generator=cuda_inputs)
    fp8 = _fp8_inputs(cuda_inputs, m, n, k)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        pre, _, _ = dsv41_hc_mixes(*hc)
        hc_pre_rms(hc[0], pre, weight, 1e-6)
        dsv41_fp8_block32_gemm(*fp8)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        mixes = dsv41_hc_mixes(*hc)
        normalized = hc_pre_rms(hc[0], mixes[0], weight, 1e-6)
        out = dsv41_fp8_block32_gemm(*fp8)

    for _ in range(2):
        hc[0].normal_(generator=cuda_inputs)
        fp8[0].copy_(torch.randn(m, k, device="cuda", generator=cuda_inputs))
        graph.replay()
        torch.testing.assert_close(
            normalized, rms(hc_pre(hc[0], mixes[0]), weight, 1e-6), atol=1e-2, rtol=1e-2
        )
        torch.testing.assert_close(
            mixes, reference_hc_mixes(*hc), atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(
            out, reference_fp8_block32_gemm(*fp8), atol=1e-2, rtol=1e-2
        )
