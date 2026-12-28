"""Exact quotient reduction, including deterministic ties and NaN priority."""

import shutil
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from batchgen.ops.moe import routing
from batchgen.ops.moe.routing import cuda_routing

_SOURCE = Path(__file__).resolve().parents[1] / "batchgen_kernels/src/moe/routing/gate_sigmoid_topk.cu"


def _edge_rows(device="cpu"):
    probs = torch.tensor([
        [1, 2, 3, 4, 5, 6, 7, 8],
        [1, 2, 3, 4, 5, 6, 7, 8],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [-float("inf")] * 8,
        [1, float("inf"), 2, float("inf"), 0, -1, 2, 3],
        [1, float("nan"), 2, float("nan"), float("inf"), 0, 0, 0],
        [1, 2, 0, 3, 0, 4, 5, 6],
        [0.0, -0.0, 0.0, -0.0, 0, 0, 0, 0],
    ], dtype=torch.float32, device=device)
    q = torch.ones_like(probs)
    q[1] = probs[1]  # Exact ties across vector components.
    q[6, 2] = q[6, 4] = 0  # Division creates competing NaNs.
    return probs, q


def test_argmax_comparator_host_contract(tmp_path):
    """Run the production comparator in reverse order, against torch.argmax."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required for the argmax host contract")
    source = _SOURCE.read_text()
    marker = "__device__ __forceinline__ bool sampling_argmax_better("
    if marker not in source:
        pytest.skip("sampling_div_argmax CUDA kernel lands in PR 4")
    start = source.index(marker)
    end = source.index("\n}", start) + 2
    helper = source[start:end].replace("__device__ __forceinline__ ", "")
    cpp, exe = tmp_path / "argmax.cpp", tmp_path / "argmax"
    cpp.write_text('''#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>
uint32_t __float_as_uint(float value) { uint32_t bits; std::memcpy(&bits, &value, 4); return bits; }
''' + helper + '''
int main() {
    int rows, cols;
    std::cin >> rows >> cols;
    for (int r = 0; r < rows; ++r) {
        std::vector<float> values(cols);
        for (float& value : values) {
            uint32_t bits;
            std::cin >> bits;
            std::memcpy(&value, &bits, sizeof(value));
        }
        float best = -std::numeric_limits<float>::infinity();
        int index = std::numeric_limits<int>::max();
        for (int i = cols - 1; i >= 0; --i) {
            if (sampling_argmax_better(values[i], i, best, index)) {
                best = values[i]; index = i;
            }
        }
        std::cout << index << "\\n";
    }
}
''')
    subprocess.run([compiler, "-std=c++17", str(cpp), "-o", str(exe)],
                   check=True, capture_output=True, text=True, timeout=60)
    probs, q = _edge_rows()
    values = probs / q
    # Include cross-warp ties, competing NaNs and subnormal maxima.
    extra = torch.full((6, 1024), -float("inf"))
    extra[0, [5, 513]] = 1
    extra[1, [31, 700]] = float("nan")
    extra[2, [63, 960]] = torch.finfo(torch.float32).tiny / 2
    extra[3] = -0.0
    extra[4].zero_()
    extra[4, 513] = torch.finfo(torch.float32).tiny / 2
    extra[5].fill_(-torch.finfo(torch.float32).tiny / 2)
    extra[5, 513] = -torch.finfo(torch.float32).tiny / 4
    for rows in (values, extra):
        bits = rows.view(torch.int32).to(torch.int64).bitwise_and(0xFFFFFFFF)
        data = f"{rows.shape[0]} {rows.shape[1]}\n" + " ".join(map(str, bits.flatten().tolist()))
        result = subprocess.run([str(exe)], input=data, capture_output=True,
                                text=True, check=True, timeout=10)
        assert list(map(int, result.stdout.split())) == rows.argmax(-1).tolist()


def test_sampling_wrapper_exports_and_missing_symbol_warning(monkeypatch, caplog):
    if not hasattr(routing, "has_sampling_div_argmax"):
        pytest.skip("sampling_div_argmax routing wrapper lands in PR 4")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cuda_routing, "_sampling_div_argmax_warned", False)
    monkeypatch.setattr(cuda_routing, "_get_ext", lambda: object())
    assert not routing.has_sampling_div_argmax()
    assert not routing.has_sampling_div_argmax()
    assert sum("lacks sampling_div_argmax_cuda" in r.message for r in caplog.records) == 1
    ext = Mock()
    monkeypatch.setattr(cuda_routing, "_get_ext", lambda: ext)
    assert routing.has_sampling_div_argmax()
    probs, q = object(), object()
    assert routing.sampling_div_argmax_cuda(probs, q) is ext.sampling_div_argmax_cuda.return_value
    ext.sampling_div_argmax_cuda.assert_called_once_with(probs, q)


def test_sampling_extension_load_errors_are_not_silent(monkeypatch):
    if not hasattr(routing, "has_sampling_div_argmax"):
        pytest.skip("sampling_div_argmax routing wrapper lands in PR 4")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cuda_routing, "_get_ext", Mock(side_effect=RuntimeError("bad build")))
    with pytest.raises(RuntimeError, match="bad build"):
        routing.has_sampling_div_argmax()


def test_sampling_uses_explicit_ieee_division():
    source = _SOURCE.read_text()
    if "float sampling_div_rn(" not in source:
        pytest.skip("sampling_div_argmax CUDA kernel lands in PR 4")
    helper = source.split("float sampling_div_rn(", 1)[1].split("\n}", 1)[0]
    assert 'asm("div.rn.f32 %0, %1, %2;"' in helper
    assert "ftz" not in helper and "__fdividef" not in helper


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


@cuda
@pytest.mark.parametrize("shape", [(0, 4), (1, 1), (4, 17), (6, 32), (4, 1024), (2, 163840)])
@pytest.mark.parametrize("offset", [0, 1])
def test_cuda_sampling_div_argmax_exact(shape, offset):
    rows, vocab = shape
    generator = torch.Generator(device="cuda").manual_seed(17)
    count = rows * vocab
    probs = torch.rand(count + offset, generator=generator, device="cuda")[offset:].view(shape)
    q = torch.rand(count + offset, generator=generator, device="cuda")[offset:].view(shape)
    original_probs, original_q = probs.clone(), q.clone()
    expected = (probs / q).argmax(-1, keepdim=True)
    result = routing.sampling_div_argmax_cuda(probs, q)
    assert result.dtype == torch.int64 and result.shape == (rows, 1)
    assert torch.equal(result, expected)
    assert torch.equal(probs, original_probs) and torch.equal(q, original_q)


@cuda
def test_cuda_sampling_div_argmax_edge_rows_and_graph():
    probs, q = _edge_rows("cuda")
    original_probs, original_q = probs.clone(), q.clone()
    expected = (probs / q).argmax(-1, keepdim=True)
    routing.sampling_div_argmax_cuda(probs, q)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = routing.sampling_div_argmax_cuda(probs, q)
    for _ in range(3):
        graph.replay()
        assert torch.equal(result, expected)
    assert torch.equal(probs.view(torch.int32), original_probs.view(torch.int32))
    assert torch.equal(q.view(torch.int32), original_q.view(torch.int32))


@cuda
@pytest.mark.parametrize("invalid", ["dtype", "rank", "shape", "stride", "empty", "cpu"])
def test_cuda_sampling_div_argmax_rejects_invalid_inputs(invalid):
    probs = torch.ones(2, 8, device="cuda")
    q = torch.ones_like(probs)
    if invalid == "dtype":
        q = q.bfloat16()
    elif invalid == "rank":
        q = q.flatten()
    elif invalid == "shape":
        q = q[:1]
    elif invalid == "stride":
        probs, q = probs[:, ::2], q[:, ::2]
    elif invalid == "empty":
        probs, q = probs[:, :0], q[:, :0]
    elif invalid == "cpu":
        q = q.cpu()
    with pytest.raises(RuntimeError, match="sampling_div_argmax_cuda"):
        routing.sampling_div_argmax_cuda(probs, q)


@cuda
def test_cuda_sampling_div_argmax_cross_warp_ties_and_subnormals():
    probs = torch.zeros(6, 163840, device="cuda")
    q = torch.ones_like(probs)
    probs[0, [31, 4097]] = 1
    probs[1, [127, 8193]] = float("nan")
    probs[2, [3, 1025]] = float("inf")
    q[3, [255, 4099]] = 0
    probs[4, 513] = torch.finfo(torch.float32).tiny / 2
    # Rounding the two subnormal quotients must keep the later maximum.
    probs[5, [65, 1025]] = torch.finfo(torch.float32).tiny
    q[5, 65], q[5, 1025] = 4, 2
    expected = (probs / q).argmax(-1, keepdim=True)
    assert expected.flatten().tolist() == [31, 127, 3, 255, 513, 1025]
    assert torch.equal(routing.sampling_div_argmax_cuda(probs, q), expected)
