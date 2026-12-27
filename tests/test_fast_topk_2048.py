"""Regression tests for fast_topk_2048 (batchgen_kernels DSA top-k selector).

Primary regression: the eager DSA decode path calls ``fast_topk_2048(score, lengths)``
with **no** ``num_valid_tokens`` and a batch of B>1 rows. Before 0.3.3.post1 the kernel
validated the (ignored) ``num_valid_tokens`` slot unconditionally, so the wrapper's [B]
placeholder tripped ``num_valid_tokens must contain one element`` for B>1. This is
reachable in production whenever decode bsz > cuda-graph-max-bucket-size and rows cross
2048 context.

Runs on a matching CUDA host with ``batchgen_kernels`` built: the kernel is the
AOT extension ``batchgen_kernels.attention._C_dsa_fast_topk``, imported on
first use and never compiled at runtime.
"""

import ast
import ctypes
import importlib.util
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest
import torch

pytest_plugins = ("tests.attention.test_selected_page_table_cpu",)


def _cpp_body(source: str, signature: str) -> str:
    signature_end = source.index(signature) + len(signature)
    start = (
        signature_end - 1
        if signature.endswith("{")
        else source.index("{", signature_end)
    )
    depth = 1
    for end in range(start + 1, len(source)):
        depth += (source[end] == "{") - (source[end] == "}")
        if depth == 0:
            return source[start + 1 : end]
    raise AssertionError(f"unclosed body: {signature}")

_ROOT = Path(__file__).resolve().parents[1]
_SOURCE = _ROOT / "batchgen_kernels/src/attention/dsa_fast_topk.cu"
# The wrapper has no Triton dependency; bypass the package's eager GPU imports
# so its validation and source contracts also run without CUDA or Triton.
_spec = importlib.util.spec_from_file_location(
    "_fast_topk_wrapper_contract", _ROOT / "batchgen_kernels/attention/dsa/fast_topk_cuda.py"
)
_wrapper = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_wrapper)
fast_topk_2048 = _wrapper.fast_topk_2048
fast_topk_2048_out = _wrapper.fast_topk_2048_out
fast_topk_2048_transform_out = _wrapper.fast_topk_2048_transform_out

_TOPK = 2048

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="fast_topk_2048 requires CUDA"
)


def _check_row(score_row: torch.Tensor, length: int, row_indices: list[int]) -> None:
    """Assert one output row matches the kernel's documented semantics."""
    if length <= _TOPK:
        # dense_prefix_topk: [0, 1, ..., length-1, -1, -1, ...]
        assert row_indices == list(range(length)) + [-1] * (_TOPK - length)
        return
    # length > TOPK: an exact top-2048 selection over scores[:length].
    valid = [i for i in row_indices if i >= 0]
    assert len(valid) == _TOPK
    assert min(valid) >= 0 and max(valid) < length
    sel = torch.tensor(valid)
    scores = score_row[:length].cpu()
    mask = torch.ones(length, dtype=torch.bool)
    mask[sel] = False
    # Every selected score must be >= every non-selected score (top-k definition).
    assert scores[sel].min().item() >= scores[mask].max().item() - 1e-5


@requires_cuda
@pytest.mark.parametrize(
    "lengths",
    [
        [100, 3000, 2048, 4000],  # mixed short/long, B=4 — the crash repro (B>1 + long rows)
        [4096, 4096],             # all long, B=2
        [500, 700, 900],          # all short, B=3
        [4000],                   # B=1 long (previously the only passing long case)
    ],
)
def test_eager_no_num_valid_tokens(lengths):
    torch.manual_seed(0)
    device = "cuda"
    B = len(lengths)
    N = max(lengths)
    score = torch.randn(B, N, dtype=torch.float32, device=device)
    lens = torch.tensor(lengths, dtype=torch.int32, device=device)

    # Regression: must NOT raise for B>1 without num_valid_tokens.
    out = fast_topk_2048(score, lens)
    assert out.shape == (B, _TOPK)
    assert out.dtype == torch.int32

    out_cpu = out.cpu().tolist()
    for b, length in enumerate(lengths):
        _check_row(score[b], length, out_cpu[b])


@requires_cuda
def test_num_valid_tokens_padded_batch():
    """Graph-style padded batch: rows >= num_valid_tokens are emitted as all -1."""
    torch.manual_seed(1)
    device = "cuda"
    B, N = 4, 4096
    lengths = [3000, 3000, 3000, 3000]
    score = torch.randn(B, N, dtype=torch.float32, device=device)
    lens = torch.tensor(lengths, dtype=torch.int32, device=device)
    num_valid = torch.tensor([2], dtype=torch.int32, device=device)  # only first 2 rows live
    indices = torch.empty(B, _TOPK, dtype=torch.int32, device=device)

    fast_topk_2048_out(score, lens, indices, num_valid_tokens=num_valid)
    out = indices.cpu()
    assert (out[2] == -1).all() and (out[3] == -1).all()       # padding rows
    assert (out[0] >= 0).sum().item() == _TOPK                 # live rows: full top-2048
    assert (out[1] >= 0).sum().item() == _TOPK


@requires_cuda
def test_malformed_num_valid_tokens_raises():
    """A genuinely-supplied num_valid_tokens with numel != 1 must still be rejected."""
    device = "cuda"
    B, N = 2, 4096
    score = torch.randn(B, N, dtype=torch.float32, device=device)
    lens = torch.tensor([3000, 3000], dtype=torch.int32, device=device)
    indices = torch.empty(B, _TOPK, dtype=torch.int32, device=device)
    bad = torch.tensor([1, 1], dtype=torch.int32, device=device)  # numel 2
    with pytest.raises((ValueError, RuntimeError), match="one element"):
        fast_topk_2048_out(score, lens, indices, num_valid_tokens=bad)


@pytest.fixture(scope="module")
def native_transform(tmp_path_factory):
    """Execute the CUDA transform body as C++ with supplied selected indices."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required")
    source = _SOURCE.read_text()
    declarations = "struct FastTopKParams {" + _cpp_body(source, "struct FastTopKParams") + "};\n"
    declarations += "struct LogicalIndexWriter {" + _cpp_body(
        source, "struct LogicalIndexWriter") + "};\n"
    declarations += "template <typename Page> struct PhysicalIndexWriter {" + _cpp_body(
        source, "struct PhysicalIndexWriter") + "};\n"
    declarations += "template <typename Writer> void dense_prefix_topk(Writer write, int32_t length) {" + _cpp_body(
        source, "void dense_prefix_topk(") + "}\n"
    body = _cpp_body(source, "void topk_2048_transform_kernel(")
    pre_sync, post_sync = body.split("__syncthreads();", 1)
    directory = tmp_path_factory.mktemp("topk_transform")
    cpp, library = directory / "transform.cpp", directory / "transform.so"
    cpp.write_text(r"""
#include <algorithm>
#include <cstdint>
using std::min; using std::max;
#define __device__
#define __forceinline__ inline
#define __shared__ static
template <typename T> inline T __ldg(const T* ptr) { return *ptr; }
constexpr int TopK = 2048, kThreadsPerBlock = 1024, kCachedPages = 256;
struct { int x; } blockIdx, threadIdx;
""" + declarations + r"""
void prepare_topk(int*, FastTopKParams&) {}
void finish_topk() {}
const int32_t* selected;
template <typename Writer>
void radix_topk_2048(const float*, Writer write, int32_t, int*) {
    for (int i = threadIdx.x; i < TopK; i += kThreadsPerBlock) write(i, selected[blockIdx.x * TopK + i]);
}
template <typename Page>
void transform_kernel_block(FastTopKParams params, const Page* pages, int32_t* selected_lengths,
                            int64_t max_pages, int64_t page_size, int32_t page_shift, int32_t page_mask,
                            bool clamp_long_indices, bool safe_empty) {
    // Emulate CTA-level __syncthreads() by running the pre-barrier page cache
    // fill across all threads before any thread reads s_pages.
    __shared__ int histogram[1024];
    __shared__ Page s_pages[kCachedPages];
    for (threadIdx.x = 0; threadIdx.x < kThreadsPerBlock; ++threadIdx.x) {
""" + pre_sync.replace("__shared__ int histogram[1024];", "").replace("__shared__ Page s_pages[kCachedPages];", "") + r"""
    }
    const int64_t bid = blockIdx.x;
    const Page* row_pages = pages + bid * max_pages;
    const int32_t cached_count = static_cast<int32_t>(max_pages < kCachedPages ? max_pages : kCachedPages);
    const bool valid = !params.has_valid_tokens || bid < params.num_valid_tokens[0];
    const int length = valid ? params.lengths[bid] : 0;
    const int selected_len = max(0, min(length, TopK));
    for (threadIdx.x = 0; threadIdx.x < kThreadsPerBlock; ++threadIdx.x) {
""" + post_sync + r"""
    }
}
extern "C" void run(const void* pages, int page_bits, const int32_t* lengths,
                    const int32_t* logical, int32_t* physical, int32_t* output_lengths,
                    int batch, int columns, int page_size, int valid, bool clamp, bool safe) {
    selected = logical;
    float score = 0;
    FastTopKParams params{&score, physical, lengths, &valid, nullptr, 0, valid >= 0, false};
    int32_t page_shift = -1, page_mask = 0;
    if (page_size > 0 && (page_size & (page_size - 1)) == 0) {
        page_shift = __builtin_ctz(page_size);
        page_mask = page_size - 1;
    }
    for (blockIdx.x = 0; blockIdx.x < batch; ++blockIdx.x) {
        if (page_bits == 32) transform_kernel_block(params, static_cast<const int32_t*>(pages),
            output_lengths, columns, page_size, page_shift, page_mask, clamp, safe);
        else transform_kernel_block(params, static_cast<const int64_t*>(pages),
            output_lengths, columns, page_size, page_shift, page_mask, clamp, safe);
    }
}
""")
    subprocess.run([compiler, "-std=c++17", "-shared", "-fPIC", str(cpp), "-o", str(library)],
                   check=True, capture_output=True, text=True, timeout=60)
    lib = ctypes.CDLL(str(library))
    lib.run.argtypes = [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4 + [ctypes.c_bool] * 2
    lib.run.restype = None
    return lib.run


@pytest.mark.parametrize("page_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("clamp", [False, True])
@pytest.mark.parametrize("safe", [False, True])
@pytest.mark.parametrize("valid", [None, 0, 5, 7])
def test_fused_mapping_matches_production_transform_on_cpu(native_transform, transform, page_dtype, clamp, safe, valid):
    lengths = torch.tensor([0, 1, 127, 2048, 2049, 4096, 33], dtype=torch.int32)
    batch, columns = len(lengths), 33
    pages = (torch.arange(batch * columns).reshape(batch, columns) * 3).to(page_dtype)
    pages[:, 0] = -1
    pages[:, 2] = -7
    # Include int64 pages whose physical ID wraps at the int32 output boundary.
    if page_dtype == torch.int64:
        pages[:, 3] += 1 << 32
    logical = torch.arange(2048, dtype=torch.int32).repeat(batch, 1)
    logical[4:6, :8] = torch.tensor([-1, 2048, 4095, 4096, 8192, 63, 64, 193])
    actual = torch.full_like(logical, -77)
    actual_lengths = torch.full_like(lengths, -77)
    native_transform(pages.data_ptr(), 32 if page_dtype == torch.int32 else 64,
                     lengths.data_ptr(), logical.data_ptr(), actual.data_ptr(), actual_lengths.data_ptr(),
                     batch, columns, 64, -1 if valid is None else valid, clamp, safe)
    expected, expected_lengths = torch.empty_like(actual), torch.empty_like(lengths)
    transform(pages, lengths, logical, expected, expected_lengths, page_size=64,
              num_valid_tokens=None if valid is None else torch.tensor([valid], dtype=torch.int32),
              selection_seqlens=lengths, selected_counts=None, primary_slot_indices=None,
              clamp_long_indices=clamp, safe_empty=safe)
    assert torch.equal(actual, expected)
    assert torch.equal(actual_lengths, expected_lengths)


def test_warp_suffix_scan_every_bin_matches_serial_sum(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required")
    body = _cpp_body(_SOURCE.read_text(), "auto run_cumsum =")
    first, middle, last = body.split("__syncthreads();")
    # Run the production phases separated by their CTA barriers. The shuffle
    # adapter supplies the source lane's value at that exact doubling stage.
    middle = middle.replace("if (warp == 0)", "if (true)")
    cpp, executable = tmp_path / "scan.cpp", tmp_path / "scan"
    cpp.write_text(r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <random>
int histogram[1024], warp_totals[32], snapshot[1024], lane, warp;
int __shfl_down_sync(unsigned, int, int offset) {
    int sum = 0;
    for (int i = lane + offset; i < std::min(32, lane + 2 * offset); ++i)
        sum += snapshot[warp * 32 + i];
    return sum;
}
struct SuffixCount { int value, next; };
SuffixCount finish(int tx, int suffix, int bin_count) {
    const int warp = tx >> 5;
""" + last + r"""
}
int main() {
    std::mt19937 rng(31);
    for (int trial = 0; trial < 256; ++trial) {
        std::array<int, 1024> input, values;
        for (int i = 0; i < 1024; ++i)
            snapshot[i] = histogram[i] = input[i] = trial < 128 ? (i == trial * 8 ? 4096 : 0) : rng() % 400;
        for (int tx = 0; tx < 1024; ++tx) {
            ::lane = tx & 31; ::warp = tx >> 5;
""" + first + r"""
            values[tx] = suffix;
        }
        std::fill(snapshot, snapshot + 1024, 0);
        std::copy(warp_totals, warp_totals + 32, snapshot);
        for (lane = 0, warp = 0; lane < 32; ++lane) {
""" + middle + r"""
        }
        int expected = 0;
        for (int tx = 1023; tx >= 0; --tx) {
            const auto result = finish(tx, values[tx], input[tx]);
            assert(result.next == expected);
            expected += input[tx];
            assert(result.value == expected && histogram[tx] == 0);
        }
    }
}
""")
    subprocess.run([compiler, "-std=c++17", "-Wno-unknown-pragmas", str(cpp), "-o", str(executable)],
                   check=True, capture_output=True, text=True, timeout=60)
    subprocess.run([str(executable)], check=True, timeout=30)


def test_topk_pdl_orders_all_inputs_and_launches_both_outputs():
    source = _SOURCE.read_text()
    prepare = _cpp_body(source, "void prepare_topk(")
    assert prepare.index("histogram[threadIdx.x] = 0") < prepare.index("cudaGridDependencySynchronize()")
    for pointer in ("params.input", "params.lengths", "params.num_valid_tokens"):
        assert f'"+l"({pointer})' in prepare
    for kernel in ("topk_2048_kernel", "topk_2048_transform_kernel"):
        body = _cpp_body(source, f"void {kernel}(")
        assert body.index("prepare_topk(") < body.index("params.num_valid_tokens[0]")
        assert "return;" not in body
        assert body.index("radix_topk_2048(") < body.index("finish_topk()")
    launch = _cpp_body(source, "void launch_topk(")
    assert "cudaLaunchAttributeProgrammaticStreamSerialization" in launch
    assert "major >= 9" in launch
    assert "cudaLaunchKernelEx" in launch and "attrs.localSizeBytes == 0" in launch
    topk_section = source[:source.index("// Prefill helper kernels")]
    assert "<<<" not in topk_section


class _CudaTensor(torch.Tensor):
    @property
    def is_cuda(self):
        return True


def test_fused_wrapper_passes_exact_options_and_uses_aot(monkeypatch):
    import batchgen_kernels

    calls, loads = [], []
    module = SimpleNamespace(fast_topk_2048_transform_out=lambda *args: calls.append(args))
    def load(name, allow_dev_jit):
        loads.append((name, allow_dev_jit))
        return module
    monkeypatch.setattr(batchgen_kernels, "load_extension", load)
    monkeypatch.setattr(_wrapper, "_MODULE", None)
    score = torch.empty(3, 4096).as_subclass(_CudaTensor)
    lengths = torch.zeros(3, dtype=torch.int32).as_subclass(_CudaTensor)
    table = torch.zeros(3, 64, dtype=torch.int64).as_subclass(_CudaTensor)
    physical = torch.empty(3, 2048, dtype=torch.int32).as_subclass(_CudaTensor)
    selected = torch.empty_like(lengths)
    for clamp, safe in ((True, True), (False, False)):
        result = fast_topk_2048_transform_out(score, lengths, table, physical, selected, 64,
                                             clamp_long_indices=clamp, safe_empty=safe)
        assert result[0] is physical and result[1] is selected
        assert calls[-1][3] is physical and calls[-1][4] is selected
        assert calls[-1][5:] == (64, None, clamp, safe)
    assert loads == [("batchgen_kernels.attention._C_dsa_fast_topk", False)]
    with pytest.raises(ValueError, match="contiguous"):
        fast_topk_2048_transform_out(score, lengths, table, physical.t().contiguous().t(), selected, 64)
    with pytest.raises(TypeError, match="page_table"):
        fast_topk_2048_transform_out(score, lengths, table.float(), physical, selected, 64)
    with pytest.raises(ValueError, match="one element"):
        fast_topk_2048_transform_out(score, lengths, table, physical, selected, 64, lengths)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("safe", [False, True])
@pytest.mark.parametrize("clamp", [False, True])
@pytest.mark.parametrize("valid", [None, 0, 5])
def test_cuda_fused_topk_matches_unfused_selection_and_transform(dtype, safe, clamp, valid):
    from batchgen_kernels.attention.dsa.selected_page_table import (
        transform_selected_positions_out,
    )

    lengths = torch.tensor([0, 1, 127, 2048, 2049, 4096, 33], device="cuda", dtype=torch.int32)
    # Distinct scores make the selected set unique; the existing atomic
    # selector does not promise an ordering across independent invocations.
    score = torch.arange(4096, device="cuda", dtype=torch.float32).repeat(7, 1)
    pages = torch.arange(7 * 33, device="cuda", dtype=dtype).reshape(7, 33) * 2
    pages[:, 1] = -1
    live = None if valid is None else torch.tensor([valid], device="cuda", dtype=torch.int32)
    logical = torch.empty(7, 2048, device="cuda", dtype=torch.int32)
    physical = torch.empty_like(logical)
    selected = torch.empty_like(lengths)
    expected, expected_lengths = torch.empty_like(physical), torch.empty_like(lengths)
    fast_topk_2048_out(score, lengths, logical, live)
    transform_selected_positions_out(pages, lengths, logical, expected, expected_lengths,
                                     page_size=64, num_valid_tokens=live,
                                     selection_seqlens=lengths, clamp_long_indices=clamp, safe_empty=safe)
    fast_topk_2048_transform_out(score, lengths, pages, physical, selected, 64, live, clamp, safe)
    assert torch.equal(selected, expected_lengths)
    assert torch.equal(physical[:4], expected[:4])
    assert torch.equal(physical.sort(dim=1).values, expected.sort(dim=1).values)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fast_topk_2048_transform_out(score, lengths, pages, physical, selected, 64, live, clamp, safe)
    if live is not None:
        live.zero_()
    graph.replay()
    if live is not None:
        assert torch.equal(selected, torch.full_like(selected, int(safe)))
        assert (physical[:, 1:] == -1).all()
        assert (physical[:, 0] == (0 if safe else -1)).all()


@requires_cuda
def test_topk_binaries_have_zero_local_memory():
    from batchgen_kernels import load_extension

    tool = shutil.which("cuobjdump")
    if tool is None:
        pytest.skip("cuobjdump required")
    native = load_extension("batchgen_kernels.attention._C_dsa_fast_topk", allow_dev_jit=False)
    report = subprocess.run([tool, "--dump-resource-usage", native.__file__],
                            check=True, capture_output=True, text=True, timeout=60).stdout
    names = set()
    for section in re.split(r"(?m)^[ \t]*Function(?:[ \t]*:[ \t]*|[ \t]+)", report)[1:]:
        name = section.splitlines()[0]
        if "topk_2048" not in name:
            continue
        names.add(name)
        for resource in ("STACK", "LOCAL"):
            match = re.search(rf"\b{resource}:\s*(\d+)", section)
            assert match and int(match[1]) == 0, section
    assert len(names) == 3


def test_prepared_scorer_fuses_only_complete_physical_outputs():
    from unittest.mock import Mock

    path = _ROOT / "batchgen_kernels/attention/dsa/paged_mqa_scorer.py"
    tree = ast.parse(path.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == "_topk_from_logits")
    fused, logical, gather = Mock(), Mock(), Mock()
    namespace = dict(torch=torch, Optional=Optional, PagedMqaLogitsPlan=object,
                     _FAST_TOPK_WIDTH=2048, fast_topk_2048_transform_out=fused,
                     fast_topk_2048_out=logical, gather_topk_scores=gather)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    select = namespace["_topk_from_logits"]
    plan = SimpleNamespace(batch=2, topk=2048)
    logits = torch.empty(2, 4096)
    lengths = torch.tensor([[4096], [0]], dtype=torch.int32)
    indices = torch.empty(2, 2048, dtype=torch.int32)
    table = torch.zeros(2, 64, dtype=torch.int64)
    physical, selected = torch.empty_like(indices), torch.empty(2, dtype=torch.int32)
    kwargs = dict(primary_page_table=table, physical_token_ids=physical,
                  selected_lengths=selected, page_size=64,
                  clamp_long_indices=False, safe_empty=False)
    result = select(logits, lengths, indices, plan, None, **kwargs)
    assert result is physical
    assert fused.call_args.args[0] is logits
    assert torch.equal(fused.call_args.args[1], lengths.view(-1))
    assert fused.call_args.args[2] is table
    assert fused.call_args.kwargs == dict(page_size=64, num_valid_tokens=None,
                                        clamp_long_indices=False, safe_empty=False)
    logical.assert_not_called()
    gather.assert_not_called()
    with pytest.raises(ValueError, match="width 2048"):
        select(logits, lengths, indices, plan, None, top_k_scores=torch.empty_like(logits), **kwargs)
    with pytest.raises(ValueError, match="requires page table"):
        select(logits, lengths, indices, plan, None, primary_page_table=table)
    assert select(logits, lengths, indices, plan, None) is indices
    logical.assert_called_once()
    # Verify the prepared scorer keeps auxiliary and primary page sizes distinct.
    prepared = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == "paged_mqa_score_and_topk_prepared_out")
    forward = prepared.body[-1]
    dispatch = Mock(return_value=physical)
    scope = dict(logits=logits, context_lens=lengths, top_k_indices=indices, plan=plan,
                 num_valid_tokens=None, top_k_scores=None, primary_page_size=64,
                 _topk_from_logits=dispatch, **{**kwargs, "page_size": 32})
    statement = ast.Assign(targets=[ast.Name(id="result", ctx=ast.Store())], value=forward.value)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[statement], type_ignores=[])), str(path), "exec"), scope)
    assert dispatch.call_args.kwargs["page_size"] == 64
    assert dispatch.call_args.kwargs["physical_token_ids"] is physical
