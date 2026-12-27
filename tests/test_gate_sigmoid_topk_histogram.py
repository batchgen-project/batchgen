"""Exact packed-key selection through sparse and dense histogram boundaries."""

import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from batchgen.ops.moe.routing import (
    gate_sigmoid_topk_bf16_bitonic_cuda,
    gate_sigmoid_topk_mxfp8_bf16_cuda,
)
from tests.moe.test_mxfp4_fused_nvlink import _cpp_body

_SOURCE = Path(__file__).resolve().parents[1] / "batchgen_kernels/src/moe/routing/gate_sigmoid_topk.cu"


def test_histogram_suffix_threshold_and_ordered_keys(tmp_path):
    """Execute the production threshold loop with a host warp-scan shim."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required for the histogram contract")
    source = _SOURCE.read_text()
    helpers = source[source.index("__device__ __forceinline__ uint32_t w4c_float_to_ordered_u32"):
                     source.index("__device__ __forceinline__ void w4c_cas")]
    helpers = helpers.replace("__device__ __forceinline__ ", "")
    kernel = _cpp_body(source, "gate_sigmoid_topk_bf16_bitonic_k16_kernel(")
    threshold = _cpp_body(kernel, "if (warp_id == 0)")
    cpp, exe = tmp_path / "histogram.cpp", tmp_path / "histogram"
    cpp.write_text('''#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>
uint32_t __float_as_uint(float v) { uint32_t u; std::memcpy(&u, &v, 4); return u; }
''' + helpers + '''
int s_hist[256], s_thresh_bin, s_gt_total, lane;
int __shfl_up_sync(unsigned, int, int off) {
    // At scan stage off each source lane has summed its preceding off lanes.
    int sum = 0;
    for (int l = std::max(0, lane - 2 * off + 1); l <= lane - off; ++l)
        for (int j = 0; j < 8; ++j) sum += s_hist[255 - l * 8 - j];
    return sum;
}
void threshold_lane() {
''' + threshold + '''
}
int main() {
    assert(w4c_pack_key(-0.0f, 0) < w4c_pack_key(0.0f, 1));
    assert(w4c_pack_key(-1.0f, 0) > w4c_pack_key(-2.0f, 0));
    assert(w4c_pack_key(1.0f, 0) > w4c_pack_key(1.0f, 1));
    float nan = std::numeric_limits<float>::quiet_NaN();
    float inf = std::numeric_limits<float>::infinity();
    assert(w4c_pack_key(nan, 0) > w4c_pack_key(inf, 0));
    assert(w4c_pack_key(-nan, 0) < w4c_pack_key(-inf, 0));
    std::mt19937 gen(17);
    bool fast = false, dense = false;
    for (int experts : {16,17,31,32,33,127,128,129,896,1023,1024}) {
        for (int kind = 0; kind < 6; ++kind) {
            std::fill(s_hist, s_hist + 256, 0);
            std::vector<uint64_t> keys;
            for (int e = 0; e < experts; ++e) {
                float score = kind == 0 ? 0.0f : kind == 1 ? -2.0f :
                    kind == 2 ? float(int(gen() % 4096) - 2048) / 128 :
                    kind == 3 ? (e < 8 ? 256.0f : e < 24 ? 64.0f : -4.0f) :
                    kind == 4 ? (e % 5 == 0 ? nan : -inf) :
                    (e % 5 == 0 ? -nan : inf);
                keys.push_back(w4c_pack_key(score, e));
                ++s_hist[keys.back() >> 56];
            }
            s_thresh_bin = -1; s_gt_total = -1;
            for (lane = 0; lane < 32; ++lane) threshold_lane();
            std::sort(keys.begin(), keys.end(), std::greater<uint64_t>());
            assert(s_thresh_bin == int(keys[15] >> 56));
            int above = 0, equal = 0;
            for (auto key : keys) {
                above += int(key >> 56) > s_thresh_bin;
                equal += int(key >> 56) == s_thresh_bin;
            }
            assert(above == s_gt_total && above < 16 && above + equal >= 16);
            fast |= above + equal <= 32; dense |= above + equal > 32;
            for (int k = 0; k < 16; ++k) assert(int(keys[k] >> 56) >= s_thresh_bin);
            if (kind <= 1) for (int k = 0; k < 16; ++k) assert(w4c_unpack_id(keys[k]) == k);
        }
    }
    assert(fast && dense);
}
''')
    subprocess.run([compiler, "-std=c++17", "-Wno-unknown-pragmas", str(cpp), "-o", str(exe)],
                   check=True, capture_output=True, text=True, timeout=60)
    subprocess.run([str(exe)], check=True, capture_output=True, text=True, timeout=10)
    assert "s_hist[256]" in kernel and "pos < 128" in kernel
    assert "s_gt_cnt + s_eq_cnt <= 32" in kernel
    assert "griddepcontrol.wait;" in kernel and "griddepcontrol.launch_dependents;" in kernel


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def _reference(logits, bias, valid):
    raw = 1.0 / (1.0 + torch.exp(-logits.float()))
    scores = raw + bias
    bits = scores.view(torch.int32).to(torch.int64).bitwise_and(0xFFFFFFFF)
    ordered = torch.where(bits.bitwise_and(0x80000000) != 0,
                          bits.bitwise_xor(0xFFFFFFFF), bits.bitwise_xor(0x80000000))
    ids = ordered.argsort(dim=-1, descending=True, stable=True)[:, :16]
    weights = raw.gather(1, ids)
    weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * 2.5
    ids[valid:] = -1
    weights[valid:] = 0
    return ids.to(torch.int32), weights


@cuda
@pytest.mark.parametrize("experts", [16, 31, 33, 896, 1023, 1024])
@pytest.mark.parametrize("kind", ["sparse", "equal", "negative", "random", "nan_bias"])
@pytest.mark.parametrize("unaligned", [False, True])
@pytest.mark.parametrize("rows", [1, 16, 17, 33])
def test_cuda_histogram_topk_exact(experts, kind, unaligned, rows):
    generator = torch.Generator(device="cuda").manual_seed(13)
    storage = torch.randn(rows, experts + (3 if unaligned else 0), generator=generator,
                          device="cuda", dtype=torch.bfloat16)
    logits = storage[:, 1:experts + 1] if unaligned else storage
    bias = torch.randn(experts, generator=generator, device="cuda")
    if kind == "sparse":
        bias.fill_(-4)
        bias[:8] = 256
        bias[8:24] = 64
    elif kind in ("equal", "negative", "nan_bias"):
        logits.zero_()
        bias.fill_(-2 if kind == "negative" else 0)
        if kind == "nan_bias":
            bias[::5] = float("nan")
            bias[1::7] = -float("nan")
    valid = torch.tensor([min(3, rows)], dtype=torch.int32, device="cuda")
    expected_ids, expected_weights = _reference(logits, bias, min(3, rows))
    ids, weights = gate_sigmoid_topk_bf16_bitonic_cuda(
        logits, bias, routed_scaling_factor=2.5, num_valid_tokens=valid,
    )
    assert torch.equal(ids, expected_ids)
    torch.testing.assert_close(weights, expected_weights, atol=1e-6, rtol=0)
    if rows <= 16:
        # The same rows must produce identical score bits across batch sizes.
        padded = logits.repeat((17 + rows - 1) // rows, 1)[:17]
        hist_ids, hist_weights = gate_sigmoid_topk_bf16_bitonic_cuda(
            padded, bias, routed_scaling_factor=2.5, num_valid_tokens=valid,
        )
        assert torch.equal(ids, hist_ids[:rows])
        assert torch.equal(weights.view(torch.int32), hist_weights[:rows].view(torch.int32))
    if kind != "nan_bias":
        # The existing tournament uses the same compiled sigmoid expression.
        # Its normalization sums in a different order, so compare with tolerance.
        baseline_ids, baseline_weights = gate_sigmoid_topk_mxfp8_bf16_cuda(
            logits, bias, routed_scaling_factor=2.5, num_valid_tokens=valid,
            latent_q_out=torch.empty(rows, 32, device="cuda", dtype=torch.float8_e4m3fn),
            latent_sf_out=torch.empty(rows, 1, device="cuda", dtype=torch.uint8),
            latent_offset=0,
            latent_gathered_bf16=torch.zeros(1, rows, 32, device="cuda", dtype=torch.bfloat16),
        )
        assert torch.equal(ids, baseline_ids)
        torch.testing.assert_close(weights, baseline_weights, atol=1e-6, rtol=0)
    if kind in ("equal", "negative"):
        assert torch.equal(ids[:3], torch.arange(16, dtype=torch.int32, device="cuda").expand(min(3, rows), -1))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gate_sigmoid_topk_bf16_bitonic_cuda(
            logits, bias, routed_scaling_factor=2.5, num_valid_tokens=valid,
            topk_indices=ids, topk_weights=weights,
        )
    for count in (rows, 0, 1, min(3, rows)):
        valid.fill_(count)
        graph.replay()
        expected_ids, expected_weights = _reference(logits, bias, count)
        assert torch.equal(ids, expected_ids)
        torch.testing.assert_close(weights, expected_weights, atol=1e-6, rtol=0)



def test_bitonic_bypasses_all_histogram_work():
    source = _SOURCE.read_text()
    body = _cpp_body(source, "gate_sigmoid_topk_bf16_bitonic_k16_kernel(")
    histogram = _cpp_body(body, "if constexpr (kUseHistogram)")
    bypass = _cpp_body(body[body.index(histogram) + len(histogram):], "} else {")
    assert "atomicAdd" in histogram and "s_hist[256]" in histogram
    assert "atomicAdd" not in bypass and "__shared__" not in bypass
    assert "tid + j * 256" in bypass and "w4c_pack_key" in bypass
    merge = _cpp_body(body, "if (!sparse)")
    assert "w4c_warp_merge_top16_desc" in merge
    assert "s_merge[4][16]" in merge
    assert "auto kernel = gate_sigmoid_topk_bf16_bitonic_k16_kernel<false>;" in source
    assert "gate_sigmoid_topk_bf16_bitonic_k16_kernel<true>" not in source
    assert body.index("corr[j] = e_score_correction[e]") < body.index("griddepcontrol.wait;")
    wait = body.index("griddepcontrol.wait;")
    for ptr in ("front_bf16", "num_valid_tokens"):
        acquire = f'asm volatile("" : "+l"({ptr}) :: "memory");'
        assert wait < body.index(acquire) < body.index("token_id >= *num_valid_tokens")
        signature = source.split("gate_sigmoid_topk_bf16_bitonic_k16_kernel(", 1)[1].split(") {", 1)[0]
        assert f"__restrict__ {ptr}" not in signature
    assert "raw + corr[j]" in bypass
    assert "__launch_bounds__(256, 4)" in source


@cuda
@pytest.mark.parametrize("extension,kernel,instances", [
    ("batchgen_kernels.moe._C_routing", "gate_sigmoid_topk_bf16_bitonic_k16_kernel", 1),
    ("batchgen_kernels.moe._C_routing", "gate_sigmoid_topk_bf16_bitonic_k16_wide_kernel", 2),
    ("batchgen_kernels.attention._C_fused_indexer_k_norm_rope_write_fp8",
     "fused_indexer_k_norm_rope_write_fp8_kernel", 8),
])
def test_modified_gate_and_index_writer_have_zero_local_memory(extension, kernel, instances):
    import re

    from batchgen_kernels import load_extension

    tool = shutil.which("cuobjdump")
    if tool is None:
        pytest.skip("cuobjdump is required for compiled kernel resources")
    native = load_extension(extension)
    report = subprocess.run(
        [tool, "--dump-resource-usage", native.__file__], check=True,
        capture_output=True, text=True, timeout=60,
    ).stdout
    sections = re.split(r"(?m)^[ \t]*Function(?:[ \t]*:[ \t]*|[ \t]+)", report)
    names = set()
    for section in sections[1:]:
        name = section.splitlines()[0]
        if kernel not in name:
            continue
        names.add(name)
        for resource in ("STACK", "LOCAL"):
            match = re.search(rf"\b{resource}:\s*(\d+)", section)
            assert match is not None and int(match[1]) == 0, section
    assert len(names) == instances, names


def test_wide_bitonic_dispatch_and_exact_epilogue():
    source = _SOURCE.read_text()
    wide = _cpp_body(source, "gate_sigmoid_topk_bf16_bitonic_k16_wide_kernel(")
    compact = _cpp_body(source, "gate_sigmoid_topk_bf16_bitonic_k16_kernel(")
    assert "__launch_bounds__(kThreads, 1024 / kThreads)" in source
    assert "static_assert(kThreads == 512);" in wide
    assert "w4c_warp_bitonic_sort32_desc" in wide
    assert "s_top[16][16]" in wide
    assert wide.index("e_score_correction") < wide.index("griddepcontrol.wait;") < wide.index("row_ptr")
    marker = "        float sum_w = (lane < 16) ? my_raw : 0.0f;"
    assert "const float my_raw = (lane < 16 && my_idx >= 0) ? s_raw[my_idx] : 0.0f;" in wide
    assert wide[wide.index(marker):] == compact[compact.index(marker):]
    dispatch = _cpp_body(source, "if (E > 512)")
    assert "N <= 16" in dispatch and "N >= 128" in dispatch
    assert "cluster4_224t_kernel" in dispatch and "wide256_kernel" in dispatch and "wide_kernel<512>" in dispatch


@cuda
@pytest.mark.parametrize("rows", [1, 8, 32, 64, 128, 256, 512])
@pytest.mark.parametrize("ties", [False, True])
def test_wide_gate_bitwise_across_batch_specializations(rows, ties):
    torch.manual_seed(47)
    logits = torch.randn(rows, 896, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(896, device="cuda")
    if ties:
        logits.zero_()
        bias.zero_()
    live = max(rows - 1, 1)
    valid = torch.tensor([live], device="cuda", dtype=torch.int32)
    ids, weights = gate_sigmoid_topk_bf16_bitonic_cuda(
        logits, bias, routed_scaling_factor=2.5, num_valid_tokens=valid,
    )
    expected_ids, _ = _reference(logits, bias, live)
    assert torch.equal(ids, expected_ids)
    # Compare identical row data through both 1024t and 512t dispatches.
    for begin in range(0, rows, 128):
        size = min(128, rows - begin)
        padded = logits[begin:begin + size].repeat((256 + size - 1) // size, 1)[:256]
        count = min(max(live - begin, 0), size)
        small_valid = valid.new_tensor([count])
        small = gate_sigmoid_topk_bf16_bitonic_cuda(
            padded[:size], bias, routed_scaling_factor=2.5, num_valid_tokens=small_valid,
        )
        large = gate_sigmoid_topk_bf16_bitonic_cuda(
            padded, bias, routed_scaling_factor=2.5, num_valid_tokens=small_valid,
        )
        assert torch.equal(small[0], large[0][:size])
        assert torch.equal(small[1].view(torch.int32), large[1][:size].view(torch.int32))
        assert torch.equal(ids[begin:begin + size], small[0])
        assert torch.equal(weights[begin:begin + size].view(torch.int32), small[1].view(torch.int32))
