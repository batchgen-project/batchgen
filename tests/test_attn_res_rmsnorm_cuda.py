"""Contract and CUDA parity tests for single-pass multi-warp AttnRes + RMSNorm."""

from __future__ import annotations

import re
import shutil
import subprocess
from importlib.util import find_spec
from pathlib import Path

import pytest
import torch

from batchgen_kernels.attention import attn_res_rmsnorm as ar_cuda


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


def _butterfly_sum(values):
    # Lane zero after XOR shuffles with descending power-of-two offsets.
    while values.shape[-1] > 1:
        lo, hi = values.chunk(2, dim=-1)
        values = lo + hi
    return values.squeeze(-1)


def _single_cta_sum(threads):
    warps = _butterfly_sum(threads.unflatten(-1, (-1, 32)))
    total = torch.zeros_like(warps[..., 0])
    for partial in warps.unbind(-1):
        total += partial
    return total


def _ref_attn_res_rmsnorm(
    prefix_sum: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    ln_w: torch.Tensor,
    res_eps: float,
    ln_eps: float,
    *,
    add_mode: int = 0,
    add_src: torch.Tensor | None = None,
    add_src2: torch.Tensor | None = None,
    idx: torch.Tensor | None = None,
    valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if add_mode == 0:
        eff_prefix = prefix_sum
    elif add_mode == 1:
        eff_prefix = (prefix_sum.float() + add_src.float()).to(torch.bfloat16)
    elif add_mode == 2:
        gathered = add_src.index_select(0, idx)
        gathered = gathered * (valid != 0).to(torch.bfloat16).unsqueeze(-1)
        eff_prefix = (prefix_sum.float() + gathered.float()).to(torch.bfloat16)
    elif add_mode == 3:
        moe = (add_src.float() + add_src2.float()).to(torch.bfloat16)
        eff_prefix = (prefix_sum.float() + moe.float()).to(torch.bfloat16)
    else:
        raise ValueError(add_mode)

    v = torch.cat((bank, eff_prefix.unsqueeze(1)), dim=1).float()
    # Reproduce the original single-CTA FP32 accumulation order, including
    # the two 8-element vectors per thread and the BF16 boundary after mixing.
    h = v.size(-1)
    vectors = v.unflatten(-1, (2, h // 16, 8))
    weights = cw.reshape(2, h // 16, 8)
    ss = torch.zeros_like(vectors[..., 0, :, 0])
    dot = torch.zeros_like(ss)
    for stripe in range(2):
        for i in range(8):
            x = vectors[..., stripe, :, i]
            ss.addcmul_(x, x)
            dot.addcmul_(x, weights[stripe, :, i])
    inv_h = cw.new_tensor(1.0 / h)
    rrms = torch.addcmul(cw.new_tensor(res_eps), _single_cta_sum(ss), inv_h).sqrt().reciprocal()
    scores = _single_cta_sum(dot) * rrms
    exps = (scores - scores.amax(-1, keepdim=True)).exp()
    padded = torch.nn.functional.pad(exps, (0, 16 - exps.size(-1)))
    probs = exps / _butterfly_sum(padded).unsqueeze(-1)
    mixed = v[:, -1] * probs[:, -1:]
    for r in range(bank.size(1)):
        mixed.addcmul_(v[:, r], probs[:, r:r + 1])
    mixed = mixed.bfloat16().float()

    stripes = mixed.reshape(-1, 2, h // 16, 8)
    ss = torch.zeros_like(stripes[:, 0, :, 0])
    for i in range(8):
        for stripe in range(2):
            x = stripes[:, stripe, :, i]
            ss.addcmul_(x, x)
    inv_rms = torch.addcmul(cw.new_tensor(ln_eps), _single_cta_sum(ss), inv_h).sqrt().reciprocal()
    out = (mixed * inv_rms.unsqueeze(-1) * ln_w.float()).bfloat16()
    return out, eff_prefix


def test_supports_rejects_cpu_and_invalid_shapes(monkeypatch):
    monkeypatch.setattr(ar_cuda, "_get_ext", lambda: object())
    p = torch.randn(4, 7168, dtype=torch.bfloat16)
    b = torch.randn(4, 2, 7168, dtype=torch.bfloat16)
    cw = torch.randn(7168, dtype=torch.float32)
    ln_w = torch.randn(7168, dtype=torch.bfloat16)
    assert ar_cuda.supports_attn_res_rmsnorm_cuda(p, b, cw, ln_w) is False


def test_cluster_dispatch_boundaries():
    source = (Path(__file__).resolve().parents[1] / "batchgen_kernels/src/attention"
              / "attn_res_rmsnorm.cu").read_text()
    assert "__launch_bounds__(896, 1) attn_res_rmsnorm_896t_kernel" in source
    launcher = source.split("void launch_attn_res_rmsnorm_impl(", 1)[1]
    default, dispatch = launcher.split("if (enable_pdl && H == kClusterHidden) {", 1)
    assert "H <= 7168 ? attn_res_rmsnorm_kernel<NB, ADD_MODE, 448>" in default
    dispatch = " ".join(dispatch.split("const bool single_cta", 1)[0].split())
    assert dispatch.startswith(
        "if (num_tokens <= 64) { kernel = attn_res_rmsnorm_cluster4_kernel<NB, ADD_MODE>;"
    )
    assert ("else if (num_tokens <= 72) { "
            "kernel = attn_res_rmsnorm_cluster2_448t_kernel<NB, ADD_MODE>;") in dispatch
    assert dispatch.count("kernel =") == 2
    staging = launcher.split("if constexpr (NB >= 4)", 1)[1]
    assert staging.index("if (single_cta)") < staging.index("attn_res_rmsnorm_kernel<NB, ADD_MODE, 448, true>")
    assert "cfg.dynamicSmemBytes = smem_bytes;" in staging


def test_cluster_pdl_input_ordering():
    source = (Path(__file__).resolve().parents[1] / "batchgen_kernels/src/attention"
              / "attn_res_rmsnorm.cu").read_text()
    body = _cpp_body(source, "void attn_res_rmsnorm_cluster(")
    for condition, inputs in (("== 0", ("prefix_ptr",)),
                              ("!= 0", ("add_src_ptr", "add_src2_ptr", "idx_ptr", "valid_ptr"))):
        branch = _cpp_body(body, f"if constexpr (ADD_MODE {condition})")
        for ptr in inputs:
            assert branch.index("griddepcontrol.wait;") < branch.index(f"{ptr} = pdl_acquire_ptr(")
            assert branch.index(f"{ptr} = pdl_acquire_ptr(") < branch.index("griddepcontrol.launch_dependents;")
    assert body.index("s_dot[warp][r] = dot;") < body.index("griddepcontrol.wait;")
    assert body.index("prefix_ptr = pdl_acquire_ptr(") < body.index("uint4 vp =")
    single = _cpp_body(source, "attn_res_rmsnorm_kernel(")
    assert single.index("s_dot[warp_id][r] = dot;") < single.index("griddepcontrol.wait;")
    assert single.index("griddepcontrol.wait;") < single.index('"+l"(prefix_ptr)')
    assert single.index('"+l"(prefix_ptr)') < single.index("uint4 vp0 =")
    assert body.index("uint4 vp =") < body.index("if constexpr (ADD_MODE != 0)")
    assert body.rindex("griddepcontrol.launch_dependents;") < body.index("vp = residual_prefix<ADD_MODE>")
    assert (body.index("unpack_u4_bf16_to_f32(pack_f32_to_u4_bf16(acc), acc)")
            < body.index("float nss") < body.index("rsqrtf(total * inv_H + ln_eps)"))


def test_attention_kernels_binary_have_no_local_stack():
    """Verify all bank/add and block-size variants in the attention extension."""
    tool = shutil.which("cuobjdump")
    spec = find_spec("batchgen_kernels.attention._C_attn_res_rmsnorm")
    if tool is None or spec is None:
        pytest.skip("requires cuobjdump and the built attention extension")
    report = subprocess.run(
        [tool, "--dump-resource-usage", spec.origin], check=True,
        capture_output=True, text=True, timeout=60,
    ).stdout
    bases = ("attn_res_rmsnorm_cluster4_kernel", "attn_res_rmsnorm_cluster2_448t_kernel")
    expected = {(base, nb, mode, None, None) for base in bases for nb in range(1, 9) for mode in range(4)}
    expected.update(("attn_res_rmsnorm_kernel", nb, mode, threads, stage)
                    for nb in range(1, 9) for mode in range(4) for threads in (448, 512)
                    for stage in ((False, True) if nb >= 4 else (False,)))
    seen = set()
    for section in re.split(r"(?m)^[ \t]*Function(?:[ \t]*:[ \t]*|[ \t]+)", report)[1:]:
        name = re.sub(r"\s+|\(int\)", "", section.splitlines()[0])
        for base, nb, mode, threads, stage in expected:
            args = f"{nb},{mode}" + (f",{threads}" if threads else "")
            mangled = f"Li{nb}ELi{mode}E" + (f"Li{threads}E" if threads else "")
            if stage is not None:
                args += ",true" if stage else ",false"
                mangled += "Lb1E" if stage else "Lb0E"
            if f"{base}<{args}>" not in name and f"{len(base)}{base}I{mangled}E" not in name:
                continue
            seen.add((base, nb, mode, threads, stage))
            for resource in ("STACK", "LOCAL"):
                match = re.search(rf"\b{resource}:\s*(\d+)", section)
                assert match is not None and int(match[1]) == 0, section
    assert seen == expected, f"missing resource records: {expected - seen}"


requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or not ar_cuda.attn_res_rmsnorm_cuda_available(),
    reason="CUDA _C_attn_res_rmsnorm AOT extension not available",
)


@requires_cuda
@pytest.mark.parametrize("write_prefix_out", [False, True])
@pytest.mark.parametrize("add_mode", range(4))
@pytest.mark.parametrize("nb", range(1, 9))
@pytest.mark.parametrize("bsz", [1, 2, 4, 5, 8, 16, 17, 32, 33, 64, 65, 128, 256, 360, 512])
def test_attn_res_rmsnorm_cuda_parity_all_modes(add_mode, nb, bsz, write_prefix_out):
    h = 7168
    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(1000 + add_mode * 37 + nb * 7 + bsz)

    def rows(padding):
        values = torch.randn(bsz, h + padding, dtype=torch.bfloat16, device=device, generator=g)
        return values.mul_(0.5)[:, :h]

    prefix = rows(8)
    full_bank = torch.randn(bsz, nb + 1, h + 16, dtype=torch.bfloat16, device=device, generator=g)
    bank = full_bank.mul_(0.5)[:, :nb, :h]
    prefix_out = full_bank[:, nb, :h]
    out = rows(24)
    cw = torch.randn(h, dtype=torch.float32, device=device, generator=g) * 0.1
    ln_w = torch.randn(h, dtype=torch.bfloat16, device=device, generator=g) + 1.0
    add_src = rows(32) if add_mode >= 1 else None
    add_src2 = rows(40) if add_mode == 3 else None
    idx = torch.arange(bsz, dtype=torch.int64, device=device).flip(0) if add_mode == 2 else None
    valid = (torch.arange(bsz, dtype=torch.int32, device=device) % 2) if add_mode == 2 else None
    args = dict(add_mode=add_mode, add_src=add_src, add_src2=add_src2, idx=idx, valid=valid)

    def launch():
        ar_cuda.attn_res_rmsnorm_cuda(
            prefix, bank, cw, ln_w, 1e-6, 1e-6, out=out, prefix_out=prefix_out,
            write_prefix_out=write_prefix_out, **args,
        )

    # Compute the additions independently, then run the single-CTA kernel on
    # the rounded prefix. Padding selects that kernel through normal dispatch.
    def check_outputs():
        torch_out, eff_prefix = _ref_attn_res_rmsnorm(
            prefix, bank, cw, ln_w, 1e-6, 1e-6, **args,
        )
        if write_prefix_out and add_mode != 0:
            assert torch.equal(prefix_out, eff_prefix)
        else:
            assert (prefix_out == 123).all()
        ref_prefix, ref_bank = eff_prefix, bank
        if bsz <= 64:
            copies = 64 // bsz + 1
            ref_prefix = eff_prefix.repeat(copies, 1)
            ref_bank = bank.repeat(copies, 1, 1)
        single_cta = ar_cuda.attn_res_rmsnorm_cuda(ref_prefix, ref_bank, cw, ln_w, 1e-6, 1e-6)
        torch.testing.assert_close(out, single_cta[:bsz], rtol=1e-2, atol=0.015625)
        torch.testing.assert_close(out, torch_out, rtol=1e-2, atol=0.015625)

    prefix_out.fill_(123)
    out.fill_(float("nan"))
    launch()
    check_outputs()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    prefix.neg_()
    prefix_out.fill_(123)
    out.fill_(float("nan"))
    graph.replay()
    check_outputs()


@requires_cuda
@pytest.mark.parametrize("h", [512, 7680, 8192])
def test_single_cta_hidden_size_boundaries(h):
    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(h)
    prefix = torch.randn(2, h, dtype=torch.bfloat16, device=device, generator=g)
    bank = torch.randn(2, 8, h, dtype=torch.bfloat16, device=device, generator=g)
    cw = torch.randn(h, device=device, generator=g) * 0.1
    ln_w = torch.ones_like(prefix[0])
    out = ar_cuda.attn_res_rmsnorm_cuda(prefix, bank, cw, ln_w, 1e-6, 1e-6)
    ref_out, _ = _ref_attn_res_rmsnorm(prefix, bank, cw, ln_w, 1e-6, 1e-6)
    torch.testing.assert_close(out, ref_out, rtol=1e-2, atol=0.015625)


def test_cluster_async_store_completion_contract():
    source = (Path(__file__).resolve().parents[1] / "batchgen_kernels/src/attention"
              / "attn_res_rmsnorm.cu").read_text()
    body = _cpp_body(source, "void attn_res_rmsnorm_cluster(")
    assert "cluster.sync()" not in body and "map_shared_rank" not in body
    assert "2 * (NB + 1) * (ClusterSize - 1) * unsigned(sizeof(float))" in body
    assert "(ClusterSize - 1) * unsigned(sizeof(float))" in body
    stages = [body.index(item) for item in (
        "mbarrier.init.shared::cta.b64", "mbarrier.arrive.expect_tx.shared::cta.b64",
        "fence.mbarrier_init.release.cluster", "barrier.cluster.arrive.relaxed.aligned",
        "barrier.cluster.wait.acquire.aligned", "cluster_store_sum(&s_cta_ssq",
        "cluster_wait_sum(&score_full)", "row_softmax<NB>",
        "cluster_store_sum(&s_cta_norm_ss", "cluster_wait_sum(&norm_full)",
        "out_u4[v_idx] =",
    )]
    assert stages == sorted(stages)
    store = _cpp_body(source, "void cluster_store_sum(")
    assert store.count("mapa.shared::cluster.u32") == 2
    assert "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32" in store
    assert "mbarrier.try_wait.parity.shared::cta.b64" in _cpp_body(source, "void cluster_wait_sum(")
    assert "s_cta_ssq[0][lane] + s_cta_ssq[1][lane]" in body
    assert "total += s_cta_norm_ss[cr]" in body


def test_single_cta_half_reduction_matches_two_split_order(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required for FP32 reduction contracts")
    source = (Path(__file__).resolve().parents[1] / "batchgen_kernels/src/attention"
              / "attn_res_rmsnorm.cu").read_text()
    body = _cpp_body(source, "attn_res_rmsnorm_896t_kernel(")
    assert "uint4 b[NB]" in body and "b0[" not in body and "b1[" not in body
    assert body.index("pack_f32_to_u4_bf16(acc), acc") < body.index("float nss")
    score = body[body.index("        float ss0 ="):body.index("        const float rrms =")]
    norm = body[body.index("    float half0 ="):body.index("    const float iln =")]
    cpp, executable = tmp_path / "half.cpp", tmp_path / "half"
    cpp.write_text(r"""
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <random>
std::array<float,3> reduce(const float s_ssq[28][9], const float s_dot[28][9],
                           const float s_norm_ss[28], int lane) {
""" + score + norm + r"""
    return {ts, td, total};
}
int main() {
    std::mt19937 gen(79);
    for (int trial = 0; trial < 512; ++trial) {
        float ss[28][9], dot[28][9], norm[28];
        for (int w = 0; w < 28; ++w) {
            norm[w] = std::ldexp(float(gen()%65536), -int(gen()%24));
            for (int r = 0; r < 9; ++r) {
                ss[w][r] = std::ldexp(float(gen()%65536), -int(gen()%24));
                dot[w][r] = std::ldexp(float(int(gen()%65536)-32768), -int(gen()%24));
            }
        }
        for (int r = 0; r < 9; ++r) {
            std::array<float,3> partial[2]{};
            for (int c = 0; c < 2; ++c) for (int w = 0; w < 14; ++w) {
                partial[c][0] += ss[c*14+w][r];
                partial[c][1] += dot[c*14+w][r];
                partial[c][2] += norm[c*14+w];
            }
            auto actual = reduce(ss, dot, norm, r);
            for (int j = 0; j < 3; ++j) {
                float expected = partial[0][j] + partial[1][j];
                assert(std::memcmp(&actual[j], &expected, sizeof(float)) == 0);
            }
        }
    }
}
""")
    subprocess.run([compiler, "-std=c++17", "-Wno-unknown-pragmas", str(cpp), "-o", str(executable)],
                   check=True, capture_output=True, text=True, timeout=60)
    subprocess.run([str(executable)], check=True, timeout=30)


def test_single_cta_paired_reductions_preserve_whole_row_order(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required for FP32 reduction contracts")
    source = (Path(__file__).resolve().parents[1] / "batchgen_kernels/src/attention"
              / "attn_res_rmsnorm.cu").read_text()
    body = _cpp_body(source, "attn_res_rmsnorm_896t_kernel(")
    assert "const bool paired_order = gridDim.x > 64;" in body
    scratch = _cpp_body(body, "union PairScratch")
    first = _cpp_body(body, "auto score_vector =")
    second = _cpp_body(body, "auto finish_score =").split("ssq = warp_reduce_sum(ssq);", 1)[0]
    paired_norm = _cpp_body(body.split("float nss = 0.f;", 1)[1], "if (paired_order)")
    old = _cpp_body(source, "attn_res_rmsnorm_kernel(")
    original_norm = _cpp_body(old.split("float ss = 0.0f;", 1)[1], "for (int i = 0; i < 8; ++i)")
    assert body.index("score_vector(vp, NB);") < body.index("__syncthreads();")
    assert body.index("finish_score(vp, NB);") < body.index("float score = -FLT_MAX;")
    assert "__syncthreads();" in body.split("finish_score(vp, NB);", 1)[1].split("float score", 1)[0]
    cpp, executable = tmp_path / "paired.cpp", tmp_path / "paired"
    cpp.write_text(r"""
#include <cassert>
#include <cmath>
#include <cstring>
#include <random>
struct uint4 { float v[8]; };
float warp_reduce_sum(float value) { return value; }
void __syncthreads() {}
uint4 pack_f32_to_u4_bf16(const float* v) {
    uint4 out; std::memcpy(out.v, v, sizeof(out.v)); return out;
}
void unpack_u4_bf16_to_f32(uint4 value, float* out) {
    std::memcpy(out, value.v, sizeof(value.v));
}
void accum_ssq_dot(uint4 value, const float* cw, float& ssq, float& dot) {
    for (int j = 0; j < 8; ++j) {
        ssq = fmaf(value.v[j], value.v[j], ssq);
        dot = fmaf(value.v[j], cw[j], dot);
    }
}
bool equal(float a, float b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }
int main() {
    constexpr int NB = 8;
    union PairScratch {""" + scratch + r"""};
    PairScratch s_pair{};
    float s_ssq[28][NB + 1]{}, s_dot[28][NB + 1]{};
    std::mt19937 gen(97);
    auto sample = [&]() { return std::ldexp(float(int(gen()%256)-128), -int(gen()%12)); };
    const bool paired_order = true;
    for (int trial = 0; trial < 32; ++trial) {
        for (int logical = 0; logical < 448; ++logical) {
            uint4 values[2]; float weights[2][8];
            for (int v = 0; v < 2; ++v) for (int j = 0; j < 8; ++j) {
                values[v].v[j] = sample(); weights[v][j] = sample();
            }
            for (int row = 0; row <= NB; ++row) {
                float ref_ss = 0.f, ref_dot = 0.f;
                accum_ssq_dot(values[0], weights[0], ref_ss, ref_dot);
                accum_ssq_dot(values[1], weights[1], ref_ss, ref_dot);
                {
                    const int tid = logical, lane = tid % 32, warp = tid / 32;
                    const auto value = values[0]; const auto* cw = weights[0];
                    """ + first + r"""
                }
                {
                    const int tid = logical + 448;
                    const auto value = values[1]; const auto* cw = weights[1];
                    """ + second + r"""
                    assert(equal(ssq, ref_ss)); assert(equal(dot, ref_dot));
                }
            }
            float ss = 0.f;
            const auto* acc0 = values[0].v; const auto* acc1 = values[1].v;
            for (int i = 0; i < 8; ++i) {""" + original_norm + r"""}
            for (int half = 0; half < 2; ++half) {
                const int tid = logical + half * 448;
                const auto* acc = values[half].v;
                float nss = 0.f;
                """ + paired_norm + r"""
                assert(equal(nss, half == 0 ? 0.f : ss));
            }
        }
    }
}
""")
    subprocess.run([compiler, "-std=c++17", "-O2", "-ffp-contract=off",
                    "-Wno-unknown-pragmas", "-fsanitize=undefined", str(cpp), "-o", str(executable)],
                   check=True, capture_output=True, text=True, timeout=60)
    subprocess.run([str(executable)], check=True, timeout=30)


def test_single_cta_bank_staging_preserves_mix_order_and_checks_resources():
    source = (Path(__file__).resolve().parents[1] / "batchgen_kernels/src/attention"
              / "attn_res_rmsnorm.cu").read_text()
    body = _cpp_body(source, "attn_res_rmsnorm_kernel(")
    assert "extern __shared__ __align__(16) uint4 s_bank[]" in body
    score, mix = body.split("// Mix prefix first", 1)
    for vector in (0, 1):
        assert f"s_bank[r * (2 * block_threads) + v{vector}_idx] = u{vector}" in score
    assert score.index("s_bank[") < score.index("griddepcontrol.wait;")
    assert mix.index("fma_scaled_u4(vp0") < mix.index("for (int r = 0; r < NB; ++r)")
    staged = _cpp_body(mix, "else if constexpr (kStageBankInSmem)")
    assert "load_bank_vector" not in staged
    assert staged.index("v0_idx") < staged.index("v1_idx")
    assert mix.index("pack_f32_to_u4_bf16(acc0)") < mix.index("float ss = 0.0f")
    launch = _cpp_body(source, "void launch_attn_res_rmsnorm_impl(")
    assert "size_t(NB) * H * sizeof(__nv_bfloat16)" in launch
    assert "smem_bytes <= props->sharedMemPerBlockOptin" in launch
    assert "cfg.dynamicSmemBytes = smem_bytes" in launch
    setup = _cpp_body(source, "void prepare_attn_res_kernel(")
    assert "attrs.localSizeBytes == 0" in setup
    assert "cudaFuncAttributeMaxDynamicSharedMemorySize" in setup
    assert "configured.find(key)" in setup and "device," in setup
