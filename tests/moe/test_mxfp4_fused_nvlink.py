"""Numerical and replay contracts for the native eight-rank MoE graph path."""

import math
import re
import shutil
import subprocess
from datetime import timedelta
from importlib.util import find_spec
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from batchgen_kernels.moe import mxfp4_decode

_DECODE_BUCKETS = (
    1,
    2,
    4,
    8,
    16,
    24,
    32,
    64,
    96,
    128,
    160,
    192,
    256,
    320,
    360,
    512,
)
_NVLS_SPLIT_BUCKETS = (1, 8, 16, 32, 64, 128, 1)
_NVLS_HIDDEN_WIDTHS = (3584, 4096, 4352, 7168, 8192, 8448, 16384, 16640)


def _native_sources():
    root = (
        Path(__file__).resolve().parents[2] / "batchgen_kernels" / "src" / "moe"
    )
    return (
        (root / "mxfp4_decode" / "nvlink.cuh").read_text(),
        (root / "mxfp4_decode_sm100.cu").read_text(),
    )


def _cpp_body(source, signature):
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


def test_decode_collective_and_route_binary_has_no_local_stack():
    """Check the compiled resource contract, including every template variant."""
    tool = shutil.which("cuobjdump")
    spec = find_spec("batchgen_kernels.moe._C_mxfp4_decode_sm100")
    if tool is None or spec is None:
        pytest.skip("requires cuobjdump and the built decode extension")
    result = subprocess.run(
        [tool, "--dump-resource-usage", spec.origin],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    report = result.stdout
    demangler = shutil.which("c++filt")
    if demangler is not None:
        report = subprocess.run(
            [demangler], input=report, check=True, capture_output=True,
            text=True, timeout=60,
        ).stdout
    expected = {
        *(
            f"moe_finalize_ar_rmsnorm_nvls_1shot<{k}, {t}, {early}>"
            for k in (0, 16)
            for t in (32, 64, 128, 256, 512)
            for early in ("false", "true")
        ),
        *(f"moe_finalize_ar_rmsnorm_nvls_2shot<{k}>" for k in (0, 16)),
        *(
            f"route_kernel<{n}, {w}, 1024>"
            for n, w in ((16, 2), (16, 4), (32, 4), (32, 8), (32, 16))
        ),
        *(
            f"gate_route_kernel<{n}, {w}>"
            for n, w in ((16, 2), (16, 4), (32, 4), (32, 8), (32, 16))
        ),
        "route_kernel<16, 1, 256>",
        "route_kernel<16, 1, 1024>",
        *(f"nvls_attn_res_rmsnorm_1cta<{nb}>" for nb in range(1, 9)),
        *(f"moe_kernel<{n}, {w}, {hidden}, {inter}>"
          for n, w in ((16, 2), (16, 4), (32, 4), (32, 8), (32, 16))
          for hidden, inter in ((3584, 384), (0, 0))),
        *(f"moe_finalize_ar_rmsnorm_nvls_1shot_cluster<{k}, {early}, {mc}>"
          for k in (0, 16) for early in ("false", "true") for mc in ("false", "true")),
        *(f"moe_finalize_ar_rmsnorm_nvls_1shot_cluster_n<{k}, {early}, {mc}, {cs}>"
          for k in (0, 16) for early in ("false", "true") for mc in ("false", "true") for cs in (4, 2)),
        *(f"up_proj_gemv_push_bf16<{m}, 8, {mc}>"
          for m in (0, 1, 2) for mc in ("false", "true")),
        "allgather_add_bf16_recv",
        "allgather_add_pull_bf16<128>",
        *(f"allgather_add_bf16<{t}, {mc}, {early}>"
          for t in (128, 512) for mc in ("false", "true") for early in ("false", "true")),
        "up_proj_allgather_add_bf16",
        "nvls_allreduce_bf16<false, 256, true, false>",
        "nvls_allreduce_bf16<false, 256, false, false>",
        "nvls_allreduce_bf16<false, 128, true, true>",
        "nvls_allreduce_bf16<false, 128, false, true>",
        "nvls_allreduce_bf16<false, 256, true, true>",
        "nvls_allreduce_bf16<true, 1024, true, false>",
        "nvls_allreduce_bf16<true, 256, true, false>",
        *(f"front_mxfp8_quant_allgather_nvls<{mc}, {vecs}>"
          for mc in ("false", "true") for vecs in (0, 29)),
        *(f"moe_finalize_ar_rmsnorm_nvls_1shot_row448<{k}, {early}, {mc}>"
          for k in (0, 16) for early in ("false", "true") for mc in ("false", "true")),
        *(f"moe_finalize_ar_rmsnorm_nvls_1shot_row448_2row<{k}, {early}, {mc}>"
          for k in (0, 16) for early in ("false", "true") for mc in ("false", "true")),
        *(f"route_kernel<{n}, {w}, 128>"
          for n, w in ((16, 1), (16, 2), (32, 4), (32, 8))),
        *(
            f"nvls_attn_res_rmsnorm<{nb}, {vectors}, {gather}, {two_shot}>"
            for nb in range(1, 9)
            for vectors, gather, two_shot in (
                (1, "true", "false"), (2, "true", "false"),
                (1, "false", "false"), (2, "false", "false"),
                (2, "false", "true"),
            )
        ),
    }
    seen = set()
    # Resource reports use `Function name:`; also accept `Function : name`.
    sections = re.split(
        r"(?m)^[ \t]*Function(?:[ \t]*:[ \t]*|[ \t]+)", report
    )
    for section in sections[1:]:
        # CUDA demanglers may retain casts on non-type template arguments.
        name = re.sub(r"\(int\)\s*", "", section.splitlines()[0])
        name = re.sub(r"\(bool\)\s*([01])", lambda m: "true" if m[1] == "1" else "false", name)
        name = re.sub(r"\s+", "", name)
        for kernel in expected:
            base, _, arguments = kernel.partition("<")
            # cuobjdump may emit mangled symbols when c++filt is unavailable.
            mangled = f"{len(base)}{base}"
            if arguments:
                mangled += "I" + "".join(
                    f"Lb{int(arg == 'true')}E" if arg in ("true", "false")
                    else f"Li{arg}E"
                    for arg in arguments.rstrip(">").replace(" ", "").split(",")
                ) + "E"
            demangled_match = re.search(r"(?<!\w)" + re.escape(kernel.replace(" ", "")), name)
            if demangled_match is None and mangled not in name:
                continue
            seen.add(kernel)
            for resource in ("STACK", "LOCAL"):
                match = re.search(rf"\b{resource}:\s*(\d+)", section)
                assert match is not None, section
                assert int(match.group(1)) == 0, section
    assert seen == expected, f"missing resource records: {expected - seen}"


def test_nvls_phase_counter_counts_every_cta_across_mixed_grids():
    source, _ = _native_sources()
    body = _cpp_body(source, "void finish_phase(")
    threshold = re.search(r"if \(old == (.*?)\)", body).group(1)
    assert "gridDim.x * gridDim.y * gridDim.z - 1" == threshold
    assert body.index("ctr.arrived = 0") < body.index(
        "st.release.gpu.global.u32"
    )
    assert '"r"(phase + 1u)' in body
    assert "if (phase == 0xfffffffeu) __trap()" in body
    assert body.index("__syncthreads();") < body.index(
        "atom.acq_rel.gpu.global.add.u32"
    )
    # Execute the source's completion threshold with distinct counters for the
    # one-/two-shot paths, including transitions across the dispatch boundary.
    phases = [0, 0]
    for _ in range(3):
        for tokens in (*_NVLS_SPLIT_BUCKETS, *_DECODE_BUCKETS, 129, 128, 1):
            path = int(tokens > 128)
            splits = (
                8
                if tokens <= 8
                else 4
                if tokens <= 16
                else 2
                if tokens <= 32
                else 1
            )
            grid = (tokens * splits if path == 0 else min(tokens, 512), 1, 1)
            phase, arrived, flips = phases[path], 0, 0
            final_cta = eval(
                threshold,
                {"__builtins__": {}},
                {
                    "gridDim": SimpleNamespace(x=grid[0], y=grid[1], z=grid[2]),
                },
            )
            for completed in range(math.prod(grid)):
                old, arrived = arrived, arrived + 1
                if old == final_cta:
                    assert completed == math.prod(grid) - 1
                    arrived, phases[path] = 0, phase + 1
                    flips += 1
            assert arrived == 0 and flips == 1 and phases[path] != phase
    assert (
        eval(
            threshold,
            {"__builtins__": {}},
            {
                "gridDim": SimpleNamespace(x=8, y=3, z=2),
            },
        )
        == 47
    )


@pytest.mark.parametrize(
    "kernel,producer",
    [
        ("front_mxfp8_quant_allgather", "quantize_peer_row<"),
        ("front_mxfp8_quant_allgather_nvls", "quantize_peer_row<"),
        ("moe_finalize_ar_rmsnorm_1shot", "finalize_vector<"),
        ("moe_finalize_ar_rmsnorm_rs", "finalize_vector<"),
        ("moe_finalize_ar_rmsnorm_nvls_1shot", "finalize_vector<"),
        ("moe_finalize_ar_rmsnorm_nvls_2shot", "finalize_vector<"),
        ("nvls_allreduce_bf16", "load_bf16_vector(x"),
    ],
)
def test_collective_pdl_orders_producers_and_phase_reuse(kernel, producer):
    source, launcher = _native_sources()
    body = _cpp_body(source, f"void {kernel}(")
    wait = body.index("cudaGridDependencySynchronize();")
    trigger = body.index("cudaTriggerProgrammaticLaunchCompletion();")
    assert wait < body.index(producer) < trigger
    assert "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900" in body[:wait]
    if "nvls" in kernel:
        # Loading before wait alone races the previous kernel's phase update.
        loads = [match.start() for match in re.finditer(r"load_phase\(", body)]
        if kernel == "moe_finalize_ar_rmsnorm_nvls_2shot":
            assert len(loads) == 1 and wait < loads[0]
        else:
            assert len(loads) == 2 and loads[0] < wait < loads[1]
        assert loads[-1] < body.index("slot = phase & 1")
        if kernel == "front_mxfp8_quant_allgather_nvls":
            assert body.index("wait_vector<false>") < trigger < body.index("refill(") < body.rindex("finish_phase(")
            assert body.count("refill(") == 1
        else:
            assert trigger < body.rindex("finish_phase(")
    else:
        assert wait < body.index("advance_local_epoch(") < body.index(producer)
    if "front" in kernel:
        assert (
            wait
            < body.index("valid = pdl_acquire_ptr(valid)")
            < body.index("*valid")
        )
        ptr = "x" if "nvls" in kernel else "front"
        assert (
            wait
            < body.index(f"{ptr} = pdl_acquire_ptr({ptr})")
            < body.index(producer)
        )
        last_output = (
            max(body.rindex("q_row[idx]"), body.rindex("sf_row[idx]"))
            if "nvls" not in kernel
            else body.rindex("sf[packet")
        )
    elif "finalize" in kernel:
        for field in ("expanded_idx", "scores", "gemm2_out"):
            assert (
                wait
                < body.index(f"{field} = pdl_acquire_ptr(p.{field})")
                < body.index(producer)
            )
        assert (
            wait
            < body.index("weight = pdl_acquire_ptr(weight)")
            < body.index(producer)
        )
        if "nvls" in kernel:
            last_output = max(
                body.rfind("store_normalized("),
                body.rfind("store_bf16_vector(out"),
            )
        else:
            last_output = max(
                body.rfind("out[size_t(row)"),
                body.rfind("reinterpret_cast<uint4*>(out)"),
            )
    else:
        assert (
            wait < body.index("x = pdl_acquire_ptr(x)") < body.index(producer)
        )
        last_output = body.rindex("store_bf16_vector(out")
    assert last_output < body.rindex("cudaTriggerProgrammaticLaunchCompletion();")
    assert re.findall(r"__restrict__\s+(\w+)", source) == ["weight"]
    persistent = (
        Path(__file__).resolve().parents[2]
        / "batchgen_kernels/src/moe/mxfp4_decode/persistent.cuh"
    )
    assert "__restrict__" not in _cpp_body(
        persistent.read_text(), "uint4 finalize_vector("
    )
    workspace = _cpp_body(launcher, "class MoeNvlinkIpcWorkspace")
    assert kernel in workspace and "<<<" not in workspace
    assert "cudaLaunchKernelEx(&cfg, kernel," in workspace


def test_route_pdl_prologue_and_shared_acquire_contract():
    source, launcher = _native_sources()
    root = Path(__file__).resolve().parents[2] / "batchgen_kernels"
    headers = root / "src/moe/mxfp4_decode"
    persistent = (headers / "persistent.cuh").read_text()
    shared = (headers / "pdl.cuh").read_text()
    assert 'asm volatile("" : "+l"(ptr) :: "memory")' in shared
    assert (
        sum(
            h.read_text().count("T* pdl_acquire_ptr(")
            for h in headers.glob("*.cuh")
        )
        == 1
    )
    assert '#include "pdl.cuh"' in source and '#include "pdl.cuh"' in persistent
    assert '"src/moe/mxfp4_decode/pdl.cuh"' in (root / "setup.py").read_text()

    for kernel, fused in (("route_kernel", "false"), ("gate_route_kernel", "true")):
        wrapper = _cpp_body(persistent, f"void {kernel}(")
        arguments = f"N, kWords, {fused}" + (", kThreads" if kernel == "route_kernel" else "")
        assert f"route_impl<{arguments}>" in wrapper
    body = _cpp_body(persistent, "void route_impl(")
    reset = _cpp_body(body, "if (blockIdx.x == 1)")
    route = _cpp_body(body, "else {")
    guard = "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900"
    wait, trigger = (
        "cudaGridDependencySynchronize();",
        "cudaTriggerProgrammaticLaunchCompletion();",
    )
    assert reset.index("p.fc1_done[v] = 0") < reset.index(wait)
    assert reset.index("*p.claim1 = *p.claim2 = 0") < reset.index(wait)
    assert "p.ids" not in reset
    assert (
        route.index("masks[i] = 0")
        < route.index("__syncthreads();")
        < route.index(wait)
    )
    assert (
        route.index(wait)
        < route.index("ids = pdl_acquire_ptr(p.ids)")
        < route.index("load_route_quad(p, ids, first)")
    )
    assert route.index("#endif") < route.index("ids = pdl_acquire_ptr(p.ids)")
    assert route.index(wait) < route.index("gate_route_mark(p, gate, masks, stride_e, gate_ids)")
    gate = _cpp_body(persistent, "void gate_route_mark(")
    for name in ("logits", "bias", "valid"):
        assert f"pdl_acquire_ptr(gate.{name})" in gate
    assert "__syncthreads" not in gate
    assert "unsigned(gate_ids[r])" in route
    assert "cfg.dynamicSmemBytes" in _cpp_body(launcher, "void launch_gate_route(")
    assert guard + "\n        " + wait + "\n        " + trigger in reset
    published = route.index("if (!t) *p.group_count = groups;")
    assert published < route.index("__syncthreads();", published) < route.index(trigger)
    assert route.index(trigger) < route.index("p.expanded_idx[")
    assert route.count(trigger) == reset.count(trigger) == 1
    assert body.count(wait) == 2 and body.count(trigger) == 2
    for output in ("*p.group_count", "p.vinfo[v] =", "make_uint2(bits[0], 0u)", "p.expanded_idx[r] ="):
        assert route.index(wait) < route.index(output)
    # Pre-wait resets rely on the preceding MoE leaving Params scratch alone
    # after its trigger; its remaining tail only releases tensor memory.
    moe = _cpp_body(persistent, "void moe_kernel(")
    assert "p." not in moe[:moe.index(wait)]
    assert moe.index(wait) < moe.index("schedule<N,")
    assert "p." not in moe[moe.index(trigger) :]
    gemm_source = persistent[persistent.index("template <int N>\nstruct Item"):persistent.index("void finalize_kernel(")]
    assert "expanded_idx" not in gemm_source

    plan = _cpp_body(launcher, "class Plan {")
    assert "pdl_attrs_ = props.major >= 9 ? 1 : 0" in plan
    launch = _cpp_body(plan, "void launch_route(")
    assert "cudaLaunchAttributeProgrammaticStreamSerialization" in launch
    assert "programmaticStreamSerializationAllowed = 1" in launch
    assert (
        "cfg.attrs = &attr" in launch and "cfg.numAttrs = pdl_attrs_" in launch
    )
    assert "cudaLaunchKernelEx(&cfg, route_kernel<N, kWords, kThreads>, p)" in launch
    fused_launch = _cpp_body(plan, "void launch_gate_route(")
    assert "cudaLaunchAttributeProgrammaticStreamSerialization" in fused_launch
    assert "cudaLaunchKernelEx(&cfg, gate_route_kernel<N, kWords>, p, gate)" in fused_launch
    assert "cfg.gridDim = 2" in fused_launch and "cfg.blockDim = kRouteThreads" in fused_launch
    assert "attrs.localSizeBytes == 0" in plan
    for kernel in ("route_kernel", "gate_route_kernel"):
        threads = "kThreads" if kernel == "route_kernel" else "kRouteThreads"
        assert f"__launch_bounds__({threads}, 1) void {kernel}(" in persistent
    assert (
        "cudaDeviceGetAttribute" not in launch
        and "cudaGetDeviceProperties" not in launch
    )


def test_nvls_split_launch_and_resident_capacity_contract():
    source, launcher = _native_sources()
    body = _cpp_body(source, "void moe_finalize_ar_rmsnorm_nvls_1shot(")
    assert "kFinOneShot = 128;" in source
    assert "kOneShotMaxTokens = 32;" in source
    assert "kFinOneShotThreads = 512;" in source
    assert "kMaxRowSplits = 16;" in source
    assert "row = blockIdx.x / splits, s = blockIdx.x % splits" in body
    assert (
        "slice_begin = vecs * s / splits, slice_end = vecs * (s + 1) / splits"
        in body
    )
    assert "begin = ws.rank * local_vecs" in body
    for removed in (
        "cooperative_groups",
        "barrier.cluster",
        "map_shared_rank",
        "cluster.sync",
        "__cluster_dims__",
    ):
        assert removed not in body
    stages = [
        body.index(s)
        for s in (
            "finalize_vector<",
            "multicast_store(mc + i, sanitize_vector(v))",
            "sum_peers<true>(local + i, vecs, ws.timeout_ns)",
            "ss += squared_norm(v)",
            "__shfl_xor_sync",
            "warp_ss[warp] = ss",
            "total += warp_ss[w]",
            "publish_fin_partial(",
            "wait_fin_partial(",
            "total += part_ss[split]",
            "store_normalized(",
            "if constexpr (!kTriggerAfterPush) cudaTriggerProgrammaticLaunchCompletion();",
            "finish_phase(ctr, phase)",
        )
    ]
    assert stages == sorted(stages)
    assert (
        body.index("warp_ss[warp] = ss")
        < body.index("__syncthreads();", body.index("warp_ss[warp] = ss"))
        < body.index("total += warp_ss[w]")
    )
    assert (
        body.rindex("inv = rsqrtf(total / p.hidden + eps)")
        < body.index("__syncthreads();", body.rindex("inv = rsqrtf(total / p.hidden + eps)"))
        < body.index("store_normalized(")
    )
    assert "__shared__ float part_ss[kMaxRowSplits]" in body
    assert "if (splits > 1) publish_fin_partial" in body
    assert "refill(" not in body
    assert body.count("publish_fin_partial(") == body.count("wait_fin_partial(") == 1
    assert body.count("__shared__ float part_ss") == 1
    assert "__shared__ int row_idx[kTopK > 0 ? kTopK : 1]" in body
    assert "__shared__ float row_scores[kTopK > 0 ? kTopK : 1]" in body
    cache = _cpp_body(body, "if constexpr (kTopK > 0)")
    assert "if (tid < kTopK)" in cache
    assert "row_idx[tid] = expanded_idx[row * p.top_k + tid]" in cache
    assert "row_scores[tid] = scores[row * p.top_k + tid]" in cache
    assert cache.index("row_scores[tid] =") < cache.index("__syncthreads();")
    assert cache.index("__syncthreads();") < cache.index("expanded_idx = row_idx")
    assert "scores = row_scores" in cache
    assert "expanded_idx += row * p.top_k" in body
    assert "scores += row * p.top_k" in body
    assert body.index("scores = row_scores") < body.index("finalize_vector<")
    assert "i,\n                expanded_idx, scores)" in body
    assert "if (tid < splits)" in body
    assert (
        "for (int split = 0; split < splits; ++split) total += part_ss[split]"
        in body
    )
    assert "w < kCtaThreads / 32" in body
    assert (
        body.count(
            "for (int i = slice_begin + tid; i < slice_end; i += kCtaThreads)"
        )
        == 3
    )
    assert "full_out || (begin <= i && i < begin + local_vecs)" in body
    assert (
        "full_out ? size_t(row) * vecs + i : size_t(row) * local_vecs + (i - begin)"
        in body
    )
    assert (
        "store_normalized(out + output_i * 8, v, inv, weight + i * 8)" in body
    )
    assert body.count("store_normalized(") == 1
    config = _cpp_body(launcher, "cudaLaunchConfig_t config(")
    assert "cfg.numAttrs = pdl_attrs_" in config
    assert "pdl_attrs_ = major >= 9 ? 1 : 0" in launcher
    assert (
        "launch_attrs_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization"
        in launcher
    )
    assert "cudaLaunchAttributeCooperative" not in launcher
    assert "cudaLaunchAttributeClusterDimension" in launcher
    assert "cudaOccupancyMaxActiveClusters" in launcher
    assert "programmaticStreamSerializationAllowed = 1" in launcher
    assert (
        "fin_one_shot_max_ = std::min({capacity_, kFinOneShot, grid_cap_, 128})"
        in launcher
    )
    occupancy = _cpp_body(
        launcher, "for (int tokens = 1; tokens <= fin_one_shot_max_; ++tokens)"
    )
    assert "FinOneShotConfig launch(tokens, hidden / 8, grid_cap_)" in occupancy
    assert "for (int top_k : {16, 0})" in occupancy
    assert (
        "require_resident(nvls_one_shot_kernel(top_k, launch.threads, early)"
        in occupancy
    )
    assert "launch.threads, launch.smem, launch.grid" in occupancy
    assert (
        "cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, smem)"
        in launcher
    )
    assert "TORCH_CHECK(grid <= sms * blocks" in launcher
    select = _cpp_body(launcher, "auto nvls_one_shot_kernel_impl(")
    for threads in (32, 64, 128, 256, 512):
        assert f"FIN_THREADS({threads})" in select
    for top_k in (16, 0):
        assert f"moe_finalize_ar_rmsnorm_nvls_1shot<{top_k}, T, kTriggerAfterPush>" in select
    assert "if (capacity_ > fin_one_shot_max_)" in launcher
    assert (
        "fin1 = reserve(size_t(std::min(capacity, kFinRow448OneShot)) * kPeers * h * 2)"
        in source
    )
    finalize = _cpp_body(launcher, "void finalize(Params")
    assert "one_shot = tokens <= fin_one_shot_max_" in finalize
    assert (
        "FinOneShotConfig launch(tokens, p.hidden / 8, grid_cap_)" in finalize
    )
    assert "cfg.gridDim = launch.grid" in finalize
    assert "cfg.blockDim = launch.threads" in finalize
    assert "tokens, full_out, launch.splits" in finalize
    assert "cfg.dynamicSmemBytes = nvls_finalize_smem(tokens)" in finalize
    assert (
        "cudaFuncSetAttribute" not in finalize
        and "cudaOccupancy" not in finalize
    )
    # Empty finalize calls are rejected before a zero-sized grid can launch.
    assert "tokens > 0" in _cpp_body(launcher, "void check_finalize(")
    assert "projected.size(0) > 0" in _cpp_body(
        launcher, "void finalize_packed("
    )


def test_nvls_partial_packets_are_local_and_generation_tagged():
    source, launcher = _native_sources()
    control = _cpp_body(source, "struct NvlsControl")
    assert "uint64_t fin1_part_ss[kFinOneShot][kMaxRowSplits]" in control
    assert "McSem" not in control
    assert "NvlsControl* ctrl" in _cpp_body(source, "struct NvlsWorkspace")
    assert "kFinPartEmpty = 0xffffffff00000000ull" in source
    assert (
        "nvls_control_ = at::zeros({int64_t(sizeof(NvlsControl))}, buffer.options())"
        in launcher
    )
    assert (
        "nvls_.ctrl = reinterpret_cast<NvlsControl*>(nvls_control_.data_ptr<uint8_t>())"
        in launcher
    )
    assert (
        "offsetof(NvlsControl, fin1_part_ss), sizeof(NvlsControl::fin1_part_ss)"
        in launcher
    )
    assert (
        ".view(at::kLong).fill_(static_cast<int64_t>(kFinPartEmpty))"
        in launcher
    )
    publish = _cpp_body(source, "void publish_fin_partial(")
    assert "(uint64_t(phase) << 32) | uint64_t(__float_as_uint(ss))" in publish
    assert "st.release.gpu.global.u64" in publish
    wait = _cpp_body(source, "float wait_fin_partial(")
    assert "ld.acquire.gpu.global.u64" in wait
    assert "uint32_t(pkt >> 32) == phase" in wait
    assert "__uint_as_float(uint32_t(pkt))" in wait
    assert "if (timer_ns() - start >= timeout) __trap()" in wait
    assert "refill" not in wait and "st." not in wait
    # Delay the last split each time. Old packets must never satisfy a wait,
    # including inactive rows/splits returning after an unsplit invocation.
    packets = [[0xFFFFFFFF00000000 for _ in range(8)] for _ in range(128)]
    for phase, tokens in enumerate(_NVLS_SPLIT_BUCKETS * 4):
        splits = (
            8
            if tokens <= 8
            else 4
            if tokens <= 16
            else 2
            if tokens <= 32
            else 1
        )
        if splits == 1:
            continue
        for row in range(tokens):
            for split in reversed(range(splits)):
                assert packets[row][split] >> 32 != phase
                packets[row][split] = (phase << 32) | (row * 8 + split)
            assert all(
                packet >> 32 == phase for packet in packets[row][:splits]
            )


@pytest.mark.parametrize(
    "tokens", [129, 160, 192, 256, 320, 360, 512, 513, 1025]
)
def test_nvls_two_shot_pipelines_each_owned_row(tokens):
    source, launcher = _native_sources()
    assert "kNvlsGrid = 512;" in source
    assert "fin_ready[kNvlsSlots][kNvlsGrid]" in source
    assert "ar_ready[kNvlsGrid], ar_done[kNvlsGrid]" in source
    assert "sizeof(NvlsSemaphores)" in source
    assert "buffer.narrow(0, 0, sizeof(NvlsSemaphores)).zero_()" in launcher
    finalize = _cpp_body(launcher, "void finalize(Params")
    assert "std::min(tokens, kNvlsGrid)" in finalize
    assert "std::min(capacity_, fin_2shot_grid_)" in launcher
    body = _cpp_body(source, "void moe_finalize_ar_rmsnorm_nvls_2shot(")
    row = _cpp_body(body, "for (int row = blockIdx.x;")
    stages = [
        row.index(s)
        for s in (
            "finalize_vector<",
            "mc_barrier_rel_acq(ws, ws.semaphores().fin_ready[slot][blockIdx.x])",
            "multicast_sum(",
            "multimem.st.weak.global.f32",
            "wait_partial(",
            "store_normalized(",
        )
    ]
    assert stages == sorted(stages)
    assert "cudaTriggerProgrammaticLaunchCompletion" not in row
    grid = min(tokens, 512)
    ownership = [list(range(cta, tokens, grid)) for cta in range(grid)]
    assert sorted(r for rows in ownership for r in rows) == list(range(tokens))
    if tokens <= 512:
        assert all(len(rows) == 1 for rows in ownership)


@pytest.mark.parametrize("hidden", _NVLS_HIDDEN_WIDTHS)
@pytest.mark.parametrize("threads", [512, 256])
@pytest.mark.parametrize("full_out", [False, True])
def test_nvls_register_tail_and_shared_capacity(hidden, threads, full_out):
    source, launcher = _native_sources()
    one_shot = threads == 512
    kind = "1shot" if one_shot else "2shot"
    body = _cpp_body(source, f"void moe_finalize_ar_rmsnorm_nvls_{kind}(")
    stride = "kCtaThreads" if one_shot else "kFin2ShotThreads"
    index, bound = ("i", "slice_end") if one_shot else ("l", "local_vecs")
    shared_index = "i - slice_begin" if one_shot else "l"
    assert (
        f"{index} + {stride} < {bound} ? extra_slices[{shared_index}] : owned"
        in body
    )
    assert (
        f"if ({index} + {stride} < {bound}) extra_slices[{shared_index}] = v"
        in body
    )
    smem = _cpp_body(launcher, "size_t nvls_finalize_smem(")
    assert "tokens <= fin_one_shot_max_" in smem
    assert "FinOneShotConfig(tokens, vecs, grid_cap_).smem" in smem
    assert "2 * sizeof(uint4) * std::max(0, vecs / kPeers - kFin2ShotThreads)" in smem
    vecs = hidden // (8 if one_shot else 64)
    shared_vecs = max(0, vecs - threads)
    # Every vector has exactly one owner. Only the final vector owned by each
    # thread survives in its register; all earlier vectors must fit in SMEM.
    shared, registers = {}, {}
    for tid in range(threads):
        owned = list(range(tid, vecs, threads))
        if owned:
            shared.update((i, i) for i in owned[:-1])
            registers[tid] = owned[-1]
    assert sorted(shared) == list(range(shared_vecs))
    assert sorted([*shared, *registers.values()]) == list(range(vecs))
    assert shared_vecs * 16 <= 48 * 1024
    if hidden <= (4096 if one_shot else 8192):
        assert not shared
    # Each rank's output must read the retained value for the same column,
    # including slices crossing the register/shared boundary in a wide row.
    for rank in range(8):
        begin = rank * (hidden // 64)
        result = {}
        for tid in range(threads):
            for i in range(tid, vecs, threads):
                if (
                    one_shot
                    and not full_out
                    and not begin <= i < begin + hidden // 64
                ):
                    continue
                column = i if one_shot else begin + i
                output = column if full_out else column - begin
                value = shared[i] if i + threads < vecs else registers[tid]
                assert output not in result
                result[output] = value if one_shot else begin + value
        first = 0 if full_out and one_shot else begin
        expected_columns = range(
            first,
            first + (hidden // 8 if full_out and one_shot else hidden // 64),
        )
        assert sorted(result.values()) == list(expected_columns)
        assert sorted(result) == [
            i if full_out else i - begin for i in expected_columns
        ]


@pytest.fixture(scope="module")
def _nvls_host_contract(tmp_path_factory):
    """Compile the actual C++ launch/layout definitions without CUDA or Torch."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip(
            "C++ compiler required for executable host layout contracts"
        )
    source, _ = _native_sources()
    declarations = [
        "#include <algorithm>\n#include <cstddef>\n#include <cstdint>\n#include <iostream>\n#include <memory>",
        "#define __host__\n#define __device__\n#define __forceinline__ inline",
        "struct alignas(16) uint4 { uint32_t x, y, z, w; };",
        "using __nv_bfloat16 = uint16_t; using Epoch = unsigned long long;",
    ]
    for name in (
        "kPeers",
        "kMaxAgCols",
        "kNvlsGrid",
        "kNvlsSlots",
        "kFinOneShot",
        "kFinRow448OneShot",
        "kFinOneShotThreads",
        "kAttnResMaxSplits",
        "kAttnResSplitRows",
        "kAttnResFields",
        "kMaxRowSplits",
        "kFinPartEmpty",
        "kArOneShotBytes",
        "kResidualHidden",
    ):
        declarations.append(
            re.search(rf"constexpr \w+ {name} = [^;]+;", source).group()
        )
    declarations.append(
        "size_t front_peer_stride(int hidden) {"
        + _cpp_body(source, "size_t front_peer_stride(")
        + "}"
    )
    for signature in (
        "struct PhaseCounter",
        "struct GatherWorkspace",
        "struct FinOneShotConfig",
        "struct alignas(128) McSem",
        "struct NvlsControl",
        "struct NvlsSemaphores",
        "struct NvlsBuffer",
        "struct NvlsWorkspace",
    ):
        declarations.append(
            signature + " {" + _cpp_body(source, signature) + "};"
        )
    declarations.append(r"""
static_assert(offsetof(NvlsControl, fin1_part_ss) % alignof(uint64_t) == 0);
static_assert(sizeof(NvlsControl::fin1_part_ss) == kFinOneShot * kMaxRowSplits * sizeof(uint64_t));
static_assert(static_cast<int64_t>(kFinPartEmpty) == -4294967296ll);
static_assert(kArOneShotBytes == 512 * 1024);
int main() {
    char mode;
    int a, b, c;
    while (std::cin >> mode >> a >> b >> c) {
        if (mode == 'a') {
            std::cout << (a <= kArOneShotBytes);
        } else if (mode == 'd') {
            GatherWorkspace ws{};
            ws.capacity = a;
            std::unique_ptr<uint4[]> storage(new uint4[ws.bytes(a) / sizeof(uint4)]);
            auto* base = reinterpret_cast<uint8_t*>(storage.get());
            for (int slot = 0; slot < 2; ++slot)
                for (int rank = 0; rank < kPeers; ++rank)
                    std::cout << ' ' << ws.dense_slice(base, slot, rank, b, c) - storage.get();
        } else if (mode == 'g') {
            const FinOneShotConfig cfg(a, b, c);
            std::cout << cfg.splits << ' ' << cfg.threads << ' ' << cfg.grid << ' ' << cfg.smem;
        } else {
            NvlsWorkspace ws{};
            const size_t bytes = ws.layout(a, b);
            std::cout << bytes << ' ' << sizeof(NvlsSemaphores) << ' ' << ws.off_ag;
            for (const auto& region : {ws.front, ws.fin1, ws.rs, ws.ss, ws.fin_full, ws.ar1, ws.ar_in, ws.ar_out, ws.ag_pull})
                std::cout << ' ' << region.offset << ' ' << region.slot_bytes;
            std::cout << ' ' << GatherWorkspace::bytes(a);
        }
        std::cout << '\n';
    }
}
""")
    directory = tmp_path_factory.mktemp("nvls-host-contract")
    cpp, executable = directory / "contract.cpp", directory / "contract"
    cpp.write_text("\n".join(declarations))
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(cpp),
            "-o",
            str(executable),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )

    def evaluate(mode, cases):
        data = "".join(f"{mode} {a} {b} {c}\n" for a, b, c in cases)
        result = subprocess.run(
            [str(executable)],
            input=data,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return [
            tuple(map(int, line.split())) for line in result.stdout.splitlines()
        ]

    return evaluate


def test_dense_rank_slices_fit_each_gather_slot(_nvls_host_contract):
    cases = [(capacity, rows, vecs) for capacity in (1, 32, 512)
             for rows in (1, capacity - 1, capacity) if rows > 0
             for vecs in (1, 7, 112, 128)]
    for (capacity, rows, vecs), offsets in zip(cases, _nvls_host_contract("d", cases), strict=True):
        slot_vecs = capacity * 8 * 128
        for slot in (0, 1):
            start = 128 // 16 + slot * slot_vecs
            assert offsets[slot * 8:(slot + 1) * 8] == tuple(start + r * rows * vecs for r in range(8))
            assert offsets[slot * 8 + 7] + rows * vecs <= start + slot_vecs


def test_nvls_split_geometry_and_tail_ownership(_nvls_host_contract):
    # Include narrow rows, partial warps, shared tails and non-power-of-two
    # splits produced by the resident grid clamp.
    cases = [
        (b, h // 8, cap)
        for h in (256, *_NVLS_HIDDEN_WIDTHS)
        for cap in (1, 3, 7, 16, 31, 64, 128, 512)
        for b in range(1, min(128, cap) + 1)
    ]
    configs = _nvls_host_contract("g", cases)
    assert len(configs) == len(cases)
    for (tokens, vecs, cap), (splits, threads, grid, smem) in zip(
        cases, configs
    ):
        assert 1 <= splits <= min(vecs, 16)
        assert grid == tokens * splits <= cap
        assert threads in (32, 64, 128, 256, 512)
        assert smem == max(0, math.ceil(vecs / splits) - threads) * 16
        if math.ceil(vecs / splits) <= 512:
            assert threads >= math.ceil(vecs / splits)
            if tokens <= 32 and vecs <= 512:
                assert (splits, threads, grid, smem) == (1, 512, tokens, 0)
            else:
                assert threads == 32 or threads // 2 < math.ceil(vecs / splits)
        else:
            assert threads == 512
        if tokens > 32:
            assert splits == 1
        # Adjacent floor-divided slices cover each vector exactly once.
        slices = [
            (vecs * s // splits, vecs * (s + 1) // splits)
            for s in range(splits)
        ]
        assert slices[0][0] == 0 and slices[-1][1] == vecs
        assert all(slices[i][1] == slices[i + 1][0] for i in range(splits - 1))
        for start, end in slices:
            assert start < end
            assert max(0, end - start - threads) * 16 <= smem
    assert _nvls_host_contract("g", [(0, 448, 128)]) == [(1, 512, 0, 0)]
    assert _nvls_host_contract("g", [(b, 448, 128) for b in (1, 8, 16, 32, 64)]) == [
        (1, 512, 1, 0), (1, 512, 8, 0), (1, 512, 16, 0),
        (1, 512, 32, 0), (1, 512, 64, 0),
    ]
    assert _nvls_host_contract("g", [(1, 512, 128), (1, 513, 128)]) == [
        (1, 512, 1, 0), (16, 64, 16, 0),
    ]
    # Exercise every retained vector/output index for full and rank-sliced
    # output, including uneven splits, without mirroring any peer arithmetic.
    cases = [
        (b, h // 8, cap)
        for h in _NVLS_HIDDEN_WIDTHS
        for cap in (31, 128)
        for b in (1, 8, 16, 32, 64, 128)
        if b <= cap
    ]
    for (_, vecs, _), (splits, threads, _, smem) in zip(
        cases, _nvls_host_contract("g", cases)
    ):
        retained = {}
        for s in range(splits):
            start, end = vecs * s // splits, vecs * (s + 1) // splits
            shared, registers = {}, {}
            for tid in range(threads):
                owned = list(range(start + tid, end, threads))
                if owned:
                    registers[tid] = owned[-1]
                    shared.update((i - start, i) for i in owned[:-1])
            assert all(0 <= index < smem // 16 for index in shared)
            for tid in range(threads):
                for i in range(start + tid, end, threads):
                    assert i not in retained
                    retained[i] = (
                        shared[i - start]
                        if i + threads < end
                        else registers[tid]
                    )
        assert retained == {i: i for i in range(vecs)}
        for rank in range(8):
            begin, count = rank * (vecs // 8), vecs // 8
            sliced = {
                i - begin: retained[i] for i in range(begin, begin + count)
            }
            assert list(sliced) == list(range(count))
            assert list(sliced.values()) == list(range(begin, begin + count))


@pytest.mark.parametrize("max_ctas", [None, 0, 4, 8, 256])
@pytest.mark.parametrize("provided_out", [False, True])
def test_allreduce_wrapper_forwards_cta_budget(max_ctas, provided_out):
    from unittest.mock import Mock

    ws = object.__new__(mxfp4_decode.MoeNvlinkIpcWorkspace)
    native = ws._native = Mock()
    x = torch.ones(2, 8, dtype=torch.bfloat16)
    out = torch.empty_like(x) if provided_out else None
    try:
        kwargs = {} if max_ctas is None else {"max_ctas": max_ctas}
        result = ws.all_reduce_bf16(x, out, **kwargs)
        assert result.shape == x.shape and result.dtype == x.dtype
        assert result is out if provided_out else result is not x
        native.nvls_allreduce_bf16.assert_called_once_with(x, result, max_ctas or 0, False)
    finally:
        ws._native = None


def test_allreduce_wrapper_rejects_negative_budget_before_allocation(monkeypatch):
    from unittest.mock import Mock

    ws = object.__new__(mxfp4_decode.MoeNvlinkIpcWorkspace)
    native = ws._native = Mock()
    allocate = Mock(side_effect=AssertionError("unexpected allocation"))
    monkeypatch.setattr(torch, "empty_like", allocate)
    try:
        with pytest.raises(ValueError, match="max_ctas must be nonnegative"):
            ws.all_reduce_bf16(torch.ones(1, 8, dtype=torch.bfloat16), max_ctas=-1)
        allocate.assert_not_called()
        native.nvls_allreduce_bf16.assert_not_called()
    finally:
        ws._native = None


def test_nvls_one_shot_allreduce_layout_and_dispatch(_nvls_host_contract):
    source, launcher = _native_sources()
    assert "kArOneShotBytes = 512 * 1024" in source
    assert "kCoResArOneShotBytes = 256 * 1024" in source
    payloads = [0, 16, 256 * 1024, 256 * 1024 + 16, 512 * 1024 - 16, 512 * 1024, 512 * 1024 + 16]
    assert _nvls_host_contract("a", [(n, 0, 0) for n in payloads]) == [(1,)] * 6 + [(0,)]
    assert "kArThreads = 1024" in source
    assert "__launch_bounds__(kThreads, 1) void nvls_allreduce_bf16" in source
    launch = _cpp_body(launcher, "void all_reduce(")
    assert "max_ctas > 0 ? kCoResArOneShotBytes : kArOneShotBytes" in launch
    assert "x.nbytes() <= one_shot_limit" in launch
    assert 'TORCH_CHECK(max_ctas >= 0, "max_ctas must be nonnegative")' in launch
    assert "const int cap = max_ctas > 0 ? std::min(grid_cap_, max_ctas) : grid_cap_" in launch
    assert "cfg.blockDim = threads" in launch
    assert "cfg.blockDim = kArThreads" in launch
    assert "(vecs + threads - 1) / threads" in launch
    assert "cfg.gridDim = std::min(blocks, cap)" in _cpp_body(launch, "if (one_shot)")
    assert "cfg.gridDim = std::min(grid_cap_, max_ctas)" in launch
    assert "cfg.gridDim = std::min(grid_cap_, target_blocks)" in launch
    assert "std::max(32, (vecs / kPeers + 31) / 32)" in launch
    assert "nvls_allreduce_bf16<true, kPeerThreads>" in launch
    assert "nvls_allreduce_bf16<true, kArThreads>" in launch
    assert "require_resident(nvls_allreduce_bf16<true, kPeerThreads>, kPeerThreads, 0, grid_cap_)" in launcher
    assert 'pybind11::arg("max_ctas") = 0' in launcher
    body = _cpp_body(source, "void nvls_allreduce_bf16(")
    two_shot = _cpp_body(body, "if constexpr (two_shot)")
    assert "ld_sys_u4(" not in two_shot
    assert (
        two_shot.index("mc_barrier_rel_acq(ws, ws.semaphores().ar_done[blockIdx.x])")
        < two_shot.index("load_bf16_vector(reinterpret_cast<const __nv_bfloat16*>(local + i))")
    )
    assert "require_resident(nvls_allreduce_bf16<false>, kPeerThreads, 0, grid_cap_)" in launcher
    assert "require_resident(nvls_allreduce_bf16<true>, kArThreads, 0, grid_cap_)" in launcher
    assert "sum_peers<true>" in body and "refill(" not in body
    assert (body.index("push_vector<true>") < body.index("push_remote_peers(")
            < body.index("if constexpr (kEarlyPdl)") < body.index("sum_peers<true>")
            < body.index("sum_peers_skip_self<true>"))
    assert body.index("store_bf16_vector(out + i * 8, v)") < body.index("if constexpr (!kEarlyPdl)") < body.index("finish_phase(")
    assert "const int threads = max_ctas == 0 && vecs <= 16 * (kResidualHidden / 8)" in launch
    assert "? kArOneShotThreads : kPeerThreads" in launch
    assert "threads == kArOneShotThreads ? std::max(1, (vecs + 31) / 32)" in launch
    assert "const bool early_pdl = one_shot && max_ctas == 0;" in launch
    assert "require_resident(nvls_allreduce_bf16<false, kArOneShotThreads, true, true>, kArOneShotThreads" in launcher
    assert "require_resident(nvls_allreduce_bf16<false, kPeerThreads, true, true>, kPeerThreads" in launcher
    assert "? nvls_allreduce_bf16<false, kArOneShotThreads, true, true>" in launch
    assert ": nvls_allreduce_bf16<false, kPeerThreads, true, true>" in launch
    cases = [
        (cap, h, 0)
        for cap in (1, 8, 16, 32, 64, 128, 256, 360, 512)
        for h in _NVLS_HIDDEN_WIDTHS
    ]
    for (capacity, hidden, _), row in zip(
        cases, _nvls_host_contract("l", cases)
    ):
        total, sem_bytes, ag_offset, *tail = row
        ag_bytes = tail.pop()
        regions = list(zip(tail[::2], tail[1::2]))
        previous_end = (sem_bytes + 127) // 128 * 128
        expected = [
            capacity * 8 * ((hidden // 8 + hidden // 256 + 15) // 16 * 16),
            min(capacity, 256) * 8 * hidden * 2,
            capacity * hidden * 2,
            capacity * 8 * 4,
            capacity * hidden * 2,
            8 * min(capacity * 7168 * 2, 512 * 1024),
            capacity * 7168 * 2,
            capacity * 7168 * 2,
            capacity * 1024 * 2,
        ]
        assert len(regions) == len(expected)
        for (offset, slot_bytes), size in zip(regions, expected):
            assert offset == previous_end and offset % 16 == 0
            assert slot_bytes == (size + 15) // 16 * 16
            previous_end = offset + 2 * slot_bytes
        assert ag_offset == (previous_end + 127) // 128 * 128
        assert total == ag_offset + ag_bytes
        pull_offset, pull_slot_bytes = regions[-1]
        assert pull_offset % 32 == 0 and pull_slot_bytes % 32 == 0
        ar_slot_bytes = regions[5][1]
        for payload in (0, 16, 16 * 7168 * 2, 256 * 1024, 1024 * 1024, 1024 * 1024 + 16):
            if payload <= capacity * 7168 * 2 and payload <= 512 * 1024:
                assert 8 * max(16, payload) <= ar_slot_bytes


def test_implicit_ipc_teardown_waits_only_for_local_reads(monkeypatch):
    from unittest.mock import Mock

    sync = Mock()
    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    monkeypatch.setattr(
        dist,
        "barrier",
        Mock(side_effect=AssertionError("collective during GC")),
    )
    ws = mxfp4_decode.MoeNvlinkIpcWorkspace.__new__(
        mxfp4_decode.MoeNvlinkIpcWorkspace
    )
    ws.device, ws._native = torch.device("cuda", 3), object()
    del ws
    sync.assert_called_once_with(torch.device("cuda", 3))


def test_moe_ipc_rejects_capture_before_contacting_peers(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="before CUDA graph capture"):
        mxfp4_decode.MoeNvlinkIpcWorkspace(None, "cuda", 64, 3584)


def test_moe_ipc_requires_eight_ranks(monkeypatch):
    monkeypatch.setattr(dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda out, value, group: out.__setitem__(0, value),
    )
    with pytest.raises(RuntimeError, match="eight-rank"):
        mxfp4_decode.MoeNvlinkIpcWorkspace(None, "cpu", 64, 3584)


def _plan(device, capacity, *, local=4, workspace=None, top_k=16):
    # All FP4 nibbles are legal in shuffled storage. Shuffling constant
    # E8M0 bytes preserves their value, so no preparatory backend is needed.
    h, inter = 3584, 384

    def matrix(rows, cols):
        return (
            torch.randint(
                256, (local, rows, cols // 2), dtype=torch.uint8, device=device
            ),
            torch.full(
                (local, rows * (cols // 32)),
                121,
                dtype=torch.uint8,
                device=device,
            ),
        )

    return mxfp4_decode.prepare(
        *matrix(2 * inter, h),
        *matrix(h, inter),
        num_experts=896,
        top_k=top_k,
        expert_start=0,
        max_tokens=capacity,
        workspace=workspace,
    )


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="requires SM100/SM103",
)
def test_split_route_matches_serial_plan():
    device = torch.device("cuda", torch.cuda.current_device())
    plan = _plan(device, 512)
    side = torch.cuda.Stream()
    main = torch.cuda.current_stream()
    for b in (1, 64, 65, 128, 129, 256, 257, 512):
        q = torch.randn(b, 3584, device=device).to(torch.float8_e4m3fn)
        sf = torch.full((b, 112), 127, dtype=torch.uint8, device=device)
        ids = torch.arange(16, dtype=torch.int32, device=device).repeat(b, 1)
        ids[2::3] = -1
        scores = torch.rand(b, 16, device=device)
        expected = torch.empty_like(q, dtype=torch.bfloat16)
        result = torch.empty_like(expected)
        plan.run(q, sf, ids, scores, expected)
        with pytest.raises(RuntimeError, match="matching route"):
            plan.run_routed(q, sf, ids, scores, result)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            plan.route(ids)
        main.wait_stream(side)
        plan.run_routed(q, sf, ids, scores, result)
        assert torch.equal(result, expected)
        with pytest.raises(RuntimeError, match="matching GEMM"):
            plan.finalize_routed(ids, scores, result)
        plan.route(ids)
        plan.run_routed_gemm(q, sf, ids, scores)
        with pytest.raises(RuntimeError, match="matching route"):
            plan.run_routed_gemm(q, sf, ids, scores)
        for wrong_ids, wrong_scores in (
            (ids.clone(), scores),
            (ids, scores.clone()),
        ):
            with pytest.raises(RuntimeError, match="matching GEMM"):
                plan.finalize_routed(wrong_ids, wrong_scores, result)
        plan.finalize_routed(ids, scores, result)
        assert torch.equal(result, expected)
        with pytest.raises(RuntimeError, match="matching GEMM"):
            plan.finalize_routed(ids, scores, result)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="requires SM100/SM103",
)
def test_split_gemm_rejects_overwritten_workspace_and_invalid_outputs():
    device = torch.device("cuda", torch.cuda.current_device())
    workspace = mxfp4_decode.create_workspace(
        device,
        num_experts=896,
        top_k=16,
        hidden=3584,
        inter=384,
        max_tokens=2,
    )
    first, second = (_plan(device, 2, workspace=workspace) for _ in range(2))
    q = torch.zeros(2, 3584, device=device, dtype=torch.float8_e4m3fn)
    sf = torch.full((2, 112), 127, device=device, dtype=torch.uint8)
    ids = torch.arange(16, device=device, dtype=torch.int32).repeat(2, 1)
    scores = torch.ones(2, 16, device=device)
    out = torch.empty(2, 3584, device=device, dtype=torch.bfloat16)
    first.route(ids)
    first.run_routed_gemm(q, sf, ids, scores)
    with pytest.raises(RuntimeError, match="matching GEMM"):
        first.finalize_routed(ids[:1], scores[:1], out[:1])
    second.route(ids)
    with pytest.raises(RuntimeError, match="matching GEMM"):
        first.finalize_routed(ids, scores, out)
    second.run_routed_gemm(q, sf, ids, scores)
    with pytest.raises(RuntimeError, match="matching GEMM"):
        first.finalize_routed(ids, scores, out)
    second.finalize_routed(ids, scores, out)
    for ipc_weight, output, error in (
        (None, out.float(), "out requires"),
        (torch.ones(3584, device=device), out, "norm weight"),
    ):
        first.route(ids)
        first.run_routed_gemm(q, sf, ids, scores)
        with pytest.raises(RuntimeError, match=error):
            first.finalize_routed(ids, scores, output, None, ipc_weight)
        with pytest.raises(RuntimeError, match="matching GEMM"):
            first.finalize_routed(ids, scores, out)
    # A fresh route recovers after rejected finalization.
    first.run(q, sf, ids, scores, out)
    torch.cuda.synchronize()


def _reference_quant(columns, live):
    """Quantize independently over each row's 32-column groups, then gather."""
    b, cols = columns.shape
    groups = columns.float().view(b, -1, 32)
    tiny = torch.finfo(torch.float32).tiny
    groups = torch.where(
        groups.abs() < tiny,
        torch.copysign(torch.zeros_like(groups), groups),
        groups,
    )
    maximum = groups.abs().amax(-1) / 448
    exponent = torch.ceil(torch.log2(maximum))
    scales = torch.where(maximum < tiny, 0, 127 + exponent).byte()
    inv = torch.where(scales == 0, 0, torch.exp2(-exponent))
    values = groups * inv.unsqueeze(-1)
    local_q = values.reshape(b, cols).to(torch.float8_e4m3fn).view(torch.uint8)
    local_q[live:] = 0
    scales[live:] = 0
    packed = torch.cat((local_q, scales), 1).contiguous()
    peers = [torch.empty_like(packed) for _ in range(8)]
    dist.all_gather(peers, packed)
    return (
        torch.cat([p[:, :cols] for p in peers], 1),
        torch.cat([p[:, cols:] for p in peers], 1),
    )


def _assert_bf16_ulps(actual, reference, limit):
    # Fold signed-magnitude BF16 around zero so adjacent finite values have
    # adjacent integer keys and both signs of zero compare equal.
    def ordered(t):
        assert t.dtype == torch.bfloat16 and t.isfinite().all()
        bits = t.contiguous().view(torch.int16).int()
        return torch.where(bits < 0, -32768 - bits, bits)

    distances = (ordered(actual) - ordered(reference)).abs()
    distance = distances.max().item()
    if distance > limit:
        worst = distances.flatten().argmax().item()
        max_abs = (actual.float() - reference.float()).abs().max().item()
        pytest.fail(
            f"maximum BF16 distance {distance} ULPs (limit {limit}); "
            f"shape={tuple(actual.shape)}, "
            f"worst actual={actual.flatten()[worst].item()} "
            f"vs ref={reference.flatten()[worst].item()}, max_abs={max_abs}"
        )


def _gpu_worker(rank, rendezvous):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=8,
        timeout=timedelta(minutes=2),
    )
    torch.manual_seed(92 + rank)
    capacity, h, cols = 129, 3584, 448
    ws = mxfp4_decode.MoeNvlinkIpcWorkspace(
        dist.group.WORLD, device, capacity, h
    )
    plan = _plan(device, capacity)
    router = torch.cuda.Stream()
    norm = torch.linspace(0.5, 1.5, h, device=device).bfloat16()
    comparisons = []
    snapshots = []
    for b in (1, 129, 33):
        front = torch.empty(b, cols + 65, device=device, dtype=torch.bfloat16)
        columns = front[:, 17 : 17 + cols]  # offset, non-contiguous row stride
        valid = torch.tensor([b], device=device, dtype=torch.int32)
        q = torch.empty(b, h, device=device, dtype=torch.float8_e4m3fn)
        sf = torch.empty(b, h // 32, device=device, dtype=torch.uint8)
        base_ids = torch.arange(16, device=device, dtype=torch.int32).repeat(
            b, 1
        )
        ids = base_ids.clone()
        weights = torch.rand(b, 16, device=device)
        partial = torch.empty(b, h, device=device, dtype=torch.bfloat16)
        local = torch.empty_like(
            partial[:, :cols], memory_format=torch.contiguous_format
        )
        main = torch.cuda.current_stream()

        def fused(
            ids=ids,
            columns=columns,
            valid=valid,
            q=q,
            sf=sf,
            weights=weights,
            local=local,
        ):
            router.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(router):
                plan.route(ids)
            ws.front_mxfp8_quant_allgather(columns, valid, q, sf)
            torch.cuda.current_stream().wait_stream(router)
            plan.run_routed(q, sf, ids, weights, local, ws.native, norm, 1e-5)

        graph = torch.cuda.CUDAGraph()
        for run, live in enumerate((b, max(0, b - 2), 0, b)):
            valid.fill_(live)
            front.normal_()
            columns[:, :32] = 0  # a live all-zero scale group
            columns[:, 32:64] = (rank + 1) * (1 + run)
            columns[:, 64:96] = 2.0**-118  # scale product underflows to zero
            columns[:, 96:128] = 2.0**-116
            columns[:, 97] = 2.0**-129  # subnormal within a live scale group
            ids.copy_(base_ids)
            ids[:, 0] = 0 if run % 2 == 0 else -1
            ids[live:] = -1
            weights.uniform_()
            expected_q, expected_sf = _reference_quant(columns, live)
            plan.run(
                expected_q.view(torch.float8_e4m3fn),
                expected_sf,
                ids,
                weights,
                partial,
            )
            total = partial.float()
            dist.all_reduce(total)
            total = total.bfloat16().float()
            normalized = total * torch.rsqrt(
                total.square().mean(-1, keepdim=True) + 1e-5
            )
            expected_local = (normalized * norm.float()).bfloat16()[
                :, rank * cols : (rank + 1) * cols
            ]
            if run == 0:
                fused()
            elif run == 1:
                with torch.cuda.graph(graph):
                    fused()
                graph.replay()
            else:
                graph.replay()
            comparisons.append(
                (
                    q.view(torch.uint8).clone(),
                    expected_q,
                    sf.clone(),
                    expected_sf,
                    local.clone(),
                    expected_local,
                )
            )
        # Queue replays without intervening NCCL or host synchronization. Every
        # replay sees different routing weights and reuses the same peer slots.
        for multiplier in (0.0, 1.0, 0.0, 1.0):
            weights.fill_(multiplier)
            graph.replay()
            snapshots.append(local.clone())
        main.synchronize()
        del graph
    ws.close()
    dist.destroy_process_group()
    # Rank-local assertions only after the last collective.
    for offset in range(0, len(snapshots), 4):
        first, second, third, fourth = snapshots[offset : offset + 4]
        assert first.count_nonzero().item() == 0 and torch.equal(third, first)
        assert second.count_nonzero().item() > 0 and torch.equal(fourth, second)
    for q, expected_q, sf, expected_sf, local, expected_local in comparisons:
        assert torch.equal(q, expected_q)
        assert torch.equal(sf, expected_sf)
        _assert_bf16_ulps(
            local, expected_local, 1 if local.size(0) <= 32 else 4
        )


@pytest.mark.skipif(
    torch.cuda.device_count() < 8
    or any(
        torch.cuda.get_device_capability(i) not in ((10, 0), (10, 3))
        for i in range(8)
    ),
    reason="requires eight peer-connected SM100/SM103 GPUs",
)
def test_fused_peer_ops_eager_and_graph(tmp_path):
    _spawn_with_watchdog(_gpu_worker, tmp_path / "rendezvous", seconds=240)


def _ordered_two_stream_worker(rank, rendezvous):
    from batchgen.ops.gemm.small_m_bf16 import small_m_bf16_linear

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=8,
        timeout=timedelta(minutes=2),
    )
    torch.manual_seed(519 + rank)
    hidden, latent, up_local, top_k, experts = 7168, 3584, 896, 16, 896
    ws = mxfp4_decode.MoeNvlinkIpcWorkspace(
        dist.group.WORLD, device, 512, latent
    )
    assert ws.has_nvls_multicast
    plan = _plan(device, 512, local=experts)
    shared_stream, main = torch.cuda.Stream(), torch.cuda.Stream()
    front_done = torch.cuda.Event()
    norm = torch.linspace(0.5, 1.5, latent, device=device).bfloat16()
    up_weight = (
        torch.randn(up_local, latent, device=device) / latent
    ).bfloat16()
    comparisons = []
    for b in (1, 64, 128, 512):
        columns = torch.randn(b, latent // 8, device=device).bfloat16()
        valid = torch.tensor([b], device=device, dtype=torch.int32)
        ids = (
            torch.arange(b * top_k, device=device, dtype=torch.int32).reshape(
                b, top_k
            )
            % experts
        )
        scores = torch.rand(b, top_k, device=device)
        shared = torch.randn(b, hidden, device=device).bfloat16()

        def buffers(b=b, shared=shared):
            return SimpleNamespace(
                q=torch.empty(
                    b, latent, device=device, dtype=torch.float8_e4m3fn
                ),
                sf=torch.empty(
                    b, latent // 32, device=device, dtype=torch.uint8
                ),
                shared=torch.empty_like(shared),
                normalized=torch.empty(
                    b, latent, device=device, dtype=torch.bfloat16
                ),
                up=torch.empty(
                    b, up_local, device=device, dtype=torch.bfloat16
                ),
                out=torch.empty_like(shared),
            )

        serial, concurrent = buffers(), buffers()

        def sequence(
            out,
            split,
            ids=ids,
            columns=columns,
            valid=valid,
            scores=scores,
            shared=shared,
        ):
            plan.route(ids)
            ws.front_mxfp8_quant_allgather(columns, valid, out.q, out.sf)
            if split:
                front_done.record(main)
                with torch.cuda.stream(shared_stream):
                    shared_stream.wait_event(front_done)
                    ws.all_reduce_bf16(shared, out.shared)
                plan.run_routed_gemm(out.q, out.sf, ids, scores)
                main.wait_stream(shared_stream)
                # A full [B, latent] output selects full_out=True natively.
                plan.finalize_routed(
                    ids, scores, out.normalized, ws.native, norm, 1e-6
                )
            else:
                ws.all_reduce_bf16(shared, out.shared)
                plan.run_routed(
                    out.q,
                    out.sf,
                    ids,
                    scores,
                    out.normalized,
                    ws.native,
                    norm,
                    1e-6,
                )
            small_m_bf16_linear(out.normalized, up_weight, out=out.up)
            ws.allgather_add_bf16(out.up, out.shared, out.out)

        main.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(main):
            # Initialize every lazy projection resource before capture.
            sequence(serial, False)
            sequence(concurrent, True)
        main.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=main):
            sequence(concurrent, True)
        with torch.cuda.stream(main):
            for step in range(4):
                # Change inputs and poison outputs; stale graph results fail.
                columns.mul_(-0.5)
                shared.add_(0.25)
                scores.mul_(0.5)
                valid.fill_(b if step % 2 == 0 else b - 1)
                sequence(serial, False)
                concurrent.q.view(torch.uint8).fill_(255)
                concurrent.sf.fill_(255)
                concurrent.normalized.fill_(float("nan"))
                concurrent.shared.fill_(float("nan"))
                concurrent.out.fill_(float("nan"))
                graph.replay()
                comparisons.append(
                    tuple(
                        (
                            getattr(concurrent, name).view(torch.uint8).clone(),
                            getattr(serial, name).view(torch.uint8).clone(),
                        )
                        for name in (
                            "q",
                            "sf",
                            "shared",
                            "normalized",
                            "up",
                            "out",
                        )
                    )
                )
        main.synchronize()
        del graph
    ws.close()
    dist.destroy_process_group()
    # Complete all peer work before any rank-local parity assertion can fail.
    for replay in comparisons:
        for actual, expected in replay:
            assert torch.equal(actual, expected)


@pytest.mark.skipif(
    torch.cuda.device_count() < 8
    or any(
        torch.cuda.get_device_capability(i) not in ((10, 0), (10, 3))
        for i in range(8)
    ),
    reason="requires eight peer-connected SM100/SM103 GPUs with NVLS multicast",
)
def test_ordered_two_stream_moe_collectives_graph_replay(tmp_path):
    _spawn_with_watchdog(
        _ordered_two_stream_worker, tmp_path / "ordered-rendezvous", seconds=480
    )


def _spawn_with_watchdog(worker, rendezvous, seconds, worker_args=()):
    ctx = mp.spawn(
        worker, args=(str(rendezvous), *worker_args), nprocs=8, join=False
    )
    deadline = monotonic() + seconds
    try:
        while not ctx.join(timeout=1):
            if monotonic() >= deadline:
                pytest.fail(
                    f"eight-rank MoE IPC replay exceeded the {seconds}-second watchdog"
                )
    finally:
        for process in ctx.processes:
            if process.is_alive():
                process.kill()
            process.join()


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("pointer", [0, 4096])
@pytest.mark.parametrize("rank", range(8))
@pytest.mark.parametrize("bad_local", [False, True])
def test_multicast_workspace_selection(monkeypatch, caplog, legacy, pointer, rank, bad_local):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch.distributed._symmetric_memory as symmetric

    from batchgen_kernels.common import peer_storage

    device = torch.device("cuda:0")
    group = SimpleNamespace(group_name="test")
    peer_ptrs = [8192 + r * 1024 + 128 for r in range(8)]
    local = SimpleNamespace(data_ptr=lambda: peer_ptrs[rank] + (128 if bad_local else 0))
    get_buffer = Mock(side_effect=lambda r, shape, dtype: SimpleNamespace(data_ptr=lambda: peer_ptrs[r]))
    handle = SimpleNamespace(multicast_ptr=pointer, get_buffer=get_buffer)
    allocate, join = Mock(return_value=local), Mock(return_value=handle)
    monkeypatch.setattr(
        symmetric, "empty", None if legacy else allocate, raising=False
    )
    monkeypatch.setattr(
        symmetric, "rendezvous", None if legacy else join, raising=False
    )
    monkeypatch.setattr(
        symmetric,
        "_SymmetricMemory",
        SimpleNamespace(empty_strided_p2p=allocate, rendezvous=join),
    )
    monkeypatch.setattr(dist, "get_world_size", lambda group: 8)
    monkeypatch.setattr(dist, "get_rank", lambda group: rank)
    monkeypatch.setattr(dist, "get_backend", lambda group: "gloo")
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda out, val, group: out.__setitem__(slice(None), [val] * 8),
    )
    monkeypatch.setattr(dist, "barrier", Mock())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda i: SimpleNamespace(uuid=i)
    )
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: False
    )
    monkeypatch.setattr(mxfp4_decode, "_check_blackwell", lambda dev: dev)
    monkeypatch.setattr(peer_storage, "_check_peers", Mock())
    native = Mock(
        storage_bytes=Mock(return_value=128),
        multicast_bytes=Mock(return_value=256),
    )
    monkeypatch.setattr(
        mxfp4_decode,
        "load_extension",
        lambda *a, **kw: SimpleNamespace(MoeNvlinkIpcWorkspace=native),
    )
    unicast = Mock(return_value=(object(), object()))
    monkeypatch.setattr(peer_storage, "map_peer_storage", unicast)
    if pointer and bad_local:
        with pytest.raises(RuntimeError, match="peer mappings do not match local"):
            mxfp4_decode.MoeNvlinkIpcWorkspace(group, device, 1, 3584)
        native.assert_not_called()
        return
    ws = mxfp4_decode.MoeNvlinkIpcWorkspace(group, device, 1, 3584)
    assert ws.has_nvls_multicast is bool(pointer)
    if legacy:
        allocate.assert_called_once_with((256,), (1,), torch.uint8, device)
        join.assert_called_once_with(local, group.group_name)
    else:
        allocate.assert_called_once_with(
            (256,), dtype=torch.uint8, device=device
        )
        join.assert_called_once_with(local, group)
    if pointer:
        assert ws._local is local and ws._multicast_handle is handle
        unicast.assert_not_called()
        assert native.call_args.args[-1] == peer_ptrs
        assert native.call_args.args[2] == rank
        assert get_buffer.call_args_list == [
            ((r, (256,), torch.uint8),) for r in range(8)
        ]
    else:
        unicast.assert_called_once()
        assert any(
            r.levelname == "WARNING" and "unicast" in r.message
            for r in caplog.records
        )
    ws.close()
    assert not ws.has_nvls_multicast


def test_symmetric_pool_offsets_must_match(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch.distributed._symmetric_memory as symmetric

    pooled, dedicated = object(), object()
    first = SimpleNamespace(offset=16, multicast_ptr=272)
    final = SimpleNamespace(offset=0, multicast_ptr=512)
    allocate = Mock(return_value=dedicated)
    join = Mock(side_effect=[first, final])
    monkeypatch.setattr(
        symmetric, "empty", lambda *a, **kw: pooled, raising=False
    )
    monkeypatch.setattr(symmetric, "rendezvous", join, raising=False)
    monkeypatch.setattr(
        symmetric,
        "_SymmetricMemory",
        SimpleNamespace(empty_strided_p2p=allocate),
    )
    monkeypatch.setattr(dist, "get_world_size", lambda group: 8)

    def gather(records, record, group):
        records[:] = [record] * 8
        if record == (None, 16):
            records[7] = (None, 32)

    monkeypatch.setattr(dist, "all_gather_object", gather)
    group, device = object(), torch.device("cuda:0")
    assert mxfp4_decode._multicast_storage(group, device, 256) == (
        dedicated,
        final,
    )
    allocate.assert_called_once_with((256,), (1,), torch.uint8, device)
    assert [call.args for call in join.call_args_list] == [
        (pooled, group),
        (dedicated, group),
    ]


def _split_topk_worker(rank, rendezvous, full_out):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=8,
        timeout=timedelta(minutes=2),
    )
    torch.manual_seed(821 + rank)
    hidden, top_k = 3584, 8
    ws = mxfp4_decode.MoeNvlinkIpcWorkspace(
        dist.group.WORLD, device, 128, hidden
    )
    assert ws.has_nvls_multicast
    plan = _plan(device, 128, top_k=top_k)
    norm = torch.linspace(0.5, 1.5, hidden, device=device).bfloat16()
    cases = []
    for b in _NVLS_SPLIT_BUCKETS:
        q = torch.randn(b, hidden, device=device).to(torch.float8_e4m3fn)
        sf = torch.full(
            (b, hidden // 32), 127, dtype=torch.uint8, device=device
        )
        ids = torch.arange(top_k, dtype=torch.int32, device=device).repeat(b, 1)
        ids[1::3] = -1
        scores = torch.rand(b, top_k, device=device)
        partial = torch.empty(b, hidden, device=device, dtype=torch.bfloat16)
        plan.run(q, sf, ids, scores, partial)
        reduced = partial.float()
        dist.all_reduce(reduced)
        reduced = reduced.bfloat16().float()
        reference = (
            reduced
            * torch.rsqrt(reduced.square().mean(-1, keepdim=True) + 1e-6)
            * norm
        ).bfloat16()
        if not full_out:
            reference = reference[
                :, rank * (hidden // 8) : (rank + 1) * (hidden // 8)
            ].contiguous()
        cases.append(
            (q, sf, ids, scores, torch.empty_like(reference), reference)
        )

    def sequence():
        for q, sf, ids, scores, out, _ in cases:
            plan.route(ids)
            plan.run_routed(q, sf, ids, scores, out, ws.native, norm, 1e-6)

    sequence()
    for *_, out, reference in cases:
        _assert_bf16_ulps(out, reference, 1)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sequence()
    snapshots = []
    # Exercise the dynamic top-k specialization used by routed decode. No
    # host/NCCL synchronization separates shape transitions or the replays.
    for _ in range(4):
        for _, _, _, scores, out, reference in cases:
            scores.neg_()
            reference.neg_()
            out.fill_(float("nan"))
        graph.replay()
        snapshots.extend((out.clone(), ref.clone()) for *_, out, ref in cases)
    torch.cuda.synchronize()
    del graph
    ws.close()
    dist.destroy_process_group()
    for actual, reference in snapshots:
        _assert_bf16_ulps(actual, reference, 1)


@pytest.mark.skipif(
    torch.cuda.device_count() < 8
    or any(
        torch.cuda.get_device_capability(i) not in ((10, 0), (10, 3))
        for i in range(8)
    ),
    reason="requires eight peer-connected SM100/SM103 devices with multicast",
)
@pytest.mark.parametrize("full_out", [False, True])
def test_nvls_split_topk_eight_mixed_graph_replay(tmp_path, full_out):
    from torch._C._autograd import DeviceType
    from torch.distributed._symmetric_memory import _SymmetricMemory

    if not all(
        _SymmetricMemory.has_multicast_support(DeviceType.CUDA, i)
        for i in range(8)
    ):
        pytest.skip("CUDA device multicast support is required")
    _spawn_with_watchdog(
        _split_topk_worker,
        tmp_path / "split-topk",
        seconds=300,
        worker_args=(full_out,),
    )


def _nvls_cases(rank, device, hidden, full_out):
    cases = []
    local_hidden = hidden // 8
    for step, b in enumerate(
        (*_NVLS_SPLIT_BUCKETS, *_DECODE_BUCKETS, 1, 129, 128, 33)
    ):
        cols = torch.randint(-8, 9, (b, local_hidden), device=device).bfloat16()
        cols[:, :4] = torch.tensor([-0.0, 0.0, -448.0, 448.0], device=device)
        cols[:, 32:64] = 480.0 + 32 * (rank + step)
        live = b if b == 1 else b - 1
        valid = torch.tensor([live], device=device, dtype=torch.int32)
        ref_q, ref_sf = _reference_quant(cols, live)
        q = torch.empty_like(ref_q).view(torch.float8_e4m3fn)
        sf = torch.empty_like(ref_sf)
        projected = torch.zeros(
            b, 16, hidden, device=device, dtype=torch.bfloat16
        )
        projected[:, 0].random_(-8, 9)
        projected[:, 0, ::32] = -0.0
        projected[:, 0, 1::32] = 256.0 if rank == 0 else 0.25
        # The FP32 weighted expert sum rounds to BF16 negative zero.
        projected[:, 1, ::32] = -(2.0**-126)
        scores = torch.ones(b, 16, device=device)
        scores[:, 1] = 2.0**-16
        norm = torch.linspace(0.5, 1.5, hidden, device=device).bfloat16()
        total = projected[:, 0].float()
        dist.all_reduce(total)
        total = total.bfloat16().float()
        normalized = total * torch.rsqrt(
            total.square().mean(-1, keepdim=True) + 1e-6
        )
        ref_out = (normalized * norm).bfloat16()
        if not full_out:
            ref_out = ref_out[
                :, local_hidden * rank : local_hidden * (rank + 1)
            ]
        out = torch.empty_like(ref_out, memory_format=torch.contiguous_format)
        x = torch.randint(-8, 9, (b, 7168), device=device).bfloat16()
        x[:, ::32] = -0.0
        ref_ar = x.clone()
        dist.all_reduce(ref_ar)
        ar = torch.empty_like(x)
        cases.append(
            (
                (cols, valid, q, sf),
                (projected, scores, norm, 1e-6, out),
                (x, ar),
                (ref_q, ref_sf, ref_out, ref_ar),
            )
        )
    return cases


def _nvls_worker(rank, rendezvous, hidden, full_out):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=8,
        timeout=timedelta(minutes=2),
    )
    torch.manual_seed(312 + rank)
    ws = mxfp4_decode.MoeNvlinkIpcWorkspace(
        dist.group.WORLD, device, 512, hidden
    )
    assert ws.has_nvls_multicast is True
    cases = _nvls_cases(rank, device, hidden, full_out)

    def sequence():
        # Each kernel sees the entire shape transition sequence without an
        # intervening collective that could hide a slow peer or a reset race.
        for front, _, _, _ in cases:
            ws.front_mxfp8_quant_allgather(*front)
        for _, fin, _, _ in cases:
            ws.moe_finalize_ar_rmsnorm(*fin)
        for index, (_, _, ar, _) in enumerate(cases):
            ws.all_reduce_bf16(*ar, max_ctas=(0, 4, 8)[index % 3])

    def check_sequence():
        for front, fin, ar, refs in cases:
            assert torch.equal(front[2].view(torch.uint8), refs[0])
            assert torch.equal(front[3], refs[1])
            _assert_bf16_ulps(
                fin[-1], refs[2], 1 if fin[-1].size(0) <= 128 else 4
            )
            assert torch.equal(ar[1], refs[3])

    sequence()
    check_sequence()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sequence()
    # Change the static graph inputs so stale eager outputs cannot pass.
    for front, fin, ar, refs in cases:
        front[0][:, 32:64].mul_(2)
        live = front[0].size(0)
        if live > 1:
            live -= 1
        new_q, new_sf = _reference_quant(front[0], live)
        refs[0].copy_(new_q)
        refs[1].copy_(new_sf)
        fin[0].neg_()
        refs[2].neg_()
        ar[0].neg_()
        refs[3].neg_()
        front[2].view(torch.uint8).fill_(255)
        front[3].fill_(255)
        fin[-1].fill_(float("nan"))
        ar[-1].fill_(float("nan"))

    # Alternate the workspace halves without host or NCCL
    # synchronization between consecutive replays of the mixed-size graph.
    for _ in range(4):
        graph.replay()
    check_sequence()
    del graph

    for shape in [(b, 7168) for b in (1, 8, 16, 32, 64, 128, 256, 360, 512)] + [
        (0, 7168),
        (1, 1, 8),
        (1, 1, 524288),
        (1, 1, 524296),
    ]:
        # Offset the otherwise contiguous input by one BF16. The last case
        # also has an uneven number of vectors in the reduce-scatter shards.
        x = (
            torch.randint(-6, 7, (math.prod(shape) + 1,), device=device)
            .bfloat16()[1:]
            .view(shape)
        )
        x[..., ::8] = -0.0
        expected = x.clone()
        dist.all_reduce(expected)
        result = ws.all_reduce_bf16(x)
        assert result is not x and torch.equal(result, expected)
        assert ws.all_reduce_bf16(x, x) is x and torch.equal(x, expected)
    # Small-B one-shot path accumulates in FP32 so 256.0 + 7 * 0.25 rounds to 258.0.
    for rows in (1, 16):
        x_small = torch.full(
            (rows, 7168),
            256.0 if rank == 0 else 0.25,
            device=device,
            dtype=torch.bfloat16,
        )
        expected_small = x_small.float()
        dist.all_reduce(expected_small)
        assert torch.equal(ws.all_reduce_bf16(x_small), expected_small.bfloat16())
    # Larger batches cross onto the two-shot multimem.ld_reduce path.
    x_large = torch.full(
        (128, 7168),
        float(rank + 1),
        device=device,
        dtype=torch.bfloat16,
    )
    expected_large = x_large.float()
    dist.all_reduce(expected_large)
    assert torch.equal(ws.all_reduce_bf16(x_large), expected_large.bfloat16())
    large_out = torch.empty_like(x_large)
    ar_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(ar_graph):
        ws.all_reduce_bf16(x_large, large_out)
    ar_replays = []
    for _ in range(4):
        x_large.neg_()
        expected_large.neg_()
        large_out.fill_(float("nan"))
        ar_graph.replay()
        ar_replays.append((large_out.clone(), expected_large.bfloat16()))
    for actual, expected in ar_replays:
        assert torch.equal(actual, expected)
    del ar_graph
    with pytest.raises(ValueError, match="max_ctas must be nonnegative"):
        ws.all_reduce_bf16(x_small, max_ctas=-1)
    with pytest.raises(RuntimeError, match="max_ctas must be nonnegative"):
        ws.native.nvls_allreduce_bf16(x_small, torch.empty_like(x_small), -1)
    with pytest.raises(RuntimeError, match="expected projected"):
        ws.moe_finalize_ar_rmsnorm(
            torch.empty(0, 16, hidden, device=device, dtype=torch.bfloat16),
            torch.empty(0, 16, device=device),
            torch.ones(hidden, device=device, dtype=torch.bfloat16),
            1e-6,
            torch.empty(
                0,
                hidden if full_out else hidden // 8,
                device=device,
                dtype=torch.bfloat16,
            ),
        )
    ws.close()
    dist.destroy_process_group()


@pytest.mark.skipif(
    torch.cuda.device_count() < 8
    or any(
        torch.cuda.get_device_capability(i) not in ((10, 0), (10, 3))
        for i in range(8)
    ),
    reason="requires eight SM100/SM103 devices on NVSwitch",
)
@pytest.mark.parametrize("hidden", _NVLS_HIDDEN_WIDTHS)
@pytest.mark.parametrize("full_out", [False, True])
def test_nvls_mixed_sizes_eager_and_graph(tmp_path, hidden, full_out):
    from torch._C._autograd import DeviceType
    from torch.distributed._symmetric_memory import _SymmetricMemory

    if not all(
        _SymmetricMemory.has_multicast_support(DeviceType.CUDA, i)
        for i in range(8)
    ):
        pytest.skip("CUDA device multicast support is required")
    # Cover partial warps, register/shared tails, and both sides of dispatch.
    _spawn_with_watchdog(
        _nvls_worker,
        tmp_path / "nvls",
        seconds=300,
        worker_args=(hidden, full_out),
    )


def test_allgather_add_pdl_and_workspace_contract():
    source, launcher = _native_sources()
    assert "kAgThreads = 128" in source
    assert "__launch_bounds__(kThreads, 1) void allgather_add_bf16" in source
    body = _cpp_body(source, "void allgather_add_bf16(")
    wait = body.index("cudaGridDependencySynchronize();")
    trigger = body.rindex("cudaTriggerProgrammaticLaunchCompletion();")
    phases = [m.start() for m in re.finditer(r"load_phase\(", body)]
    assert len(phases) == 2 and phases[0] < wait < phases[1]
    for ptr in ("local_slice", "addend"):
        assert (
            wait
            < body.index(f"{ptr} = pdl_acquire_ptr({ptr})")
            < body.index(f"load_bf16_vector({ptr}")
        )
    assert (
        body.index("load_bf16_vector(addend")
        < body.index("store_bf16_vector(out")
        < trigger
    )
    assert body.index("store_bf16_vector(out") < body.rindex("__syncthreads();") < trigger
    assert "refill(" not in body
    assert trigger < body.index("finish_phase(")
    assert (body.index("push_vector<true>") < body.index("push_remote_peers(")
            < body.index("if constexpr (kEarlyPdl)") < body.index("wait_bf16_vector<true>"))
    assert (
        body.index("sanitize_vector(v)")
        < body.index("push_vector<true>(")
        < body.index("push_remote_peers(")
        < body.index("wait_bf16_vector<true>(")
    )
    assert body.index("load_bf16_vector(addend") < body.index("wait_bf16_vector<true>(")
    send = _cpp_body(body, "for (size_t idx = global_tid;")
    assert "load_bf16_vector(local_slice + idx * 8)" in send
    assert "rank_offset + idx * sizeof(uint4)" in send
    assert "/" not in send and "%" not in send
    assert "ws.dense_slice(ws.peers[ws.rank], slot, peer, rows, vecs) + size_t(row) * vecs + col" in body
    for removed in (
        "publish_ready",
        "wait_ready",
        "refill_ready",
        "for (int row",
    ):
        assert removed not in body
    assert "rows = max(tokens, 1), vecs = tokens ? cols / 8 : 1" in body
    assert "make_uint4(0, 0, 0, 0)" in body
    assert "send_count = size_t(rows) * vecs" in body
    assert "recv_count = size_t(rows) * kPeers * vecs" in body
    flat_loop = (
        "for (size_t idx = global_tid;"
    )
    assert body.count(flat_loop) == 2
    assert body.count("idx += stride") == 2
    assert body.count("idx < recv_count") == 1
    receive = _cpp_body(
        body[body.index("const size_t recv_count") :], flat_loop
    )
    output = _cpp_body(receive, "if (tokens)")
    assert "wait_bf16_vector" not in output
    assert (
        "add_vector(unpack_bf16_vector(value), unpack_bf16_vector(extra))"
        in output
    )
    assert "store_bf16_vector(out + offset, pack_bf16_vector(sum))" in output
    assert "push_vector<true>(" in body and "push_remote_peers(" in body
    launch = _cpp_body(launcher, "void allgather_add(")
    assert "rows = std::max(b, 1), vecs = b ? cols / 8 : 1" in launch
    assert "total_recv = size_t(rows) * kPeers * vecs" in launch
    assert (
        "blocks = std::max(1, int((total_recv + vectors_per_cta - 1) / vectors_per_cta))"
        in launch
    )
    assert "config(1, grid)" in launch
    # config's unicast default is row-based; both transports need the flat grid.
    assert "cfg.gridDim = grid" in launch
    assert "cfg.blockDim = threads" in launch
    assert "cfg.numAttrs = pdl_attrs_;" in launch
    assert "Cooperative" not in launch and "cudaLaunchKernelEx" in launch
    assert "kMaxAgCols = 1024" in source
    assert "size_t(2) * capacity * kPeers * kMaxAgCols" in source
    workspace = _cpp_body(source, "struct GatherWorkspace")
    assert _cpp_body(workspace, "size_t data_offset(").strip() == "return 128;"
    assert "ready(" not in workspace
    init = _cpp_body(launcher, "void initialize_gather(")
    assert "const int rows = threads == kAgThreads ? std::min(capacity_, 8)" in init
    assert "std::min(capacity_, 8) : capacity_;" in init
    assert "for (int threads : {kAgThreads, kAgWideThreads})" in init
    constructor = launcher[
        launcher.index("MoeNvlinkIpcWorkspace(at::Tensor buffer,"):
        launcher.index("MoeNvlinkIpcWorkspace(std::vector<at::Tensor>")
    ]
    gather_occupancy = _cpp_body(constructor, "for (bool early_pdl : {false, true})")
    assert "const int rows = threads == kAgThreads ? std::min(capacity_, 8)" in gather_occupancy
    assert "std::min(capacity_, 8) : capacity_;" in gather_occupancy
    assert "for (int threads : {kAgThreads, kAgWideThreads})" in gather_occupancy
    assert "require_resident(gather_kernel(threads, early_pdl, use_mc)" in gather_occupancy
    assert "max_recv = size_t(rows) * kPeers * (kMaxAgCols / 8)" in init
    assert (
        "max_grid = std::min(grid_cap_, int((max_recv + vectors_per_cta - 1) / vectors_per_cta))"
        in init
    )
    assert "TORCH_CHECK(max_grid <= sms * blocks" in init
    assert "&blocks, kernel, threads, 0" in init
    assert "gather_kernel(threads, early_pdl, use_mc)" in init
    select = _cpp_body(launcher, "static auto gather_kernel_impl(")
    for early in ("false", "true"):
        for mc in ("false", "true"):
            assert f"allgather_add_bf16<kThreads, {mc}, {early}>" in select
    widths = _cpp_body(launcher, "static auto gather_kernel(")
    assert "threads == kAgThreads ? gather_kernel_impl<kAgThreads>" in widths
    assert ": gather_kernel_impl<kAgWideThreads>" in widths
    assert "kAgThreads = 128" in source and "kAgWideThreads = 512" in source
    assert "const bool early_pdl = b > 0;" in launch
    assert "const int threads = b <= 8 ? kAgThreads : kAgWideThreads" in launch
    for body in (launch, init, gather_occupancy):
        assert "vectors_per_cta = threads == kAgThreads ? 32 : threads" in body
    assert "kSmallCollectiveThreads" not in launcher
    assert "gather_has_peers" not in launcher
    assert "TORCH_CHECK(attrs.localSizeBytes == 0" in init
    assert "local.narrow(0, offset, data_offset).zero_()" in init
    assert (
        "offset + data_offset, GatherWorkspace::bytes(capacity_) - data_offset"
        in init
    )
    assert ".view(at::kInt).fill_(static_cast<int32_t>(kBfEmpty))" in init
    assert "initialize_gather(buffer, nvls_.off_ag)" in launcher
    assert "initialize_gather(buffers_[rank], ws_.off_ag)" in launcher
    assert '.def("allgather_add_bf16"' in launcher


def test_allgather_add_wrapper_preserves_output_alias():
    from unittest.mock import Mock

    ws = object.__new__(mxfp4_decode.MoeNvlinkIpcWorkspace)
    ws._native = Mock()
    native = ws._native
    local = torch.empty(2, 8, dtype=torch.bfloat16)
    addend = torch.empty(2, 64, dtype=torch.bfloat16)
    assert ws.allgather_add_bf16(local, addend, addend) is addend
    native.allgather_add_bf16.assert_called_once_with(local, addend, addend, False)
    ws._native = None


def test_full_output_lamport_publication_and_deferred_refill():
    source, launcher = _native_sources()
    assert "kBfEmpty = 0x80008000u" in source
    wait = _cpp_body(source, "uint4 wait_bf16_vector(")
    assert (
        wait.index("ld_sys_u4(ptr)")
        < wait.index("vector_ready<true>(v)")
        < wait.index("return v")
    )
    assert "if constexpr (kRefillNow) refill(ptr, kBfEmpty)" in wait
    assert "if (timer_ns() - start >= timeout) __trap()" in wait
    assert "init(nvls_.fin_full, static_cast<int32_t>(kBfEmpty))" in launcher
    assert "kNvlsSlots * region.slot_bytes" in launcher
    for removed in (
        "publish_ready",
        "wait_ready",
        "refill_ready",
        "fin_full_ready",
    ):
        assert removed not in source and removed not in launcher

    body = _cpp_body(source, "void moe_finalize_ar_rmsnorm_nvls_2shot(")
    row = _cpp_body(body, "for (int row = blockIdx.x;")
    publish = _cpp_body(row, "if (full_out)")
    assert (
        publish.index("normalized_vector(")
        < publish.index("multicast_store(")
        < publish.index("sanitize_vector(v)")
    )
    assert "size_t(row) * vecs + begin + l" in publish
    assert "wait_bf16_vector" not in row and "refill(" not in row
    assert "store_bf16_vector(out" not in row
    acquire = body.index("wait_bf16_vector<false>(")
    trigger = body.index("cudaTriggerProgrammaticLaunchCompletion();")
    reset = body.index("refill(")
    assert (
        body.index(row) + len(row)
        < acquire
        < body.index("store_bf16_vector(out + idx * 8, v)")
        < trigger
    )
    assert trigger < reset < body.index("finish_phase(ctrl.fin2, phase)")
    assert (
        body.count(
            "idx < size_t(tokens) * vecs; idx += size_t(gridDim.x) * kFin2ShotThreads"
        )
        == 2
    )
    assert (
        "refill(ws.fin_full.at<uint4>(ws.local, slot) + idx, kBfEmpty)" in body
    )

    # Unicast finalize has separate epoch flags, unrelated to the removed flags.
    unicast = _cpp_body(source, "void moe_finalize_ar_rmsnorm_rs(")
    assert "release_epoch(ws.fin_full_flag(" in unicast
    assert "wait_local_peer(ws.fin_full_flag(" in unicast
    assert "off_fin_full_flags" in source


def _column_collectives_worker(rank, rendezvous, multicast):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=8,
        timeout=timedelta(minutes=2),
    )
    torch.manual_seed(508 + rank)
    latent, local_hidden, hidden = 3584, 896, 7168
    ipc = mxfp4_decode.MoeNvlinkIpcWorkspace(
        dist.group.WORLD,
        device,
        512,
        latent,
        use_multicast=multicast,
    )
    assert ipc.has_nvls_multicast == multicast
    buckets = _DECODE_BUCKETS
    norm = torch.linspace(0.5, 1.5, latent, device=device).bfloat16()
    norm[1::32] = -1
    finalize_cases, gather_cases = [], []
    for b in buckets:
        projected = torch.zeros(
            b, 16, latent, device=device, dtype=torch.bfloat16
        )
        projected[:, 0].normal_()
        projected[:, 0, ::32] = 256.0 if rank == 0 else 0.25
        projected[:, 0, 1::32] = 0
        scores = torch.ones(b, 16, device=device)
        reduced = projected[:, 0].float()
        dist.all_reduce(reduced)
        reduced = reduced.bfloat16().float()
        reference = (
            reduced
            * torch.rsqrt(reduced.square().mean(-1, keepdim=True) + 1e-6)
            * norm.float()
        ).bfloat16()
        full = torch.empty(b, latent, device=device, dtype=torch.bfloat16)
        sliced = torch.empty(
            b, latent // 8, device=device, dtype=torch.bfloat16
        )
        finalize_cases.append((projected, scores, full, sliced, reference))
    gather_shapes = [(b, local_hidden) for b in (*buckets, 64, 1, 512, 8, 0, 1)]
    gather_shapes.extend([(0, 8), (1, 8), (8, 1024), (1, local_hidden)])
    for b, cols in gather_shapes:
        local = torch.randn(b, cols, device=device, dtype=torch.bfloat16)
        local[:, ::16] = -0.0
        addend = torch.randn(b, 8 * cols, device=device, dtype=torch.bfloat16)
        addend[:, ::16] = -0.0
        gathered = torch.empty(8 * b, cols, device=device, dtype=torch.bfloat16)
        dist.all_gather_into_tensor(gathered, local)
        # Lamport transport canonicalizes signed zero before the FP32 addition.
        gathered.masked_fill_(gathered == 0, 0.0)
        reference = (
            gathered.view(8, b, cols).transpose(0, 1).reshape(b, 8 * cols)
            + addend
        )
        gather_cases.append(
            (
                local,
                addend,
                torch.empty_like(addend),
                torch.empty_like(addend),
                reference,
            )
        )

    def sequence():
        # Mix full and sliced modes on the same phase counters, and mix bucket
        # sizes without an intervening host sync or NCCL call.
        for projected, scores, full, sliced, _ in finalize_cases:
            ipc.moe_finalize_ar_rmsnorm(projected, scores, norm, 1e-6, full)
            ipc.moe_finalize_ar_rmsnorm(projected, scores, norm, 1e-6, sliced)
        for local, addend, out, alias, _ in gather_cases:
            ipc.allgather_add_bf16(local, addend, out)
            alias.copy_(addend)
            ipc.allgather_add_bf16(local, alias, alias)

    def check():
        for _, _, full, sliced, reference in finalize_cases:
            _assert_bf16_ulps(full, reference, 1 if len(full) <= 32 else 4)
            _assert_bf16_ulps(
                sliced,
                reference[:, rank * 448 : (rank + 1) * 448],
                1 if len(full) <= 32 else 4,
            )
            full_slice = full[:, rank * 448 : (rank + 1) * 448].contiguous()
            # Full Lamport output canonicalizes zero; nonzero bits must match.
            same_bits = full_slice.view(torch.int16) == sliced.view(torch.int16)
            assert torch.all(same_bits | ((full_slice == 0) & (sliced == 0)))
        for _, _, out, alias, reference in gather_cases:
            assert torch.equal(
                out.view(torch.int16), reference.view(torch.int16)
            )
            assert torch.equal(
                alias.view(torch.int16), reference.view(torch.int16)
            )

    sequence()
    check()
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture):
        sequence()
    # Mutate graph inputs so stale eager outputs cannot satisfy the checks.
    for projected, _, _, _, reference in finalize_cases:
        projected.neg_()
        reference.neg_()
    for local, addend, _, _, reference in gather_cases:
        local.neg_()
        addend.neg_()
        reference.neg_()
        # Negated exact cancellations still add to +0 under round-to-nearest.
        reference.masked_fill_(reference == 0, 0.0)
    for _ in range(4):
        capture.replay()
    check()
    del capture

    def bf16(*shape):
        return torch.empty(shape, device=device, dtype=torch.bfloat16)

    for bad in (
        bf16(513, 896),
        bf16(1, 1032),
        bf16(1, 895),
        bf16(1, 0),
        bf16(1, 896).float(),
        bf16(2, 1792)[:, ::2],
        bf16(897)[1:].view(1, 896),
    ):
        with pytest.raises(RuntimeError):
            ipc.allgather_add_bf16(bad, bf16(1, hidden), bf16(1, hidden))
    local = bf16(1, local_hidden)
    for addend, out in (
        (bf16(1, hidden - 8), bf16(1, hidden)),
        (bf16(1, hidden), bf16(1, hidden).float()),
    ):
        with pytest.raises(RuntimeError):
            ipc.allgather_add_bf16(local, addend, out)
    overlap = bf16(1, hidden + 8)
    with pytest.raises(RuntimeError, match="partially overlap"):
        ipc.allgather_add_bf16(local, overlap[:, :hidden], overlap[:, 8:])
    with pytest.raises(RuntimeError, match="local slice overlaps"):
        ipc.allgather_add_bf16(
            overlap[:, :local_hidden], bf16(1, hidden), overlap[:, :hidden]
        )
    for width in (447, 449, 3583, 3585):
        with pytest.raises(RuntimeError, match="finalize output"):
            ipc.moe_finalize_ar_rmsnorm(
                finalize_cases[0][0],
                finalize_cases[0][1],
                norm,
                1e-6,
                bf16(1, width),
            )
    ipc.close()
    dist.destroy_process_group()


@pytest.mark.skipif(
    torch.cuda.device_count() < 8
    or any(
        torch.cuda.get_device_capability(i) not in ((10, 0), (10, 3))
        for i in range(8)
    ),
    reason="requires eight peer-connected SM100/SM103 devices",
)
@pytest.mark.parametrize("multicast", [False, True], ids=["unicast", "nvls"])
def test_full_finalize_and_column_allgather_add_graph_replay(
    tmp_path, multicast
):
    if multicast:
        from torch._C._autograd import DeviceType
        from torch.distributed._symmetric_memory import _SymmetricMemory

        if not all(
            _SymmetricMemory.has_multicast_support(DeviceType.CUDA, i)
            for i in range(8)
        ):
            pytest.skip("CUDA device multicast support is required")
    _spawn_with_watchdog(
        _column_collectives_worker,
        tmp_path / "columns",
        seconds=300,
        worker_args=(multicast,),
    )


def _attn_res_collective_worker(rank, rendezvous):
    from batchgen_kernels.attention.attn_res_rmsnorm import (
        attn_res_rmsnorm_cuda,
    )

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", init_method=f"file://{rendezvous}", rank=rank,
                            world_size=8, timeout=timedelta(minutes=2))
    torch.manual_seed(917 + rank)
    ws = mxfp4_decode.MoeNvlinkIpcWorkspace(dist.group.WORLD, device, 512, 3584)
    assert ws.has_nvls_multicast
    cases = []
    for b in (1, 8, 16, 32, 64, 128, 256, 360, 512):
        partial = torch.randn(b, 7168, device=device).bfloat16() * 0.125
        # Check each CTA budget at every row count, including multi-iteration
        # one-shot sends, and retain exact rank-order FP32 reference sums.
        peers = [torch.empty_like(partial) for _ in range(8)]
        dist.all_gather(peers, partial)
        expected = peers[0].float()
        for value in peers[1:]:
            expected.add_(value.float())
        for cap in (0, 4, 8):
            ar = ws.all_reduce_bf16(partial, max_ctas=cap)
            _assert_bf16_ulps(ar, expected.bfloat16(), 1)
        for nb in (range(1, 9) if b <= 16 else (1, 4, 8)):
            # Both row and token strides differ from a contiguous bank.
            storage = torch.randn(b, 18, 7168, device=device).bfloat16()
            bank = storage[:, :2 * nb:2]
            prefix_storage = torch.randn(b, 3, 7168, device=device).bfloat16()
            prefix = prefix_storage[:, 1]
            cw = torch.randn(7168, device=device) * 0.01
            weight = (torch.randn(7168, device=device) * 0.05 + 1).bfloat16()
            local = torch.randn(b, 896, device=device).bfloat16() * 0.125
            addend = torch.randn(b, 7168, device=device).bfloat16() * 0.125
            for gather, with_prefix, write in ((False, False, True), (False, True, True),
                                                (True, True, False), (True, True, True)):
                p = prefix if with_prefix else None
                target_storage = torch.full((b, 3, 7168), 19, device=device, dtype=torch.bfloat16)
                target = target_storage[:, 1]
                case_bank = bank
                if gather and write:
                    # Boundary output shares the bank allocation but occupies
                    # an unused column. No active bank row may be overwritten.
                    target_storage = storage.clone()
                    target_storage[:, 16:].fill_(19)
                    target = target_storage[:, 17]
                    case_bank = target_storage[:, :2 * nb:2]
                out = torch.empty_like(partial)
                inputs = (local, addend) if gather else (partial,)
                op = ws.allgather_add_attn_res_rmsnorm if gather else ws.ar_attn_res_rmsnorm
                cases.append(SimpleNamespace(
                    op=op, inputs=inputs, prefix=p, bank=case_bank, cw=cw, weight=weight,
                    out=out, target=target, target_storage=target_storage, write=write,
                    gather=gather, bank_copy=case_bank.clone(),
                ))

    def oracle(case):
        if case.gather:
            reduced = torch.empty_like(case.out)
            ws.allgather_add_bf16(*case.inputs, reduced)
        else:
            reduced = ws.all_reduce_bf16(case.inputs[0])
        merged = reduced if case.prefix is None else case.prefix + reduced
        if case.prefix is None:
            norm = attn_res_rmsnorm_cuda(reduced, case.bank, case.cw, case.weight, 1e-6, 1e-6)
        else:
            norm = attn_res_rmsnorm_cuda(case.prefix, case.bank, case.cw, case.weight,
                                        1e-6, 1e-6, add_mode=1, add_src=reduced)
        return norm, merged

    expected = [oracle(case) for case in cases]

    def sequence():
        for case in cases:
            case.op(*case.inputs, case.prefix, case.bank, case.cw, case.weight,
                    1e-6, 1e-6, case.out, prefix_out=case.target, write_prefix_out=case.write)

    def verify(*, same_kernel=False):
        for case, (norm, merged) in zip(cases, expected):
            if same_kernel:
                assert torch.equal(case.out.view(torch.int16), norm.view(torch.int16)), (
                    case.gather, case.out.shape, case.bank.shape,
                )
            else:
                # The fused kernel can split a row across CTAs while the
                # standalone mixer accumulates two vectors per thread. Use the
                # standalone mixer's cross-tree parity contract for this result.
                torch.testing.assert_close(case.out, norm, rtol=1e-2, atol=0.015625)
            assert torch.equal(case.target, merged) if case.write else torch.all(case.target == 19)
            if case.target_storage.shape[1] == 3:
                assert torch.all(case.target_storage[:, 0] == 19)
                assert torch.all(case.target_storage[:, 2] == 19)
            else:
                assert torch.all(case.target_storage[:, 16] == 19)
            assert torch.equal(case.bank, case.bank_copy)

    sequence()
    verify()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sequence()
    # Change shared static inputs once, then regenerate the independent oracle.
    unique = set()
    for case in cases:
        for value in case.inputs:
            if value.data_ptr() not in unique:
                value.neg_()
                unique.add(value.data_ptr())
        case.out.fill_(float("nan"))
        case.target.fill_(19)
    expected = [oracle(case) for case in cases]
    sequence()
    verify()
    for case, (norm, _) in zip(cases, expected):
        norm.copy_(case.out)
        case.out.fill_(float("nan"))
        case.target.fill_(19)
    for _ in range(4):
        graph.replay()
    verify(same_kernel=True)
    del graph
    for h in (64, 576, 7104):
        for b in (1, 16, 128):
            bank = torch.randn(b, 3, h, device=device).bfloat16()
            prefix = torch.randn(b, h, device=device).bfloat16()
            weight = torch.ones(h, device=device, dtype=torch.bfloat16)
            cw = torch.randn(h, device=device) * 0.01
            partial = torch.randint(-4, 5, (b, h), device=device).bfloat16()
            for gather in (False, True):
                local = partial[:, :h // 8].contiguous()
                addend = torch.ones_like(partial)
                reduced = torch.empty_like(partial)
                if gather:
                    ws.allgather_add_bf16(local, addend, reduced)
                    op, inputs = ws.allgather_add_attn_res_rmsnorm, (local, addend)
                else:
                    ws.all_reduce_bf16(partial, reduced)
                    op, inputs = ws.ar_attn_res_rmsnorm, (partial,)
                out, updated = op(*inputs, prefix, bank, cw, weight, 1e-6, 1e-6, torch.empty_like(partial))
                merged = prefix + reduced
                assert torch.equal(updated, merged)
                rows = torch.cat((bank, merged[:, None]), dim=1).float()
                scores = (rows * torch.rsqrt(rows.square().mean(-1, keepdim=True) + 1e-6) * cw).sum(-1)
                mixed = (scores.softmax(-1).unsqueeze(1) @ rows).squeeze(1).bfloat16().float()
                reference = (mixed * torch.rsqrt(mixed.square().mean(-1, keepdim=True) + 1e-6)).bfloat16()
                torch.testing.assert_close(out, reference, rtol=0.016, atol=0.016)
    ws.close()
    dist.destroy_process_group()


@pytest.mark.skipif(
    torch.cuda.device_count() < 8
    or any(torch.cuda.get_device_capability(i) not in ((10, 0), (10, 3)) for i in range(8)),
    reason="requires eight SM100/SM103 devices on NVSwitch",
)
def test_nvls_attn_res_collectives_eight_gpu_parity_and_replay(tmp_path):
    _spawn_with_watchdog(_attn_res_collective_worker, tmp_path / "attn-res-nvls", seconds=600)


def test_nvls_attn_res_protocol_orders_flat_reduction_before_row_reads():
    root = Path(__file__).resolve().parents[2] / "batchgen_kernels/src/moe/mxfp4_decode"
    source = (root / "nvlink_attn_res.cuh").read_text()
    body = _cpp_body(source, "void nvls_attn_res_rmsnorm(")
    stages = [body.index(stage) for stage in (
        "cudaGridDependencySynchronize()", "input = pdl_acquire_ptr(args.input)",
        "mc_barrier_rel_acq(ws, ws.semaphores().ar_ready[blockIdx.x])",
        "multicast_sum(mc_in + i)",
        "mc_barrier_rel_acq(ws, ws.semaphores().ar_done[blockIdx.x])",
        "publish_fin_partial(&ws.control().attn_ar_ready[blockIdx.x]",
        "wait_fin_partial(&ws.control().attn_ar_ready[cta]",
        "cudaTriggerProgrammaticLaunchCompletion()",
        "for (int row = blockIdx.x / args.splits;", "attn_mix(cur[v]",
        "if (!pdl_triggered) cudaTriggerProgrammaticLaunchCompletion()", "finish_phase(ctr, phase)",
    )]
    assert stages == sorted(stages)
    assert "wait_bf16_vector<true>" in body and "sum_peers<true>" in body
    assert "refill(" not in body
    assert "__launch_bounds__(448, 1)" in source
    assert "args.prefix_out_stride_tok" in body and "args.bank_stride_row" in body


def test_up_projection_wrapper_preserves_output_alias():
    from unittest.mock import Mock

    native = Mock()
    ws = object.__new__(mxfp4_decode.MoeNvlinkIpcWorkspace)
    ws._native = native
    x = torch.empty(1, 64, dtype=torch.bfloat16)
    weight = torch.empty(8, 64, dtype=torch.bfloat16)
    addend = torch.empty(1, 64, dtype=torch.bfloat16)
    try:
        assert ws.up_proj_allgather_add_bf16(x, weight, addend, addend) is addend
        native.up_proj_allgather_add_bf16.assert_called_once_with(x, weight, addend, addend)
        native.up_proj_allgather_add_bf16.side_effect = RuntimeError("invalid geometry")
        with pytest.raises(RuntimeError, match="invalid geometry"):
            ws.up_proj_allgather_add_bf16(x, weight, addend, addend)
    finally:
        # A mock native workspace owns no CUDA allocations to retire.
        ws._native = None


def test_up_projection_pdl_residency_and_inline_refill_contract():
    source, launcher = _native_sources()
    body = _cpp_body(source, "void up_proj_allgather_add_bf16(")
    wait = body.index("cudaGridDependencySynchronize();")
    trigger = body.index("cudaTriggerProgrammaticLaunchCompletion();")
    assert body.index("auto& ctr = ws.counter()") < wait
    assert wait < body.rindex("load_phase(ctr)") < body.index("slot = phase & 1")
    for ptr in ("x", "addend"):
        assert wait < body.index(f"{ptr} = pdl_acquire_ptr({ptr})") < trigger
    assert body.index("multicast_store(") < body.index("wait_bf16_vector<true>(")
    assert body.index("load_bf16_vector(addend") < body.index("store_bf16_vector(out")
    assert body.index("store_bf16_vector(out") < body.rindex("__syncthreads();") < trigger
    assert trigger < body.index("finish_phase(ctr, phase)")
    assert "refill(" not in body and "__restrict__" not in body
    assert "require_resident(mxfp4_decode::up_proj_allgather_add_bf16" in launcher
    assert "attrs.localSizeBytes == 0" in _cpp_body(launcher, "auto require_resident =")
    assert '.def("up_proj_allgather_add_bf16"' in launcher
    launch = _cpp_body(launcher, "void up_proj_allgather_add_bf16(")
    assert "TORCH_CHECK(nvls_.mc" in launch
    assert "std::min(grid_cap_, b * (cols / 8))" in launch
    assert "!overlaps(x, out) && !overlaps(weight, out)" in launch
    assert "addend.data_ptr() == out.data_ptr() || !overlaps(addend, out)" in launch


def test_attn_res_streams_bank_across_score_and_mix_passes():
    root = Path(__file__).resolve().parents[2] / "batchgen_kernels/src/moe/mxfp4_decode"
    source = (root / "nvlink_attn_res.cuh").read_text()
    body = _cpp_body(source, "void nvls_attn_res_rmsnorm(")
    assert "uint4 cur[Vectors]" in body
    assert "values[NB + 1]" not in body and "cw[Vectors]" not in body
    assert body.count("attn_load_bank(bank") == 2
    assert body.index("attn_load_bank(bank") < body.index("attn_accum(value, cw")
    assert body.rindex("attn_load_bank(bank") < body.index("attn_mix(value,")
    load = _cpp_body(source, "uint4 attn_load_bank(")
    assert 'asm volatile("ld.global.ca.v4.u32' in load


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="requires the native decode extension on a compatible CUDA device",
)
@pytest.mark.parametrize("tokens", [1, 8, 16, 32, 64, 65, 128, 129, 256, 257, 360, 512])
def test_gate_route_896_experts_bit_exact_and_graph(tokens):
    from tests.moe.test_mxfp4_decode_sm100 import _check_fused_gate_route

    # Compare route tables as well as the selected indices and FP32 score bits,
    # with strided logits, ties, exceptional values, padding and changing inputs.
    _check_fused_gate_route(tokens, 896, 896, 0)


def _small_projection_worker(rank, rendezvous):
    from tests.moe.test_mxfp4_decode_sm100 import _check_fused_gate_route

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=f"file://{rendezvous}", rank=rank, world_size=8,
        timeout=timedelta(minutes=2),
    )
    torch.manual_seed(173 + rank)
    ws = mxfp4_decode.MoeNvlinkIpcWorkspace(dist.group.WORLD, device, 512, 3584)
    assert ws.has_nvls_multicast
    for tokens in (1, 8, 16, 32):
        _check_fused_gate_route(tokens, 896, 896, 0)
    cases = []
    # Small calls share ag.counter() with the existing larger-bucket gather.
    for tokens, cols, k in (
        (1, 896, 3584), (32, 896, 3584), (8, 896, 3584),
        (64, 896, 3584), (16, 896, 3584), (360, 896, 3584),
        (32, 8, 64), (512, 896, 3584), (1, 1024, 4160),
    ):
        bf16 = dict(device=device, dtype=torch.bfloat16)
        x = torch.randn(tokens, k, **bf16)
        weight = (torch.randn(cols, k, device=device) / math.sqrt(k)).bfloat16()
        addend = torch.randn(tokens, 8 * cols, **bf16)
        out, alias, separate = [torch.empty_like(addend) for _ in range(3)]
        local = torch.empty(tokens, cols, **bf16)
        cases.append(SimpleNamespace(
            x=x, weight=weight, addend=addend, out=out, alias=alias,
            separate=separate, local=local, tokens=tokens,
        ))

    def reference(case):
        case.local.copy_(torch.mm(case.x.float(), case.weight.float().t()).bfloat16())
        # The BF16 empty-packet marker is sanitized before multicast.
        case.local[case.local == 0] = 0
        peers = [torch.empty_like(case.local) for _ in range(8)]
        dist.all_gather(peers, case.local)
        return (torch.cat(peers, dim=1).float() + case.addend.float()).bfloat16()

    def run(case):
        case.alias.copy_(case.addend)
        if case.tokens <= 32:
            ws.up_proj_allgather_add_bf16(case.x, case.weight, case.addend, case.out)
        else:
            ws.allgather_add_bf16(case.local, case.addend, case.out)
        ws.allgather_add_bf16(case.local, case.addend, case.separate)
        if case.tokens <= 32:
            ws.up_proj_allgather_add_bf16(case.x, case.weight, case.alias, case.alias)
        else:
            ws.allgather_add_bf16(case.local, case.alias, case.alias)

    def check(case, expected):
        torch.testing.assert_close(case.out, expected, rtol=0.016, atol=0.016)
        torch.testing.assert_close(case.alias, expected, rtol=0.016, atol=0.016)
        torch.testing.assert_close(case.separate, expected, rtol=0, atol=0)
        assert torch.equal(case.out, case.alias)

    graphs = []
    for case in cases:
        expected = reference(case)
        run(case)
        check(case, expected)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(case)
        graphs.append(graph)
    # Alternate bucket size, geometry and collective kind across slot reuse.
    for turn in range(3):
        for index in (*range(len(cases)), *reversed(range(len(cases)))):
            case = cases[index]
            if turn == 1:
                case.x.zero_()
                case.weight.fill_(-0.0)
                case.addend.fill_(-0.0)
            else:
                case.x.normal_()
                case.weight.normal_(std=1 / math.sqrt(case.x.shape[1]))
                case.addend.normal_()
            expected = reference(case)
            graphs[index].replay()
            check(case, expected)

    case = cases[0]
    x, weight, addend, out = case.x, case.weight, case.addend, case.out
    bad_inputs = [
        (x.float(), weight, addend, out),
        (x, weight.float(), addend, out),
        (x, weight, addend.float(), out),
        (x, weight, addend, out.float()),
        (x[:, :63].contiguous(), weight[:, :63].contiguous(), addend, out),
        (x[:, :0], weight[:, :0], addend, out),
        (x, weight[:895], addend, out),
        (x, weight[:0], addend, out),
        (x, weight.repeat(2, 1), addend, out),
        (x, weight[:, :64].contiguous(), addend, out),
        (x, weight.t().contiguous().t(), addend, out),
        (x, weight, addend[:, ::2], out),
        (x, weight, addend, out[:, ::2]),
        (x.cpu(), weight, addend, out),
        (x.repeat(33, 1), weight, addend.repeat(33, 1), out.repeat(33, 1)),
        (x[:0], weight, addend[:0], out[:0]),
    ]
    overlap = torch.empty(addend.numel() + 8, device=device, dtype=torch.bfloat16)
    bad_inputs.append((x, weight, overlap[:-8].view_as(addend), overlap[8:].view_as(out)))
    # Reusing an activation or static weight as output would race local CTAs.
    storage = torch.empty(8 * 896, device=device, dtype=torch.bfloat16)
    bad_inputs.append((storage[:3584].view_as(x), weight, addend, storage.view_as(out)))
    bad_inputs.append((x, weight, addend, weight.flatten()[:out.numel()].view_as(out)))
    for args in bad_inputs:
        with pytest.raises(RuntimeError):
            ws.up_proj_allgather_add_bf16(*args)
    # Host-side rejection must not consume a phase or poison a later graph.
    expected = reference(case)
    graphs[0].replay()
    check(case, expected)
    ws.close()
    dist.destroy_process_group()


@pytest.mark.skipif(
    torch.cuda.device_count() < 8
    or any(torch.cuda.get_device_capability(i) not in ((10, 0), (10, 3)) for i in range(8)),
    reason="requires eight compatible CUDA devices on NVSwitch",
)
def test_small_projection_and_896_gate_eight_gpu_parity_and_replay(tmp_path):
    from torch._C._autograd import DeviceType
    from torch.distributed._symmetric_memory import _SymmetricMemory

    if not all(_SymmetricMemory.has_multicast_support(DeviceType.CUDA, i) for i in range(8)):
        pytest.skip("CUDA device multicast support is required")
    _spawn_with_watchdog(_small_projection_worker, tmp_path / "small-projection", seconds=600)


def test_route_vector_clears_preserve_alignment_and_tail_canaries(tmp_path):
    """Execute the actual clear loops on CPU, including the state[3] prefix."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required for the routing clear contract")
    root = Path(__file__).resolve().parents[2] / "batchgen_kernels/src/moe/mxfp4_decode"
    source = (root / "persistent.cuh").read_text()
    route = _cpp_body(source, "void route_impl(")
    counters = route[route.index("int active ="):route.index("#if", route.index("int active ="))]
    masks = route[route.index("for (int i = t; i < words / 4;"):]
    masks = masks[:masks.index("__syncthreads();")]
    cpp = tmp_path / "clear.cpp"
    exe = tmp_path / "clear"
    cpp.write_text(
        "#include <algorithm>\n#include <cassert>\n#include <cstdint>\n"
        "using std::min; using std::max;\n"
        "constexpr int kRouteThreads = 1024;\n"
        "struct alignas(16) uint4 { unsigned x, y, z, w; };\n"
        "uint4 make_uint4(unsigned x,unsigned y,unsigned z,unsigned w) { return {x,y,z,w}; }\n"
        "struct Params { int local, routes; int *fc1_done, *claim1, *claim2; };\n"
        "template<int N, int kThreads> void clear_counts(Params p, int t) {" + counters + "}\n"
        "template<int kThreads> void clear_masks(unsigned *masks, int words, int t) {" + masks + "}\n"
        + r"""
int main() {
    alignas(16) int state[16384];
    alignas(16) unsigned masks[16388];
    for (int local : {1, 3, 16, 17, 112, 128, 511, 896, 1024}) {
        for (int tokens : {1, 8, 16, 32, 64, 128, 256, 360, 512}) {
            std::fill_n(state, 16384, 73);
            std::fill_n(masks, 16388, 73u);
            const int tile = tokens <= 64 || (local >= 512 && tokens <= 128) ? 16 : 32;
            const int words = local * (tokens <= 32 && local <= 1024 ? 1 : tokens <= 64 ? 2 : tokens <= 128 ? 4 : tokens <= 256 ? 8 : 16);
            Params p{local, tokens * 16, state + 3, state + 1, state + 2};
            for (int t = 0; t < kRouteThreads; ++t) {
                if (tokens <= 32 && local <= 1024) {
                    if (t < 256) {
                        clear_counts<16, 256>(p, t);
                        clear_masks<256>(masks, words, t);
                    }
                } else {
                    if (tile == 16) clear_counts<16, 1024>(p, t);
                    else clear_counts<32, 1024>(p, t);
                    clear_masks<1024>(masks, words, t);
                }
            }
            const int active = min(local, p.routes);
            const int count = active + (p.routes - active) / tile;
            assert(state[0] == 73 && state[1] == 0 && state[2] == 0);
            for (int i = 0; i < count; ++i) assert(state[3 + i] == 0);
            for (int i = 3 + count; i < 16384; ++i) assert(state[i] == 73);
            for (int i = 0; i < words; ++i) assert(masks[i] == 0);
            for (int i = words; i < 16388; ++i) assert(masks[i] == 73u);
        }
    }
}
"""
    )
    subprocess.run(
        [compiler, "-std=c++17", "-fsanitize=undefined", str(cpp), "-o", str(exe)],
        check=True, capture_output=True, text=True, timeout=60,
    )
    subprocess.run([str(exe)], check=True, capture_output=True, text=True, timeout=30)


@pytest.mark.parametrize("early", [False, True])
def test_cluster_finalize_wrapper_forwards_trigger(early):
    from unittest.mock import Mock

    ws = object.__new__(mxfp4_decode.MoeNvlinkIpcWorkspace)
    ws._native = native = Mock()
    args = tuple(object() for _ in range(5))
    try:
        assert ws.moe_finalize_ar_rmsnorm(*args, trigger_after_push=early) is args[-1]
        native.moe_finalize_ar_rmsnorm.assert_called_once_with(*args, early)
    finally:
        ws._native = None


def test_up_gemv_wrapper_preserves_alias_and_native_errors():
    from unittest.mock import Mock

    ws = object.__new__(mxfp4_decode.MoeNvlinkIpcWorkspace)
    ws._native = native = Mock()
    x, weight, out = (object() for _ in range(3))
    try:
        assert ws.up_proj_gemv_push_bf16(x, weight) is None
        native.up_proj_gemv_push_bf16.assert_called_once_with(x, weight)
        assert ws.allgather_add_bf16_recv(out, out, 896) is out
        native.allgather_add_bf16_recv.assert_called_once_with(out, out, 896)
        assert ws.up_proj_gemv_allgather_add_bf16(x, weight, out, out) is out
        native.up_proj_gemv_allgather_add_bf16.assert_called_once_with(x, weight, out, out)
        native.up_proj_gemv_push_bf16.side_effect = RuntimeError("bad push")
        with pytest.raises(RuntimeError, match="bad push"):
            ws.up_proj_gemv_push_bf16(x, weight)
        native.allgather_add_bf16_recv.side_effect = RuntimeError("bad recv")
        with pytest.raises(RuntimeError, match="bad recv"):
            ws.allgather_add_bf16_recv(out, out, 896)
        native.up_proj_gemv_allgather_add_bf16.side_effect = RuntimeError("invalid geometry")
        with pytest.raises(RuntimeError, match="invalid geometry"):
            ws.up_proj_gemv_allgather_add_bf16(x, weight, out, out)
    finally:
        ws._native = None


def test_cluster_finalize_and_gemv_dependency_contract():
    source, launcher = _native_sources()
    cluster = _cpp_body(source, "void moe_finalize_ar_rmsnorm_nvls_1shot_cluster(")
    assert cluster.index("row_sum.init()") < cluster.index("cudaGridDependencySynchronize()")
    assert cluster.index("cudaGridDependencySynchronize()") < cluster.index("load_phase(ctr)")
    assert "row = blockIdx.x" in cluster and "row +=" not in cluster
    assert "__launch_bounds__(64, 1)\nvoid moe_finalize_ar_rmsnorm_nvls_1shot_cluster(" in source
    assert "finalize_vector<kTopK, 16>" in cluster
    assert "__restrict__" not in cluster and "extra_slices" not in cluster
    stages = [cluster.index(item) for item in (
        "push_vector<true>(", "push_remote_peers(", "const uint4 w_vec = load_bf16_vector(",
        "if constexpr (kTriggerAfterPush)", "sum_peers<false>", "sum_peers_skip_self<false>",
        "row_sum.sum(", "store_normalized(", "if constexpr (!kTriggerAfterPush)",
        "refill(local + col + peer * vecs, kBfEmpty)", "finish_phase(ctr, phase)",
    )]
    assert stages == sorted(stages)
    row_sum = _cpp_body(source, "struct ClusterRowSum")
    assert "uint64_t m_full[1];" in row_sum
    assert "float m_warp_sums[kWarps];" in row_sum
    assert "float m_cta_sums[kClusterSize];" in row_sum
    assert "has_next_iter" not in row_sum and "iter" not in row_sum
    init = _cpp_body(row_sum, "void init()")
    stages = [init.index(item) for item in (
        "mbarrier.init.shared::cta.b64", "mbarrier.arrive.expect_tx.shared::cta.b64",
        "fence.mbarrier_init.release.cluster", "barrier.cluster.arrive.relaxed.aligned",
    )]
    assert stages == sorted(stages)
    assert "kClusterSize * unsigned(sizeof(float))" in init
    reduce = _cpp_body(row_sum, "float sum(")
    senders = _cpp_body(reduce, "if (tid < kClusterSize)")
    assert "for (int w = 0; w < kWarps; ++w) cta_sum += m_warp_sums[w]" in senders
    assert "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32" in senders
    assert reduce.index("barrier.cluster.wait.acquire.aligned") < reduce.index("st.async.shared::cluster")
    assert "for (int c = 0; c < kClusterSize; ++c) total += m_cta_sums[c]" in reduce
    assert reduce.count("mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;") == 2
    assert "mbarrier.arrive.expect_tx" not in reduce
    config = _cpp_body(launcher, "cudaLaunchConfig_t cluster_config(")
    assert "dim3(tokens, 7, 1)" in config and "dim3(64, 1, 1)" in config
    assert "cudaLaunchAttributeClusterDimension" in config and "cfg.numAttrs = 2" in config
    discovery = _cpp_body(launcher, "if (hidden == 3584)")
    assert "cluster_config(std::min(capacity_, kClusterMaxRows), attrs)" in discovery
    assert "kClusterMaxRows = 21;" in source
    for required in ("kernel_attrs.localSizeBytes == 0", "max_cluster >= 7", "clusters >= 1"):
        assert required in discovery
    assert "cluster_finalize_max_ = std::min({capacity_, kClusterMaxRows, max_active_clusters})" in discovery
    assert "64, 0, cluster_finalize_max_ * 7" in discovery
    launch = _cpp_body(launcher, "if (cluster_finalize(tokens, p.hidden))")
    assert "nvls_cluster_kernel(p.top_k, trigger_after_push, use_mc_small)" in launch
    assert "cudaLaunchKernelEx(&cluster_cfg, kernel, nvls_, p, wptr, eps, optr, tokens, full_out)" in launch
    push = _cpp_body(source, "void up_proj_gemv_push_bf16(")
    assert push.index("ld.global.v4.u32") < push.index("cudaGridDependencySynchronize()")
    assert push.index("cudaGridDependencySynchronize()") < push.index("load_phase(ws.counter())")
    assert push.index("pdl_acquire_ptr(x)") < push.index("load_bf16_vector(ptr)")
    assert "finish_phase" not in push and "sanitize_pair" in push
    recv = _cpp_body(source, "void allgather_add_bf16_recv(")
    assert "cudaGridDependencySynchronize" not in recv
    assert recv.index("wait_bf16_vector<true>") < recv.index("store_bf16_vector")
    assert recv.index("load_phase(ctr)") < recv.index("cudaTriggerProgrammaticLaunchCompletion()") < recv.index("wait_bf16_vector<true>")
    assert "refill(" not in recv
    assert recv.index("cudaTriggerProgrammaticLaunchCompletion()") < recv.index("finish_phase(")
    assert "require_resident(up_gemv_kernel(rows, use_mc), kUpGemvThreads, 0, kMaxAgCols / 8)" in launcher
    assert "require_resident(allgather_add_bf16_recv, kAgRecvThreads" in launcher
    assert "attrs.localSizeBytes == 0" in _cpp_body(launcher, "auto require_resident =")
    assert "const bool two_shot = !gather && size_t(b) * h * sizeof(__nv_bfloat16) > kArOneShotBytes" in launcher
    assert '.def("up_proj_gemv_push_bf16", &MoeNvlinkIpcWorkspace::up_proj_gemv_push)' in launcher
    assert '.def("allgather_add_bf16_recv", &MoeNvlinkIpcWorkspace::allgather_add_recv)' in launcher
    assert '.def("up_proj_gemv_allgather_add_bf16", &MoeNvlinkIpcWorkspace::up_proj_gemv_allgather_add_bf16)' in launcher
    combined = _cpp_body(launcher, "void up_proj_gemv_allgather_add_bf16(")
    assert (combined.index("validate_up_proj_gemv_push(x, weight)")
            < combined.index("validate_allgather_add_recv(addend, out, cols)")
            < combined.index("!tensors_overlap(x, out) && !tensors_overlap(weight, out)")
            < combined.index("launch_up_proj_gemv_push(x, weight)")
            < combined.index("launch_allgather_add_recv(addend, out, cols)"))


def test_cluster_finalize_row_per_cluster_capacity(tmp_path):
    """Execute production dispatch and grid sizing across resident limits."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required for cluster launch contracts")
    source, launcher = _native_sources()
    limit = re.search(r"constexpr int kFinOneShot = [^;]+;", source).group()
    eligibility = _cpp_body(launcher, "bool cluster_finalize(")
    config = _cpp_body(launcher, "cudaLaunchConfig_t cluster_config(")
    cpp, exe = tmp_path / "cluster.cpp", tmp_path / "cluster"
    cpp.write_text(
        "#include <algorithm>\n#include <cassert>\n"
        + limit
        + r"""
struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x = 1, unsigned y = 1, unsigned z = 1) : x(x), y(y), z(z) {}
};
constexpr int cudaLaunchAttributeClusterDimension = 1;
struct cudaLaunchAttribute { int id; struct { dim3 clusterDim; } val; };
struct cudaLaunchConfig_t {
    dim3 gridDim, blockDim;
    cudaLaunchAttribute* attrs;
    unsigned numAttrs;
};
struct Workspace {
    int capacity_, cluster_finalize_max_;
    cudaLaunchAttribute launch_attrs_[1]{};
    cudaLaunchConfig_t config(int) const { return {}; }
    bool cluster_finalize(int tokens, int hidden) const {
"""
        + eligibility
        + "}\ncudaLaunchConfig_t cluster_config(int tokens, cudaLaunchAttribute (&attrs)[2]) const {"
        + config
        + r"""
    }
};
int main() {
    for (int capacity : {1, 7, 32, 128, 256, 512}) {
        for (int resident : {0, 1, 3, 21, 48, 128, 256}) {
            Workspace ws{capacity, std::min({capacity, 21, resident})};
            for (int tokens = -1; tokens <= capacity + 1; ++tokens) {
                const bool supported = resident > 0 && tokens >= 1
                    && tokens <= capacity && tokens <= 21 && tokens <= resident;
                assert(ws.cluster_finalize(tokens, 3584) == supported);
                assert(!ws.cluster_finalize(tokens, 4096));
                if (!supported) continue;
                cudaLaunchAttribute attrs[2]{};
                const auto cfg = ws.cluster_config(tokens, attrs);
                assert(cfg.gridDim.x == unsigned(tokens));
                assert(cfg.gridDim.y == 7 && cfg.gridDim.z == 1);
                assert(cfg.blockDim.x == 64 && cfg.blockDim.y == 1 && cfg.blockDim.z == 1);
                assert(cfg.attrs == attrs && cfg.numAttrs == 2);
                assert(attrs[1].val.clusterDim.x == 1 && attrs[1].val.clusterDim.y == 7);
                assert(attrs[1].val.clusterDim.z == 1);
            }
        }
    }
}
"""
    )
    subprocess.run(
        [compiler, "-std=c++17", "-fsanitize=undefined", str(cpp), "-o", str(exe)],
        check=True, capture_output=True, text=True, timeout=60,
    )
    subprocess.run([str(exe)], check=True, capture_output=True, text=True, timeout=30)


def _cluster_projection_worker(rank, rendezvous, early):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=f"file://{rendezvous}", rank=rank, world_size=8,
        timeout=timedelta(minutes=2),
    )
    torch.manual_seed(407 + rank)
    ws = mxfp4_decode.MoeNvlinkIpcWorkspace(dist.group.WORLD, device, 256, 3584)
    assert ws.has_nvls_multicast
    bf16 = dict(device=device, dtype=torch.bfloat16)
    norm = torch.linspace(0.5, 1.5, 3584, device=device).bfloat16()
    weight = (torch.randn(896, 3584, device=device) / math.sqrt(3584)).bfloat16()
    cases = []
    for b in (1, 2, 3, 4, 5, 6, 7, 8, 16, 17, 21, 22, 32, 64, 65, 128, 129, 160, 192, 256, 1):
        cases.append(SimpleNamespace(
            b=b, projected=torch.empty(b, 16, 3584, **bf16),
            scores=torch.empty(b, 16, device=device),
            latent=torch.empty(b, 3584, **bf16), sliced=torch.empty(b, 448, **bf16),
            addend=torch.empty(b, 7168, **bf16), out=torch.empty(b, 7168, **bf16),
            alias=torch.empty(b, 7168, **bf16), separate=torch.empty(b, 7168, **bf16),
            local=torch.empty(b, 896, **bf16),
        ))

    def inputs(turn):
        for case in cases:
            case.projected.normal_(std=0.2)
            case.scores.uniform_(0, 1 / 16)
            live = case.b if turn == 0 else max(0, case.b - 1) if turn == 1 else 0
            case.projected[live:].zero_()
            case.scores[live:].zero_()
            case.addend.normal_(std=0.2)
            case.addend[live:].zero_()
            # The final output is replicated only when the addend is too.
            dist.broadcast(case.addend, 0)

    def reference(case):
        partial = torch.zeros(case.b, 3584, device=device)
        for j in range(16):
            partial = torch.addcmul(partial, case.projected[:, j].float(), case.scores[:, j, None])
        partial = partial.bfloat16()
        peers = [torch.empty_like(partial) for _ in range(8)]
        dist.all_gather(peers, partial)
        reduced = peers[0].float()
        for peer in peers[1:]:
            reduced.add_(peer.float())
        reduced = reduced.bfloat16().float()
        expected = (reduced * torch.rsqrt(reduced.square().mean(-1, keepdim=True) + 1e-6) * norm).bfloat16()
        return expected

    def sequence():
        for case in cases:
            case.alias.copy_(case.addend)
            ws.moe_finalize_ar_rmsnorm(
                case.projected, case.scores, norm, 1e-6, case.latent,
                trigger_after_push=early,
            )
            if case.b <= 8:
                # No intervening kernel between finalize and weight prefetch.
                ws.up_proj_gemv_allgather_add_bf16(case.latent, weight, case.addend, case.out)
            ws.moe_finalize_ar_rmsnorm(
                case.projected, case.scores, norm, 1e-6, case.sliced,
                trigger_after_push=early,
            )
            if case.b <= 8:
                ws.up_proj_gemv_allgather_add_bf16(case.latent, weight, case.alias, case.alias)
                torch.mm(case.latent, weight.t(), out=case.local)
                ws.allgather_add_bf16(case.local, case.addend, case.separate)

    def check(case, expected):
        assert torch.isfinite(case.latent).all()
        torch.testing.assert_close(case.latent, expected, atol=2e-2, rtol=2e-2)
        assert torch.equal(case.sliced, case.latent[:, rank * 448:(rank + 1) * 448])
        copies = [torch.empty_like(case.latent) for _ in range(8)]
        dist.all_gather(copies, case.latent)
        assert all(torch.equal(case.latent, peer) for peer in copies)
        if case.b <= 8:
            # F.linear supplies the released BF16 projection reference.
            local = torch.nn.functional.linear(case.latent, weight)
            peers = [torch.empty_like(local) for _ in range(8)]
            dist.all_gather(peers, local)
            ref_out = (torch.cat(peers, dim=1).float() + case.addend.float()).bfloat16()
            assert torch.isfinite(case.out).all()
            torch.testing.assert_close(case.out, ref_out, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(case.out, case.separate, atol=2e-2, rtol=2e-2)
            assert torch.equal(case.out, case.alias)
            copies = [torch.empty_like(case.out) for _ in range(8)]
            dist.all_gather(copies, case.out)
            assert all(torch.equal(case.out, peer) for peer in copies)

    inputs(0)
    expected = [reference(c) for c in cases]
    sequence()
    for case, ref in zip(cases, expected):
        check(case, ref)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sequence()
    for turn in (1, 2, 0):
        inputs(turn)
        expected = [reference(c) for c in cases]
        # Odd replay counts and changing row counts exercise both packet slots.
        for _ in range(3):
            graph.replay()
        for case, ref in zip(cases, expected):
            check(case, ref)

    x, addend, out = cases[0].latent, cases[0].addend, cases[0].out
    bad = [
        (x.float(), weight, addend, out), (x, weight.float(), addend, out),
        (x, weight, addend.float(), out), (x, weight, addend, out.float()),
        (x[:, :3456].contiguous(), weight[:, :3456].contiguous(), addend, out),
        (x, weight[:895], addend, out), (x, weight[:0], addend, out),
        (x, weight.repeat(2, 1), addend, out),
        (x, weight.t().contiguous().t(), addend, out),
        (x, weight, addend[:, ::2], out), (x, weight, addend, out[:, ::2]),
        (x.cpu(), weight, addend, out),
        (x[:0], weight, addend[:0], out[:0]),
        (x.repeat(9, 1), weight, addend.repeat(9, 1), out.repeat(9, 1)),
    ]
    storage = torch.empty(7168 + 8, **bf16)
    bad.append((x, weight, storage[:-8].view_as(addend), storage[8:].view_as(out)))
    bad.append((storage[:3584].view_as(x), weight, addend, storage[:7168].view_as(out)))
    bad.append((x, weight, addend, weight.flatten()[:7168].view_as(out)))
    for argument, original in ((0, x), (1, weight), (2, addend), (3, out)):
        misaligned = torch.empty(original.numel() + 1, **bf16)[1:].view_as(original)
        args = [x, weight, addend, out]
        args[argument] = misaligned
        bad.append(tuple(args))
    for args in bad:
        with pytest.raises(RuntimeError):
            ws.up_proj_gemv_allgather_add_bf16(*args)
    for eps in (0, -1, float("nan"), float("inf")):
        with pytest.raises(RuntimeError, match="epsilon"):
            ws.moe_finalize_ar_rmsnorm(cases[0].projected, cases[0].scores, norm, eps, x)
    with pytest.raises(RuntimeError, match="overlaps"):
        ws.moe_finalize_ar_rmsnorm(
            cases[0].projected, cases[0].scores, norm, 1e-6, cases[0].projected[:, 0],
        )
    graph.replay()
    for case, ref in zip(cases, expected):
        check(case, ref)
    del graph
    ws.close()
    dist.destroy_process_group()


@pytest.mark.skipif(
    torch.cuda.device_count() < 8
    or any(torch.cuda.get_device_capability(i) not in ((10, 0), (10, 3)) for i in range(8)),
    reason="requires eight compatible CUDA devices on NVSwitch",
)
@pytest.mark.parametrize("trigger_after_push", [False, True])
def test_cluster_finalize_and_up_gemv_eight_gpu_parity_and_replay(tmp_path, trigger_after_push):
    _spawn_with_watchdog(
        _cluster_projection_worker, tmp_path / "cluster-projection", seconds=600,
        worker_args=(trigger_after_push,),
    )


def test_small_route_static_storage_and_dispatch(tmp_path):
    """Execute dispatch and storage bounds from the production definitions."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required for routing layout contracts")
    _, launcher = _native_sources()
    source = (Path(__file__).resolve().parents[2]
              / "batchgen_kernels/src/moe/mxfp4_decode/persistent.cuh").read_text()
    definitions = ["#include <algorithm>\n#include <cassert>\n#include <cstdint>\nusing namespace std;"]
    for name in ("kRouteThreads", "kRouteMidThreads", "kRouteSmallThreads", "kRouteWarpScanThreads", "kRouteSmem"):
        definitions.append(re.search(rf"constexpr int {name} = [^;]+;", source).group())
    definitions.append("struct Params { int local; }; int tile, words, threads;")
    definitions.append("template<int N, int W, int T = kRouteThreads> void launch_route(Params) "
                       "{ tile = N; words = W; threads = T; }")
    definitions.append("bool use_tile8(int tokens, int local) {"
                       + _cpp_body(launcher, "bool use_tile8(") + "}")
    definitions.append("bool use_tile16(int tokens, int local) {"
                       + _cpp_body(launcher, "bool use_tile16(") + "}")
    definitions.append("void dispatch_route(Params p, int tokens) {"
                       + _cpp_body(launcher, "void dispatch_route(") + "}")
    definitions.append("constexpr int route_stride_e(int local) {" + _cpp_body(source, "int route_stride_e(") + "}")
    definitions.append("constexpr size_t route_table_bytes(int words, int local) {"
                       + _cpp_body(source, "size_t route_table_bytes(") + "}")
    layout = ["constexpr int kWords = 1;"]
    for name in ("kMaxLocal", "kPrefixEntries"):
        layout.append(re.search(rf"constexpr int {name} = [^;]+;", source).group())
    masks = re.search(r"unsigned small_masks\[([^]]+)\]", source)[1]
    layout.append(f"unsigned small_masks[{masks}]; uint16_t s_row[kPrefixEntries];")
    definitions.append("int main() {" + "\n".join(layout) + r"""
    static_assert(kRouteSmallThreads == 256 && kMaxLocal == 1024);
    static_assert(sizeof(small_masks) == 8192 && sizeof(s_row) == 2048);
    for (int local : {1, 112, 128, 129, 256, 257, 896, 1024, 1025}) {
        for (int tokens : {1, 8, 16, 17, 24, 32, 33, 64, 65, 128, 256, 512}) {
            dispatch_route({local}, tokens);
            if (local <= 128 && tokens <= 256) {
                assert(threads == 128 && tile == (tokens <= 16 ? 8 : tokens <= 64 ? 16 : 32));
                assert(words == (tokens <= 32 ? 1 : tokens <= 64 ? 2 : tokens <= 128 ? 4 : 8));
            } else if (local <= 1024 && tokens <= 32) {
                assert(tile == 8 && words == 1 && threads == (local <= 512 ? 512 : 1024));
                assert(route_table_bytes(1, local) <= sizeof(small_masks));
                assert(route_stride_e(local) <= kPrefixEntries);
            } else {
                assert(words >= 2 && threads == 1024);
            }
        }
    }
}
""")
    cpp, executable = tmp_path / "route.cpp", tmp_path / "route"
    cpp.write_text("\n".join(definitions))
    subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                    str(cpp), "-o", str(executable)], check=True,
                   capture_output=True, text=True, timeout=60)
    subprocess.run([str(executable)], check=True, timeout=10)
    launch = _cpp_body(launcher, "void launch_route(")
    assert "p.local <= 1024 && p.routes / p.top_k <= 32" in launch
    assert "cfg.dynamicSmemBytes = kWords == 1 ? 0" in launch
    resource_check = _cpp_body(launcher, "if (local <= 1024)")
    assert "route_kernel<16, 1, kRouteSmallThreads>" in resource_check
    assert "route_kernel<16, 1, kRouteThreads>" in resource_check
    assert "attrs.localSizeBytes == 0" in resource_check


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="requires a compatible CUDA device",
)
@pytest.mark.parametrize("tokens", [1, 8, 16, 17, 24, 32, 33, 64, 65, 128, 129, 256, 257])
@pytest.mark.parametrize("local", [32, 112, 128, 129, 896, 1024])
def test_small_route_matches_fused_route_tables_and_graph(tokens, local):
    from tests.moe.test_mxfp4_decode_sm100 import _check_fused_gate_route

    _check_fused_gate_route(tokens, max(896, local), local, 0)


@pytest.mark.parametrize("signature", [
    "uint4 sum_peers(", "uint4 wait_vector(", "uint4 wait_bf16_vector(",
    "float wait_partial(", "float wait_fin_partial(",
    "void mc_barrier_rel_acq(", "float sum(float ss, int sender, Epoch timeout)",
])
def test_lamport_hot_spin_samples_timer_outside_poll_chunk(signature):
    source, _ = _native_sources()
    body = _cpp_body(source, signature)
    chunk = _cpp_body(body, "for (int attempt = 0; attempt < 256; ++attempt)")
    assert "timer_ns" not in chunk and "globaltimer" not in chunk
    assert body.count("timer_ns()") == 2
    # The first timer read must follow the initial readiness check.
    assert body.index("if (") < body.index("const Epoch start = timer_ns()")
    assert body.index("attempt < 256") < body.rindex("timer_ns() - start")
    assert "__trap()" in body


@pytest.mark.parametrize("kernel,wait,store", [
    ("nvls_allreduce_bf16", "sum_peers<true>", "if (vecs) store_bf16_vector("),
    ("allgather_add_bf16_recv", "wait_bf16_vector<true>", "store_bf16_vector("),
])
def test_lamport_refill_is_inline_before_output(kernel, wait, store):
    source, _ = _native_sources()
    body = _cpp_body(source, f"void {kernel}(")
    assert body.index(wait) < body.index(store) < body.index("finish_phase(")
    assert "refill(" not in body
    finish = _cpp_body(source, "void finish_phase(")
    assert finish.lstrip().startswith("__syncthreads();")


def test_nvls_peer_push_and_wait_host_contract(tmp_path):
    """Execute the actual helpers with instrumented host loads/stores and clock."""
    compiler = shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("C++ compiler required for executable peer/poll contracts")
    source, launcher = _native_sources()
    definitions = [r"""
#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <vector>
using Epoch = unsigned long long;
constexpr int kPeers = 8;
constexpr unsigned kBfEmpty = 0x80008000u;
struct uint4 { unsigned x, y, z, w; };
int loads, ticks, refills, misses, mc_stores;
bool bf16;
std::vector<uint4*> destinations;
uint4 ld_sys_u4(uint4*) {
    const unsigned v = loads++ < misses ? (bf16 ? kBfEmpty : ~0u) : 1u;
    return {v, v, v, v};
}
Epoch timer_ns() { return ++ticks; }
void __trap() { throw std::runtime_error("timeout"); }
void refill(uint4*, unsigned) { ++refills; }
void st_sys_u4(uint4* p, uint4 v) { destinations.push_back(p); *p = v; }
void multicast_store(uint4* p, uint4 v) { ++mc_stores; *p = v; }
struct Mapping { uint8_t* peers[kPeers]{}; };
struct alignas(128) NvlsSemaphores {};
struct Buffer {
    void* ptr;
    void* data_ptr() const { return ptr; }
};
#define TORCH_CHECK(ok, ...) do { if (!(ok)) throw std::runtime_error("invalid mapping"); } while (false)
void initialize_peers(Buffer buffer, int rank, std::vector<uintptr_t> peer_ptrs, Mapping& nvls_) {
""", "if (!peer_ptrs.empty()) {" + _cpp_body(launcher, "if (!peer_ptrs.empty())") + "}", r"""
}
""",
    ]
    for declaration, signature in (
        ("template <bool bf16> bool ready_word(unsigned v)", "bool ready_word("),
        ("template <bool bf16> bool vector_ready(uint4 v)", "bool vector_ready("),
        ("template <bool kRefillNow> uint4 wait_vector(uint4* ptr, Epoch timeout)", "uint4 wait_vector("),
        ("template <bool kRefillNow> uint4 wait_bf16_vector(uint4* ptr, Epoch timeout)", "uint4 wait_bf16_vector("),
        ("template <bool kUseMc> void push_vector(uint8_t* mc, uint8_t* const* peers, int rank, size_t offset, uint4 v)", "void push_vector("),
    ):
        definitions.append(declaration + " {" + _cpp_body(source, signature) + "}")
    definitions.append(r"""
int main() {
    for (int rank = 0; rank < kPeers; ++rank) {
        std::vector<uintptr_t> addresses;
        for (int p = 0; p < kPeers; ++p) addresses.push_back(8192 + p * 1024 + 128);
        const Buffer buffer{reinterpret_cast<void*>(addresses[rank])};
        Mapping legacy{}, mapped{};
        initialize_peers(buffer, rank, {}, legacy);
        for (auto p : legacy.peers) assert(p == nullptr);
        initialize_peers(buffer, rank, addresses, mapped);
        for (int p = 0; p < kPeers; ++p)
            assert(reinterpret_cast<uintptr_t>(mapped.peers[p]) == addresses[p]);
        for (int error = 0; error < 5; ++error) {
            auto invalid = addresses;
            if (error == 0) invalid.pop_back();
            if (error == 1) invalid.push_back(16384);
            if (error == 2) invalid[rank] += 128;
            if (error == 3) invalid[(rank + 1) % kPeers] = 0;
            if (error == 4) invalid[(rank + 1) % kPeers] += 1;
            bool rejected = false;
            try { initialize_peers(buffer, rank, invalid, mapped); }
            catch (const std::runtime_error&) { rejected = true; }
            assert(rejected);
        }
    }
    uint4 storage[kPeers][3]{};
    uint8_t* peers[kPeers];
    for (int rank = 0; rank < kPeers; ++rank)
        peers[rank] = reinterpret_cast<uint8_t*>(storage[rank]);
    for (int rank = 0; rank < kPeers; ++rank) {
        destinations.clear();
        push_vector<false>(nullptr, peers, rank, sizeof(uint4), {1, 2, 3, 4});
        assert(destinations.size() == kPeers);
        for (int p = 0; p < kPeers; ++p) {
            assert(destinations[p] == storage[(rank + p) & 7] + 1);
            assert(storage[p][0].x == 0 && storage[p][2].x == 0);
            assert(storage[p][1].x == 1 && storage[p][1].w == 4);
        }
    }
    destinations.clear();
    push_vector<true>(peers[0], nullptr, 0, sizeof(uint4), {4, 3, 2, 1});
    assert(mc_stores == 1 && destinations.empty() && storage[0][1].w == 1);
    for (bool format : {false, true}) {
        bf16 = format;
        for (int n : {0, 1, 255, 256, 257, 512, 513}) {
            for (bool refill_now : {false, true}) {
                loads = ticks = refills = 0; misses = n;
                uint4 v = format
                    ? (refill_now ? wait_bf16_vector<true>(nullptr, 100) : wait_bf16_vector<false>(nullptr, 100))
                    : (refill_now ? wait_vector<true>(nullptr, 100) : wait_vector<false>(nullptr, 100));
                assert(v.x == 1 && loads == n + 1);
                assert(ticks == (n ? 1 + (n - 1) / 256 : 0));
                assert(refills == int(refill_now));
            }
        }
        loads = ticks = refills = 0; misses = 10000;
        bool trapped = false;
        try {
            if (format) wait_bf16_vector<false>(nullptr, 1);
            else wait_vector<false>(nullptr, 1);
        } catch (const std::runtime_error&) { trapped = true; }
        assert(trapped && loads == 257 && ticks == 2 && refills == 0);
    }
}
""")
    cpp, executable = tmp_path / "contract.cpp", tmp_path / "contract"
    cpp.write_text("\n".join(definitions))
    subprocess.run(
        [compiler, "-std=c++17", "-Wno-unknown-pragmas", str(cpp), "-o", str(executable)],
        check=True, capture_output=True, text=True, timeout=60,
    )
    subprocess.run([str(executable)], check=True, capture_output=True, text=True, timeout=30)


def test_pull_gather_barriers_storage_and_binding_contract():
    source, launcher = _native_sources()
    body = _cpp_body(source, "void allgather_add_pull_bf16(")
    assert body.index("cudaGridDependencySynchronize()") < body.index("pdl_acquire_ptr(addend)")
    barrier = body.index("mc_barrier_rel_acq(ws, ws.semaphores().ag_pull_ready[slot][blockIdx.x])")
    pull = body.index("ws.ag_pull.at<uint4>(ws.peers[peer], slot)")
    assert barrier < pull < body.index("store_bf16_vector(out + offset")
    assert body.index("store_bf16_vector(out + offset") < body.rindex("__syncthreads()")
    assert body.rindex("__syncthreads()") < body.index("cudaTriggerProgrammaticLaunchCompletion()")
    assert body.count("cudaTriggerProgrammaticLaunchCompletion()") == 1
    for forbidden in ("push_vector", "wait_vector", "refill(", "finish_phase", "sanitize_vector"):
        assert forbidden not in body
    assert "McSem ag_pull_ready[kNvlsSlots][kNvlsGrid]" in source
    assert "ag_pull = reserve(size_t(capacity) * kMaxAgCols * sizeof(__nv_bfloat16))" in source
    assert "require_resident(mxfp4_decode::allgather_add_pull_bf16<kAgThreads>" in launcher
    assert "attrs.localSizeBytes == 0" in launcher
    view = _cpp_body(launcher, "at::Tensor up_pull_buffer(")
    assert "validate_up_pull(slot, rows, cols)" in view
    assert "local_.narrow(0, nvls_.ag_pull.offset + size_t(slot) * nvls_.ag_pull.slot_bytes" in view
    assert ".view(at::kBFloat16).view({rows, cols})" in view
    assert "local_(buffer)" in launcher
    launch = _cpp_body(launcher, "void allgather_add_pull_bf16(")
    assert "validate_up_pull(slot, rows, cols)" in launch
    assert "TORCH_CHECK(nvls_.peers[peer]" in launch
    assert "!overlaps(local_, out) && !overlaps(local_, addend)" in launch
    assert "addend.data_ptr() == out.data_ptr() || !overlaps(addend, out)" in launch
    for name in ("up_pull_buffer", "allgather_add_pull_bf16"):
        assert f'.def("{name}", &MoeNvlinkIpcWorkspace::{name})' in launcher


def test_pull_gather_host_geometry_and_vector_addresses(tmp_path):
    """Execute the production geometry guard and index loop without CUDA."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required for pull gather host contracts")
    source, launcher = _native_sources()
    guard = _cpp_body(launcher, "void validate_up_pull(")
    body = _cpp_body(source, "void allgather_add_pull_bf16(")
    loop = body[body.index("    const int vecs"):body.rindex("    __syncthreads();")]
    cpp, exe = tmp_path / "pull.cpp", tmp_path / "pull"
    cpp.write_text(r'''
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <vector>
using namespace std;
#define TORCH_CHECK(ok, ...) do { if (!(ok)) throw runtime_error("invalid"); } while (0)
constexpr int kPeers = 8, kMaxAgCols = 1024, kThreads = 512;
struct uint4 { float v[8]; };
struct Dim { int x; } blockIdx, threadIdx, gridDim;
struct Region {
    size_t slot_bytes;
    template<class T> T* at(uint8_t* p, int slot) const {
        return reinterpret_cast<T*>(p + slot * slot_bytes);
    }
};
struct WS { bool mc = true; uint8_t* peers[8]; Region ag_pull; } nvls_;
int capacity_ = 512;
void validate_up_pull(int slot, int rows, int cols) {
''' + guard + r'''
}
uint4 load_bf16_vector(const float* p) { uint4 v; copy(p, p + 8, v.v); return v; }
uint4 unpack_bf16_vector(uint4 v) { return v; }
uint4 add_vector(uint4 a, uint4 b) { for (int i=0;i<8;++i) a.v[i]+=b.v[i]; return a; }
uint4 pack_bf16_vector(uint4 v) { return v; }
void store_bf16_vector(float* p, uint4 v) { copy(v.v, v.v+8, p); }
void pull(WS ws, int slot, const float* addend, float* out, int tokens, int cols) {
''' + loop + r'''
}
int main() {
    for (int slot : {-1,0,1,2}) for (int rows : {0,1,512,513})
    for (int cols : {-8,0,7,8,896,1024,1032}) {
        bool valid = slot>=0 && slot<2 && rows>0 && rows<=512 && cols>0 && cols<=1024 && cols%8==0;
        bool accepted = true;
        try { validate_up_pull(slot, rows, cols); } catch (runtime_error&) { accepted=false; }
        assert(accepted == valid);
    }
    nvls_.mc=false;
    try { validate_up_pull(0,1,8); assert(false); } catch (runtime_error&) {}
    nvls_.mc=true;
    for (int rows : {1,8,16,32,64,128,256,360,512}) for (int cols : {8,896,1024}) {
        vector<vector<float>> peers(8, vector<float>(2*rows*cols));
        WS ws; ws.ag_pull.slot_bytes = rows*cols*sizeof(float);
        for (int p=0;p<8;++p) {
            ws.peers[p]=reinterpret_cast<uint8_t*>(peers[p].data());
            for (int s=0;s<2;++s) for (int r=0;r<rows;++r) for (int c=0;c<cols;++c)
                peers[p][(s*rows+r)*cols+c] = float(s*100000+p*10000+r*cols+c);
        }
        for (int slot : {0,1}) for (int grid : {1,7,132}) for (bool alias : {false,true}) {
            gridDim.x=grid;
            vector<float> extra(rows*8*cols, 0.5f), result(rows*8*cols, -1.f);
            float* out = alias ? extra.data() : result.data();
            for (blockIdx.x=0;blockIdx.x<grid;++blockIdx.x)
                for (threadIdx.x=0;threadIdx.x<kThreads;++threadIdx.x)
                    pull(ws, slot, extra.data(), out, rows, cols);
            for (int r=0;r<rows;++r) for (int p=0;p<8;++p) for (int c=0;c<cols;++c)
                assert(out[(r*8+p)*cols+c] == peers[p][(slot*rows+r)*cols+c]+0.5f);
        }
    }
}
''')
    subprocess.run([compiler, "-std=c++17", "-O2", "-fsanitize=undefined", str(cpp), "-o", str(exe)],
                   check=True, capture_output=True, text=True, timeout=60)
    subprocess.run([str(exe)], check=True, capture_output=True, text=True, timeout=30)


def test_pull_wrapper_returns_views_and_preserves_output_alias():
    from unittest.mock import Mock

    ws = mxfp4_decode.MoeNvlinkIpcWorkspace.__new__(mxfp4_decode.MoeNvlinkIpcWorkspace)
    ws._native = native = Mock()
    view = torch.empty(3, 8, dtype=torch.bfloat16)
    native.up_pull_buffer.return_value = view
    assert ws.up_pull_buffer(1, 3, 8) is view
    native.up_pull_buffer.assert_called_once_with(1, 3, 8)
    out = torch.empty(3, 64, dtype=torch.bfloat16)
    assert ws.allgather_add_pull_bf16(1, out, out, 8) is out
    native.allgather_add_pull_bf16.assert_called_once_with(1, out, out, 8)
    native.up_pull_buffer.side_effect = RuntimeError("invalid slot")
    with pytest.raises(RuntimeError, match="invalid slot"):
        ws.up_pull_buffer(2, 3, 8)
    ws._native = None
    for action in (lambda: ws.up_pull_buffer(0, 3, 8),
                   lambda: ws.allgather_add_pull_bf16(0, out, out, 8)):
        with pytest.raises(RuntimeError, match="closed"):
            action()


def test_front_deferred_refill_and_paired_scale_stores(tmp_path):
    source, _ = _native_sources()
    body = _cpp_body(source, "void front_mxfp8_quant_allgather_nvls(")
    assert "wait_vector<false>" in body and "wait_vector<true>" not in body
    assert body.rindex("sf[packet") < body.index("cudaTriggerProgrammaticLaunchCompletion()")
    assert body.index("cudaTriggerProgrammaticLaunchCompletion()") < body.index("refill(")
    assert body.index("refill(") < body.index("finish_phase(ctr, phase)")
    assert "kFront448Threads = 14 * 32" in source
    quantize = _cpp_body(source, "void quantize_peer_row(")
    assert "num_warps = kThreads / 32" in quantize
    assert "group = warp; group < blocks; group += num_warps" in quantize
    assert "valid_tokens = *valid;" in body and body.count("*valid") == 1
    assert "quantize_peer_row<true, kThreads>(x, stride, row, row < valid_tokens" in body
    fixed = _cpp_body(body, "if constexpr (kFixedVecs == 29)")
    assert "if (lane < 29) v = wait_vector<false>(local + packet * 29 + lane" in fixed
    assert "if (lane < 28) reinterpret_cast<uint4*>(q)[packet * 28 + lane] = v" in fixed
    assert "/" not in fixed and "%" not in fixed
    for i, field in enumerate("xyzw"):
        assert f"const unsigned x{i} = __shfl_sync(0xffffffffu, v.{field}, 28);" in fixed
    assert body.count("for (int i = first; i < count; i += step)") == 2
    assert "refill(local + (kFixedVecs ? i * 29 + lane : i), ~0u)" in body
    scale_store = _cpp_body(body[body.index("if (word < cols / 16)"):], "} else {")
    fixed_store = _cpp_body(fixed, "if (lane < 7)")
    _, launcher = _native_sources()
    front_launch = _cpp_body(launcher, "void front(")
    assert "h == 3584" in front_launch and "sf.data_ptr()) & 1" in front_launch
    assert "cfg.blockDim = fixed_vecs ? kFront448Threads : kPeerThreads" in front_launch
    assert "front_kernel<true>(fixed_vecs)" in front_launch
    residency = _cpp_body(launcher, "for (bool fixed_vecs : {false, true})")
    assert "threads = fixed_vecs ? kFront448Threads : kPeerThreads" in residency
    assert "require_resident(kernel, threads, front_peer_stride(hidden), front_grid)" in residency
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required for scale-store host contracts")
    cpp, exe = tmp_path / "scale.cpp", tmp_path / "scale"
    cpp.write_text(r'''
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <vector>
struct uint4 { uint8_t bytes[16]; };
uint8_t packet_byte(uint4 v, int j) { return v.bytes[j]; }
void store(uint8_t* sf, int packet, int blocks, int word, int cols, uint4 v) {
''' + scale_store + r'''
}
void fixed_store(uint8_t* sf, int packet, uint4 v) {
    auto word = [&](int i) {
        unsigned bits = 0;
        for (int byte = 0; byte < 4; ++byte)
            bits |= unsigned(v.bytes[i * 4 + byte]) << (8 * byte);
        return bits;
    };
    const unsigned x0 = word(0), x1 = word(1), x2 = word(2), x3 = word(3);
    for (int lane = 0; lane < 7; ++lane) {
''' + fixed_store + r'''
    }
}
int main() {
    for (int blocks : {1,2,14,16,17,28,32,33}) for (int offset : {0,1,2}) {
        constexpr int packets=24;
        std::vector<uint8_t> buffer(packets*blocks+4, 255);
        uint8_t* sf=buffer.data()+offset;
        int cols=blocks*32;
        for (int packet=0;packet<packets;++packet) for (int base=0;base<blocks;base+=16) {
            uint4 v;
            for (int j=0;j<16;++j) v.bytes[j]=(packet*blocks+base+j)%251;
            store(sf,packet,blocks,cols/16+base/16,cols,v);
        }
        for (int i=0;i<packets*blocks;++i) assert(sf[i] == i%251);
        for (int i=0;i<offset;++i) assert(buffer[i]==255);
        for (size_t i=offset+packets*blocks;i<buffer.size();++i) assert(buffer[i]==255);
        if (blocks == 14 && offset % 2 == 0) {
            std::fill(buffer.begin(), buffer.end(), 255);
            for (int packet = 0; packet < packets; ++packet) {
                uint4 v;
                for (int j = 0; j < 16; ++j) v.bytes[j] = (packet * 14 + j) % 251;
                fixed_store(sf, packet, v);
            }
            for (int i = 0; i < packets * 14; ++i) assert(sf[i] == i % 251);
            for (int i = 0; i < offset; ++i) assert(buffer[i] == 255);
            for (size_t i = offset + packets * 14; i < buffer.size(); ++i) assert(buffer[i] == 255);
        }
    }
}
''')
    command = [compiler, "-std=c++17", "-fsanitize=undefined", str(cpp), "-o", str(exe)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    if result.returncode and ("libubsan" in result.stderr or "-lubsan" in result.stderr):
        command.remove("-fsanitize=undefined")
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    result.check_returncode()
    subprocess.run([str(exe)], check=True, capture_output=True, text=True, timeout=30)


def test_tensor_maps_only_promote_warm_activations():
    _, source = _native_sources()
    for name in ("map1_", "map2_", "act8_", "act16_", "act32_", "xmap"):
        call = re.search(rf"{name} = tensor_map\([^;]+;", source).group()
        promotion = "L2_256B" if name in ("map1_", "map2_") else "L2_128B"
        assert f"CU_TENSOR_MAP_L2_PROMOTION_{promotion}" in call


def _pull_gather_worker(rank, rendezvous):
    from batchgen.ops.gemm.small_m_bf16 import small_m_bf16_linear

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", init_method=f"file://{rendezvous}", rank=rank, world_size=8,
                            timeout=timedelta(minutes=2))
    ws = mxfp4_decode.MoeNvlinkIpcWorkspace(dist.group.WORLD, device, 512, 3584)
    assert ws.has_nvls_multicast
    options = dict(device=device, dtype=torch.bfloat16)
    cases = []
    for index, rows in enumerate((1, 8, 16, 32, 64, 128, 256, 360, 512)):
        cols = (8, 896, 1024)[index % 3]
        for slot in (0, 1):
            sym = ws.up_pull_buffer(slot, rows, cols)
            assert sym.shape == (rows, cols) and sym.dtype == torch.bfloat16
            assert sym.is_contiguous() and sym.data_ptr() % 32 == 0
            assert sym.data_ptr() == ws.up_pull_buffer(slot, 1, 8).data_ptr()
            assert sym.data_ptr() != ws.up_pull_buffer(1 - slot, 1, 8).data_ptr()
            cases.append(SimpleNamespace(
                rows=rows, cols=cols, slot=slot, sym=sym,
                x=torch.full((rows, 128), (rank + index) % 4, **options),
                weight=torch.full((cols, 128), 0.125, **options),
                addend=torch.full((rows, 8 * cols), rank * 0.5, **options),
                out=torch.empty(rows, 8 * cols, **options),
            ))

    def references():
        refs = []
        for case in cases:
            local = torch.mm(case.x, case.weight.t())
            peers = [torch.empty_like(local) for _ in range(8)]
            dist.all_gather(peers, local)
            refs.append((torch.cat(peers, 1).float() + case.addend.float()).bfloat16())
        return refs

    def run():
        for index, case in enumerate(cases):
            # Device-side rank skew stresses overwrite safety without a host wait.
            if rank == index % 8:
                torch.cuda._sleep(100_000)
            if case.slot:
                case.out.copy_(case.addend)
            assert small_m_bf16_linear(case.x, case.weight, out=case.sym) is case.sym
            ws.allgather_add_pull_bf16(
                case.slot, case.out if case.slot else case.addend, case.out, case.cols,
            )

    def check(refs):
        torch.cuda.synchronize()
        dist.barrier()
        for case, ref in zip(cases, refs):
            assert torch.equal(case.out, ref)

    refs = references()
    run()
    check(refs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for _ in range(4):
        graph.replay()
        check(refs)
    for case in cases:
        case.x.add_(1)
    refs = references()
    run()
    check(refs)
    graph.replay()
    check(refs)

    # No Lamport sentinel applies to raw producer bytes, including negative zero.
    extra = torch.zeros(1, 64, **options)
    for slot in (0, 1):
        ws.up_pull_buffer(slot, 1, 8).view(torch.int16).fill_(-32768)
        ws.allgather_add_pull_bf16(slot, extra, extra, 8)
    torch.cuda.synchronize()
    dist.barrier()
    assert torch.equal(extra, torch.zeros_like(extra))

    # Per-layer startup warmup repeats a fixed slot, with the model's front
    # collective ordering all peers before the next projection overwrites it.
    front_x = torch.ones(1, 448, **options)
    front_valid = torch.ones(1, device=device, dtype=torch.int32)
    front_q = torch.empty(1, 3584, device=device, dtype=torch.float8_e4m3fn)
    front_sf = torch.empty(1, 112, device=device, dtype=torch.uint8)
    case = cases[0]

    def repeat_layer():
        ws.front_mxfp8_quant_allgather(front_x, front_valid, front_q, front_sf)
        small_m_bf16_linear(case.x, case.weight, out=case.sym)
        ws.allgather_add_pull_bf16(case.slot, case.addend, case.out, case.cols)

    for _ in range(4):
        repeat_layer()
    torch.cuda.synchronize()
    dist.barrier()
    assert torch.equal(case.out, refs[0])
    layer_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(layer_graph):
        repeat_layer()
    for _ in range(4):
        layer_graph.replay()
    torch.cuda.synchronize()
    dist.barrier()
    assert torch.equal(case.out, refs[0])
    del layer_graph

    for slot, rows, cols in ((-1, 1, 8), (2, 1, 8), (0, 0, 8), (0, 513, 8),
                             (0, 1, 0), (0, 1, 7), (0, 1, 1032)):
        with pytest.raises(RuntimeError):
            ws.up_pull_buffer(slot, rows, cols)
    good = torch.empty(1, 64, **options)
    misaligned = torch.empty(65, **options)[1:].view(1, 64)
    overlap = torch.empty(72, **options)
    bad = [
        (-1, good, good, 8), (2, good, good, 8),
        (0, good[:0], good[:0], 8), (0, good, good, 7),
        (0, good.float(), good, 8), (0, good, good.float(), 8),
        (0, good.cpu(), good, 8), (0, good, good.cpu(), 8),
        (0, good.flatten(), good, 8), (0, good, good[:, :32], 8),
        (0, good[:, ::2], good, 8), (0, good, good[:, ::2], 8),
        (0, misaligned, good, 8), (0, good, misaligned, 8),
        (0, overlap[:64].view(1, 64), overlap[8:].view(1, 64), 8),
        (0, good, ws.up_pull_buffer(0, 1, 64), 8),
        (0, ws.up_pull_buffer(1, 1, 64), good, 8),
    ]
    for args in bad:
        with pytest.raises(RuntimeError):
            ws.allgather_add_pull_bf16(*args)
    ws.up_pull_buffer(1, 1, 8).zero_()
    ws.allgather_add_pull_bf16(1, extra, extra, 8)
    graph.replay()
    check(refs)
    del graph
    cases.clear()
    ws.close()
    dist.destroy_process_group()


@pytest.mark.skipif(
    torch.cuda.device_count() < 8
    or any(torch.cuda.get_device_capability(i) not in ((10, 0), (10, 3)) for i in range(8)),
    reason="requires eight compatible CUDA devices with multicast",
)
def test_pull_gather_direct_gemm_eight_gpu_replay(tmp_path):
    _spawn_with_watchdog(_pull_gather_worker, tmp_path / "pull-gather", seconds=600)


def _front_refill_worker(rank, rendezvous, hidden, scale_offset):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", init_method=f"file://{rendezvous}", rank=rank, world_size=8,
                            timeout=timedelta(minutes=2))
    ws = mxfp4_decode.MoeNvlinkIpcWorkspace(dist.group.WORLD, device, 512, hidden)
    assert ws.has_nvls_multicast
    torch.manual_seed(91 + rank)
    cases = []
    for rows in (1, 8, 16, 32, 64, 128, 256, 360, 512):
        storage = torch.full((rows * (hidden // 32) + 2,), 255, device=device, dtype=torch.uint8)
        cases.append(SimpleNamespace(
            x=torch.randn(rows, hidden // 8, device=device).bfloat16(),
            valid=torch.tensor([rows], device=device, dtype=torch.int32),
            q=torch.empty(rows, hidden, device=device, dtype=torch.float8_e4m3fn),
            storage=storage,
            sf=storage[scale_offset:scale_offset + rows * (hidden // 32)].view(rows, hidden // 32),
        ))

    def run():
        for case in cases:
            ws.front_mxfp8_quant_allgather(case.x, case.valid, case.q, case.sf)

    def check(refs):
        torch.cuda.synchronize()
        dist.barrier()
        for case, (q, sf) in zip(cases, refs):
            assert torch.equal(case.q.view(torch.uint8), q)
            assert torch.equal(case.sf, sf)
            assert bool((case.storage[:scale_offset] == 255).all())
            assert bool((case.storage[scale_offset + case.sf.numel():] == 255).all())

    refs = [_reference_quant(c.x, c.x.shape[0]) for c in cases]
    run()
    check(refs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    # An odd call count changes the starting slot on every replay.
    for _ in range(4):
        graph.replay()
        check(refs)
    for live_delta in (1, 0):
        for case in cases:
            case.x.mul_(2)
            case.valid.fill_(case.x.shape[0] - live_delta)
        refs = [_reference_quant(c.x, c.x.shape[0] - live_delta) for c in cases]
        graph.replay()
        check(refs)
    del graph
    cases.clear()
    ws.close()
    dist.destroy_process_group()


@pytest.mark.skipif(
    torch.cuda.device_count() < 8
    or any(torch.cuda.get_device_capability(i) not in ((10, 0), (10, 3)) for i in range(8)),
    reason="requires eight compatible CUDA devices with multicast",
)
@pytest.mark.parametrize("hidden", [3584, 4352])
@pytest.mark.parametrize("scale_offset", [0, 1])
def test_front_deferred_refill_eight_gpu_replay(tmp_path, hidden, scale_offset):
    _spawn_with_watchdog(_front_refill_worker, tmp_path / "front-refill", seconds=600,
                         worker_args=(hidden, scale_offset))


def test_allgather_add_refills_inline_before_output_publication():
    source, _ = _native_sources()
    body = _cpp_body(source, "void allgather_add_bf16(")
    trigger = body.index("if constexpr (!kEarlyPdl) cudaTriggerProgrammaticLaunchCompletion()")
    assert "wait_bf16_vector<false>" not in body
    assert "refill(" not in body
    assert (body.index("wait_bf16_vector<true>")
            < body.rindex("store_bf16_vector(out + offset")
            < body.rindex("__syncthreads();") < trigger
            < body.index("finish_phase(ctr, phase, shared_ag_seq)"))
    assert body.count("idx < recv_count; idx += stride") == 1


@pytest.mark.parametrize("diagnostic,retries", [
    ("cannot find libubsan", True),
    ("library not found for -lubsan", True),
    ("error: invalid syntax", False),
])
def test_scale_store_compiler_only_retries_missing_ubsan(monkeypatch, tmp_path, diagnostic, retries):
    calls = []

    def run(command, **kwargs):
        calls.append(list(command))
        return subprocess.CompletedProcess(command, 1 if len(calls) == 1 else 0,
                                           stdout="", stderr=diagnostic if len(calls) == 1 else "")

    monkeypatch.setattr(shutil, "which", lambda tool: "c++")
    monkeypatch.setattr(subprocess, "run", run)
    if retries:
        test_front_deferred_refill_and_paired_scale_stores(tmp_path)
        assert len(calls) == 3
        assert "-fsanitize=undefined" in calls[0]
        assert "-fsanitize=undefined" not in calls[1]
        assert calls[2] == [str(tmp_path / "scale")]
    else:
        with pytest.raises(subprocess.CalledProcessError):
            test_front_deferred_refill_and_paired_scale_stores(tmp_path)
        assert len(calls) == 1


def test_row448_finalize_dispatch_and_reduction_contract(tmp_path):
    """Run production eligibility and reduction with the cluster-order oracle."""
    source, launcher = _native_sources()
    body = _cpp_body(source, "void moe_finalize_ar_rmsnorm_nvls_1shot_row448(")
    assert "row += " not in body and "ClusterRowSum" not in body
    assert "const int row = blockIdx.x, col = tid" in body
    assert "constexpr int vecs = 448" in body and "float warp_ss[14]" in body
    assert body.index("const uint4 w_vec = load_bf16_vector(weight + col * 8)") < body.index("cudaGridDependencySynchronize()") < body.index("load_phase(ctr)")
    assert (body.index("push_vector<true>")
            < body.index("push_remote_peers(")
            < body.index("if constexpr (kTriggerAfterPush)")
            < body.index("sum_peers<false>")
            < body.index("sum_peers_skip_self<false>")
            < body.index("store_normalized")
            < body.index("if constexpr (!kTriggerAfterPush)")
            < body.index("refill(") < body.index("finish_phase("))
    assert "finalize_vector<kTopK, 8>" in body
    assert "store_normalized(out + output_i * 8, v, inv_val, w_vec)" in body
    finalize = _cpp_body(launcher, "void finalize(Params p")
    launch = _cpp_body(finalize, "if (row448_finalize(tokens, p.hidden))")
    assert "cfg.gridDim = tokens;" in launch and "cfg.blockDim = 448;" in launch
    assert "nvls_row448_kernel(p.top_k, trigger_after_push, true)" in launch
    assert "require_resident(nvls_row448_kernel(top_k, early, use_mc)" in launcher
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required for finalize contracts")
    eligibility = _cpp_body(launcher, "bool row448_finalize(")
    reduction = body[body.index("    float total = 0.f;"):body.index("    if (full_out")]
    assert "__syncthreads()" not in reduction
    assert "__shared__ float inv" not in body
    assert "if (tid == 0)" not in body
    after_publish = body[body.index("warp_ss[warp] = ss"):body.index("store_normalized")]
    assert after_publish.count("__syncthreads()") == 1
    cpp, exe = tmp_path / "row.cpp", tmp_path / "row"
    cpp.write_text(r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <random>
constexpr int kFinOneShot = 128;
struct Workspace {
    int capacity_, grid_cap_, cluster_finalize_max_;
    bool row448_finalize(int tokens, int hidden) const {
""" + eligibility + r"""
    }
};
float rsqrtf(float x) { return 1.f / std::sqrt(x); }
float reduce(const float* warp_ss, float eps) {
    struct { int hidden; } p{3584};
""" + reduction + r"""
    return inv_val;
}
int main() {
    for (int cap : {8, 21, 22, 32, 64, 128, 256, 512})
        for (int grid : {8, 21, 22, 32, 64, 128}) {
            for (int resident : {0, 8, 21, 57, 128}) {
                Workspace ws{cap, grid, std::min(21, resident)};
                for (int b = 0; b <= cap + 1; ++b) {
                    const bool expected = b > std::min(21, resident) && b <= 128 && b <= cap && b <= grid;
                    assert(ws.row448_finalize(b, 3584) == expected);
                    assert(!ws.row448_finalize(b, 4096));
                }
            }
        }
    std::mt19937 gen(51);
    for (int trial = 0; trial < 1000; ++trial) {
        float sums[14];
        for (auto& s : sums) s = std::ldexp(float(gen() % 65536), -int(gen() % 20));
        float total = 0.f;
        for (int c = 0; c < 7; ++c) {
            float partial = 0.f;
            for (int w = 0; w < 2; ++w) partial += sums[2 * c + w];
            total += partial;
        }
        float expected = rsqrtf(total / 3584 + 1e-6f);
        float actual = reduce(sums, 1e-6f);
        assert(std::memcmp(&actual, &expected, sizeof(float)) == 0);
    }
}
""")
    subprocess.run([compiler, "-std=c++17", "-Wno-unknown-pragmas", str(cpp), "-o", str(exe)],
                   check=True, capture_output=True, text=True, timeout=60)
    subprocess.run([str(exe)], check=True, timeout=10)


def test_route_quads_match_serial_rows_and_masks(tmp_path):
    """Run the production mark and expand code with aligned, offset, and partial quads."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required for routing contracts")
    source = (Path(__file__).resolve().parents[2]
              / "batchgen_kernels/src/moe/mxfp4_decode/persistent.cuh").read_text()
    quad = source[source.index("struct RouteQuad {"):source.index("template <int N, int kWords, bool kGate")]
    route = _cpp_body(source, "void route_impl(")
    emit = _cpp_body(route, "if (e < p.local && chunks > 0)")
    row = _cpp_body(route, "auto expanded_row =")
    expand = _cpp_body(route, "auto expand_quad =")
    cpp, exe = tmp_path / "quads.cpp", tmp_path / "quads"
    cpp.write_text(r"""
#include <algorithm>
#include <cassert>
#include <climits>
#include <cstdint>
#include <vector>
#define __device__
#define __forceinline__ inline
#define __popc __builtin_popcount
struct alignas(16) uint4 { unsigned x, y, z, w; };
uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x, y, z, w}; }
void atomicOr(unsigned* ptr, unsigned bits) { *ptr |= bits; }
struct uint2 { unsigned x, y; };
uint2 make_uint2(unsigned x, unsigned y) { return {x, y}; }
using std::min;
struct alignas(8) VInfo {
""" + _cpp_body(source, "struct alignas(8) VInfo") + r"""
};
struct Params { int routes, top_k, local, start; int* expanded_idx; VInfo* vinfo; unsigned* token_bits; };
int route_stride_e(int local) {
""" + _cpp_body(source, "int route_stride_e(") + "}\n" + quad + r"""
template<int kWords> void check(int tokens, int top_k, int local, int id_offset, int out_offset) {
    int routes = tokens * top_k;
    std::vector<int> input(routes + 4), output(routes + 8, -77);
    int* ids = input.data() + id_offset;
    constexpr int N = kWords <= 2 ? 16 : 32, pitch = kWords == 1 ? 2 : kWords;
    std::vector<VInfo> info(routes);
    std::vector<unsigned> token_bits(routes * pitch, ~0u);
    Params p{routes, top_k, local, 17, output.data() + 4 + out_offset, info.data(), token_bits.data()};
    int stride_e = route_stride_e(local), words = kWords;
    std::vector<unsigned> masks(words * stride_e), expected_masks(words * stride_e);
    std::vector<unsigned> row_base_e(local);
    std::vector<uint16_t> s_row(words * stride_e);
    std::vector<int> expected(local * tokens, -1);
    for (int r = 0; r < routes; ++r) {
        int tok = r / top_k;
        int e = (r % top_k == 0 || r % top_k == 1) ? 0 : (r * 31) % local;
        ids[r] = r % 9 == 2 ? INT_MIN : r % 9 == 4 ? INT_MAX : p.start + e;
        if (ids[r] == p.start + e) {
            expected[e * tokens + tok] = 0;
            expected_masks[(tok >> 5) * stride_e + e] |= 1u << (tok & 31);
        }
    }
    for (int r = 0; r < routes; r += 4)
        mark_route_quad(load_route_quad(p, ids, r), masks.data(), stride_e, (r / 4) & 31);
    assert(masks == expected_masks);
    int next = 0, groups = 0;
    for (int e = 0; e < local; ++e) {
        const int rows = next, row0 = 0, v0 = 0;
        unsigned bits[kWords];
        for (int w = 0; w < kWords; ++w) bits[w] = masks[w * stride_e + e];
        for (int tok = 0; tok < tokens; ++tok) {
            if (expected[e * tokens + tok] == 0) expected[e * tokens + tok] = next++;
        }
        const int count = next - rows, chunks = (count + N - 1) / N;
        if (chunks > 0) {
""" + emit + r"""
        }
        for (int c = 0; c < chunks; ++c) {
            const int v = groups + c;
            assert(info[v].expert == e && info[v].row_base == rows + c * N);
            assert(info[v].chunk == c && info[v].count == min(N, count - c * N));
            for (int w = 0; w < pitch; ++w)
                assert(token_bits[v * pitch + w] == (w < kWords ? expected_masks[w * stride_e + e] : 0u));
        }
        groups += chunks;
    }
    auto expanded_row = [&](unsigned e, unsigned tok) {
""" + row + r"""
    };
    auto expand_quad = [&](int r, const RouteQuad& quad) {
""" + expand + r"""
    };
    for (int r = 0; r < routes; r += 4)
        expand_quad(r, load_route_quad(p, ids, r));
    for (int r = 0; r < routes; ++r) {
        unsigned e = unsigned(ids[r]) - unsigned(p.start);
        assert(p.expanded_idx[r] == (e < unsigned(local) ? expected[e * tokens + r / top_k] : -1));
    }
    assert(p.expanded_idx[-1] == -77 && p.expanded_idx[routes] == -77);
}
int main() {
    for (int tokens : {1, 17, 32, 63, 65, 128, 256, 360, 511, 512})
        for (int local : {1, 31, 32, 129, 896})
            for (int top_k : {1, 3, 16})
                for (int offset = 0; offset < 4; ++offset)
                    (tokens <= 32 ? check<1> : tokens <= 64 ? check<2> : tokens <= 128 ? check<4> :
                     tokens <= 256 ? check<8> : check<16>)(tokens, top_k, local, offset & 1, offset >> 1);
}
""")
    subprocess.run([compiler, "-std=c++17", "-O1", "-fsanitize=undefined", str(cpp), "-o", str(exe)],
                   check=True, capture_output=True, text=True, timeout=60)
    subprocess.run([str(exe)], check=True, timeout=30)


def test_route_four_warp_scan_exact_prefix_and_storage(tmp_path):
    """Execute the production uint32 scan with a shuffle-stage host oracle."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required for scan contracts")
    source = (Path(__file__).resolve().parents[2]
              / "batchgen_kernels/src/moe/mxfp4_decode/persistent.cuh").read_text()
    body = _cpp_body(source, "void route_impl(")
    scan = _cpp_body(body, "if constexpr (kThreads == kRouteWarpScanThreads)")
    assert scan.count("__syncthreads()") == 1
    assert "Scan(" not in scan and "RouteWarpScanStorage, typename Scan::TempStorage" in body
    _, launcher = _native_sources()
    for n, w in ((16, 1), (16, 2), (32, 4), (32, 8)):
        assert f"configure_warp_scan_route<{n}, {w}>()" in launcher
    storage = _cpp_body(source, "struct RouteWarpScanStorage")
    constants = "\n".join(re.search(rf"constexpr int {n} = [^;]+;", source).group()
                          for n in ("kRouteSmem", "kSmem", "kMaxLocal", "kPrefixEntries"))
    cpp, exe = tmp_path / "scan.cpp", tmp_path / "scan"
    cpp.write_text(r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstddef>
#include <numeric>
#include <random>
struct RouteWarpScanStorage {
""" + storage + r"""
} scratch{};
uint32_t values[128], prefixes[128], totals[128];
int t;
uint32_t __shfl_up_sync(unsigned, uint32_t, int off) {
    const int lane = t & 31, base = t - lane;
    uint32_t result = 0;
    for (int l = std::max(0, lane - 2 * off + 1); l <= lane - off; ++l)
        result += values[base + l];
    return result;
}
void __syncthreads() {}
void scan_thread() {
    uint32_t packed = values[t], prefix = 0, total = 0;
""" + scan + r"""
    prefixes[t] = prefix; totals[t] = total;
}
template<int kWords> void layout() {
""" + constants + r"""
    unsigned small_masks[kWords == 1 ? 2048 : 1];
    uint16_t s_row[kPrefixEntries];
    uint32_t warp_total;
    constexpr size_t bytes = sizeof(small_masks) + sizeof(s_row) +
                             sizeof(scratch) + sizeof(warp_total);
    static_assert(sizeof(scratch) == 4 * sizeof(uint32_t));
    static_assert(bytes <= 48 * 1024 && bytes + kRouteSmem <= kSmem);
    for (int local = 1; local <= 128; ++local)
        assert(std::max(32, local) * kWords <= kPrefixEntries);
}
int main() {
    layout<1>(); layout<2>(); layout<4>(); layout<8>();
    std::mt19937 gen(23);
    for (int local : {1, 31, 32, 33, 64, 65, 112, 127, 128})
        for (int tokens : {1, 16, 32, 33, 64, 65, 128, 129, 255, 256})
            for (int kind = 0; kind < 3; ++kind) {
                int tile = tokens <= 64 ? 16 : 32;
                for (t = 0; t < 128; ++t) {
                    unsigned count = t >= local ? 0 : kind == 0 ? 0 :
                                     kind == 1 ? tokens : gen() % (tokens + 1);
                    values[t] = ((count + tile - 1) / tile) | (count << 16);
                }
                // First pass publishes all four warp totals; the second reads them.
                for (t = 0; t < 128; ++t) scan_thread();
                for (t = 0; t < 128; ++t) scan_thread();
                uint32_t prefix = 0;
                const auto total = std::accumulate(values, values + 128, uint32_t(0));
                for (t = 0; t < 128; ++t) {
                    assert(prefixes[t] == prefix && totals[t] == total);
                    prefix += values[t];
                }
            }
}
""")
    subprocess.run([compiler, "-std=c++17", "-Wno-unknown-pragmas", str(cpp), "-o", str(exe)],
                   check=True, capture_output=True, text=True, timeout=60)
    subprocess.run([str(exe)], check=True, timeout=10)


def test_route_full_block_scan_exact_prefix_and_storage(tmp_path):
    """Execute both production shuffle levels against serial packed prefixes."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required for scan contracts")
    source = (Path(__file__).resolve().parents[2]
              / "batchgen_kernels/src/moe/mxfp4_decode/persistent.cuh").read_text()
    body = _cpp_body(source, "void route_impl(")
    scan = _cpp_body(body, "else if constexpr (kThreads == kRouteThreads)")
    assert scan.count("__syncthreads()") == 1 and "Scan(" not in scan
    assert "RouteBlockScanStorage, std::conditional_t" in body
    assert "if (base + kThreads < p.local) __syncthreads();" in body
    assert body.index("rows += nr;") < body.index("if (base + kThreads < p.local)")
    storage = _cpp_body(source, "struct RouteBlockScanStorage")
    constants = "\n".join(re.search(rf"constexpr int {n} = [^;]+;", source).group()
                          for n in ("kRouteSmem", "kSmem", "kMaxLocal", "kPrefixEntries"))
    cpp, exe = tmp_path / "block_scan.cpp", tmp_path / "block_scan"
    cpp.write_text(r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstddef>
#include <numeric>
#include <random>
struct RouteBlockScanStorage {
""" + storage + r"""
} scratch{};
uint32_t values[1024], prefixes[1024], totals[1024];
int t, up_calls, broadcast_calls;
uint32_t __shfl_up_sync(unsigned, uint32_t, int off) {
    const int lane = t & 31, base = t - lane;
    const bool block_level = up_calls++ >= 5;
    uint32_t result = 0;
    for (int l = std::max(0, lane - 2 * off + 1); l <= lane - off; ++l)
        result += block_level ? scratch.warp_totals[l] : values[base + l];
    return result;
}
uint32_t __shfl_sync(unsigned, uint32_t, int src) {
    const int end = broadcast_calls++ == 0 ? src : src + 1;
    return std::accumulate(scratch.warp_totals, scratch.warp_totals + end, uint32_t(0));
}
void __syncthreads() {}
void scan_thread() {
    up_calls = broadcast_calls = 0;
    uint32_t packed = values[t], prefix = 0, total = 0;
""" + scan + r"""
    prefixes[t] = prefix; totals[t] = total;
}
template<int kWords> void layout() {
""" + constants + r"""
    unsigned small_masks[kWords == 1 ? 2048 : 1];
    uint16_t s_row[kPrefixEntries];
    uint32_t warp_total;
    constexpr size_t bytes = sizeof(small_masks) + sizeof(s_row) +
                             sizeof(scratch) + sizeof(warp_total);
    static_assert(sizeof(scratch) == 32 * sizeof(uint32_t));
    static_assert(bytes <= 48 * 1024 && bytes + kRouteSmem <= kSmem);
}
int main() {
    layout<1>(); layout<2>(); layout<4>(); layout<8>(); layout<16>();
    std::mt19937 gen(31);
    for (int local : {1, 31, 32, 33, 128, 129, 896, 1023, 1024, 1025, 2049})
        for (int tokens : {1, 16, 17, 32, 33, 64, 65, 128, 256, 512})
            for (int kind = 0; kind < 3; ++kind) {
                const int tile = tokens <= 64 || (local >= 512 && tokens <= 128) ? 16 : 32;
                uint32_t running = 0, reference = 0;
                unsigned remaining = 65535;
                for (int base = 0; base < local; base += 1024) {
                    for (t = 0; t < 1024; ++t) {
                        unsigned count = base + t >= local ? 0 : kind == 0 ? 0 :
                                         kind == 1 ? tokens : gen() % (tokens + 1);
                        count = std::min(count, remaining);
                        remaining -= count;
                        values[t] = ((count + tile - 1) / tile) | (count << 16);
                    }
                    // Publish every warp total before evaluating the block level.
                    for (t = 0; t < 1024; ++t) scan_thread();
                    for (t = 0; t < 1024; ++t) scan_thread();
                    const auto total = std::accumulate(values, values + 1024, uint32_t(0));
                    for (t = 0; t < 1024; ++t) {
                        assert(running + prefixes[t] == reference && totals[t] == total);
                        reference += values[t];
                    }
                    running += total;
                    assert(running == reference);
                }
            }
}
""")
    subprocess.run([compiler, "-std=c++17", "-Wno-unknown-pragmas", str(cpp), "-o", str(exe)],
                   check=True, capture_output=True, text=True, timeout=60)
    subprocess.run([str(exe)], check=True, timeout=10)


@pytest.mark.parametrize("kernel", ["cluster", "row448"])
def test_finalize_preloads_only_routing_metadata_before_wait(kernel):
    source, _ = _native_sources()
    body = _cpp_body(source, f"void moe_finalize_ar_rmsnorm_nvls_1shot_{kernel}(")
    before, after = body.split("cudaGridDependencySynchronize();", 1)
    assert "tid < kTopK" in before and "< tokens" in before
    assert before.index("row_idx[tid] = p.expanded_idx[") < before.rindex("__syncthreads();")
    assert before.index("row_scores[tid] = p.scores[") < before.rindex("__syncthreads();")
    assert "p.gemm2_out" not in before and "load_phase(" not in before
    assert after.lstrip().startswith(
        "const __nv_bfloat16* gemm2_out = pdl_acquire_ptr(p.gemm2_out);")
    assert after.index("load_phase(ctr)") < after.index("slot = phase & 1")
    assert "__restrict__" not in body
    if kernel == "cluster":
        assert "row +=" not in body
        assert "expanded_idx = row_idx" in body and "scores = row_scores" in body


def test_gemv_eight_column_packets_match_receiver_layout():
    source, launcher = _native_sources()
    push = _cpp_body(source, "void up_proj_gemv_push_bf16(")
    vector_store = _cpp_body(push, "if constexpr (kNSplit == 8)")
    assert "ws.slice(ws.peers[ws.rank], slot, tx, ws.rank) + bx" in vector_store
    assert "push_vector<kUseMc>" in vector_store and "sanitize_vector(value)" in vector_store
    assert "config(b, cols / 8)" in _cpp_body(launcher, "void launch_up_proj_gemv_push(")
    for cols in (8, 16, 896, 1024):
        for bx in range(cols // 8):
            # One uint4 is the receiver's eight-column packet, without pair scaling.
            assert bx * 16 == (bx * 8) * 2
    for m in (0, 1, 2):
        assert f"up_proj_gemv_push_bf16<{m}, 8, kUseMc>" in launcher


def test_finalize_load_batches_preserve_order_and_masked_routes(tmp_path):
    """Execute the production gather with adversarial FP32 cancellation."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required for ordered gather contracts")
    source = (Path(__file__).resolve().parents[2]
              / "batchgen_kernels/src/moe/mxfp4_decode/persistent.cuh").read_text()
    body = _cpp_body(source, "uint4 finalize_vector(")
    assert body.index("values[j] =") < body.index("const Float8 x = unpack_bf16_vector(values[j])")
    cpp, executable = tmp_path / "gather.cpp", tmp_path / "gather"
    cpp.write_text(r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
using __nv_bfloat16 = uint16_t;
struct float2 { float x, y; };
struct Float8 { float2 v0, v1, v2, v3; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x,y,z,w}; }
float bf(uint16_t value) {
    uint32_t bits = uint32_t(value) << 16;
    float out; std::memcpy(&out, &bits, sizeof(out)); return out;
}
uint16_t pack(float value) {
    uint32_t bits; std::memcpy(&bits, &value, sizeof(bits));
    return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
float2 pair(uint32_t value) { return {bf(uint16_t(value)), bf(uint16_t(value >> 16))}; }
Float8 unpack_bf16_vector(uint4 v) { return {pair(v.x),pair(v.y),pair(v.z),pair(v.w)}; }
uint32_t pack_pair(float2 v) { return uint32_t(pack(v.x)) | (uint32_t(pack(v.y)) << 16); }
uint4 pack_bf16_vector(Float8 v) { return {pack_pair(v.v0),pack_pair(v.v1),pack_pair(v.v2),pack_pair(v.v3)}; }
float2 weighted_pair(float2 a, float2 b, float w) { return {std::fma(b.x,w,a.x),std::fma(b.y,w,a.y)}; }
template<int kTopK, int kLoadBatch> uint4 gather(
    const __nv_bfloat16* gemm2_out, int hidden, int top_k, int vec,
    const int* rows, const float* weights) {
""" + body + r"""
}
int main() {
    alignas(16) uint16_t values[32][24];
    std::mt19937 gen(71);
    for (int trial = 0; trial < 256; ++trial) {
        for (auto& row : values) for (auto& x : row)
            x = pack(trial == 0 ? 1.f : std::ldexp(float(int(gen()%255)-127), -int(gen()%8)));
        int rows[16]; float scores[16];
        for (int k = 0; k < 16; ++k) {
            rows[k] = trial == 0 ? k : int(gen()%33)-1;
            scores[k] = rows[k] < 0 ? std::numeric_limits<float>::quiet_NaN()
                                    : std::ldexp(float(int(gen()%255)-127), -int(gen()%8));
        }
        if (trial == 0) {
            for (int k = 0; k < 16; ++k) scores[k] = 0.f;
            scores[0] = 1e20f; scores[1] = 1.f; scores[2] = -1e20f; scores[3] = 3.f;
        }
        for (int col = 0; col < 3; ++col) {
            uint16_t expected[8];
            for (int j = 0; j < 8; ++j) {
                float sum = 0.f;
                for (int k = 0; k < 16; ++k)
                    if (rows[k] >= 0) sum = std::fma(bf(values[rows[k]][col*8+j]), scores[k], sum);
                expected[j] = pack(sum);
            }
            for (uint4 actual : {gather<16,4>(&values[0][0],24,16,col,rows,scores),
                                 gather<16,8>(&values[0][0],24,16,col,rows,scores),
                                 gather<16,16>(&values[0][0],24,16,col,rows,scores),
                                 gather<0,8>(&values[0][0],24,16,col,rows,scores)})
                assert(std::memcmp(&actual, expected, sizeof(actual)) == 0);
        }
    }
}
""")
    subprocess.run([compiler, "-std=c++17", "-Wno-unknown-pragmas", str(cpp), "-o", str(executable)],
                   check=True, capture_output=True, text=True, timeout=60)
    subprocess.run([str(executable)], check=True, timeout=30)


def test_round_robin_collective_vector_ownership(tmp_path):
    """Execute both production index expressions, including capped grids."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required for collective ownership contracts")
    source, launcher = _native_sources()
    ar = _cpp_body(source, "void nvls_allreduce_bf16(")
    ag = _cpp_body(source, "void allgather_add_bf16(")
    assert ar.count("for (int i = global_tid;") == 2
    assert ag.count("for (size_t idx = global_tid;") == 2
    assert "(vecs + 31) / 32" in _cpp_body(launcher, "void all_reduce(")
    assert "(total_recv + vectors_per_cta - 1) / vectors_per_cta" in _cpp_body(launcher, "void allgather_add(")
    expressions = [re.search(r"const (?:int|size_t) global_tid = [^;]+;", body).group()
                   for body in (ar, ag)]
    cpp, executable = tmp_path / "ownership.cpp", tmp_path / "ownership"
    cpp.write_text(r"""
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <vector>
struct { unsigned x; } blockIdx, gridDim, threadIdx;
constexpr int kArOneShotThreads = 128;
constexpr int kAgThreads = 128;
struct { unsigned x; } blockDim;
template<int kThreads> size_t ar_index() {
""" + expressions[0] + "\nreturn global_tid;\n}\ntemplate<int kThreads> size_t ag_index() {\n" + expressions[1] + r"""
return global_tid;
}
int main() {
    for (int threads : {128,256,512}) for (int cap : {1,7,32,64,128})
        for (int count : {1,8,31,32,33,128,448,896,8192,16385}) {
            const int span = threads == 128 ? 32 : threads;
            gridDim.x = std::min(cap, std::max(1, (count + span - 1) / span));
            blockDim.x = threads;
            std::vector<int> ar(count), ag(count);
            for (blockIdx.x = 0; blockIdx.x < gridDim.x; ++blockIdx.x)
                for (threadIdx.x = 0; threadIdx.x < blockDim.x; ++threadIdx.x) {
                    size_t start = threads == 128 ? ar_index<128>() :
                                   threads == 256 ? ar_index<256>() : ar_index<512>();
                    for (size_t i = start; i < size_t(count); i += gridDim.x * blockDim.x) ++ar[i];
                    start = threads == 128 ? ag_index<128>() :
                            threads == 256 ? ag_index<256>() : ag_index<512>();
                    for (size_t i = start; i < size_t(count); i += gridDim.x * blockDim.x) ++ag[i];
                }
            for (int i = 0; i < count; ++i) assert(ar[i] == 1 && ag[i] == 1);
        }
}
""")
    subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", str(cpp), "-o", str(executable)],
                   check=True, capture_output=True, text=True, timeout=60)
    subprocess.run([str(executable)], check=True, timeout=30)


def test_two_shot_routes_weights_and_resident_grid_contract():
    source, launcher = _native_sources()
    body = _cpp_body(source, "void moe_finalize_ar_rmsnorm_nvls_2shot(")
    before, after = body.split("cudaGridDependencySynchronize();", 1)
    assert "row_idx[tid] = p.expanded_idx[" in before
    assert "row_scores[tid] = p.scores[" in before
    assert "p.gemm2_out" not in before and "load_phase(" not in before
    assert "finalize_vector<kTopK, 8>" in after
    reload = _cpp_body(after, "if (row != blockIdx.x)")
    assert reload.index("__syncthreads()") < reload.index("row_idx[tid]") < reload.rindex("__syncthreads()")
    assert after.index("load_bf16_vector(weight + (begin + l) * 8)") < after.index("wait_partial(")
    assert "extra_weights[l]" in after and "owned_weight" in after
    assert "kPeerThreads = 256" in source
    assert "kFin2ShotThreads = kPeerThreads" in source
    assert "fin_2shot_grid_ = std::min(fin_2shot_grid_, sms * blocks)" in launcher
    assert "std::min(capacity_, fin_2shot_grid_)" in launcher
    launch = _cpp_body(launcher, "void finalize(Params")
    assert "cfg.gridDim = std::min(tokens, fin_2shot_grid_)" in launch
    assert "cfg.blockDim = kFin2ShotThreads" in launch


def test_standalone_two_shot_allreduce_geometry_executes_on_cpu(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required")
    source, launcher = _native_sources()
    body = _cpp_body(launcher, "void all_reduce(")
    begin = body.index("const int vecs =")
    end = body.index("C10_CUDA_CHECK(cudaLaunchKernelEx")
    launch = body[begin:end]
    cpp, executable = tmp_path / "allreduce_grid.cpp", tmp_path / "allreduce_grid"
    cpp.write_text(r"""
#include <algorithm>
#include <cassert>
#include <cstddef>
constexpr int kArOneShotBytes = 512 * 1024, kCoResArOneShotBytes = 64 * 1024;
constexpr int kPeerThreads = 256, kArThreads = 1024, kArOneShotThreads = 128;
constexpr int kResidualHidden = 7168, kPeers = 8;
struct Tensor {
    int elements;
    int numel() const { return elements; }
    size_t nbytes() const { return size_t(elements) * 2; }
};
struct Config { int blockDim = 0, gridDim = 0; };
Config config(int) { return {}; }
template <bool TwoShot, int Threads = TwoShot ? kArThreads : kPeerThreads,
          bool UseMc = true, bool EarlyPdl = false>
int nvls_allreduce_bf16() { return Threads; }
void check(Tensor x, int max_ctas, int grid_cap_) {
    const bool has_peers = true;
""" + launch + r"""
    assert(one_shot == (x.nbytes() <= (max_ctas ? 64u : 512u) * 1024));
    assert(cfg.blockDim == kernel());
    assert(cfg.gridDim > 0 && cfg.gridDim <= grid_cap_ && cfg.gridDim <= 512);
    if (!one_shot) {
        assert(cfg.blockDim == (max_ctas ? 1024 : 256));
        int expected = max_ctas ? std::min(grid_cap_, max_ctas)
            : std::min(grid_cap_, std::max(32, (x.numel() / 64 + 31) / 32));
        assert(cfg.gridDim == expected);
    }
}
int main() {
    for (int batch : {1, 8, 16, 32, 64, 128, 256, 360, 512})
        for (int cap : {1, 16, 32, 64, 128, 512})
            for (int max_ctas : {0, 1, 2, 8, 64, 512}) check({batch * 7168}, max_ctas, cap);
}
""")
    subprocess.run([compiler, "-std=c++17", str(cpp), "-o", str(executable)],
                   check=True, capture_output=True, text=True, timeout=60)
    subprocess.run([str(executable)], check=True, timeout=30)
    semaphores = _cpp_body(source, "struct NvlsSemaphores")
    assert "ar_ready[kNvlsGrid], ar_done[kNvlsGrid]" in semaphores
    assert "kNvlsGrid = 512" in source
    assert "grid_cap_ = std::min(sms, kNvlsGrid)" in launcher
    protocol = _cpp_body(source, "void nvls_allreduce_bf16(")
    ready = "mc_barrier_rel_acq(ws, ws.semaphores().ar_ready[blockIdx.x])"
    done = "mc_barrier_rel_acq(ws, ws.semaphores().ar_done[blockIdx.x])"
    assert protocol.index("cudaGridDependencySynchronize()") < protocol.index(ready) < protocol.index(done)
    assert protocol.rindex("cudaTriggerProgrammaticLaunchCompletion()") < protocol.index("finish_phase(ctr, phase")
