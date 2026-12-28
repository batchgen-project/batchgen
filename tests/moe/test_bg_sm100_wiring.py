"""CPU contracts for native routed MXFP4 decode selection, residency and kernel ABI."""

import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.ops.moe import fused_moe_mxfp4_backends as backends
from batchgen.ops.moe import fused_moe_mxfp4_flashinfer as flash
from batchgen_kernels.moe import mxfp4_decode


class CpuArena:
    """One allocation, monotonic aligned carves, stable views across remaps."""

    def __init__(self, nbytes):
        self.storage = torch.empty(nbytes, dtype=torch.uint8)
        self.size = nbytes
        self.cursor = 0
        self.carves = 0
        self.allocations = 1
        self.is_mapped = False
        self.unmaps = 0

    def map(self):
        assert not self.is_mapped
        self.is_mapped = True

    def unmap(self):
        assert self.is_mapped
        self.is_mapped = False
        self.unmaps += 1
        self.storage.zero_()

    def carve(self, shape, dtype):
        assert self.is_mapped
        begin = (self.cursor + 255) // 256 * 256
        end = begin + math.prod(shape) * dtype.itemsize
        assert end <= self.size
        self.cursor = end
        self.carves += 1
        return self.storage[begin:end].view(dtype).reshape(shape)


def sources(*, count=16, n=64, k=128):
    gen = torch.Generator().manual_seed(7)

    def rnd(*shape):
        return torch.randint(0, 256, shape, dtype=torch.uint8, generator=gen)

    return [
        {
            "w1": (rnd(n, k // 2), rnd(n, k // 32)),
            "w3": (rnd(n, k // 2), rnd(n, k // 32)),
            "w2": (rnd(n // 2, k), rnd(n // 32, k)),
        }
        for _ in range(count)
    ]


@pytest.fixture
def modules(monkeypatch):
    class Pack:
        def prepare_for(self, backend, view):
            assert backend == "trtllm_fp4_routed"
            self.view = view

    fapi = SimpleNamespace(MoEWeightPack=Pack)
    fused = ModuleType("flashinfer.fused_moe")
    fused.api = fapi
    monkeypatch.setitem(sys.modules, "flashinfer.fused_moe", fused)
    prepare = ModuleType("flashinfer.fused_moe.prepare")
    prepare._activation_param_view = lambda *args: {}
    prepare._normalize_activation = lambda value: value
    prepare._gemm1_rows = lambda n, act: 2 * n
    monkeypatch.setitem(sys.modules, prepare.__name__, prepare)

    def rank_windows(N, K, tp_rank, tp_size, device):
        from batchgen.ops.moe.expert_layout_device import ByteWindow

        n = N // tp_size
        g1, g1s = 2 * n * (K // 2), 2 * n * (K // 32)
        tiles = max(K // 128, 1)
        s_row = (K // tiles) * (n // 32)
        return {
            "g1_packed": ByteWindow(tp_rank * g1, 1, g1, g1),
            "g1_scale": ByteWindow(tp_rank * g1s, 1, g1s, g1s),
            "g2_packed": ByteWindow(tp_rank * (n // 2), K, N // 2, n // 2),
            "g2_scale": ByteWindow(tp_rank * s_row, tiles, (K // tiles) * (N // 32), s_row),
        }

    monkeypatch.setattr(flash, "_rank_windows", rank_windows)
    monkeypatch.setattr(flash, "_moe_config", lambda *args, **kwargs: SimpleNamespace(
        activation="situ", quant=None,
    ))
    monkeypatch.setattr(flash, "_get_moe_layer", lambda cfg, device: SimpleNamespace())
    monkeypatch.setattr(flash, "_BG_SM100_WORKSPACE_CACHE", {})
    return None, flash


class _ResidentHarness:
    """Minimal multi-layer build/suspend/refill harness over PR4 ops APIs."""

    def __init__(self, all_sources, *, layout="ep", world=2, rank=1):
        self.all_sources = all_sources
        self.layout = layout
        self.world = world
        self.rank = rank
        self.num_experts = len(all_sources)
        self.experts_per_rank = self.num_experts // world
        self.local_expert_start = self.experts_per_rank if layout == "ep" else 0
        self.tp_slice = None if layout == "ep" else (rank, world)
        self.decode_impl = "bg_sm100"
        self.device = torch.device("cpu")
        self._resident_ep_arena = None
        self._resident_ep_shards = {}

    def _layer_sources(self):
        if self.layout == "ep":
            lo = self.local_expert_start
            return self.all_sources[lo:lo + self.experts_per_rank]
        return self.all_sources

    def _init_resident_ep_decode(self):
        srcs = self._layer_sources()
        if not self._resident_ep_shards:
            layout = flash.flashinfer_shuffled_weight_layout(srcs, self.tp_slice)
            per_layer = sum((math.prod(s) * d.itemsize + 255) // 256 * 256 for s, d in layout)
            arena = CpuArena(per_layer * 2)
            arena.map()
            self._resident_ep_arena = arena
            built = {}
            try:
                for layer_idx in (0, 1):
                    built[layer_idx] = flash.build_layer_shard_flashinfer_shuffled(
                        srcs, self.device, num_experts=self.num_experts, top_k=16,
                        expert_start=self.local_expert_start, arena=arena,
                        tp_slice=self.tp_slice, decode_impl=self.decode_impl,
                        max_decode_tokens=512,
                    )
            except Exception:
                self._resident_ep_shards = {}
                raise
            self._resident_ep_shards = built
            return
        self._resident_ep_arena.map()
        for shard in self._resident_ep_shards.values():
            if shard._decode_impl != self.decode_impl:
                raise RuntimeError(
                    f"recorded shard impl {shard._decode_impl!r} does not match {self.decode_impl!r}"
                )
            flash.refill_layer_shard_flashinfer_shuffled(shard)

    def _release_resident_ep_decode(self):
        self._resident_ep_arena.unmap()


@pytest.fixture
def native_manager(modules, monkeypatch):
    def build(*, layout="ep", shared=True, device="cpu"):
        obj = _ResidentHarness(sources(count=16), layout=layout, world=2, rank=1)
        obj.device = torch.device(device)
        workspace = Mock(side_effect=lambda *a, **kw: object())
        if shared:
            monkeypatch.setattr(mxfp4_decode, "create_workspace", workspace, raising=False)
        else:
            monkeypatch.delattr(mxfp4_decode, "create_workspace", raising=False)
        ctor = Mock(side_effect=lambda *a, **kw: Mock())
        monkeypatch.setattr(backends, "BatchGenSm100Mxfp4RoutedRunner", ctor)
        return obj, ctor, workspace

    return build


def test_normalize_and_layout_family():
    assert flash.MOE_DECODE_IMPL_BG_SM100 == "bg_sm100"
    assert flash.normalize_moe_decode_impl(" BG_SM100 ") == "bg_sm100"
    for impl in (" BG_SM100 ", "flashinfer_trtllm"):
        assert flash.is_shuffled_native_fp4_impl(impl)
    for impl in (None, "marlin"):
        assert not flash.is_shuffled_native_fp4_impl(impl)
    with pytest.raises(ValueError, match="unknown"):
        flash.is_shuffled_native_fp4_impl("unknown")


@pytest.mark.parametrize("local_experts,inter,tp_slice", [(896, 384, (7, 8)), (112, 3072, None)])
def test_production_weight_shapes(local_experts, inter, tp_slice):
    packed = torch.empty(3072, 3584 // 2, device="meta", dtype=torch.uint8)
    experts = [{"w1": (packed, None)}] * local_experts
    layout = flash.flashinfer_shuffled_weight_layout(experts, tp_slice=tp_slice)
    assert layout == (
        ((local_experts, 2 * inter, 3584 // 2), torch.uint8),
        ((local_experts, 2 * inter * 112), torch.uint8),
        ((local_experts, 3584, inter // 2), torch.uint8),
        ((local_experts, 3584 * (inter // 32)), torch.uint8),
    )


@pytest.mark.parametrize("layout", ["ep", "tp"])
def test_build_refill_and_workspace_sharing(native_manager, modules, monkeypatch, layout):
    _, adapter = modules
    prepare = Mock(wraps=adapter._prepare_flashinfer_shard)
    monkeypatch.setattr(adapter, "_prepare_flashinfer_shard", prepare)
    obj, ctor, workspace = native_manager(layout=layout)
    obj._init_resident_ep_decode()
    arena = obj._resident_ep_arena
    start, local_n = (8, 64) if layout == "ep" else (0, 32)
    workspace.assert_called_once_with(
        torch.device("cpu"), num_experts=16, top_k=16, hidden=128, inter=local_n, max_tokens=512,
    )
    assert ctor.call_count == len(obj._resident_ep_shards) == 2
    saved = []
    for shard, call in zip(obj._resident_ep_shards.values(), ctor.call_args_list):
        assert shard._decode_impl == "bg_sm100"
        assert shard._moe_layer is not None and shard._weight_pack is not None
        assert shard._weight_pack.view is shard._view
        keys = ("gemm1_weights", "gemm1_weights_scale", "gemm2_weights", "gemm2_weights_scale")
        for block, key, bound in zip(call.args, keys, shard._bg_sm100_bound_blocks, strict=True):
            assert shard._view[key].data_ptr() == block.data_ptr() == bound.data_ptr()
            assert bound is not block
        assert all(a is b for a, b in zip(call.args, shard._weight_blocks, strict=True))
        assert call.kwargs == dict(
            num_experts=16, top_k=16, expert_start=start, max_tokens=512,
            workspace=ctor.call_args_list[0].kwargs["workspace"],
        )
        assert all(t.untyped_storage().data_ptr() == arena.storage.data_ptr() for t in call.args)
        weight_bytes = sum(t.nbytes for t in call.args)
        assert weight_bytes == arena.size // 2
        assert shard.nbytes() == weight_bytes + shard.num_local * 4
        saved.append([t.clone() for t in call.args])

    obj._release_resident_ep_decode()
    obj._init_resident_ep_decode()
    assert ctor.call_count == prepare.call_count == 2
    assert workspace.call_count == 1 and arena.carves == 8
    for shard, expected in zip(obj._resident_ep_shards.values(), saved):
        for t, original in zip(shard._weight_blocks, expected):
            assert torch.equal(t, original)


@pytest.mark.parametrize("index", range(4))
@pytest.mark.parametrize("rebind", [False, True])
def test_refill_rejects_relocated_weight(native_manager, index, rebind):
    obj, _, _ = native_manager()
    obj._init_resident_ep_decode()
    shard = obj._resident_ep_shards[0]
    blocks = list(shard._weight_blocks)
    if rebind:
        blocks[index].set_(blocks[index].clone())
    else:
        blocks[index] = blocks[index].clone()
    shard._weight_blocks = tuple(blocks)
    obj._release_resident_ep_decode()
    with pytest.raises(RuntimeError, match="bg_sm100.*address"):
        obj._init_resident_ep_decode()


def test_runner_without_workspace_api(native_manager):
    obj, ctor, _ = native_manager(shared=False)
    obj._init_resident_ep_decode()
    assert ctor.call_count == 2
    assert all("workspace" not in call.kwargs for call in ctor.call_args_list)


@pytest.mark.parametrize("shared", [True, False])
def test_missing_extension_propagates(native_manager, shared):
    obj, ctor, workspace = native_manager(shared=shared)
    (workspace if shared else ctor).side_effect = ImportError("_C_mxfp4_decode_sm100")
    with pytest.raises(ImportError, match="_C_mxfp4_decode_sm100"):
        obj._init_resident_ep_decode()
    assert not obj._resident_ep_shards


def test_refill_refuses_backend_change(native_manager):
    obj, _, _ = native_manager()
    obj._init_resident_ep_decode()
    obj._release_resident_ep_decode()
    obj.decode_impl = "flashinfer_trtllm"
    with pytest.raises(RuntimeError, match="recorded shard.*flashinfer_trtllm"):
        obj._init_resident_ep_decode()


def test_workspace_key_tracks_geometry_and_capacity(modules, native_manager):
    _, adapter = modules
    obj, ctor, create = native_manager()
    obj._init_resident_ep_decode()
    srcs = sources(count=8)
    for device, capacity in [(torch.device("cpu"), 512), ("cpu", 128)]:
        arena = Mock(is_mapped=True)
        arena.carve.side_effect = lambda shape, dtype: torch.empty(shape, dtype=dtype)
        adapter.build_layer_shard_flashinfer_shuffled(
            srcs, device, num_experts=16, expert_start=0, top_k=16, arena=arena,
            decode_impl="bg_sm100", max_decode_tokens=capacity,
        )
    assert create.call_count == 2
    workspaces = [call.kwargs["workspace"] for call in ctor.call_args_list]
    assert workspaces[0] is workspaces[1] is workspaces[2]
    assert workspaces[3] is not workspaces[0]


@pytest.fixture
def shard(native_manager):
    obj, _, _ = native_manager()
    obj._init_resident_ep_decode()
    return obj._resident_ep_shards[0]


def test_skip_flashinfer_preparation(shard, monkeypatch):
    tune = Mock(side_effect=AssertionError("called FlashInfer autotuner"))
    monkeypatch.setitem(sys.modules, "flashinfer.autotuner", SimpleNamespace(autotune=tune))
    latent = torch.empty(64, shard.K_latent)
    assert shard.get_or_prepare_da_routing_context(latent, None, None, None) is None
    flash.autotune_fused_shard(shard, latent, None, None)
    tune.assert_not_called()
    shard._bg_sm100_runner.assert_not_called()


@pytest.mark.parametrize("tokens,provided", [(1, False), (64, True)])
@pytest.mark.parametrize("scale_dtype", [torch.uint8, torch.float8_e4m3fn])
def test_prequantized_abi(shard, tokens, provided, scale_dtype, monkeypatch):
    q = torch.empty(tokens, shard.K_latent, dtype=torch.float8_e4m3fn)
    sf = torch.full((tokens, shard.K_latent // 32), 127, dtype=torch.uint8).view(scale_dtype)
    ids = torch.full((tokens, 16), -1, dtype=torch.int32)
    weights = torch.zeros(tokens, 16)
    out = torch.empty_like(q, dtype=torch.bfloat16) if provided else None
    if provided:
        monkeypatch.setattr(torch, "empty", Mock(side_effect=AssertionError("allocated output")))
    result = shard.run_fused_prequantized(q, sf, ids, weights, out=out)
    actual_q, actual_sf, actual_ids, actual_weights, actual_out = shard._bg_sm100_runner.call_args.args
    assert actual_q is q and actual_ids is ids and actual_weights is weights
    assert actual_sf.dtype == torch.uint8 and actual_sf.data_ptr() == sf.data_ptr()
    assert actual_out is result and result.shape == q.shape and result.dtype == torch.bfloat16
    if provided:
        assert result is out


def test_over_capacity(shard):
    q = torch.empty(513, shard.K_latent, dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="512.*513"):
        shard.run_fused_prequantized(q, None, None, None)
    with pytest.raises(ValueError, match="512.*513"):
        shard.run_fused(q.to(torch.bfloat16), None, None)
    shard._bg_sm100_runner.assert_not_called()


def test_bf16_quantization(shard, monkeypatch):
    x = torch.empty(3, shard.K_latent, dtype=torch.bfloat16)
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    sf = torch.empty(3 * shard.K_latent // 32, dtype=torch.uint8)
    quantize = Mock(return_value=(q, sf))
    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(mxfp8_quantize=quantize))
    ids, weights = torch.zeros(3, 16, dtype=torch.int32), torch.ones(3, 16)
    out = torch.empty_like(x)
    assert shard.run_fused(x, ids, weights, out=out) is out
    quantize.assert_called_once_with(x, is_sf_swizzled_layout=False)
    actual_q, scales, actual_ids, actual_weights, actual_out = shard._bg_sm100_runner.call_args.args
    assert actual_q is q and scales.data_ptr() == sf.data_ptr()
    assert scales.shape == (3, shard.K_latent // 32)
    assert actual_ids is ids and actual_weights is weights and actual_out is out


@pytest.mark.parametrize("with_ipc", [False, True])
@pytest.mark.parametrize("reserve_sms", [None, 0, 4, 8])
@pytest.mark.parametrize("trigger_after_push", [False, True])
def test_runner_split_methods_forward_exact_operands(with_ipc, reserve_sms, trigger_after_push):
    runner = object.__new__(backends.BatchGenSm100Mxfp4RoutedRunner)
    runner._plan = Mock()
    q, sf, ids, scores, out = (object() for _ in range(5))
    ipc, norm = (SimpleNamespace(native=object()), object()) if with_ipc else (None, None)
    kwargs = {} if reserve_sms is None else {"reserve_sms": reserve_sms}
    runner.run_routed_gemm(q, sf, ids, scores, **kwargs)
    assert runner.finalize_routed(
        ids, scores, out, ipc=ipc, norm=norm, eps=1e-5,
        trigger_after_push=trigger_after_push,
    ) is out
    runner._plan.run_routed_gemm.assert_called_once_with(q, sf, ids, scores, reserve_sms or 0)
    runner._plan.finalize_routed.assert_called_once_with(
        ids, scores, out, ipc.native if ipc else None, norm, 1e-5, trigger_after_push,
    )
    assert runner.run_routed(
        q, sf, ids, scores, out, ipc=ipc, norm=norm, eps=1e-5,
        trigger_after_push=trigger_after_push,
    ) is out
    runner._plan.run_routed.assert_called_once_with(
        q, sf, ids, scores, out, ipc.native if ipc else None, norm, 1e-5, trigger_after_push,
    )


def test_runner_fused_gate_forwards_exact_operands():
    runner = object.__new__(backends.BatchGenSm100Mxfp4RoutedRunner)
    runner._plan = Mock()
    logits, bias, valid, ids, weights = (object() for _ in range(5))
    runner.gate_and_route_native(logits, bias, 1.5, valid, ids, weights)
    runner._plan.gate_and_route.assert_called_once_with(logits, bias, 1.5, valid, ids, weights)


def test_native_gemm_budget_validation_contract():
    from tests.moe.test_mxfp4_fused_nvlink import _cpp_body, _native_sources

    _, launcher = _native_sources()
    run = _cpp_body(launcher, "void run_routed_gemm(")
    assert "reserve_sms >= 0 && reserve_sms < sms_" in run
    assert run.index("TORCH_CHECK(reserve_sms") < run.index("ws_->route_owner = nullptr")
    for tile, words in ((16, 2), (32, 2), (32, 4), (32, 8), (32, 16)):
        assert f"launch_gemm<{tile}, {words}>(p, xmap, reserve_sms)" in run
    assert "cfg.gridDim = sms_ - reserve_sms" in _cpp_body(launcher, "void launch_gemm(")
    assert 'pybind11::arg("reserve_sms") = 0' in launcher
    assert "num_experts_ <= 1024" in _cpp_body(launcher, "void gate_and_route(")


def test_attn_res_single_cta_prefetch_numerics_and_residency():
    from tests.moe.test_mxfp4_fused_nvlink import _cpp_body, _native_sources

    root = Path(__file__).resolve().parents[2] / "batchgen_kernels/src"
    source = (root / "moe/mxfp4_decode/nvlink_attn_res.cuh").read_text()
    single = _cpp_body(source, "void nvls_attn_res_rmsnorm_1cta(")
    assert "__launch_bounds__(896, 1)" in source
    wait = single.index("cudaGridDependencySynchronize()")
    assert single.index("__ldg(cw4)") < single.index("attn_load_bank(") < wait
    assert single.index("s_ssq[warp][r] = ss") < wait
    assert single.index("s_dot[warp][r] = dot") < wait
    order = [single.index(item) for item in (
        "cudaGridDependencySynchronize()", "load_phase(ctr)",
        "pdl_acquire_ptr(args.input)", "multicast_store(",
        "cudaTriggerProgrammaticLaunchCompletion()", "sum_peers<true>",
        "attn_add(", "store_bf16_vector(args.prefix_out",
        "s_ssq[warp][NB] = ss", "__syncthreads()", "float score",
        "attn_mix(cur", "attn_mix(bank_val", "mixed = attn_unpack(attn_pack(mixed))",
        "float norm_ss", "store_bf16_vector(args.out", "finish_phase(ctr, phase)",
    )]
    assert order == sorted(order)
    assert single.count("cudaTriggerProgrammaticLaunchCompletion()") == 1
    assert "const bool valid_row = row < args.tokens" in single
    assert "return;" not in single
    assert "publish_fin_partial" not in single and "wait_fin_partial" not in single
    assert single.count("for (int c = 0; c < 4; ++c)") == 2
    assert single.count("for (int w = 0; w < 7; ++w)") == 2
    assert "cs += s_ssq[c * 7 + w][lane]" in single
    assert "cd += s_dot[c * 7 + w][lane]" in single
    assert "sum += s_norm_ss[c * 7 + w]" in single
    _, launcher = _native_sources()
    launch = _cpp_body(launcher, "void attn_res(")
    assert "size_t(b) * h * sizeof(__nv_bfloat16) > kArOneShotBytes" in launch
    assert "!gather && !two_shot && h == 7168 && b <= 16" in launch
    assert "single_cta ? b : launch.grid" in launch
    assert "single_cta ? 896 : launch.threads" in launch
    assert "attn_res_kernel(nb, false, false, 1, true)" in launcher
    assert "896, 0, std::min(capacity_, 16)" in launcher
    resident = _cpp_body(launcher, "auto require_resident =")
    assert "attrs.localSizeBytes == 0" in resident and "grid <= sms * blocks" in resident


def test_early_pdl_releases_each_attn_res_cta_and_scheduler_once():
    from tests.moe.test_mxfp4_fused_nvlink import _cpp_body

    root = Path(__file__).resolve().parents[2] / "batchgen_kernels/src/moe/mxfp4_decode"
    body = _cpp_body((root / "nvlink_attn_res.cuh").read_text(), "void nvls_attn_res_rmsnorm(")
    two_shot = _cpp_body(body, "if constexpr (TwoShot)")
    trigger = "cudaTriggerProgrammaticLaunchCompletion()"
    assert (two_shot.index("mc_barrier_rel_acq(ws, ws.semaphores().ar_done")
            < two_shot.index("wait_fin_partial(&ws.control().attn_ar_ready")
            < two_shot.index("__syncthreads()") < two_shot.index(trigger))
    assert two_shot.index(trigger) < two_shot.index("pdl_triggered = true")
    early = _cpp_body(body[body.rindex("if constexpr (!TwoShot)"):], "if constexpr (!TwoShot)")
    assert "if (!pdl_triggered)" in early and "pdl_triggered = true" in early
    assert body.index("multicast_store(mc + i") < body.index(early) < body.index("uint4 cur[Vectors]")
    assert "if (!pdl_triggered) cudaTriggerProgrammaticLaunchCompletion();" in body
    assert body.rindex(trigger) < body.index("finish_phase(ctr, phase)")
    source = (root / "persistent.cuh").read_text()
    moe = _cpp_body(source, "void moe_kernel(")
    scheduler = _cpp_body(moe, "else if (warp == 2)")
    assert (scheduler.index("schedule<N, kWords, kHidden, kInter>(pipe, p)")
            < scheduler.index("__syncwarp()") < scheduler.index(trigger))
    assert moe.count(trigger) == 1
    assert "static_assert(kThreads >= 3 * 32" in moe
    assert moe.index(trigger) < moe.index("tcgen05.dealloc")


def test_finalize_and_front_extended_launch_contracts():
    from tests.moe.test_mxfp4_fused_nvlink import _cpp_body, _native_sources

    source, launcher = _native_sources()
    body = _cpp_body(source, "void moe_finalize_ar_rmsnorm_nvls_1shot(")
    assert (body.index("multicast_store(mc + i")
            < body.index("if constexpr (kTriggerAfterPush)") < body.index("sum_peers<true>"))
    assert body.index("store_normalized(") < body.index("if constexpr (!kTriggerAfterPush)")
    cluster = _cpp_body(source, "void moe_finalize_ar_rmsnorm_nvls_1shot_cluster(")
    assert cluster.index("row_sum.init()") < cluster.index("cudaGridDependencySynchronize()") < cluster.index("load_phase(ctr)")
    occupancy = _cpp_body(launcher, "if (hidden == 3584)")
    for variants in ("for (int top_k : {16, 0})", "for (bool early : {false, true})",
                     "for (bool use_mc : {false, true})"):
        assert occupancy.count(variants) == 2
    assert "cudaOccupancyMaxActiveClusters(&clusters, kernel, &cfg)" in occupancy
    assert "max_active_clusters = std::min(max_active_clusters, clusters)" in occupancy
    assert "cluster_finalize_max_ = std::min({capacity_, kClusterMaxRows, max_active_clusters})" in occupancy
    assert "64, 0, cluster_finalize_max_ * 7" in occupancy
    assert "tokens <= std::min({capacity_, kFinOneShot, cluster_finalize_max_})" in _cpp_body(launcher, "bool cluster_finalize(")
    assert "launch.threads, trigger_after_push" in _cpp_body(launcher, "void finalize(Params")
    assert "const bool early_pdl = b > 0;" in _cpp_body(launcher, "void allgather_add(")
    assert launcher.count("threads == kAgThreads ? std::min(capacity_, 8) : capacity_") == 2
    assert launcher.count("for (int threads : {kAgThreads, kAgWideThreads})") == 2
    assert "std::min(std::max(capacity_ * 4, 8), grid_cap_)" in launcher
    assert "std::min(std::max(b * 4, 8), grid_cap_)" in _cpp_body(launcher, "void front(")
    front = _cpp_body(source, "void front_mxfp8_quant_allgather_nvls(")
    assert "row = blockIdx.x; row < tokens; row += gridDim.x" in front
    assert "blockIdx.x * (kThreads / 32) + warp" in front
    assert "gridDim.x * (kFixedVecs ? kThreads / 32 : kThreads)" in front
    for tokens in (1, 2, 4, 8, 16, 24, 32, 64, 96, 128, 256, 360, 512):
        for grid_cap in (8, 16, 64, 132):
            grid = min(max(tokens * 4, 8), grid_cap)
            assert sorted(row for cta in range(grid) for row in range(cta, tokens, grid)) == list(range(tokens))
            packets = tokens * 8
            owners = [p for warp in range(grid * 14) for p in range(warp, packets, grid * 14)]
            assert sorted(owners) == list(range(packets))


def test_tile16_dispatch_and_workspace_capacity_execute_on_cpu(tmp_path):
    from tests.moe.test_mxfp4_fused_nvlink import _cpp_body, _native_sources

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required for dispatch and storage contracts")
    _, source = _native_sources()
    route = _cpp_body(source, "void dispatch_route(")
    configure = _cpp_body(source, "void configure(")
    assert "cudaFuncGetAttributes(&attrs, kernel)" in configure
    assert '"routed GEMM requires a build with zero local-memory usage"' in configure
    for tile, words in ((16, 2), (32, 2), (32, 4), (32, 8), (32, 16)):
        assert f"configure<{tile}, {words}>" in source
        assert f"launch_gate_route<{tile}, {words}>" in _cpp_body(source, "void gate_and_route(")
        assert f"launch_gemm<{tile}, {words}>" in _cpp_body(source, "void run_routed_gemm(")
    assert "(N == 8) ? act8_ : ((N == 16) ? act16_ : act32_)" in _cpp_body(source, "void launch_gemm(")
    for entry in ("void dispatch_route(", "void gate_and_route(", "void run_routed_gemm("):
        assert "use_tile16(tokens, p.local)" in _cpp_body(source, entry)
    assert "if (max_tokens > 32)" in _cpp_body(source, "struct Workspace")
    selector8 = _cpp_body(source, "bool use_tile8(")
    selector16 = _cpp_body(source, "bool use_tile16(")
    group_bound = _cpp_body(source, "auto group_bound =")
    tile16_max = re.search(r"int tile16_max = [^;]+;", source).group()
    sizes = [re.search(rf"int64_t {name} = [^;]+;", source).group() for name in ("v8", "v16", "v32")]
    cpp = tmp_path / "dispatch.cpp"
    cpp.write_text(
        "#include <algorithm>\n#include <cassert>\n#include <cstdint>\n"
        "constexpr int kRouteWarpScanThreads = 128, kRouteMidThreads = 512, kRouteThreads = 1024;\n"
        "int tile, words; struct Params {int local;};\n"
        "template<int N, int W, int T = 1024> void launch_route(Params) {tile=N; words=W;}\n"
        "bool use_tile8(int tokens, int local) {" + selector8 + "}\n"
        "bool use_tile16(int tokens, int local) {" + selector16 + "}\n"
        "void dispatch_route(Params p, int tokens) {" + route + "}\n"
        "int main() { for (int num_experts : {1, 16, 112, 511, 512, 896, 1024}) {\n"
        "auto group_bound = [e = int64_t(num_experts)](int64_t r, int n) {" + group_bound + "};\n"
        "for (int max_tokens = 1; max_tokens <= 512; ++max_tokens) {\n"
        "const int top_k = 16; int64_t routes = int64_t(max_tokens) * top_k;\n"
        "int tile8_max = std::min(max_tokens, num_experts > 128 ? 64 : 16);\n"
        + tile16_max + "\n" + "\n".join(sizes) + "\n"
        "for (int tokens = 1; tokens <= max_tokens; ++tokens) {\n"
        "dispatch_route({num_experts}, tokens);\n"
        "int expected_tile = use_tile8(tokens, num_experts) ? 8 : (use_tile16(tokens, num_experts) ? 16 : 32);\n"
        "assert(tile == expected_tile);\n"
        "assert(words * 32 >= tokens);\n"
        "assert(group_bound(int64_t(tokens)*top_k, tile) <= std::max({v8, v16, v32}));\n"
        "assert((tile == 8 ? tokens <= tile8_max : tile == 16 ? tokens <= tile16_max : v32 > 0));\n"
        "}}}}\n"
    )
    executable = tmp_path / "dispatch"
    subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", str(cpp), "-o", str(executable)],
                   check=True, capture_output=True, text=True, timeout=60)
    subprocess.run([str(executable)], check=True, capture_output=True, text=True, timeout=30)


@pytest.mark.parametrize("tokens", [0, 513])
def test_fused_gate_rejects_invalid_bucket(shard, tokens):
    logits = torch.empty(tokens, 384, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="1..512 tokens"):
        shard.gate_and_route_native(logits, None, 1.0, None, None, None)
    shard._bg_sm100_runner.gate_and_route_native.assert_not_called()


def test_fused_gate_rejects_non_native_bucket(shard, monkeypatch):
    monkeypatch.setattr(shard, "uses_bg_sm100_for_tokens", lambda tokens: tokens <= 64)
    with pytest.raises(ValueError, match="small decode bucket"):
        shard.gate_and_route_native(torch.empty(96, 384), None, 1.0, None, None, None)
    shard._bg_sm100_runner.gate_and_route_native.assert_not_called()
