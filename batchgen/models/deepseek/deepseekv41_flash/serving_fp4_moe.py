"""Routed V4.1 experts. Prepare packed matrices once, outside graph replay.

Grouped projections apply routing weights before the second quantization.
SM90 Humming uses fused finalization, so exact lanes stay on Marlin.
"""

import inspect
import logging

import torch
import torch.nn.functional as F

from batchgen_kernels.ue8m0 import decode_ue8m0

logger = logging.getLogger(__name__)

from .serving_mxfp8 import (
    interleave_mx_scales,
    reference_act_quant_fp8_ue8m0,
    reference_block32_dot,
)

MODULE_CONTRACT = {
    "purpose": "Prepare and run grouped V4.1 E2M1 experts on Hopper or Blackwell.",
    "state_lifetime": "phase",
    "owned_mutable_state": (
        "DeepSeekV41FP4MoEBackend._gate_up",
        "DeepSeekV41FP4MoEBackend._down",
        "DeepSeekV41FP4MoEBackend._raw_prefill",
        "DeepSeekV41FP4MoEBackend._fp8_prefill",
        "DeepSeekV41FP4MoEBackend._humming",
        "DeepSeekV41FP4MoEBackend._humming_tune_max",
        "_HUMMING_TUNED_KEYS",
    ),
    "allowed_collaborators": (
        "batchgen.models.deepseek.deepseekv41_flash.csa2",
        "batchgen.models.deepseek.deepseekv41_flash.serving_mxfp8",
        "batchgen.ops.moe.marlin_grouped_moe",
        "batchgen_kernels.triton.dsv41_marlin",
        "batchgen_kernels.triton.dsv41_mxfp8",
        "batchgen_kernels.ue8m0",
    ),
}


def _check_experts(w1, s1, w2, s2, w3, s3):
    if w1.ndim != 3:
        raise ValueError("expected expert weights [experts, N, K/2]")
    experts, inter, half_hidden = w1.shape
    hidden = 2 * half_hidden
    if not experts or not inter or not hidden or hidden % 32 or inter % 32:
        raise ValueError("FP4 expert dimensions must use groups of 32")
    for weight, scale, n, k in (
        (w1, s1, inter, hidden),
        (w2, s2, hidden, inter),
        (w3, s3, inter, hidden),
    ):
        if weight.dtype not in (
            torch.uint8,
            torch.int8,
            torch.float4_e2m1fn_x2,
        ):
            raise TypeError("routed experts require packed E2M1 pairs")
        if scale.dtype not in (torch.uint8, torch.float8_e8m0fnu):
            raise TypeError("routed experts require UE8M0 scale bytes")
        if (
            weight.shape != (experts, n, k // 2)
            or scale.shape != (experts, n, k // 32)
            or weight.device != w1.device
            or scale.device != w1.device
            or not weight.is_contiguous()
            or not scale.is_contiguous()
        ):
            raise ValueError(
                "expected contiguous colocated group-32 FP4 weights and scales"
            )
    return experts, hidden, inter


def _check_routing(x, indices, weights, experts, hidden):
    if (
        x.ndim != 2
        or x.size(1) != hidden
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
    ):
        raise ValueError("expected contiguous BF16 [tokens, hidden]")
    if (
        indices.ndim != 2
        or len(indices) != len(x)
        or not indices.size(1)
        or indices.dtype not in (torch.int32, torch.int64)
        or weights.shape != indices.shape
        or weights.dtype != torch.float32
        or indices.device != x.device
        or weights.device != x.device
    ):
        raise ValueError(
            "expected colocated expert IDs and FP32 weights [tokens, top_k]"
        )
    # EP8 IDs outside the local range are foreign and never enter a GEMM.
    if experts not in (48, 16) and (
        x.device.type != "cuda" or not torch.cuda.is_current_stream_capturing()
    ):
        torch._assert_async(
            ((indices >= 0) & (indices < experts)).all(), "invalid expert ID"
        )


def reference_fp4_linear(x, weight, scale):
    """CPU-only E2M1 projection with one independently scaled dot per group."""
    from .csa2 import _unpack_e2m1

    if any(t.device.type != "cpu" for t in (x, weight, scale)):
        raise ValueError("FP4 reference projection requires CPU tensors")
    a, sa = reference_act_quant_fp8_ue8m0(x)
    values = _unpack_e2m1(weight.view(torch.uint8))
    return reference_block32_dot(a, sa.float(), values, decode_ue8m0(scale))


def reference_eager_fp4_moe(
    x, topk_indices, topk_weights, w1, s1, w2, s2, w3, s3
):
    """CPU-only routed expert oracle. The caller adds the shared expert."""
    if x.device.type != "cpu" or w1.device.type != "cpu":
        raise ValueError("FP4 eager expert evaluation requires CPU tensors")
    experts, hidden, _ = _check_experts(w1, s1, w2, s2, w3, s3)
    _check_routing(x, topk_indices, topk_weights, experts, hidden)
    out = torch.zeros_like(x, dtype=torch.float32)
    for e in range(experts):
        tokens, lanes = torch.where(topk_indices == e)
        if not len(tokens):
            continue
        rows = x[tokens]
        gate = reference_fp4_linear(rows, w1[e], s1[e]).float().clamp_max(10.0)
        up = reference_fp4_linear(rows, w3[e], s3[e]).float().clamp(-10.0, 10.0)
        act = F.silu(gate) * up * topk_weights[tokens, lanes, None]
        down = reference_fp4_linear(act.bfloat16(), w2[e], s2[e])
        out.index_add_(0, tokens, down.float())
    return out.bfloat16()


_HUMMING_TUNED_KEYS = set()


def _sm90_deepgemm_grouped_fp8():
    try:
        import deep_gemm
    except (ImportError, OSError, RuntimeError) as exc:
        logger.warning(
            "DeepGEMM grouped FP8 MoE unavailable on SM90 (%s); falling back to Marlin prefill MoE.",
            exc,
        )
        return None
    op = getattr(deep_gemm, "m_grouped_fp8_gemm_nt_contiguous", None)
    return op if callable(op) else None


@torch.no_grad()
def prewarm_sm90_prefill_deepgemm(device):
    """Warm both N/K pairs. Builds specializing group count may still JIT at G=384."""
    if torch.cuda.get_device_capability(device)[0] != 9:
        return
    gemm = _sm90_deepgemm_grouped_fp8()
    if gemm is None:
        return
    from batchgen_kernels.triton.dsv41_mxfp8 import (
        dsv41_moe_gather_quant_fp8_1x128,
        dsv41_moe_swiglu_clamp_quant_fp8_1x128,
        dsv41_mxfp4_to_fp8_128x128,
    )

    def projection(a, n, k):
        w = torch.zeros((1, n, k // 2), device=device, dtype=torch.uint8)
        s = w.new_full((1, n, k // 32), 127)
        b = dsv41_mxfp4_to_fp8_128x128(w, s)
        y = w.new_empty((128, n), dtype=torch.bfloat16)
        gemm(a, b, y, indices, recipe=(1, 128, 128))
        return y

    with torch.cuda.device(device):
        indices = torch.zeros(128, device=device, dtype=torch.int32)
        indices[120:] = -1
        rows = torch.arange(120, device=device)
        x = torch.zeros((20, 5120), device=device, dtype=torch.bfloat16)
        routes = torch.ones(128, device=device, dtype=torch.float32)
        a = dsv41_moe_gather_quant_fp8_1x128(x, rows, routes[:120], 128, 5120, 6)
        pair = projection(a, 4608, 5120)
        act = dsv41_moe_swiglu_clamp_quant_fp8_1x128(pair, indices, grouped_weights=routes)
        projection(act, 5120, 2304)


def _sm90_humming_ops():
    try:
        from flashinfer.fused_moe import ActivationType, cutlass_fused_moe
        from flashinfer.fused_moe import (
            preprocess_moe_weights_for_sm90_mixed_gemm_humming as preprocess,
        )

        params = inspect.signature(cutlass_fused_moe).parameters
    except (ImportError, OSError, TypeError, ValueError) as exc:
        logger.warning(
            "SM90 Humming MoE backend unavailable; falling back to Marlin v2: %s",
            exc,
        )
        return None
    if (
        "use_wfp4afp8_humming" not in params
        or not callable(preprocess)
        or not hasattr(ActivationType, "Swiglu")
    ):
        return None
    return cutlass_fused_moe, preprocess, ActivationType


def _sm120_ops():
    try:
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_mxfp8_mxfp4_fc1_act_q1 import (
            cute_dsl_sm12x_fc1_act_q1_mxfp8_mxfp4,
            out_sf_shape,
        )
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_mxfp8_mxfp4_fc2_finalize import (
            cute_dsl_sm12x_fc2_finalize_mxfp8_mxfp4,
        )
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_mxfp8_q0_route_triton import (
            make_mxfp8_q0_route_workspace,
            mxfp8_q0_route_triton,
        )
        from flashinfer.tllm_enums import ActivationType
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "SM120 requires FlashInfer SM12x CuTe-DSL MXFP8xMXFP4 MoE kernels"
        ) from exc
    return (
        make_mxfp8_q0_route_workspace,
        mxfp8_q0_route_triton,
        out_sf_shape,
        cute_dsl_sm12x_fc1_act_q1_mxfp8_mxfp4,
        cute_dsl_sm12x_fc2_finalize_mxfp8_mxfp4,
        ActivationType.Swiglu,
    )


def _pack_sm120_projection(weight, scale, *, swap_halves, owned):
    """Pack [gate, up] -> [up, gate] and transpose scales to [E, K//128, 4*N]."""
    experts, n, groups = scale.shape
    if groups % 4:
        raise ValueError("SM120 MXFP4 scales require K divisible by 128")
    if swap_halves:
        half = n // 2
        if owned:
            gate = weight[:, :half].clone()
            weight[:, :half].copy_(weight[:, half:])
            weight[:, half:].copy_(gate)
            gate_s = scale[:, :half].clone()
            scale[:, :half].copy_(scale[:, half:])
            scale[:, half:].copy_(gate_s)
        else:
            weight = torch.cat((weight[:, half:], weight[:, :half]), dim=1).contiguous()
            scale = torch.cat((scale[:, half:], scale[:, :half]), dim=1).contiguous()
    transposed = (
        scale.view(experts, n, groups // 4, 4)
        .permute(0, 2, 1, 3)
        .contiguous()
    )
    if owned:
        scale.copy_(transposed.view_as(scale))
        scale_view = scale.view(experts, groups // 4, 4 * n)
    else:
        scale_view = transposed.view(experts, groups // 4, 4 * n)
    return weight, scale_view, scale


def _run_sm120_once(ops, x, ids, weights, gate_up, down, experts, *, out=None):
    make_ws, route_q0, out_sf_shape, fc1, fc2, swiglu = ops
    sm120_ids = torch.where(weights != 0, ids, -1).to(torch.int32).contiguous()
    route_w = weights.contiguous()
    workspace = make_ws(x, sm120_ids, experts)
    offsets, token_map, pair_scales, a_q, a_scale = route_q0(
        x, sm120_ids, route_w, experts, workspace=workspace, enable_pdl=False
    )
    total_pairs = x.shape[0] * sm120_ids.shape[1]
    inter = gate_up[0].shape[1] // 2
    # Zero q1 so unrouted tail rows past offsets[-1] cannot hold FP8 NaN bytes
    # (0x7F/0xFF) that SM12x fc2_finalize leaks into the last live expert row.
    q1 = torch.zeros((total_pairs, inter), dtype=torch.float8_e4m3fn, device=x.device)
    sf1 = torch.zeros(
        out_sf_shape(total_pairs, inter, experts), dtype=torch.int32, device=x.device
    )
    output = torch.zeros_like(x) if out is None else out.zero_()
    fc1(
        a_q, a_scale, gate_up[0], gate_up[1], offsets,
        tune=False, enable_pdl=False,
        activation=swiglu, swiglu_limit=10.0,
        out_q=q1, out_sf=sf1,
    )
    fc2(
        q1, sf1, down[0], down[1], offsets, token_map, pair_scales,
        x.shape[0], tune=False, enable_pdl=False, out=output,
    )
    return output


def _reduce_prefill(down, rows, shared, out):
    from batchgen_kernels.triton.dsv41_mxfp8 import dsv41_moe_reduce

    # The decode shared= epilogue rounds routed rows to BF16 before addition.
    # Include the shared expert last in the FP32 sum for DP prefill instead.
    end = len(down)
    tail = torch.arange(end - len(shared), end, device=rows.device, dtype=rows.dtype)
    down[-len(shared):].copy_(shared)
    rows = torch.cat((rows, tail[:, None]), dim=1)
    return dsv41_moe_reduce(down, rows, tail[-1] + 1, out=out)


def _fp4_backend(major):
    if major == 9:
        try:
            from batchgen.ops.moe.marlin_grouped_moe import (
                _require_mxfp4_kernels,
                marlin_grouped_m16_mxfp4_v2,
            )
            _require_mxfp4_kernels(2)
        except (ImportError, OSError, RuntimeError) as exc:
            raise RuntimeError("SM90 requires Marlin MXFP4 v2") from exc
        return marlin_grouped_m16_mxfp4_v2
    if major == 12:
        return _sm120_ops()
    if major == 10:
        try:
            from flashinfer.gemm import group_gemm_mxfp8_mxfp4_nt_groupwise
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                "Blackwell requires native FlashInfer MXFP4 grouped GEMM"
            ) from exc
        if not callable(group_gemm_mxfp8_mxfp4_nt_groupwise):
            raise RuntimeError(
                "Blackwell requires native FlashInfer MXFP4 grouped GEMM"
            )
        return group_gemm_mxfp8_mxfp4_nt_groupwise
    raise RuntimeError(f"unsupported CUDA major {major} for V4.1 FP4 experts")


def _route_layout(ids, experts, native_mx, *, live=None):
    """Map each original top-k slot to a grouped row without reading GPU counts."""
    # Marlin v1 uses signed int indexing into the BF16 output (int4 units).
    if not native_mx and ids.numel() * (5120 // 8) >= 2**31:
        raise ValueError("too many routed rows for the Marlin launch grid")
    flat = ids.flatten()
    if live is not None:
        # A sentinel after the last expert keeps non-local routes
        # out of the grouped GEMMs. Their row indices start at ptr[-1],
        # so quantization and reduction can skip them on the device.
        flat = flat.masked_fill(~live.flatten(), experts)
    # Make the tie order explicit for comparison with fused Marlin ranks.
    sorted_ids, order = flat.sort(stable=not native_mx and experts <= 64 and ids.numel() <= 1024)
    edges = torch.arange(experts + 1, device=ids.device, dtype=ids.dtype)
    starts = torch.searchsorted(sorted_ids, edges)
    rank = torch.empty_like(order)
    rank.scatter_(0, order, torch.arange(len(order), device=ids.device))
    if not native_mx:
        return starts.int(), rank, None, len(order), 0

    # FlashInfer requires 4-row activation alignment. Each nonempty expert
    # adds at most three rows. The result is itself a multiple of four.
    lengths = (starts.diff() + 3) // 4 * 4
    ptr = F.pad(lengths.cumsum(0), (1, 0))
    bound = len(order) + 3 * min(experts, len(order))
    capacity = (bound + (3 if live is not None else 0)) // 4 * 4
    # CUTLASS uses separate 128-row-aligned scale regions, including a
    # possible gap for an empty expert. Use the same prefix formula for
    # the end of the allocation, with the static upper bound on ptr[-1].
    sf_ptr = (ptr + edges * 127) // 128 * 128
    sf_capacity = (capacity + 127 * experts + (127 if live is not None else 0)) // 128 * 128
    local = rank - starts[flat]
    return (
        ptr.int(),
        local + ptr[flat],
        local + sf_ptr[flat],
        capacity,
        sf_capacity,
    )


def _sm90_launch_policy(tokens, experts):
    """Return variant, gate/up splits and down splits for grouped Marlin."""
    # The sparse EP8 workload has far fewer live experts than full DP.
    if experts in (384, 128):
        return (2 if tokens <= 4 else 0), 1, 1
    # DSpark selects three experts per token, half the backbone fan-out.
    routes = tokens * (3 if experts == 16 else 6)
    if routes <= 24:
        return 4, 4, 1
    if routes <= 192:
        return 4, 2, 1
    return 0, 1, 1


def _expert_ptrs(tensor):
    offset = torch.arange(len(tensor), dtype=torch.int64, device=tensor.device)
    return (
        offset * (tensor.stride(0) * tensor.element_size()) + tensor.data_ptr()
    )


class DeepSeekV41FP4MoEBackend:
    """One packed backbone or DSpark routed layer, bound to its CUDA device.

    W1 (gate) and W3 (up) have shape [E, 2304, 5120/2], W2 (down) has
    [E, 5120, 2304/2]. Each scale tensor uses one byte per 32 K elements.
    """

    supports_premasked = True
    supports_out = True
    supports_shared_out = True
    supports_shared_ready = True
    _raw_prefill = None
    _fp8_prefill = None
    _humming = None
    _humming_tune_max = 128

    def __init__(self, w1, s1, w2, s2, w3, s3):
        experts, hidden, inter = _check_experts(w1, s1, w2, s2, w3, s3)
        if not w1.is_cuda:
            raise RuntimeError("V4.1 FP4 serving requires CUDA")
        if (hidden, inter) != (5120, 2304) or experts not in (384, 128, 48, 16):
            raise ValueError(
                "expected V4.1 backbone or DSpark expert dimensions"
            )
        self._bind(
            torch.cat((w1.view(torch.uint8), w3.view(torch.uint8)), dim=1),
            torch.cat((s1.view(torch.uint8), s3.view(torch.uint8)), dim=1),
            w2.view(torch.uint8),
            s2.view(torch.uint8),
        )

    @classmethod
    def from_packed(
        cls,
        gate_up,
        gate_scale,
        down,
        down_scale,
        *,
        prepare_humming=True,
    ):
        """Bind copy-engine destinations and optionally prepare Humming layout."""
        backend = cls.__new__(cls)
        backend._bind(
            gate_up,
            gate_scale,
            down,
            down_scale,
            owned=True,
            prepare_humming=prepare_humming,
        )
        return backend

    @property
    def native_mx(self):
        return self._native_mx

    def _bind(
        self,
        gate_up,
        gate_scale,
        down,
        down_scale,
        *,
        owned=False,
        prepare_humming=True,
    ):
        if not gate_up.is_cuda:
            raise RuntimeError("V4.1 FP4 serving requires CUDA")
        self.experts = len(gate_up)
        self.device = gate_up.device
        if self.experts not in (384, 128, 48, 16):
            raise ValueError("expected DP or EP8 routed experts")
        for tensor, shape in (
            (gate_up, (self.experts, 4608, 2560)),
            (gate_scale, (self.experts, 4608, 160)),
            (down, (self.experts, 5120, 1152)),
            (down_scale, (self.experts, 5120, 72)),
        ):
            if (
                tensor.shape != shape
                or tensor.dtype != torch.uint8
                or tensor.device != self.device
                or not tensor.is_contiguous()
            ):
                raise ValueError("invalid packed FP4 projection or UE8M0 scale")
        self.top_k = 6 if self.experts in (384, 48) else 3
        with torch.cuda.device(self.device):
            major = torch.cuda.get_device_capability(self.device)[0]
            self._gemm = _fp4_backend(major)
            self._native_mx = major >= 10
            self._sm120 = major == 12
            self._humming_ops = (
                _sm90_humming_ops() if major == 9 and prepare_humming else None
            )
            self._humming = None
            self._humming_tune_max = 128
            self._raw_prefill = self._fp8_prefill = None
            if (major == 9 and owned and not prepare_humming and self.experts == 384
                    and _sm90_deepgemm_grouped_fp8() is not None):
                self._raw_prefill = gate_up, gate_scale, down, down_scale
                self._gate_up = self._down = None
                return
            if self._humming_ops is not None:
                # Owned Marlin packing overwrites both checkpoint projections.
                self._prepare_sm90_humming(gate_up, gate_scale, down, down_scale)
            self._gate_up = self._prepare(
                gate_up, gate_scale, owned, swap_halves=self._sm120
            )
            self._down = self._prepare(
                down, down_scale, owned, swap_halves=False
            )

    def release_prefill_cache(self):
        """Release transient FP8 prefill weights after a streamed layer finishes."""
        self._fp8_prefill = None

    def restore_layout(self):
        """Repack fresh DMA bytes without replacing graph-captured pointers."""
        if self._raw_prefill is not None:
            self._fp8_prefill = self._gate_up = self._down = None
            return
        with torch.cuda.device(self.device):
            if self._sm120:
                _pack_sm120_projection(
                    self._gate_up[0], self._gate_up[2], swap_halves=True, owned=True
                )
                _pack_sm120_projection(
                    self._down[0], self._down[2], swap_halves=False, owned=True
                )
                return
            # Humming owns separate allocations that survive arena unmapping.
            for matrix in (self._gate_up, self._down):
                self._pack_projection(*matrix[:2], owned=True)

    def _prepare_sm90_humming(self, gate_up, gate_scale, down, down_scale):
        _, preprocess, _ = self._humming_ops

        def up_first(tensor):
            half = tensor.shape[1] // 2
            return torch.cat((tensor[:, half:], tensor[:, :half]), dim=1).contiguous()

        def preprocess_chunked(weight, scale, *, swap_halves=False):
            n = weight.shape[0]
            if n <= 16:
                w = up_first(weight) if swap_halves else weight.contiguous()
                s = up_first(scale) if swap_halves else scale.contiguous()
                return preprocess(w, s)
            ws, ss, rs = [], [], []
            for start in range(0, n, 16):
                end = min(start + 16, n)
                w = up_first(weight[start:end]) if swap_halves else weight[start:end].contiguous()
                s = up_first(scale[start:end]) if swap_halves else scale[start:end].contiguous()
                wc, sc, rc = preprocess(w, s)
                ws.append(wc)
                ss.append(sc)
                rs.append(rc)
            return (
                torch.cat(ws, dim=0).contiguous(),
                torch.cat(ss, dim=0).contiguous(),
                torch.cat(rs, dim=0).contiguous(),
            )

        w13, s13, r13 = preprocess_chunked(gate_up, gate_scale, swap_halves=True)
        w2, s2, r2 = preprocess_chunked(down, down_scale, swap_halves=False)
        prepared = (
            w13, s13.view(torch.int32), (r13 * 64.0).contiguous(),
            torch.ones((), dtype=torch.float32, device=self.device),
            w2, s2.view(torch.int32), (r2 * 64.0).contiguous(),
            torch.full((self.experts,), 10.0, dtype=torch.float32, device=self.device),
        )
        self._humming = prepared

    def _run_humming(
        self, x, ids, weights, *, out=None, premasked=False, premasked_humming=False,
        shared=None, shared_ready=None,
    ):
        fused_moe, _, activation = self._humming_ops
        w13, s13, r13, act_scale, w2, s2, r2, limit = self._humming
        ep_size = 8 if self.experts in (48, 16) else 1
        if not (premasked_humming and ids.dtype == torch.int32 and ids.is_contiguous()):
            if ep_size == 8:
                # Rank zero skips the first expert of rank one.
                valid = weights != 0
                if not premasked:
                    valid = valid & (ids >= 0) & (ids < self.experts)
                ids = torch.where(valid, ids, self.experts)
            ids = ids.to(torch.int32).contiguous()
        if out is None:
            out = torch.empty_like(x)
        fused_moe(
            input=x,
            token_selected_experts=ids,
            token_final_scales=weights.contiguous(),
            fc1_expert_weights=w13,
            fc2_expert_weights=w2,
            output_dtype=torch.bfloat16,
            quant_scales=[s13, r13, act_scale, s2, r2],
            ep_size=ep_size,
            ep_rank=0,
            swiglu_limit=limit,
            use_w4_group_scaling=True,
            activation_type=activation.Swiglu,
            tune_max_num_tokens=self._humming_tune_max,
            output=out,
            use_fused_finalize=True,
            use_wfp4afp8_humming=True,
        )
        if shared_ready is not None:
            torch.cuda.current_stream(x.device).wait_event(shared_ready)
        if shared is not None:
            out.add_(shared)
        return out

    @torch.no_grad()
    def prewarm_humming(self, max_tokens: int = 128) -> None:
        """Tune all token buckets from one maximum-size launch before readiness."""
        if self._humming is None:
            return
        self._humming_tune_max = max_tokens
        key = (self.device, self.experts, self.top_k, max_tokens)
        if key in _HUMMING_TUNED_KEYS:
            return
        from flashinfer.autotuner import autotune

        with torch.cuda.device(self.device):
            x = torch.zeros((max_tokens, 5120), dtype=torch.bfloat16, device=self.device)
            ids = torch.arange(max_tokens * self.top_k, dtype=torch.int32, device=self.device)
            ids = ids.view(max_tokens, self.top_k) % self.experts
            weights = torch.full(
                ids.shape, 1.0 / self.top_k, dtype=torch.float32, device=self.device
            )
            with autotune(True):
                self._run_humming(x, ids, weights)
        _HUMMING_TUNED_KEYS.add(key)

    def _prepare(self, weight, scale, owned, *, swap_halves=False):
        if self._sm120:
            return _pack_sm120_projection(
                weight, scale, swap_halves=swap_halves, owned=owned
            )
        weight, scale = self._pack_projection(weight, scale, owned)
        if self._native_mx:
            return weight, scale
        return weight, scale, _expert_ptrs(weight), _expert_ptrs(scale)

    def _pack_projection(self, weight, scale, owned):
        if self._native_mx:
            swizzled = interleave_mx_scales(scale).view_as(scale)
            return weight, scale.copy_(swizzled) if owned else swizzled
        from batchgen_kernels.triton.dsv41_marlin import pack_marlin

        lo, hi = torch.aminmax(scale)
        torch._assert_async((lo > 0) & (hi <= 128), "unsupported Marlin UE8M0 scale")
        packed, permuted = pack_marlin(weight, scale)
        if owned:
            weight.copy_(packed)
            scale.copy_(permuted)
        else:
            weight, scale = packed, permuted
        return weight, scale

    def _project(self, x, routes, layout, matrix, *, swiglu, counts, active, extra_rows=0):
        from batchgen_kernels.triton.dsv41_mxfp8 import (
            dsv41_moe_quantize_kernel,
        )

        ptr, rows, sf_rows, capacity, sf_capacity = layout
        weight, scales = matrix[:2]
        _, n, half_k = weight.shape
        k = 2 * half_k
        variant, gate_splits, down_splits = _sm90_launch_policy(len(routes), self.experts)
        split_k = down_splits if swiglu else gate_splits
        sa = None
        if not self._native_mx and swiglu and gate_splits > 1:
            # The split reduction already wrote FP8-rounded BF16 in grouped order.
            a = x
        else:
            dtype = torch.float8_e4m3fn if self._native_mx else torch.bfloat16
            a = (
                x.new_zeros((capacity, k), dtype=dtype)
                if self._native_mx
                else x.new_empty((capacity, k), dtype=dtype)
            )
            if self._native_mx:
                sa = x.new_zeros((sf_capacity, k // 32), dtype=torch.uint8)
            dsv41_moe_quantize_kernel[(len(rows), k // 256)](
                x, rows, sf_rows, routes, a, sa, ptr[-1], k, self.top_k, 8,
                swiglu, self._native_mx,
            )
        if self._native_mx:
            result = self._gemm(
                a, weight, sa, scales, ptr, out_dtype=torch.bfloat16
            )
            if extra_rows:
                result = F.pad(result, (0, 0, 0, extra_rows))
            return result
        starts = ptr[:-1]
        workspace = ptr.new_empty(0)
        outputs = rows[:0]
        output = partials = None
        if split_k > 1:
            partials = a.new_empty((split_k, capacity, n), dtype=torch.float32)
        else:
            output = a.new_empty((capacity + extra_rows, n))
        # Top-k selects each expert at most once per token. The down
        # projection's x is already expanded, so count tokens via routes.
        max_m_blocks = max(1, (len(routes) + 15) // 16)
        self._gemm(
            a, matrix[2], outputs, matrix[3], starts, counts,
            self.experts, n, k, workspace, self.experts, n // 256,
            max_m_blocks, variant=variant, split_k=split_k, partials=partials,
            active_experts=active[0], active_count=active[1],
            output=output[:capacity] if extra_rows else output,
        )
        if split_k == 1:
            return output
        from batchgen.ops.moe.marlin_grouped_moe import (
            marlin_v2_splitk_reduce_bf16,
            marlin_v2_splitk_reduce_swiglu_clamp,
        )

        if swiglu:
            return marlin_v2_splitk_reduce_bf16(partials, ptr[-1])
        return marlin_v2_splitk_reduce_swiglu_clamp(partials, ptr[-1], rows, routes, round_fp8=True)

    def _forward_sm90_deepgemm(self, x, ids, weights, *, return_lanes=False,
                               shared=None, shared_ready=None, out=None):
        from batchgen_kernels.triton.dsv41_mxfp8 import (
            dsv41_moe_gather_quant_fp8_1x128,
            dsv41_moe_reduce,
            dsv41_moe_swiglu_clamp_quant_fp8_1x128,
            dsv41_mxfp4_to_fp8_128x128,
        )

        if self._fp8_prefill is None:
            w13, s13, w2, s2 = self._raw_prefill
            self._fp8_prefill = (
                dsv41_mxfp4_to_fp8_128x128(w13, s13),
                dsv41_mxfp4_to_fp8_128x128(w2, s2),
            )
        b13, b2 = self._fp8_prefill
        gemm = _sm90_deepgemm_grouped_fp8()
        ptr, rank, _, pairs, _ = _route_layout(ids, self.experts, False)
        # Each nonempty segment adds at most 127 rows. Round the upper bound
        # down to a multiple of 128 to avoid reading the device prefix sum.
        capacity = (pairs + 127 * min(self.experts, pairs)) // 128 * 128
        padded = F.pad(((ptr.diff() + 127) // 128 * 128).cumsum(0), (1, 0))
        flat = ids.flatten()
        dst = rank + (padded - ptr)[flat]
        indices = ids.new_full((capacity,), -1, dtype=torch.int32)
        indices.scatter_(0, dst, flat.int())
        weights_f32 = weights.float()
        routes = weights_f32.new_zeros(capacity).scatter_(0, dst, weights_f32.flatten())
        hidden = x.size(1)
        a = dsv41_moe_gather_quant_fp8_1x128(x, dst, weights, capacity, hidden, self.top_k)
        pair = x.new_empty((capacity, b13[0].size(1)))
        gemm(a, b13, pair, indices, recipe=(1, 128, 128))
        del a
        act = dsv41_moe_swiglu_clamp_quant_fp8_1x128(pair, indices, grouped_weights=routes)
        del pair
        extra = len(x) if shared is not None and not return_lanes else 0
        down = x.new_empty((capacity + extra, hidden))
        gemm(act, b2, down[:capacity], indices, recipe=(1, 128, 128))
        if return_lanes:
            return down.index_select(0, dst).view(len(x), self.top_k, hidden)
        rows = dst.view_as(ids).sort(dim=1).values
        if shared_ready is not None:
            torch.cuda.current_stream(x.device).wait_event(shared_ready)
        if shared is not None:
            return _reduce_prefill(down, rows, shared, out)
        return dsv41_moe_reduce(down, rows, padded[-1], out=out)

    @torch.no_grad()
    def forward(
        self, x, topk_indices, topk_weights, *, return_lanes=False, premasked=False, out=None,
        shared=None, premasked_humming=False, shared_ready=None,
    ):
        """Return BF16 routed rows, optionally before the FP32 reduction."""
        if x.device != self.device:
            raise ValueError(
                "expert weights and activations must be on the same CUDA device"
            )
        _check_routing(x, topk_indices, topk_weights, self.experts, 5120)
        if topk_indices.size(1) != self.top_k:
            raise ValueError(f"expected top_k={self.top_k}")
        if out is not None and (
            return_lanes or out.shape != x.shape or out.dtype != x.dtype
            or out.device != x.device or not out.is_contiguous()
            or (len(x) and abs(out.data_ptr() - x.data_ptr()) < x.nbytes)
        ):
            raise ValueError("expected separate contiguous BF16 output matching reduced rows")
        if not len(x):
            if return_lanes:
                return x.new_empty((0, self.top_k, 5120))
            return torch.empty_like(x) if out is None else out
        if self._raw_prefill is not None:
            with torch.cuda.device(x.device):
                if len(x) >= 256:
                    return self._forward_sm90_deepgemm(
                        x, topk_indices, topk_weights, return_lanes=return_lanes,
                        out=out, shared=shared, shared_ready=shared_ready,
                    )
                if self._gate_up is None:
                    w13, s13, w2, s2 = self._raw_prefill
                    self._gate_up, self._down = (
                        self._prepare(w13, s13, owned=False),
                        self._prepare(w2, s2, owned=False),
                    )
        if self._humming is not None and not return_lanes and len(x) >= 16:
            with torch.cuda.device(x.device):
                return self._run_humming(
                    x, topk_indices, topk_weights, out=out, premasked=premasked,
                    shared=shared, premasked_humming=premasked_humming,
                    shared_ready=shared_ready,
                )
        if not premasked and self.experts in (48, 16):
            foreign = (topk_indices < 0) | (topk_indices >= self.experts)
            topk_weights = topk_weights.masked_fill(foreign, 0)
        dp_shared = self.experts in (384, 128) and shared is not None and not return_lanes
        if self._sm120:
            with torch.cuda.device(x.device):
                if dp_shared:
                    # FC2 finalizes per token. Give each route a separate
                    # destination so one grouped call preserves all lanes.
                    pairs = topk_indices.numel()
                    down = x.new_empty((pairs + len(x), x.size(1)))
                    _run_sm120_once(
                        self._gemm, x.repeat_interleave(self.top_k, dim=0),
                        topk_indices.reshape(-1, 1), topk_weights.reshape(-1, 1),
                        self._gate_up, self._down, self.experts, out=down[:pairs],
                    )
                    rows = topk_indices.argsort(dim=1)
                    rows += torch.arange(len(x), device=x.device)[:, None] * self.top_k
                    if shared_ready is not None:
                        torch.cuda.current_stream(x.device).wait_event(shared_ready)
                    return _reduce_prefill(down, rows, shared, out)
                if return_lanes:
                    lanes = [
                        _run_sm120_once(
                            self._gemm,
                            x,
                            topk_indices[:, lane : lane + 1],
                            topk_weights[:, lane : lane + 1],
                            self._gate_up,
                            self._down,
                            self.experts,
                        )
                        for lane in range(self.top_k)
                    ]
                    return torch.stack(lanes, dim=1)
                result = _run_sm120_once(
                    self._gemm,
                    x,
                    topk_indices,
                    topk_weights,
                    self._gate_up,
                    self._down,
                    self.experts,
                    out=out,
                )
                if shared_ready is not None:
                    torch.cuda.current_stream(x.device).wait_event(shared_ready)
                return result if shared is None else result.add_(shared)

        with torch.cuda.device(x.device):
            routes = topk_weights.contiguous()
            filter_routes = self.experts in (48, 16)
            rows = counts = None
            active = (None, None)
            if not self._native_mx and self.experts <= 64 and topk_indices.numel() <= 1024:
                from batchgen_kernels.triton.dsv41_marlin import (
                    dsv41_marlin_route_layout,
                )

                fuse_active = (
                    filter_routes
                    and topk_indices.is_cuda
                    and topk_indices.numel() <= 128
                )
                if fuse_active:
                    ptr, counts, slots, rows, active_ids, active_cnt = (
                        dsv41_marlin_route_layout(
                            topk_indices, routes, self.experts, return_active=True
                        )
                    )
                    active = (active_ids, active_cnt)
                else:
                    ptr, counts, slots, rows = dsv41_marlin_route_layout(
                        topk_indices, routes if filter_routes else None, self.experts
                    )
                layout = ptr, slots, None, slots.numel(), 0
            else:
                layout = _route_layout(
                    topk_indices, self.experts, self._native_mx, live=routes != 0 if filter_routes else None
                )
                if not self._native_mx:
                    counts = layout[0].diff()
            if (
                active[0] is None
                and not self._native_mx
                and filter_routes
                and counts.is_cuda
            ):
                from batchgen.ops.moe.marlin_grouped_moe import (
                    marlin_v2_compact_active_experts,
                )

                active = marlin_v2_compact_active_experts(counts)
            pair = self._project(x, routes, layout, self._gate_up, swiglu=False, counts=counts, active=active)
            down = self._project(
                pair, routes, layout, self._down, swiglu=True, counts=counts, active=active,
                extra_rows=len(x) if dp_shared else 0,
            )
            total_live = layout[0][-1]
            if return_lanes:
                if filter_routes:
                    unused = torch.arange(len(down), device=x.device) >= total_live
                    down.masked_fill_(unused[:, None], 0)
                return down.index_select(0, layout[1]).view(
                    len(x), self.top_k, 5120
                )
            if out is None:
                out = torch.empty_like(x)
            # Grouped row numbers grow with expert ID. Reproduce the model's
            # global expert order even when top-k returns a different order.
            if rows is None:
                rows = layout[1].view_as(topk_indices).sort(dim=1).values
            if shared_ready is not None:
                torch.cuda.current_stream(x.device).wait_event(shared_ready)
            if dp_shared:
                return _reduce_prefill(down, rows, shared, out)
            if shared is not None:
                from batchgen_kernels.triton.dsv41_mxfp8 import dsv41_moe_reduce

                return dsv41_moe_reduce(down, rows, total_live, shared=shared, out=out)
            from batchgen_kernels.triton.dsv41_mxfp8 import (
                dsv41_moe_reduce_kernel,
            )

            dsv41_moe_reduce_kernel[(len(x), 5120 // 256)](
                down, rows, out, total_live, 5120, self.top_k, 256
            )
        return out

    __call__ = forward
