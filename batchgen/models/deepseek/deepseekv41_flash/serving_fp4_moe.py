"""Routed V4.1 experts. Prepare packed matrices once, outside graph replay.

Both backends use two grouped projections. The model applies the routing
weight before BF16 rounding and the second activation quantization. A fused
MoE that weights the final projection would change the quantized operand.
"""

import torch
import torch.nn.functional as F

from batchgen_kernels.ue8m0 import decode_ue8m0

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
        "DeepSeekV41FP4MoEBackend.graph_workspace",
        "HopperGraphWorkspace.storage",
        "HopperGraphWorkspace.descriptors",
    ),
    "allowed_collaborators": (
        "batchgen.models.deepseek.deepseekv41_flash.csa2",
        "batchgen.models.deepseek.deepseekv41_flash.serving_mxfp8",
        "batchgen.ops.moe.fused_wgmma_grouped",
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


def _fp4_backend(major):
    if major == 9:
        try:
            from batchgen.ops.moe.fused_wgmma_grouped import (
                fused_mxfp4_grouped_stage2,
                is_grouped_wgmma_available,
            )
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                "SM90 requires the grouped MXFP4 WGMMA extension"
            ) from exc
        if not is_grouped_wgmma_available() or not callable(
            fused_mxfp4_grouped_stage2
        ):
            raise RuntimeError(
                "SM90 requires the grouped MXFP4 WGMMA extension"
            )
        # Only the plain projection has the required semantics. The fused
        # stage-one epilogue implements a different model's activation.
        return fused_mxfp4_grouped_stage2
    if major >= 10:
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
    if not native_mx and ids.numel() > 65535 * 64:
        # WGMMA launches ceil(total_rows / 64) blocks along CUDA grid.z.
        raise ValueError("too many routed rows for the WGMMA launch grid")
    flat = ids.flatten()
    if live is not None:
        # A sentinel after the last expert keeps fixed-size AllToAll packets
        # out of the grouped GEMMs. The kernel still has one valid scratch
        # destination for every quantizer lane, even on an idle peer.
        flat = flat.masked_fill(~live.flatten(), experts)
    sorted_ids, order = flat.sort()
    edges = torch.arange(experts + 1, device=ids.device, dtype=ids.dtype)
    starts = torch.searchsorted(sorted_ids, edges)
    rank = torch.empty_like(order)
    rank.scatter_(0, order, torch.arange(len(order), device=ids.device))
    if not native_mx:
        # WGMMA tensor-map descriptors require at least one full M tile.
        return starts.int(), rank, None, max(len(order), 64), 0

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


def _expert_ptrs(tensor):
    offset = torch.arange(len(tensor), dtype=torch.int64, device=tensor.device)
    return (
        offset * (tensor.stride(0) * tensor.element_size()) + tensor.data_ptr()
    )


class HopperGraphWorkspace:
    """Share one BF16 input buffer across the serial grouped projections.

    The CUDA driver builds TMA descriptors on the host. Every bucket and
    projection must have its own descriptor before the first capture.
    """

    def __init__(self, device, widths):
        from batchgen.ops.moe.fused_wgmma_grouped import (
            create_tma_descriptor,
            fused_mxfp4_grouped_stage2_inplace,
        )

        self.gemm = fused_mxfp4_grouped_stage2_inplace
        # Eight senders per rank, six lanes per token. Even the smallest
        # operand must expose one full 64-row WGMMA tile.
        capacities = sorted({max(64, 8 * 6 * n) for n in widths})
        self.storage = torch.empty(
            capacities[-1] * 5120, dtype=torch.bfloat16, device=device
        )
        self.descriptors = {}
        for capacity in capacities:
            for k in (5120, 2304):
                a = self.storage[:capacity * k].view(capacity, k)
                self.descriptors[capacity, k] = (a, create_tma_descriptor(a))


class DeepSeekV41FP4MoEBackend:
    """One packed backbone or DSpark routed layer, bound to its CUDA device.

    W1 (gate) and W3 (up) have shape [E, 2304, 5120/2], W2 (down) has
    [E, 5120, 2304/2]. Each scale tensor uses one byte per 32 K elements.
    """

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
    def from_packed(cls, gate_up, gate_scale, down, down_scale):
        """Bind copy-engine destinations without duplicating resident experts."""
        backend = cls.__new__(cls)
        backend._bind(gate_up, gate_scale, down, down_scale)
        # Only this constructor owns the destination bytes. The ordinary
        # constructor must not change a caller's checkpoint scale layout.
        if backend.native_mx:
            gate_scale.copy_(backend._gate_up[1])
            down_scale.copy_(backend._down[1])
            backend._gate_up = (gate_up, gate_scale)
            backend._down = (down, down_scale)
        return backend

    @property
    def native_mx(self):
        return self._native_mx

    def _bind(self, gate_up, gate_scale, down, down_scale):
        if not gate_up.is_cuda:
            raise RuntimeError("V4.1 FP4 serving requires CUDA")
        self.experts = len(gate_up)
        self.graph_workspace = None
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
            self._gate_up = self._prepare(gate_up, gate_scale)
            self._down = self._prepare(down, down_scale)

    def _prepare(self, weight, scale):
        if self._native_mx:
            return weight, interleave_mx_scales(scale).view_as(scale)
        # The Hopper decoder clamps these edge bytes. Reject them before
        # launching it. Keep the backing tensors alive for its pointer arrays.
        lo, hi = torch.aminmax(scale)
        torch._assert_async(
            (lo > 0) & (hi < 255), "unsupported WGMMA UE8M0 scale"
        )
        return weight, scale, _expert_ptrs(weight), _expert_ptrs(scale)

    def _project(self, x, routes, layout, matrix, *, swiglu):
        from batchgen_kernels.triton.dsv41_mxfp8 import (
            dsv41_moe_quantize_kernel,
        )

        ptr, rows, sf_rows, capacity, sf_capacity = layout
        weight, scales = matrix[:2]
        _, n, half_k = weight.shape
        k = 2 * half_k
        dtype = torch.float8_e4m3fn if self._native_mx else torch.bfloat16
        workspace = self.graph_workspace
        if workspace is None:
            a = x.new_zeros((capacity, k), dtype=dtype)
        else:
            a, descriptor = workspace.descriptors[capacity, k]
            a.zero_()
        sa = None
        if self._native_mx:
            sa = x.new_zeros((sf_capacity, k // 32), dtype=torch.uint8)
        dsv41_moe_quantize_kernel[(len(rows), k // 256)](
            x,
            rows,
            sf_rows,
            routes,
            a,
            sa,
            k,
            self.top_k,
            8,
            swiglu,
            self._native_mx,
        )
        if self._native_mx:
            return self._gemm(
                a, weight, sa, scales, ptr, out_dtype=torch.bfloat16
            )
        if workspace is not None:
            output = a.new_empty((capacity, n))
            workspace.gemm(
                a, output, descriptor, ptr, matrix[2], matrix[3], n, half_k, k // 32
            )
            return output
        return self._gemm(a, ptr, matrix[2], matrix[3], n, half_k, k // 32)

    @torch.inference_mode()
    def forward(self, x, topk_indices, topk_weights, *, return_lanes=False):
        """Return BF16 routed rows, optionally before the FP32 reduction."""
        if x.device != self.device:
            raise ValueError(
                "expert weights and activations must be on the same CUDA device"
            )
        _check_routing(x, topk_indices, topk_weights, self.experts, 5120)
        if topk_indices.size(1) != self.top_k:
            raise ValueError(f"expected top_k={self.top_k}")
        if not len(x):
            if return_lanes:
                return x.new_empty((0, self.top_k, 5120))
            return torch.empty_like(x)
        from batchgen_kernels.triton.dsv41_mxfp8 import dsv41_moe_reduce_kernel

        with torch.cuda.device(x.device):
            routes = topk_weights.contiguous()
            live = routes != 0 if self.experts in (48, 16) else None
            layout = _route_layout(
                topk_indices, self.experts, self._native_mx, live=live
            )
            pair = self._project(x, routes, layout, self._gate_up, swiglu=False)
            if live is not None:
                if len(pair) != layout[3]:
                    raise RuntimeError("gate/up projection changed grouped row capacity")
                unused = torch.arange(len(pair), device=x.device) >= layout[0][-1]
                pair.masked_fill_(unused[:, None], 0)
            down = self._project(pair, routes, layout, self._down, swiglu=True)
            if live is not None:
                if len(down) != layout[3]:
                    raise RuntimeError("down projection changed grouped row capacity")
                down.masked_fill_(unused[:, None], 0)
            if return_lanes:
                return down.index_select(0, layout[1]).view(
                    len(x), self.top_k, 5120
                )
            out = torch.empty_like(x)
            # Grouped row numbers grow with expert ID. Reproduce the model's
            # global expert order even when top-k returns a different order.
            rows = layout[1].view_as(topk_indices).sort(dim=1).values
            dsv41_moe_reduce_kernel[(len(x), 5120 // 256)](
                down, rows, out, 5120, self.top_k, 256
            )
        return out

    __call__ = forward
