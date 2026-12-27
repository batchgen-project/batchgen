# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                        #
#                                                                               #
#  licensed under the Apache License, Version 2.0                              #
# ---------------------------------------------------------------------------- #

"""CUDA-graph resident-MoE segment for Kimi-K3.

The decode model uses TP8 attention groups over a world-size EP communicator.
Each rank receives the same group rows, scatters them locally across its TP
group, and the resident MXFP4 layer gathers the resulting latent/routing rows
over EP.  This module captures that complete resident-MoE path with fixed
buffers.  It deliberately does not call ``ResidentEPMXFP4MoELayer.forward``:
that eager seam allocates its dispatch buffers and pointer tables on every
step, which is precisely the host/launch overhead this graph removes.

Padding is represented by zero rows in the fixed TP-group input.  K3's routed
and shared projections are bias-free, so zero rows produce zero output; no
host-side valid-row read is needed in the graph.  The graph is therefore
collective-safe even when the two DP groups have different batch sizes, as long
as every rank has at least one live row.  The caller disables this path for an
empty global rank set.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn

from batchgen.cuda_graph.graph_manager import TensorSpec
from batchgen.ops.moe.dispatch_scatter_3d import (
    dispatch_scatter_3d,
    reduce_weighted_scatter_fp32,
)
from batchgen.ops.moe.routing import (
    GATE_SIGMOID_TOPK_WARP_MAX_EXPERTS,
    extract_strided_bf16_pdl_cuda,
    gate_sigmoid_topk_bf16_bitonic_cuda,
    gate_sigmoid_topk_cuda,
    gate_sigmoid_topk_mxfp8_bf16_cuda,
    gate_sigmoid_topk_warp_cuda,
    has_extract_strided_bf16_pdl,
    has_fast_moe_decode_ops,
    has_gate_sigmoid_topk_mxfp8_bf16,
    mxfp8_quant_gathered_bf16_cuda,
    situ_and_mul_pdl_cuda,
)
from batchgen_kernels.moe.routing import (
    build_trtllm_moe_routing_metadata_pdl_cuda,
)

from .serving_modules import _reduce_fused_moe_tp_output

logger = logging.getLogger(__name__)


def k3_moe_graph_buckets(
    attention_buckets: Iterable[int],
    tp_size: int,
    *,
    unpadded: bool = False,
) -> List[int]:
    """Round attention buckets to the fixed TP-group MoE input geometry.

    On sharded / multi-node EP layouts, a K3 MoE graph input is split evenly
    across ``tp_size`` ranks, so a graph bucket must be a multiple of that
    group size.  On single-node replicated-latent layouts (``unpadded=True``),
    every rank computes on the exact ``B`` rows directly with zero dispatch
    collective, so unpadded small buckets (1, 2, 4) are preserved verbatim.
    """
    group = int(tp_size)
    if group <= 0:
        raise ValueError(f"tp_size must be positive, got {tp_size}")
    buckets = sorted({int(b) for b in attention_buckets})
    if not buckets or any(b <= 0 for b in buckets):
        raise ValueError(f"attention_buckets must contain positive sizes, got {buckets}")
    if unpadded:
        return buckets
    return sorted({group * math.ceil(b / group) for b in buckets})


def _round_up(value: int, multiple: int) -> int:
    return ((int(value) + int(multiple) - 1) // int(multiple)) * int(multiple)


# The fused router/down-projection slab lives on the MoE block, not on the graph
# segment: decode graphs are torn down and rebuilt across bucket changes and the
# weights must be relocated exactly once per layer.
_FUSED_FRONT_ATTR = "_k3_fused_front_weight"


def fuse_router_and_down_proj(moe, down_proj) -> Optional[torch.Tensor]:
    """Merge the router GEMM and the latent down-projection into one slab.

    Both read the same ``[tokens, hidden]`` decode activation, so their weights
    can share one contiguous ``[num_experts + latent, hidden]`` BF16 tensor and
    be consumed by a single GEMM.  ``moe.gate.weight`` and ``down_proj.weight``
    are rebound to views of that slab, so the old per-weight storage is dropped
    rather than duplicated.  The slab is cached on ``moe`` and returned again on
    every later call.  Returns ``None`` when the weight dtypes or shapes make
    the fusion ineligible; the caller then keeps the unfused path.
    """
    cached = getattr(moe, _FUSED_FRONT_ATTR, None)
    if cached is not None:
        return cached

    gate_weight = moe.gate.weight
    down_weight = down_proj.weight
    if gate_weight.dtype is not torch.bfloat16 or down_weight.dtype is not torch.bfloat16:
        return None
    if (
        gate_weight.ndim != 2
        or down_weight.ndim != 2
        or gate_weight.shape[1] != down_weight.shape[1]
    ):
        return None

    num_experts = int(gate_weight.shape[0])
    with torch.no_grad():
        fused = torch.empty(
            (num_experts + int(down_weight.shape[0]), int(gate_weight.shape[1])),
            dtype=torch.bfloat16,
            device=gate_weight.device,
        )
        fused[:num_experts].copy_(gate_weight.detach())
        fused[num_experts:].copy_(down_weight.detach())
    moe.gate.weight = nn.Parameter(fused[:num_experts], requires_grad=False)
    down_proj.weight = nn.Parameter(fused[num_experts:], requires_grad=False)
    setattr(moe, _FUSED_FRONT_ATTR, fused)
    return fused


_FUSED_FRONT_WITH_SHARED_ATTR = "_k3_fused_front_with_shared_weight"


def fuse_router_down_and_shared_gate_up(moe, down_proj) -> Optional[torch.Tensor]:
    """Merge ``[gate | down_proj | shared.gate_proj | shared.up_proj]`` into one BF16 slab.

    All four projections consume the same ``[B, H]`` replicated decode activation.
    Rebinds all four ``.weight`` parameters and ``shared._gate_up_fused`` as
    zero-copy views into the single contiguous slab so prefill reuses the exact
    same storage without duplicating shared-expert weights (C1/C6).
    """
    cached = getattr(moe, _FUSED_FRONT_WITH_SHARED_ATTR, None)
    if cached is not None:
        return cached

    shared = getattr(moe, "shared_experts", None)
    if shared is None:
        return None
    gate_proj = getattr(shared, "gate_proj", None)
    up_proj = getattr(shared, "up_proj", None)
    shared_down = getattr(shared, "down_proj", None)
    act_fn = getattr(shared, "act_fn", None)
    if (
        gate_proj is None
        or up_proj is None
        or shared_down is None
        or getattr(shared_down, "bias", None) is not None
        or getattr(gate_proj, "bias", None) is not None
        or getattr(up_proj, "bias", None) is not None
        or getattr(act_fn, "beta", None) is None
    ):
        return None

    gw = moe.gate.weight
    dw = down_proj.weight
    sgw = gate_proj.weight
    suw = up_proj.weight
    if any(w.dtype is not torch.bfloat16 or w.ndim != 2 for w in (gw, dw, sgw, suw)):
        return None
    hidden = int(gw.shape[1])
    if any(int(w.shape[1]) != hidden or w.device != gw.device for w in (dw, sgw, suw)):
        return None

    n_e = int(gw.shape[0])
    n_l = int(dw.shape[0])
    n_s = int(sgw.shape[0])
    if int(suw.shape[0]) != n_s:
        return None

    with torch.no_grad():
        fused = torch.empty(
            (n_e + n_l + 2 * n_s, hidden),
            dtype=torch.bfloat16,
            device=gw.device,
        )
        fused[:n_e].copy_(gw.detach())
        fused[n_e : n_e + n_l].copy_(dw.detach())
        fused[n_e + n_l : n_e + n_l + n_s].copy_(sgw.detach())
        fused[n_e + n_l + n_s :].copy_(suw.detach())

    moe.gate.weight = nn.Parameter(fused[:n_e], requires_grad=False)
    down_proj.weight = nn.Parameter(fused[n_e : n_e + n_l], requires_grad=False)
    shared_slab = fused[n_e + n_l :]
    gate_proj.weight = nn.Parameter(shared_slab[:n_s], requires_grad=False)
    up_proj.weight = nn.Parameter(shared_slab[n_s:], requires_grad=False)
    shared._gate_up_fused = shared_slab
    setattr(moe, _FUSED_FRONT_WITH_SHARED_ATTR, fused)
    return fused


def split_fused_front(
    fused_out: torch.Tensor, num_experts: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split one fused GEMM output into FP32 router logits and BF16 latent rows."""
    return (
        fused_out[:, :num_experts],
        fused_out[:, num_experts:].to(torch.bfloat16),
    )


def fused_gate_kernel_eligible(gate, *, fused_front, device) -> bool:
    """Whether ``gate_sigmoid_topk_cuda`` reproduces this gate's selection.

    The kernel implements exactly one selection recipe: sigmoid scores, an FP32
    additive correction bias, ungrouped top-k, renormalization, and a scalar
    scaling factor.  Anything else — softmax scoring, an active expert-group
    mask, a non-FP32 bias, a different ``top_k``, no renormalization — must keep
    the eager ``select_experts`` path.  The kernel also only replaces the gate on
    the fused-front CUDA graph path, where the FP32 router logits already exist
    as the leading columns of the fused GEMM output.
    """
    if getattr(device, "type", None) != "cuda":
        return False
    if fused_front is None:
        return False
    if getattr(gate, "moe_router_activation_func", None) != "sigmoid":
        return False
    num_expert_group = int(getattr(gate, "num_expert_group", 1) or 1)
    topk_group = int(getattr(gate, "topk_group", 1) or 1)
    if num_expert_group > 1 and num_expert_group > topk_group:
        return False
    if int(getattr(gate, "top_k", 0)) != 16:
        return False
    if not bool(getattr(gate, "moe_renormalize", False)):
        return False
    bias = getattr(gate, "e_score_correction_bias", None)
    if bias is None or bias.dtype is not torch.float32:
        return False
    return True


_MM_OUT_FP32_SUPPORT: Dict[str, bool] = {}


def _supports_mm_out_fp32(device: torch.device) -> bool:
    """Probe once whether ``torch.mm`` accepts ``out_dtype=torch.float32`` here.

    The BF16-input/FP32-output GEMM is what keeps the fused router logits in
    FP32.  Older torch builds reject the keyword, so probe before capture and
    fall back to the separate gate + down-projection path when unavailable.
    """
    key = str(device)
    supported = _MM_OUT_FP32_SUPPORT.get(key)
    if supported is None:
        probe = torch.zeros((1, 1), dtype=torch.bfloat16, device=device)
        try:
            torch.mm(probe, probe, out_dtype=torch.float32)
            supported = True
        except (RuntimeError, TypeError):
            supported = False
        _MM_OUT_FP32_SUPPORT[key] = supported
        logger.info(
            "K3 fused router/down front out_dtype probe: device=%s supported=%s",
            device,
            supported,
        )
    return supported


@dataclass
class _K3MoEGraphBuffers:
    all_latent: torch.Tensor
    all_indices: torch.Tensor
    all_weights: torch.Tensor
    local_indices: torch.Tensor
    local_weights: torch.Tensor
    local_latent: torch.Tensor
    # TP-sharded latent projections (DECODE_CONCURRENCY_PLAN.md): this rank's
    # column slice over ALL group rows and the EP gather of each rank's slice.
    latent_slice: torch.Tensor
    gathered_slices: torch.Tensor
    # DeepEP returns own rows and still needs a node-local gather for up_proj.
    group_latent: Optional[torch.Tensor]
    combined: torch.Tensor
    local_combined: torch.Tensor
    # The marlin stage buffers (dispatch, S1 intermediate, S3 output, routing
    # counters, stage workspaces and pointer tables). Allocated only when the
    # pool serves the marlin implementation; None for native FP4, whose fused
    # kernel dispatches and combines internally.
    dispatched: Optional[torch.Tensor]
    intermediate: Optional[torch.Tensor]
    expert_output: Optional[torch.Tensor]
    expert_counts: Optional[torch.Tensor]
    expert_counters: Optional[torch.Tensor]
    topk_pos: Optional[torch.Tensor]
    expert_starts: Optional[torch.Tensor]
    s1_C_ptrs: Optional[torch.Tensor]
    s3_C_ptrs: Optional[torch.Tensor]
    s1_workspace: Optional[torch.Tensor]
    s3_workspace: Optional[torch.Tensor]
    local_tokens: int
    global_tokens: int
    max_tokens_padded: int
    max_m_tiles: int
    # DeepEP low-latency exchange (slice 3): this rank's own full-latent rows
    # (send), the int64 routing DeepEP reads, the TP gather of every rank's
    # column slice they are assembled from, and the combined [lt, k] bf16
    # rows. None on the NCCL path.
    ll_send: Optional[torch.Tensor] = None
    ll_topk_idx: Optional[torch.Tensor] = None
    ll_gathered: Optional[torch.Tensor] = None
    ll_combined: Optional[torch.Tensor] = None
    # Packed fp32 MoE dispatch buffers for single-kernel mixed_comm ALLGATHER.
    packed_dispatch_in: Optional[torch.Tensor] = None
    packed_dispatch_out: Optional[torch.Tensor] = None
    local_combined_bf16: Optional[torch.Tensor] = None
    # Single-node replicated-latent single-AR buffers:
    # combined_ar_buf has shape (bucket, latent_size + hidden_size) BF16 with
    # flat prefix [:bucket * latent_size] = routed_latent and suffix = shared_out.
    combined_ar_buf: Optional[torch.Tensor] = None
    shared_act_bf16: Optional[torch.Tensor] = None
    latent_q: Optional[torch.Tensor] = None
    latent_sf: Optional[torch.Tensor] = None
    latent_ag_in: Optional[torch.Tensor] = None
    latent_ag_out: Optional[torch.Tensor] = None
    up_local: Optional[torch.Tensor] = None
    shared_ar_out: Optional[torch.Tensor] = None
    moe_out: Optional[torch.Tensor] = None
    front_out: Optional[torch.Tensor] = None


class K3MoEGraphBufferPool:
    """Static activation/routing storage shared by all K3 MoE layer graphs."""

    def __init__(
        self,
        *,
        world_size: int,
        tp_size: int,
        num_local_experts: int,
        intermediate_size: int,
        latent_size: int,
        hidden_size: int,
        top_k: int,
        expert_buckets: Iterable[int],
        device: torch.device,
        decode_impl: str = "marlin",
        deepep_group=None,
        replicated_single_node: bool = False,
        shared_intermediate_size: int = 0,
    ) -> None:
        from batchgen.ops.moe.fused_moe_mxfp4_flashinfer import (
            MOE_DECODE_IMPL_MARLIN,
            normalize_moe_decode_impl,
        )

        # The implementation the pool serves decides which buffers exist: the
        # marlin stages need per-expert dispatch storage sized by the local
        # expert count, the native fused kernel needs none of it (under a
        # tensor-parallel MoE that storage would be 8x the EP one for nothing).
        self.decode_impl = normalize_moe_decode_impl(decode_impl)
        self._marlin_stages = self.decode_impl == MOE_DECODE_IMPL_MARLIN
        self.replicated_single_node = bool(replicated_single_node)
        self.shared_intermediate_size = int(shared_intermediate_size)
        if self.replicated_single_node and (self._marlin_stages or deepep_group is not None):
            raise ValueError(
                "replicated_single_node pool requires native fused decode without DeepEP"
            )
        if deepep_group is not None and not self._marlin_stages:
            raise ValueError(
                "the DeepEP low-latency exchange drives the marlin stages; "
                f"this pool serves {self.decode_impl!r}")
        self.world_size = int(world_size)
        self.tp_size = int(tp_size)
        self.num_local_experts = int(num_local_experts)
        self.intermediate_size = int(intermediate_size)
        self.latent_size = int(latent_size)
        self.hidden_size = int(hidden_size)
        self.top_k = int(top_k)
        self.device = device
        # Mirror SGLang's KimiLinear implementation: one model-wide auxiliary
        # stream is enough to overlap the replicated shared expert with the
        # routed-expert path.  Contract tests also construct this pool on CPU,
        # where creating a CUDA stream would be invalid.
        self.shared_stream = (
            torch.cuda.Stream(device=device) if device.type == "cuda" else None
        )
        self.router_stream = (
            torch.cuda.Stream(device=device)
            if device.type == "cuda"
            else None
        )
        self.bucket_sizes = sorted({int(b) for b in expert_buckets})
        if self.world_size <= 0:
            raise ValueError("world_size must be positive")
        if self.tp_size <= 0:
            raise ValueError("tp_size must be positive")
        if self.hidden_size % self.tp_size or self.latent_size % self.tp_size:
            raise ValueError("hidden and latent widths must be divisible by tp_size")
        if self.num_local_experts <= 0:
            raise ValueError("num_local_experts must be positive")
        if not self.bucket_sizes or any(b <= 0 for b in self.bucket_sizes):
            raise ValueError(f"expert_buckets must be positive, got {self.bucket_sizes}")
        self._base: Dict[str, torch.Tensor] = {}
        self._views: Dict[int, _K3MoEGraphBuffers] = {}
        self._setup_done = False
        self._allocated_pool_bytes = 0
        self.moe_ipc = None
        # DeepEP low-latency EP exchange over ``deepep_group`` (the EP world);
        # None uses NCCL dispatch and the resident layer's collective combine.
        self.deepep_group = deepep_group
        self.deepep = None
        self.ll_max_tokens_padded = 0
        self.ll_expert_starts: Optional[torch.Tensor] = None
        self.ll_s1_C_ptrs: Optional[torch.Tensor] = None
        self.ll_s3_C_ptrs: Optional[torch.Tensor] = None
        self.ll_intermediate: Optional[torch.Tensor] = None
        self.ll_expert_output: Optional[torch.Tensor] = None

    def setup(self, *, log: bool = True) -> None:
        if self._setup_done:
            return

        max_bucket = max(self.bucket_sizes)
        # Every graph bucket is a full TP-group batch.  The TP group size is
        # inferred by the caller as bucket/local_tokens; local_tokens is always
        # the same for the corresponding graph.  The pool only needs the EP
        # global row count, so the caller supplies buckets in group geometry and
        # records the local row count at view creation below.
        # ``max_local_tokens`` is filled by the segment when it creates views.
        # K3MoEGraphBufferPool is intentionally usable in CPU contract tests,
        # hence all storage is ordinary torch allocation rather than CUDA-only
        # helpers.
        self._max_group_bucket = max_bucket
        self._max_local_tokens = 0
        self._max_global_tokens = 0
        k = self.latent_size
        d = self.device
        b = self._base
        b["up_local"] = torch.empty(
            (max_bucket, self.hidden_size // self.tp_size), dtype=torch.bfloat16, device=d
        )
        b["shared_ar_out"] = torch.empty(
            (max_bucket, self.hidden_size), dtype=torch.bfloat16, device=d
        )
        b["moe_out"] = torch.empty_like(b["shared_ar_out"])
        if self.replicated_single_node:
            self._max_local_tokens = max_bucket
            self._max_global_tokens = max_bucket
            max_mtp = _round_up(self._max_global_tokens, 16)
            b["all_latent"] = torch.empty((max_bucket, k), dtype=torch.bfloat16, device=d)
            b["all_indices"] = torch.empty((max_bucket, self.top_k), dtype=torch.int32, device=d)
            b["all_weights"] = torch.empty((max_bucket, self.top_k), dtype=torch.float32, device=d)
            b["combined_ar_buf"] = torch.empty(
                (max_bucket * (k + self.hidden_size),), dtype=torch.bfloat16, device=d
            )
            if self.shared_intermediate_size > 0:
                b["shared_act_bf16"] = torch.empty(
                    (max_bucket, self.shared_intermediate_size),
                    dtype=torch.bfloat16,
                    device=d,
                )
            if d.type == "cuda" and (k % 32) == 0:
                b["latent_q"] = torch.empty(
                    (max_bucket, k), dtype=torch.float8_e4m3fn, device=d
                )
                b["latent_sf"] = torch.empty(
                    (max_bucket, k // 32), dtype=torch.uint8, device=d
                )
            if k % (2 * self.tp_size) == 0:
                ag_f32_cols = (k // self.tp_size) // 2
                b["latent_ag_in"] = torch.empty(
                    (max_bucket, ag_f32_cols), dtype=torch.float32, device=d
                )
                b["latent_ag_out"] = torch.empty(
                    (self.tp_size * max_bucket, ag_f32_cols), dtype=torch.float32, device=d
                )
            max_front_cols = (
                self.world_size * self.num_local_experts
                + k
                + 2 * self.shared_intermediate_size
            )
            b["front_out"] = torch.empty(
                (max_bucket, max_front_cols), dtype=torch.bfloat16, device=d
            )
            for bucket in self.bucket_sizes:
                self._create_replicated_view(bucket, max_mtp)
            self._setup_done = True
            self._allocated_pool_bytes = sum(t.numel() * t.element_size() for t in b.values())
            if log:
                self.log_allocation()
            return

        if any(bucket % self.tp_size for bucket in self.bucket_sizes):
            raise ValueError(
                f"all K3 MoE buckets must be divisible by tp_size={self.tp_size}: "
                f"{self.bucket_sizes}"
            )
        self._max_local_tokens = max_bucket // self.tp_size
        self._max_global_tokens = self.world_size * self._max_local_tokens
        max_mtp = _round_up(self._max_global_tokens, 16)
        e = self.num_local_experts
        n = self.intermediate_size
        nk = self._max_global_tokens * self.top_k
        b["all_latent"] = torch.empty((self._max_global_tokens, k), dtype=torch.bfloat16, device=d)
        b["all_indices"] = torch.empty((self._max_global_tokens, self.top_k), dtype=torch.int32, device=d)
        b["all_weights"] = torch.empty((self._max_global_tokens, self.top_k), dtype=torch.float32, device=d)
        # Per-rank routing outputs of the fused gate kernel. Preallocating them
        # in the kernel's native int32/FP32 layout is what lets the graph drop
        # the dtype cast and the padding-mask ``torch.where`` nodes.
        b["local_indices"] = torch.empty(
            (self._max_local_tokens, self.top_k), dtype=torch.int32, device=d
        )
        b["local_weights"] = torch.empty(
            (self._max_local_tokens, self.top_k), dtype=torch.float32, device=d
        )
        # Destination for the gate kernel's latent epilogue: the fused GEMM's
        # latent columns are cast to BF16 straight into the EP all-gather
        # source, so the graph carries no separate strided FP32->BF16 copy.
        b["local_latent"] = torch.empty(
            (self._max_local_tokens, k), dtype=torch.bfloat16, device=d
        )
        # TP-sharded latent projections: every rank contributes the column
        # slice of ALL group rows (max bucket = tp * max_local rows), and the
        # EP gather lands rank-major. The fp32 all-reduce makes the group's
        # full latent available for up-proj.
        cols = k // self.tp_size
        b["latent_slice"] = torch.empty(
            (self._max_local_tokens * self.tp_size, cols), dtype=torch.bfloat16, device=d
        )
        b["gathered_slices"] = torch.empty(
            (self._max_global_tokens * self.tp_size, cols), dtype=torch.bfloat16, device=d
        )
        if self.deepep_group is not None:
            b["group_latent"] = torch.empty(
                (self._max_local_tokens * self.tp_size, k), dtype=torch.bfloat16, device=d
            )
        if self._marlin_stages:
            b["dispatched"] = torch.empty((e * max_mtp, k), dtype=torch.bfloat16, device=d)
            b["intermediate"] = torch.empty((e * max_mtp, n), dtype=torch.bfloat16, device=d)
            b["expert_output"] = torch.empty((e * max_mtp, k), dtype=torch.bfloat16, device=d)
        b["combined"] = torch.empty((self._max_global_tokens, k), dtype=torch.float32, device=d)
        # Unsharded projections consume a rank's own chunk of the rank-major
        # ``combined`` buffer. Reduce-scatter writes it directly here.
        b["local_combined"] = torch.empty(
            (self._max_local_tokens, k), dtype=torch.float32, device=d
        )
        if not self._marlin_stages:
            b["local_combined_bf16"] = torch.empty(
                (self._max_local_tokens, k), dtype=torch.bfloat16, device=d
            )
        if self.world_size == 8 and k % 2 == 0 and (k // 2 + 2 * self.top_k) % 4 == 0:
            packed_cols = k // 2 + 2 * self.top_k
            b["packed_dispatch_in"] = torch.empty(
                (self._max_local_tokens, packed_cols), dtype=torch.float32, device=d
            )
            b["packed_dispatch_out"] = torch.empty(
                (self._max_global_tokens, packed_cols), dtype=torch.float32, device=d
            )
        if self._marlin_stages:
            b["expert_counts"] = torch.empty((e,), dtype=torch.int32, device=d)
            b["expert_counters"] = torch.empty((e,), dtype=torch.int32, device=d)
            b["topk_pos"] = torch.empty((nk,), dtype=torch.int32, device=d)
            if self.deepep_group is not None:
                self._setup_deepep(max_mtp)
            b["s1_workspace"] = torch.empty((e * (n // 256 + 17),), dtype=torch.int32, device=d)
            b["s3_workspace"] = torch.empty((e * (k // 256 + 17),), dtype=torch.int32, device=d)

        for bucket in self.bucket_sizes:
            self._create_view(bucket, max_mtp)
        self._setup_done = True

        self._allocated_pool_bytes = sum(t.numel() * t.element_size() for t in b.values())
        if log:
            self.log_allocation()

    def log_allocation(self) -> None:
        if self.replicated_single_node:
            logger.info(
                "K3MoEGraphBufferPool (replicated_single_node): allocated %.2f MiB "
                "(world=%d, tp=%d, max_bucket=%d, experts/rank=%d)",
                self._allocated_pool_bytes / (1024**2), self.world_size, self.tp_size,
                self._max_group_bucket, self.num_local_experts,
            )
        else:
            logger.info(
                "K3MoEGraphBufferPool: allocated %.2f MiB "
                "(world=%d, tp=%d, max_group=%d, max_global=%d, experts/rank=%d)",
                self._allocated_pool_bytes / (1024**2), self.world_size, self.tp_size,
                self._max_group_bucket, self._max_global_tokens,
                self.num_local_experts,
            )

    def _setup_deepep(self, max_mtp: int) -> None:
        from batchgen.ops.moe.deepep_ll import get_low_latency_exchange

        e = self.num_local_experts
        k = self.latent_size
        d = self.device
        b = self._base
        max_lt = self._max_local_tokens
        cols = k // self.tp_size
        # DeepEP packs each local expert's tokens at rows
        # [e * num_ranks * max_tokens, ...): exactly the strided [E * mtp, k]
        # activation layout the grouped Marlin kernels take, with a FIXED
        # mtp = world * max_lt for every bucket (one buffer layout => one
        # clean at construction, no re-clean on bucket switches).
        mtp = self.world_size * max_lt
        if mtp != max_mtp:
            raise ValueError(
                f"DeepEP expert stride {mtp} != graph max_tokens_padded {max_mtp}")
        self.ll_max_tokens_padded = mtp
        self.deepep = get_low_latency_exchange(
            self.deepep_group, max_tokens_per_rank=max_lt, hidden=k,
            num_experts=self.world_size * e, num_local_experts=e)
        b["ll_send"] = torch.empty((max_lt, k), dtype=torch.bfloat16, device=d)
        b["ll_topk_idx"] = torch.empty((max_lt, self.top_k), dtype=torch.int64, device=d)
        # every TP rank's column slice of ALL group rows: [tp, tp*max_lt, cols]
        # (an all_gather on the already-connected TP communicator; an
        # all_to_all would make NCCL open new p2p channels -- ~GiBs of
        # buffers at decode-phase headroom, p8c/p8d OOM).
        # Flat so every bucket's [tp, tp*lt, cols] view stays contiguous (the
        # all_gather output must be).
        b["ll_gathered"] = torch.empty(
            (self.tp_size * self.tp_size * max_lt * cols,), dtype=torch.bfloat16, device=d)
        b["ll_combined"] = torch.empty((max_lt, k), dtype=torch.bfloat16, device=d)
        row_n = self.intermediate_size * 2
        row_k = k * 2
        self.ll_expert_starts = torch.arange(e, dtype=torch.int32, device=d) * mtp
        self.ll_s1_C_ptrs = torch.tensor(
            [b["intermediate"].data_ptr() + i * mtp * row_n for i in range(e)],
            dtype=torch.int64, device=d)
        self.ll_s3_C_ptrs = torch.tensor(
            [b["expert_output"].data_ptr() + i * mtp * row_k for i in range(e)],
            dtype=torch.int64, device=d)
        self.ll_intermediate = b["intermediate"][: e * mtp]
        self.ll_expert_output = b["expert_output"][: e * mtp]

    def _create_replicated_view(self, bucket: int, max_mtp: int) -> None:
        rows = int(bucket)
        mtp = _round_up(rows, 16)
        k = self.latent_size
        h = self.hidden_size
        b = self._base
        ar_view = b["combined_ar_buf"][: rows * (k + h)].view(rows, k + h)
        self._views[rows] = _K3MoEGraphBuffers(
            all_latent=b["all_latent"][:rows],
            all_indices=b["all_indices"][:rows],
            all_weights=b["all_weights"][:rows],
            local_indices=b["all_indices"][:rows],
            local_weights=b["all_weights"][:rows],
            local_latent=b["all_latent"][:rows],
            latent_slice=b["all_latent"][:rows],
            gathered_slices=b["all_latent"][:rows],
            group_latent=None,
            combined=b["all_latent"][:rows],
            local_combined=b["all_latent"][:rows],
            dispatched=None,
            intermediate=None,
            expert_output=None,
            expert_counts=None,
            expert_counters=None,
            topk_pos=None,
            expert_starts=None,
            s1_C_ptrs=None,
            s3_C_ptrs=None,
            s1_workspace=None,
            s3_workspace=None,
            local_tokens=rows,
            global_tokens=rows,
            max_tokens_padded=mtp,
            max_m_tiles=(min(rows, mtp) + 15) // 16,
            combined_ar_buf=ar_view,
            shared_act_bf16=(
                b["shared_act_bf16"][:rows] if "shared_act_bf16" in b else None
            ),
            latent_q=b["latent_q"][:rows] if "latent_q" in b else None,
            latent_sf=b["latent_sf"][:rows] if "latent_sf" in b else None,
            latent_ag_in=b["latent_ag_in"][:rows] if "latent_ag_in" in b else None,
            latent_ag_out=(
                b["latent_ag_out"][: self.tp_size * rows] if "latent_ag_out" in b else None
            ),
            up_local=b["up_local"][:rows],
            shared_ar_out=b["shared_ar_out"][:rows],
            moe_out=b["moe_out"][:rows],
            front_out=b["front_out"][:rows] if "front_out" in b else None,
        )

    def _create_view(self, bucket: int, max_mtp: int) -> None:
        local_tokens = int(bucket) // self.tp_size
        global_tokens = self.world_size * local_tokens
        mtp = _round_up(global_tokens, 16)
        e = self.num_local_experts
        n = self.intermediate_size
        k = self.latent_size
        cols = k // self.tp_size
        b = self._base
        row_n = n * 2
        row_k = k * 2
        if self._marlin_stages:
            expert_starts = torch.arange(e, dtype=torch.int32, device=self.device) * mtp
            s1_ptrs = torch.tensor(
                [b["intermediate"].data_ptr() + i * mtp * row_n for i in range(e)],
                dtype=torch.int64,
                device=self.device,
            )
            s3_ptrs = torch.tensor(
                [b["expert_output"].data_ptr() + i * mtp * row_k for i in range(e)],
                dtype=torch.int64,
                device=self.device,
            )
        else:
            expert_starts = s1_ptrs = s3_ptrs = None

        def stage(name, rows=None):
            if not self._marlin_stages:
                return None
            return b[name] if rows is None else b[name][:rows]

        self._views[int(bucket)] = _K3MoEGraphBuffers(
            all_latent=b["all_latent"][:global_tokens],
            all_indices=b["all_indices"][:global_tokens],
            all_weights=b["all_weights"][:global_tokens],
            local_indices=b["local_indices"][:local_tokens],
            local_weights=b["local_weights"][:local_tokens],
            local_latent=b["local_latent"][:local_tokens],
            latent_slice=b["latent_slice"][: local_tokens * self.tp_size],
            gathered_slices=b["gathered_slices"][: global_tokens * self.tp_size],
            group_latent=(
                b["group_latent"][: local_tokens * self.tp_size]
                if self.deepep is not None else None
            ),
            dispatched=stage("dispatched", e * mtp),
            intermediate=stage("intermediate", e * mtp),
            expert_output=stage("expert_output", e * mtp),
            combined=b["combined"][:global_tokens],
            local_combined=b["local_combined"][:local_tokens],
            expert_counts=stage("expert_counts"),
            expert_counters=stage("expert_counters"),
            topk_pos=stage("topk_pos", global_tokens * self.top_k),
            expert_starts=expert_starts,
            s1_C_ptrs=s1_ptrs,
            s3_C_ptrs=s3_ptrs,
            s1_workspace=stage("s1_workspace"),
            s3_workspace=stage("s3_workspace"),
            local_tokens=local_tokens,
            global_tokens=global_tokens,
            max_tokens_padded=mtp,
            max_m_tiles=(min(global_tokens, mtp) + 15) // 16,
            ll_send=b["ll_send"][:local_tokens] if self.deepep is not None else None,
            ll_topk_idx=b["ll_topk_idx"][:local_tokens] if self.deepep is not None else None,
            ll_gathered=(
                b["ll_gathered"][: self.tp_size * self.tp_size * local_tokens * cols]
                .view(self.tp_size, self.tp_size * local_tokens, cols)
                if self.deepep is not None else None
            ),
            ll_combined=b["ll_combined"][:local_tokens] if self.deepep is not None else None,
            packed_dispatch_in=(
                b["packed_dispatch_in"][:local_tokens]
                if "packed_dispatch_in" in b else None
            ),
            packed_dispatch_out=(
                b["packed_dispatch_out"][:global_tokens]
                if "packed_dispatch_out" in b else None
            ),
            local_combined_bf16=(
                b["local_combined_bf16"][:local_tokens]
                if "local_combined_bf16" in b else None
            ),
            up_local=b["up_local"][:bucket],
            shared_ar_out=b["shared_ar_out"][:bucket],
            moe_out=b["moe_out"][:bucket],
        )

    def get(self, bucket: int) -> _K3MoEGraphBuffers:
        self.setup()
        try:
            return self._views[int(bucket)]
        except KeyError as exc:
            raise KeyError(
                f"K3 MoE graph bucket {bucket} was not allocated; "
                f"available={self.bucket_sizes}"
            ) from exc

    def prepare_moe_ipc(self, group):
        if self.moe_ipc is None:
            from batchgen_kernels.moe.mxfp4_decode import MoeNvlinkIpcWorkspace

            self.moe_ipc = MoeNvlinkIpcWorkspace(
                group, self.device, max(self.bucket_sizes), self.latent_size
            )
        return self.moe_ipc

    def release(self) -> None:
        if self.moe_ipc is not None:
            self.moe_ipc.close()
            self.moe_ipc = None
        self._views.clear()
        self._base.clear()
        self._setup_done = False
        self._allocated_pool_bytes = 0


class K3MoEGraphSegment:
    """Graph-capturable K3 latent resident-EP MoE for one layer."""

    split_native_route = False
    moe_ipc = None

    def __init__(self, moe, resident, pool: K3MoEGraphBufferPool, *, device, layer_idx: int):
        self.layer_idx = int(layer_idx)
        self.moe = moe
        self.resident = resident
        self.pool = pool
        self.device = device
        self.hidden_size = int(moe.hidden_dim)
        self.latent_size = int(resident.shard.K_latent)
        self.intermediate_size = int(resident.shard.N)
        self.top_k = int(moe.top_k)
        self.world_size = int(resident.world_size)
        self.rank = int(resident.rank)
        self.expert_start = int(resident.expert_start)
        # The decode-MoE implementation is a property of the resident
        # layer that built the shard, read directly so a segment can
        # never disagree with the kernel its weights were built for.
        # No default: a resident layer without it is a build error
        # here, not a wrong branch during capture.
        self.decode_impl = resident.decode_impl
        self.num_local_experts = int(resident.shard.num_local)
        self.tp_size = int(getattr(moe, "attn_tp_size", 1))
        self.tp_rank = int(getattr(moe, "attn_tp_rank", 0))
        self.tp_group = getattr(moe, "attn_tp_group", None)
        self.shared_stream = pool.shared_stream
        self.router_stream = getattr(pool, "router_stream", None)
        self.num_experts = int(moe.gate.weight.shape[0])
        # Set by ``setup_static_buffers`` once the fusion eligibility is known.
        self.fused_front = None
        self.fused_front_has_shared = False
        self.fused_gate_kernel = False
        self.fused_gate_mxfp8 = False
        # TP-sharded latent projections (DECODE_CONCURRENCY_PLAN.md): down_proj
        # holds latent columns [c*cols, (c+1)*cols) and is applied to ALL
        # group rows; up_proj consumes the full latent and owns output columns.
        self.latent_sharded = int(getattr(resident, "latent_tp_size", 1)) > 1
        self.replicated_single_node = (
            (self.world_size == self.tp_size)
            and (self.decode_impl != "marlin")
            and bool(getattr(pool, "replicated_single_node", False))
        )
        self.latent_cols = self.latent_size // self.tp_size if self.latent_sharded else self.latent_size
        if self.latent_sharded:
            if int(getattr(resident, "latent_tp_size", 1)) != self.tp_size:
                raise RuntimeError(
                    "K3 resident-MoE graph: latent TP size must equal the MoE TP size")
            if int(resident.down_proj.weight.shape[0]) != self.latent_cols:
                raise RuntimeError(
                    f"K3 resident-MoE graph: down_proj holds {resident.down_proj.weight.shape[0]} "
                    f"latent columns, expected {self.latent_cols}")
            if tuple(resident.up_proj.weight.shape) != (self.hidden_size // self.tp_size, self.latent_size):
                raise RuntimeError("K3 resident-MoE graph requires output-column-sharded up_proj")

        if self.tp_size <= 1 or self.tp_group is None:
            raise RuntimeError("K3 resident-MoE graph requires a TP8 process group")
        if self.hidden_size <= 0 or self.latent_size <= 0:
            raise ValueError("K3 resident-MoE graph received invalid model dimensions")
        if self.top_k != 16:
            raise ValueError(f"K3 resident-MoE graph expects top_k=16, got {self.top_k}")
        shared = getattr(moe, "shared_experts", None)
        if shared is None:
            raise ValueError("K3 resident-MoE graph requires shared experts")
        # The graph schedules the shared expert's reduction, so it needs the
        # unreduced FFN body and the same TP group. A streamed wrapper exposes neither;
        # refuse capture instead of emitting a different collective pattern for
        # it, which would silently change a non-K3 serving path.
        if not callable(getattr(shared, "_ffn", None)):
            raise RuntimeError(
                "K3 resident-MoE graph requires an unwrapped shared expert "
                f"exposing _ffn, got {type(shared).__name__}"
            )
        if (
            int(getattr(shared, "_tp_size", 1)) != self.tp_size
            or getattr(shared, "_tp_group", None) is not self.tp_group
        ):
            raise RuntimeError(
                "K3 resident-MoE graph requires the shared expert to reduce "
                "over the MoE TP group"
            )
        if resident.comm is None:
            raise ValueError("K3 resident-MoE graph requires an EP communicator")
        if self.tp_size != self.pool.tp_size:
            raise ValueError(
                f"K3 MoE TP mismatch: layer={self.tp_size}, pool={self.pool.tp_size}"
            )
        if self.world_size != self.pool.world_size:
            raise ValueError(
                f"K3 MoE EP mismatch: layer={self.world_size}, pool={self.pool.world_size}"
            )
        if self.hidden_size != int(self.pool.hidden_size):
            raise ValueError(
                f"K3 MoE hidden mismatch: layer={self.hidden_size}, "
                f"pool={self.pool.hidden_size}"
            )

        # The resident layer owns these pointers and keeps every weight tensor
        # alive.  Do not copy any weight into the graph pool.

    def setup_static_buffers(self, bucket_size: int) -> None:
        self.pool.setup()
        if self.fused_front is None and _supports_mm_out_fp32(self.device):
            if self.replicated_single_node:
                self.fused_front = fuse_router_down_and_shared_gate_up(
                    self.moe, self.resident.down_proj
                )
                self.fused_front_has_shared = self.fused_front is not None
            if self.fused_front is None:
                self.fused_front = fuse_router_and_down_proj(
                    self.moe, self.resident.down_proj
                )
                self.fused_front_has_shared = False
        self.fused_gate_kernel = fused_gate_kernel_eligible(
            self.moe.gate, fused_front=self.fused_front, device=self.device
        )
        self.fused_gate_mxfp8 = (
            self.replicated_single_node
            and self.fused_front_has_shared
            and self.fused_gate_kernel
            and self.device.type == "cuda"
            and (self.latent_size % 32) == 0
            and callable(getattr(self.resident.shard, "run_fused_prequantized", None))
            and has_gate_sigmoid_topk_mxfp8_bf16()
        )
        self.fast_moe_decode_ops = (
            self.fused_gate_mxfp8
            and self.top_k == 16
            and self.num_experts <= 1024
            and has_fast_moe_decode_ops()
        )
        self.split_native_route = (
            self.decode_impl == "bg_sm100" and self.fast_moe_decode_ops and self.latent_sharded
        )
        if (self.split_native_route and self.tp_size == 8 and self.resident.norm is not None
                and self.resident.norm.weight.dtype == torch.bfloat16):
            self.moe_ipc = self.pool.prepare_moe_ipc(self.tp_group)
            if self.moe_ipc.rank != self.tp_rank:
                raise RuntimeError("MoE IPC rank disagrees with latent projection shard")
        if self.device.type == "cuda" and getattr(self, "_router_done_event", None) is None:
            self._router_done_event = torch.cuda.Event()
        if self.device.type == "cuda" and getattr(self, "_front_done_event", None) is None:
            self._front_done_event = torch.cuda.Event()
        if self.fused_gate_kernel and not self.fused_front_has_shared:
            # The gate kernel writes ``latent_size`` columns starting at
            # ``num_experts``.  A slab whose latent half is a different width
            # would silently truncate rather than fail, so pin it here.
            fused_latent = int(self.fused_front.shape[0]) - self.num_experts
            if fused_latent != self.latent_cols:
                raise ValueError(
                    f"K3 fused front latent width {fused_latent} does not match "
                    f"the resident latent size {self.latent_size}"
                )
        if hasattr(self.resident.comm, "disabled"):
            self.resident.comm.disabled = False
        if self.split_native_route:
            self._prepare_hybrid_bucket(bucket_size)

    def _prepare_hybrid_bucket(self, bucket: int) -> None:
        """Tune the shared large-bucket runner and allocate DA state before capture.

        Both standalone and whole-model graphs call setup_static_buffers. The
        shared MoELayer needs only one preparation per bucket across all layers.
        """
        from batchgen.ops.moe.fused_moe_mxfp4_flashinfer import autotune_fused_shard

        shard = self.resident.shard
        if shard.uses_bg_sm100_for_tokens(bucket):
            return
        layer = shard._moe_layer
        prepared = getattr(layer, "_batchgen_prepared_decode_buckets", None)
        if prepared is not None and bucket in prepared:
            return
        bufs = self.pool.get(bucket)
        # Autotune executes kernels, so seed valid routing and activations, not
        # the graph warmup's inactive rows or uninitialized pool storage.
        bufs.all_latent.zero_()
        ids = torch.arange(self.top_k, device=self.device, dtype=torch.int32)
        bufs.all_indices.copy_(ids.remainder(self.num_local_experts) + self.expert_start)
        bufs.all_weights.fill_(1.0 / self.top_k)
        autotune_fused_shard(shard, bufs.all_latent, bufs.all_indices, bufs.all_weights)
        bufs.latent_q.zero_()
        bufs.latent_sf.fill_(127)  # UE8M0 scale 1.0
        routed_slice = bufs.combined_ar_buf.view(-1)[: bucket * self.latent_size].view(
            bucket, self.latent_size
        )
        ctx = shard.get_or_prepare_da_routing_context(
            bufs.latent_q, bufs.latent_sf, bufs.all_indices, bufs.all_weights,
            out=routed_slice,
        )
        if ctx is None:
            # Uncalibrated buckets populate MoELayer._winners on the first
            # non-autotune prequantized run before DA routing lookup.
            shard.run_fused_prequantized(
                bufs.latent_q, bufs.latent_sf, bufs.all_indices, bufs.all_weights,
                out=routed_slice,
            )
            ctx = shard.get_or_prepare_da_routing_context(
                bufs.latent_q, bufs.latent_sf, bufs.all_indices, bufs.all_weights,
                out=routed_slice,
            )
        if ctx is None:
            raise RuntimeError(f"bg_sm100 bucket {bucket} requires prepared TRTLLM DA routing")
        if prepared is None:
            prepared = layer._batchgen_prepared_decode_buckets = set()
        prepared.add(bucket)

    def release_static_buffers(self, bucket_size: int) -> None:
        # The pool is shared by every layer; its owner releases it once when the
        # decode graph driver is torn down.
        return None

    def get_static_input_specs(self, bucket_size: int) -> Dict[str, TensorSpec]:
        return {
            # ``padded`` is the full TP-group batch.  It is needed by the
            # shared expert, which is replicated over the group and performs
            # its own row-parallel all-reduce.
            "padded": TensorSpec(
                ("batch_size", self.hidden_size), torch.bfloat16
            ),
            # ``local`` is this TP rank's balanced slice of the real group
            # rows, copied into the first rows of a fixed-size buffer.  Keeping
            # a second input avoids deriving a non-divisible balanced split
            # from a graph-time constant bucket.
            "local": TensorSpec(
                ("batch_size", self.hidden_size), torch.bfloat16
            ),
            "num_valid_tokens": TensorSpec((1,), torch.int32),
        }

    def get_static_output_specs(self, bucket_size: int) -> Dict[str, TensorSpec]:
        return {
            "moe_output": TensorSpec(
                ("batch_size", self.hidden_size), torch.bfloat16
            )
        }

    def _combine_fp32(self, bufs: _K3MoEGraphBuffers) -> None:
        """Combine K=16 routes into the preallocated FP32 graph buffer."""
        reduce_weighted_scatter_fp32(
            bufs.expert_output,
            bufs.topk_pos,
            bufs.all_weights,
            bufs.global_tokens,
            self.latent_size,
            self.top_k,
            bufs.combined,
        )

    def _exchange_deepep(self, bufs, x_latent, topk_idx, topk_weight):
        """Slice 3 (DECODE_CONCURRENCY_PLAN.md): TP all_to_all assembles this
        rank's own rows' full latent from the column slices, DeepEP LL dispatch
        lands them expert-major in the strided Marlin layout, S1/S3 run on the
        received rows, and the LL combine returns the top-k weighted sum
        (fp32 accumulate) of this rank's rows as [lt, k] bf16 -- no 16-rank
        NCCL ring on the decode critical path."""
        lt = bufs.local_tokens
        tp = self.tp_size
        cols = self.latent_cols
        # latent_slice is rank-major [tp*lt, cols] (rank j's rows at
        # [j*lt, (j+1)*lt)). Gather every rank's column slice (tiny: tp x
        # tp*lt x cols) on the TP communicator and keep MY rows of each,
        # side by side in column order -> [lt, k].
        with torch.cuda.device(self.device):
            dist.all_gather_into_tensor(bufs.ll_gathered, x_latent, group=self.tp_group)
        r0 = self.tp_rank * lt
        bufs.ll_send.view(lt, tp, cols).copy_(
            bufs.ll_gathered[:, r0 : r0 + lt, :].permute(1, 0, 2)
        )
        # int32 -> int64; the gate's -1 padding rows stay unrouted. DeepEP
        # reads fp32 weights: the fused gate already wrote local_weights,
        # the eager gate's weights are staged into the same static buffer.
        bufs.ll_topk_idx.copy_(topk_idx)
        if topk_weight is not bufs.local_weights:
            bufs.local_weights.copy_(topk_weight)
        recv_x, recv_count, handle = self.pool.deepep.dispatch(
            bufs.ll_send, bufs.ll_topk_idx
        )
        e = self.num_local_experts
        k = self.latent_size
        mtp = self.pool.ll_max_tokens_padded
        shard = self.resident.shard
        # recv_x [e, world*max_lt, k]: expert i's tokens at rows [i*mtp, i*mtp+count).
        dispatched = recv_x.view(e * mtp, k)
        intermediate = self.pool.ll_intermediate
        expert_output = self.pool.ll_expert_output
        shard.s1_fn(
            dispatched,
            intermediate,
            recv_count,
            self.pool.ll_expert_starts,
            shard.gate_B_ptrs,
            shard.gate_scales_ptrs,
            shard.up_B_ptrs,
            shard.up_scales_ptrs,
            self.pool.ll_s1_C_ptrs,
            self.intermediate_size,
            k,
            bufs.s1_workspace,
            bufs.max_m_tiles,
            mtp,
            e,
            bufs.global_tokens,
        )
        shard.s3_fn(
            intermediate,
            shard.down_B_ptrs,
            self.pool.ll_s3_C_ptrs,
            shard.down_scales_ptrs,
            self.pool.ll_expert_starts,
            recv_count,
            e,
            k,
            self.intermediate_size,
            bufs.s3_workspace,
            e,
            k // 256,
            bufs.max_m_tiles,
        )
        return self.pool.deepep.combine(
            expert_output.view(e, mtp, k),
            bufs.ll_topk_idx,
            bufs.local_weights,
            handle,
            out=bufs.ll_combined,
        )

    def self_check_deepep(self, buckets, *, num_experts: int) -> None:
        """Run the DeepEP and NCCL exchanges on the same synthetic latent
        rows / routing and log the difference (all ranks call this in
        lockstep at graph build; the graph warmup only sees zero inputs)."""
        gen = torch.Generator(device=self.device)
        for bucket in buckets:
            bufs = self.pool.get(int(bucket))
            lt = bufs.local_tokens
            gen.manual_seed(1234 + 7919 * int(bucket) + self.rank)
            bufs.latent_slice.copy_(
                torch.randn(bufs.latent_slice.shape, generator=gen, device=self.device,
                            dtype=torch.float32)
            )
            idx = torch.stack([
                torch.randperm(num_experts, generator=gen, device=self.device)[: self.top_k]
                for _ in range(lt)
            ]).to(torch.int32)
            w = torch.rand((lt, self.top_k), generator=gen, device=self.device, dtype=torch.float32)
            w = w / w.sum(dim=1, keepdim=True)
            bufs.local_indices.copy_(idx)
            bufs.local_weights.copy_(w)
            got = self._exchange_deepep(
                bufs, bufs.latent_slice, bufs.local_indices, bufs.local_weights
            ).float().clone()
            ref = self._exchange_nccl(
                bufs, bufs.latent_slice, bufs.local_indices, bufs.local_weights
            ).float()
            diff = (got - ref).abs()
            logger.info(
                "[K3_DEEPEP_CHECK] rank=%d bucket=%d rows/rank=%d max|d|=%.3e mean|d|=%.3e "
                "ref_max=%.3e ref_mean=%.3e rel=%.3e",
                self.rank, int(bucket), lt, diff.max().item(), diff.mean().item(),
                ref.abs().max().item(), ref.abs().mean().item(),
                (diff.mean() / ref.abs().mean().clamp_min(1e-12)).item(),
            )

    def _exchange_nccl(
        self, bufs, x_latent, topk_idx, topk_weight, *, fused_latent_f32=None
    ):
        """Gather latent and routing, run the resident shard, then combine in fp32.

        Return bf16 rows for the whole TP group with sharded projections or
        for this rank with unsharded projections.
        """
        local_tokens = bufs.local_tokens
        global_tokens = bufs.global_tokens
        # EP collectives are graph-captured on the current decode stream.  The
        # order is identical to ResidentEPMXFP4MoELayer._forward_ep.  The three
        # gathers are submitted inside one NCCL group so they are launched as a
        # single collective batch instead of three: it removes two per-collective
        # launch/handshake costs while each tensor keeps its own native buffer
        # and layout, so no packing or extra copy is introduced.
        resident = getattr(self, "resident", None)
        dispatch_comm = (
            getattr(resident, "_decode_dispatch_comm", None)
            if resident is not None
            else None
        )
        if (
            dispatch_comm is not None
            and dispatch_comm.supports_moe_dispatch_gather
            and bufs.packed_dispatch_in is not None
            and bufs.packed_dispatch_out is not None
            and (not self.latent_sharded or self.world_size == self.tp_size)
        ):
            latent_f32_cols = self.latent_size // 2
            top_k = self.top_k
            packed_in = bufs.packed_dispatch_in
            packed_out = bufs.packed_dispatch_out
            from .moe_dispatch_pack_triton import (
                pack_moe_dispatch_triton,
                supports_moe_dispatch_pack,
                unpack_moe_dispatch_triton,
            )

            use_triton_pack = (
                packed_in.is_cuda
                and supports_moe_dispatch_pack(
                    self.latent_size, top_k, self.tp_size, self.world_size
                )
            )
            if use_triton_pack:
                if fused_latent_f32 is not None and self.latent_sharded:
                    pack_moe_dispatch_triton(
                        fused_latent_f32,
                        topk_idx,
                        topk_weight,
                        packed_in,
                        latent_size=self.latent_size,
                        top_k=top_k,
                        tp_size=self.tp_size,
                        from_fused_sharded=True,
                    )
                else:
                    pack_moe_dispatch_triton(
                        x_latent,
                        topk_idx,
                        topk_weight,
                        packed_in,
                        latent_size=self.latent_size,
                        top_k=top_k,
                        tp_size=self.tp_size,
                        from_fused_sharded=False,
                    )
                dispatch_comm.all_gather_fp32(packed_in, packed_out)
                unpack_moe_dispatch_triton(
                    packed_out,
                    bufs.all_latent,
                    bufs.all_indices,
                    bufs.all_weights,
                    local_tokens=local_tokens,
                    world_size=self.world_size,
                    tp_size=self.tp_size,
                    latent_size=self.latent_size,
                    top_k=top_k,
                    latent_sharded=self.latent_sharded,
                )
            else:
                if fused_latent_f32 is not None and self.latent_sharded:
                    bufs.latent_slice.copy_(fused_latent_f32)
                    x_latent = bufs.latent_slice
                packed_in[:, :latent_f32_cols].copy_(
                    x_latent.view(torch.float32).view(local_tokens, latent_f32_cols)
                )
                packed_in[:, latent_f32_cols : latent_f32_cols + top_k].copy_(
                    topk_idx.view(torch.float32)
                )
                packed_in[:, latent_f32_cols + top_k :].copy_(topk_weight)
                dispatch_comm.all_gather_fp32(packed_in, packed_out)
                bufs.all_indices.copy_(
                    packed_out[:, latent_f32_cols : latent_f32_cols + top_k].view(torch.int32)
                )
                bufs.all_weights.copy_(packed_out[:, latent_f32_cols + top_k :])
                if self.latent_sharded:
                    src = (
                        packed_out.view(self.world_size, local_tokens, -1)[:, :, :latent_f32_cols]
                        .view(torch.bfloat16)
                        .view(self.world_size, local_tokens, self.tp_size, self.latent_cols)
                    )
                    bufs.all_latent.view(
                        local_tokens, self.tp_size, self.tp_size, self.latent_cols
                    ).copy_(src.permute(1, 2, 0, 3))
                else:
                    bufs.all_latent.copy_(packed_out[:, :latent_f32_cols].view(torch.bfloat16))
        else:
            with self.resident.comm.change_state(enable=True):
                self.resident.comm.group_start()
                self.resident.comm.all_gather(
                    bufs.gathered_slices if self.latent_sharded else bufs.all_latent, x_latent
                )
                self.resident.comm.all_gather(bufs.all_indices, topk_idx)
                self.resident.comm.all_gather(bufs.all_weights, topk_weight)
                self.resident.comm.group_end()
            if self.latent_sharded:
                # [world, tp*lt, cols] rank-major -> node n's rank-major rows with
                # the tp column slices side by side == today's [world*lt, k].
                nodes = self.world_size // self.tp_size
                g = bufs.gathered_slices.view(nodes, self.tp_size, self.tp_size * local_tokens, self.latent_cols)
                bufs.all_latent.view(nodes, self.tp_size * local_tokens, self.tp_size, self.latent_cols).copy_(
                    g.permute(0, 2, 1, 3)
                )

        if self.decode_impl != "marlin":
            # Fused trtllm-gen path: one kernel call covers dispatch +
            # S1(SiTU) + S3 + weighted top-k combine over the EP-gathered
            # rows (-1 ids are the runner's documented inactive slots, so
            # the padding-masked routing feeds it unchanged). The runner
            # already emits contiguous BF16 partials, so reduce directly in
            # BF16 (halves NVLink payload and drops both BF16<->FP32 casts;
            # on Blackwell NVLS mixed_comm reduces BF16 with FP32
            # accumulation, bit-identical to FP32 AR + BF16 cast).
            fused = self.resident.shard.run_fused(
                bufs.all_latent, bufs.all_indices, bufs.all_weights
            )
            if fused.dtype == torch.bfloat16 and fused.is_contiguous():
                if self.latent_sharded:
                    return self.resident._reduce_sharded_latent(
                        fused, bufs.local_tokens
                    )
                if bufs.local_combined_bf16 is not None:
                    with self.resident.comm.change_state(enable=True):
                        self.resident.comm.reduce_scatter(
                            bufs.local_combined_bf16,
                            fused,
                            op=dist.ReduceOp.SUM,
                        )
                    return bufs.local_combined_bf16
            bufs.combined.copy_(fused)
            return self._reduce_nccl_combine(bufs)

        expert_counts, topk_pos = dispatch_scatter_3d(
            bufs.all_latent,
            bufs.all_indices,
            bufs.dispatched,
            self.expert_start,
            self.num_local_experts,
            bufs.max_tokens_padded,
            bufs.expert_counts,
            bufs.expert_counters,
            bufs.topk_pos,
        )

        # The resident layer's weight pointers and K3 SiTU kernel are reused;
        # only the activation/metadata storage is graph-owned and static.
        shard = self.resident.shard
        shard.s1_fn(
            bufs.dispatched,
            bufs.intermediate,
            expert_counts,
            bufs.expert_starts,
            shard.gate_B_ptrs,
            shard.gate_scales_ptrs,
            shard.up_B_ptrs,
            shard.up_scales_ptrs,
            bufs.s1_C_ptrs,
            self.intermediate_size,
            self.latent_size,
            bufs.s1_workspace,
            bufs.max_m_tiles,
            bufs.max_tokens_padded,
            self.num_local_experts,
            global_tokens,
        )
        shard.s3_fn(
            bufs.intermediate,
            shard.down_B_ptrs,
            bufs.s3_C_ptrs,
            shard.down_scales_ptrs,
            bufs.expert_starts,
            expert_counts,
            self.num_local_experts,
            self.latent_size,
            self.intermediate_size,
            bufs.s3_workspace,
            self.num_local_experts,
            self.latent_size // 256,
            bufs.max_m_tiles,
        )
        self._combine_fp32(bufs)
        return self._reduce_nccl_combine(bufs)

    def _reduce_nccl_combine(self, bufs):
        if self.latent_sharded:
            group_latent = self.resident._reduce_sharded_latent(
                bufs.combined, bufs.local_tokens
            )
            return group_latent.to(torch.bfloat16)

        with self.resident.comm.change_state(enable=True):
            self.resident.comm.reduce_scatter(
                bufs.local_combined,
                bufs.combined,
                op=dist.ReduceOp.SUM,
            )

        return bufs.local_combined.to(torch.bfloat16)

    def _forward_replicated_single_node(
        self,
        *,
        padded: torch.Tensor,
        num_valid_tokens: torch.Tensor,
        bufs: _K3MoEGraphBuffers,
        defer_output_gather: bool = False,
        defer_shared_wait: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Replicated rows with an overlapped shared sum and column gather.

        Unsharded projections retain the combined latent/shared reduction.
        """
        bucket = int(padded.shape[0])
        ar_buf = bufs.combined_ar_buf
        ar_flat = ar_buf.view(-1)
        routed_slice = ar_flat[: bucket * self.latent_size].view(
            bucket, self.latent_size
        )
        shared_slice = ar_flat[bucket * self.latent_size :].view(
            bucket, self.hidden_size
        )
        shared = self.moe.shared_experts
        current_stream = (
            torch.cuda.current_stream(device=self.device)
            if self.shared_stream is not None or getattr(self, "router_stream", None) is not None
            else None
        )
        shared_waited = False

        def _wait_shared():
            nonlocal shared_waited
            if self.shared_stream is not None and not shared_waited:
                current_stream.wait_stream(self.shared_stream)
                shared_waited = True

        def _reduce_shared():
            if self.latent_sharded:
                if use_nvls_shared_ar:
                    # Zero dynamic shared memory allows overlap with local GEMMs.
                    if use_gpu_shared_sync:
                        self.moe_ipc.all_reduce_bf16(
                            shared_slice, bufs.shared_ar_out, max_ctas=shared_ar_max_ctas,
                            signal_shared_done=True,
                        )
                    else:
                        self.moe_ipc.all_reduce_bf16(
                            shared_slice, bufs.shared_ar_out, max_ctas=shared_ar_max_ctas,
                        )
                else:
                    result = _reduce_fused_moe_tp_output(self.moe, shared_slice, self.tp_group)
                    # mixed_comm may return pooled storage reused by the routed sum.
                    if result.data_ptr() != bufs.shared_ar_out.data_ptr():
                        bufs.shared_ar_out.copy_(result)

        routed_runner = None
        da_ctx = None
        front_on_router = False
        front_waited = False

        def _wait_front():
            nonlocal front_waited
            if front_on_router and not front_waited:
                current_stream.wait_event(self._front_done_event)
                front_waited = True

        use_native_bucket = (
            self.split_native_route
            and self.resident.shard.uses_bg_sm100_for_tokens(bucket)
        )
        up_weight = self.resident.up_proj.weight if self.latent_sharded else None
        use_up_gemv = (
            self.latent_sharded
            and use_native_bucket
            and getattr(self.moe_ipc, "has_nvls_multicast", False)
            and not defer_output_gather
            and bucket <= 2
            and up_weight.shape[1] == 3584
            and up_weight.shape[0] % 8 == 0
            and 0 < up_weight.shape[0] <= 1024
        )
        has_nvls_ipc = self.moe_ipc is not None and getattr(self.moe_ipc, "has_nvls_multicast", False)
        use_nvls_shared_ar = has_nvls_ipc
        co_res_ctas = 0
        shared_ar_max_ctas = 0
        if (
            self.shared_stream is not None
            and self.latent_sharded
            and use_native_bucket
            and use_nvls_shared_ar
        ):
            # Reserve matching SMs whenever two-shot or co-resident shared AR
            # needs concurrent progress during run_routed_gemm, while capping
            # shared_ar_max_ctas so finalize_grid + shared_ar_max_ctas stays
            # strictly within the SM count.
            if bucket > 256:
                co_res_ctas = 6
                shared_ar_max_ctas = 6
            elif bucket <= 4:
                co_res_ctas = 16
                shared_ar_max_ctas = 16
            elif bucket <= 8:
                co_res_ctas = 0
                shared_ar_max_ctas = 12
            elif bucket <= 16:
                co_res_ctas = 0
                shared_ar_max_ctas = 12
            elif bucket <= 24:
                co_res_ctas = 0
                shared_ar_max_ctas = 12
            elif bucket <= 32:
                co_res_ctas = 0
                shared_ar_max_ctas = 4
            elif bucket <= 64:
                co_res_ctas = 0
                shared_ar_max_ctas = 8
            elif bucket <= 128:
                co_res_ctas = 0
                shared_ar_max_ctas = 8
            else:
                co_res_ctas = 0
                shared_ar_max_ctas = 16
        use_prequantized = (
            self.fused_front is not None
            and self.fused_front_has_shared
            and self.fused_gate_mxfp8
            and bufs.latent_q is not None
            and bufs.latent_sf is not None
        )
        use_gpu_shared_sync = (
            defer_shared_wait
            and bucket <= 128
            and self.shared_stream is not None
            and self.latent_sharded
            and use_native_bucket
            and use_nvls_shared_ar
            and not use_up_gemv
            and not defer_output_gather
            and use_prequantized
            and getattr(self, "fast_moe_decode_ops", False)
            and self.moe_ipc is not None
        )
        if self.fused_front is not None and self.fused_front_has_shared:
            if use_prequantized:
                from batchgen.ops.gemm.small_m_bf16 import small_m_bf16_linear

                front_n = int(self.fused_front.shape[0])
                front_buf = (
                    bufs.front_out[:, :front_n]
                    if (
                        bufs.front_out is not None
                        and bufs.front_out.shape[1] >= front_n
                        and front_n == bufs.front_out.shape[1]
                    )
                    else (
                        bufs.front_out.view(-1)[: bucket * front_n].view(bucket, front_n)
                        if bufs.front_out is not None and bufs.front_out.numel() >= bucket * front_n
                        else None
                    )
                )
                front_out = small_m_bf16_linear(padded, self.fused_front, out=front_buf)
                front_is_static = front_buf is not None and front_out.data_ptr() == front_buf.data_ptr()
            else:
                front_out = torch.mm(
                    padded, self.fused_front.t(), out_dtype=torch.float32
                )
                front_is_static = False
            shared_off = self.num_experts + self.latent_cols

            def _run_shared_compute():
                act_fn = shared.act_fn
                shared_in = front_out[:, shared_off:]
                if (
                    shared_in.is_cuda
                    and shared_in.dtype == torch.bfloat16
                    and bufs.shared_act_bf16 is not None
                    and getattr(self, "fast_moe_decode_ops", False)
                ):
                    act = situ_and_mul_pdl_cuda(
                        shared_in,
                        float(act_fn.beta),
                        act_fn.linear_beta,
                        out=bufs.shared_act_bf16,
                    )
                elif shared_in.is_cuda and bufs.shared_act_bf16 is not None:
                    from .situ_triton import (
                        situ_and_mul_triton,
                        situ_triton_available,
                    )

                    if situ_triton_available():
                        act = situ_and_mul_triton(
                            shared_in,
                            float(act_fn.beta),
                            act_fn.linear_beta,
                            out=bufs.shared_act_bf16,
                        )
                    else:
                        act = act_fn(shared_in.to(torch.bfloat16))
                else:
                    act = act_fn(shared_in.to(torch.bfloat16))
                from batchgen.ops.gemm.small_m_bf16 import small_m_bf16_linear

                small_m_bf16_linear(act, shared.down_proj.weight, out=shared_slice)

            use_decoupled_fast = (
                use_prequantized
                and self.latent_sharded
                and getattr(self, "fast_moe_decode_ops", False)
            )
            # Hide front quant+gather on the router stream for small-to-mid
            # buckets (B<=128) so gate_sigmoid_topk + route_kernel keep direct
            # PDL overlap from front_out on main_stream.
            front_on_router = (
                use_decoupled_fast
                and use_native_bucket
                and bucket <= 128
                and self.moe_ipc is not None
                and self.router_stream is not None
            )
            if self.shared_stream is not None:
                if not front_is_static:
                    front_out.record_stream(self.shared_stream)
                # Capture only the front GEMM dependency, before main-stream
                # routing, so shared compute can overlap both routing and front.
                self.shared_stream.wait_stream(current_stream)

            if use_decoupled_fast:
                shard = self.resident.shard
                if not use_native_bucket and hasattr(shard, "get_or_prepare_da_routing_context"):
                    da_ctx = shard.get_or_prepare_da_routing_context(
                        bufs.latent_q, bufs.latent_sf, bufs.all_indices, bufs.all_weights,
                        out=routed_slice,
                    )
                    if self.split_native_route and da_ctx is None:
                        raise RuntimeError(
                            f"bg_sm100 bucket {bucket} requires prepared TRTLLM DA routing"
                        )
                gate = self.moe.gate
                if self.router_stream is not None:
                    if not front_is_static:
                        front_out.record_stream(self.router_stream)
                    self.router_stream.wait_stream(current_stream)
                route_stream = current_stream if front_on_router else self.router_stream
                with torch.cuda.stream(route_stream):
                    gate_sigmoid_topk_bf16_bitonic_cuda(
                        front_out[:, : self.num_experts],
                        gate.e_score_correction_bias,
                        k=self.top_k,
                        routed_scaling_factor=float(gate.routed_scaling_factor),
                        topk_indices=bufs.all_indices,
                        topk_weights=bufs.all_weights,
                        num_valid_tokens=num_valid_tokens,
                    )
                    if use_native_bucket:
                        routed_runner = shard.route_native(bufs.all_indices)
                    elif da_ctx is not None:
                        build_trtllm_moe_routing_metadata_pdl_cuda(
                            bufs.all_indices, bufs.all_weights, da_ctx.slot,
                            local_expert_offset=self.expert_start,
                            num_local_experts=self.num_local_experts,
                            num_experts=self.num_experts,
                        )
                    if self.router_stream is not None and not front_on_router:
                        self._router_done_event.record(self.router_stream)

            gathered_latent_bf16 = None
            if self.moe_ipc is not None:
                front_stream = self.router_stream if front_on_router else current_stream
                with torch.cuda.stream(front_stream):
                    self.moe_ipc.front_mxfp8_quant_allgather(
                        front_out[:, self.num_experts : shared_off], num_valid_tokens,
                        bufs.latent_q, bufs.latent_sf,
                    )
                    if front_on_router:
                        self._front_done_event.record(self.router_stream)
            elif self.latent_sharded:
                latent_slice = front_out[:, self.num_experts : shared_off]
                if latent_slice.dtype != torch.bfloat16:
                    latent_slice = latent_slice.to(torch.bfloat16)
                dispatch_comm = getattr(self.resident, "_decode_dispatch_comm", None)
                if (
                    dispatch_comm is not None
                    and dispatch_comm.supports_moe_dispatch_gather
                    and bufs.latent_ag_in is not None
                    and bufs.latent_ag_out is not None
                ):
                    if bucket == 1 and latent_slice.is_contiguous():
                        ag_in = latent_slice.view(torch.float32)
                    else:
                        ag_in = bufs.latent_ag_in
                        dst = ag_in.view(torch.bfloat16)
                        if (
                            front_out.dtype == torch.bfloat16
                            and front_out.is_cuda
                            and front_out.dim() == 2
                            and front_out.stride(1) == 1
                            and self.num_experts % 8 == 0
                            and self.latent_cols % 8 == 0
                            and front_out.stride(0) % 8 == 0
                            and front_out.data_ptr() % 16 == 0
                            and dst.data_ptr() % 16 == 0
                            and has_extract_strided_bf16_pdl()
                        ):
                            extract_strided_bf16_pdl_cuda(front_out, dst, col_offset=self.num_experts)
                        else:
                            dst.copy_(latent_slice)
                    dispatch_comm.all_gather_fp32(ag_in, bufs.latent_ag_out)
                    gathered_latent_bf16 = bufs.latent_ag_out.view(
                        torch.bfloat16
                    ).view(self.tp_size, bucket, self.latent_cols)
                else:
                    ag_buf = bufs.latent_ag_out.view(torch.bfloat16).view(
                        self.tp_size, bucket, self.latent_cols
                    )
                    dist.all_gather_into_tensor(
                        ag_buf, latent_slice.contiguous(), group=self.tp_group
                    )
                    gathered_latent_bf16 = ag_buf

            front_collective = self.moe_ipc is not None or self.latent_sharded
            if self.shared_stream is not None:
                if front_collective and not front_on_router:
                    self._front_done_event.record(current_stream)
                with torch.cuda.stream(self.shared_stream):
                    _run_shared_compute()
                    # Independent NVLS IPC workspaces (ws.front vs ws.ar) do not
                    # share communicator ordering constraints with the front
                    # collective; keep the event wait only for non-NVLS paths.
                    if front_collective and not use_nvls_shared_ar:
                        self.shared_stream.wait_event(self._front_done_event)
                    # Every rank keeps the same per-stream collective order.
                    # CTA-capped NVLS finalize overlaps this independent sum;
                    # the main stream joins shared work before column gather.
                    _reduce_shared()
            else:
                _run_shared_compute()
                _wait_front()
                _reduce_shared()

            if use_decoupled_fast:
                if self.moe_ipc is None:
                    mxfp8_quant_gathered_bf16_cuda(
                        gathered_latent_bf16,
                        num_valid_tokens=num_valid_tokens,
                        latent_q_out=bufs.latent_q,
                        latent_sf_out=bufs.latent_sf,
                    )
                if self.router_stream is not None and not front_on_router:
                    current_stream.wait_event(self._router_done_event)
                topk_idx = bufs.all_indices
                topk_weight = bufs.all_weights
            elif use_prequantized:
                gate = self.moe.gate
                gate_sigmoid_topk_mxfp8_bf16_cuda(
                    front_out[:, : self.num_experts],
                    gate.e_score_correction_bias,
                    k=self.top_k,
                    routed_scaling_factor=float(gate.routed_scaling_factor),
                    topk_indices=bufs.all_indices,
                    topk_weights=bufs.all_weights,
                    num_valid_tokens=num_valid_tokens,
                    latent_q_out=bufs.latent_q,
                    latent_sf_out=bufs.latent_sf,
                    latent_offset=self.num_experts,
                    latent_gathered_bf16=gathered_latent_bf16,
                )
                topk_idx = bufs.all_indices
                topk_weight = bufs.all_weights
            elif self.fused_gate_kernel and not self.latent_sharded:
                gate = self.moe.gate
                # gate_sigmoid_topk_cuda runs the 4-warp PDL register-resident
                # warp router + parallel vectorized latent cast in one launch
                # for every E <= 1024.
                gate_sigmoid_topk_cuda(
                    front_out[:, : self.num_experts],
                    gate.e_score_correction_bias,
                    k=self.top_k,
                    routed_scaling_factor=float(gate.routed_scaling_factor),
                    topk_indices=bufs.all_indices,
                    topk_weights=bufs.all_weights,
                    num_valid_tokens=num_valid_tokens,
                    latent_out=bufs.all_latent,
                    latent_offset=self.num_experts,
                )
                topk_idx = bufs.all_indices
                topk_weight = bufs.all_weights
            else:
                router_logits = front_out[:, : self.num_experts]
                if gathered_latent_bf16 is not None:
                    bufs.all_latent.view(bucket, self.tp_size, self.latent_cols).copy_(
                        gathered_latent_bf16.transpose(0, 1)
                    )
                else:
                    bufs.all_latent.copy_(front_out[:, self.num_experts : shared_off])
                gate_out = self.moe.gate.select_experts(router_logits)
                valid_rows = (
                    torch.arange(bucket, dtype=torch.int32, device=padded.device)
                    < num_valid_tokens.reshape(1)
                )
                topk_idx = torch.where(
                    valid_rows.unsqueeze(1),
                    gate_out[0].reshape(bucket, -1).to(torch.int32),
                    torch.full(
                        (bucket, self.top_k), -1, dtype=torch.int32, device=padded.device
                    ),
                )
                topk_weight = torch.where(
                    valid_rows.unsqueeze(1),
                    gate_out[1].reshape(bucket, -1),
                    torch.zeros(
                        (bucket, self.top_k), dtype=torch.float32, device=padded.device
                    ),
                )
        else:
            if self.shared_stream is not None:
                self.shared_stream.wait_stream(current_stream)
                with torch.cuda.stream(self.shared_stream):
                    shared_slice.copy_(shared._ffn(padded))
                    _reduce_shared()
            else:
                shared_slice.copy_(shared._ffn(padded))
                _reduce_shared()
            gate_out = self.moe.gate(padded.view(bucket, 1, self.hidden_size))
            valid_rows = (
                torch.arange(bucket, dtype=torch.int32, device=padded.device)
                < num_valid_tokens.reshape(1)
            )
            topk_idx = torch.where(
                valid_rows.unsqueeze(1),
                gate_out[0].reshape(bucket, -1).to(torch.int32),
                torch.full(
                    (bucket, self.top_k), -1, dtype=torch.int32, device=padded.device
                ),
            )
            topk_weight = torch.where(
                valid_rows.unsqueeze(1),
                gate_out[1].reshape(bucket, -1),
                torch.zeros(
                    (bucket, self.top_k), dtype=torch.float32, device=padded.device
                ),
            )
            if self.latent_sharded:
                from .moe_tp_reshard import all_gather_columns

                _wait_shared()
                all_gather_columns(
                    self.resident.down_proj(padded), self.tp_size, self.tp_group,
                    out=bufs.all_latent, gathered=bufs.latent_ag_out.view(torch.bfloat16),
                )
            else:
                bufs.all_latent.copy_(self.resident.down_proj(padded))

        if routed_runner is not None:
            if self.moe_ipc is not None:
                norm = self.resident.norm
                trigger_after_push = bucket <= 256 and getattr(self.moe_ipc, "has_nvls_multicast", False)
                if hasattr(routed_runner, "run_routed_gemm") and hasattr(routed_runner, "finalize_routed"):
                    _wait_front()
                    routed_runner.run_routed_gemm(
                        bufs.latent_q, bufs.latent_sf, topk_idx, topk_weight,
                        reserve_sms=co_res_ctas,
                    )
                    overlap_finalize = (
                        shared_ar_max_ctas > 0
                        and 1 <= bucket <= 256
                        and getattr(self.moe_ipc, "has_nvls_multicast", False)
                    )
                    # Shared all-reduce and routed finalize use disjoint buffers and
                    # counters, with room for both grids to remain resident.
                    if not overlap_finalize:
                        _wait_shared()
                    routed_runner.finalize_routed(
                        topk_idx, topk_weight, bufs.all_latent,
                        ipc=self.moe_ipc, norm=norm.weight,
                        eps=float(getattr(norm, "variance_epsilon", 1e-6)),
                        trigger_after_push=trigger_after_push,
                    )
                else:
                    _wait_shared()
                    _wait_front()
                    routed_runner.run_routed(
                        bufs.latent_q, bufs.latent_sf, topk_idx, topk_weight, bufs.all_latent,
                        ipc=self.moe_ipc, norm=norm.weight,
                        eps=float(getattr(norm, "variance_epsilon", 1e-6)),
                        trigger_after_push=trigger_after_push,
                    )
            else:
                routed_runner.run_routed(bufs.latent_q, bufs.latent_sf, topk_idx, topk_weight, routed_slice)
        elif da_ctx is not None:
            self.resident.shard.run_fused_prequantized_with_routing_metadata(
                bufs.latent_q, bufs.latent_sf, topk_idx, topk_weight,
                da_context=da_ctx, out=routed_slice,
            )
        elif use_prequantized:
            self.resident.shard.run_fused_prequantized(
                bufs.latent_q, bufs.latent_sf, topk_idx, topk_weight, out=routed_slice
            )
        else:
            self.resident.shard.run_fused(
                bufs.all_latent, topk_idx, topk_weight, out=routed_slice
            )

        if self.latent_sharded:
            from batchgen.ops.gemm.small_m_bf16 import small_m_bf16_linear

            from .moe_tp_reshard import all_gather_columns

            if routed_runner is not None and self.moe_ipc is not None:
                routed_norm = bufs.all_latent
            else:
                # Retire shared mixed_comm before reusing it on the main stream.
                _wait_shared()
                routed_latent = _reduce_fused_moe_tp_output(
                    self.moe, routed_slice, self.tp_group
                )
                routed_norm = (
                    self.resident.norm(routed_latent)
                    if self.resident.norm is not None else routed_latent
                )
            if use_up_gemv:
                self.moe_ipc.up_proj_gemv_push_bf16(routed_norm, up_weight)
                _wait_shared()
                self.moe_ipc.allgather_add_bf16_recv(
                    bufs.shared_ar_out, bufs.moe_out, int(up_weight.shape[0]),
                )
                return {"moe_output": bufs.moe_out}
            up_local = small_m_bf16_linear(
                routed_norm, self.resident.up_proj.weight, out=bufs.up_local
            )
            if not use_gpu_shared_sync:
                _wait_shared()
            if defer_output_gather:
                return {"up_local": up_local, "shared_ar_out": bufs.shared_ar_out}
            if self.moe_ipc is not None:
                if use_gpu_shared_sync:
                    self.moe_ipc.allgather_add_bf16(
                        up_local, bufs.shared_ar_out, bufs.moe_out, wait_shared_done=True
                    )
                else:
                    self.moe_ipc.allgather_add_bf16(up_local, bufs.shared_ar_out, bufs.moe_out)
            else:
                all_gather_columns(
                    up_local, self.tp_size, self.tp_group,
                    out=bufs.moe_out, gathered=shared_slice,
                )
                bufs.moe_out.add_(bufs.shared_ar_out)
            return {"moe_output": bufs.moe_out}

        if self.shared_stream is not None:
            current_stream.wait_stream(self.shared_stream)

        with torch.cuda.device(self.device) if self.device.type == "cuda" else _null_ctx():
            ar_out = _reduce_fused_moe_tp_output(self.moe, ar_buf, self.tp_group)

        out_flat = ar_out.view(-1)
        routed_latent = out_flat[: bucket * self.latent_size].view(
            bucket, self.latent_size
        )
        shared_out = out_flat[bucket * self.latent_size :].view(
            bucket, self.hidden_size
        )
        if self.resident.norm is not None:
            routed_latent = self.resident.norm(routed_latent)
        from batchgen.ops.gemm.small_m_bf16 import (
            small_m_bf16_linear,
            use_small_m_bf16,
        )

        up_weight = self.resident.up_proj.weight
        if (
            routed_latent.is_cuda
            and routed_latent.dtype == torch.bfloat16
            and up_weight.dtype == torch.bfloat16
            and use_small_m_bf16(
                bucket, self.hidden_size, self.latent_size, routed_latent.device
            )
        ):
            up_out = small_m_bf16_linear(routed_latent, up_weight)
            return {"moe_output": up_out, "moe_shared_output": shared_out}
        # In-place into shared_out avoids torch.addmm's out-of-place clone
        # (92 memcpy32_post launches/step). shared_out is dead after the next
        # layer's AttnRes consumes moe_output, before combined_ar_buf is reused.
        moe_output = shared_out.addmm_(routed_latent, up_weight.t())
        return {"moe_output": moe_output}

    def forward(
        self,
        *,
        padded: torch.Tensor,
        local: torch.Tensor,
        num_valid_tokens: torch.Tensor,
        defer_output_gather: bool = False,
        defer_shared_wait: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if defer_output_gather and not (
            self.replicated_single_node and self.latent_sharded
            and getattr(self.moe_ipc, "has_nvls_multicast", False)
        ):
            raise ValueError("deferred output gather requires replicated latent-sharded NVLS MoE")
        bucket = int(padded.shape[0])
        bufs = self.pool.get(bucket)
        if getattr(self, "replicated_single_node", False):
            return self._forward_replicated_single_node(
                padded=padded,
                num_valid_tokens=num_valid_tokens,
                bufs=bufs,
                defer_output_gather=defer_output_gather,
                defer_shared_wait=defer_shared_wait,
            )
        local_tokens = bufs.local_tokens
        local = local[:local_tokens]

        # The shared expert depends only on the replicated TP-group input.  It
        # is independent of routing, so launch it before the current stream's
        # router/down projection rather than after it.  This matches the
        # overlap schedule used by SGLang: the current stream can then run the
        # entire routed front and EP path while the auxiliary stream computes
        # the shared partial.  The wait below still keeps the merged TP
        # reduction ordered after the shared result.
        shared_partial = None
        current_stream = None
        if self.shared_stream is not None:
            current_stream = torch.cuda.current_stream(device=self.device)
            self.shared_stream.wait_stream(current_stream)
            with torch.cuda.stream(self.shared_stream):
                shared_partial = self.moe.shared_experts._ffn(padded)

        # Router/down-projection are executed once per distinct local row.  The
        # graph input is already zero padded to the full TP-group bucket.  Both
        # read the same rows from the same activation, so when their weights are
        # fused into one slab a single BF16-in/FP32-out GEMM replaces the two
        # skinny launches; the router half stays FP32 for sigmoid/top-k.  The
        # BF16-input GEMM can differ from the eager FP32-input GEMM on near-tie
        # logits, so graph-vs-eager routing parity remains a remote gate.
        x_latent = None
        fused_latent_f32 = None
        gate_out = None
        topk_idx = None
        use_deepep = self.pool.deepep is not None
        resident = getattr(self, "resident", None)
        dispatch_comm = (
            getattr(resident, "_decode_dispatch_comm", None)
            if resident is not None
            else None
        )
        can_fuse_sharded_pack = (
            self.latent_sharded
            and not use_deepep
            and dispatch_comm is not None
            and dispatch_comm.supports_moe_dispatch_gather
            and bufs.packed_dispatch_in is not None
            and bufs.packed_dispatch_out is not None
            and self.world_size == self.tp_size
        )
        if self.fused_front is not None:
            # Sharded: the slab's latent half is this rank's column slice, so
            # the front GEMM runs over ALL group rows (``padded``); the router
            # half of this rank's own rows [tp_rank*lt, (tp_rank+1)*lt) feeds
            # the gate exactly as before (rank-major group order == the padded
            # order because every bucket is a multiple of the TP size).
            front_in = padded if self.latent_sharded else local
            fused_out = torch.mm(
                front_in, self.fused_front.t(), out_dtype=torch.float32
            )
            if self.latent_sharded:
                if can_fuse_sharded_pack:
                    fused_latent_f32 = fused_out[:, self.num_experts:]
                else:
                    bufs.latent_slice.copy_(fused_out[:, self.num_experts:])
                row0 = self.tp_rank * local_tokens
                fused_out = fused_out[row0 : row0 + local_tokens]
            if self.fused_gate_kernel:
                # One kernel does sigmoid + top-16 + renormalize + scale and
                # writes straight into the int32/FP32 EP gather sources.  It
                # reads the router half in place (a strided view of the fused
                # GEMM output) and applies the balanced-split padding mask from
                # the device-resident scalar, so the graph carries no dtype cast
                # and no ``torch.where`` after the gate.  The same kernel also
                # casts the latent half of those rows into the preallocated BF16
                # gather source, replacing the separate strided copy; padding
                # rows come out zero exactly as the zero-input GEMM made them.
                gate = self.moe.gate
                if self.latent_sharded and self.num_experts <= GATE_SIGMOID_TOPK_WARP_MAX_EXPERTS:
                    gate_sigmoid_topk_warp_cuda(
                        fused_out[:, : self.num_experts],
                        gate.e_score_correction_bias,
                        k=self.top_k,
                        routed_scaling_factor=float(gate.routed_scaling_factor),
                        topk_indices=bufs.local_indices,
                        topk_weights=bufs.local_weights,
                        num_valid_tokens=num_valid_tokens,
                    )
                else:
                    gate_sigmoid_topk_cuda(
                        fused_out[:, : self.num_experts],
                        gate.e_score_correction_bias,
                        k=self.top_k,
                        routed_scaling_factor=float(gate.routed_scaling_factor),
                        topk_indices=bufs.local_indices,
                        topk_weights=bufs.local_weights,
                        num_valid_tokens=num_valid_tokens,
                        latent_out=None if self.latent_sharded else bufs.local_latent,
                        latent_offset=None if self.latent_sharded else self.num_experts,
                    )
                topk_idx = bufs.local_indices
                topk_weight = bufs.local_weights
                x_latent = bufs.latent_slice if self.latent_sharded else bufs.local_latent
            else:
                router_logits, latent = split_fused_front(fused_out, self.num_experts)
                x_latent = bufs.latent_slice if self.latent_sharded else latent.contiguous()
                gate_out = self.moe.gate.select_experts(router_logits)
        else:
            gate_out = self.moe.gate(local.view(local_tokens, 1, self.hidden_size))

        if topk_idx is None:
            # The graph always executes the fixed local-token shape.  Mask the
            # balanced-split padding before the EP all-gathers so zero rows do
            # not turn into real routed assignments (the router's zero-input
            # bias can otherwise select experts and waste grouped-GEMM work).
            # The scalar is a graph input refreshed once per replay and may
            # differ by TP rank.
            valid_rows = torch.arange(
                local_tokens, dtype=torch.int32, device=local.device
            ) < num_valid_tokens.reshape(1)
            # KimiMoEGate flattens its input internally and returns [T, K].
            # Keep this explicit because a wrapper may preserve the singleton
            # sequence dimension; the static EP gather buffers are always
            # two-dimensional.
            topk_idx = gate_out[0].reshape(local_tokens, -1).to(torch.int32)
            topk_weight = gate_out[1].reshape(local_tokens, -1)
            topk_idx = torch.where(
                valid_rows.unsqueeze(1), topk_idx, torch.full_like(topk_idx, -1)
            )
            topk_weight = torch.where(
                valid_rows.unsqueeze(1), topk_weight, torch.zeros_like(topk_weight)
            )

        if x_latent is None:
            if self.latent_sharded:
                bufs.latent_slice.copy_(self.resident.down_proj(padded))
                x_latent = bufs.latent_slice
            else:
                x_latent = self.resident.down_proj(local).reshape(
                    local_tokens, self.latent_size
                ).contiguous()

        if use_deepep:
            routed_latent = self._exchange_deepep(bufs, x_latent, topk_idx, topk_weight)
        else:
            routed_latent = self._exchange_nccl(
                bufs, x_latent, topk_idx, topk_weight,
                fused_latent_f32=fused_latent_f32,
            )
        if self.resident.norm is not None:
            routed_latent = self.resident.norm(routed_latent)
        if self.latent_sharded and use_deepep:
            # DeepEP combines into this rank's own rows.
            with torch.cuda.device(self.device):
                dist.all_gather_into_tensor(
                    bufs.group_latent, routed_latent, group=self.tp_group
                )
            routed_latent = bufs.group_latent
        local_output = self.resident.up_proj(routed_latent)

        if shared_partial is None:
            # CPU contract path, and the defensive fallback for a non-CUDA
            # device, run the same body synchronously on the current stream.
            shared_partial = self.moe.shared_experts._ffn(padded)
        else:
            # ``_ffn`` carries no collective, so this only orders the auxiliary
            # stream's local GEMMs before the fold and the TP reduction below.
            current_stream.wait_stream(self.shared_stream)

        if self.latent_sharded:
            from .moe_tp_reshard import all_gather_columns

            shared_out = _reduce_fused_moe_tp_output(self.moe, shared_partial, self.tp_group)
            if shared_out.data_ptr() != bufs.shared_ar_out.data_ptr():
                bufs.shared_ar_out.copy_(shared_out)
            all_gather_columns(
                local_output, self.tp_size, self.tp_group,
                out=bufs.moe_out, gathered=shared_partial,
            )
            bufs.moe_out.add_(bufs.shared_ar_out)
            return {"moe_output": bufs.moe_out}
        # Unsharded projections own disjoint token rows; fold those rows into
        # the shared partial before the TP sum.
        start = self.tp_rank * local_tokens
        shared_partial[start : start + local_tokens].add_(local_output)
        with torch.cuda.device(self.device):
            shared_partial = _reduce_fused_moe_tp_output(
                self.moe, shared_partial, self.tp_group
            )
        return {"moe_output": shared_partial}


__all__ = [
    "K3MoEGraphBufferPool",
    "K3MoEGraphSegment",
    "fuse_router_and_down_proj",
    "fuse_router_down_and_shared_gate_up",
    "fused_gate_kernel_eligible",
    "k3_moe_graph_buckets",
    "split_fused_front",
]


class _null_ctx:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False
