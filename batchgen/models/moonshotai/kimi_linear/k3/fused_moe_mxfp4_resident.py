# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                         #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
# ---------------------------------------------------------------------------- #

"""Resident EP/TP MoE for Kimi-K3 MXFP4 LatentMoE.

Blackwell uses shuffled native FP4 shards for prefill and decode. Prefill
chunks gathered rows at the runner limit before one collective. The following
Marlin dataflow applies to Hopper EP only.

Resident companion to the STREAMED MXFP4-LatentMoE path
(``kimi_linear/serving_modules.py::moe_forward_serving``). Each rank repacks the
MXFP4 weights of its EP shard into marlin tile order ONCE at load — the packed
E2M1 nibbles + E8M0 scales the streamed path repacks EVERY forward
(``k3/mxfp4_expert.py::K3MXFP4Projection.marlin`` -> ``repack_mxfp4_to_marlin_device``,
MEASURED ~1068 us/expert) — and then computes every decode step from HBM with no
per-step repack and (M3.1b) no per-step H2D.

Latent dataflow, EXACTLY the streamed oracle's op order (the resident layer
reproduces the expert PATH; the caller adds the DP-local shared expert):

    router(hidden)                         # topk on the PRE-down 7168 hidden
    x = routed_expert_down_proj(hidden)    # 7168 -> 3584, ONCE per token
    dispatch x(latent) -> [E*mtp, latent]  # dispatch_scatter_3d (any top_k)
    grouped S1 (w1 gate + w3 up + SiTU)    # marlin MXFP4, resident shard
    grouped S3 (w2 down)                    # marlin MXFP4, resident shard
    y = sum_k weight_k * expert_out_k       # FP32 accumulate -> bf16 (see below)
    y = routed_expert_norm(y)               # ONCE, post-combine, pre-up
    y = routed_expert_up_proj(y)            # 3584 -> 7168

Both sides repack with the identical ``repack_mxfp4_to_marlin_device``, so the
resident marlin weights are bit-identical to the streamed path's per-forward
repack. The resident shard binds its grouped kernel version at build time
(``_bind_grouped_kernels``); the v1 entries match the streamed path, and v3
feeds the same MMA inputs, so resident == streamed to within summation-order
noise and resident gates against the M3.0 fp32-dequant oracle at the same
err_ratio the streamed path already clears.

THE FP32 COMBINE (A13's flagged risk — read this before touching it)
--------------------------------------------------------------------
The spec named ``dispatch_scatter_3d.reduce_weighted_scatter`` for the fp32
combine, but that kernel is ``template<int K>`` with cases ONLY for K in
{2, 4, 8} (``dispatch_scatter_3d.cu`` switch; ``default`` is
``TORCH_CHECK(false, "Unsupported K=", K)``). K3's ``num_experts_per_token`` is
16, so the named kernel HARD-FAILS on K3 — its only production caller (K2.5)
runs top_k=8. The combine here is therefore done with the STREAMED ORACLE'S OWN
arithmetic: the per-token top-k contributions are summed in FP32 and cast to
bf16 exactly where ``moe_forward_serving`` downcasts (``results`` fp32 ->
``.to(identity.dtype)``). This is not a different combine — it is bit-for-bit
the reference reduction — so it cannot introduce combine error; it merely does
not use the fused kernel. Enabling the fused kernel on K3 requires a
``case 16:`` in ``dispatch_scatter_3d.cu`` + a kernel rebuild (a kernel-PR
change, and relevant mainly to the CUDA-graph decode path where a data-indexed
``index_add`` is less capture-friendly than the fused scatter). NAMED FOLLOW-UP
for M3.1b; flagged to the planning loop.

WORLD>=2 EP (M3.1b, decisions A13/A16). ``world_size == 1`` keeps the M3.1a
path bit-for-bit (no collectives). ``world_size >= 2`` routes ``forward`` to
``_forward_ep``: router + down-proj on the LOCAL padded hidden (DP-replicated),
all_gather the 3584-d LATENT plus the per-token routing, run this rank's
expert shard on the global tokens, then combine in fp32 across ranks.
With TP-sharded latent projections, one all_reduce produces the full group
latent for norm and output-column-sharded up_proj.
With unsharded projections, reduce_scatter produces the rank's own rows.
See ``_forward_ep`` for the ntp layout contract.
"""

import logging
import math
import time
from collections import OrderedDict

import torch
from torch.distributed import ReduceOp

from batchgen.ops.moe.dispatch_scatter_3d import (
    dispatch_scatter_3d,
    reduce_weighted_scatter_fp32,
)
from batchgen.ops.moe.marlin_grouped_moe import (
    MXFP4_V2_MAX_SCALE_BYTE,
    compute_mxfp4_v3_expert_order,
    select_mxfp4_kernel_version,
)
from batchgen.ops.moe.routing import dispatch_count_gather_cuda


def compact_prefill_chunk_rows(num_global, configured_rows, large_pass_rows=256):
    """Choose the bounded resident-prefill expert chunk size.

    ``large_pass_rows`` caps the chunk once a pass exceeds 16K global rows.
    The 256 default is the tight-HBM rule below; the K3 H200 planner raises
    it (k3_resident_prefill_chunk_rows) because every chunk is a full
    dispatch + two grouped Marlin launches whose cost is launch-bound at
    small rows: p4 (2x8 H200, 96-sequence handoff wave, 32K-row passes)
    spent 41.6 s of a 66.9 s wave in 80,408 chunk calls of ~0.28 ms.
    """
    rows = int(configured_rows)
    if int(num_global) > 16384:
        # W2 carries ~0.98 GiB more unavoidable full-batch latent/y state than
        # W1. Live telemetry after reserving y and tiling RMSNorm left only
        # 88–96 MiB at the first expert chunk; the 512-row BF16 expert_out is
        # 98 MiB by itself. A 256-row chunk halves dispatched/intermediate/
        # expert_out and the FP32 combine temporaries without changing their
        # per-token arithmetic or the single final reduce.
        rows = min(rows, int(large_pass_rows))
    if rows <= 0:
        raise ValueError("compact_chunk_rows must be positive")
    return rows


_RANK_PADDED_ROW_MAP_CACHE = OrderedDict()
_RANK_PADDED_ROW_MAP_CACHE_SIZE = 64


def rank_padded_row_map(num_rows, group_size, ntp, device):
    """Map the TP group's ``num_rows`` group rows to a rank-padded layout of
    ``group_size * ntp`` rows: rank r's i-th row (``balanced_row_split``)
    sits at ``r * ntp + i``; padding rows map to ``-1``. Returns
    (padded_to_group [G*ntp] with -1 for padding, group_to_padded [num_rows]).
    This is the row order every rank's EP-gather contribution uses when the
    latent projections are TP-sharded, so the gathered buffer assembles into
    the rank-major ``[world * ntp, K_latent]`` layout the dispatch consumes
    without any cross-node bookkeeping. Cached tensors are read-only to callers.
    """
    from batchgen.models.moonshotai.kimi_linear.moe_tp_reshard import (
        balanced_row_split,
    )
    key = (int(num_rows), int(group_size), int(ntp), str(torch.device(device)))
    cached = _RANK_PADDED_ROW_MAP_CACHE.get(key)
    if cached is not None:
        _RANK_PADDED_ROW_MAP_CACHE.move_to_end(key)
        return cached
    padded_to_group = torch.full((group_size * ntp,), -1, dtype=torch.long, device=device)
    group_to_padded = torch.empty((num_rows,), dtype=torch.long, device=device)
    for r, (s, e) in enumerate(balanced_row_split(num_rows, group_size)):
        n = e - s
        if n > ntp:
            raise ValueError(f"rank {r} owns {n} rows > ntp {ntp}")
        if n:
            idx = torch.arange(s, e, device=device)
            padded_to_group[r * ntp : r * ntp + n] = idx
            group_to_padded[s:e] = torch.arange(r * ntp, r * ntp + n, device=device)
    result = (padded_to_group, group_to_padded)
    _RANK_PADDED_ROW_MAP_CACHE[key] = result
    if len(_RANK_PADDED_ROW_MAP_CACHE) > _RANK_PADDED_ROW_MAP_CACHE_SIZE:
        _RANK_PADDED_ROW_MAP_CACHE.popitem(last=False)
    return result


def pad_rows_rank_major(x_group, group_to_padded, padded_rows):
    """[num_rows, H] group rows -> [G*ntp, H] rank-padded rows (zeros pad)."""
    out = x_group.new_zeros((padded_rows, x_group.shape[1]))
    # Integer indices have a fixed shape even when a rank owns no rows.
    return out.index_copy_(0, group_to_padded, x_group)


def unpad_rows_rank_major(y_padded, group_to_padded):
    """Inverse of :func:`pad_rows_rank_major` (drops the padding rows)."""
    return y_padded[group_to_padded]


def assemble_gathered_latent_slices(gathered, world, group_size, ntp, cols):
    """EP-gathered column slices ``[world * G*ntp, cols]`` (rank-major; rank
    n*G+c holds node n's rank-padded rows x latent columns [c*cols, (c+1)*cols))
    -> ``[world * ntp, G*cols]`` full-latent rows in the rank-major order the
    dispatch expects (global row (n*G + r)*ntp + i)."""
    nodes = world // group_size
    g = gathered.view(nodes, group_size, group_size * ntp, cols)
    # g[n, c, row, :] -> out[n, row, c, :]
    out = g.permute(0, 2, 1, 3).reshape(nodes * group_size * ntp, group_size * cols)
    return out.contiguous()


def compact_dispatch_route_stats_by_chunk(
    topk_idx_i32,
    expert_start,
    num_local_experts,
    chunk_rows,
):
    """Read packed-dispatch capacities and tile bounds in one host transfer.

    Grouped Marlin needs a host-static upper bound on rows per expert. Build
    exact per-chunk counts on the GPU, then transfer only the maximum and sum
    per chunk. This keeps the expert loop asynchronous instead of synchronizing
    once for every chunk.
    """
    rows = int(topk_idx_i32.shape[0])
    top_k = int(topk_idx_i32.shape[1])
    chunk_rows = int(chunk_rows)
    num_local_experts = int(num_local_experts)
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive")
    if num_local_experts <= 0:
        raise ValueError("num_local_experts must be positive")
    if rows == 0:
        return []

    num_chunks = (rows + chunk_rows - 1) // chunk_rows
    padded_rows = num_chunks * chunk_rows
    if padded_rows == rows:
        padded = topk_idx_i32
    else:
        padded = torch.full(
            (padded_rows, top_k),
            -1,
            dtype=topk_idx_i32.dtype,
            device=topk_idx_i32.device,
        )
        padded[:rows].copy_(topk_idx_i32)

    local = padded - int(expert_start)
    local.masked_fill_(
        (local < 0) | (local >= num_local_experts),
        num_local_experts,
    )
    bins_per_chunk = num_local_experts + 1
    chunk_base = (
        torch.arange(
            num_chunks,
            dtype=torch.int64,
            device=topk_idx_i32.device,
        )
        * bins_per_chunk
    ).view(num_chunks, 1, 1)
    bins = local.to(torch.int64).view(
        num_chunks, chunk_rows, top_k
    ) + chunk_base
    counts = torch.bincount(
        bins.reshape(-1),
        minlength=num_chunks * bins_per_chunk,
    ).view(num_chunks, bins_per_chunk)
    local_counts = counts[:, :num_local_experts]
    return torch.stack(
        (local_counts.amax(dim=1), local_counts.sum(dim=1)),
        dim=1,
    ).tolist()


# ``batchgen.cuda_graph.vmm_arena.VmmArena.carve`` starts every view at a
# multiple of this many bytes; sizing an arena rounds each row up to it.
_CARVE_ALIGN_BYTES = 256

# The three projections of one local expert, in carve and pointer-table order.
_PROJECTIONS = ("w1", "w3", "w2")


def _round_up(value, multiple):
    return (int(value) + int(multiple) - 1) // int(multiple) * int(multiple)


class MXFP4LayerShard:
    """One MoE layer's local expert shard, repacked into marlin tile order once.

    Holds the resident (marlin_qw int32, marlin_s uint8 E8M0) tensors for w1/w3/w2 of
    every local expert (kept alive so their ``data_ptr()`` stays valid) plus the
    six per-expert int64 pointer arrays the grouped marlin kernels consume.

    ``arena`` is the fixed-address ``VmmArena`` the tensors are carved from, or
    None for allocator-backed tensors. Carved tensors keep their addresses
    across ``arena.unmap()`` / ``map()``, so the pointer tables and every graph
    that baked them stay valid; their contents are undefined after a ``map()``
    until ``refill_layer_shard`` runs, and reading them while the arena is
    unmapped is an illegal access (``require_resident``).
    """

    def __init__(self, num_local, N, K_latent, device, arena=None):
        self.num_local = int(num_local)
        self.N = int(N)                  # moe_intermediate_size
        self.K_latent = int(K_latent)    # routed_expert_hidden_size (latent)
        self.device = device
        self.arena = arena
        # resident weight tensors, indexed [local_expert] -> dict(proj -> (qw, s))
        self._tensors = []
        # pointer arrays, filled by build_layer_shard
        self.gate_B_ptrs = None
        self.gate_scales_ptrs = None
        self.up_B_ptrs = None
        self.up_scales_ptrs = None
        self.down_B_ptrs = None
        self.down_scales_ptrs = None
        # Grouped kernels bound by build_layer_shard (v1 argument lists).
        self.kernel_version = None
        self.s1_fn = None
        self.s3_fn = None

    def nbytes(self):
        total = 0
        for t in self._tensors:
            for qw, s in t.values():
                total += qw.numel() * qw.element_size()
                total += s.numel() * s.element_size()
        return total

    def require_resident(self, context):
        """Refuse to touch the shard while its arena has no physical memory."""
        if self.arena is not None and not self.arena.is_mapped:
            raise RuntimeError(
                f"{context}: the resident EP MXFP4 shard's arena is unmapped "
                "(decode SUSPEND released its HBM); reading it is an illegal "
                "access, so the decode activation must map and refill it first"
            )


def _stage_registration_boundary_packed(packed, scale):
    """Return ``packed``, or a pageable copy of it when it straddles the compact
    store's ``cudaHostRegister`` right edge.

    MEASURED (world16 hierarchical GDR; global rank 14 registers routed experts
    [672, 784)): the first resident decode tensor of expert 784,
    ``w1.weight_packed``, begins exactly at that right edge.
    ``tensor.is_pinned()`` is true because it reports on the START address, so
    Torch takes the pinned H2D path, but the rest of the tensor lies outside the
    registered range and the direct ``packed.to(cuda)`` raises
    ``cudaErrorInvalidValue``. The immediately following scale — the next bytes
    of the store — reports ``is_pinned()`` false, which is exactly what the
    boundary looks like: a pinned packed whose adjacent neighbour is already
    unregistered. A pageable ``clone()`` copies successfully and byte-identically
    (the fully pinned expert 783 before it, the fully pageable expert 785 after
    it, and expert 840 all direct-copy correctly).

    This runs once per projection during the startup repack, and the CPU /
    contiguous / exact-adjacency tests keep every other tensor on the direct
    path.
    """
    if packed.device.type != "cpu" or scale.device.type != "cpu":
        return packed
    if not packed.is_contiguous() or not scale.is_contiguous():
        return packed
    if not packed.is_pinned() or scale.is_pinned():
        return packed
    packed_end = packed.data_ptr() + packed.numel() * packed.element_size()
    if packed_end != scale.data_ptr():
        return packed
    return packed.clone()


def _k3_mxfp4_layout():
    """``(_MARLIN_TILE, MXFP4_PACK_FACTOR, repack_mxfp4_to_marlin_device)``.

    The K3 MXFP4 tile, pack factor and device repack belong to the model's
    layout module. This is this file's ONE import site for them: the layer
    boundary counts each import of a model module, and the resident shard
    needs the same three in its layout, build and refill paths.
    """
    from batchgen.models.moonshotai.kimi_linear.k3.mxfp4_expert import (
        _MARLIN_TILE,
        repack_mxfp4_to_marlin_device,
    )
    from batchgen.models.moonshotai.kimi_linear.k3.mxfp4_layout import (
        MXFP4_PACK_FACTOR,
    )

    return _MARLIN_TILE, MXFP4_PACK_FACTOR, repack_mxfp4_to_marlin_device


def _projection_layout(packed, scale):
    """``((qw_shape, qw_dtype), (s_shape, s_dtype))`` of one projection's
    resident marlin tensors, from its host source alone.

    Stored marlin (int32 ``packed``) is resident as-is. The uint8 layout
    repacks to ``repack_mxfp4_to_marlin_device``'s outputs: marlin_qw
    ``[k_in // 16, n_out * 2]`` int32 and marlin_s ``[k_in // 32, n_out]``
    uint8 E8M0 (one scale per 32-element group, ``scale.shape[1]`` groups).
    Deterministic, so an arena can be sized before anything is copied.
    """
    _MARLIN_TILE, MXFP4_PACK_FACTOR, _ = _k3_mxfp4_layout()

    if packed.dtype == torch.int32:
        return (
            (tuple(packed.shape), torch.int32),
            (tuple(scale.shape), scale.dtype),
        )
    n_out = int(packed.shape[0])
    k_in = int(packed.shape[1]) * MXFP4_PACK_FACTOR
    return (
        ((k_in // _MARLIN_TILE, n_out * 2), torch.int32),
        ((int(scale.shape[1]), n_out), torch.uint8),
    )


def _copy_into_row(row, src, what):
    """Copy ``src`` into the resident ``row`` it was laid out for, or raise."""
    if tuple(row.shape) != tuple(src.shape) or row.dtype != src.dtype:
        raise RuntimeError(
            f"resident MXFP4 {what}: source {tuple(src.shape)}/{src.dtype} "
            f"does not match its resident row {tuple(row.shape)}/{row.dtype}"
        )
    row.copy_(src)


def _repack_projection(packed, scale, qw_row, s_row):
    """Write one MXFP4 projection ([n_out, k_in//pack] uint8 + [n_out, k_in//gs]
    uint8 E8M0, or stored-marlin int32 + E8M0) into its resident rows
    (marlin_qw int32, marlin_s uint8 E8M0). Shapes are inferred from ``packed``
    so the same helper serves w1/w3 (n_out=N, k_in=K) and w2 (n_out=K, k_in=N).

    The rows are preallocated (``_projection_layout``): the first build and
    every refill write the same bytes to the same addresses."""
    _, MXFP4_PACK_FACTOR, repack_mxfp4_to_marlin_device = _k3_mxfp4_layout()

    if packed.dtype == torch.int32:
        # Stored marlin (task #53 offline): packed IS marlin_qw int32; scale
        # IS the marlin-order uint8 E8M0 consumed directly by the K3 kernel.
        packed = _stage_registration_boundary_packed(packed, scale)
        _copy_into_row(qw_row, packed, "marlin_qw")
        _copy_into_row(s_row, scale, "marlin_s")
        return
    n_out = int(packed.shape[0])
    k_in = int(packed.shape[1]) * MXFP4_PACK_FACTOR
    device = qw_row.device
    qw, s = repack_mxfp4_to_marlin_device(
        packed.to(device), scale.to(device), k_in, n_out, scale_bf16=False
    )
    _copy_into_row(qw_row, qw, "marlin_qw")
    _copy_into_row(s_row, s, "marlin_s")


def layer_shard_layout(expert_sources, *, decode_impl="marlin", tp_slice=None):
    """Resolve the ordered weight/scale declarations for sizing and carve."""
    from batchgen.ops.moe.fused_moe_mxfp4_flashinfer import (
        flashinfer_shuffled_weight_layout,
        is_shuffled_native_fp4_impl,
    )

    if is_shuffled_native_fp4_impl(decode_impl):
        return flashinfer_shuffled_weight_layout(expert_sources, tp_slice)
    if tp_slice is not None:
        raise RuntimeError("marlin does not implement tensor-parallel decode MoE")
    # Invariant (K3, K9): the arena owns the resident weight storage; sizing
    # and carve use this one declaration of the resolved backend's shapes.
    return tuple(block for src in expert_sources for proj in _PROJECTIONS
                 for block in _projection_layout(*src[proj]))


def layer_shard_nbytes(expert_sources, *, decode_impl="marlin", tp_slice=None):
    """Bytes one layer's resident rows take in an arena, carve alignment included."""
    total = 0
    for shape, dtype in layer_shard_layout(
        expert_sources, decode_impl=decode_impl, tp_slice=tp_slice,
    ):
        nbytes = math.prod(shape) * dtype.itemsize
        total += _round_up(nbytes, _CARVE_ALIGN_BYTES)
    return total


def build_layer_shard(expert_sources, device, kernel_version=None, arena=None):
    """Repack one layer's local experts into a resident marlin shard, ONCE.

    Args:
        expert_sources: list over local experts; each item is a dict
            ``{"w1": (packed, scale), "w3": (packed, scale),
               "w2": (packed, scale)}`` where ``packed`` is [n_out, k_in//2]
            uint8 (low nibble = even k index) and ``scale`` is [n_out, k_in//32]
            uint8 E8M0 — exactly what ``K3MXFP4Projection`` holds and what
            ``core_engine.get_tensor`` serves (``w{1,3,2}.weight_{packed,scale}``).
        device: CUDA device for the resident tensors.
        kernel_version: grouped MXFP4 kernel version (1 or 3) bound to the
            shard's ``s1_fn``/``s3_fn``; None selects 3 on sm_90 when every
            scale byte is within its range, else 1.
        arena: a mapped fixed-address ``VmmArena`` to carve the resident rows
            from (they then keep their addresses for the arena's lifetime and
            are refilled in place by ``refill_layer_shard``), or None for
            allocator-backed rows.

    Returns:
        MXFP4LayerShard with the six int64 pointer arrays and kernels set.
    """
    num_local = len(expert_sources)
    if num_local == 0:
        raise ValueError("build_layer_shard: no local experts")
    # Infer N (=w1.n_out) and K_latent (=w1.k_in) from expert 0's gate projection.
    _MARLIN_TILE, MXFP4_PACK_FACTOR, _ = _k3_mxfp4_layout()
    w1_packed0 = expert_sources[0]["w1"][0]
    if w1_packed0.dtype == torch.int32:
        # Stored marlin: w1 marlin_qw is [K_latent // _MARLIN_TILE, N * 2].
        K_latent = int(w1_packed0.shape[0]) * _MARLIN_TILE
        N = int(w1_packed0.shape[1]) // 2
    else:
        N = int(w1_packed0.shape[0])
        K_latent = int(w1_packed0.shape[1]) * MXFP4_PACK_FACTOR

    if arena is not None:
        carve = arena.carve
    else:
        def carve(shape, dtype):
            return torch.empty(shape, dtype=dtype, device=device)

    shard = MXFP4LayerShard(num_local, N, K_latent, device, arena=arena)
    layout = iter(layer_shard_layout(expert_sources))
    gate_B, gate_s, up_B, up_s, down_B, down_s = ([] for _ in range(6))
    for src in expert_sources:
        rows = {}
        for proj in _PROJECTIONS:  # w1 gate, w3 up, w2 down
            packed, scale = src[proj]
            qw_shape, qw_dtype = next(layout)
            s_shape, s_dtype = next(layout)
            qw_row = carve(qw_shape, qw_dtype)
            s_row = carve(s_shape, s_dtype)
            _repack_projection(packed, scale, qw_row, s_row)
            rows[proj] = (qw_row, s_row)
        shard._tensors.append(rows)
        w1_qw, w1_s = rows["w1"]
        w3_qw, w3_s = rows["w3"]
        w2_qw, w2_s = rows["w2"]
        gate_B.append(w1_qw.data_ptr()); gate_s.append(w1_s.data_ptr())
        up_B.append(w3_qw.data_ptr()); up_s.append(w3_s.data_ptr())
        down_B.append(w2_qw.data_ptr()); down_s.append(w2_s.data_ptr())

    def _ptrs(vals):
        return torch.tensor(vals, dtype=torch.int64, device=device)

    shard.gate_B_ptrs = _ptrs(gate_B)
    shard.gate_scales_ptrs = _ptrs(gate_s)
    shard.up_B_ptrs = _ptrs(up_B)
    shard.up_scales_ptrs = _ptrs(up_s)
    shard.down_B_ptrs = _ptrs(down_B)
    shard.down_scales_ptrs = _ptrs(down_s)
    _bind_grouped_kernels(shard, kernel_version)
    return shard


def refill_layer_shard(shard, expert_sources):
    """Rewrite a built shard's resident rows in place from the host sources.

    The decode activation of a kept instance runs this after ``arena.map()``:
    the rows, the six pointer tables and the bound kernels are the first
    build's, so every pointer a captured graph baked stays valid, and the
    bytes written are the same bytes the build wrote (the same host tensors
    through the same ``_repack_projection``, registration-boundary staging
    included). The kernel binding is not redone: v3 eligibility was decided
    from these exact scale bytes.
    """
    shard.require_resident("refill_layer_shard")
    if len(expert_sources) != shard.num_local:
        raise RuntimeError(
            f"refill_layer_shard: {len(expert_sources)} expert sources for a "
            f"shard of {shard.num_local} local experts"
        )
    for rows, src in zip(shard._tensors, expert_sources):
        for proj in _PROJECTIONS:
            qw_row, s_row = rows[proj]
            _repack_projection(src[proj][0], src[proj][1], qw_row, s_row)


def _bind_grouped_kernels(shard, kernel_version):
    """Bind the shard's grouped S1/S3 callables.

    Version 3 folds the E2M1 rebias into the E8M0 scale and needs every scale
    byte in [1, MXFP4_V2_MAX_SCALE_BYTE]; it also orders its CTAs by a
    per-layer expert order computed in ``s1_fn`` from the S1 row counts, which
    ``s3_fn`` reuses, so ``s3_fn`` must follow ``s1_fn`` with the same counts.
    """
    if kernel_version not in (None, 1, 3):
        raise ValueError(
            f"MXFP4 resident kernel_version must be 1 or 3, got {kernel_version}")
    if kernel_version is None or kernel_version == 3:
        scales = [s for t in shard._tensors for _, s in t.values()]
        lo_hi = torch.stack([torch.stack([s.min(), s.max()]) for s in scales])
        min_byte, max_byte = (int(v) for v in
                              torch.stack([lo_hi[:, 0].min(), lo_hi[:, 1].max()]).tolist())
        scales_ok = 1 <= min_byte and max_byte <= MXFP4_V2_MAX_SCALE_BYTE
        if kernel_version == 3 and not scales_ok:
            raise ValueError(
                f"MXFP4 kernel v3 needs E8M0 scale bytes in "
                f"[1, {MXFP4_V2_MAX_SCALE_BYTE}], shard has [{min_byte}, {max_byte}]")
        if kernel_version is None:
            kernel_version = (
                3 if scales_ok and torch.cuda.get_device_capability(shard.device)[0] == 9
                else 1)
    s1, s3 = select_mxfp4_kernel_version(kernel_version)
    shard.kernel_version = kernel_version
    if kernel_version != 3:
        shard.s1_fn, shard.s3_fn = s1, s3
        return
    order = torch.arange(shard.num_local, dtype=torch.int32, device=shard.device)

    def s1_fn(*args):
        compute_mxfp4_v3_expert_order(args[2], order)
        s1(*args, expert_order=order)

    def s3_fn(*args):
        s3(*args, expert_order=order)

    shard.s1_fn, shard.s3_fn = s1_fn, s3_fn


class ResidentEPMXFP4MoELayer:
    """Per-layer resident EP/TP MoE forward for K3 MXFP4 LatentMoE.

    Holds the layer's packed expert shard and references to the block's own
    (BF16, resident) latent seam modules ``routed_expert_down_proj`` /
    ``routed_expert_norm`` / ``routed_expert_up_proj``; the router is passed into
    ``forward`` (K2.5 pattern). ``forward`` returns the routed expert PATH; the
    caller adds the shared expert (mirrors the BF16
    ``moe_forward_resident_ep_decode`` seam).
    """

    # Per-step padded rows per rank; set by the worker for the M3.1b EP layout.
    # Unused at world=1 (all_gather / all_reduce are identity).
    num_tokens_per_rank = None
    # Set alongside ``num_tokens_per_rank`` at the worker's rank-count
    # synchronization boundary.  A K3 CUDA-graph MoE replay is collective
    # global, so it is enabled only when every EP rank has a live row; an empty
    # rank remains on the eager path and all ranks must make the same choice.
    decode_all_ranks_nonempty = False
    # Reused by every layer during resident prefill. W2 needs 896 MiB for this
    # exact FP32 global output; reserving it before the resident expert shards
    # prevents the late first-layer allocation from failing in a fragmented
    # allocator arena.
    _prefill_y = None

    def __init__(self, layer_idx, shard, down_proj, norm, up_proj,
                 comm=None, world_size=1, rank=0, expert_start=0,
                 decode_impl="marlin", moe_layout="ep"):
        from batchgen.ops.moe.fused_moe_mxfp4_flashinfer import (
            normalize_moe_decode_impl,
        )
        self.layer_idx = layer_idx
        self.shard = shard
        # Named decode-MoE implementation (kernel version management, K13):
        # The shard selects either the grouped marlin stages or a native
        # fused runner over the shuffled store at build time.
        self.decode_impl = normalize_moe_decode_impl(decode_impl)
        # Decode-MoE scheme, as resolved in the server layout: "ep" shards
        # EXPERTS across ranks (dispatch all_gather + fp32 combine);
        # "tp" shards every expert's INTERMEDIATE dimension across ranks (all
        # experts resident, the fused kernel emits PARTIAL latent sums,
        # completed by one all_reduce).
        if moe_layout not in ("ep", "tp"):
            raise ValueError(f"moe_layout must be 'ep' or 'tp', got {moe_layout!r}")
        if moe_layout == "tp" and self.decode_impl == "marlin":
            raise RuntimeError(
                "a tensor-parallel decode MoE needs the native FP4 "
                "implementation: the marlin stage-1 kernel requires its N "
                "dimension to be a multiple of 256 and the 1/world "
                "intermediate slice is not"
            )
        self.moe_layout = moe_layout
        self.down_proj = down_proj
        self.norm = norm                 # may be None (latent_moe_use_norm False)
        self.up_proj = up_proj
        self.comm = comm
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.expert_start = int(expert_start)
        # Decode keeps the original graph-stable worst-case stride. R5 prefill
        # opts into exact route-count sizing because num_global can be 65K+
        # tokens and reserving that capacity for every local expert would OOM.
        self.compact_dispatch = False
        self.compact_chunk_rows = 2048
        # chunk cap for passes above 16K global rows (see compact_prefill_chunk_rows)
        self.compact_large_pass_rows = 256
        # TP-sharded latent projections (DECODE_CONCURRENCY_PLAN.md): when
        # latent_tp_size > 1, down_proj holds latent columns
        # [c*cols, (c+1)*cols) for c = latent_tp_rank. The up projection
        # consumes the full normalized latent and returns this rank's hidden
        # columns over ALL group rows, for the caller's column AllGather.
        self.latent_tp_size = 1
        self.latent_tp_rank = 0
        self._latent_combine_comm = None
        self._decode_dispatch_comm = None

    def set_latent_tp(self, tp_size, tp_rank, combine_comm):
        self.latent_tp_size = int(tp_size)
        self.latent_tp_rank = int(tp_rank)
        self._latent_combine_comm = combine_comm

    def set_decode_dispatch_comm(self, dispatch_comm):
        self._decode_dispatch_comm = dispatch_comm

    def _reduce_sharded_latent(self, partials, rows_per_rank):
        """Sum the rank-major partials (BF16 or FP32) and take this TP group's padded rows."""
        totals = self._latent_combine_comm.all_reduce(partials)
        group_rows = self.latent_tp_size * rows_per_rank
        group_start = (self.rank - self.latent_tp_rank) * rows_per_rank
        return totals[group_start : group_start + group_rows]

    @classmethod
    def set_num_tokens_per_rank(cls, num_tokens_per_rank):
        cls.num_tokens_per_rank = int(num_tokens_per_rank)

    @classmethod
    def set_rank_token_counts(cls, rank_token_counts):
        """Publish the boundary-synchronized empty-rank decision and max group batch.

        Prefer CPU-resident counts (a CPU tensor, a Python sequence, or a GPU
        tensor carrying its synchronized host mirror ``_host_counts``) so
        updating these Python scalars never stalls ``compute_stream`` with a
        synchronous D2H ``.tolist()`` readback. Direct legacy CUDA tensor
        callers without a host mirror remain supported.
        """
        host_counts = getattr(rank_token_counts, "_host_counts", None)
        if host_counts is not None:
            counts = host_counts
        elif isinstance(rank_token_counts, torch.Tensor):
            counts = rank_token_counts.tolist()
        else:
            counts = list(rank_token_counts)
        cls.decode_all_ranks_nonempty = not any(int(c) == 0 for c in counts)
        cls.max_group_tokens = max((int(c) for c in counts), default=0)

    @classmethod
    def prepare_prefill_output(cls, num_global, hidden_size, device):
        cls._prefill_y = None
        cls._prefill_y = torch.empty(
            (int(num_global), int(hidden_size)),
            dtype=torch.float32,
            device=device,
        )
        return cls._prefill_y

    @classmethod
    def release_prefill_output(cls):
        cls._prefill_y = None

    def _combine_fp32(self, expert_out, topk_pos, topk_weight, T, H, K):
        """Weighted top-k combine in FP32 — the streamed oracle's exact reduction
        (``results`` fp32; the caller casts to bf16 exactly where
        ``moe_forward_serving`` downcasts). Substitutes for
        ``reduce_weighted_scatter``, which is K in {2,4,8} only (K3 is 16).

        Returns FP32 (not bf16) so the EP path can ``all_reduce`` the per-rank
        partial sums BEFORE the single bf16 downcast — summing disjoint expert
        subsets in fp32 then adding across ranks equals the world=1 fp32 sum to
        bf16-ULP. The world=1 caller downcasts immediately (M3.1a bit-identical).

        ``topk_pos`` [T*K] int32: absolute row of this (token, k) assignment in
        the strided expert_out buffer, or -1 (non-local / padding).
        """
        if self.compact_dispatch and K == 16:
            weight = topk_weight.reshape(T, K).float().contiguous()
            combined = torch.empty(
                (T, H), dtype=torch.float32, device=expert_out.device
            )
            return reduce_weighted_scatter_fp32(
                expert_out,
                topk_pos,
                weight,
                T,
                H,
                K,
                combined,
            )
        pos = topk_pos.view(T, K).long()
        weight = topk_weight.reshape(T, K).float()
        if self.compact_dispatch:
            # R5 prefill can have 65K+ global rows. Materializing
            # [T, K, H] twice (gather + contribution) would require ~28 GiB
            # at W2. Chunk only the independent token dimension; each chunk
            # keeps the original [rows, K, H] FP32 reduction unchanged, so
            # arithmetic order over top-k is identical to the decode path.
            combined = torch.empty(
                (T, H), dtype=torch.float32, device=expert_out.device
            )
            chunk_rows = 2048
            for start in range(0, T, chunk_rows):
                end = min(start + chunk_rows, T)
                chunk_pos = pos[start:end]
                valid = chunk_pos >= 0
                rows = chunk_pos.clamp(min=0).reshape(-1)
                gathered = expert_out.index_select(0, rows).float().view(
                    end - start, K, H
                )
                gathered.masked_fill_(
                    ~valid.unsqueeze(-1),
                    0.0,
                )
                w = weight[start:end].unsqueeze(-1)
                contribution = gathered * w
                combined[start:end].copy_(contribution.sum(dim=1))
            return combined
        valid = (pos >= 0)
        rows = pos.clamp(min=0).reshape(-1)
        gathered = expert_out.index_select(0, rows).float().view(T, K, H)
        # ``-1`` marks a route owned by another EP rank.  Its clamped row 0
        # can be unwritten (and therefore NaN/Inf); multiplying that value by
        # a zero validity mask would still propagate NaN.  Zero invalid lanes
        # before arithmetic, matching the compact-prefill branch above.
        gathered.masked_fill_(~valid.unsqueeze(-1), 0.0)
        w = weight.unsqueeze(-1)
        contrib = gathered * w
        return contrib.sum(dim=1)

    def _expert_path(
        self,
        x_latent,
        topk_idx_i32,
        num_rows,
        dispatch_capacity=None,
        packed_capacity=None,
        packed_max_rows=None,
    ):
        """Dispatch ``num_rows`` latent rows into this rank's local expert shard
        and run grouped marlin S1(gate+up+SiTU) -> S3(down); returns
        (expert_out [E*mtp, K_latent] bf16, topk_pos [num_rows*K] int32).

        The SAME kernel entries and strided buffer layout the M3.1a world=1 path
        used — factored so the EP path (``num_rows`` = world*ntp global tokens)
        drives bit-identical arithmetic. ``dispatch_scatter_3d`` masks non-owned
        experts to topk_pos = -1 via ``self.expert_start`` (world=1: start 0, all
        experts local; EP: this rank's shard only).
        """
        device = x_latent.device
        shard = self.shard
        E, N, K_latent = shard.num_local, shard.N, shard.K_latent
        K = topk_idx_i32.shape[-1]
        # Diagnostic sub-spans; the lazy import avoids the module cycle and
        # the profiler adds nothing unless the explicit K3 profile is on.
        from batchgen.models.moonshotai.kimi_linear.k3.streamed_sp8_mxfp4 import StreamedSP8MXFP4MoELayer
        profiler = (
            StreamedSP8MXFP4MoELayer
            if StreamedSP8MXFP4MoELayer._prefill_profile_enabled
            else None
        )
        span = profiler.begin_profile_span() if profiler is not None else None

        # --- dispatch latent rows into the expert-ordered activation buffer ---
        if self.compact_dispatch and dispatch_capacity is None:
            if packed_capacity is None or packed_max_rows is None:
                if packed_capacity is not None or packed_max_rows is not None:
                    raise ValueError(
                        "packed_capacity and packed_max_rows must be supplied "
                        "together"
                    )
                planned = compact_dispatch_route_stats_by_chunk(
                    topk_idx_i32,
                    self.expert_start,
                    E,
                    max(num_rows, 1),
                )
                packed_max_rows, packed_capacity = (
                    planned[0] if planned else (0, 0)
                )
            packed_capacity = int(packed_capacity)
            packed_max_rows = int(packed_max_rows)
            if packed_capacity < 0 or packed_capacity > num_rows * K:
                raise ValueError(
                    f"packed_capacity={packed_capacity} is outside "
                    f"[0, {num_rows * K}]"
                )
            if packed_max_rows < 0 or packed_max_rows > num_rows:
                raise ValueError(
                    f"packed_max_rows={packed_max_rows} is outside "
                    f"[0, {num_rows}]"
                )
            capacity = max(packed_capacity, 1)
            dispatched = torch.empty(
                capacity,
                K_latent,
                dtype=torch.bfloat16,
                device=device,
            )
            expert_counts = torch.empty(E, dtype=torch.int32, device=device)
            expert_offsets = torch.empty(
                E + 1, dtype=torch.int32, device=device
            )
            expert_counters = torch.empty(
                E, dtype=torch.int32, device=device
            )
            topk_pos = torch.empty(
                num_rows * K, dtype=torch.int32, device=device
            )
            dispatched, expert_counts, expert_offsets, topk_pos = (
                dispatch_count_gather_cuda(
                    x_latent,
                    topk_idx_i32,
                    self.expert_start,
                    E,
                    expert_counts=expert_counts,
                    expert_offsets=expert_offsets,
                    expert_counters=expert_counters,
                    dispatched_x=dispatched,
                    topk_pos=topk_pos,
                )
            )
            expert_starts = expert_offsets[:-1]
            max_m_tiles = max((packed_max_rows + 15) // 16, 1)
            # The wrapper uses ``mtp`` only to prove max_m_tiles covers every
            # expert. Packed storage has no shared stride, so its admissible
            # per-expert bound is the precomputed exact maximum.
            mtp = max(packed_max_rows, 1)
        elif dispatch_capacity is not None:
            if not self.compact_dispatch:
                raise ValueError(
                    "dispatch_capacity is only valid for compact dispatch"
                )
            if dispatch_capacity < num_rows:
                raise ValueError(
                    "dispatch_capacity cannot be smaller than num_rows"
                )
            mtp = max(((dispatch_capacity + 15) // 16) * 16, 16)
        else:
            mtp = max(((num_rows + 15) // 16) * 16, 16)
        if not (self.compact_dispatch and dispatch_capacity is None):
            dispatched = torch.zeros(
                E * mtp, K_latent, dtype=torch.bfloat16, device=device
            )
            expert_counts = torch.zeros(E, dtype=torch.int32, device=device)
            expert_counters = torch.zeros(E, dtype=torch.int32, device=device)
            topk_pos = torch.full(
                (num_rows * K,), -1, dtype=torch.int32, device=device
            )
            expert_counts, topk_pos = dispatch_scatter_3d(
                x_latent,
                topk_idx_i32,
                dispatched,
                self.expert_start,
                E,
                mtp,
                expert_counts,
                expert_counters,
                topk_pos,
            )
            expert_starts = (
                torch.arange(E, dtype=torch.int32, device=device) * mtp
            )
            max_m_tiles = (min(num_rows, mtp) + 15) // 16

        if profiler is not None:
            profiler.end_profile_span("grouped_dispatch", span)
            span = profiler.begin_profile_span()

        # --- grouped S1: gate(w1) + up(w3) + SiTU -> intermediate [E*mtp, N] ---
        activation_rows = dispatched.shape[0]
        intermediate = torch.empty(
            activation_rows, N, dtype=torch.bfloat16, device=device
        )
        row_N = N * intermediate.element_size()
        s1_C_ptrs = expert_starts.to(torch.int64).mul_(row_N).add_(
            intermediate.data_ptr()
        )
        s1_ws = torch.zeros(E * (N // 256 + 17), dtype=torch.int32, device=device)
        shard.s1_fn(
            dispatched, intermediate, expert_counts, expert_starts,
            shard.gate_B_ptrs, shard.gate_scales_ptrs,
            shard.up_B_ptrs, shard.up_scales_ptrs, s1_C_ptrs,
            N, K_latent, s1_ws, max_m_tiles, mtp, E, num_rows,
        )

        if profiler is not None:
            profiler.end_profile_span("grouped_s1", span)
            span = profiler.begin_profile_span()

        # --- grouped S3: down(w2) -> expert_out [E*mtp, K_latent] ---
        expert_out = torch.empty(
            activation_rows, K_latent, dtype=torch.bfloat16, device=device
        )
        row_K = K_latent * expert_out.element_size()
        s3_C_ptrs = expert_starts.to(torch.int64).mul_(row_K).add_(
            expert_out.data_ptr()
        )
        s3_ws = torch.zeros(E * (K_latent // 256 + 17), dtype=torch.int32,
                            device=device)
        shard.s3_fn(
            intermediate, shard.down_B_ptrs, s3_C_ptrs, shard.down_scales_ptrs,
            expert_starts, expert_counts, E, K_latent, N, s3_ws, E,
            K_latent // 256, max_m_tiles,
        )
        if profiler is not None:
            profiler.end_profile_span("grouped_s3", span)
        return expert_out, topk_pos

    @staticmethod
    def _prefill_output(output, latent):
        rows, width = latent.shape
        if (output is None or output.shape[0] < rows or output.shape[1] != width
                or output.device != latent.device):
            raise RuntimeError(
                f"resident prefill output was not preallocated for {rows}x{width} "
                f"FP32 rows on {latent.device}"
            )
        return output[:rows]

    def _run_native(self, latent, ids, weights):
        """Run the same packed shard in both phases, chunking only prefill."""
        if not self.compact_dispatch:
            return self.shard.run_fused(latent, ids.contiguous(), weights.float().contiguous())

        rows = latent.shape[0]
        output = self._prefill_output(ResidentEPMXFP4MoELayer._prefill_y, latent)
        # The FlashInfer execution config bounds each launch. Keep all top-k
        # slots together and widen the BF16 result into the FP32 reduce buffer.
        limit = self.shard.prefill_chunk_rows
        if limit <= 0:
            raise ValueError("native prefill chunk size must be positive")
        for start in range(0, rows, limit):
            chunk = slice(start, start + limit)
            output[chunk].copy_(self.shard.run_fused(
                latent[chunk], ids[chunk].contiguous(), weights[chunk].float().contiguous(),
            ))
        return output

    def forward(self, x, gate, x_group=None):
        """Resident MoE over this rank's rows.

        Args:
            x: (T, H) hidden decode rows (bf16).
            gate: router module; called on the (T, 1, H) hidden, returns
                (topk_idx, topk_weight[, ...]).

        Returns:
            (T, H) routed expert-path output (down->experts->combine->norm->up),
            WITHOUT the shared expert (added by the caller).
        """
        self.shard.require_resident(
            f"resident-EP MXFP4 MoE forward (layer {self.layer_idx})"
        )
        if self.world_size != 1:
            return self._forward_ep(x, gate, x_group=x_group)
        T, H = x.shape
        if T == 0:
            return x.new_zeros((0, H))
        K_latent = self.shard.K_latent

        # --- router on the PRE-down hidden ---
        gate_out = gate(x.view(T, 1, H))
        topk_idx, topk_weight = gate_out[0], gate_out[1]
        K = topk_idx.shape[-1]

        # --- down-proj once per token: hidden -> latent ---
        x_latent = self.down_proj(x).contiguous()          # [T, K_latent] bf16

        if self.decode_impl != "marlin":
            y = self._run_native(
                x_latent, topk_idx.reshape(T, K).to(torch.int32), topk_weight.reshape(T, K),
            ).to(torch.bfloat16)
        else:
            # --- local shard (all experts at world=1) -> expert_out, topk_pos ---
            expert_out, topk_pos = self._expert_path(
                x_latent, topk_idx.to(torch.int32), T)

            # --- FP32 weighted combine (oracle-identical), then bf16 downcast ---
            y = self._combine_fp32(
                expert_out, topk_pos, topk_weight, T, K_latent, K
            ).to(torch.bfloat16)

        # --- post-combine norm + up-proj: latent -> hidden ---
        if self.norm is not None:
            y = self.norm(y)
        y = self.up_proj(y)                                # [T, H] bf16
        return y

    def _forward_ep(self, x, gate, x_group=None):
        """Multi-rank latent MoE (M3.1b, decisions A13/A16).

        Gather the 3584-d latent and routing for the global tokens, then run
        this rank's shard and combine the fp32 partial sums.

            router + down_proj on LOCAL padded hidden (DP-replicated, pre-gather)
            -> all_gather(latent) + all_gather(routing) over EP ranks
            -> this rank's expert shard on the global tokens (non-owned -> 0)
            -> fp32 combine -> all_reduce (sharded) or reduce_scatter (unsharded)
            -> bf16 -> routed_expert_norm -> routed_expert_up_proj

        The per-rank layout scalar ntp (max decode rows over ranks) is delivered
        by the worker's rank-count sync via ``set_num_tokens_per_rank`` before
        the forward; every rank sizes the global buffer from ntp alone, so no
        extra communication is needed. Empty ranks (T == 0) still run every
        collective and the shard kernels in lockstep — their resident experts
        serve the OTHER ranks' tokens, and a bias-free expert MLP maps padded
        zero rows to exactly zero, so padding contributes nothing to the reduced
        sum. The output keeps only the live rows.

        Routing note: the router is DP-replicated, so running it on this rank's
        LOCAL hidden and all_gathering the per-token (topk_idx, topk_weight) is
        bit-identical to running it on the gathered global hidden — but gathers
        K int32 + K weights per token instead of the 7168-d hidden.
        """
        ntp = ResidentEPMXFP4MoELayer.num_tokens_per_rank
        T, H = x.shape
        assert ntp is not None and ntp > 0, (
            "resident-EP MXFP4 decode requires the worker rank-count sync "
            "(set_num_tokens_per_rank) before the MoE forward")
        assert T <= ntp, f"local decode rows {T} exceed synced ntp {ntp}"
        world = self.world_size
        num_global = world * ntp
        K_latent = self.shard.K_latent

        # --- router + down-proj on LOCAL (padded) hidden; DP-replicated ---
        padded = x.new_zeros((ntp, H))
        if T > 0:
            padded[:T].copy_(x)
        gate_out = gate(padded.view(ntp, 1, H))
        topk_idx = gate_out[0].reshape(ntp, -1).to(torch.int32)    # [ntp, K]
        topk_weight = gate_out[1].reshape(ntp, -1)                 # [ntp, K]
        K = topk_idx.shape[-1]
        G = self.latent_tp_size
        sharded = G > 1
        if sharded:
            # TP-sharded latent projections: this rank's down_proj holds latent
            # columns [c*cols, (c+1)*cols). Apply it to ALL of the TP group's
            # rows (group-replicated ``x_group``) in rank-padded order, so the
            # EP gather of every rank's [G*ntp, cols] slice assembles into the
            # usual rank-major [world*ntp, K_latent] global latent (same bytes
            # on the wire as gathering [ntp, K_latent] per rank).
            if x_group is None:
                raise RuntimeError(
                    "sharded latent projections need the group-replicated rows")
            cols = self.down_proj.weight.shape[0]
            if cols * G != K_latent:
                raise RuntimeError(
                    f"down_proj holds {cols} latent columns x {G} ranks != K_latent {K_latent}")
            _, group_to_padded = rank_padded_row_map(
                x_group.shape[0], G, ntp, x.device)
            x_pad = pad_rows_rank_major(x_group, group_to_padded, G * ntp)
            x_latent = self.down_proj(x_pad).contiguous()          # [G*ntp, cols]
        else:
            x_latent = self.down_proj(padded).contiguous()        # [ntp, K_latent]

        # --- all_gather the LATENT + routing across EP ranks (NOT the hidden) ---
        all_idx = topk_idx.new_empty((num_global, K))
        all_weight = topk_weight.new_empty((num_global, K))
        dispatch_comm = None if self.compact_dispatch else self._decode_dispatch_comm
        use_mixed_dispatch = (
            dispatch_comm is not None
            and dispatch_comm.supports_moe_dispatch_gather
            and world == 8
            and (not sharded or G == world)
            and K_latent % 2 == 0
        )
        if use_mixed_dispatch:
            latent_f32_cols = K_latent // 2
            packed_cols = latent_f32_cols + 2 * K
            packed_in = topk_weight.new_empty((ntp, packed_cols), dtype=torch.float32)
            packed_out = topk_weight.new_empty((num_global, packed_cols), dtype=torch.float32)
            packed_in[:, :latent_f32_cols].copy_(
                x_latent.view(torch.float32).view(ntp, latent_f32_cols)
            )
            packed_in[:, latent_f32_cols : latent_f32_cols + K].copy_(
                topk_idx.view(torch.float32)
            )
            packed_in[:, latent_f32_cols + K :].copy_(topk_weight.float())
            dispatch_comm.all_gather_fp32(packed_in, packed_out)
            all_idx.copy_(
                packed_out[:, latent_f32_cols : latent_f32_cols + K].view(torch.int32)
            )
            all_weight.copy_(packed_out[:, latent_f32_cols + K :].to(all_weight.dtype))
            if sharded:
                all_latent = x_latent.new_empty((num_global, K_latent))
                src = (
                    packed_out.view(world, ntp, packed_cols)[:, :, :latent_f32_cols]
                    .view(torch.bfloat16)
                    .view(world, ntp, G, cols)
                )
                all_latent.view(ntp, G, world, cols).copy_(src.permute(1, 2, 0, 3))
            else:
                all_latent = x_latent.new_empty((num_global, K_latent))
                all_latent.copy_(packed_out[:, :latent_f32_cols].view(torch.bfloat16))
        elif sharded:
            gathered = x_latent.new_empty((world * G * ntp, cols))
            with self.comm.change_state(enable=True):
                self.comm.all_gather(gathered, x_latent)
                self.comm.all_gather(all_idx, topk_idx)
                self.comm.all_gather(all_weight, topk_weight)
            all_latent = assemble_gathered_latent_slices(gathered, world, G, ntp, cols)
        else:
            all_latent = x_latent.new_empty((num_global, K_latent))
            with self.comm.change_state(enable=True):
                self.comm.all_gather(all_latent, x_latent)
                self.comm.all_gather(all_idx, topk_idx)
                self.comm.all_gather(all_weight, topk_weight)

        # --- this rank's expert shard on the global tokens (non-owned -> -1) ---
        if self.decode_impl != "marlin":
            y = self._run_native(all_latent, all_idx, all_weight)
            if y.dtype != torch.bfloat16 or not y.is_contiguous():
                y = y.float()
        elif self.compact_dispatch:
            # Resident weights leave only a few GiB of HBM headroom. Even with
            # exact route-count sizing, a skewed prefill can send every row to
            # one local expert, making the three padded BF16 expert buffers
            # scale with all global rows (8.75 GiB at W1, 35 GiB at W2).
            # Chunk only the independent token dimension. Each token still
            # sees the same expert kernels and FP32 top-k reduction, and the
            # completed global latent is all-reduced exactly once below.
            y = self._prefill_output(ResidentEPMXFP4MoELayer._prefill_y, all_latent)
            chunk_rows = compact_prefill_chunk_rows(
                num_global, self.compact_chunk_rows, self.compact_large_pass_rows
            )
            for chunk_start in range(0, num_global, chunk_rows):
                chunk_end = min(chunk_start + chunk_rows, num_global)
                chunk_count = chunk_end - chunk_start
                expert_out, topk_pos = self._expert_path(
                    all_latent[chunk_start:chunk_end],
                    all_idx[chunk_start:chunk_end],
                    chunk_count,
                    dispatch_capacity=chunk_rows,
                )
                y[chunk_start:chunk_end].copy_(
                    self._combine_fp32(
                        expert_out,
                        topk_pos,
                        all_weight[chunk_start:chunk_end],
                        chunk_count,
                        K_latent,
                        K,
                    )
                )
        else:
            expert_out, topk_pos = self._expert_path(
                all_latent, all_idx, num_global
            )
            y = self._combine_fp32(
                expert_out,
                topk_pos,
                all_weight,
                num_global,
                K_latent,
                K,
            )

        # y holds fp32 partial sums for every global row, from this rank's
        # expert partition (EP) or its slice of each expert (TP).
        if sharded:
            # The fp32 all-reduce gives every rank all of its group's padded
            # rows. Every output-column shard consumes the full normalized latent.
            group_latent = self._reduce_sharded_latent(y, ntp).to(torch.bfloat16)
            if self.norm is not None:
                group_latent = self.norm(group_latent).to(torch.bfloat16)
            part = self.up_proj(group_latent)
            return unpad_rows_rank_major(part, group_to_padded)     # [num_rows, H/G]

        # Unsharded up-proj only needs this rank's rows.
        y_local = y.new_empty((ntp, K_latent))
        with self.comm.change_state(enable=True):
            self.comm.reduce_scatter(y_local, y, op=ReduceOp.SUM)
        y = y_local[:T].to(torch.bfloat16)
        if self.norm is not None:
            y = self.norm(y)
        y = self.up_proj(y)                                        # [T, H] bf16
        return y


def _resident_moe_layers(model_layers):
    """``(layer_idx, block_sparse_moe)`` of every layer with routed experts."""
    for layer_idx, layer in enumerate(model_layers):
        moe = getattr(layer, "block_sparse_moe", None)
        if moe is None or moe.experts is None:
            continue
        yield layer_idx, moe


def layer_expert_sources(get_tensor, layer_idx, expert_start, num_local):
    """One layer's local expert sources from the host copy-engine store.

    Keys ``routed_expert_{layer}_{expert}`` -> ``w{1,3,2}.weight_{packed,scale}``
    (``k3/mxfp4_layout.routed_expert_tensor_names``). The store's tensors are
    address-stable, so the same sources serve the build and every refill.
    """
    expert_sources = []
    for i in range(num_local):
        t = get_tensor(f"routed_expert_{layer_idx}_{expert_start + i}")
        expert_sources.append({
            "w1": (t["w1.weight_packed"], t["w1.weight_scale"]),
            "w3": (t["w3.weight_packed"], t["w3.weight_scale"]),
            "w2": (t["w2.weight_packed"], t["w2.weight_scale"]),
        })
    return expert_sources


def _resident_tp_slice(sources, layer_idx, rank, world_size):
    """Return (window index, window count), independent of collective width.

    TRT-LLM MXFP4 consumes whole 128-column tiles. If equal windows
    would split a tile, distribute the remainder to a rotating contiguous
    group of ranks. For 1280/8 this assigns two adjacent ranks 256 each
    and six ranks 128 each. Every expert is covered exactly once, with
    one uniform GEMM shape on each rank and no zero padding.
    """
    from batchgen.ops.moe.expert_layout_device import EPILOGUE_TILE_M

    n = sources[0]["w1"][0].shape[0]
    tiles, tail = divmod(n, EPILOGUE_TILE_M)
    base, extra = divmod(tiles, world_size)
    if tail or not base or not extra:
        return rank, world_size
    first = (layer_idx * extra) % world_size
    before = min(max(rank - first, 0), extra)
    start = rank * base + before
    width = base + int(first <= rank < first + extra)
    if world_size % extra or tiles % width or start % width:
        raise ValueError(f"cannot partition {tiles} native FP4 tiles over {world_size} ranks")
    return start // width, tiles // width


def resident_ep_mxfp4_arena_bytes(model_layers, get_tensor, expert_start,
                                  num_local, *, decode_impl="marlin",
                                  moe_layout="ep", rank=0, world_size=1):
    """Arena bytes every MoE layer's resident shard takes (carve alignment in)."""
    if moe_layout not in ("ep", "tp"):
        raise ValueError(f"moe_layout must be 'ep' or 'tp', got {moe_layout!r}")
    total = 0
    for layer_idx, moe in _resident_moe_layers(model_layers):
        sources = layer_expert_sources(
            get_tensor, layer_idx,
            0 if moe_layout == "tp" else expert_start,
            int(moe.gate.weight.shape[0]) if moe_layout == "tp" else num_local,
        )
        total += layer_shard_nbytes(
            sources, decode_impl=decode_impl,
            tp_slice=_resident_tp_slice(sources, layer_idx, rank, world_size)
            if moe_layout == "tp" else None,
        )
    return total


def build_resident_ep_mxfp4_layers(model_layers, get_tensor, comm, world_size,
                                   rank, expert_start, num_local, device, *,
                                   shards, arena=None,
                                   decode_impl="marlin", moe_layout="ep",
                                   tp_group=None):
    """Make every MoE layer's resident MXFP4 shard live and attach a
    ``ResidentEPMXFP4MoELayer`` to each ``block_sparse_moe`` as
    ``_resident_ep_moe`` (consumed by ``moe_forward_serving``'s decode dispatch).

    ``shards`` is the caller's ``{layer_idx: backend shard}`` record. A layer
    missing from it is built (rows carved from ``arena`` when given) and
    recorded; either backend refills a recorded layer's arena views in place,
    so its rows, pointer tables and every graph that baked them keep their
    addresses. A block that already carries a resident layer (a kept decode
    instance) must carry the recorded shard; a block without one (a rebuilt
    model) gets a new resident layer over it.

    Source is ``core_engine.get_tensor`` (the host copy-engine store, see
    ``layer_expert_sources``). Returns total resident bytes.

    Native FP4 queues every layer's copies on one non-null copy stream and
    syncs it once after the last layer, while keeping persistent shard and
    workspace allocations on the caller's stream. Under ``moe_layout="tp"``,
    ``tp_group`` is the process group whose ranks hold the TP slices in rank
    order; with it, rank-interleaved operands refill as whole experts over
    PCIe plus a chunked all-gather (collective: every rank of the group runs
    this loop), staged through a two-slot wire scratch reused by every layer
    and freed when the loop ends: layer L's H2D on the copy stream overlaps
    layer L-1's gather on the scratch's comm stream. ``None`` keeps direct
    window copies.

    NOTE (M3.1a): the pytest gate builds the layer directly from the block's
    experts at world=1; this server-side build path is NOT exercised by that
    gate and is verified by the main loop's server run.
    """
    from batchgen.ops.moe.expert_layout_device import ExpertSplitScratch
    from batchgen.ops.moe.fused_moe_mxfp4_flashinfer import (
        build_layer_shard_flashinfer_shuffled,
        normalize_moe_decode_impl,
        refill_layer_shard_flashinfer_shuffled,
    )

    decode_impl = normalize_moe_decode_impl(decode_impl)
    if moe_layout not in ("ep", "tp"):
        raise ValueError(f"moe_layout must be 'ep' or 'tp', got {moe_layout!r}")
    if moe_layout == "tp":
        if decode_impl == "marlin":
            raise RuntimeError(
                "a tensor-parallel decode MoE needs the native FP4 "
                "implementation (the marlin stage-1 kernel requires its N "
                "dimension to be a multiple of 256)"
            )
        # Tensor parallel: every rank holds ALL experts at a 1/world slice of
        # the intermediate dimension, so the EP shard arguments are overridden
        # here and the two schemes cannot be mixed by a caller that passes
        # stale expert-parallel values.
        expert_start = 0
    else:
        tp_group = None
    start_t = time.perf_counter()
    moe_layers = list(_resident_moe_layers(model_layers))
    unrecorded = [layer_idx for layer_idx, _ in moe_layers if layer_idx not in shards]
    if unrecorded and len(unrecorded) != len(moe_layers):
        raise RuntimeError(
            f"resident EP shard record covers {len(moe_layers) - len(unrecorded)} "
            f"of {len(moe_layers)} MoE layers (missing {unrecorded[:8]}); a "
            "record is built whole once and only ever refilled"
        )
    total_bytes = 0
    num_layers = 0
    built = 0
    seen = set()
    native = decode_impl != "marlin"
    copy_stream = None
    if native and torch.device(device).type == "cuda":
        # Batch copies cannot use the legacy NULL stream; one dedicated stream
        # for the whole loop needs no per-layer event bridge. Only plan.enqueue
        # enters copy_stream so persistent shard/workspace allocations stay on
        # the default stream instead of pinning copy-stream segments.
        copy_stream = torch.cuda.Stream(device=device)
        copy_stream.wait_stream(torch.cuda.current_stream(device))
    scratch = ExpertSplitScratch(slots=2) if native else None
    staged_bytes = 0
    try:
        for layer_idx, moe in moe_layers:
            seen.add(layer_idx)
            shard = shards.get(layer_idx)
            if shard is None or decode_impl == "marlin":
                expert_sources = layer_expert_sources(
                    get_tensor, layer_idx,
                    expert_start,
                    # Tensor parallel holds EVERY expert on every rank;
                    # expert parallel holds this rank's shard only.
                    int(moe.gate.weight.shape[0]) if moe_layout == "tp" else num_local,
                )
            if shard is None:
                if decode_impl == "marlin":
                    shard = build_layer_shard(expert_sources, device, arena=arena)
                else:
                    shard = build_layer_shard_flashinfer_shuffled(
                        expert_sources, device,
                        num_experts=int(moe.gate.weight.shape[0]),
                        top_k=int(moe.top_k),
                        decode_impl=decode_impl,
                        expert_start=expert_start,
                        arena=arena,
                        tp_slice=_resident_tp_slice(expert_sources, layer_idx, rank, world_size)
                        if moe_layout == "tp" else None,
                        tp_group=tp_group,
                        scratch=scratch,
                        copy_stream=copy_stream,
                    )
                shards[layer_idx] = shard
                built += 1
            elif getattr(shard, "_decode_impl", "marlin") != decode_impl:
                raise RuntimeError(
                    f"layer {layer_idx}: recorded shard cannot serve decode "
                    f"implementation {decode_impl!r}"
                )
            elif decode_impl == "marlin":
                refill_layer_shard(shard, expert_sources)
            else:
                refill_layer_shard_flashinfer_shuffled(
                    shard, tp_group=tp_group, scratch=scratch,
                    copy_stream=copy_stream,
                )
            resident = getattr(moe, "_resident_ep_moe", None)
            if resident is None:
                moe._resident_ep_moe = ResidentEPMXFP4MoELayer(
                    layer_idx, shard,
                    moe.routed_expert_down_proj,
                    moe.routed_expert_norm
                    if getattr(moe, "latent_moe_use_norm", False)
                    else None,
                    moe.routed_expert_up_proj,
                    comm=comm, world_size=world_size, rank=rank,
                    expert_start=expert_start,
                    decode_impl=decode_impl, moe_layout=moe_layout,
                )
            elif resident.shard is not shard:
                raise RuntimeError(
                    f"layer {layer_idx}: the attached resident layer holds a "
                    "shard other than the recorded one; its rows are not the rows "
                    "the decode graphs and pointer tables were built against"
                )
            total_bytes += shard.nbytes()
            num_layers += 1
        if num_layers and native:
            stream = copy_stream or torch.cuda.current_stream(device)
            # The expert-split redistribution runs on the scratch's comm
            # stream, pipelined one layer behind the H2D: fold it into the
            # single sync.
            scratch.join(stream)
            stream.synchronize()
    finally:
        if scratch is not None:
            staged_bytes = scratch.nbytes
            # Freed after the sync; on an error, stream-ordered reuse of the
            # copy stream's pool keeps in-flight copies safe.
            scratch.release()
    stale = sorted(set(shards) - seen)
    if stale:
        raise RuntimeError(
            f"resident EP shard record holds layers {stale[:8]} the model has "
            "no routed-expert block for; the record belongs to another model"
        )
    # What a rank holds, from the layout: EP keeps whole experts of its own
    # partition; TP keeps every expert at a 1/world intermediate slice.
    held = (
        f"{num_local} experts" if moe_layout == "ep"
        else f"all experts partitioned across {world_size} ranks"
    )
    transport = ""
    if native and shards:
        plans = sorted({type(s._copy_plan).__name__ for s in shards.values()})
        transport = (f" via {'+'.join(plans)}, "
                     f"{staged_bytes / (1024**3):.2f} GiB transient staging")
    logging.info(
        f"Rank {rank}: resident {moe_layout.upper()} MXFP4 {decode_impl} shards "
        f"{'materialized' if built else 'refilled in place'} — "
        f"{num_layers} MoE layers x {held}, "
        f"{total_bytes / (1024**3):.2f} GiB "
        f"({time.perf_counter() - start_t:.1f}s){transport}"
    )
    return total_bytes
