# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                         #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
# ---------------------------------------------------------------------------- #

"""Resident-EP decode MoE seam: stacked BF16 shards + fused grouped GEMM +
cross-rank combine (Kimi-Linear M4 P0.3).

DECODE-ONLY companion to the streamed pure-DP MoE path. Each rank materializes
the stacked BF16 weights of its EP shard (num_experts / world_size experts per
MoE layer) ONCE at configure_decoding — from the same host copy-engine tensors
the streamed path consumes (core_engine.get_tensor) — and then computes every
decode step entirely from HBM (no per-step H2D):

    pad local rows to the synced per-rank layout -> comm.all_gather ->
    router on the gathered GLOBAL tokens -> fused_moe_bf16 over the LOCAL
    shard with non-local expert slots weight-masked -> comm.all_reduce(SUM)
    over the global layout -> extract the local slice.

Cross-rank layout contract (mirrors KimiK25MoE._forward_decode):
  - ``num_tokens_per_rank`` (ntp) is the per-step MAX decode rows over all
    ranks, synced by the worker's ``_sync_decode_moe_rank_counts()`` collective
    and delivered via ``PSM.set_num_tokens_per_rank()`` BEFORE the forward.
    Every rank — including an EMPTY one — therefore knows the global buffer
    shape ``(world_size * ntp, H)`` from the synced scalar alone; no extra
    communication is needed to size the collectives.
  - An empty rank (0 local decode rows) skips NOTHING except the final local
    slice: it contributes zero-padded rows to the all_gather and MUST run the
    router + kernel + all_reduce, because its resident experts serve the OTHER
    ranks' tokens. Zero-padded rows are harmless — a bias-free expert MLP maps
    x = 0 to exactly 0 (w1·0 = 0, silu(0)·0 = 0, w2·0 = 0), so padding adds
    nothing to the reduced sum and the padded slice is discarded on extract.
  - Decode-only safety: all ranks always step decode together (worker :9746
    no-skip invariant), so the collectives cannot deadlock. Never call this
    from prefill — prefill ranks may run different module sequences.
"""

import logging
import math
import time

import torch
from torch.distributed import ReduceOp

from batchgen_kernels.triton.fused_moe_bf16 import fused_moe_bf16


# ``batchgen.cuda_graph.vmm_arena.VmmArena.carve`` starts every view at a
# multiple of this many bytes; sizing an arena rounds each row up to it.
_CARVE_ALIGN_BYTES = 256


def _round_up(value, multiple):
    return (int(value) + int(multiple) - 1) // int(multiple) * int(multiple)


def _shard_shapes(num_local, hidden_size, intermediate_size):
    """``(w13_shape, w2_shape)`` of one layer's stacked shard."""
    I, H = int(intermediate_size), int(hidden_size)
    return (int(num_local), 2 * I, H), (int(num_local), H, I)


def layer_shard_nbytes(num_local, hidden_size, intermediate_size,
                       dtype=torch.bfloat16):
    """Bytes one layer's stacked shard takes in an arena, carve alignment in."""
    element = torch.empty((), dtype=dtype).element_size()
    return sum(
        _round_up(math.prod(shape) * element, _CARVE_ALIGN_BYTES)
        for shape in _shard_shapes(num_local, hidden_size, intermediate_size)
    )


def fill_layer_shard(w13, w2, get_tensor, layer_idx, expert_start,
                     weight_keys=("w1.weight", "w3.weight", "w2.weight")):
    """Copy one layer's local experts host->GPU into the stacked rows in place.

    The build and every refill of a kept shard write the same host tensors
    (``core_engine.get_tensor``, address-stable) to the same rows.
    """
    gate_key, up_key, down_key = weight_keys
    I = w2.shape[2]
    for i in range(w13.shape[0]):
        tensors = get_tensor(f"routed_expert_{layer_idx}_{expert_start + i}")
        w13[i, :I].copy_(tensors[gate_key])
        w13[i, I:].copy_(tensors[up_key])
        w2[i].copy_(tensors[down_key])


def build_layer_shard(get_tensor, layer_idx, expert_start, num_local,
                      hidden_size, intermediate_size, device,
                      dtype=torch.bfloat16, arena=None,
                      weight_keys=("w1.weight", "w3.weight", "w2.weight")):
    """Materialize one MoE layer's local expert shard as stacked GPU tensors.

    Copies each local expert's BF16 weights host->GPU exactly once, straight
    from the copy-engine host source (``core_engine.get_tensor``, keys
    ``routed_expert_{layer}_{expert}`` -> {"w1.weight", "w2.weight",
    "w3.weight"}; w1 = gate, w3 = up, w2 = down).

    HBM budget (per rank, H20 96 GB, server --gpu-memory-frac 0.90 -> 86.4 GB
    ceiling; num_local = 256/8 = 32, 26 MoE layers, H = 2304, I = 1024):
      - resident EP shards: 26 x 32 x (2*1024*2304 + 2304*1024) el x 2 B
                            = 26 x 453.5 MiB ~= 11.8 GB
      - KDA state pools:    kda_state_slots(256) x 20 layers x
                            (n_h*d_h^2 x 4 B fp32 recurrent
                             + 3 x 4096 x (W-1) x 2 B conv)
                            ~= 5.5 GB (d_h = 64) - 11.1 GB (d_h = 128 worst
                            case); scales linearly with kda_state_slots
      - resident non-expert (attn/KDA/shared/skeleton/lm_head): ~4 GB
      -> ~21-27 GB static; leaves > 55 GB under the 86.4 GB ceiling for the
      paged-KV pool, staging buffers, NCCL and activations — fits.

    ``arena``: a mapped fixed-address ``VmmArena`` to carve the stacks from
    (they then keep their addresses for the arena's lifetime and are refilled
    in place by ``fill_layer_shard``), or None for allocator-backed stacks.

    Returns:
        w13: (num_local, 2*I, H) stacked [gate; up] weights (gate first —
             the packing fused_moe_bf16 expects).
        w2:  (num_local, H, I) stacked down-projection weights.
    """
    w13_shape, w2_shape = _shard_shapes(num_local, hidden_size, intermediate_size)
    if arena is not None:
        w13 = arena.carve(w13_shape, dtype)
        w2 = arena.carve(w2_shape, dtype)
    else:
        w13 = torch.empty(w13_shape, dtype=dtype, device=device)
        w2 = torch.empty(w2_shape, dtype=dtype, device=device)
    fill_layer_shard(w13, w2, get_tensor, layer_idx, expert_start,
                     weight_keys=weight_keys)
    return w13, w2


# Cap the global all_gather/reduce_scatter buffer to avoid OOM on large
# prepacked prefill micro-batches while leaving decode single-shot.
_MAX_GLOBAL_TOKENS = 32768


class ResidentEPMoELayer:
    """Per-layer resident-EP decode MoE forward (thin: kernel + collectives).

    Holds the layer's stacked shard and the NCCL communicator; the router
    (KimiMoEGate) stays owned by the model and is passed into ``forward`` so
    it runs — unchanged — on the gathered global tokens (K2.5 pattern; gate
    weights are DP-replicated, so all ranks compute identical routing).
    """

    # Per-step padded rows per rank; synced across ranks by the worker
    # (dist.all_gather_into_tensor over local batch sizes) and written here
    # through PSM.set_num_tokens_per_rank before every decode forward.
    num_tokens_per_rank = None

    def __init__(self, layer_idx, w13, w2, comm, world_size, rank,
                 expert_start, arena=None, swiglu_limit=None):
        self.layer_idx = layer_idx
        self.w13 = w13
        self.w2 = w2
        self.comm = comm
        self.world_size = world_size
        self.rank = rank
        self.expert_start = expert_start
        self.num_local_experts = w13.shape[0]
        # The fixed-address arena the stacks are carved from, or None.
        self.arena = arena
        self.swiglu_limit = swiglu_limit

    @classmethod
    def set_num_tokens_per_rank(cls, num_tokens_per_rank):
        cls.num_tokens_per_rank = int(num_tokens_per_rank)

    def require_resident(self, context):
        """Refuse to touch the stacks while their arena has no physical memory."""
        if self.arena is not None and not self.arena.is_mapped:
            raise RuntimeError(
                f"{context}: the resident EP BF16 shard's arena is unmapped "
                "(decode SUSPEND released its HBM); reading it is an illegal "
                "access, so the decode activation must map and refill it first"
            )

    def _forward_chunk(self, padded, gate):
        """Run one all_gather -> gate -> fused_moe_bf16 -> reduce_scatter chunk."""
        chunk_ntp, H = padded.shape
        num_global = self.world_size * chunk_ntp
        if self.world_size == 1:
            all_tokens = padded
        else:
            all_tokens = padded.new_empty((num_global, H))
            with self.comm.change_state(enable=True):
                self.comm.all_gather(all_tokens, padded)

        # Router on the global tokens (identical on every rank).
        gate_out = gate(all_tokens.view(num_global, 1, H))
        topk_idx, topk_weight = gate_out[0], gate_out[1]

        # Mask routing to the local shard: non-local slots carry sentinel -1
        # and weight 0 so fused_moe_bf16 skips them completely (zero wasted
        # GEMM tiles on expert 0 under high EP such as EP-32).
        local_ids = topk_idx - self.expert_start
        local_mask = (local_ids >= 0) & (local_ids < self.num_local_experts)
        local_ids = torch.where(local_mask, local_ids,
                                torch.full_like(local_ids, -1))
        masked_weight = topk_weight * local_mask.to(topk_weight.dtype)

        if self.swiglu_limit is not None:
            partial = fused_moe_bf16(all_tokens, self.w13, self.w2,
                                     masked_weight, local_ids,
                                     swiglu_limit=self.swiglu_limit)
        else:
            partial = fused_moe_bf16(all_tokens, self.w13, self.w2,
                                     masked_weight, local_ids)

        if self.world_size > 1:
            my_slice = partial.new_empty((chunk_ntp, H))
            with self.comm.change_state(enable=True):
                self.comm.reduce_scatter(my_slice, partial, op=ReduceOp.SUM)
            return my_slice
        return partial

    def forward(self, x_local, gate):
        """Resident-EP MoE over DP-sharded tokens (decode and resident-EP prefill).

        Args:
            x_local: (num_local_tokens, H) this rank's rows; may be
                (0, H) on an empty rank — the collectives still run.
            gate: router module; called on the gathered (num_global, 1, H)
                tokens, returns (topk_idx, topk_weight[, ...]).

        Returns:
            (num_local_tokens, H) summed routed-expert output for the local
            rows (all experts, combined across ranks).
        """
        self.require_resident(
            f"resident-EP BF16 MoE forward (layer {self.layer_idx})"
        )
        ntp = ResidentEPMoELayer.num_tokens_per_rank
        num_tokens, H = x_local.shape
        assert ntp is not None and ntp > 0, (
            "resident-EP decode requires the worker rank-count sync "
            "(PSM.set_num_tokens_per_rank) before the MoE forward"
        )
        assert num_tokens <= ntp, (
            f"local decode rows {num_tokens} exceed synced ntp {ntp}"
        )
        num_global = self.world_size * ntp

        if num_global <= _MAX_GLOBAL_TOKENS:
            padded = x_local.new_zeros((ntp, H))
            if num_tokens > 0:
                padded[:num_tokens].copy_(x_local)
            out_padded = self._forward_chunk(padded, gate)
            return out_padded[:num_tokens]

        chunk_ntp = max(1, _MAX_GLOBAL_TOKENS // self.world_size)
        out = x_local.new_empty((num_tokens, H))
        for start in range(0, ntp, chunk_ntp):
            end = min(start + chunk_ntp, ntp)
            cur_ntp = end - start
            padded = x_local.new_zeros((cur_ntp, H))
            valid_end = min(end, num_tokens)
            if valid_end > start:
                padded[:valid_end - start].copy_(x_local[start:valid_end])
            chunk_out = self._forward_chunk(padded, gate)
            if valid_end > start:
                out[start:valid_end].copy_(chunk_out[:valid_end - start])
        return out


def _resident_moe_layers(model_layers):
    """``(layer_idx, block_sparse_moe)`` of every layer with routed experts."""
    for layer_idx, layer in enumerate(model_layers):
        moe = getattr(layer, "block_sparse_moe", None)
        if moe is None or moe.experts is None:
            continue
        yield layer_idx, moe


def resident_ep_arena_bytes(model_layers, num_local, intermediate_size,
                            dtype=torch.bfloat16):
    """Arena bytes every MoE layer's stacked shard takes (carve alignment in)."""
    return sum(
        layer_shard_nbytes(num_local, moe.moe_hidden_size, intermediate_size, dtype)
        for _, moe in _resident_moe_layers(model_layers)
    )


def build_resident_ep_layers(model_layers, get_tensor, comm, world_size, rank,
                             expert_start, num_local, intermediate_size,
                             device, *, shards, arena=None):
    """Make every MoE layer's stacked shard live and attach a ResidentEPMoELayer
    to each ``block_sparse_moe`` as ``_resident_ep_moe`` (consumed by
    ``moe_forward_serving``'s decode dispatch). Returns total bytes resident.

    ``shards`` is the caller's ``{layer_idx: (w13, w2)}`` record. A layer
    missing from it is built (stacks carved from ``arena`` when given) and
    recorded; a recorded layer is refilled in place, so its stacks keep their
    addresses. A block that already carries a resident layer (a kept decode
    instance) must carry the recorded stacks; a block without one (a rebuilt
    model) gets a new resident layer over them.
    """
    start_t = time.perf_counter()
    moe_layers = list(_resident_moe_layers(model_layers))
    unrecorded = [layer_idx for layer_idx, _ in moe_layers if layer_idx not in shards]
    if unrecorded and len(unrecorded) != len(moe_layers):
        raise RuntimeError(
            f"resident EP shard record covers {len(moe_layers) - len(unrecorded)} "
            f"of {len(moe_layers)} MoE layers (missing {unrecorded[:8]}); a "
            "record is built whole once and only ever refilled"
        )
    stale = sorted(set(shards) - {layer_idx for layer_idx, _ in moe_layers})
    if stale:
        raise RuntimeError(
            f"resident EP shard record holds layers {stale[:8]} the model has "
            "no routed-expert block for; the record belongs to another model"
        )
    total_bytes = 0
    num_layers = 0
    for layer_idx, moe in moe_layers:
        recorded = shards.get(layer_idx)
        if recorded is None:
            w13, w2 = build_layer_shard(
                get_tensor, layer_idx, expert_start, num_local,
                moe.moe_hidden_size, intermediate_size, device, arena=arena,
            )
            shards[layer_idx] = (w13, w2)
        else:
            w13, w2 = recorded
            if arena is not None and not arena.is_mapped:
                raise RuntimeError(
                    "build_resident_ep_layers: refilling a stacked shard whose "
                    "arena is unmapped is an illegal access; map it first"
                )
            fill_layer_shard(w13, w2, get_tensor, layer_idx, expert_start)
        resident = getattr(moe, "_resident_ep_moe", None)
        if resident is None:
            moe._resident_ep_moe = ResidentEPMoELayer(
                layer_idx, w13, w2, comm, world_size, rank, expert_start,
                arena=arena,
            )
        elif resident.w13 is not w13 or resident.w2 is not w2:
            raise RuntimeError(
                f"layer {layer_idx}: the attached resident EP layer holds "
                "stacks other than the recorded ones"
            )
        total_bytes += (w13.numel() * w13.element_size()
                        + w2.numel() * w2.element_size())
        num_layers += 1
    logging.info(
        f"Rank {rank}: resident EP shards "
        f"{'materialized' if unrecorded else 'refilled in place'} — "
        f"{num_layers} MoE layers x {num_local} experts, "
        f"{total_bytes / (1024**3):.2f} GiB "
        f"({time.perf_counter() - start_t:.1f}s)"
    )
    return total_bytes
