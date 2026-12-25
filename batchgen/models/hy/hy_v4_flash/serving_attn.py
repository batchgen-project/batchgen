"""Precision-preserving Flash MLA projections and packed sparse attention."""
import torch
from torch import nn

from .mla import (
    absorb_q, finish_absorbed_with_sink, prefill_dense_varlen_mla, project_mla_2d,
)
from batchgen.ops.attention.gqa import flashinfer_gqa as fi
from batchgen.ops.attention.mla.sparse_dispatch import sparse_mla_decode, sparse_mla_prefill
from batchgen.contracts.kv_profile import FP8_DS_MLA_BYTES_PER_TOKEN
from .serving_swa import swa_rows
from .serving_arch import is_sm120 as _is_sm120

_PREFILL_ATTN_TILE_ROWS = 32768


def kv_storage_layout(config, kv_dtype):
    """Physical row width and storage dtype shared by host and device MLA."""
    if kv_dtype in ("bf16", "bfloat16"):
        return config.compressed_kv_dim, torch.bfloat16
    if kv_dtype == "fp8_ds_mla":
        if (config.kv_lora_rank, config.qk_rope_head_dim) != (512, 64):
            raise ValueError("hy_v4_flash fp8_ds_mla requires 512 latent and 64 RoPE values")
        return FP8_DS_MLA_BYTES_PER_TOKEN, torch.uint8
    raise ValueError(f"Unsupported hy_v4_flash kv_dtype {kv_dtype!r}, expected BF16 or fp8_ds_mla")


class BlockFP8Linear(nn.Module):
    def __init__(self, weight, scale_inv):
        super().__init__()
        if (weight.dtype != torch.float8_e4m3fn or scale_inv.dtype != torch.bfloat16
                or scale_inv.shape != tuple((d + 127) // 128 for d in weight.shape)
                or weight.ndim != 2):
            raise ValueError("Invalid released 128x128 block-FP8 projection")
        self.register_buffer("weight", weight.contiguous())
        self.register_buffer("scale_inv", scale_inv.float().contiguous())

    def forward(self, x):
        if x.dtype != torch.bfloat16 or x.shape[-1] != self.weight.shape[-1]:
            raise ValueError("Block-FP8 projection requires BF16 activations matching weight K")
        if x.numel() == 0:
            return x.new_empty((*x.shape[:-1], self.weight.shape[0]))
        if _is_sm120(x.device):
            from batchgen_kernels.triton.sm120_fp8_gemm import (
                sm120_block_fp8_linear,
            )

            return sm120_block_fp8_linear(x, self.weight, self.scale_inv)
        from batchgen.ops.quantization.act_quant import act_quant
        from batchgen.ops.gemm.w8a8_deepgemm import w8a8_deepgemm
        q, scales = act_quant(x.contiguous(), block_size=128, scale_tma_aligned=True)
        return w8a8_deepgemm(q, scales, self.weight, self.scale_inv)


_DENSE_PREFILL_TILE_TOKENS = 65536


def prepare_dense_tiles(module, cu, longest, bounds, hidden):
    """Plan one attention geometry per tile, keeping each sequence intact."""
    if cu is None:
        return None
    dsa = module.compressed_indexer is not None
    sm120 = _is_sm120(hidden.device)
    window = None
    if dsa:
        if longest > module.config.index_topk:
            return None
    elif longest > module.config.sliding_window:
        if not sm120:
            return None
        window = module.config.sliding_window

    # PackedIndexPlan already owns host boundaries. Direct callers may only
    # have cu, in which case forward_packed reads it once before the layers.
    tiles = []
    first = 0
    for last in range(1, len(bounds)):
        if last + 1 < len(bounds) and bounds[last + 1] - bounds[first] <= _DENSE_PREFILL_TILE_TOKENS:
            continue
        start, stop = bounds[first], bounds[last]
        tile_cu = cu[first:last + 1]
        if start:
            tile_cu = tile_cu - start
        plan = None
        if sm120:
            cpu = torch.tensor(bounds[first:last + 1], dtype=torch.int32, device="cpu") - start
            plan = fi.prepare_ragged(
                cpu, cpu, num_q_heads=module.num_heads, num_kv_heads=module.num_heads,
                head_dim_qk=module.qk_nope_head_dim + module.qk_rope_head_dim,
                head_dim_vo=module.v_head_dim, dtype=hidden.dtype, device=hidden.device,
                softmax_scale=float(module.softmax_scale), sliding_window=window,
            )
        tile_max = max(bounds[i + 1] - bounds[i] for i in range(first, last))
        tiles.append((start, stop, tile_cu, tile_max, window, plan))
        first = last
    return tiles


def _pack_fp8_ds_mla(new_kv):
    """Pack four 128-lane E4M3 blocks, four FP32 scales and the BF16 RoPE tail."""
    if new_kv.is_cuda:
        from batchgen_kernels.triton.sm120_sparse_mla import pack_fp8_ds_mla
        return pack_fp8_ds_mla(new_kv)
    if new_kv.dtype != torch.bfloat16 or new_kv.ndim != 2 or new_kv.size(1) != 576:
        raise ValueError("Expected BF16 MLA rows [N, 576]")
    latent = new_kv[:, :512].float().reshape(-1, 4, 128)
    scales = latent.abs().amax(-1).clamp_min_(1e-6) / 448.0
    data = (latent / scales.unsqueeze(-1)).to(torch.float8_e4m3fn).flatten(1)
    return torch.cat([t.contiguous().view(torch.uint8) for t in (data, scales, new_kv[:, 512:])], dim=1)


def _append_fp8_ds_mla(cache, new_kv, slots, stage, stage_slots):
    if cache.is_cuda:
        from batchgen_kernels.triton.sm120_sparse_mla import (
            append_mla_fp8_ds_mla, append_and_stage_mla_fp8_ds_mla,
        )
        if stage is None:
            append_mla_fp8_ds_mla(cache, new_kv, slots)
        else:
            append_and_stage_mla_fp8_ds_mla(cache, new_kv, slots, stage, stage_slots)
        return
    # CPU reference mirrors live, frozen and graph-padding rows respectively.
    flat = cache.view(-1, FP8_DS_MLA_BYTES_PER_TOKEN)
    live = slots >= 0
    packed = _pack_fp8_ds_mla(new_kv[live])
    flat.index_copy_(0, slots[live].long(), packed)
    if stage is not None:
        dst = stage[:len(slots)]
        dst.zero_()
        dst[live] = packed
        frozen = ~live & (stage_slots >= 0)
        dst[frozen] = flat[stage_slots[frozen].long()]


def attention(module, hidden, positions, slots, block_table, kv_slots, kv_store, *,
              decode, index_rows=None, dense_cu_seqlens=None, max_fresh_length=None,
              dense_tiles=None, rotary_pair=None, swa_cached=None, dense_dsa_cached=None,
              kv_staging_row=None, stage_kv_slots=None, selection_callback=None):
    """index_rows updates the compressed group state and returns logical indices."""
    cos, sin = module.rotary_emb(positions) if rotary_pair is None else rotary_pair
    qc, nope, rope, new_kv = project_mla_2d(module, hidden, cos, sin)
    page_size = kv_store.size(1)
    packed = kv_store.dtype == torch.uint8 and kv_store.size(-1) == FP8_DS_MLA_BYTES_PER_TOKEN
    if decode:
        if kv_staging_row is not None and stage_kv_slots is None:
            raise ValueError("Decode KV staging requires explicit unmasked stage_kv_slots")
        if packed:
            _append_fp8_ds_mla(kv_store, new_kv, kv_slots, kv_staging_row, stage_kv_slots)
        elif kv_staging_row is not None:
            from batchgen_kernels.triton.hy4_flash import append_and_stage_mla_kernel
            append_and_stage_mla_kernel[(len(kv_slots),)](
                kv_store, new_kv.contiguous(), kv_slots,
                kv_staging_row, stage_kv_slots,
                576, 1024,
            )
        else:
            from batchgen_kernels.triton.hy4_flash import append_mla_kernel
            append_mla_kernel[(len(kv_slots),)](kv_store, new_kv.contiguous(), kv_slots, 576, 1024)
    else:
        kv_store.view(-1, kv_store.size(-1)).index_copy_(
            0, kv_slots.long(), _pack_fp8_ds_mla(new_kv) if packed else new_kv,
        )
    dsa = module.compressed_indexer is not None
    if dsa:
        if index_rows is None:
            raise ValueError("DSA requires its compressed index state")
        logical = index_rows(module.compressed_indexer, hidden, qc)
        if selection_callback is not None:
            selection_callback(logical)
    if dense_cu_seqlens is not None:
        if decode or max_fresh_length is None:
            raise ValueError("Dense prefill requires fresh sequence lengths")
        dense_tiles = prepare_dense_tiles(
            module, dense_cu_seqlens, max_fresh_length, dense_cu_seqlens.tolist(), hidden,
        )
    if dense_tiles is not None:
        del qc
        if dsa:
            del logical
        if len(dense_tiles) > 1:
            out = torch.empty_like(hidden)
        for start, stop, cu, longest, window, plan in dense_tiles:
            rows = slice(start, stop)
            tile = prefill_dense_varlen_mla(
                module, hidden[rows], nope[rows], rope[rows], new_kv[rows], cu, longest,
                sliding_window=window, flashinfer_plan=plan,
            )
            if len(dense_tiles) == 1:
                out = tile
            else:
                out[rows] = tile
            del tile
    else:
        del qc, new_kv
        if dsa:
            if dense_dsa_cached is not None:
                physical, lengths = dense_dsa_cached
            else:
                pages = block_table[slots.clamp_min(0).long()[:, None], logical.clamp_min(0).long() // page_size]
                physical = torch.where(logical >= 0, pages * page_size + logical % page_size, -1).int()
                del pages, logical
                lengths = (physical >= 0).sum(-1, dtype=torch.int32)
        else:
            if swa_cached is not None:
                physical, lengths = swa_cached
            else:
                physical, lengths = swa_rows(positions, slots, block_table, page_size)
        run = sparse_mla_decode if decode else sparse_mla_prefill
        kv = kv_store if decode else kv_store.view(-1, kv_store.size(-1))
        q_rope = rope.unsqueeze(1).contiguous()
        n_rows = len(hidden)
        if not decode and n_rows > _PREFILL_ATTN_TILE_ROWS:
            # One row tile carries absorb_q -> sparse attention -> out-absorb +
            # sink gate, so no full-chunk q_abs, ctx or o_v buffer ever exists.
            # Prefill rows are independent query rows over a fixed KV store, so
            # each tile computes exactly the rows the untiled call would.
            scale = float(module.softmax_scale)
            out = None
            for start in range(0, n_rows, _PREFILL_ATTN_TILE_ROWS):
                stop = min(start + _PREFILL_ATTN_TILE_ROWS, n_rows)
                q_abs_tile = absorb_q(module, nope[start:stop]).unsqueeze(1)
                ctx_tile, lse_tile = run(q_rope[start:stop], q_abs_tile, kv,
                                         physical[start:stop], lengths[start:stop],
                                         scale, return_lse=True)
                del q_abs_tile
                tile_out = finish_absorbed_with_sink(
                    module, ctx_tile, lse_tile, hidden[start:stop], sink_applied=False,
                )
                del ctx_tile, lse_tile
                if out is None:
                    out = torch.empty((n_rows, tile_out.shape[-1]), dtype=tile_out.dtype,
                                      device=tile_out.device)
                out[start:stop] = tile_out
                del tile_out
            del nope, rope, q_rope, physical, lengths
        else:
            q_abs = absorb_q(module, nope).unsqueeze(1)
            del nope, rope
            ctx, lse = run(q_rope, q_abs, kv,
                           physical, lengths, float(module.softmax_scale),
                           return_lse=True)
            del q_rope, q_abs
            if not decode:
                del physical, lengths
            out = finish_absorbed_with_sink(module, ctx, lse, hidden, sink_applied=False)
            del ctx, lse
    return module.post_proj_norm(out)
