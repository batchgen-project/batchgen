"""Precision-preserving Flash MLA projections and packed sparse attention."""
import torch
from torch import nn

from batchgen_kernels.ue8m0 import ceil_to_ue8m0, uses_ue8m0

from ..hy_v4.serving_attn import (
    absorb_q, finish_absorbed_with_sink, prefill_dense_varlen_mla, project_mla_2d,
)
from batchgen.ops.attention.mla.sparse_dispatch import sparse_mla_decode, sparse_mla_prefill
from .serving_swa import swa_rows

_PREFILL_ATTN_TILE_ROWS = 32768


def requantize_block_fp8_to_ue8m0(weight, scale_inv, *, block_size=128):
    """Rescale 2-D or 3-D block-FP8 E4M3 weights to exact UE8M0 power-of-two scales.

    Weights whose scales are already UE8M0 retain their exact bytes. Runs
    without host/device synchronization on CUDA.
    """
    if weight.dtype != torch.float8_e4m3fn:
        raise ValueError(f"Expected float8_e4m3fn weights, got {weight.dtype}")
    if scale_inv.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"Expected bf16 or fp32 block scales, got {scale_inv.dtype}")
    if weight.ndim not in (2, 3):
        raise ValueError(f"Expected 2-D or 3-D FP8 weight tensor, got shape {tuple(weight.shape)}")
    *prefix, rows, cols = weight.shape
    expected_scale_shape = (*prefix, (rows + block_size - 1) // block_size, (cols + block_size - 1) // block_size)
    if tuple(scale_inv.shape) != expected_scale_shape:
        raise ValueError(
            f"Invalid FP8 scale shape {tuple(scale_inv.shape)} for weight {tuple(weight.shape)}"
        )
    weight = weight.contiguous()
    old_scale = scale_inv.float().contiguous()
    new_scale = ceil_to_ue8m0(old_scale)
    values = weight.float()
    finite = torch.isfinite(values).all()
    if weight.device.type == "cuda":
        torch._assert_async(finite, "non-finite FP8 weight during UE8M0 preparation")
    elif not bool(finite):
        raise ValueError("non-finite FP8 weight during UE8M0 preparation")
    if rows % block_size == 0 and cols % block_size == 0:
        rb, cb = rows // block_size, cols // block_size
        values_b = values.view(*prefix, rb, block_size, cb, block_size)
        old_b = old_scale.unsqueeze(-2).unsqueeze(-1)
        new_b = new_scale.unsqueeze(-2).unsqueeze(-1)
        converted_b = (values_b * (old_b / new_b)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        converted = torch.where(
            old_b == new_b,
            weight.view(*prefix, rb, block_size, cb, block_size),
            converted_b,
        ).view_as(weight)
    else:
        old = old_scale.repeat_interleave(block_size, -2).repeat_interleave(block_size, -1)[..., :rows, :cols]
        new = new_scale.repeat_interleave(block_size, -2).repeat_interleave(block_size, -1)[..., :rows, :cols]
        converted = (values * (old / new)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        converted = torch.where(old == new, weight, converted)
    return converted.contiguous(), new_scale.contiguous()


class BlockFP8Linear(nn.Module):
    def __init__(self, weight, scale_inv):
        super().__init__()
        if (weight.dtype != torch.float8_e4m3fn or scale_inv.dtype not in (torch.bfloat16, torch.float32)
                or scale_inv.shape != tuple((d + 127) // 128 for d in weight.shape)
                or weight.ndim != 2):
            raise ValueError("Invalid released 128x128 block-FP8 projection")
        weight_c = weight.contiguous()
        scale_f32 = scale_inv.float().contiguous()
        if uses_ue8m0(weight_c.device):
            weight_c, scale_f32 = requantize_block_fp8_to_ue8m0(weight_c, scale_f32)
        self.register_buffer("weight", weight_c)
        self.register_buffer("scale_inv", scale_f32)

    def forward(self, x):
        from batchgen.ops.quantization.act_quant import act_quant
        from batchgen.ops.gemm.w8a8_deepgemm import w8a8_deepgemm
        if x.dtype != torch.bfloat16 or x.shape[-1] != self.weight.shape[-1]:
            raise ValueError("Block-FP8 projection requires BF16 activations matching weight K")
        q, scales = act_quant(x.contiguous(), block_size=128, scale_tma_aligned=True)
        return w8a8_deepgemm(q, scales, self.weight, self.scale_inv)


def attention(module, hidden, positions, slots, block_table, kv_slots, kv_store, *,
              decode, index_rows=None, dense_cu_seqlens=None, max_fresh_length=None,
              dense_flashinfer_plan=None, rotary_pair=None, swa_cached=None,
              dense_dsa_cached=None, kv_staging_row=None, stage_kv_slots=None):
    """index_rows updates the compressed group state and returns logical indices."""
    cos, sin = module.rotary_emb(positions) if rotary_pair is None else rotary_pair
    qc, nope, rope, new_kv = project_mla_2d(module, hidden, cos, sin)
    page_size = kv_store.size(1)
    if decode:
        if kv_staging_row is not None:
            if stage_kv_slots is None:
                raise ValueError("Decode KV staging requires explicit unmasked stage_kv_slots")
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
        kv_store.view(-1, 576).index_copy_(0, kv_slots.long(), new_kv)
    dsa = module.compressed_indexer is not None
    if dsa:
        if index_rows is None:
            raise ValueError("DSA requires its compressed index state")
        logical = index_rows(module.compressed_indexer, hidden, qc)
    if dense_cu_seqlens is not None:
        if decode or max_fresh_length is None or max_fresh_length > (2048 if dsa else 512):
            raise ValueError("Dense prefill needs fresh sequences within the exact causal window")
        del qc
        out = prefill_dense_varlen_mla(module, hidden, nope, rope, new_kv, dense_cu_seqlens,
                                      max_fresh_length, flashinfer_plan=dense_flashinfer_plan)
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
        kv = kv_store if decode else kv_store.view(-1, 576)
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
                tile_out = finish_absorbed_with_sink(module, ctx_tile, lse_tile, hidden[start:stop])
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
                           physical, lengths, float(module.softmax_scale), return_lse=True)
            del q_rope, q_abs
            if not decode:
                del physical, lengths
            out = finish_absorbed_with_sink(module, ctx, lse, hidden)
            del ctx, lse
    return module.post_proj_norm(out)
