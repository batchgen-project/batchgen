"""Precision-preserving Flash MLA projections and packed sparse attention."""
import torch
from torch import nn

from ..hy_v4.serving_attn import (
    _normalize_lse_nh, absorb_q, finish_absorbed_with_sink,
    prefill_dense_varlen_mla, project_mla_2d,
)
from batchgen.attention.mla.sparse_dispatch import sparse_mla_decode, sparse_mla_prefill
from .serving_swa import swa_rows

_PREFILL_ATTN_TILE_ROWS = 32768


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
        from batchgen.quantization.act_quant import act_quant
        from batchgen.gemm.w8a8_deepgemm import w8a8_deepgemm
        if x.dtype != torch.bfloat16 or x.shape[-1] != self.weight.shape[-1]:
            raise ValueError("Block-FP8 projection requires BF16 activations matching weight K")
        q, scales = act_quant(x.contiguous(), block_size=128, scale_tma_aligned=True)
        return w8a8_deepgemm(q, scales, self.weight, self.scale_inv)


def attention(module, hidden, positions, slots, block_table, kv_slots, kv_store, *,
              decode, index_rows=None, dense_cu_seqlens=None, max_fresh_length=None,
              rotary_pair=None, swa_cached=None, dense_dsa_cached=None,
              kv_staging_row=None, stage_kv_slots=None):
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
                                      max_fresh_length)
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
            # Tile absorb_q so long prefill chunks avoid a simultaneous
            # multi-GiB bmm + transpose.contiguous() peak allocation.
            q_abs = None
            for start in range(0, n_rows, _PREFILL_ATTN_TILE_ROWS):
                stop = min(start + _PREFILL_ATTN_TILE_ROWS, n_rows)
                tile_q = absorb_q(module, nope[start:stop])
                if q_abs is None:
                    q_abs = torch.empty(
                        (n_rows, 1, tile_q.shape[1], tile_q.shape[2]),
                        dtype=tile_q.dtype, device=tile_q.device,
                    )
                q_abs[start:stop, 0] = tile_q
        else:
            q_abs = absorb_q(module, nope).unsqueeze(1)
        del nope, rope
        ctx, lse = run(q_rope, q_abs, kv,
                       physical, lengths, float(module.softmax_scale), return_lse=True)
        del q_rope, q_abs
        if not decode:
            del physical, lengths
        if not decode and n_rows > _PREFILL_ATTN_TILE_ROWS:
            # Tile out-absorb + sink-sigmoid gate so long prefill chunks
            # do not hold coexisting multi-GiB o_v, gate_logits, and gated buffers.
            lse_nh = _normalize_lse_nh(lse, n_rows, module.num_heads)
            out = None
            for start in range(0, n_rows, _PREFILL_ATTN_TILE_ROWS):
                stop = min(start + _PREFILL_ATTN_TILE_ROWS, n_rows)
                tile_out = finish_absorbed_with_sink(
                    module, ctx[start:stop], lse_nh[start:stop], hidden[start:stop],
                )
                if out is None:
                    out = torch.empty((n_rows, tile_out.shape[-1]), dtype=tile_out.dtype, device=tile_out.device)
                out[start:stop] = tile_out
            del lse_nh
        else:
            out = finish_absorbed_with_sink(module, ctx, lse, hidden)
        del ctx, lse
    return module.post_proj_norm(out)
