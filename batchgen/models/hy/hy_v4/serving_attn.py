"""HY4-A49B serving attention fast path (absorbed MLA + FP8 DSA + FP32 sink).

All three serving regimes share the exact same projection, absorption, FP32
learnable-sink scaling, pre-``o_proj`` elementwise sigmoid gate, and intra-group
TP all-reduce:

  - Dense decode (``max_seqlen <= index_topk``): ``mla_paged_decode(..., return_lse=True)``
  - Sparse decode (``max_seqlen > index_topk`` or CUDA graph): page-split FP8
    DSA indexer (``fused_indexer_k_norm_rope_write_fp8`` +
    ``fp8_paged_mqa_logits`` + ``fast_topk_2048_out``) on ``full`` layers,
    reused on ``shared`` layers, followed by ``sparse_mla_decode(..., return_lse=True)``
  - Packed prefill: ``sparse_mla_prefill(..., return_lse=True)`` (or dense FA3
    varlen when ``max_seqlen <= index_topk``), plus async host-KV offload for
    both primary compressed KV and full-layer FP8 page-split indexer keys.

Exact sink identity (no custom attention kernel required):
    Without sink: ``o = sum_j (exp(s_j) / Z) v_j``, ``lse = ln(Z)``.
    With per-head FP32 sink ``s_sink`` (zero value):
    ``o_sink = o * (Z / (Z + exp(s_sink))) = o * sigmoid(lse - s_sink)``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import torch
import torch.nn.functional as F

from batchgen.ops.attention.mla import paged_decode, sparse_dispatch
from batchgen.ops.attention.mla.paged_decode import DecodeSchedule
from batchgen.models.hy.hy_v4.rotary import apply_rope_interleaved

from .fp8_moe import native_linear
from .serving_indexer import _is_sm120

logger = logging.getLogger(__name__)


def mla_paged_decode(query, blocked_k, *args, **kwargs):
    """Require the Triton LSE backend on SM120, including during graph capture."""
    if _is_sm120():
        if blocked_k.dtype != torch.bfloat16:
            raise ValueError("HY4 SM120 paged MLA requires BF16 KV")
        if paged_decode._backend() != "triton-sm120":
            raise RuntimeError("HY4 SM120 paged MLA requires the triton-sm120 backend")
    return paged_decode.mla_paged_decode(query, blocked_k, *args, **kwargs)


def _sm120_sparse_mla(q_pe, q_latent, kv, token_rows, lengths, softmax_scale, return_lse):
    if kv.dtype != torch.bfloat16:
        raise ValueError("HY4 SM120 sparse MLA requires BF16 KV")
    try:
        from batchgen_kernels.triton.sm120_sparse_mla import sm120_sparse_mla_forward
    except ImportError as exc:
        raise RuntimeError("HY4 SM120 requires sm120_sparse_mla_forward") from exc

    result = sm120_sparse_mla_forward(
        q_pe, q_latent, kv, token_rows, lengths, float(softmax_scale), kv_format="bf16",
    )
    return result if return_lse else result[0]


def sparse_mla_decode(
    q_pe, q_latent, blocked_k, token_rows, lengths, softmax_scale, *,
    return_lse=False, num_splits=None,
):
    """FA3's split override does not apply to Triton's internal split scheduler."""
    if _is_sm120():
        return _sm120_sparse_mla(
            q_pe, q_latent, blocked_k, token_rows, lengths, softmax_scale, return_lse,
        )
    return sparse_dispatch.sparse_mla_decode(
        q_pe, q_latent, blocked_k, token_rows, lengths, softmax_scale,
        return_lse=return_lse, num_splits=num_splits,
    )


def sparse_mla_prefill(
    q_pe, q_latent, kv_rows, token_rows, lengths, softmax_scale, *, return_lse=False,
):
    if _is_sm120():
        return _sm120_sparse_mla(
            q_pe, q_latent, kv_rows, token_rows, lengths, softmax_scale, return_lse,
        )
    return sparse_dispatch.sparse_mla_prefill(
        q_pe, q_latent, kv_rows, token_rows, lengths, softmax_scale, return_lse=return_lse,
    )


@dataclass
class HyV4ServingIndexerState:
    """Cross-layer indexer selection carried from each ``full`` layer to its ``shared`` followers."""

    topk_indices: Optional[torch.Tensor] = None
    # Packed prefill causal bounds shared across all 78 layers of one micro-batch.
    causal_starts: Optional[torch.Tensor] = None
    causal_ends: Optional[torch.Tensor] = None
    causal_lengths: Optional[torch.Tensor] = None
    physical_indices: Optional[torch.Tensor] = None
    valid_lengths: Optional[torch.Tensor] = None
    physical_block_table: Optional[torch.Tensor] = None
    physical_page_size: Optional[int] = None


@dataclass
class HyV4VerifyGraphContext:
    """Serving-owned pools and consumers for snapshots exported after replay."""

    primary: object
    auxiliary: object
    max_seqlen: int
    capture_kv: Callable
    last_topk: dict


@dataclass
class HyV4VerifyAttentionContext:
    """Explicit model-layer boundary to caller-owned speculative KV storage.

    ``block_table [N, pages]`` repeats each sequence's page row K+1 times.
    ``write_kv(new_kv, positions)`` writes all flat BF16 primary KV rows before
    attention. On full DSA layers, ``select_topk(q_a, hidden, cos, sin, lengths)``
    writes FP8 e4m3 index keys plus FP32 scales and returns causal logical token
    indices ``[N, topk]`` (unused entries -1). It must apply the per-query lengths
    during scoring, not select from the complete proposal and truncate later.
    Exactly min(causal length, topk width) entries must be valid in each row.
    Shared layers reuse the last full layer's selection. Both callbacks must
    enqueue device work on the calling stream without host synchronization.
    Page tables and causal lengths remain immutable during one verify call;
    physical indices can be shared only for the same table object and page size.
    """

    blocked_k: torch.Tensor
    block_table: torch.Tensor
    write_kv: Callable
    select_topk: Optional[Callable] = None
    tp_comm: Optional[object] = None

    def validate(self, rows, config, device, *, full):
        if (self.blocked_k.ndim != 4 or self.blocked_k.shape[0] == 0 or self.blocked_k.shape[1] == 0
                or self.blocked_k.shape[2:] != (1, config.compressed_kv_dim)
                or self.blocked_k.dtype != torch.bfloat16 or self.blocked_k.device != device):
            raise ValueError("HY4 verify requires BF16 primary KV [pages, page_size, 1, compressed_kv_dim]")
        if (self.block_table.ndim != 2 or self.block_table.shape[0] != rows or self.block_table.shape[1] == 0
                or self.block_table.dtype != torch.int32 or self.block_table.device != device):
            raise ValueError("HY4 verify block_table must be int32 [B*(K+1), pages] on the input device")
        if not callable(self.write_kv):
            raise ValueError("HY4 verify requires an explicit multi-token KV writer")
        if full and not callable(self.select_topk):
            raise ValueError("HY4 verify full DSA layer requires a causal select_topk callback")
        if not full and self.select_topk is not None:
            raise ValueError("HY4 verify shared DSA layer must reuse the preceding full layer selection")


def verify_causal_lengths(prefix_lengths: torch.Tensor, tokens_per_sequence: int) -> torch.Tensor:
    """Sequence-major causal lengths: prefix[b] + 1 .. prefix[b] + K+1."""
    if prefix_lengths.ndim != 1 or prefix_lengths.dtype != torch.int32:
        raise ValueError("HY4 verify prefix_lengths must be a one-dimensional int32 tensor")
    if type(tokens_per_sequence) is not int or tokens_per_sequence < 1:
        raise ValueError("HY4 verify requires K+1 >= 1")
    offsets = torch.arange(1, tokens_per_sequence + 1, dtype=torch.int32,
                           device=prefix_lengths.device)
    return (prefix_lengths.unsqueeze(1) + offsets).reshape(-1).contiguous()


def verify_row_metadata(prefix_lengths, width, valid_token_widths=None):
    """Separate query positions, readable lengths and per-row write permission.

    Even a capped query keeps its own rotary position. Its attention cannot
    read an unwritten tail; a finished sequence reads nothing and writes nothing.
    """
    lengths = verify_causal_lengths(prefix_lengths, width)
    torch._assert_async((prefix_lengths >= 0).all(), "HY4 verify prefixes must be nonnegative")
    positions = lengths - 1
    if valid_token_widths is None:
        valid = torch.ones_like(lengths, dtype=torch.bool)
    else:
        if (valid_token_widths.shape != prefix_lengths.shape
                or valid_token_widths.device != prefix_lengths.device
                or valid_token_widths.dtype not in (torch.int32, torch.int64)):
            raise ValueError("HY4 verify widths must be integer [B] on the input device")
        torch._assert_async(((valid_token_widths >= 0) & (valid_token_widths <= width)).all(),
                            "HY4 verify widths must lie in [0, W]")
        valid_token_widths = valid_token_widths.to(torch.int32)
        offsets = torch.arange(width, device=prefix_lengths.device)
        valid = (offsets[None] < valid_token_widths[:, None]).reshape(-1)
        lengths = torch.minimum(lengths.view(-1, width),
                                (prefix_lengths + valid_token_widths)[:, None])
        lengths = torch.where(valid_token_widths[:, None] > 0, lengths, 0).reshape(-1)
    return positions, lengths, valid


def verify_sparse_mla(
    module, hidden_2d, cos, sin, *, causal_lengths,
    context: HyV4VerifyAttentionContext, indexer_state: HyV4ServingIndexerState,
    full: bool,
):
    """Project and verify N=B*(K+1) independent sparse MLA queries with exact sinks."""
    rows = hidden_2d.shape[0]
    if hidden_2d.ndim != 2 or causal_lengths.shape != (rows,) or causal_lengths.dtype != torch.int32:
        raise ValueError("HY4 verify requires flat hidden rows and int32 per-token causal lengths")
    if rows == 0:
        if full:
            indexer_state.topk_indices = torch.empty(
                (0, module.config.index_topk), dtype=torch.int32, device=hidden_2d.device)
            indexer_state.physical_indices = None
            indexer_state.valid_lengths = None
            indexer_state.physical_block_table = None
            indexer_state.physical_page_size = None
        return hidden_2d.new_empty((0, hidden_2d.shape[-1]))
    context.validate(rows, module.config, hidden_2d.device, full=full)
    if hidden_2d.dtype != torch.bfloat16 or causal_lengths.device != hidden_2d.device:
        raise ValueError("HY4 verify requires BF16 hidden states and causal lengths on the same device")
    if not full and indexer_state.topk_indices is None:
        raise ValueError("HY4 verify shared layer has no preceding full-layer DSA selection")
    q_a, q_nope, q_rope, new_kv, gate_logits = project_mla_2d_with_gate(
        module, hidden_2d, cos, sin,
    )
    context.write_kv(new_kv, causal_lengths - 1)
    if full:
        indexer_state.topk_indices = context.select_topk(q_a, hidden_2d, cos, sin, causal_lengths)
    top_k = indexer_state.topk_indices
    if top_k is None:
        raise ValueError("HY4 verify shared layer has no preceding full-layer DSA selection")
    if (not torch.is_tensor(top_k) or top_k.ndim != 2 or top_k.shape[0] != rows
            or top_k.shape[1] == 0 or top_k.dtype != torch.int32
            or top_k.device != hidden_2d.device):
        raise ValueError("HY4 verify select_topk must return int32 [N, topk] on the input device")
    page_size = context.blocked_k.shape[1]
    reuse_physical = (
        not full and indexer_state.physical_indices is not None
        and indexer_state.valid_lengths is not None
        and indexer_state.physical_block_table is context.block_table
        and indexer_state.physical_page_size == page_size
    )
    out, physical, valid = decode_sparse_mla(
        module, hidden_2d, q_nope, q_rope, context.blocked_k,
        context.block_table, causal_lengths, top_k, page_size,
        physical_indices=indexer_state.physical_indices if reuse_physical else None,
        valid_lengths=indexer_state.valid_lengths if reuse_physical else None,
        return_physical=True, tp_comm=context.tp_comm, gate_logits=gate_logits,
    )
    indexer_state.physical_indices = physical
    indexer_state.valid_lengths = valid
    indexer_state.physical_block_table = context.block_table
    indexer_state.physical_page_size = page_size
    return out


def _project(x, projection, out=None):
    """Run a serving projection at its bound precision."""
    if hasattr(projection, "weight_scale_inv"):
        return native_linear(x, projection, out)
    if not isinstance(projection, torch.nn.Linear) and callable(projection):
        res = projection(x)
        if out is not None:
            out.copy_(res)
            return out
        return res
    weight = projection.weight
    if weight.dtype == torch.float8_e4m3fn:
        raise ValueError("HY4 FP8 projection is missing weight_scale_inv")
    if out is None:
        return F.linear(x, weight)
    return torch.matmul(x, weight.t(), out=out)


def bind_absorbed_kv_weights(module) -> None:
    """Pre-split ``kv_b_proj.weight`` into contiguous ``(w_uk, w_uv)`` for cuBLAS bmm."""
    w = module.kv_b_proj.weight.data
    h_local = module.num_heads
    nope = module.qk_nope_head_dim
    v_dim = module.v_head_dim
    lora = module.config.kv_lora_rank
    view = w.view(h_local, nope + v_dim, lora)
    module._w_uk = view[:, :nope, :].contiguous()
    module._w_uv_t = view[:, nope:, :].transpose(1, 2).contiguous()  # [H_local, lora, v_dim]


@torch.no_grad()
def bind_packed_qkv_gate_weight(module) -> None:
    """Pack Q/KV/gate projections into one contiguous buffer and re-alias views (zero extra HBM)."""
    if getattr(module, "linear_gate", None) is None:
        raise ValueError("HY4 attention requires linear_gate")
    wq = module.q_a_proj.weight.data
    wkv = module.kv_a_proj_with_mqa.weight.data
    wg = module.linear_gate.weight.data
    if hasattr(module.linear_gate, "weight_scale_inv"):
        module._w_qkv_gate = None
        return
    q_rows, kv_rows, g_rows = wq.shape[0], wkv.shape[0], wg.shape[0]
    in_dim = wq.shape[1]
    total_rows = q_rows + kv_rows + g_rows
    s_q = wq.untyped_storage()
    if (
        wq.is_contiguous()
        and wkv.is_contiguous()
        and wg.is_contiguous()
        and wkv.shape[1] == in_dim
        and wg.shape[1] == in_dim
        and wq.dtype == wkv.dtype == wg.dtype
        and s_q._cdata == wkv.untyped_storage()._cdata == wg.untyped_storage()._cdata
        and wq.storage_offset() == 0
        and wkv.storage_offset() == q_rows * in_dim
        and wg.storage_offset() == (q_rows + kv_rows) * in_dim
        and s_q.nbytes() >= total_rows * in_dim * wq.element_size()
    ):
        module._w_qkv_gate = torch.empty(
            0, dtype=wq.dtype, device=wq.device
        ).set_(s_q, 0, (total_rows, in_dim), (in_dim, 1))
        return
    packed = torch.cat((wq, wkv, wg), dim=0).contiguous()
    module._w_qkv_gate = packed
    module.q_a_proj.weight.data = packed[:q_rows]
    module.kv_a_proj_with_mqa.weight.data = packed[q_rows : q_rows + kv_rows]
    module.linear_gate.weight.data = packed[q_rows + kv_rows :]


def _reduce_tp(module, tensor: torch.Tensor, tp_comm=None) -> torch.Tensor:
    tp_size = int(getattr(module, "attn_tp_size", 1))
    if tp_size > 1:
        if tp_comm is not None:
            from torch.distributed import ReduceOp

            with tp_comm.change_state(enable=True):
                tp_comm.all_reduce(tensor, op=ReduceOp.SUM)
        else:
            import torch.distributed as dist

            dist.all_reduce(tensor, group=module.attn_tp_group)
    return tensor


def prefill_cos_sin(rotary, positions, max_pos, *, rope_positions=None):
    """Share one rotation between MLA and DSA without changing packed KV addresses."""
    from .serving_indexer import ensure_rotary_tables

    if rope_positions is not None:
        if rope_positions.shape != (3, positions.numel()):
            raise ValueError("HY4 MRoPE must cover every packed prefill token")
        return rotary(rope_positions)
    cos, sin = ensure_rotary_tables(rotary, max_pos, positions.device)
    rows = positions.long()
    return cos.index_select(0, rows), sin.index_select(0, rows)


def project_mla_2d(
    module,
    hidden_2d: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project 2-D ``[N, H]`` tokens to ``(q_a_norm, q_nope, q_rope, new_kv_576)``."""
    return _project_mla_from_raw(
        module, hidden_2d, F.linear(hidden_2d, module.q_a_proj.weight),
        F.linear(hidden_2d, module.kv_a_proj_with_mqa.weight), cos, sin,
    )


def project_mla_2d_with_gate(
    module,
    hidden_2d: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project Q, KV and the mandatory attention gate in one bound GEMM."""
    if getattr(module, "linear_gate", None) is None:
        raise ValueError("HY4 attention requires linear_gate")
    if hasattr(module.linear_gate, "weight_scale_inv"):
        return (*project_mla_2d(module, hidden_2d, cos, sin),
                _project(hidden_2d, module.linear_gate))
    packed = getattr(module, "_w_qkv_gate", None)
    if packed is None:
        if not getattr(module, "_unbound_qkv_gate_warned", False):
            logger.warning("HY4 Q/KV/gate weight is not bound; using separate projections")
            module._unbound_qkv_gate_warned = True
        return (*project_mla_2d(module, hidden_2d, cos, sin),
                _project(hidden_2d, module.linear_gate))
    raw = F.linear(hidden_2d, packed)
    q_a_raw, kv_a_raw, gate_logits = raw.split(
        [module.q_a_proj.weight.shape[0], module.kv_a_proj_with_mqa.weight.shape[0],
         module.linear_gate.weight.shape[0]], dim=-1,
    )
    return (*_project_mla_from_raw(module, hidden_2d, q_a_raw, kv_a_raw, cos, sin),
            gate_logits)


def _project_mla_from_raw(module, hidden_2d, q_a_raw, kv_a_raw, cos, sin):
    n = hidden_2d.shape[0]
    q_a_norm = module.q_a_layernorm(q_a_raw)
    q = module.q_b_proj(q_a_norm).view(
        n, module.num_heads, module.q_head_dim
    )
    q_nope = q[:, :, : module.qk_nope_head_dim]
    q_rope_in = q[:, :, module.qk_nope_head_dim :]

    kv_lora = module.config.kv_lora_rank
    half_rope = module.qk_rope_head_dim // 2
    if (
        hidden_2d.is_cuda
        and hidden_2d.dtype in (torch.bfloat16, torch.float16)
        and (kv_lora & (kv_lora - 1)) == 0
        and (half_rope & (half_rope - 1)) == 0
    ):
        from batchgen.models.hy.hy_v4.fused_ops import (
            fused_interleaved_rope_q_and_kv,
        )

        q_rope, new_kv = fused_interleaved_rope_q_and_kv(
            q_rope_in,
            kv_a_raw,
            module.kv_a_layernorm.weight,
            cos,
            sin,
            module.kv_a_layernorm.variance_epsilon,
        )
        return q_a_norm, q_nope, q_rope, new_kv

    q_rope = apply_rope_interleaved(
        q_rope_in.transpose(0, 1), cos, sin
    ).transpose(0, 1).contiguous()
    kv_a, k_rope = torch.split(
        kv_a_raw,
        [kv_lora, module.qk_rope_head_dim],
        dim=-1,
    )
    c_kv = module.kv_a_layernorm(kv_a)
    k_rope = apply_rope_interleaved(k_rope.unsqueeze(0), cos, sin).squeeze(0)
    new_kv = torch.cat((c_kv, k_rope), dim=-1).contiguous()
    return q_a_norm, q_nope, q_rope, new_kv


def absorb_q(module, q_nope: torch.Tensor) -> torch.Tensor:
    """``q_nope [N, H_local, 192]`` -> ``q_absorbed [N, H_local, 512]``."""
    w_uk = getattr(module, "_w_uk", None)
    if w_uk is None:
        bind_absorbed_kv_weights(module)
        w_uk = module._w_uk
    # [H_local, N, 192] @ [H_local, 192, 512] -> [H_local, N, 512] -> [N, H_local, 512]
    return torch.bmm(q_nope.transpose(0, 1), w_uk).transpose(0, 1).contiguous()


def finish_absorbed_with_sink(
    module,
    o_latent: torch.Tensor,
    lse: Optional[torch.Tensor],
    hidden_2d: torch.Tensor,
    *,
    gate_logits=None,
    tp_comm=None,
    tp_allreduce_fn=None,
    out_buf=None,
    sink_applied: bool = False,
) -> torch.Tensor:
    """Out-absorb ``o_latent``, apply FP32 learnable sink + sigmoid gate, ``o_proj``, TP reduce.

    Args:
        o_latent: ``[N, 1, H_local, 512]`` or ``[N, H_local, 512]`` absorbed MLA output.
        lse: natural-log softmax LSE from FlashMLA or FA3, shaped ``[N, H_local, 1]``,
            ``[N, H_local]``, or ``[H_local, N]`` (caller normalizes to ``[N, H_local]``).
            May be ``None`` only when ``sink_applied=True`` (kernel applied sink natively).
        hidden_2d: ``[N, hidden]`` pre-attention normalized hidden states.
        gate_logits: optional precomputed linear-gate projection, before sigmoid.
        tp_allreduce_fn: optional callable reducing and returning the output tensor.
        out_buf: optional ``[N, hidden]`` projection destination, used without a copy.
        sink_applied: True when the attention kernel already applied ``learnable_sink_param``.
    """
    n = hidden_2d.shape[0]
    h_local = module.num_heads
    if o_latent.ndim == 4:
        o_latent = o_latent.squeeze(1)
    w_uv_t = getattr(module, "_w_uv_t", None)
    if w_uv_t is None:
        bind_absorbed_kv_weights(module)
        w_uv_t = module._w_uv_t

    # [H_local, N, 512] @ [H_local, 512, 256] -> [N, H_local, 256]
    o_v = torch.bmm(o_latent.transpose(0, 1), w_uv_t).transpose(0, 1)
    del o_latent

    if gate_logits is None:
        if getattr(module, "linear_gate", None) is None:
            raise ValueError("HY4 attention requires linear_gate or precomputed gate_logits")
        gate_logits = _project(hidden_2d, module.linear_gate)
    if sink_applied:
        if o_v.is_cuda and o_v.dtype in (torch.bfloat16, torch.float16):
            from batchgen.models.hy.hy_v4.fused_ops import fused_sigmoid_gate

            gated = fused_sigmoid_gate(o_v, gate_logits)
        else:
            gate = torch.sigmoid(gate_logits.float()).view(n, h_local, module.v_head_dim)
            gated = (o_v.float() * gate).to(hidden_2d.dtype).reshape(n, h_local * module.v_head_dim)
            del gate
        del o_v, gate_logits
    else:
        if lse is None:
            raise ValueError("HY4 attention requires LSE when sink_applied=False")
        lse_nh = _normalize_lse_nh(lse, n, h_local)
        if o_v.is_cuda and o_v.dtype in (torch.bfloat16, torch.float16):
            from batchgen.models.hy.hy_v4.fused_ops import fused_sink_sigmoid_gate

            gated = fused_sink_sigmoid_gate(
                o_v, lse_nh, module.learnable_sink_param, gate_logits
            )
        else:
            sink = module.learnable_sink_param.float().view(1, h_local, 1)
            sink_scale = torch.sigmoid(lse_nh.unsqueeze(-1) - sink)
            gate = torch.sigmoid(gate_logits.float()).view(
                n, h_local, module.v_head_dim
            )
            gated = (o_v.float() * sink_scale * gate).to(hidden_2d.dtype).reshape(
                n, h_local * module.v_head_dim
            )
        del o_v, gate_logits, lse_nh
    if out_buf is None:
        out = _project(gated, module.o_proj)
    else:
        expected = (n, module.o_proj.weight.shape[0])
        if (out_buf.shape != expected or out_buf.dtype != gated.dtype
                or out_buf.device != gated.device):
            raise ValueError("HY4 attention out_buf has incompatible shape, dtype or device")
        out = _project(gated, module.o_proj, out=out_buf)
    del gated
    if tp_allreduce_fn is not None:
        return tp_allreduce_fn(out)
    return _reduce_tp(module, out, tp_comm=tp_comm)


def _normalize_lse_nh(
    lse: torch.Tensor, n: int, h_local: int, *, layout: str = "nh"
) -> torch.Tensor:
    """Normalize FlashMLA / FA3 natural-log LSE to FP32 ``[N, H_local]``.

    ``layout`` disambiguates 2-D ``[N, H_local]`` vs ``[H_local, N]`` when
    ``n == h_local`` (e.g. ``B = H_local = 8`` under TP=8): FA3 varlen returns
    ``[H_local, total_q]`` (``layout="hn"``), whereas FlashMLA / FA3 kvcache
    return 3-D ``[B, H_local, 1]`` (or ``[B, 1, H_local]``).
    """
    t = lse.float()
    if t.ndim == 3:
        if t.shape == (n, h_local, 1):
            return t.squeeze(-1)
        if t.shape == (n, 1, h_local):
            return t.squeeze(1)
    if t.ndim == 2:
        if layout == "hn":
            if t.shape == (h_local, n):
                return t.transpose(0, 1)
        elif layout == "nh":
            if t.shape == (n, h_local):
                return t
        else:
            raise ValueError(f"HY4 serving attention: unknown LSE layout {layout!r}")
    raise ValueError(
        f"HY4 serving attention: unexpected LSE shape {tuple(lse.shape)} "
        f"for N={n}, H_local={h_local}, layout={layout!r}"
    )


def finish_dense_with_sink(
    module,
    o_v: torch.Tensor,
    lse: torch.Tensor,
    hidden_2d: torch.Tensor,
    *,
    lse_layout: str = "hn",
    tp_comm=None,
) -> torch.Tensor:
    """Apply FP32 learnable sink + pre-``o_proj`` sigmoid gate on uncompressed ``o_v [N, H_local, 256]``."""
    n = hidden_2d.shape[0]
    h_local = module.num_heads
    lse_nh = _normalize_lse_nh(lse, n, h_local, layout=lse_layout)
    gate_logits = _project(hidden_2d, module.linear_gate)
    if o_v.is_cuda and o_v.dtype in (torch.bfloat16, torch.float16):
        from batchgen.models.hy.hy_v4.fused_ops import fused_sink_sigmoid_gate

        gated = fused_sink_sigmoid_gate(
            o_v, lse_nh, module.learnable_sink_param, gate_logits
        )
    else:
        sink = module.learnable_sink_param.float().view(1, h_local, 1)
        sink_scale = torch.sigmoid(lse_nh.unsqueeze(-1) - sink)
        gate = torch.sigmoid(gate_logits.float()).view(
            n, h_local, module.v_head_dim
        )
        gated = (o_v.float() * sink_scale * gate).to(hidden_2d.dtype).reshape(
            n, h_local * module.v_head_dim
        )
    del o_v, gate_logits, lse_nh
    out = _project(gated, module.o_proj)
    del gated
    return _reduce_tp(module, out, tp_comm=tp_comm)


def decode_dense_mla(
    module,
    hidden_2d: torch.Tensor,
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    blocked_k: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    *,
    schedule: Optional[DecodeSchedule] = None,
    flashinfer_plan=None,
) -> torch.Tensor:
    """Dense paged absorbed MLA decode with exact FP32 learnable sink."""
    q_abs = absorb_q(module, q_nope)
    query = torch.cat((q_abs, q_rope), dim=-1).unsqueeze(1).to(blocked_k.dtype).contiguous()
    o_latent, lse = mla_paged_decode(
        query,
        blocked_k,
        block_table,
        cache_seqlens,
        module.config.kv_lora_rank,
        float(module.softmax_scale),
        schedule=schedule,
        flashinfer_plan=flashinfer_plan,
        return_lse=True,
    )
    return finish_absorbed_with_sink(module, o_latent, lse, hidden_2d)


def decode_sparse_mla(
    module,
    hidden_2d: torch.Tensor,
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    blocked_k: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    top_k: Optional[torch.Tensor],
    page_size: int,
    *,
    num_valid_tokens: Optional[torch.Tensor] = None,
    physical_indices: Optional[torch.Tensor] = None,
    valid_lengths: Optional[torch.Tensor] = None,
    return_physical: bool = False,
    tp_comm=None,
    gate_logits: Optional[torch.Tensor] = None,
):
    """Sparse paged absorbed MLA decode with exact FP32 learnable sink."""
    if physical_indices is None or valid_lengths is None:
        from batchgen_kernels.attention.dsa.selected_page_table import (
            transform_selected_positions_out,
        )

        if top_k is None:
            raise ValueError("decode_sparse_mla requires top_k or precomputed physical_indices")
        bsz, width = top_k.shape
        device = block_table.device
        physical_indices = torch.empty(bsz, width, dtype=torch.int32, device=device)
        valid_lengths = torch.empty(bsz, dtype=torch.int32, device=device)
        transform_selected_positions_out(
            block_table,
            cache_seqlens.to(device=device, dtype=torch.int32),
            top_k.to(device),
            physical_indices,
            valid_lengths,
            page_size=int(page_size),
            num_valid_tokens=num_valid_tokens,
        )
    q_abs = absorb_q(module, q_nope)
    o_latent, lse = sparse_mla_decode(
        q_rope.unsqueeze(1).to(blocked_k.dtype).contiguous(),
        q_abs.unsqueeze(1).to(blocked_k.dtype).contiguous(),
        blocked_k,
        physical_indices,
        valid_lengths,
        float(module.softmax_scale),
        return_lse=True,
    )
    valid = cache_seqlens > 0
    o_latent = torch.where(valid.reshape(-1, *([1] * (o_latent.ndim - 1))), o_latent, 0)
    lse = torch.where(valid.reshape(-1, *([1] * (lse.ndim - 1))), lse, 0)
    out = finish_absorbed_with_sink(
        module, o_latent, lse, hidden_2d, tp_comm=tp_comm, gate_logits=gate_logits,
    )
    if return_physical:
        return out, physical_indices, valid_lengths
    return out


def prefill_dense_varlen_mla(
    module,
    hidden_2d: torch.Tensor,
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    new_kv: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    *,
    sliding_window: Optional[int] = None,
    flashinfer_plan=None,
) -> torch.Tensor:
    """Packed causal prefill via FlashInfer (including SWA) or full-context FA3."""
    from batchgen.ops.attention.gqa.flashinfer_gqa import (
        is_blackwell,
        prepare_ragged,
        ragged_attention,
    )

    blackwell = is_blackwell()
    if not blackwell and sliding_window is not None and max_seqlen > sliding_window:
        raise ValueError("HY4 dense FA3 prefill cannot enforce sliding_window")

    t = hidden_2d.shape[0]
    h_local = module.num_heads
    lora = module.config.kv_lora_rank
    c_kv, k_rope = torch.split(new_kv, [lora, module.qk_rope_head_dim], dim=-1)
    kv_b = F.linear(c_kv, module.kv_b_proj.weight).view(
        t, h_local, module.qk_nope_head_dim + module.v_head_dim
    )
    k_nope, v = torch.split(kv_b, [module.qk_nope_head_dim, module.v_head_dim], dim=-1)
    q = torch.cat((q_nope, q_rope), dim=-1).contiguous()
    k = torch.cat(
        (k_nope, k_rope.unsqueeze(1).expand(t, h_local, module.qk_rope_head_dim)),
        dim=-1,
    ).contiguous()
    v = v.contiguous()
    if blackwell:
        if flashinfer_plan is None:
            cu_cpu = cu_seqlens.detach().cpu().to(torch.int32)
            flashinfer_plan = prepare_ragged(
                cu_cpu,
                cu_cpu,
                num_q_heads=h_local,
                num_kv_heads=h_local,
                head_dim_qk=q.shape[-1],
                head_dim_vo=v.shape[-1],
                dtype=q.dtype,
                device=q.device,
                softmax_scale=float(module.softmax_scale),
                sliding_window=sliding_window,
            )
        out, lse = ragged_attention(
            q, k, v, flashinfer_plan=flashinfer_plan,
            softmax_scale=float(module.softmax_scale), sliding_window=sliding_window, return_lse=True,
        )
    else:
        from flash_attn_interface import _flash_attn_forward

        out, lse, *_ = _flash_attn_forward(
            q=q,
            k=k,
            v=v,
            k_new=None,
            v_new=None,
            qv=None,
            out=None,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            cu_seqlens_k_new=None,
            seqused_q=None,
            seqused_k=None,
            max_seqlen_q=int(max_seqlen),
            max_seqlen_k=int(max_seqlen),
            page_table=None,
            kv_batch_idx=None,
            leftpad_k=None,
            rotary_cos=None,
            rotary_sin=None,
            seqlens_rotary=None,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            softmax_scale=float(module.softmax_scale),
            causal=True,
        )
    return finish_dense_with_sink(module, out, lse, hidden_2d)


def prefill_sparse_mla(
    module,
    hidden_2d: torch.Tensor,
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    new_kv: torch.Tensor,
    topk_indices: torch.Tensor,
    causal_lengths: torch.Tensor,
) -> torch.Tensor:
    """Packed sparse absorbed MLA prefill (``max_seqlen > index_topk``)."""
    q_abs = absorb_q(module, q_nope)
    active_lengths = causal_lengths.clamp(max=topk_indices.shape[1]).to(torch.int32).contiguous()
    o_latent, lse = sparse_mla_prefill(
        q_rope.unsqueeze(1).to(new_kv.dtype).contiguous(),
        q_abs.unsqueeze(1).to(new_kv.dtype).contiguous(),
        new_kv,
        topk_indices.to(torch.int32).contiguous(),
        active_lengths,
        float(module.softmax_scale),
        return_lse=True,
    )
    del q_abs, active_lengths
    return finish_absorbed_with_sink(module, o_latent, lse, hidden_2d)
