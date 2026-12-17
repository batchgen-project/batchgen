"""Sparse MLA attention over indexer-selected tokens: one semantic op per phase,
capability-selected kernel.

The op (decode and prefill alike), per query row ``n`` and head ``h``::

    out[n, h] = sum_j softmax_j(scale * (q_latent[n, h] . c_j + q_pe[n, h] . k_pe_j)) c_j

over the token rows ``j in token_rows[n, :lengths[n]]`` of a latent KV whose
row is ``[c (kv_lora_rank) | k_pe (rope)]`` (576 = 512 + 64 for Kimi-K3.1).
Entries at or beyond ``lengths[n]`` are never read. A row of length 0 selects
nothing; its output is unspecified and must not be consumed (graph padding).

Contract (all architectures):
    q_pe        [N, 1, H, rope]  BF16
    q_latent    [N, 1, H, lora]  BF16, the absorbed query
    token_rows  [N, topk]        int32 KV row ids (decode: page * S + offset)
    lengths     [N]              int32, active prefix of ``token_rows``
    returns     [N, 1, H, lora]  BF16
Decode reads the paged latent cache ``blocked_k [P, S, 1, rope + lora]``;
prefill reads flat latent rows ``kv_rows [R, rope + lora]``.

Backends (resolved once per process from the device capability):
    9.0  -> FlashAttention-3 ``qv`` for BF16, Triton for packed fp8_ds_mla;
    10.x -> decode: flashinfer ``trtllm_batch_decode_with_kv_cache_mla``,
            trtllm-gen sparse MLA (token-row page table, ``seq_lens`` = the
            active top-k length, BF16 KV unchanged);
            prefill: ``flash_mla.flash_mla_sparse_fwd`` on its legacy SM10x
            kernels (``d_qk`` 576), query heads zero-padded to the kernel's
            64/128 head tile, ``topk_length`` = the active length.
    12.0 -> SM120 Triton sparse MLA over BF16 or packed fp8_ds_mla rows.
On SM10x, requests for LSE use the sparse BF16 FlashMLA kernel in both
phases. Decode passes a flat view of the same paged KV storage; natural-log
statistics are returned as [N, H, 1] without scaling.
Anything else fails loud.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import torch

from batchgen.ops.attention.mla import trtllm_gen_mla
from batchgen.eventlog import process as eventlog_process

_BACKEND: Optional[str] = None
#: Phases already announced in this process (one INFO line each, so a log
#: shows which sparse kernel served a run without per-call logging).
_ANNOUNCED: set = set()
_DEFERRED_ANNOUNCES: list[tuple[str, str, int, int, int]] = []
_ANNOUNCE_FORMAT = "[sparse-mla] first sparse %s on backend %s: rows=%d heads=%d topk=%d"
#: flash_mla sparse prefill runs only 64- or 128-head query tiles.
_FLASHMLA_PREFILL_HEAD_TILES = (64, 128)
#: The legacy SM10x sparse prefill consumes the top-k in blocks of this width.
_FLASHMLA_PREFILL_TOPK_BLOCK = 128
#: Query rows per prefill launch: bounds the padded-head query and output
#: buffers (rows are independent, so chunking does not change the result).
_FLASHMLA_PREFILL_ROW_CHUNK = 8192

#: Third-party callables each backend reaches (startup preload checks them).
SITE_SYMBOLS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "fa3": {"flash_attn_interface": ("flash_attn_with_kvcache",)},
    "blackwell": {
        **trtllm_gen_mla.SITE_SYMBOLS,
        "flash_mla": ("flash_mla_sparse_fwd",),
    },
    "sm120": {"batchgen_kernels.triton.sm120_sparse_mla": ("sm120_sparse_mla_forward",)},
}

#: An input the selected sparse MLA kernel cannot run (the error the shared
#: trtllm-gen launch raises too).
SparseMlaShapeError = trtllm_gen_mla.MlaShapeError


def _backend() -> str:
    global _BACKEND
    if _BACKEND is None:
        major, minor = torch.cuda.get_device_capability()
        if (major, minor) == (9, 0):
            _BACKEND = "fa3"
        elif major == 10:
            _BACKEND = "blackwell"
        elif (major, minor) == (12, 0):
            _BACKEND = "sm120"
        else:
            raise RuntimeError(
                f"no sparse MLA attention backend for compute capability {major}.{minor}"
            )
    return _BACKEND


def site_symbols() -> Dict[str, Tuple[str, ...]]:
    """``{module: callables}`` the selected backend calls."""
    return SITE_SYMBOLS[_backend()]


def graph_capturable() -> bool:
    """Whether the selected sparse DECODE kernel can be captured in a CUDA graph.

    FA3 captures. The flashinfer trtllm-gen sparse call is one functional
    launch over a process-lifetime workspace with device-side lengths and a
    static ``max_seq_len`` (the top-k width): no per-call plan and no host
    synchronization; a captured replay on sm_103 matched the eager call
    bitwise on new inputs at K3.1 shapes. The dense seam
    (``paged_decode.graph_capturable``) runs the same launch
    (``trtllm_gen_mla``); the planner requires both.
    """
    return _backend() in ("fa3", "blackwell", "sm120")


# --------------------------------------------------------------------------- #
#  Hopper: FlashAttention-3 qv over a page-size-1 latent view                  #
# --------------------------------------------------------------------------- #


def _fa3_with_kvcache():
    from flash_attn_interface import flash_attn_with_kvcache

    return flash_attn_with_kvcache


def _fa3_num_splits() -> int:
    from batchgen.ops.attention.dsa.fa3_split_policy import GLM5_SPARSE_FA3_NUM_SPLITS

    return GLM5_SPARSE_FA3_NUM_SPLITS


def _fa3_sparse(
    q_pe,
    q_latent,
    flat_kv,
    token_rows,
    lengths,
    softmax_scale,
    *,
    return_lse: bool = False,
    num_splits: Optional[int] = None,
):
    lora = q_latent.shape[-1]
    resolved_splits = _fa3_num_splits() if num_splits is None else int(num_splits)
    res = _fa3_with_kvcache()(
        q=q_pe,
        k_cache=flat_kv[..., lora:],
        v_cache=flat_kv[..., :lora],
        qv=q_latent,
        page_table=token_rows,
        cache_seqlens=lengths,
        softmax_scale=float(softmax_scale),
        causal=True,
        num_splits=resolved_splits,
        return_softmax_lse=return_lse,
    )
    if return_lse:
        # Upstream FA3 flash_attn_with_kvcache returns (out, softmax_lse, *rest).
        return res[0], res[1]
    return res


# --------------------------------------------------------------------------- #
#  Blackwell                                                                   #
# --------------------------------------------------------------------------- #


def _trtllm_sparse_decode(q_pe, q_latent, blocked_k, token_rows, lengths, softmax_scale):
    lora = q_latent.shape[-1]
    topk = int(token_rows.shape[1])
    # A length-0 padding row runs as length 1 over its -1 slot: output 0.
    return trtllm_gen_mla.trtllm_gen_mla_decode(
        torch.cat([q_latent, q_pe], dim=-1),
        blocked_k,
        token_rows.unsqueeze(1),
        lengths,
        kv_lora_rank=lora,
        max_seq_len=topk,
        softmax_scale=softmax_scale,
        sparse_top_k=topk,
    )


def dense_token_rows(page_table, cache_seqlens, page_size, max_tokens):
    """Select a complete dense prefix for the graph-capturable sparse kernel.

    The caller's dense regime guarantees every length is <= max_tokens. Only
    integer metadata is materialized; the latent KV cache remains a view.
    """
    offsets = torch.arange(max_tokens, dtype=torch.int32, device=page_table.device)
    columns = (offsets // page_size).clamp(max=page_table.shape[1] - 1)
    pages = page_table[:, columns]
    rows = pages * page_size + offsets % page_size
    rows = torch.where(offsets[None, :] < cache_seqlens[:, None], rows, -1)
    return rows.to(torch.int32), cache_seqlens.to(torch.int32)


def _flashmla_sparse_prefill(q_pe, q_latent, kv_rows, token_rows, lengths, softmax_scale,
                             *, return_lse=False):
    from flash_mla import flash_mla_sparse_fwd

    total, _, num_heads, lora = q_latent.shape
    rope = q_pe.shape[-1]
    width = lora + rope
    if kv_rows.dim() != 2 or kv_rows.shape[-1] != width:
        raise SparseMlaShapeError(
            f"kv_rows must be [R, {width}], got {tuple(kv_rows.shape)}"
        )
    head_tile = next((t for t in _FLASHMLA_PREFILL_HEAD_TILES if num_heads <= t), None)
    if head_tile is None:
        raise SparseMlaShapeError(
            f"flash_mla sparse prefill runs at most {_FLASHMLA_PREFILL_HEAD_TILES[-1]} "
            f"query heads, got {num_heads}"
        )
    topk = int(token_rows.shape[1])
    if topk % _FLASHMLA_PREFILL_TOPK_BLOCK != 0:
        raise SparseMlaShapeError(
            f"flash_mla sparse prefill needs a top-k width that is a multiple of "
            f"{_FLASHMLA_PREFILL_TOPK_BLOCK}, got {topk}"
        )
    kv = kv_rows.view(-1, 1, width)
    out = q_latent.new_empty((total, 1, num_heads, lora))
    lse = torch.empty((total, num_heads, 1), dtype=torch.float32, device=q_latent.device) if return_lse else None
    for start in range(0, total, _FLASHMLA_PREFILL_ROW_CHUNK):
        end = min(start + _FLASHMLA_PREFILL_ROW_CHUNK, total)
        rows = end - start
        query = q_latent.new_zeros((rows, head_tile, width))
        query[:, :num_heads, :lora] = q_latent[start:end, 0]
        query[:, :num_heads, lora:] = q_pe[start:end, 0]
        result = flash_mla_sparse_fwd(
            query,
            kv,
            token_rows[start:end].to(torch.int32).contiguous().view(rows, 1, topk),
            float(softmax_scale),
            d_v=lora,
            topk_length=lengths[start:end].to(torch.int32).contiguous(),
            use_legacy=True,
            return_log2_lse=None if return_lse else False,
        )
        out[start:end, 0] = result[0][:, :num_heads]
        if return_lse:
            # FlashMLA returns natural-log [query, head] statistics.
            lse[start:end, :, 0] = result[2][:, :num_heads]
    if return_lse:
        empty = lengths == 0
        return out.masked_fill(empty[:, None, None, None], 0), lse.masked_fill(empty[:, None, None], -torch.inf)
    return out


# --------------------------------------------------------------------------- #
#  Triton sparse attention
# --------------------------------------------------------------------------- #


def _sparse_backend(kv):
    backend = _backend()
    if kv.dtype != torch.uint8:
        return backend
    if backend not in ("fa3", "sm120"):
        raise SparseMlaShapeError("fp8_ds_mla requires Hopper or SM120")
    return "triton_fp8_ds_mla"


def _triton_sparse(q_pe, q_latent, kv, token_rows, lengths, softmax_scale, return_lse):
    from batchgen_kernels.triton.sm120_sparse_mla import sm120_sparse_mla_forward

    result = sm120_sparse_mla_forward(
        q_pe, q_latent, kv, token_rows, lengths, softmax_scale,
        kv_format="fp8_ds_mla" if kv.dtype == torch.uint8 else "bf16",
    )
    return result if return_lse else result[0]


# --------------------------------------------------------------------------- #
#  The op                                                                      #
# --------------------------------------------------------------------------- #


def defer_announcements():
    return eventlog_process.defer_startup_logs()


def flush_deferred_announcements() -> None:
    eventlog_process.flush_deferred_startup_logs()


def discard_deferred_announcements() -> None:
    eventlog_process.discard_deferred_startup_logs(tag="sparse_dispatch")


def _announce(phase: str, q_latent: torch.Tensor, token_rows: torch.Tensor, *,
              backend: Optional[str] = None) -> None:
    if phase in _ANNOUNCED:
        return
    _ANNOUNCED.add(phase)
    entry = (phase, backend or _backend(), q_latent.shape[0], q_latent.shape[2], token_rows.shape[1])
    _DEFERRED_ANNOUNCES.append(entry)

    def emit():
        _DEFERRED_ANNOUNCES.remove(entry)
        logging.info(_ANNOUNCE_FORMAT, *entry)

    def discard():
        _DEFERRED_ANNOUNCES.remove(entry)
        _ANNOUNCED.discard(phase)

    eventlog_process.emit_or_defer_startup_log(emit, on_discard=discard, tag="sparse_dispatch")


def sparse_mla_decode(
    q_pe: torch.Tensor,
    q_latent: torch.Tensor,
    blocked_k: torch.Tensor,
    token_rows: torch.Tensor,
    lengths: torch.Tensor,
    softmax_scale: float,
    *,
    return_lse: bool = False,
    num_splits: Optional[int] = None,
):
    """Decode: one query token per row over the paged latent cache."""
    backend = _sparse_backend(blocked_k)
    _announce("decode", q_latent, token_rows, backend=backend)
    if backend in ("sm120", "triton_fp8_ds_mla"):
        return _triton_sparse(q_pe, q_latent, blocked_k, token_rows, lengths, softmax_scale, return_lse)
    if backend == "fa3":
        flat_kv = blocked_k.view(-1, 1, 1, blocked_k.shape[-1])
        return _fa3_sparse(
            q_pe, q_latent, flat_kv, token_rows, lengths, softmax_scale,
            return_lse=return_lse,
            num_splits=num_splits,
        )
    if return_lse:
        return _flashmla_sparse_prefill(
            q_pe, q_latent, blocked_k.view(-1, blocked_k.shape[-1]),
            token_rows, lengths, softmax_scale, return_lse=True,
        )
    return _trtllm_sparse_decode(q_pe, q_latent, blocked_k, token_rows, lengths, softmax_scale)


def sparse_mla_prefill(
    q_pe: torch.Tensor,
    q_latent: torch.Tensor,
    kv_rows: torch.Tensor,
    token_rows: torch.Tensor,
    lengths: torch.Tensor,
    softmax_scale: float,
    *,
    return_lse: bool = False,
):
    """Prefill: every query token its own row over flat latent rows."""
    backend = _sparse_backend(kv_rows)
    _announce("prefill", q_latent, token_rows, backend=backend)
    if backend in ("sm120", "triton_fp8_ds_mla"):
        return _triton_sparse(q_pe, q_latent, kv_rows, token_rows, lengths, softmax_scale, return_lse)
    if backend == "fa3":
        flat_kv = kv_rows.view(-1, 1, 1, kv_rows.shape[-1])
        return _fa3_sparse(
            q_pe, q_latent, flat_kv, token_rows, lengths, softmax_scale,
            return_lse=return_lse,
        )
    return _flashmla_sparse_prefill(
        q_pe, q_latent, kv_rows, token_rows, lengths, softmax_scale, return_lse=return_lse
    )
