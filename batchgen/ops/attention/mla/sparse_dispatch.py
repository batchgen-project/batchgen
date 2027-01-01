"""Sparse MLA attention over indexer-selected tokens: one semantic op per phase,
capability-selected kernel.

The op (decode and prefill alike), per query row ``n`` and head ``h``::

    out[n, h] = sum_j softmax_j(scale * (q_latent[n, h] . c_j + q_pe[n, h] . k_pe_j)) c_j

over the token rows ``j in token_rows[n, :lengths[n]]`` of a latent KV whose
row is ``[c (kv_lora_rank) | k_pe (rope)]`` (576 = 512 + 64).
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
            active top-k length, BF16 or unit-scale FP8 KV);
            prefill: on SM100/SM103a (``major == 10``), prefer FlashMLA
            ``flash_mla_sparse_fwd`` (``sm_100f``) over flat ``[R, 1, 576]``
            BF16 KV (no page-64 padding, 64/128-head tiles, 16384-row chunks,
            ``topk_length``). When ``flash_mla`` is unavailable on SM100/SM103a,
            log a once-per-process WARNING and fall back to trtllm-gen sparse
            MLA over 64-token paged views in 8192-row chunks.
    12.0 -> SM120 Triton sparse MLA over BF16 or packed fp8_ds_mla rows.
Anything else fails loud.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from batchgen.eventlog import process as eventlog_process
from batchgen.ops.attention.mla import trtllm_gen_mla

_BACKEND: Optional[str] = None
_BACKEND_MAJOR: Optional[int] = None
#: Phases already announced in this process (one INFO line each, so a log
#: shows which sparse kernel served a run without per-call logging).
_ANNOUNCED: set = set()
_DEFERRED_ANNOUNCES: list[tuple[str, str, int, int, int]] = []
_ANNOUNCE_FORMAT = "[sparse-mla] first sparse %s on backend %s: rows=%d heads=%d topk=%d"
#: Cached ``flash_mla.flash_mla_sparse_fwd`` probe on SM100/SM103a.
_FLASH_MLA_SPARSE_FWD = None
_FLASH_MLA_CHECKED: bool = False
_FLASH_MLA_FALLBACK_WARNED: bool = False
#: flash_mla sparse prefill runs only 64- or 128-head query tiles.
_FLASHMLA_PREFILL_HEAD_TILES = (64, 128)
#: The legacy SM10x sparse prefill consumes the top-k in blocks of this width.
_FLASHMLA_PREFILL_TOPK_BLOCK = 128
#: Prefill rows per FlashMLA SM100f sparse launch.
_FLASH_MLA_PREFILL_ROW_CHUNK = 16384
#: Legacy FlashMLA row chunk size (with LSE support).
_FLASHMLA_PREFILL_ROW_CHUNK = 8192
#: Prefill rows per trtllm-gen sparse launch: rows are independent, so
#: chunking does not change the result; it bounds the per-launch query and
#: output buffers.
_TRTLLM_PREFILL_ROW_CHUNK = 8192
#: Page size the flat prefill latent rows are viewed as (trtllm-gen MLA reads
#: a paged cache).
_TRTLLM_PREFILL_PAGE_TOKENS = 64
_FLASH_MLA_HEAD_SMALL = 64
_FLASH_MLA_HEAD_LARGE = 128
_FLASH_MLA_TOPK_ALIGN = 128
_FLASH_MLA_VALID_DQK = (512, 576)
_FLASH_MLA_VALID_DV = 512

#: Third-party callables each backend reaches (startup preload checks them).
SITE_SYMBOLS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "fa3": {"flash_attn_interface": ("flash_attn_with_kvcache",)},
    "blackwell": {**trtllm_gen_mla.SITE_SYMBOLS},
    "sm120": {"batchgen_kernels.triton.sm120_sparse_mla": ("sm120_sparse_mla_forward",)},
}

#: How the selected backend calls each third-party callable, as
#: ``(positional argument count, keyword names)``. Startup preload binds this
#: shape against the installed function, so a library whose signature no longer
#: accepts the call is refused before readiness, not at the first sparse
#: prefill wave.
SITE_CALL_SHAPES: Dict[str, Dict[Tuple[str, str], Tuple[int, Tuple[str, ...]]]] = {
    "fa3": {},
    "blackwell": {},
    "sm120": {},
}

#: An input the selected sparse MLA kernel cannot run (the error the shared
#: trtllm-gen launch raises too).
SparseMlaShapeError = trtllm_gen_mla.MlaShapeError


def _backend() -> str:
    global _BACKEND, _BACKEND_MAJOR
    if _BACKEND is None:
        major, minor = torch.cuda.get_device_capability()
        _BACKEND_MAJOR = int(major)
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


def _is_sm100_family() -> bool:
    """Return True when the active device is SM100/SM103a (``major == 10``)."""
    if _backend() != "blackwell":
        return False
    return _BACKEND_MAJOR is None or _BACKEND_MAJOR <= 10


def _resolve_flash_mla_sparse_fwd(*, warn_on_missing: bool = False):
    """Resolve ``flash_mla.flash_mla_sparse_fwd`` once per process on SM100/SM103a."""
    global _FLASH_MLA_SPARSE_FWD, _FLASH_MLA_CHECKED, _FLASH_MLA_FALLBACK_WARNED
    if not _is_sm100_family():
        return None
    if not _FLASH_MLA_CHECKED:
        _FLASH_MLA_CHECKED = True
        try:
            from flash_mla import flash_mla_sparse_fwd
        except (ImportError, OSError) as exc:
            _FLASH_MLA_SPARSE_FWD = None
            if warn_on_missing and not _FLASH_MLA_FALLBACK_WARNED:
                _FLASH_MLA_FALLBACK_WARNED = True
                logging.warning(
                    "[sparse-mla] flash_mla.flash_mla_sparse_fwd unavailable on "
                    "SM100/SM103a (%s); falling back to trtllm-gen sparse prefill",
                    exc,
                )
            return None
        _FLASH_MLA_SPARSE_FWD = (
            flash_mla_sparse_fwd if callable(flash_mla_sparse_fwd) else None
        )
    if (
        _FLASH_MLA_SPARSE_FWD is None
        and warn_on_missing
        and not _FLASH_MLA_FALLBACK_WARNED
    ):
        _FLASH_MLA_FALLBACK_WARNED = True
        logging.warning(
            "[sparse-mla] flash_mla.flash_mla_sparse_fwd unavailable on "
            "SM100/SM103a; falling back to trtllm-gen sparse prefill"
        )
    return _FLASH_MLA_SPARSE_FWD


def flash_mla_sparse_prefill_available() -> bool:
    """Return True when SM100f ``flash_mla.flash_mla_sparse_fwd`` is available."""
    return _resolve_flash_mla_sparse_fwd(warn_on_missing=False) is not None


def _flash_mla_shape_supported(
    num_heads: int, kv_lora_rank: int, d_qk: int, topk: int
) -> bool:
    return (
        1 <= num_heads <= _FLASH_MLA_HEAD_LARGE
        and kv_lora_rank == _FLASH_MLA_VALID_DV
        and d_qk in _FLASH_MLA_VALID_DQK
        and topk > 0
        and topk % _FLASH_MLA_TOPK_ALIGN == 0
    )


def _flash_mla_head_pad(num_heads: int) -> int:
    if num_heads <= _FLASH_MLA_HEAD_SMALL:
        return _FLASH_MLA_HEAD_SMALL
    if num_heads <= _FLASH_MLA_HEAD_LARGE:
        return _FLASH_MLA_HEAD_LARGE
    raise SparseMlaShapeError(
        f"flash_mla_sparse_fwd supports at most {_FLASH_MLA_HEAD_LARGE} heads, got {num_heads}"
    )


def sparse_mla_prefill_plan(
    num_heads: int, kv_lora_rank: int, d_qk: int, topk: int
) -> Tuple[int, int, str]:
    """Return ``(chunk_rows, h_pad, kernel)`` for sparse MLA prefill.

    On SM100/SM103a with ``flash_mla.flash_mla_sparse_fwd`` installed and
    supported shapes, selects ``(16384, 64|128, "flash_mla")``. When
    ``flash_mla`` is missing on SM100/SM103a, logs one WARNING and selects
    ``(_TRTLLM_PREFILL_ROW_CHUNK, 128 if 64 < H < 128 else H, "trtllm_gen")``.
    """
    if num_heads < 1:
        raise SparseMlaShapeError("sparse prefill requires positive head count")
    backend = _backend()
    if backend == "fa3":
        return _TRTLLM_PREFILL_ROW_CHUNK, num_heads, "fa3"
    if backend == "sm120":
        return _TRTLLM_PREFILL_ROW_CHUNK, num_heads, "sm120"
    if _is_sm100_family() and _flash_mla_shape_supported(
        num_heads, kv_lora_rank, d_qk, topk
    ):
        if _resolve_flash_mla_sparse_fwd(warn_on_missing=True) is not None:
            return _FLASH_MLA_PREFILL_ROW_CHUNK, _flash_mla_head_pad(num_heads), "flash_mla"
    h_pad = 128 if 64 < num_heads < 128 else num_heads
    return _TRTLLM_PREFILL_ROW_CHUNK, h_pad, "trtllm_gen"


def prepare_sparse_mla_prefill_kv(
    kv_rows: torch.Tensor, *, kernel: Optional[str] = None
) -> torch.Tensor:
    """Prepare flat ``kv_rows [R, width]`` once before chunked sparse prefill.

    * ``"flash_mla"``: flat ``[R, 1, width]`` BF16 view with zero page padding.
    * ``"trtllm_gen"``: 64-token paged BF16 view ``[P, 64, 1, width]``.
    * ``"fa3"``: page-size-1 view ``[R, 1, 1, width]``.
    """
    if kv_rows.ndim != 2:
        raise SparseMlaShapeError(
            f"kv_rows must be 2D [R, width], got {tuple(kv_rows.shape)}"
        )
    width = kv_rows.shape[-1]
    if kernel is None:
        kernel = "fa3" if _backend() == "fa3" else "trtllm_gen"
    if kernel == "fa3":
        return kv_rows.view(-1, 1, 1, width)
    if kv_rows.dtype != torch.bfloat16:
        raise SparseMlaShapeError(f"kv_rows must be BF16 [R, {width}]")
    if kernel == "flash_mla":
        if kv_rows.stride(-1) != 1:
            kv_rows = kv_rows.contiguous()
        return kv_rows.unsqueeze(1)
    page = _TRTLLM_PREFILL_PAGE_TOKENS
    pad = (-kv_rows.shape[0]) % page
    if pad:
        kv_rows = F.pad(kv_rows, (0, 0, 0, pad))
    return kv_rows.view(-1, page, 1, width)


def site_symbols() -> Dict[str, Tuple[str, ...]]:
    """``{module: callables}`` the selected backend calls."""
    return SITE_SYMBOLS[_backend()]


def site_call_shapes() -> Dict[Tuple[str, str], Tuple[int, Tuple[str, ...]]]:
    """``{(module, callable): (positional count, keywords)}`` of the selected
    backend's calls (see ``SITE_CALL_SHAPES``)."""
    return SITE_CALL_SHAPES[_backend()]


def graph_capturable() -> bool:
    """Whether the selected sparse DECODE kernel can be captured in a CUDA graph.

    FA3 captures. The flashinfer trtllm-gen sparse call is one functional
    launch over a process-lifetime workspace with device-side lengths and a
    static ``max_seq_len`` (the top-k width): no per-call plan and no host
    synchronization; a captured replay on sm_103 matched the eager call
    bitwise on new inputs. The dense seam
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


def dfly_paged_target_mla(
    q_rope: torch.Tensor,
    q_abs: torch.Tensor,
    kv_cache: torch.Tensor,
    slots: torch.Tensor,
    valid_lengths: torch.Tensor,
    softmax_scale: float,
    *,
    workspace: Optional[torch.Tensor] = None,
    packed_fp8: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Attend [B, W, H, 512+64] DFly queries over shared per-row target KV slots.

    ``slots`` [B, topk] int32 must be left-compacted: valid physical slots in
    ``[0, valid_lengths[b])`` and ``-1`` padding after. Returns ``(out, lse)``
    with shapes ``[B, W, H, 512]`` (BF16) and ``[B, W, H]`` (natural-log FP32),
    with empty rows zeroed and ``lse = -inf``.
    """
    b, width, heads, lora = q_abs.shape
    rope_dim = q_rope.shape[-1]
    topk = slots.shape[1]
    if b == 0 or width == 0 or topk == 0:
        return (
            torch.zeros((b, width, heads, lora), dtype=q_abs.dtype, device=q_abs.device),
            torch.full((b, width, heads), -torch.inf, dtype=torch.float32, device=q_abs.device),
        )
    empty = valid_lengths == 0
    if _backend() == "fa3":
        buf = (
            workspace
            if workspace is not None
            else torch.empty((b, topk, lora + rope_dim), dtype=q_abs.dtype, device=q_abs.device)
        )
        if packed_fp8:
            from batchgen_kernels.triton.sm120_sparse_mla import gather_unpack_fp8_ds_mla

            gather_unpack_fp8_ds_mla(kv_cache, slots, out=buf)
        else:
            flat_kv = kv_cache.view(-1, lora + rope_dim)
            torch.index_select(
                flat_kv, 0, slots.clamp_min(0).reshape(-1).long(), out=buf.view(-1, lora + rope_dim)
            )
            buf.masked_fill_((slots < 0)[..., None], 0)
        res = _fa3_with_kvcache()(
            q=q_rope,
            k_cache=buf[:, :, lora:].unsqueeze(2),
            v_cache=buf[:, :, :lora].unsqueeze(2),
            qv=q_abs,
            cache_seqlens=valid_lengths,
            softmax_scale=float(softmax_scale),
            causal=False,
            return_softmax_lse=True,
        )
        t_out = res[0]
        t_lse = res[1].transpose(1, 2)
    else:
        n = b * width
        flat_slots = slots[:, None, :].expand(b, width, topk).reshape(n, topk).contiguous()
        flat_lens = valid_lengths.repeat_interleave(width).contiguous()
        t_out, t_lse = sparse_mla_decode(
            q_rope.reshape(n, 1, heads, rope_dim),
            q_abs.reshape(n, 1, heads, lora),
            kv_cache,
            flat_slots,
            flat_lens,
            float(softmax_scale),
            return_lse=True,
        )
        t_out = t_out.reshape(b, width, heads, lora)
        t_lse = t_lse.reshape(b, width, heads)
    t_out = t_out.masked_fill(empty[:, None, None, None], 0.0)
    t_lse = t_lse.masked_fill(empty[:, None, None], -torch.inf)
    return t_out, t_lse


# --------------------------------------------------------------------------- #
#  Blackwell                                                                   #
# --------------------------------------------------------------------------- #


def _trtllm_sparse_decode(
    q_pe,
    q_latent,
    blocked_k,
    token_rows,
    lengths,
    softmax_scale,
    return_lse=False,
    precomputed_query: Optional[torch.Tensor] = None,
    lengths_are_safe: bool = False,
    mask_empty_lse: bool = True,
):
    lora = q_latent.shape[-1]
    topk = int(token_rows.shape[1])
    if precomputed_query is not None:
        query = precomputed_query
        expected = (q_latent.shape[0], 1, q_latent.shape[2], lora + q_pe.shape[-1])
        if query.shape != expected:
            raise ValueError(
                f"precomputed_query must have shape {expected}, got {tuple(query.shape)}"
            )
        if query.dtype != blocked_k.dtype:
            raise TypeError("precomputed_query and blocked_k must have the same dtype")
        if not query.is_contiguous():
            raise ValueError("precomputed_query must be contiguous")
        if query.device != blocked_k.device:
            raise ValueError("precomputed_query and blocked_k must share one device")
    else:
        query = torch.cat([q_latent, q_pe], dim=-1)
        if blocked_k.dtype == torch.float8_e4m3fn:
            query = query.to(torch.float8_e4m3fn)
    return trtllm_gen_mla.trtllm_gen_mla_decode(
        query,
        blocked_k,
        token_rows.unsqueeze(1),
        lengths,
        kv_lora_rank=lora,
        max_seq_len=topk,
        softmax_scale=softmax_scale,
        sparse_top_k=topk,
        return_lse=return_lse,
        lengths_are_safe=lengths_are_safe,
        mask_empty_lse=mask_empty_lse,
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


def _trtllm_sparse_prefill(q_pe, q_latent, kv_rows, token_rows, lengths, softmax_scale):
    chunk_rows = _TRTLLM_PREFILL_ROW_CHUNK
    page = _TRTLLM_PREFILL_PAGE_TOKENS
    query = trtllm_gen_mla.sparse_prefill_query(q_latent, q_pe, chunk_rows)
    total, _, heads, rank = q_latent.shape
    width = query.shape[-1]
    if kv_rows.ndim != 2 or kv_rows.shape[-1] != width or kv_rows.dtype != torch.bfloat16:
        raise SparseMlaShapeError(f"kv_rows must be BF16 [R, {width}]")
    if token_rows.ndim != 2 or token_rows.shape[0] != total or lengths.shape != (total,):
        raise SparseMlaShapeError("expected one token selection and length per query")
    if any(t.device != query.device for t in (q_pe, kv_rows, token_rows, lengths)):
        raise SparseMlaShapeError("sparse prefill inputs must share one device")
    pad = (-kv_rows.shape[0]) % page
    if pad:
        kv_rows = F.pad(kv_rows, (0, 0, 0, pad))
    # Row id t is page t // page, offset t % page: the flat ids index the
    # paged view unchanged.
    blocked_k = kv_rows.view(-1, page, 1, width)
    topk = token_rows.shape[1]
    out = q_latent.new_empty(q_latent.shape)
    for start in range(0, total, chunk_rows):
        end = min(start + chunk_rows, total)
        tile = query[:end - start]
        tile[:, :, :heads, :rank].copy_(q_latent[start:end])
        tile[:, :, :heads, rank:].copy_(q_pe[start:end])
        rows = token_rows[start:end].to(torch.int32).contiguous()
        result = trtllm_gen_mla.trtllm_gen_mla_decode(
            tile, blocked_k, rows.unsqueeze(1), lengths[start:end],
            kv_lora_rank=rank, max_seq_len=topk, softmax_scale=softmax_scale,
            sparse_top_k=topk, lengths_are_safe=True,
        )
        out[start:end].copy_(result[:, :, :heads])
        del result
    return out


def _flashmla_sparse_prefill(
    q_pe, q_latent, kv_rows, token_rows, lengths, softmax_scale, *, return_lse=False
):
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
    lse = (
        torch.empty((total, num_heads, 1), dtype=torch.float32, device=q_latent.device)
        if return_lse
        else None
    )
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
        return (
            out.masked_fill(empty[:, None, None, None], 0),
            lse.masked_fill(empty[:, None, None], -torch.inf),
        )
    return out


def _flash_mla_sparse_prefill_chunk(
    q_tile: torch.Tensor,
    kv_view: torch.Tensor,
    token_rows: torch.Tensor,
    lengths: torch.Tensor,
    softmax_scale: float,
    *,
    num_heads: int,
    kv_lora_rank: int,
    flash_mla_fn,
) -> torch.Tensor:
    """Run one FlashMLA SM100f ``flash_mla_sparse_fwd`` chunk over flat KV.

    ``q_tile`` is ``[m, h_pad, d_qk]`` (or ``[m, num_heads, d_qk]``, padded to
    64/128 heads with zeros); ``kv_view`` is flat ``[R, 1, d_qk]`` BF16 with
    no page-64 padding; ``token_rows`` is ``[m, topk]`` int32 with invalid
    entries ``< 0`` or ``>= R`` masked natively by ``sparse_fwd.h`` together
    with ``topk_length = lengths``.
    Returns ``[m, h_pad, kv_lora_rank]`` BF16.
    """
    m, q_heads, width = q_tile.shape
    if q_tile.dtype != torch.bfloat16 or kv_view.dtype != torch.bfloat16:
        raise SparseMlaShapeError("sparse prefill requires BF16 queries and KV")
    if kv_view.ndim != 3 or kv_view.shape[1] != 1 or kv_view.shape[2] != width:
        raise SparseMlaShapeError(
            f"kv must be [R, 1, {width}], got {tuple(kv_view.shape)}"
        )
    if any(t.device != q_tile.device for t in (kv_view, token_rows, lengths)):
        raise SparseMlaShapeError("sparse prefill inputs must share one device")
    h_pad = _flash_mla_head_pad(num_heads)
    if q_heads == h_pad:
        q_in = q_tile if q_tile.stride(-1) == 1 else q_tile.contiguous()
    elif q_heads == num_heads:
        q_in = torch.zeros((m, h_pad, width), dtype=q_tile.dtype, device=q_tile.device)
        q_in[:, :num_heads, :].copy_(q_tile)
    else:
        raise SparseMlaShapeError(
            f"q_tile head dim must be {num_heads} or {h_pad}, got {q_heads}"
        )
    rows_i32 = (
        token_rows
        if (token_rows.dtype == torch.int32 and token_rows.stride(-1) == 1)
        else token_rows.to(torch.int32).contiguous()
    )
    lengths_i32 = (
        lengths
        if (lengths.dtype == torch.int32 and lengths.is_contiguous())
        else lengths.to(torch.int32).contiguous()
    )
    out, _, _ = flash_mla_fn(
        q_in,
        kv_view,
        rows_i32.unsqueeze(1),
        float(softmax_scale),
        d_v=kv_lora_rank,
        topk_length=lengths_i32,
    )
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


def _announce_shape(
    phase: str,
    rows: int,
    heads: int,
    topk: int,
    *,
    backend: Optional[str] = None,
    kernel: Optional[str] = None,
) -> None:
    if phase in _ANNOUNCED:
        return
    _ANNOUNCED.add(phase)
    base = backend or _backend()
    label = base if kernel is None else f"{base}/{kernel}"
    entry = (phase, label, rows, heads, topk)
    _DEFERRED_ANNOUNCES.append(entry)

    def emit():
        _DEFERRED_ANNOUNCES.remove(entry)
        logging.info(_ANNOUNCE_FORMAT, *entry)

    def discard():
        _DEFERRED_ANNOUNCES.remove(entry)
        _ANNOUNCED.discard(phase)

    eventlog_process.emit_or_defer_startup_log(emit, on_discard=discard, tag="sparse_dispatch")


def _announce(
    phase: str,
    q_latent: torch.Tensor,
    token_rows: torch.Tensor,
    *,
    backend: Optional[str] = None,
) -> None:
    _announce_shape(
        phase, q_latent.shape[0], q_latent.shape[2], token_rows.shape[1], backend=backend
    )


def sparse_mla_prefill_chunk(
    q_tile: torch.Tensor,
    kv_rows: torch.Tensor,
    token_rows: torch.Tensor,
    lengths: torch.Tensor,
    softmax_scale: float,
    *,
    num_heads: int,
    kv_lora_rank: int,
    prepared_kv: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run one prefill chunk of sparse MLA attention over a pre-packed query tile.

    Args:
        q_tile: ``[m, h_pad, d_qk]`` joined query ``[q_latent | q_pe]`` where
            live heads ``0..num_heads-1`` are populated and any padded heads
            ``num_heads..h_pad-1`` are zero.
        kv_rows: flat latent KV ``[R, d_qk]`` (used when ``prepared_kv`` is None).
        token_rows: ``[m, topk]`` int32 selected KV row ids (``-1`` padded).
        lengths: ``[m]`` int32 active top-k lengths.
        softmax_scale: attention logit scale.
        num_heads: live query head count (``<= q_tile.shape[1]``).
        kv_lora_rank: latent value width.
        prepared_kv: optional pre-formatted KV from
            :func:`prepare_sparse_mla_prefill_kv` to avoid re-padding across chunks.

    Returns:
        ``[m, h_out, kv_lora_rank]`` where ``h_out >= num_heads`` and live heads
        occupy ``[:, :num_heads, :]``.
    """
    if q_tile.ndim != 3:
        raise SparseMlaShapeError(
            f"q_tile must be 3D [m, h_pad, width], got {tuple(q_tile.shape)}"
        )
    m, h_pad, width = q_tile.shape
    if num_heads < 1 or num_heads > h_pad:
        raise SparseMlaShapeError(
            f"num_heads={num_heads} incompatible with q_tile head dim {h_pad}"
        )
    if kv_lora_rank < 1 or kv_lora_rank > width:
        raise SparseMlaShapeError(
            f"kv_lora_rank={kv_lora_rank} incompatible with q_tile width {width}"
        )
    if token_rows.ndim != 2 or token_rows.shape[0] != m or lengths.shape != (m,):
        raise SparseMlaShapeError("expected one token selection and length per query")
    if prepared_kv is None and (kv_rows.ndim != 2 or kv_rows.shape[-1] != width):
        raise SparseMlaShapeError(f"kv_rows must be 2D [R, {width}]")

    topk = int(token_rows.shape[1])
    if _backend() == "fa3":
        _announce_shape("prefill", m, num_heads, topk)
        flat_kv = (
            prepared_kv
            if prepared_kv is not None
            else prepare_sparse_mla_prefill_kv(kv_rows, kernel="fa3")
        )
        q_live = q_tile[:, :num_heads, :]
        q_latent = q_live[..., :kv_lora_rank].unsqueeze(1)
        q_pe = q_live[..., kv_lora_rank:].unsqueeze(1)
        out = _fa3_sparse(q_pe, q_latent, flat_kv, token_rows, lengths, softmax_scale)
        return out[:, 0].to(q_tile.dtype)

    flash_mla_fn = None
    if _is_sm100_family() and _flash_mla_shape_supported(
        num_heads, kv_lora_rank, width, topk
    ):
        flash_mla_fn = _resolve_flash_mla_sparse_fwd(warn_on_missing=True)
    if flash_mla_fn is not None:
        _announce_shape("prefill", m, num_heads, topk, kernel="flash_mla")
        kv_view = (
            prepared_kv
            if prepared_kv is not None
            else prepare_sparse_mla_prefill_kv(kv_rows, kernel="flash_mla")
        )
        return _flash_mla_sparse_prefill_chunk(
            q_tile,
            kv_view,
            token_rows,
            lengths,
            softmax_scale,
            num_heads=num_heads,
            kv_lora_rank=kv_lora_rank,
            flash_mla_fn=flash_mla_fn,
        )

    _announce_shape("prefill", m, num_heads, topk, kernel="trtllm_gen")
    if q_tile.dtype != torch.bfloat16:
        raise SparseMlaShapeError("sparse prefill requires BF16 queries")
    blocked_k = (
        prepared_kv
        if prepared_kv is not None
        else prepare_sparse_mla_prefill_kv(kv_rows, kernel="trtllm_gen")
    )
    if any(t.device != q_tile.device for t in (blocked_k, token_rows, lengths)):
        raise SparseMlaShapeError("sparse prefill inputs must share one device")
    rows_i32 = (
        token_rows
        if (token_rows.dtype == torch.int32 and token_rows.is_contiguous())
        else token_rows.to(torch.int32).contiguous()
    )
    result = trtllm_gen_mla.trtllm_gen_mla_decode(
        q_tile.unsqueeze(1),
        blocked_k,
        rows_i32.unsqueeze(1),
        lengths,
        kv_lora_rank=kv_lora_rank,
        max_seq_len=topk,
        softmax_scale=softmax_scale,
        sparse_top_k=topk,
        lengths_are_safe=True,
    )
    return result[:, 0]


def sparse_mla_decode(
    q_pe: torch.Tensor,
    q_latent: torch.Tensor,
    blocked_k: torch.Tensor,
    token_rows: torch.Tensor,
    lengths: torch.Tensor,
    softmax_scale: float,
    return_lse: bool = False,
    *,
    num_splits: Optional[int] = None,
    precomputed_query: Optional[torch.Tensor] = None,
    lengths_are_safe: bool = False,
    mask_empty_lse: bool = True,
):
    """Decode: one query token per row over the paged latent cache.

    With ``return_lse`` also returns natural-log LSE. ``precomputed_query`` is
    a contiguous joined query in the cache dtype. ``lengths_are_safe`` means
    the selection producer has already supplied resident empty-row entries and
    positive lengths for the trtllm-gen launch. ``mask_empty_lse=False`` (with
    ``lengths_are_safe``) skips empty-row output/LSE masking when the caller's
    merge excludes absent rows by an exact presence mask.
    """
    backend = _sparse_backend(blocked_k)
    _announce("decode", q_latent, token_rows, backend=backend)
    if backend in ("sm120", "triton_fp8_ds_mla"):
        return _triton_sparse(
            q_pe, q_latent, blocked_k, token_rows, lengths, softmax_scale, return_lse
        )
    if backend == "fa3":
        if precomputed_query is not None or lengths_are_safe or not mask_empty_lse:
            raise SparseMlaShapeError(
                "precomputed query, safe lengths and unmasked LSE require trtllm-gen MLA"
            )
        if blocked_k.dtype == torch.float8_e4m3fn:
            raise SparseMlaShapeError("flat FP8 sparse MLA requires SM100 or newer")
        flat_kv = blocked_k.view(-1, 1, 1, blocked_k.shape[-1])
        return _fa3_sparse(
            q_pe, q_latent, flat_kv, token_rows, lengths, softmax_scale,
            return_lse=return_lse,
            num_splits=num_splits,
        )
    return _trtllm_sparse_decode(
        q_pe,
        q_latent,
        blocked_k,
        token_rows,
        lengths,
        softmax_scale,
        return_lse=return_lse,
        precomputed_query=precomputed_query,
        lengths_are_safe=lengths_are_safe,
        mask_empty_lse=mask_empty_lse,
    )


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
    if backend in ("sm120", "triton_fp8_ds_mla"):
        _announce("prefill", q_latent, token_rows, backend=backend)
        return _triton_sparse(
            q_pe, q_latent, kv_rows, token_rows, lengths, softmax_scale, return_lse
        )
    if backend == "fa3":
        _announce("prefill", q_latent, token_rows, backend=backend)
        flat_kv = kv_rows.view(-1, 1, 1, kv_rows.shape[-1])
        return _fa3_sparse(
            q_pe, q_latent, flat_kv, token_rows, lengths, softmax_scale,
            return_lse=return_lse,
        )
    if return_lse:
        _announce("prefill", q_latent, token_rows, backend=backend)
        return _flashmla_sparse_prefill(
            q_pe, q_latent, kv_rows, token_rows, lengths, softmax_scale, return_lse=True
        )
    if q_latent.ndim != 4 or q_latent.shape[1] != 1 or q_pe.shape[:-1] != q_latent.shape[:-1]:
        raise SparseMlaShapeError("sparse prefill queries must share [T, 1, H] axes")
    if q_latent.dtype != torch.bfloat16 or q_pe.dtype != q_latent.dtype:
        raise SparseMlaShapeError("sparse prefill requires BF16 queries")
    total, _, heads, rank = q_latent.shape
    width = rank + q_pe.shape[-1]
    if kv_rows.ndim != 2 or kv_rows.shape[-1] != width or kv_rows.dtype != torch.bfloat16:
        raise SparseMlaShapeError(f"kv_rows must be BF16 [R, {width}]")
    if token_rows.ndim != 2 or token_rows.shape[0] != total or lengths.shape != (total,):
        raise SparseMlaShapeError("expected one token selection and length per query")
    topk = int(token_rows.shape[1])
    chunk_rows, h_pad, kernel = sparse_mla_prefill_plan(heads, rank, width, topk)
    if kernel == "flash_mla":
        _announce_shape("prefill", total, heads, topk, kernel="flash_mla")
        kv_view = prepare_sparse_mla_prefill_kv(kv_rows, kernel="flash_mla")
        tile = torch.zeros(
            (min(total, chunk_rows), h_pad, width),
            dtype=torch.bfloat16,
            device=q_latent.device,
        )
        out = q_latent.new_empty(q_latent.shape)
        flash_mla_fn = _resolve_flash_mla_sparse_fwd(warn_on_missing=False)
        for start in range(0, total, chunk_rows):
            end = min(start + chunk_rows, total)
            m = end - start
            q_chunk = tile[:m]
            q_chunk[:, :heads, :rank].copy_(q_latent[start:end, 0])
            q_chunk[:, :heads, rank:].copy_(q_pe[start:end, 0])
            chunk_out = _flash_mla_sparse_prefill_chunk(
                q_chunk,
                kv_view,
                token_rows[start:end],
                lengths[start:end],
                softmax_scale,
                num_heads=heads,
                kv_lora_rank=rank,
                flash_mla_fn=flash_mla_fn,
            )
            out[start:end, 0].copy_(chunk_out[:, :heads])
            del chunk_out
        return out
    _announce_shape("prefill", total, heads, topk, kernel="trtllm_gen")
    return _trtllm_sparse_prefill(q_pe, q_latent, kv_rows, token_rows, lengths, softmax_scale)
