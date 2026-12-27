"""The Blackwell MLA decode launch shared by the dense and the sparse MLA seams.

Both ``paged_decode`` (dense, block-table rows) and ``sparse_dispatch``
(sparse, token-row selection) run flashinfer's functional
``trtllm_batch_decode_with_kv_cache_mla`` on the trtllm-gen backend. This
module owns what the two have in common, so there is one copy of it:

* the per-device workspace: zero-initialized once (the multi-CTA reduction
  keeps semaphore state in it) and reused by every call for the life of the
  process, so a captured graph bakes one fixed address;
* the length contract: ``seq_lens`` is the device-side active length of each
  row. An empty row runs as length 1 over a safe entry (dense: its first
  page; sparse: resident token 0). With LSE requested it returns zero output
  and negative-infinity LSE so it contributes nothing to a shard merge;
* the shape contract of the latent cache ``blocked_k [P, S, 1, lora + rope]``
  and of the absorbed query ``[B, 1, H, lora + rope]``.

The launch takes only device tensors, shape-derived integers and the softmax
scale: no per-call plan and no host synchronization, which is what makes it
safe to capture in a CUDA graph.
"""

from __future__ import annotations

import torch

#: Per-device trtllm-gen MLA scratch (semaphores + multi-CTA partials).
_FI_WORKSPACES: dict = {}
_CAPTURED_WORKSPACES: set = set()
_FI_WORKSPACE_BYTES = 128 * 1024 * 1024
#: FlashInfer's trtllm-gen LSE path carves ``softmax_slots * sizeof(float2)``
#: plus guard bytes out of the same workspace before giving the remainder to
#: multi-CTA KV split scratch (``trtllm_fmha_kernel_launcher.cu``).
_FI_LSE_GUARD_BYTES = 2 * 1024 * 1024

#: Third-party callable the launch reaches (startup preload checks it).
SITE_SYMBOLS = {"flashinfer.mla": ("trtllm_batch_decode_with_kv_cache_mla",)}


class MlaShapeError(ValueError):
    """An input the selected MLA kernel cannot run."""


def _required_workspace_bytes(batch: int, q_len: int, launch_heads: int, return_lse: bool) -> int:
    """Minimum trtllm-gen workspace preserving ``_FI_WORKSPACE_BYTES`` of multi-CTA scratch."""
    if not return_lse:
        return _FI_WORKSPACE_BYTES
    q_slots = ((int(q_len) + 255) // 256) * 256
    softmax_bytes = 8 * int(launch_heads) * int(batch) * q_slots + _FI_LSE_GUARD_BYTES
    return _FI_WORKSPACE_BYTES + softmax_bytes


def workspace(device: torch.device, min_bytes: int = 0) -> torch.Tensor:
    """The process-lifetime trtllm-gen workspace of ``device``.

    Grows eagerly before CUDA graph capture if a wider batch/LSE geometry
    requires more scratch, keeping any previously captured storage alive so
    recorded graph addresses remain valid.
    """
    required = max(_FI_WORKSPACE_BYTES, int(min_bytes))
    key = (device.type, device.index)
    buffer = _FI_WORKSPACES.get(key)
    capturing = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    if buffer is None or buffer.numel() < required:
        if capturing:
            raise MlaShapeError(
                f"warm the trtllm-gen MLA workspace for >= {required} bytes before capture"
            )
        with torch.inference_mode(False):
            buffer = torch.zeros(required, dtype=torch.uint8, device=device)
        _FI_WORKSPACES[key] = buffer
    if capturing:
        _CAPTURED_WORKSPACES.add(buffer)
    return buffer


#: Query head counts one trtllm-gen MLA launch accepts: at most this many, or
#: exactly ``_FULL_TILE_HEADS`` (flashinfer 0.7.3 refuses 64 < heads < 128).
_MAX_SMALL_TILE_HEADS = 64
_FULL_TILE_HEADS = 128
_DECODE_QUERY_TILES: dict = {}
_CAPTURED_QUERY_TILES: set = set()


def head_chunks(num_heads: int):
    """``[(start, stop), ...]`` head slices, each one launch the kernel takes.

    The caller pads the unsupported interval first. Queries larger than
    the full tile still need multiple launches.
    """
    if num_heads <= _MAX_SMALL_TILE_HEADS or num_heads == _FULL_TILE_HEADS:
        return [(0, num_heads)]
    count = -(-num_heads // _MAX_SMALL_TILE_HEADS)
    size = -(-num_heads // count)
    return [(start, min(start + size, num_heads)) for start in range(0, num_heads, size)]


def _query_tile(query, rows, width):
    """Allocate the launch geometry once. Only live heads are overwritten."""
    _, q_len, heads, _ = query.shape
    launch_heads = _FULL_TILE_HEADS if _MAX_SMALL_TILE_HEADS < heads < _FULL_TILE_HEADS else heads
    tile = query.new_empty((rows, q_len, launch_heads, width))
    if launch_heads != heads:
        tile[:, :, heads:].zero_()
    return tile


def _decode_query(query):
    """Share a padded tile across the ordered MLA launches on this device.

    The largest bucket warms first. Keep its storage (and any older captured
    address) alive across graph replays, even if a later eager call grows it.
    The live head count is part of the key so a wider query cannot dirty the
    zero tail. Like the MLA workspace, the tile is filled and read on the
    compute stream after any auxiliary query producer has joined it.
    """
    batch, q_len, heads, width = query.shape
    if not _MAX_SMALL_TILE_HEADS < heads < _FULL_TILE_HEADS:
        return query
    key = (query.device, query.dtype, q_len, heads, width)
    tile = _DECODE_QUERY_TILES.get(key)
    capturing = query.is_cuda and torch.cuda.is_current_stream_capturing()
    if tile is None or tile.shape[0] < batch:
        if capturing:
            raise MlaShapeError("warm the padded MLA query for this batch before capture")
        # Warmup and subsequent writes may use different inference modes.
        with torch.inference_mode(False):
            tile = _query_tile(query, batch, width)
        _DECODE_QUERY_TILES[key] = tile
    if capturing:
        _CAPTURED_QUERY_TILES.add(tile)
    active = tile[:batch]
    active[:, :, :heads].copy_(query.detach())
    return active


def sparse_prefill_query(q_latent, q_pe, chunk_rows):
    """Allocate one BF16 query tile shared by all row chunks in a prefill.

    Each head attends independently. Padding only the unsupported interval
    lets a single launch consume the KV selection, including at 96 heads.
    The caller overwrites every live head and leaves the zero tail alone.
    """
    if q_latent.ndim != 4 or q_latent.shape[1] != 1 or q_pe.shape[:-1] != q_latent.shape[:-1]:
        raise MlaShapeError("sparse prefill queries must share [T, 1, H] axes")
    if q_latent.dtype != torch.bfloat16 or q_pe.dtype != q_latent.dtype:
        raise MlaShapeError("sparse prefill requires BF16 queries")
    tokens, _, heads, rank = q_latent.shape
    if heads < 1 or chunk_rows < 1:
        raise MlaShapeError("sparse prefill requires positive head and chunk sizes")
    return _query_tile(q_latent, min(tokens, chunk_rows), rank + q_pe.shape[-1])


def trtllm_gen_mla_decode(
    query: torch.Tensor,
    blocked_k: torch.Tensor,
    block_tables: torch.Tensor,
    lengths: torch.Tensor,
    *,
    kv_lora_rank: int,
    max_seq_len: int,
    softmax_scale: float,
    sparse_top_k: int,
    return_lse: bool = False,
    lengths_are_safe: bool = False,
    mask_empty_lse: bool = True,
):
    """trtllm-gen MLA decode; returns ``[B, 1, H, kv_lora_rank]``, and with
    ``return_lse`` also the natural-log LSE ``[B, 1, H]`` (float32).

    ``block_tables`` is ``[B, pages]`` page ids (dense, ``sparse_top_k == 0``)
    or ``[B, 1, top_k]`` token-row ids (sparse). ``max_seq_len`` must be a
    static upper bound of ``lengths`` (a shape, never a device read). Head
    counts from 65 to 127 use one zero-padded 128-head launch. Larger
    queries run as several head slices (``head_chunks``). ``lengths_are_safe``
    means the producer already provided positive lengths and resident first
    entries for empty rows. LSE calls retain the original empty-row masking
    and must still receive zero lengths for empty rows, unless
    ``mask_empty_lse=False`` with ``lengths_are_safe``: then no row is masked
    before or after the launch, and the caller guarantees that its shard merge
    excludes every row this rank holds no key of (an exact presence mask), so
    the finite output and LSE of a safe empty row are never consumed.
    """
    from flashinfer.mla import trtllm_batch_decode_with_kv_cache_mla

    batch, q_len, num_heads, width = query.shape
    pages, page_size, kv_heads, kv_width = blocked_k.shape
    if kv_heads != 1 or kv_width != width:
        raise MlaShapeError(
            f"blocked_k must be [P, S, 1, {width}], got {tuple(blocked_k.shape)}"
        )
    if query.dtype != blocked_k.dtype:
        raise MlaShapeError("query and blocked_k must have the same dtype")
    if query.dtype == torch.float8_e4m3fn and (
        width != 576 or kv_lora_rank != 512 or page_size != 64
    ):
        raise MlaShapeError("flat FP8 MLA requires 576 channels, rank 512 and page size 64")
    if lengths.shape != (batch,) or lengths.dtype != torch.int32:
        raise MlaShapeError("lengths must be int32 [B]")
    if sparse_top_k and block_tables.shape != (batch, q_len, sparse_top_k):
        raise MlaShapeError("sparse block_tables must be [B, Q, sparse_top_k]")
    if pages == 0 or block_tables.shape[-1] == 0:
        raise MlaShapeError("MLA requires a resident page and a nonempty block table")
    # The selection transform emits -1 for every empty-row slot. Give these
    # rows a resident address before clamping the length, including on backends
    # that do not mask negative sparse indices. Live rows retain their indices.
    # Safe lengths need no preparation; an LSE call still masks its empty rows
    # unless the caller's merge excludes them by presence.
    mask_lse = return_lse and not (lengths_are_safe and not mask_empty_lse)
    safe_tables, safe_lengths = block_tables, lengths
    if not lengths_are_safe or mask_lse:
        empty = lengths == 0
        if sparse_top_k:
            safe_tables = block_tables.masked_fill(empty[:, None, None], 0)
        safe_lengths = lengths.clamp(min=1)
    query = _decode_query(query)
    launch_heads = query.shape[2]
    outs, lses = [], []
    for start, stop in head_chunks(launch_heads):
        heads = stop - start
        part = query if (start, stop) == (0, launch_heads) else (
            query[:, :, start:stop].contiguous()
        )
        ws = workspace(
            query.device,
            _required_workspace_bytes(batch, q_len, heads, return_lse),
        )
        result = trtllm_batch_decode_with_kv_cache_mla(
            query=part,
            kv_cache=blocked_k.view(pages, page_size, kv_width),
            workspace_buffer=ws,
            # A runner-cache key only (flashinfer marks it for removal); the
            # absorbed latent query has no separate nope part.
            qk_nope_head_dim=kv_lora_rank,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=width - kv_lora_rank,
            block_tables=safe_tables,
            # A zero-length row yields NaN; length 1 over its first entry yields
            # a finite value. Such rows are graph padding whose output nothing
            # reads.
            seq_lens=safe_lengths,
            max_seq_len=int(max_seq_len),
            sparse_mla_top_k=int(sparse_top_k),
            bmm1_scale=float(softmax_scale),
            bmm2_scale=1.0,
            backend="trtllm-gen",
            **({"return_lse": True, "return_lse_base": "basee"} if return_lse else {}),
        )
        if return_lse:
            out, lse = result
            lses.append(lse.view(batch, q_len, heads))
        else:
            out = result
        outs.append(out.view(batch, q_len, heads, kv_lora_rank))
    out = outs[0] if len(outs) == 1 else torch.cat(outs, dim=2)
    if launch_heads != num_heads:
        out = out[:, :, :num_heads]
    if not return_lse:
        return out
    lse = lses[0] if len(lses) == 1 else torch.cat(lses, dim=2)
    if launch_heads != num_heads:
        lse = lse[:, :, :num_heads]
    if not mask_lse:
        return out, lse.float()
    # Mask after trimming so both tensors reach the shard merge compactly.
    out = out.masked_fill(empty[:, None, None, None], 0)
    lse = lse.float().masked_fill(empty[:, None, None], -torch.inf)
    return out, lse
