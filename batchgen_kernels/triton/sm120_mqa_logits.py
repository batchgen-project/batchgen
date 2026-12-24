"""FP8 MQA scoring for page-split decode and packed causal prefill on SM120."""

import torch
import triton
import triton.language as tl


@triton.jit
def _scores(Q, Gates, Keys, Scales, row, valid, H: tl.constexpr, D: tl.constexpr,
            TILE: tl.constexpr):
    t = tl.arange(0, 64)
    d = tl.arange(0, D)
    k = tl.load(Keys + t[:, None] * D + d[None, :], valid[:, None], other=0.0)
    scale = tl.load(Scales + t, valid, other=0.0)
    acc = tl.zeros((64,), tl.float32)
    for i in tl.static_range(tl.cdiv(H, TILE)):
        h = i * TILE + tl.arange(0, TILE)
        pos = row * H + h
        q = tl.load(Q + pos[:, None] * D + d[None, :], h[:, None] < H, other=0.0)
        gate = tl.load(Gates + pos, h < H, other=0.0)
        dot = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
        acc += tl.sum(tl.maximum(dot, 0.0) * gate[:, None], axis=0)
    return acc * scale


@triton.jit
def _paged(Q, Cache, Gates, Lens, Table, Out, stride, pages, width,
           H: tl.constexpr, D: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1)
    length = tl.load(Lens + row)
    if col * 64 >= length:
        return
    page = tl.load(Table + row * stride + col).to(tl.int64)
    j = col * 64 + tl.arange(0, 64)
    dst = Out + row * width + j
    valid = (j < length) & (j < width)
    if (page < 0) | (page >= pages):
        # Match the zero-filled page seen by the DeepGEMM top-k path.
        tl.store(dst, 0.0, valid)
        return
    base = Cache + page * (64 * (D + 4))
    keys = base.to(tl.pointer_type(tl.float8e4nv))
    scales = (base + 64 * D).to(tl.pointer_type(tl.float32))
    tl.store(dst, _scores(Q, Gates, keys, scales, row, valid, H, D, TILE), valid)


@triton.jit
def _causal(Q, K, Scale, Gates, Starts, Ends, Out, tokens, width,
            H: tl.constexpr, D: tl.constexpr, TILE: tl.constexpr, CLEAN: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    off = tl.program_id(1) * 64
    start = tl.load(Starts + row).to(tl.int64)
    end = tl.minimum(tl.load(Ends + row), tokens)
    length = tl.where(start >= 0, end - start, 0)
    j = off + tl.arange(0, 64)
    dst = Out + row * width + j
    if off >= length:
        if CLEAN:
            tl.store(dst, float("-inf"), j < width)
        return
    valid = (j < length) & (j < width)
    pos = start + off
    logits = _scores(Q, Gates, K + pos * D, Scale + pos, row, valid, H, D, TILE)
    if CLEAN:
        tl.store(dst, tl.where(valid, logits, float("-inf")), j < width)
    else:
        tl.store(dst, logits, valid)


def _check(name, tensor, shape, dtype, device):
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
        raise TypeError(f"{name} must be a {dtype} tensor")
    if tensor.shape != shape or not tensor.is_contiguous() or tensor.device != device:
        raise ValueError(f"{name} must be contiguous with shape {shape} on {device}")


def _inputs(q, gates, width):
    if type(width) is not int or width <= 0:
        raise ValueError("Expected a positive integer logits width")
    if q.ndim != 3:
        raise ValueError("Expected [rows, heads, dim] queries")
    rows, heads, dim = q.shape
    if heads < 1 or 128 % heads or dim not in (32, 64, 128):
        raise ValueError("heads must divide 128 and dim must be 32, 64 or 128")
    _check("q_fp8", q, q.shape, torch.float8_e4m3fn, q.device)
    _check("gates", gates, (rows, heads), torch.float32, q.device)
    return rows, heads, dim, max(16, min(heads, 32))


def sm120_paged_mqa_logits(q_fp8, aux_blocked_k, head_gates, context_lens, block_table,
                           *, max_context_len: int) -> torch.Tensor:
    """Score mapped tokens. The caller masks the tail using the true lengths."""
    q = q_fp8.squeeze(1) if q_fp8.ndim == 4 else q_fp8
    b, h, d, tile = _inputs(q, head_gates, max_context_len)
    if aux_blocked_k.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise TypeError("Expected a uint8 or float8_e4m3fn cache")
    if aux_blocked_k.ndim != 4 or not aux_blocked_k.shape[0] or aux_blocked_k.data_ptr() % 4:
        raise ValueError("Expected nonempty 4-byte aligned pages")
    pages = aux_blocked_k.shape[0]
    _check("cache", aux_blocked_k, (pages, 64, 1, d + 4), aux_blocked_k.dtype, q.device)
    lens = context_lens.squeeze(1) if context_lens.ndim == 2 else context_lens
    _check("context_lens", lens, (b,), torch.int32, q.device)
    if (block_table.ndim != 2 or block_table.shape[0] != b or not block_table.shape[1]
            or block_table.stride(1) != 1 or block_table.dtype != torch.int32
            or block_table.device != q.device):
        raise ValueError("Expected int32 block_table with dense rows on the query device")
    if not q.is_cuda:
        raise ValueError("Paged MQA requires CUDA")
    out = q.new_empty((b, max_context_len), dtype=torch.float32)
    # The output width can include alignment padding beyond the table.
    columns = min(block_table.shape[1], triton.cdiv(max_context_len, 64))
    if b:
        with torch.cuda.device(q.device):
            _paged[(b, columns)](
                q, aux_blocked_k.view(torch.uint8), head_gates, lens, block_table, out,
                block_table.stride(0), pages, max_context_len, h, d, tile,
            )
    return out


def sm120_causal_mqa_logits(q_fp8, k_fp8_with_scale, score_weights, causal_starts, causal_ends,
                            *, max_seqlen_k: int, clean_logits: bool = False) -> torch.Tensor:
    """Return row-relative scores, optionally padding each causal span with -inf."""
    b, h, d, tile = _inputs(q_fp8, score_weights, max_seqlen_k)
    if type(clean_logits) is not bool:
        raise TypeError("clean_logits must be bool")
    if not isinstance(k_fp8_with_scale, tuple) or len(k_fp8_with_scale) != 2:
        raise TypeError("Expected a (keys, scales) tuple")
    k, scales = k_fp8_with_scale
    if not isinstance(k, torch.Tensor) or k.ndim != 2:
        raise ValueError("Expected [tokens, dim] keys")
    device = q_fp8.device
    _check("keys", k, (len(k), d), torch.float8_e4m3fn, device)
    _check("scales", scales, (len(k),), torch.float32, device)
    _check("causal_starts", causal_starts, (b,), torch.int32, device)
    _check("causal_ends", causal_ends, (b,), torch.int32, device)
    if not q_fp8.is_cuda:
        raise ValueError("Causal MQA requires CUDA")
    out = q_fp8.new_empty((b, max_seqlen_k), dtype=torch.float32)
    if b:
        with torch.cuda.device(device):
            _causal[(b, triton.cdiv(max_seqlen_k, 64))](
                q_fp8, k, scales, score_weights, causal_starts, causal_ends, out,
                len(k), max_seqlen_k, h, d, tile, clean_logits,
            )
    return out
