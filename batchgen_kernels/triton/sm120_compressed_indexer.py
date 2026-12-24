"""Standalone PyTorch/Triton coarse scoring for 16-head SM120 compressed queries."""

import torch
import triton
import triton.language as tl


@triton.jit
def _coarse_logits(
    Q8, WEIGHTS, COUNTS, TABLE, POOL, OUT,
    rows, table_width, pages, max_pools,
    BLOCK_Q: tl.constexpr,
):
    # One physical page is shared by all queries in a prefill tile.
    first = tl.program_id(0).to(tl.int64) * BLOCK_Q
    page_col = tl.program_id(1)
    seq = first if BLOCK_Q == 1 else 0
    page = tl.load(TABLE + seq * table_width + page_col).to(tl.int64)
    q = first + tl.arange(0, BLOCK_Q)
    g = tl.arange(0, 64)
    group = page_col * 64 + g
    counts = tl.load(COUNTS + q, q < rows, other=0)
    if (page >= 0) & (page < pages) & (page_col * 64 < tl.max(counts, axis=0)):
        # The 64 scales form a trailer, not a per-key suffix.
        base = POOL + page * (64 * 132)
        keys = base.to(tl.pointer_type(tl.float8e4nv))
        scales = (base + 64 * 128).to(tl.pointer_type(tl.float32))
        d = tl.arange(0, 128)
        k8 = tl.load(keys + g[:, None] * 128 + d[None, :])
        scale = tl.load(scales + g)

        head = first * 16 + tl.arange(0, BLOCK_Q * 16)
        active = head // 16 < rows
        query = tl.load(Q8 + head[:, None] * 128 + d[None, :], active[:, None], other=0.0)
        weight = tl.load(WEIGHTS + head, active, other=0.0)
        dots = tl.dot(query, tl.trans(k8), out_dtype=tl.float32)
        weighted = tl.maximum(dots, 0.0) * weight[:, None]
        scores = tl.sum(tl.reshape(weighted, (BLOCK_Q, 16, 64)), axis=1) * scale[None, :]
        logits = tl.where(group[None, :] < counts[:, None], scores, float("-inf"))
    else:
        logits = tl.full((BLOCK_Q, 64), float("-inf"), tl.float32)
    tl.store(
        OUT + q[:, None] * max_pools + group[None, :],
        logits,
        (q[:, None] < rows) & (group[None, :] < max_pools),
    )


def sm120_compressed_indexer_coarse_logits(
    q8: torch.Tensor,
    weights: torch.Tensor,
    cu_q: torch.Tensor,
    row_num_groups: torch.Tensor,
    block_table: torch.Tensor,
    pool_cache: torch.Tensor,
    *,
    max_pools: int,
) -> torch.Tensor:
    """Score one prefill sequence or one decode sequence per query.

    The caller folds query scales and head normalization into weights. Only
    the shape of cu_q is needed for these two layouts. Invalid groups get -inf.
    """
    if type(max_pools) is not int or max_pools < 0:
        raise ValueError("max_pools must be a nonnegative integer")
    tensors = (
        ("q8", q8, torch.float8_e4m3fn),
        ("weights", weights, torch.float32),
        ("cu_q", cu_q, torch.int32),
        ("row_num_groups", row_num_groups, torch.int32),
        ("block_table", block_table, torch.int32),
        ("pool_cache", pool_cache, torch.uint8),
    )
    for name, tensor, dtype in tensors:
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
            raise ValueError(f"{name} must be a {dtype} tensor")
        if not tensor.is_contiguous() or tensor.device != q8.device:
            raise ValueError(f"{name} must be contiguous and on the same device as q8")
    if q8.ndim != 3 or q8.shape[1:] != (16, 128):
        raise ValueError("q8 must have shape [Q, 16, 128]")
    rows = q8.shape[0]
    if weights.shape != (rows, 16) or row_num_groups.shape != (rows,):
        raise ValueError("weights must be [Q, 16] and row_num_groups must be [Q]")
    if cu_q.ndim != 1 or cu_q.shape[0] not in (2, rows + 1):
        raise ValueError("cu_q must have length 2 for prefill or Q + 1 for decode")
    if block_table.ndim != 2 or block_table.shape[0] != cu_q.shape[0] - 1:
        raise ValueError("block_table must have shape [num_seqs, max_pages]")
    if rows and block_table.shape[1] * 64 < max_pools:
        raise ValueError("block_table has too few pages for max_pools")
    if pool_cache.ndim != 3 or pool_cache.shape[1:] != (64, 132):
        raise ValueError("pool_cache must have shape [num_pages, 64, 132]")
    if pool_cache.storage_offset() % 4:
        raise ValueError("pool_cache requires 4-byte alignment for FP32 scales")
    if not rows or not max_pools:
        return q8.new_empty((rows, max_pools), dtype=torch.float32)
    if not q8.is_cuda:
        raise ValueError("coarse scoring requires CUDA tensors")

    block_q = 1 if cu_q.shape[0] == rows + 1 else 16
    grid = (triton.cdiv(rows, block_q), triton.cdiv(max_pools, 64))
    with torch.cuda.device(q8.device):
        out = q8.new_empty((rows, max_pools), dtype=torch.float32)
        _coarse_logits[grid](
            q8, weights, row_num_groups, block_table, pool_cache, out,
            rows, block_table.shape[1], pool_cache.shape[0], max_pools,
            BLOCK_Q=block_q, num_warps=4 if block_q == 1 else 8,
        )
    return out
