"""Pack checkpoint E2M1 pairs into Marlin v1 tiles on the copy destination."""

import torch
import triton
import triton.language as tl

MODULE_CONTRACT = {
    "purpose": "Pack V4.1 codes and group live routes for Marlin.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (),
}


@triton.jit
def dsv41_marlin_route_layout_kernel(
    Ids, Live, Starts, Counts, Rows, Reduce, ActiveExperts, ActiveCount, tokens,
    E: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr, LANES: tl.constexpr,
    E_PAD: tl.constexpr,
):
    pid = tl.program_id(0)
    slot = tl.arange(0, BLOCK)
    valid = slot < tokens * K
    expert = tl.load(Ids + slot, valid, E + 1).to(tl.int32)
    if Live is not None:
        expert = tl.where(tl.load(Live + slot, valid, 1) != 0, expert, E)
    if ActiveExperts is not None and pid == tokens + E:
        e_idx = tl.arange(0, E_PAD)
        in_e = e_idx < E
        live_slot = valid & (expert < E)
        has_e = tl.sum(
            ((expert[:, None] == e_idx[None, :]) & live_slot[:, None]).to(tl.int32),
            axis=0,
        ) > 0
        active = has_e & in_e
        pos = tl.cumsum(active.to(tl.int32), axis=0) - 1
        tl.store(ActiveExperts + pos, e_idx, mask=active)
        tl.store(ActiveCount, tl.sum(active.to(tl.int32), axis=0))
    elif pid >= tokens:
        e = pid - tokens
        start = tl.sum((expert < e).to(tl.int32), 0)
        count = tl.sum((expert == e).to(tl.int32), 0)
        tl.store(Starts + e, start)
        tl.store(Counts + e, count)
        if e == E - 1:
            tl.store(Starts + E, start + count)
    else:
        lane = tl.arange(0, LANES)
        index = pid * K + lane
        key = tl.load(Ids + index, lane < K, E + 1).to(tl.int32)
        if Live is not None:
            key = tl.where(tl.load(Live + index, lane < K, 1) != 0, key, E)
        # Break equal expert IDs by original slot, including the sentinel.
        before = (expert[None, :] < key[:, None]) | (
            (expert[None, :] == key[:, None]) & (slot[None, :] < index[:, None])
        )
        row = tl.sum(before.to(tl.int32), 1)
        tl.store(Rows + index, row, lane < K)
        ordered = tl.sort(tl.where(lane < K, row, BLOCK))
        tl.store(Reduce + index, ordered, lane < K)


def dsv41_marlin_route_layout(ids, live, experts, *, return_active=False):
    """Group all slots or select them with a bool mask or nonzero FP32 routes."""
    if live is not None and (live.dtype not in (torch.bool, torch.float32)
                             or live.shape != ids.shape or live.device != ids.device):
        raise ValueError("expected bool or FP32 routes matching ids shape and device")
    tokens, k = ids.shape
    if not 0 < experts <= 64 or not 0 < ids.numel() <= 1024 or not 0 < k <= 8:
        raise ValueError("expected up to 1024 Marlin slots with at most eight routes per token")
    if return_active and ids.numel() > 128:
        raise ValueError("fused active expert compaction supports up to 128 Marlin slots")
    starts = ids.new_empty(experts + 1, dtype=torch.int32)
    counts = ids.new_empty(experts, dtype=torch.int32)
    rows = ids.new_empty(ids.numel(), dtype=torch.int64)
    reduce = ids.new_empty(ids.shape, dtype=torch.int64)
    active_experts = ids.new_empty(experts, dtype=torch.int32) if return_active else None
    active_count = ids.new_empty((1,), dtype=torch.int32) if return_active else None
    grid = (tokens + experts + (1 if return_active else 0),)
    with torch.cuda.device(ids.device):
        dsv41_marlin_route_layout_kernel[grid](
            ids.contiguous(), None if live is None else live.contiguous(),
            starts, counts, rows, reduce, active_experts, active_count,
            tokens, experts, k,
            triton.next_power_of_2(ids.numel()),
            max(2, triton.next_power_of_2(k)),
            triton.next_power_of_2(experts),
        )
    if return_active:
        return starts, counts, rows, reduce, active_experts, active_count
    return starts, counts, rows, reduce


@triton.jit
def _pack(src, dst, N: tl.constexpr, K: tl.constexpr):
    # Each 16x64 tile contains 32 lanes x 4 words. The four source
    # bytes for a word hold adjacent K pairs, low nibble first.
    tile = tl.program_id(0)
    e = tl.program_id(1)
    word = tl.arange(0, 128)
    lane = word // 4
    n = tile % (N // 64) * 64 + word % 4 * 16 + lane // 4
    k = tile // (N // 64) * 8 + lane % 4
    base = e.to(tl.int64) * (N * K // 2)
    addr = src + base + n * (K // 2) + k
    packed = tl.full((128,), 0, tl.int32)
    for j in tl.static_range(4):
        byte = tl.load(addr + (j // 2) * 8 * (K // 2) + (j % 2) * 4).to(tl.int32)
        packed |= ((byte & 15) << (4 * j)) | ((byte >> 4) << (16 + 4 * j))
    tl.store(dst + base // 4 + tile * 128 + word, packed)


def pack_marlin(weight, scale):
    e, n, half_k = weight.shape
    packed = torch.empty_like(weight)
    _pack[(n * half_k // 512, e)](weight, packed.view(torch.int32), n, half_k * 2)
    # Transpose each run of 64 output channels as an 8x8 matrix.
    scales = scale.view(e, n // 64, 8, 8, -1).permute(0, 4, 1, 3, 2)
    return packed, scales.contiguous().view_as(scale)
