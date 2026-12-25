"""Intra-group MoE token scatter/gather for TP-G attention + world-EP MoE."""

from __future__ import annotations

from typing import List, Tuple

import torch


def balanced_row_split(num_rows: int, group_size: int) -> List[Tuple[int, int]]:
    """Contiguous balanced split of ``num_rows`` across ``group_size`` ranks."""
    if group_size <= 0:
        raise ValueError(f"group_size must be > 0, got {group_size}")
    base, rem = divmod(int(num_rows), group_size)
    offs = [0]
    for g in range(group_size):
        offs.append(offs[-1] + base + (1 if g < rem else 0))
    return [(offs[g], offs[g + 1]) for g in range(group_size)]


def scatter_rows(x: torch.Tensor, group_size: int, group_rank: int) -> torch.Tensor:
    """Pure local slice of group-replicated rows ``x`` for ``group_rank``."""
    s, e = balanced_row_split(x.shape[0], group_size)[group_rank]
    return x[s:e]


def reassemble_rows(
    gathered: torch.Tensor, num_rows: int, group_size: int
) -> torch.Tensor:
    """Rebuild ``(num_rows, H)`` from padded ``(group_size, ntp, H)`` gather."""
    splits = balanced_row_split(num_rows, group_size)
    hidden = gathered.shape[-1]
    out = gathered.new_empty((num_rows, hidden))
    for g, (s, e) in enumerate(splits):
        if e > s:
            out[s:e].copy_(gathered[g, : e - s])
    return out


def all_gather_rows(
    routed_local: torch.Tensor,
    num_rows: int,
    group_size: int,
    group_rank: int,
    group,
) -> torch.Tensor:
    """Reassemble the full ``(num_rows, H)`` group batch across the TP group."""
    import torch.distributed as dist

    splits = balanced_row_split(num_rows, group_size)
    ntp = max((e - s) for s, e in splits)
    hidden = routed_local.shape[-1]
    n = routed_local.shape[0]
    if n == ntp:
        send = routed_local.contiguous()
    else:
        send = routed_local.new_zeros((ntp, hidden))
        if n > 0:
            send[:n].copy_(routed_local)
    gathered = routed_local.new_empty((group_size * ntp, hidden))
    dist.all_gather_into_tensor(gathered, send, group=group)
    if num_rows == group_size * ntp:
        return gathered
    return reassemble_rows(gathered.view(group_size, ntp, hidden), num_rows, group_size)
