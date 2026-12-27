# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                         #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
# ---------------------------------------------------------------------------- #

"""Merge partial attention over disjoint KV shards by log-sum-exp.

Decode context parallel splits one query's keys over the ranks of its
attention group; each rank returns the attention output over its own keys
``o_r`` and the natural-log log-sum-exp of its scaled logits ``l_r``. Softmax
over the union of the shards is then exactly

    m = max_r l_r,   w_r = exp(l_r - m),   o = sum_r w_r o_r / sum_r w_r

because ``exp(l_r)`` is shard r's softmax denominator. A shard that holds no
key of a row contributes nothing: it is marked absent and its weight is zero
(its kernel output for that row is not read). A row present on no shard is
graph padding (a real row of length >= 1 always has its token 0 on rank 0);
its output is unspecified and must not be consumed, exactly as the padding
rows of the trtllm-gen launch. The op does no host synchronization, so it can
run inside a captured decode graph (K8).

Units: ``l_r`` must be natural-log LSE (flashinfer ``return_lse_base="basee"``);
trtllm-gen's default base-2 LSE would weight the shards wrongly.
"""

from __future__ import annotations

import torch


class LseMergeError(ValueError):
    """Partial attention states that cannot be merged."""


def merge_attention_states(
    outs: torch.Tensor, lses: torch.Tensor, present: torch.Tensor
) -> torch.Tensor:
    """Merge ``G`` partial attention states.

    ``outs``     [G, B, H, D] partial outputs (any float dtype)
    ``lses``     [G, B, H]    natural-log LSE of each partial, float32
    ``present``  [G, B]       bool: shard g holds at least one key of row b
    returns      [B, H, D]    in ``outs.dtype``; accumulation in float32
    """
    if outs.dim() != 4 or lses.dim() != 3 or present.dim() != 2:
        raise LseMergeError(
            f"expected outs [G,B,H,D], lses [G,B,H], present [G,B]; got "
            f"{tuple(outs.shape)}, {tuple(lses.shape)}, {tuple(present.shape)}"
        )
    if outs.shape[:3] != lses.shape or lses.shape[:2] != present.shape:
        raise LseMergeError(
            f"shapes disagree: outs {tuple(outs.shape)}, lses "
            f"{tuple(lses.shape)}, present {tuple(present.shape)}"
        )
    if lses.dtype != torch.float32:
        raise LseMergeError(f"lses must be float32, got {lses.dtype}")
    if present.dtype != torch.bool:
        raise LseMergeError(f"present must be bool, got {present.dtype}")
    masked = torch.where(
        present.unsqueeze(-1), lses, torch.full_like(lses, float("-inf"))
    )
    top = masked.max(dim=0).values
    weights = torch.exp(masked - top.unsqueeze(0))
    total = weights.sum(dim=0)
    # A zero weight does not cancel a NaN or Inf an absent shard's kernel may
    # leave (0 * nan == nan), so absent partials are zeroed, not just weighted.
    # The zero is written in place on the partials' own device: a constant
    # tensor built here would live on the CPU and force a host-to-device copy,
    # which a captured decode graph refuses.
    partials = outs.float().masked_fill(~present.view(*present.shape, 1, 1), 0.0)
    merged = (weights.unsqueeze(-1) * partials).sum(dim=0) / total.unsqueeze(-1)
    return merged.to(outs.dtype)
