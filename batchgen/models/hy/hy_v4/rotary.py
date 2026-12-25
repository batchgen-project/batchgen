"""Interleaved RoPE shared by HY4 eager and serving projections; depends only on torch."""

import torch


def mrope_cos_sin(positions: torch.Tensor, inv_freq: torch.Tensor):
    """HY4 image MRoPE, with one FP32 angle per adjacent channel pair."""
    if (positions.ndim != 2 or positions.shape[0] != 3
            or positions.dtype not in (torch.int32, torch.int64)):
        raise ValueError("HY4 MRoPE requires integer positions [3, tokens]")
    if inv_freq.shape != (32,):
        raise ValueError("HY4 interleaved MRoPE sections [12, 10, 10] require 32 frequencies")

    # Ten interleaved T,H,W triplets followed by the remaining two T pairs.
    axes = positions.T.float()
    triplets = axes[:, None, :] * inv_freq[:30].float().view(10, 3)
    tail = axes[:, :1] * inv_freq[30:].float()
    angles = torch.cat((triplets.flatten(1), tail), dim=1)
    return angles.cos(), angles.sin()


def apply_rope_interleaved(x: torch.Tensor, cos: torch.Tensor,
                           sin: torch.Tensor) -> torch.Tensor:
    """x: [..., seq, dim] with dim even; even/odd lanes interleaved."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x2 * cos + x1 * sin
    return out
