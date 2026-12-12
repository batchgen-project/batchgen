"""Model-owned speculative inputs; depends only on torch and the standard library.

The caller reserves primary/aux pages before verify, including provisional
tokens. Cache lengths include the whole verify block. Host append and accept
commit belong to the caller; verify never commits provisional KV to the host.
"""

from dataclasses import dataclass
from typing import Callable

import torch


def validate_capture_layers(indices: tuple[int, ...], num_layers: int) -> None:
    if len(set(indices)) != len(indices) or any(
        type(index) is not int or not 0 <= index < num_layers for index in indices
    ):
        raise ValueError(f"capture_layer_indices must be unique layers in [0, {num_layers})")


@dataclass
class Glm5VerifyContext:
    """One call's flattened token metadata and logical top-k carry.

    All rows are live, sequence-major, with positions >= 0. Managers expose
    the existing paged-KV interface. MTP uses a separately provisioned primary
    manager containing layer 78; it never reads or writes auxiliary layer 78.
    ``kv_callback`` optionally receives provisional (layer, primary, aux,
    aux_scales) tensors for the caller to retain until acceptance.
    """

    cache_seqlens: torch.Tensor
    position_ids: torch.Tensor
    primary_slot_indices: torch.Tensor
    aux_slot_indices: torch.Tensor
    primary_manager: object
    aux_manager: object
    max_seqlen: int
    topk_indices: torch.Tensor | None = None
    kv_callback: Callable | None = None
    kv_writer: Callable | None = None

    @classmethod
    def build(cls, *, cache_seqlens, tokens_per_sequence, primary_slot_indices,
              aux_slot_indices, primary_manager, aux_manager, max_seqlen,
              kv_callback=None, valid_token_widths=None, kv_writer=None):
        if cache_seqlens.ndim != 1 or tokens_per_sequence < 1 or max_seqlen < 1:
            raise ValueError("verify requires [B] cache lengths and positive token/context sizes")
        for slots in (primary_slot_indices, aux_slot_indices):
            if slots.shape != cache_seqlens.shape or slots.device != cache_seqlens.device:
                raise ValueError("verify slots must match cache lengths in shape and device")
            if slots.dtype not in (torch.int32, torch.int64):
                raise ValueError("verify slots must be integer tensors")
        if primary_manager is None:
            raise ValueError("verify requires a primary KV manager")
        if cache_seqlens.dtype not in (torch.int32, torch.int64):
            raise ValueError("verify cache lengths must be integer tensors")
        starts = cache_seqlens - tokens_per_sequence
        widths = (torch.full_like(starts, tokens_per_sequence)
                  if valid_token_widths is None else valid_token_widths)
        torch._assert_async(
            ((starts >= 0) & (widths >= 0) & (widths <= tokens_per_sequence)
             & (starts + widths <= max_seqlen)).all(),
            "verify cache lengths must contain the block and fit max_seqlen",
        )
        torch._assert_async((primary_slot_indices >= 0).all(), "verify requires live primary slots")
        if aux_manager is not None:
            torch._assert_async((aux_slot_indices >= 0).all(), "verify requires live auxiliary slots")
        offsets = torch.arange(tokens_per_sequence, device=cache_seqlens.device,
                               dtype=torch.int32)
        causal = (cache_seqlens.to(torch.int32)[:, None]
                  - tokens_per_sequence + 1 + offsets).reshape(-1)
        positions = (causal - 1).clamp(max=max_seqlen - 1)
        causal = torch.minimum(causal.reshape(-1, tokens_per_sequence),
                               (starts + widths)[:, None]).reshape(-1)
        causal = torch.where(widths.repeat_interleave(tokens_per_sequence) > 0, causal, 0)
        return cls(
            causal, positions.to(torch.int64).unsqueeze(1),
            primary_slot_indices.to(torch.int32).repeat_interleave(tokens_per_sequence),
            aux_slot_indices.to(torch.int32).repeat_interleave(tokens_per_sequence),
            primary_manager, aux_manager, max_seqlen, kv_callback=kv_callback, kv_writer=kv_writer,
        )
