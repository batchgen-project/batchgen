"""Pure tensor slicing and weight-prep helpers for HY4 attention-group TP and DSA."""

from __future__ import annotations

from typing import Tuple

import torch


def shard_hy4_vocab_tensor(
    weight: torch.Tensor, tp_size: int, tp_rank: int, align: int = 64
) -> Tuple[torch.Tensor, int]:
    """Return one equally sized, aligned vocabulary shard and the unpadded size."""
    if tp_size < 1 or not 0 <= tp_rank < tp_size:
        raise ValueError(f"HY4 vocab TP: invalid rank {tp_rank}/{tp_size}")
    if weight.ndim != 2 or align < 1:
        raise ValueError("HY4 vocab TP requires a 2D weight and positive alignment")
    vocab, hidden = weight.shape
    if tp_size == 1:
        return weight, vocab
    chunk = ((vocab + tp_size * align - 1) // (tp_size * align)) * align
    # Pad only this rank's shard, avoiding a transient padded full-vocab weight.
    shard = weight.new_zeros((chunk, hidden))
    start = tp_rank * chunk
    count = max(0, min(chunk, vocab - start))
    shard[:count].copy_(weight[start:start + count])
    return shard, vocab


def _slice(tensor: torch.Tensor, name: str, dim: int, tp_size: int, tp_rank: int) -> torch.Tensor:
    if tp_size == 1:
        return tensor
    if tp_size <= 0 or not 0 <= tp_rank < tp_size:
        raise ValueError(f"HY4 TP: invalid rank {tp_rank}/{tp_size} for {name}")
    width = tensor.shape[dim]
    if width % tp_size != 0:
        raise ValueError(
            f"HY4 TP: tensor {name} shape {tuple(tensor.shape)} cannot be split "
            f"across TP={tp_size} on dim {dim}"
        )
    chunk = width // tp_size
    return tensor.narrow(dim, tp_rank * chunk, chunk).contiguous()


def shard_hy4_mlp_tensor(
    tensor: torch.Tensor, name: str, tp_size: int, tp_rank: int
) -> torch.Tensor:
    """Shard a standard SwiGLU MLP (shared expert or layer-0 dense MLP) across TP.

    ``gate_proj`` / ``up_proj`` are column-parallel (dim 0); ``down_proj`` is
    row-parallel (dim 1). Summing the per-rank ``down_proj`` outputs recovers
    the exact unsharded MLP output.
    """
    if tp_size == 1:
        return tensor
    base = name.split(".", 1)[0]
    if base in ("gate_proj", "up_proj", "shared_gate_proj", "shared_up_proj"):
        return _slice(tensor, name, 0, tp_size, tp_rank)
    if base in ("down_proj", "shared_down_proj"):
        return _slice(tensor, name, 1, tp_size, tp_rank)
    raise ValueError(f"HY4 TP: unsupported MLP tensor {name!r}")


def shard_hy4_attn_tensor(
    tensor: torch.Tensor, name: str, tp_size: int, tp_rank: int
) -> torch.Tensor:
    """Shard HY4 MLA + elementwise gate + learnable sink weights across TP.

    Replicated across the TP group:
      - ``q_a_proj``, ``q_a_layernorm``, ``kv_a_proj_with_mqa``, ``kv_a_layernorm``
      - ``indexer`` (replicated MQA indexer gives identical top-k selection on every rank)
    Column-parallel (dim 0, per-head output slice):
      - ``q_b_proj``, ``kv_b_proj``, ``linear_gate``, ``learnable_sink_param``
    Row-parallel (dim 1, per-head input slice):
      - ``o_proj``
    """
    if tp_size == 1:
        return tensor
    if tp_size <= 0 or not 0 <= tp_rank < tp_size:
        raise ValueError(f"HY4 TP: invalid MLA rank {tp_rank}/{tp_size}")
    base = name.split(".", 1)[0]
    if base in (
        "q_a_proj",
        "q_a_layernorm",
        "kv_a_proj_with_mqa",
        "kv_a_layernorm",
        "indexer",
    ):
        return tensor
    if tensor.dtype == torch.float8_e4m3fn:
        dim = 1 if base == "o_proj" else 0
        if tensor.shape[dim] % (128 * tp_size):
            raise ValueError(f"HY4 TP shard for {name} would split a 128-element FP8 block")
    if base in ("q_b_proj", "kv_b_proj", "linear_gate", "learnable_sink_param"):
        return _slice(tensor, name, 0, tp_size, tp_rank)
    if base == "o_proj":
        return _slice(tensor, name, 1, tp_size, tp_rank)
    raise ValueError(f"HY4 TP: unsupported MLA tensor {name!r}")


def permute_indexer_tail_rope_to_front(
    tensor: torch.Tensor,
    name: str,
    *,
    index_head_dim: int,
    rope_dim: int,
) -> torch.Tensor:
    """Swap [0:d-r, d-r:d] -> [d-r:d, 0:d-r] on HY4 indexer projections.

    HY4 rotates the TAIL ``rope_dim`` (64) dimensions of each 128-dim indexer
    head, whereas the shared AOT ``fused_indexer_k_norm_rope_write_fp8`` and
    interleaved Q-RoPE kernels rotate the LEADING ``rope_dim`` dimensions.
    Because LayerNorm, per-token amax FP8 scaling, and the Q·K inner product
    are all permutation-invariant across the 128 head dimensions (and HY4 uses
    no Hadamard mixing), permuting ``wk``, ``k_norm.{weight,bias}``, and each
    head of ``wq_b`` once at bind time is mathematically identical to tail RoPE.
    """
    nope = index_head_dim - rope_dim
    if nope <= 0 or rope_dim <= 0:
        raise ValueError(
            f"HY4 indexer permute requires 0 < rope_dim < index_head_dim, "
            f"got rope_dim={rope_dim}, index_head_dim={index_head_dim}"
        )
    if name == "wk.weight":
        if tensor.shape[0] != index_head_dim:
            raise ValueError(f"wk.weight dim 0 mismatch: {tuple(tensor.shape)}")
        return torch.cat((tensor[nope:], tensor[:nope]), dim=0).contiguous()
    if name in ("k_norm.weight", "k_norm.bias"):
        if tensor.shape != (index_head_dim,):
            raise ValueError(f"{name} shape mismatch: {tuple(tensor.shape)}")
        return torch.cat((tensor[nope:], tensor[:nope]), dim=0).contiguous()
    if name == "wq_b.weight":
        if tensor.shape[0] % index_head_dim != 0:
            raise ValueError(f"wq_b.weight dim 0 not divisible by {index_head_dim}")
        n_heads = tensor.shape[0] // index_head_dim
        view = tensor.view(n_heads, index_head_dim, tensor.shape[1])
        swapped = torch.cat((view[:, nope:, :], view[:, :nope, :]), dim=1)
        return swapped.reshape(tensor.shape).contiguous()
    if name == "weights_proj.weight":
        return tensor
    raise ValueError(f"HY4 indexer permute: unexpected tensor {name!r}")
