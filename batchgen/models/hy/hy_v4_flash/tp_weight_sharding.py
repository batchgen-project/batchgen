"""Shard Flash attention weights without splitting FP8 blocks."""
import torch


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
