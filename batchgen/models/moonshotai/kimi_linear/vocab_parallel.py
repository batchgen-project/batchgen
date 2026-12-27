"""Vocab-parallel embedding and lm_head for the head-parallel (TP-G) K3 decode.

Slice 2 of DECODE_CONCURRENCY_PLAN.md: ``embed_tokens`` and ``lm_head`` are
2.19 GiB each per rank on the world16 K3 and were replicated on every rank of
the TP8 attention group. Each rank now holds the vocab rows
``[c * V/G, (c + 1) * V/G)`` (c = tp rank):

* ``VocabParallelEmbedding``: masked local lookup + one all_reduce over the
  TP group (the group's rows are replicated, so every rank needs the full
  embedding of every row). Once per forward, graph-capturable.
* ``VocabParallelLMHead``: local ``[rows, V/G]`` logits + one all_gather over
  the TP group, returned as the full ``[..., V]`` tensor the worker's
  sampling consumes (52 MB at 160 rows, NVLink). The greedy fast path
  (all_gather of per-rank argmax only) can replace the gather later.

Both keep the nn.Embedding / nn.Linear call contracts, so the prefill and
decode callers do not change.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class VocabParallelEmbedding(nn.Module):
    def __init__(self, weight_shard: torch.Tensor, vocab_start: int, tp_group,
                 padding_idx=None):
        super().__init__()
        self.weight = nn.Parameter(weight_shard.detach(), requires_grad=False)
        self.vocab_start = int(vocab_start)
        self.shard_size = int(weight_shard.shape[0])
        self.tp_group = tp_group
        self.padding_idx = padding_idx
        self.embedding_dim = int(weight_shard.shape[1])

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        import torch.distributed as dist
        local = input_ids - self.vocab_start
        mask = (local >= 0) & (local < self.shard_size)
        local = torch.where(mask, local, torch.zeros_like(local))
        out = F.embedding(local, self.weight)
        out = out * mask.unsqueeze(-1).to(out.dtype)
        reduce = getattr(self, "_decode_tp_all_reduce", None)
        if reduce is None:
            dist.all_reduce(out, group=self.tp_group)
        else:
            out = reduce(out)
        return out


class VocabParallelLMHead(nn.Module):
    def __init__(self, weight_shard: torch.Tensor, vocab_size: int, tp_size: int,
                 tp_group):
        super().__init__()
        self.weight = nn.Parameter(weight_shard.detach(), requires_grad=False)
        self.vocab_size = int(vocab_size)
        self.tp_size = int(tp_size)
        self.tp_group = tp_group
        self.in_features = int(weight_shard.shape[1])
        self.out_features = self.vocab_size
        self.bias = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        import torch.distributed as dist

        if (
            hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and self.weight.dtype == torch.bfloat16
        ):
            from batchgen.ops.gemm.small_m_bf16 import small_m_bf16_linear

            lead = tuple(hidden_states.shape[:-1])
            flat = hidden_states.reshape(-1, hidden_states.shape[-1]).contiguous()
            local = small_m_bf16_linear(flat, self.weight).view(*lead, self.weight.shape[0])
        else:
            local = F.linear(hidden_states, self.weight).contiguous()   # [..., V/G]
        gathered = local.new_empty((self.tp_size,) + tuple(local.shape))
        ag_fp32 = getattr(self, "_decode_tp_all_gather_fp32", None)
        local_bytes = local.numel() * local.element_size()
        if (
            ag_fp32 is not None
            and local.is_cuda
            and local.dtype == torch.bfloat16
            and local.is_contiguous()
            and local_bytes > 0
            and local_bytes <= 24 * 1024 * 1024
            and (local_bytes % 16) == 0
            and (local.shape[-1] % 2) == 0
        ):
            rows = local.numel() // local.shape[-1]
            ag_fp32(
                local.view(torch.float32).view(rows, local.shape[-1] // 2),
                gathered.view(torch.float32).view(self.tp_size * rows, local.shape[-1] // 2),
            )
        else:
            dist.all_gather_into_tensor(gathered, local, group=self.tp_group)
        return assemble_gathered_logits(gathered, self.vocab_size)


def assemble_gathered_logits(gathered: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """[G, ..., V/G] (rank-major all_gather) -> [..., V] with rank c's slice at
    columns [c*V/G, (c+1)*V/G)."""
    lead = tuple(gathered.shape[1:-1])
    if (
        gathered.is_cuda
        and gathered.dtype == torch.bfloat16
        and gathered.is_contiguous()
        and gathered.dim() >= 3
        and (gathered.shape[-1] & 7) == 0
        and (gathered.data_ptr() & 15) == 0
    ):
        from batchgen.ops.moe.routing import (
            assemble_gathered_logits_bf16_cuda,
            has_assemble_gathered_logits_bf16,
        )

        if has_assemble_gathered_logits_bf16():
            rows = 1
            for d in lead:
                rows *= int(d)
            out = assemble_gathered_logits_bf16_cuda(
                gathered.view(gathered.shape[0], rows, gathered.shape[-1])
            )
            return out.view(*lead, vocab_size)
    perm = list(range(1, gathered.dim() - 1)) + [0, gathered.dim() - 1]
    return gathered.permute(*perm).reshape(*lead, vocab_size)


def vocab_shard_bounds(vocab_size: int, tp_size: int, tp_rank: int):
    if vocab_size % tp_size:
        raise RuntimeError(
            f"vocab size {vocab_size} is not divisible by the TP size {tp_size}")
    rows = vocab_size // tp_size
    return tp_rank * rows, (tp_rank + 1) * rows
