"""Single-sequence eager reference for the Flash compressed DSA index."""

from dataclasses import dataclass
import math

import torch
from torch import nn

from ..hy_v4.model import HyV4RMSNorm, HyV4RotaryEmbedding, apply_rope_interleaved


def fwht(x):
    width = x.shape[-1]
    if width <= 0 or width & (width - 1):
        raise ValueError(f"Hadamard width must be a power of two, got {width}")
    result = x.float()
    stride = 1
    while stride < width:
        left, right = result.unflatten(-1, (-1, 2, stride)).unbind(-2)
        result = torch.cat((left + right, left - right), dim=-1).flatten(-2)
        stride *= 2
    return result / math.sqrt(width)


def transform(x, positions, rope):
    """Rotate tail pairs, pack even/odd lanes, transform and return E4M3 values and their per-row scales."""
    cos, sin = rope(positions)
    rotary_dim = cos.shape[-1] * 2
    plain, tail = x.split((x.shape[-1] - rotary_dim, rotary_dim), dim=-1)
    rotated = apply_rope_interleaved(tail, cos[:, None], sin[:, None]).bfloat16()
    y = fwht(torch.cat((plain, rotated[..., ::2], rotated[..., 1::2]), dim=-1))
    scale = (y.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448).log2().ceil().exp2()
    return (y / scale).clamp(-448, 448).to(torch.float8_e4m3fn), scale


def select_tokens(scores, start, group_topk):
    """Pack sorted historical group members and the live part of the current group."""
    result = torch.full((len(scores), group_topk * 4), -1, dtype=torch.int32, device=scores.device)
    offsets = torch.arange(4, device=scores.device)
    for row, score in enumerate(scores):
        group, last = divmod(start + row, 4)
        if group >= group_topk:
            old = score[:group].topk(group_topk - 1).indices.sort().values
        else:
            old = torch.arange(group, device=scores.device)
        tokens = torch.cat(((4 * old[:, None] + offsets).flatten(), 4 * group + offsets[:last + 1]))
        result[row, :len(tokens)] = tokens
    return result


@dataclass
class IndexState:
    keys: torch.Tensor  # completed group keys in E4M3FN
    scales: torch.Tensor  # one FP32 power-of-two multiplier per group
    tail: torch.Tensor  # normalized token keys of the incomplete group


class CompressedIndexer(nn.Module):
    def __init__(self, config):
        super().__init__()
        settings = config.compressed_indexer
        if settings["compress_ratio"] != 4 or settings["key_pooling"] != "gated":
            raise ValueError(f"Unsupported compressed pooling {settings}")
        self.heads = config.index_n_heads
        dim = config.index_head_dim
        if (settings["head_dim"] != dim or settings["num_attention_heads"] != self.heads
                or dim < config.qk_rope_head_dim or dim & (dim - 1)):
            raise ValueError("Inconsistent compressed indexer head geometry")
        if not settings["skip_fine_select"] or settings["reuse_fine_indexer"]:
            raise ValueError("HY4 Flash eager indexer supports only coarse group selection")
        self.group_topk = settings["group_topk"]
        if self.group_topk <= 0 or settings["candidate_topk"] != config.index_topk:
            raise ValueError("Invalid compressed indexer candidate/group top-k")
        if config.index_topk != self.group_topk * 4:
            raise ValueError("index_topk must equal 4 * group_topk")
        self.query_projection = nn.Linear(config.q_lora_rank, self.heads * dim, bias=False, dtype=torch.bfloat16)
        self.token_key_projection = nn.Linear(config.hidden_size, dim, bias=False, dtype=torch.bfloat16)
        self.head_weight_projection = nn.Linear(config.hidden_size, self.heads, bias=False, dtype=torch.bfloat16)
        self.token_key_norm = HyV4RMSNorm(dim, config.rms_norm_eps).bfloat16()
        self.key_value_projection = nn.Linear(dim, dim, bias=False, dtype=torch.float32)
        self.key_gate_projection = nn.Linear(dim, dim, bias=False, dtype=torch.float32)
        self.intra_group_ape = nn.Parameter(torch.zeros(4, dim, dtype=torch.float32))
        self.key_norm = HyV4RMSNorm(dim, config.rms_norm_eps)
        self.rope = HyV4RotaryEmbedding(config.qk_rope_head_dim, config.max_position_embeddings,
                                        config.rope_parameters["deepseek_sparse_attention"]["rope_theta"])

    def pool(self, groups):
        groups = groups.float()
        logits = self.key_gate_projection(groups) + self.intra_group_ape
        pooled = (logits.softmax(-2) * self.key_value_projection(groups)).sum(-2)
        return self.key_norm(pooled).bfloat16()

    def forward(self, x, query_latent, state=None):
        raw = self.token_key_norm(self.token_key_projection(x)).bfloat16()
        keys = raw.new_empty((0, raw.size(-1)), dtype=torch.float8_e4m3fn) if state is None else state.keys
        scales = raw.new_empty((0, 1), dtype=torch.float32) if state is None else state.scales
        tail = raw[:0] if state is None else state.tail
        start = len(keys) * 4 + len(tail)
        positions = torch.arange(start, start + len(x), device=x.device)
        members = torch.cat((tail, raw))
        end = len(members) // 4 * 4
        if end:
            pooled = self.pool(members[:end].unflatten(0, (-1, 4)))
            first = torch.arange(len(pooled), device=x.device) * 4 + len(keys) * 4
            new_keys, new_scales = transform(pooled[:, None], first, self.rope)
            keys = torch.cat((keys, new_keys[:, 0]))
            scales = torch.cat((scales, new_scales[:, 0]))
        queries = self.query_projection(query_latent).unflatten(-1, (self.heads, -1))
        queries, q_scales = transform(queries.bfloat16(), positions, self.rope)
        dots = (queries.float() @ keys.float().T).relu()
        coefficients = self.head_weight_projection(x).float() / math.sqrt(queries.size(1) * queries.size(2))
        scores = (dots * (coefficients.unsqueeze(-1) * q_scales)).sum(1) * scales.T
        return select_tokens(scores, start, self.group_topk), IndexState(keys, scales, members[end:].clone())
