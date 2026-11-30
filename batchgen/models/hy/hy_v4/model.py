"""HY4 A49B model implementation for BatchGen (eager reference path).

Architecture facts and anchors: e1-claim-ledger-a49b.md (two passes +
addendum) in the sub-project record directory. This file carries the EAGER
reference modules (the e13 parity baseline); the serving path replaces them
through wrappers, exactly as the GLM-5 package does.

HY4 deltas vs the GLM-5 reference modules:
  - per-head learnable sink enters the softmax DENOMINATOR
    (out *= exp(lse) / (exp(lse) + exp(sink)); ledger A4) — implemented
    eagerly by appending one sink logit column per head before softmax;
  - elementwise gate sigmoid(linear_gate(hidden)) multiplies the attention
    output BEFORE o_proj (ledger A3);
  - rope theta 1e7, interleaved; MRoPE sections [12,10,10] degenerate to a
    single shared position stream on the text path (all three axes carry the
    same position id) — the eager reference implements that degenerate form
    and the VL path must generalize it (ledger A9);
  - iHC layer body replaces the plain residual chain (hy4_layer_body,
    pending the hc.py read — NOT implemented here yet, fail-loud below).
"""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from batchgen.models.hy.hy_v4.config import HyV4Config


class HyV4RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * x.to(dtype)).to(dtype)


class HyV4RotaryEmbedding(nn.Module):
    """Interleaved RoPE, theta 1e7 (text-degenerate MRoPE: one position
    stream; mrope_section row selection is a no-op when all axes agree)."""

    def __init__(self, dim: int, max_position_embeddings: int,
                 base: float = 10000000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (
            torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_position_embeddings = max_position_embeddings

    def forward(self, positions: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        freqs = torch.outer(positions.to(torch.float32), self.inv_freq)
        return freqs.cos(), freqs.sin()


def apply_rope_interleaved(x: torch.Tensor, cos: torch.Tensor,
                           sin: torch.Tensor) -> torch.Tensor:
    """x: [..., seq, dim] with dim even; even/odd lanes interleaved."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x2 * cos + x1 * sin
    return out


class HyV4MLA(nn.Module):
    """MLA + per-head sink + elementwise output gate (eager reference).

    Same latent geometry as GLM-5 (q_lora 2048, kv_lora 512, nope 192 /
    rope 64 / v 256); the DSA indexer is a separate module and is NOT part
    of the eager parity path (eager attends densely — the indexer selects
    a subset, so sparse serving output must match this dense reference only
    within the top-k coverage; e13 defines the comparison).
    """

    def __init__(self, config: HyV4Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.q_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim

        self.q_a_proj = nn.Linear(config.hidden_size, config.q_lora_rank,
                                  bias=False)
        self.q_a_layernorm = HyV4RMSNorm(config.q_lora_rank,
                                         eps=config.rms_norm_eps)
        self.q_b_proj = nn.Linear(config.q_lora_rank,
                                  self.num_heads * self.q_head_dim, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(
            config.hidden_size,
            config.kv_lora_rank + config.qk_rope_head_dim, bias=False)
        self.kv_a_layernorm = HyV4RMSNorm(config.kv_lora_rank,
                                          eps=config.rms_norm_eps)
        self.kv_b_proj = nn.Linear(
            config.kv_lora_rank,
            self.num_heads * (config.qk_nope_head_dim + config.v_head_dim),
            bias=False)
        self.o_proj = nn.Linear(self.num_heads * config.v_head_dim,
                                config.hidden_size, bias=False)
        # HY4 extras (checkpoint names: linear_gate.weight,
        # learnable_sink_param)
        self.linear_gate = nn.Linear(
            config.hidden_size, self.num_heads * config.v_head_dim,
            bias=False)
        self.learnable_sink_param = nn.Parameter(
            torch.full((self.num_heads,), float(config.learnable_sink_init),
                       dtype=torch.float32))
        self.rotary_emb = None  # shared instance, set by HyV4Model
        self.softmax_scale = self.q_head_dim ** -0.5

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.size()

        q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        q = q.view(bsz, q_len, self.num_heads, self.q_head_dim).transpose(1, 2)

        kv_a_with_rope = self.kv_a_proj_with_mqa(hidden_states)
        kv_a, k_rope = torch.split(
            kv_a_with_rope,
            [self.config.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv_b = self.kv_b_proj(self.kv_a_layernorm(kv_a))
        kv_b = kv_b.view(bsz, q_len, self.num_heads,
                         self.qk_nope_head_dim + self.v_head_dim).transpose(1, 2)
        k_nope, v = torch.split(
            kv_b, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)

        q_nope, q_rope = torch.split(
            q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        k_rope = k_rope.unsqueeze(1)  # [b, 1, s, rope] (MQA-style shared key)

        if position_ids is None:
            position_ids = torch.arange(q_len, device=hidden_states.device)
        cos, sin = self.rotary_emb(position_ids.reshape(-1))
        cos = cos.view(q_len, -1)
        sin = sin.view(q_len, -1)
        q_rope = apply_rope_interleaved(q_rope, cos, sin)
        k_rope = apply_rope_interleaved(k_rope, cos, sin)
        k_rope = k_rope.expand(-1, self.num_heads, -1, -1)

        q = torch.cat([q_nope, q_rope], dim=-1)
        k = torch.cat([k_nope, k_rope], dim=-1)

        scores = torch.matmul(q, k.transpose(2, 3)) * self.softmax_scale
        if attention_mask is not None:
            scores = scores + attention_mask

        # Sink enters the softmax denominator: append one per-head sink
        # logit column, softmax in fp32, then drop the sink column (its
        # probability mass is discarded — out *= exp(lse)/(exp(lse)+exp(sink))).
        sink = self.learnable_sink_param.view(1, self.num_heads, 1, 1)
        sink = sink.expand(bsz, -1, q_len, 1).to(scores.dtype)
        probs = F.softmax(
            torch.cat([scores, sink], dim=-1), dim=-1, dtype=torch.float32)
        probs = probs[..., :-1].to(q.dtype)

        attn_output = torch.matmul(probs, v)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(
            bsz, q_len, self.num_heads * self.v_head_dim)

        # Elementwise gate BEFORE o_proj (ledger A3).
        gate = torch.sigmoid(self.linear_gate(hidden_states))
        attn_output = attn_output * gate
        return self.o_proj(attn_output)


def hy4_layer_body(*args, **kwargs):
    raise NotImplementedError(
        "hy4_layer_body (iHC carrier flow) is not implemented yet: the "
        "pre/post/head gate math must be transcribed from the reference "
        "(vllm hy_v4/nvidia/hc.py) before any layer can run — refusing "
        "rather than substituting a plain residual chain (ledger risk B3).")
