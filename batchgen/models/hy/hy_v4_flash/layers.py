"""HY4 Flash decoder building blocks shared by eager and serving modules."""
from typing import Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from .config import HyV4FlashConfig


def apply_rope_interleaved(x: torch.Tensor, cos: torch.Tensor,
                           sin: torch.Tensor) -> torch.Tensor:
    """x: [..., seq, dim] with dim even; even/odd lanes interleaved."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x2 * cos + x1 * sin
    return out


class HyV4RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
            and self.weight.dtype == x.dtype
        ):
            from batchgen_kernels.common.mgn import fused_rmsnorm

            orig_shape = x.shape
            out = fused_rmsnorm(
                x.reshape(-1, orig_shape[-1]),
                self.weight,
                self.variance_epsilon,
            )
            return out.view(orig_shape)
        dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight.to(torch.float32) * x).to(dtype)


class HyV4RotaryEmbedding(nn.Module):
    """Adjacent-pair rotary tables for text [N] or multimodal [3, N] positions."""

    def __init__(self, dim: int, max_position_embeddings: int,
                 base: float = 10000000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (
            torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_position_embeddings = max_position_embeddings

    def forward(self, positions: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        if positions.ndim == 1:
            freqs = torch.outer(positions.float(), self.inv_freq)
        elif positions.ndim == 2 and positions.size(0) == 3:
            # [12,10,10] interleaves T,H,W ten times, then keeps two T pairs.
            freqs = torch.outer(positions[0].float(), self.inv_freq)
            for axis in (1, 2):
                cols = slice(axis, 30, 3)
                freqs[:, cols] = positions[axis, :, None].float() * self.inv_freq[cols]
        else:
            raise ValueError("Expected RoPE positions [N] or [3,N]")
        return freqs.cos(), freqs.sin()


class HyV4MLA(nn.Module):
    """MLA + per-head sink + elementwise output gate (eager reference).

    The attention mask defines the visible rows. The phase wrapper supplies
    the indexer selection through that mask.
    """

    def __init__(self, config: HyV4FlashConfig, layer_idx: int):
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
        width = self.num_heads * config.v_head_dim
        self.o_proj = nn.Linear(width, config.hidden_size, bias=False)
        self.linear_gate = nn.Linear(config.hidden_size, width, bias=False)
        self.learnable_sink_param = nn.Parameter(
            torch.full((self.num_heads,), float(config.learnable_sink_init),
                       dtype=torch.float32))
        self.rotary_emb = None
        self.softmax_scale = self.q_head_dim ** -0.5

    def project_query(self, hidden_states, cos, sin):
        bsz, q_len, _ = hidden_states.size()
        q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        q = q.view(bsz, q_len, self.num_heads, self.q_head_dim).transpose(1, 2)
        q_nope, q_rope = torch.split(
            q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        return torch.cat([q_nope, apply_rope_interleaved(q_rope, cos, sin)], dim=-1)

    def project_kv(self, hidden_states, cos, sin):
        kv_a, k_rope = torch.split(
            self.kv_a_proj_with_mqa(hidden_states),
            [self.config.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        return self.kv_a_layernorm(kv_a), apply_rope_interleaved(
            k_rope.unsqueeze(1), cos, sin).squeeze(1)

    def attend(self, hidden_states, q, kv_latent, k_rope, attention_mask):
        bsz, q_len, _ = hidden_states.size()
        kv_b = self.kv_b_proj(kv_latent)
        kv_b = kv_b.view(bsz, kv_latent.size(1), self.num_heads,
                         self.qk_nope_head_dim + self.v_head_dim).transpose(1, 2)
        k_nope, v = torch.split(
            kv_b, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k_rope = k_rope.unsqueeze(1).expand(-1, self.num_heads, -1, -1)
        k = torch.cat([k_nope, k_rope], dim=-1)

        scores = torch.matmul(q.float(), k.float().transpose(2, 3)) * self.softmax_scale
        if attention_mask is not None:
            scores = scores + attention_mask.float()

        # Sink enters the softmax denominator in fp32 (K7: learnable_sink_param
        # stays fp32 — never downcast scores or sink to bf16 before softmax).
        sink = self.learnable_sink_param.float().view(1, self.num_heads, 1, 1)
        sink = sink.expand(bsz, -1, q_len, 1)
        probs = F.softmax(torch.cat([scores, sink], dim=-1), dim=-1)
        probs = probs[..., :-1]

        attn_output = torch.matmul(probs, v.float()).to(q.dtype)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(
            bsz, q_len, self.num_heads * self.v_head_dim)

        # Elementwise gate BEFORE o_proj; compute sigmoid-gate
        # product in fp32 before rounding back to activation dtype.
        gate = torch.sigmoid(self.linear_gate(hidden_states).float())
        attn_output = (attn_output.float() * gate).to(q.dtype)
        return self.o_proj(attn_output)


class HyV4HCPre(nn.Module):
    """iHC pre: reduce the [tokens, hc, d] carrier and emit post gates.

    RMS over the FLATTENED
    carrier scales a single fp32 linear producing 2*hc mixes; pre gates are
    sigmoid(mix*scale0+base[:hc])+eps, post gates are
    magnitude*sigmoid(mix*scale1+base[hc:])+eps; the reduction is the
    pre-gated channel sum. Checkpoint keys per carrier: hc_fn (the linear
    weight, stored WITHOUT a .weight suffix), hc_scale [2], hc_base [2*hc].
    """

    def __init__(self, config: HyV4FlashConfig):
        super().__init__()
        hc, d = config.hc_mult, config.hidden_size
        self.hc_mult = hc
        self.magnitude = float(config.hc_magnitude)
        self.hc_eps = float(config.hc_eps)
        self.layernorm_epsilon = float(config.rms_norm_eps)
        self.hc_fn = nn.Linear(hc * d, 2 * hc, bias=False, dtype=torch.float32)
        self.hc_scale = nn.Parameter(torch.full((2,), 0.01, dtype=torch.float32))
        self.hc_base = nn.Parameter(torch.zeros(2 * hc, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
            from .triton_ihc import (
                triton_ihc_pre,
            )

            return triton_ihc_pre(
                x,
                self.hc_fn.weight,
                self.hc_scale,
                self.hc_base,
                self.magnitude,
                self.hc_eps,
                self.layernorm_epsilon,
            )
        shape = x.size()  # [tokens, hc, d]
        hc = self.hc_mult
        x_flat = x.flatten(1).float()
        rsqrt = torch.rsqrt(
            x_flat.square().mean(-1, keepdim=True) + self.layernorm_epsilon)
        mixes = self.hc_fn(x_flat) * rsqrt  # [tokens, 2*hc]
        pre = torch.sigmoid(
            mixes[..., :hc] * self.hc_scale[0] + self.hc_base[:hc]) + self.hc_eps
        post = self.magnitude * torch.sigmoid(
            mixes[..., hc:] * self.hc_scale[1] + self.hc_base[hc:]) + self.hc_eps
        y = torch.sum(pre.unsqueeze(-1) * x.reshape(shape).float(), dim=1)
        return y.to(x.dtype), post


def hy4_hc_post(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    *,
    inplace: bool = False,
    num_valid_tokens: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """iHC post: y[n,i,d] = post[n,i] * x[n,d] + residual[n,i,d] (fp32)."""
    if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
        from .triton_ihc import (
            triton_ihc_post,
        )

        return triton_ihc_post(
            x, residual, post, inplace=inplace, num_valid_tokens=num_valid_tokens
        )
    dtype = x.dtype
    y = post.float().unsqueeze(-1) * x.float().unsqueeze(-2) + residual.float()
    out = y.to(dtype)
    if num_valid_tokens is not None:
        if not inplace or residual.dtype != dtype:
            raise ValueError(
                "hy4_hc_post with num_valid_tokens requires inplace=True and "
                "residual.dtype == x.dtype"
            )
        row_idx = torch.arange(x.shape[0], device=x.device)
        valid = (row_idx < num_valid_tokens.to(device=x.device)).view(-1, 1, 1)
        out = torch.where(valid, out, residual)
    if inplace and residual.dtype == dtype:
        residual.copy_(out)
        return residual
    return out


class HyV4HCHead(nn.Module):
    """iHC head: merge the carrier back to one hidden state (pre-style gate).

    Checkpoint keys: hc_head_fn (linear weight), hc_head_scale [1],
    hc_head_base [hc]."""

    def __init__(self, config: HyV4FlashConfig):
        super().__init__()
        hc, d = config.hc_mult, config.hidden_size
        self.hc_mult = hc
        self.hc_eps = float(config.hc_eps)
        self.rms_norm_eps = float(config.rms_norm_eps)
        self.hc_head_fn = nn.Linear(hc * d, hc, bias=False, dtype=torch.float32)
        self.hc_head_scale = nn.Parameter(torch.full((1,), 0.01,
                                                     dtype=torch.float32))
        self.hc_head_base = nn.Parameter(torch.zeros(hc, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape, dtype = x.size(), x.dtype
        x_flat = x.flatten(1).float()
        rsqrt = torch.rsqrt(
            x_flat.square().mean(-1, keepdim=True) + self.rms_norm_eps)
        mixes = self.hc_head_fn(x_flat) * rsqrt
        pre = torch.sigmoid(
            mixes * self.hc_head_scale + self.hc_head_base) + self.hc_eps
        y = torch.sum(pre.unsqueeze(-1) * x.reshape(shape).float(), dim=1)
        return y.to(dtype)


def clamped_swiglu(gate: torch.Tensor, up: torch.Tensor,
                   limit: float) -> torch.Tensor:
    """HY4 routed-expert activation:
    gate is clamped to an UPPER bound only, up is clamped both ways,
    then silu(gate) * up in fp32 before rounding to activation dtype.
    Dense FFN and the shared expert never clamp."""
    dtype = gate.dtype
    gate = torch.clamp(gate.float(), max=limit)
    up = torch.clamp(up.float(), min=-limit, max=limit)
    return (F.silu(gate) * up).to(dtype)


class HyV4MoEGate(nn.Module):
    """Sigmoid router with selection-only correction bias (noaux_tc family).

    Apply the correction bias only for selection. Renormalize the selected
    raw sigmoid scores before multiplying by the routing scale.
    """

    def __init__(self, config: HyV4FlashConfig):
        super().__init__()
        self.num_experts_per_tok = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor
        self.weight = nn.Parameter(
            torch.empty(config.n_routed_experts, config.hidden_size))
        self.e_score_correction_bias = nn.Parameter(
            torch.zeros(config.n_routed_experts))

    def _router_logits_fp32(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x2d = hidden_states.reshape(-1, hidden_states.shape[-1])
        if (
            x2d.is_cuda
            and x2d.dtype == torch.bfloat16
            and self.weight.dtype == torch.bfloat16
        ):
            from .fused_ops import hy4_router_logits

            return hy4_router_logits(x2d, self.weight)
        return F.linear(x2d.float(), self.weight.float())

    def forward(self, hidden_states: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self._router_logits_fp32(hidden_states)
        if logits.is_cuda:
            from .fused_ops import fused_hy4_router_topk

            return fused_hy4_router_topk(
                logits,
                self.e_score_correction_bias,
                top_k=self.num_experts_per_tok,
                norm_topk_prob=self.norm_topk_prob,
                routed_scaling_factor=self.routed_scaling_factor,
            )
        scores = torch.sigmoid(logits)
        biased = scores + self.e_score_correction_bias.float().unsqueeze(0)
        _, topk_indices = torch.topk(
            biased, k=self.num_experts_per_tok, dim=-1)
        topk_weights = scores.gather(-1, topk_indices)
        if self.norm_topk_prob:
            topk_weights = topk_weights / (
                topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        return topk_weights * self.routed_scaling_factor, topk_indices


class HyV4MLP(nn.Module):
    """Dense FFN (layer 0 only on Flash; plain SwiGLU, never clamped)."""

    def __init__(self, config: HyV4FlashConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size,
                                   config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size,
                                 config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size,
                                   config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # FP32 multiplication promotes <=32-bit up without allocating an FP32 copy;
        # wider inputs (e.g. FP64) still narrow to FP32 to match up.float().
        gate = self.gate_proj(x).float()
        F.silu(gate, inplace=True)
        up = self.up_proj(x)
        if up.dtype.itemsize > 4:
            up = up.float()
        gate.mul_(up)
        del up
        act = gate.to(x.dtype)
        del gate
        return self.down_proj(act)


def _project_local_lm_head(lm_head, hidden, *, enable_fp32):
    """The released projection arithmetic, shared by logits and greedy heads."""
    flat_hidden = hidden.reshape(-1, hidden.shape[-1])
    weight = lm_head.weight
    if not enable_fp32:
        local_logits = lm_head(flat_hidden)
    elif (
        hidden.is_cuda
        and hidden.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
    ):
        # BF16 Tensor Core GEMM accumulates in FP32 and writes FP32 directly,
        # avoiding materializing a full-vocabulary FP32 copy of lm_head.weight.
        local_logits = torch.mm(flat_hidden, weight.t(), out_dtype=torch.float32)
    else:
        local_logits = torch.mm(flat_hidden.float(), weight.t().float())
    return local_logits


def project_lm_head(
    lm_head: nn.Linear,
    hidden: torch.Tensor,
    *,
    enable_fp32: bool,
    tp_comm=None,
) -> torch.Tensor:
    """Project logits and reassemble a TP-sharded vocabulary, preserving FP32 output."""
    local_logits = _project_local_lm_head(lm_head, hidden, enable_fp32=enable_fp32)
    weight = lm_head.weight
    tp_size = getattr(lm_head, "_tp_size", 1)
    if tp_size == 1:
        return local_logits.reshape(*hidden.shape[:-1], weight.shape[0])
    rows, local_vocab = local_logits.shape
    if rows == 0:
        return local_logits.new_empty((*hidden.shape[:-1], lm_head._tp_vocab_size))
    gathered = local_logits.new_empty((tp_size * rows, local_vocab))
    if tp_comm is not None:
        with tp_comm.change_state(enable=True):
            tp_comm.all_gather(gathered, local_logits)
    else:
        dist.all_gather_into_tensor(gathered, local_logits, group=lm_head._tp_group)
    logits = gathered.view(tp_size, rows, local_vocab).transpose(0, 1).reshape(
        *hidden.shape[:-1], tp_size * local_vocab,
    )
    return logits[..., :lm_head._tp_vocab_size].contiguous()
