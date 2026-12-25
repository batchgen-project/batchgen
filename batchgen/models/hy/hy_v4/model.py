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

import logging
from dataclasses import dataclass
from functools import lru_cache, partial
from typing import Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from batchgen.models.hy.hy_v4.config import HyV4Config
from batchgen.models.hy.hy_v4.rotary import apply_rope_interleaved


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
    """Interleaved text RoPE or three-axis image MRoPE."""

    def __init__(self, dim: int, max_position_embeddings: int,
                 base: float = 10000000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (
            torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_position_embeddings = max_position_embeddings

    def forward(self, positions: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        if positions.ndim == 2 and positions.size(0) == 3:
            from .rotary import mrope_cos_sin
            return mrope_cos_sin(positions, self.inv_freq)
        freqs = torch.outer(positions.to(torch.float32), self.inv_freq)
        return freqs.cos(), freqs.sin()


class HyV4BlockFP8Linear(nn.Module):
    """Reference projection with the released block scales."""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features,
                                               dtype=torch.float8_e4m3fn), requires_grad=False)
        self.weight_scale_inv = nn.Parameter(
            torch.empty((out_features + 127) // 128, (in_features + 127) // 128,
                        dtype=torch.float32), requires_grad=False)

    def forward(self, x):
        if getattr(self, "native", False):
            from .fp8_moe import native_linear

            return native_linear(x.reshape(-1, x.shape[-1]), self).reshape(
                *x.shape[:-1], self.weight.shape[0])
        rows, cols = self.weight.shape
        scales = self.weight_scale_inv.repeat_interleave(128, 0).repeat_interleave(128, 1)
        weight = (self.weight.float() * scales[:rows, :cols]).to(torch.bfloat16)
        return F.linear(x, weight)


class HyV4MLA(nn.Module):
    """MLA + per-head sink + elementwise output gate (eager reference).

    The attention mask defines the visible rows. The phase wrapper supplies
    the indexer selection through that mask.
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
        width = self.num_heads * config.v_head_dim
        if config.quantization == "fp8" and layer_idx > 0:
            self.o_proj = HyV4BlockFP8Linear(width, config.hidden_size)
            self.linear_gate = HyV4BlockFP8Linear(config.hidden_size, width)
        else:
            self.o_proj = nn.Linear(width, config.hidden_size, bias=False)
            self.linear_gate = nn.Linear(config.hidden_size, width, bias=False)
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
        *,
        store_kv=None,
    ) -> Tuple[torch.Tensor, None, None]:
        q_len = hidden_states.size(1)
        if position_ids is None:
            position_ids = torch.arange(q_len, device=hidden_states.device)
        cos, sin = self.rotary_emb(
            position_ids if position_ids.shape == (3, q_len) else position_ids.reshape(-1)
        )
        cos, sin = cos.view(q_len, -1), sin.view(q_len, -1)
        q = self.project_query(hidden_states, cos, sin)
        kv_latent, k_rope = self.project_kv(hidden_states, cos, sin)
        if store_kv is not None:
            store_kv(kv_latent, k_rope)
        return self.attend(hidden_states, q, kv_latent, k_rope, attention_mask), None, None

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

        # Elementwise gate BEFORE o_proj (ledger A3); compute sigmoid-gate
        # product in fp32 before rounding back to activation dtype.
        gate = torch.sigmoid(self.linear_gate(hidden_states).float())
        attn_output = (attn_output.float() * gate).to(q.dtype)
        return self.o_proj(attn_output)


class HyV4HCPre(nn.Module):
    """iHC pre: reduce the [tokens, hc, d] carrier and emit post gates.

    Transcribed from the reference eager path (vllm hy_v4/nvidia/hc.py,
    HYV4HCPreLayer.forward @ origin/main 6d779a4ff): RMS over the FLATTENED
    carrier scales a single fp32 linear producing 2*hc mixes; pre gates are
    sigmoid(mix*scale0+base[:hc])+eps, post gates are
    magnitude*sigmoid(mix*scale1+base[hc:])+eps; the reduction is the
    pre-gated channel sum. Checkpoint keys per carrier: hc_fn (the linear
    weight, stored WITHOUT a .weight suffix), hc_scale [2], hc_base [2*hc].
    """

    def __init__(self, config: HyV4Config):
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
            from batchgen.models.hy.hy_v4.vendor.vllm_0_35.nvidia.triton_ihc import (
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
        from batchgen.models.hy.hy_v4.vendor.vllm_0_35.nvidia.triton_ihc import (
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

    def __init__(self, config: HyV4Config):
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


def hc_prepare_input(hidden_states: torch.Tensor, hc_mult: int,
                     hidden_size: int) -> torch.Tensor:
    """[tokens, d] broadcasts over the channels; [tokens, hc*d] reshapes;
    3D passes through. Anything else is refused (reference semantics)."""
    if hidden_states.dim() == 3:
        return hidden_states
    if hidden_states.dim() != 2:
        raise RuntimeError(
            f"iHC expects a 2D/3D tensor, got {tuple(hidden_states.shape)}")
    tokens, d1 = hidden_states.shape
    if d1 == hidden_size:
        return hidden_states.unsqueeze(1).repeat(1, hc_mult, 1)
    if d1 == hc_mult * hidden_size:
        return hidden_states.reshape(tokens, hc_mult, hidden_size)
    raise RuntimeError(
        f"iHC expects last dim {hidden_size} or {hc_mult * hidden_size}, "
        f"got {d1}")


@lru_cache(maxsize=None)
def _warn_unfused_layer_norm(reason: str) -> None:
    logging.getLogger(__name__).warning("HY4 layer pre-norm uses unfused execution: %s", reason)


def _hy4_pre_norm(x, hc, norm):
    """Compose iHC reduction and RMSNorm with their original rounding boundary."""
    from .fused_ops import fused_ihc_pre_rmsnorm

    if (type(hc) is HyV4HCPre and type(norm) is HyV4RMSNorm
            and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16)
            and x.ndim == 3 and x.shape[1] == hc.hc_mult
            and hc.hc_fn.weight.shape == (2 * x.shape[1], x.shape[1] * x.shape[2])
            and hc.hc_scale.shape == (2,) and hc.hc_base.shape == (2 * x.shape[1],)
            and norm.weight.shape == (x.shape[2],)
            and all(t.dtype == torch.float32 for t in (hc.hc_fn.weight, hc.hc_scale, hc.hc_base))
            and norm.weight.dtype in (torch.float32, x.dtype)
            and all(t.device == x.device for t in (hc.hc_fn.weight, hc.hc_scale, hc.hc_base, norm.weight))):
        return fused_ihc_pre_rmsnorm(
            x, hc.hc_fn.weight, hc.hc_scale, hc.hc_base, norm.weight,
            magnitude=hc.magnitude, hc_eps=hc.hc_eps,
            ihc_norm_eps=hc.layernorm_epsilon, rms_eps=norm.variance_epsilon,
        )
    _warn_unfused_layer_norm("non-CUDA input" if not x.is_cuda else "unsupported iHC/RMSNorm contract")
    reduced, post = hc(x)
    return norm(reduced), post


def hy4_layer_body(
    *,
    hidden_states: torch.Tensor,
    hc_attn_pre: HyV4HCPre,
    hc_mlp_pre: HyV4HCPre,
    input_layernorm: nn.Module,
    post_attention_layernorm: nn.Module,
    attn_fn,
    mlp_fn,
    hc_mult: int,
    hidden_size: int,
) -> torch.Tensor:
    """One HY4 decoder layer under iHC, sharing decode's fused pre-norm.

    The carrier [tokens, hc, d] IS the residual stream: each sub-block
    reduces it (pre), runs norm + sub-block on the reduced 2D state, and
    scatters the output back onto the channels (post). Transcribed from the
    reference _forward_ihc; a plain residual chain is NOT equivalent
    (ledger risk B3).
    """
    x = hc_prepare_input(hidden_states, hc_mult, hidden_size)
    normed, post_gates = _hy4_pre_norm(x, hc_attn_pre, input_layernorm)
    attn_out = attn_fn(normed)
    del normed
    x = hy4_hc_post(attn_out, x, post_gates, inplace=True)
    del attn_out, post_gates

    normed, post_gates = _hy4_pre_norm(x, hc_mlp_pre, post_attention_layernorm)
    mlp_out = mlp_fn(normed)
    del normed
    return hy4_hc_post(mlp_out, x, post_gates, inplace=True)


def clamped_swiglu(gate: torch.Tensor, up: torch.Tensor,
                   limit: float) -> torch.Tensor:
    """HY4 routed-expert activation (ledger A5 / E4-clamp-route):
    gate is clamped to an UPPER bound only, up is clamped both ways,
    then silu(gate) * up in fp32 before rounding to activation dtype.
    Dense FFN and the shared expert never clamp."""
    dtype = gate.dtype
    gate = torch.clamp(gate.float(), max=limit)
    up = torch.clamp(up.float(), min=-limit, max=limit)
    return (F.silu(gate) * up).to(dtype)


class HyV4MoEGate(nn.Module):
    """Sigmoid router with selection-only correction bias (noaux_tc family).

    Same semantics as the pinned reference (ledger addendum 2026-11-30) and
    as BatchGen's GLM-5 gate: fp32 router GEMM, sigmoid scores, the learned
    e_score_correction_bias biases SELECTION only, the returned weights are
    the RAW sigmoid scores at the selected experts, renormalized with the
    +1e-20 guard and scaled by routed_scaling_factor (2.827 on A49B).
    Own class per module-ownership (K15); the math is deliberately identical.
    """

    def __init__(self, config: HyV4Config):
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
            from batchgen.models.hy.hy_v4.fused_ops import hy4_router_logits

            return hy4_router_logits(x2d, self.weight)
        return F.linear(x2d.float(), self.weight.float())

    def route_local_ep(
        self,
        hidden_states: torch.Tensor,
        *,
        expert_start: int,
        num_local_experts: int,
        valid_mask: Optional[torch.Tensor] = None,
        eplb_tables: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fused router + resident-EP local-expert filter + optional padded-row mask."""
        x2d = hidden_states.reshape(-1, hidden_states.shape[-1])
        if (
            x2d.is_cuda
            and x2d.dtype == torch.bfloat16
            and self.weight.dtype == torch.bfloat16
        ):
            from batchgen.models.hy.hy_v4.fused_ops import (
                fused_hy4_router_gemm_topk,
            )

            return fused_hy4_router_gemm_topk(
                x2d,
                self.weight,
                self.e_score_correction_bias,
                top_k=self.num_experts_per_tok,
                norm_topk_prob=self.norm_topk_prob,
                routed_scaling_factor=self.routed_scaling_factor,
                expert_start=expert_start,
                num_local_experts=num_local_experts,
                valid_mask=valid_mask,
                eplb_tables=eplb_tables,
            )
        from batchgen.models.hy.hy_v4.fused_ops import fused_hy4_router_topk

        logits = self._router_logits_fp32(x2d)
        return fused_hy4_router_topk(
            logits,
            self.e_score_correction_bias,
            top_k=self.num_experts_per_tok,
            norm_topk_prob=self.norm_topk_prob,
            routed_scaling_factor=self.routed_scaling_factor,
            expert_start=expert_start,
            num_local_experts=num_local_experts,
            valid_mask=valid_mask,
            eplb_tables=eplb_tables,
        )

    def forward(self, hidden_states: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self._router_logits_fp32(hidden_states)
        if logits.is_cuda:
            from batchgen.models.hy.hy_v4.fused_ops import fused_hy4_router_topk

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


class HyV4MoE(nn.Module):
    """Eager reference MoE: per-expert loop (C3: reference path only).

    Routed experts run clamped SwiGLU (swiglu_limit); the shared expert is a
    plain SwiGLU on the full hidden state and is ADDED to the routed output.
    Serving replaces this with the grouped-GEMM path; the fused checkpoint
    tensors (experts.gate_up_proj / experts.down_proj) are split into the
    per-expert parameters at load time (layout oracle: e7).
    """

    def __init__(self, config: HyV4Config):
        super().__init__()
        self.config = config
        self.gate = HyV4MoEGate(config)
        self.swiglu_limit = float(config.swiglu_limit)
        e, h, m = (config.n_routed_experts, config.hidden_size,
                   config.moe_intermediate_size)
        if config.quantization == "fp8":
            self.experts = nn.ModuleList(nn.ModuleDict({
                "gate_proj": HyV4BlockFP8Linear(h, m),
                "up_proj": HyV4BlockFP8Linear(h, m),
                "down_proj": HyV4BlockFP8Linear(m, h),
            }) for _ in range(e))
        else:
            self.experts_gate_up = nn.Parameter(torch.empty(e, 2 * m, h))
            self.experts_down = nn.Parameter(torch.empty(e, h, m))
        shared_m = m * config.n_shared_experts
        self.shared_gate_proj = nn.Linear(h, shared_m, bias=False)
        self.shared_up_proj = nn.Linear(h, shared_m, bias=False)
        self.shared_down_proj = nn.Linear(shared_m, h, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x = hidden_states.reshape(-1, orig_shape[-1])
        topk_weights, topk_indices = self.gate(x)

        out = torch.zeros_like(x, dtype=torch.float32)
        m = self.config.moe_intermediate_size
        if self.config.quantization == "fp8":
            for expert_idx, expert in enumerate(self.experts):
                rows, slots = torch.where(topk_indices == expert_idx)
                inputs = x[rows]
                gate = expert["gate_proj"](inputs)
                up = expert["up_proj"](inputs)
                act = clamped_swiglu(gate, up, self.swiglu_limit)
                values = expert["down_proj"](act).float()
                out.index_add_(0, rows, values * topk_weights[rows, slots, None])
        else:
            for k in range(topk_indices.shape[-1]):
                idx = topk_indices[:, k]
                w = topk_weights[:, k].unsqueeze(-1)
                gu = torch.einsum("td,tmd->tm", x, self.experts_gate_up[idx])
                gate, up = gu[:, :m], gu[:, m:]
                act = clamped_swiglu(gate, up, self.swiglu_limit)
                expert_out = torch.einsum("tm,thm->th", act,
                                          self.experts_down[idx])
                out += w * expert_out.float()
                del gu, gate, up, act, expert_out


        # FP32 multiplication promotes <=32-bit up without allocating an FP32 copy;
        # wider inputs (e.g. FP64) still narrow to FP32 to match up.float().
        gate = self.shared_gate_proj(x).float()
        F.silu(gate, inplace=True)
        up = self.shared_up_proj(x)
        if up.dtype.itemsize > 4:
            up = up.float()
        gate.mul_(up)
        del up
        shared_act = gate.to(x.dtype)
        del gate
        shared = self.shared_down_proj(shared_act)
        del shared_act
        out = out.to(x.dtype) + shared
        return out.reshape(orig_shape)


class HyV4MLP(nn.Module):
    """Dense FFN (layer 0 only on A49B; plain SwiGLU, never clamped)."""

    def __init__(self, config: HyV4Config):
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


@dataclass
class HyV4IndexerSelection:
    """Most recent full layer's selection within one forward pass."""

    indices: Optional[torch.Tensor] = None
    causal_starts: Optional[torch.Tensor] = None
    causal_lengths: Optional[torch.Tensor] = None
    physical_indices: Optional[torch.Tensor] = None
    valid_lengths: Optional[torch.Tensor] = None
    dense_schedule: Optional[object] = None
    pool_ctx: Optional[object] = None
    rope_positions: Optional[torch.Tensor] = None


class HyV4DecoderLayer(nn.Module):
    """One HY4 decoder layer: iHC carrier body around MLA attn + MLP/MoE."""

    def __init__(self, config: HyV4Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.input_layernorm = HyV4RMSNorm(config.hidden_size,
                                           eps=config.rms_norm_eps)
        self.post_attention_layernorm = HyV4RMSNorm(config.hidden_size,
                                                    eps=config.rms_norm_eps)
        self.self_attn = HyV4MLA(config, layer_idx)
        self.hc_attn_layer = HyV4HCPre(config)
        self.hc_mlp_layer = HyV4HCPre(config)
        if layer_idx < config.first_k_dense_replace:
            self.mlp = HyV4MLP(config)
        else:
            self.mlp = HyV4MoE(config)

    def forward(self, hidden_states: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                position_ids: Optional[torch.Tensor] = None, *,
                past_key_value=None, output_attentions=False, use_cache=False,
                indexer_selection: Optional[HyV4IndexerSelection] = None) -> torch.Tensor:
        # Packed prefill calls decoder layers directly, before the LM entry point.
        require_eager_layout = getattr(self.self_attn, "require_eager_layout", None)
        if require_eager_layout is not None:
            require_eager_layout()
        if past_key_value is not None or output_attentions or use_cache:
            raise NotImplementedError(
                "HyV4 decoder layer does not support past_key_value, output_attentions or use_cache=True"
            )
        if not self.config.enable_ihc:
            raise NotImplementedError(
                "hy_v4 without iHC is not a released configuration; the "
                "single-residual path is refused by name (K9: no second "
                "coexisting path for the same operation).")

        def attn_fn(h2d: torch.Tensor) -> torch.Tensor:
            # The iHC carrier is flat across tokens. Decode has one token per
            # row, while the reference and prefill have one sequence per call.
            token_axis = 1 if getattr(self.self_attn, "uses_paged_decode", False) else 0
            attn_input = h2d.unsqueeze(token_axis)
            attention_kwargs = {}
            positions = position_ids
            if require_eager_layout is not None and indexer_selection is not None:
                attention_kwargs["indexer_selection"] = indexer_selection
            elif indexer_selection is not None and indexer_selection.rope_positions is not None:
                positions = indexer_selection.rope_positions
            result = self.self_attn(
                attn_input, attention_mask=attention_mask, position_ids=positions,
                **attention_kwargs,
            )
            if not issubclass(type(result), tuple):
                raise TypeError(
                    "HyV4 self_attn must return a tuple "
                    f"(attn_output, attn_weights, present), got {type(result).__name__}"
                )
            if len(result) != 3:
                raise ValueError(
                    f"HyV4 self_attn must return 3 items, got {len(result)}"
                )
            attn_output, attn_weights, present = result
            if not torch.is_tensor(attn_output):
                raise TypeError("HyV4 self_attn attn_output must be a tensor")
            if attn_output.shape != attn_input.shape:
                raise ValueError(
                    f"HyV4 self_attn attn_output shape must be {tuple(attn_input.shape)}, "
                    f"got {tuple(attn_output.shape)}"
                )
            return attn_output.squeeze(token_axis)

        return hy4_layer_body(
            hidden_states=hidden_states,
            hc_attn_pre=self.hc_attn_layer,
            hc_mlp_pre=self.hc_mlp_layer,
            input_layernorm=self.input_layernorm,
            post_attention_layernorm=self.post_attention_layernorm,
            attn_fn=attn_fn,
            mlp_fn=self.mlp,
            hc_mult=self.config.hc_mult,
            hidden_size=self.config.hidden_size,
        )


def validate_capture_layers(indices: tuple[int, ...], num_layers: int) -> None:
    """Validate Python metadata before embedding, KV writes, or graph capture."""
    if not isinstance(indices, tuple):
        raise TypeError("capture_layer_indices must be a tuple of layer indices")
    if any(type(i) is not int or not 0 <= i < num_layers for i in indices):
        raise ValueError(f"capture_layer_indices must contain integers in [0, {num_layers})")
    if len(set(indices)) != len(indices):
        raise ValueError("capture_layer_indices must not contain duplicates")


class HyV4Model(nn.Module):
    """Eager HY4 text backbone: embed -> iHC layers -> hc_head -> norm."""

    def __init__(self, config: HyV4Config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size,
                                         config.hidden_size)
        self.layers = nn.ModuleList(
            HyV4DecoderLayer(config, i)
            for i in range(config.num_hidden_layers))
        self.hc_head = HyV4HCHead(config)
        self.norm = HyV4RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        rotary = HyV4RotaryEmbedding(config.qk_rope_head_dim,
                                     config.max_position_embeddings,
                                     base=config.rope_theta)
        for layer in self.layers:
            layer.self_attn.rotary_emb = rotary

    def forward(self, input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                position_ids: Optional[torch.Tensor] = None, *,
                capture_layer_indices: tuple[int, ...] = (),
                capture_collapse_ihc: bool = True,
                rope_positions=None, inputs_embeds=None):
        """Return final hidden, or ``(final_hidden, {layer: post_layer_tap})``.

        Taps precede the final norm. Raw carriers are cloned because subsequent
        layers update the iHC residual in place. Empty capture keeps the tensor API.
        """
        validate_capture_layers(capture_layer_indices, len(self.layers))
        captures = {} if capture_layer_indices else None
        hidden_states = (self.embed_tokens(input_ids.reshape(-1))
                         if inputs_embeds is None else inputs_embeds)
        from batchgen.models.attention_plans import prepare_mla_prefill, prepare_mla_decode
        prepare_mla_prefill(self, device=hidden_states.device, dtype=hidden_states.dtype)
        prepare_mla_decode(self, device=hidden_states.device, dtype=hidden_states.dtype)

        indexer_selection = HyV4IndexerSelection(rope_positions=rope_positions)
        for layer_idx, layer in enumerate(self.layers):
            hidden_states = layer(hidden_states,
                                  attention_mask=attention_mask,
                                  position_ids=position_ids,
                                  indexer_selection=indexer_selection)
            if layer_idx in capture_layer_indices:
                captures[layer_idx] = (
                    self.hc_head(hidden_states) if capture_collapse_ihc
                    else hidden_states.clone()
                )
        hidden_states = self.hc_head(hidden_states)
        hidden_states = self.norm(hidden_states)
        if captures is not None:
            return hidden_states, captures
        return hidden_states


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


def project_lm_head_greedy(lm_head, hidden, *, enable_fp32: bool, tp_comm=None):
    """Exact global argmax with only a value and int64 token ID per row/rank.

    Each shard excludes vocabulary padding before argmax. Global value ties
    (including infinities) choose the lowest token ID; NaNs follow torch.argmax
    by winning over numbers and choosing the first NaN in vocabulary order.
    """
    logits = _project_local_lm_head(lm_head, hidden, enable_fp32=enable_fp32)
    if logits.dtype != torch.float32:
        raise ValueError("HY4 greedy lm_head must provide FP32 output")
    tp_size = getattr(lm_head, "_tp_size", 1)
    if tp_size == 1:
        return logits.argmax(-1).reshape(hidden.shape[:-1])
    rows, local_vocab = logits.shape
    vocab_size = lm_head._tp_vocab_size
    rank = lm_head._tp_rank
    if not 0 <= rank < tp_size or not 0 < vocab_size <= tp_size * local_vocab:
        raise ValueError("invalid TP vocabulary geometry")
    if rows == 0:
        return torch.empty(hidden.shape[:-1], dtype=torch.int64, device=hidden.device)
    offset = rank * local_vocab
    valid = max(0, min(local_vocab, vocab_size - offset))
    if valid:
        values, indices = logits[:, :valid].max(-1)
        indices = indices + offset
    else:
        values = logits.new_full((rows,), -torch.inf)
        indices = torch.full((rows,), vocab_size, dtype=torch.int64, device=logits.device)
    all_values = values.new_empty(tp_size * rows)
    all_indices = indices.new_empty(tp_size * rows)
    if tp_comm is not None:
        with tp_comm.change_state(enable=True):
            tp_comm.all_gather(all_values, values)
            tp_comm.all_gather(all_indices, indices)
    else:
        dist.all_gather_into_tensor(all_values, values, group=lm_head._tp_group)
        dist.all_gather_into_tensor(all_indices, indices, group=lm_head._tp_group)
    all_values = all_values.view(tp_size, rows)
    all_indices = all_indices.view(tp_size, rows)
    best = all_values.max(0).values
    winners = (all_values == best) | (all_values.isnan() & best.isnan())
    return all_indices.masked_fill(~winners, vocab_size).min(0).values.reshape(hidden.shape[:-1])


class HyV4ForCausalLM(nn.Module):
    """Eager reference LM: fp32-OUTPUT head GEMM (accumulator dtype is an
    open parity question — ledger E4-vLLM-head; do not claim more here)."""

    def __init__(self, config: HyV4Config, *, dfly_state_dict=None):
        super().__init__()
        self.config = config
        self.model = HyV4Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size,
                                 bias=False)
        self.dfly_state_dict = None
        if dfly_state_dict is not None:
            self.bind_dfly_state_dict(dfly_state_dict)

    def bind_dfly_state_dict(self, state_dict) -> None:
        """Borrow a complete checkpoint-named DFly bundle without copying tensors."""
        from .weight_map import expected_tensor_names

        expected = {name for name in expected_tensor_names(self.config)
                    if name.startswith("model.dfly_layers.")}
        if not expected or set(state_dict) != expected:
            raise ValueError("HY4 DFly state dict must contain every configured DFly tensor, and no extras")
        for name, tensor in state_dict.items():
            if not torch.is_tensor(tensor) or tensor.dtype not in (torch.bfloat16, torch.float32):
                raise ValueError(f"HY4 DFly tensor {name!r} must retain BF16 or FP32 checkpoint precision")
        self.dfly_state_dict = dict(state_dict)

    def get_spec_target_interface(self):
        """Model-owned callables and optional checkpoint-named DFly weights.

        The caller supplies verify KV/indexer callbacks; this interface never
        imports scheduling, cache ownership, or speculative algorithm modules.
        """
        return dict(
            embed_tokens=self.model.embed_tokens,
            lm_head=partial(project_lm_head, self.lm_head,
                            enable_fp32=self.config.enable_lm_head_fp32),
            greedy_lm_head=partial(project_lm_head_greedy, self.lm_head,
                                   enable_fp32=self.config.enable_lm_head_fp32),
            dfly_config=self.config.dfly_config,
            dfly_state_dict=self.dfly_state_dict,
            has_linear_attention_state=False,
            verify_forward=self.verify_forward,
        )

    def verify_forward(
        self, input_ids: torch.Tensor, *, prefix_lengths: torch.Tensor,
        attention_contexts=None, capture_layer_indices: tuple[int, ...] = (),
        capture_collapse_ihc: bool = True, valid_token_widths=None,
        verify_context=None,
    ):
        """Verify ``[B, K+1]`` tokens in sequence-major order, returning flat rows.

        ``prefix_lengths [B]`` excludes all proposed tokens. Each context owns
        one layer's paged KV and explicit write/DSA callbacks (see
        ``HyV4VerifyAttentionContext``). Writes are speculative; acceptance and
        host append remain the caller's responsibility. Return logits, final
        hidden, and post-layer captures without reading device scalars.

        Attention weights must already be bound for this phase. The context
        callbacks own the repeated page rows and validate allocated capacity;
        prefix lengths must be nonnegative and leave room for K+1 tokens.
        """
        from .serving_attn import (
            HyV4ServingIndexerState, verify_row_metadata, verify_sparse_mla,
        )

        validate_capture_layers(capture_layer_indices, len(self.model.layers))
        if input_ids.ndim != 2 or input_ids.shape[1] < 1:
            raise ValueError("HY4 verify requires input_ids [B, K+1] with K >= 0")
        if not self.config.enable_ihc:
            raise NotImplementedError("HY4 verify requires the released iHC configuration")
        batch, width = input_ids.shape
        if prefix_lengths.shape != (batch,) or prefix_lengths.device != input_ids.device:
            raise ValueError("HY4 verify prefix_lengths must be [B] on the input device")
        if verify_context is not None:
            graph = getattr(self, "_decode_step_graph", None)
            try:
                if graph is None:
                    raise RuntimeError("HY4 serving verify has no attached decode graph")
                return graph.verify_multi_token(
                    input_ids, prefix_lengths=prefix_lengths, valid_token_widths=valid_token_widths,
                    context=verify_context, capture_layer_indices=capture_layer_indices,
                    capture_collapse_ihc=capture_collapse_ihc,
                )
            except (ValueError, RuntimeError) as exc:
                logging.getLogger(__name__).warning("HY4 verify CUDA graph unavailable: %s", exc)
                raise
        if input_ids.is_cuda:
            logging.getLogger(__name__).warning(
                "HY4 verify uses explicit eager attention contexts: no serving graph context supplied"
            )
        positions, lengths, _ = verify_row_metadata(prefix_lengths, width, valid_token_widths)
        if attention_contexts is None:
            raise ValueError("HY4 eager verify requires attention contexts")
        if len(attention_contexts) != len(self.model.layers):
            raise ValueError("HY4 verify requires one attention context per target layer")
        for i, context in enumerate(attention_contexts):
            context.validate(batch * width, self.config, input_ids.device,
                             full=self.config.indexer_types[i] == "full")

        rotary = self.model.layers[0].self_attn
        rotary = getattr(rotary, "module", rotary).rotary_emb
        cos, sin = rotary(positions)
        x = self.model.embed_tokens(input_ids.reshape(-1))
        selection = HyV4ServingIndexerState()
        captures = {}
        for i, layer in enumerate(self.model.layers):
            attn = getattr(layer.self_attn, "module", layer.self_attn)

            def attn_fn(
                normed,
                _attn=attn,
                _ctx=attention_contexts[i],
                _full=self.config.indexer_types[i] == "full",
            ):
                return verify_sparse_mla(
                    _attn, normed, cos, sin, causal_lengths=lengths,
                    context=_ctx, indexer_state=selection,
                    full=_full,
                )

            x = hy4_layer_body(
                hidden_states=x, hc_attn_pre=layer.hc_attn_layer,
                hc_mlp_pre=layer.hc_mlp_layer, input_layernorm=layer.input_layernorm,
                post_attention_layernorm=layer.post_attention_layernorm,
                attn_fn=attn_fn, mlp_fn=layer.mlp, hc_mult=self.config.hc_mult,
                hidden_size=self.config.hidden_size,
            )
            if i in capture_layer_indices:
                captures[i] = self.model.hc_head(x) if capture_collapse_ihc else x.clone()
        hidden = self.model.norm(self.model.hc_head(x))
        return dict(
            logits=project_lm_head(self.lm_head, hidden,
                                   enable_fp32=self.config.enable_lm_head_fp32),
            hidden_states=hidden, captured_hidden_states=captures,
        )

    def forward(self, input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                position_ids: Optional[torch.Tensor] = None, *,
                rope_positions=None, inputs_embeds=None) -> torch.Tensor:
        hidden = self.model(input_ids, attention_mask=attention_mask,
                            position_ids=position_ids, rope_positions=rope_positions,
                            inputs_embeds=inputs_embeds)
        return project_lm_head(
            self.lm_head, hidden, enable_fp32=bool(self.config.enable_lm_head_fp32)
        )


class HyV4IndexerProjections(nn.Module):
    """DSA indexer input preparation (full layers only; eager reference).

    Pinned facts (ledger E3-input / A2 / B1): Q comes from the NORMALIZED
    query latent through wq_b; K comes from the hidden state through wk,
    then LayerNorm WITH BIAS (k_norm.bias exists on HY4 — GLM-5's is
    bias-free) and RoPE applied to the TAIL dims of the index head vector
    (GLM-5 rotates the FRONT dims — reusing that layout silently selects
    wrong tokens, risk B1). weights_proj produces per-head scale weights;
    the reference folds q_scale × head_dim^-0.5 × n_head^-0.5 into them.

    Provisional BF16 eager adaptation of the vLLM 0.34.0 HY4 indexer.
    There is no quantization scale when scoring unquantized Q and K.
    """

    def __init__(self, config: HyV4Config):
        super().__init__()
        self.index_n_heads = config.index_n_heads
        self.index_head_dim = config.index_head_dim
        self.rope_dim = config.qk_rope_head_dim
        self.wq_b = nn.Linear(config.q_lora_rank,
                              config.index_n_heads * config.index_head_dim,
                              bias=False)
        self.wk = nn.Linear(config.hidden_size, config.index_head_dim,
                            bias=False)
        self.k_norm = nn.LayerNorm(config.index_head_dim, eps=1e-6, dtype=torch.float32)
        self.weights_proj = nn.Linear(config.hidden_size,
                                      config.index_n_heads, bias=False)

    def forward(self, q_latent_normed: torch.Tensor,
                hidden_states: torch.Tensor,
                cos: torch.Tensor, sin: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (q_index [t, h, d], k_index [t, d], head_weights [t, h]);
        RoPE rotates ONLY the tail rope_dim dims of q and k."""
        tokens = hidden_states.shape[0]
        q = self.wq_b(q_latent_normed).view(
            tokens, self.index_n_heads, self.index_head_dim)
        k = self.wk(hidden_states)
        # The reference LayerNorm widens its input and affine arithmetic, then
        # rounds the normalized key to the activation dtype before RoPE.
        k = F.layer_norm(
            k.float(), self.k_norm.normalized_shape,
            self.k_norm.weight.float(), self.k_norm.bias.float(), self.k_norm.eps,
        ).to(k.dtype)

        d = self.index_head_dim
        r = self.rope_dim
        q_tail = apply_rope_interleaved(
            q[..., d - r:], cos.unsqueeze(1), sin.unsqueeze(1))
        q = torch.cat([q[..., :d - r], q_tail], dim=-1)
        k_tail = apply_rope_interleaved(
            k[:, d - r:].unsqueeze(0), cos, sin).squeeze(0)
        k = torch.cat([k[:, :d - r], k_tail], dim=-1)

        scale = (self.index_head_dim ** -0.5) * (self.index_n_heads ** -0.5)
        # vLLM promotes the projection at the FP32 query-scale multiplication.
        head_weights = self.weights_proj(hidden_states).float() * scale
        return q, k, head_weights


def indexer_scores(
    q: torch.Tensor, k: torch.Tensor, head_weights: torch.Tensor, *,
    valid_keys: torch.Tensor, topk: int,
) -> torch.Tensor:
    """Select context-relative int32 rows, padding the result with -1.

    Weighted per-head ReLU follows vLLM 0.34.0's FP32 logit reference.
    Stable descending score order with smaller indices first on ties is the
    eager convention. The vLLM selectors do not promise a tie order.
    """
    if (q.ndim != 3 or k.ndim != 2 or q.size(-1) != k.size(-1)
            or head_weights.shape != q.shape[:2]):
        raise ValueError("HyV4 indexer requires Q [queries, heads, dim], K [keys, dim] "
                         "and head_weights [queries, heads]")
    if any(tensor.dtype not in (torch.bfloat16, torch.float32)
           for tensor in (q, k, head_weights)):
        raise ValueError("HyV4 indexer requires BF16 or FP32 scoring inputs")
    if valid_keys.dtype != torch.bool or valid_keys.shape != (q.size(0), k.size(0)):
        raise ValueError("HyV4 indexer requires a bool valid_keys mask [queries, keys]")
    if topk <= 0:
        raise ValueError("HyV4 indexer requires topk > 0")

    dots = torch.einsum("qhd,kd->qhk", q.float(), k.float())
    scores = (dots.relu_() * head_weights.float().unsqueeze(-1)).sum(dim=1)
    scores.masked_fill_(~valid_keys, -torch.inf)
    indices = scores.argsort(dim=-1, descending=True, stable=True)[:, :topk]
    indices = indices.masked_fill(~valid_keys.gather(1, indices), -1).to(torch.int32)
    return F.pad(indices, (0, topk - indices.size(1)), value=-1)
