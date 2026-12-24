"""Pure tensor building blocks and lifecycle shared by speculative providers."""

from __future__ import annotations

from dataclasses import fields
import math
from pathlib import Path
from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from batchgen.contracts.spec_algorithm import SpecDraftPlan
from batchgen.ops.sampling import compute_filtered_sampling_probs
from batchgen.speculative.accept import (
    assert_valid_logits,
    greedy_chain_accept,
    stochastic_chain_accept,
)
from batchgen.speculative.algorithms.draft_kv import DraftKVCacheStore
from batchgen.runtime.utils import preserve_module_shapes as preserve_module_shapes

MODULE_CONTRACT = {
    "purpose": "Supply tensor reference layers, strict loading and private sequence lifecycle.",
    "state_lifetime": "round",
    "owned_mutable_state": (
        "AlgorithmBase.head",
        "AlgorithmBase.cache",
        "AlgorithmBase._rows",
        "AlgorithmBase._pending",
        "AlgorithmBase._proposals",
        "AlgorithmBase._loaded",
        "AutoregressiveAlgorithm._bases",
    ),
    "allowed_collaborators": (
        "batchgen.contracts.spec_algorithm",
        "batchgen.ops.sampling",
        "batchgen.speculative.accept",
        "batchgen.speculative.algorithms.draft_kv",
        "batchgen.runtime.utils",
    ),
}


_MLA_ATTENTION_WORKSPACE_BYTES = 16 * 1024 * 1024
_MLA_SCORE_ELEMENTS = 4 * 1024 * 1024


def absorbed_mla(q_nope, q_rope, latent, rope, weight, mask, *, scale, sink=None):
    """Attend in latent space; expand only output tokens, never cached KV.

    Queries are [B,W,H,D], compressed keys are [B,K,D], and weight is
    [H,nope+value,latent]. Bound each FP32 score/probability tensor to 128 MiB,
    including the optional zero-valued sink. Tile heads/queries as well as
    batches so a single long-context sequence need not fit all heads at once.
    On CUDA BF16/FP16 inputs, run QK^T and PV matmuls on native TensorCores
    while keeping score scaling, masking, sink, and softmax in FP32.
    """
    batch, width, heads, nope_dim = q_nope.shape
    value_dim = weight.shape[1] - nope_dim
    if batch == 0 or width == 0:
        return q_nope.new_empty((batch, width, heads * value_dim))
    key_width = latent.shape[1] + (1 if sink is not None else 0)
    if key_width > _MLA_SCORE_ELEMENTS:
        raise ValueError("MLA attention key row exceeds the FP32 score budget")
    lanes = _MLA_SCORE_ELEMENTS // max(1, key_width)
    batch_tile = max(1, lanes // (heads * width))
    head_tile = min(heads, max(1, lanes // min(width, lanes)))
    query_tile = min(width, max(1, lanes // head_tile))
    w_uk, w_uv = weight.split((nope_dim, value_dim), dim=1)
    use_lowp = q_nope.is_cuda and q_nope.dtype in (torch.bfloat16, torch.float16)
    batches = []
    for first in range(0, batch, batch_tile):
        last = min(batch, first + batch_tile)
        if use_lowp:
            latent_k = latent[first:last].unsqueeze(1)
            rope_k = rope[first:last].unsqueeze(1)
        else:
            latent_fp32 = latent[first:last].float().unsqueeze(1)
            rope_fp32 = rope[first:last].float().unsqueeze(1)
        head_outputs = []
        for h in range(0, heads, head_tile):
            end_h = min(heads, h + head_tile)
            query_outputs = []
            for start in range(0, width, query_tile):
                stop = min(width, start + query_tile)
                query = q_nope[first:last, start:stop, h:end_h].transpose(1, 2)
                absorbed = torch.matmul(query, w_uk[h:end_h].unsqueeze(0))
                if use_lowp:
                    scores = (
                        torch.matmul(absorbed, latent_k.transpose(-1, -2))
                        + torch.matmul(
                            q_rope[first:last, start:stop, h:end_h].transpose(1, 2),
                            rope_k.transpose(-1, -2),
                        )
                    ).float() * scale
                else:
                    scores = torch.matmul(absorbed.float(), latent_fp32.transpose(-1, -2))
                    scores = scores + torch.matmul(
                        q_rope[first:last, start:stop, h:end_h].float().transpose(1, 2),
                        rope_fp32.transpose(-1, -2),
                    )
                    scores = scores * scale
                visible = mask[first:last, None, start:stop]
                scores.masked_fill_(~visible, -torch.inf)
                if sink is not None:
                    scores = torch.cat((scores, sink[h:end_h].float()[None, :, None, None].expand(
                        last - first, -1, stop - start, 1)), dim=-1)
                    probs = torch.softmax(scores, dim=-1)[..., :-1]
                else:
                    # SDPA returns zero for a fully masked query. Avoid NaNs
                    # in softmax itself, including when autograd is enabled.
                    any_visible = visible.any(dim=-1, keepdim=True)
                    scores = torch.where(any_visible, scores, 0.0)
                    probs = torch.where(any_visible, torch.softmax(scores, dim=-1), 0.0)
                if use_lowp:
                    context = torch.matmul(probs.to(latent_k.dtype), latent_k)
                    output = torch.matmul(context, w_uv[h:end_h].transpose(-1, -2).unsqueeze(0))
                    query_outputs.append(output.transpose(1, 2))
                else:
                    # Keep the reduction and value projection in FP32, rounding
                    # once at the same output boundary as the expanded SDPA path.
                    context = torch.matmul(probs, latent_fp32)
                    output = torch.matmul(context, w_uv[h:end_h].float().transpose(-1, -2).unsqueeze(0))
                    query_outputs.append(output.transpose(1, 2).to(q_nope.dtype))
            head_outputs.append(torch.cat(query_outputs, dim=1))
        batches.append(torch.cat(head_outputs, dim=2).flatten(-2))
    return torch.cat(batches, dim=0)


def validate_dimensions(cfg):
    for name in (
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
    ):
        value = getattr(cfg, name)
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if cfg.num_attention_heads % cfg.num_key_value_heads:
        raise ValueError("query heads must be divisible by KV heads")
    if cfg.head_dim % 2:
        raise ValueError("RoPE head_dim must be even")
    if not cfg.rms_norm_eps > 0:
        raise ValueError("rms_norm_eps must be positive")
    layers = cfg.hidden_state_layers
    if (
        not isinstance(layers, tuple)
        or not layers
        or any(type(i) is not int or i < 0 for i in layers)
        or len(set(layers)) != len(layers)
    ):
        raise ValueError(
            "hidden_state_layers must be unique nonnegative layer ids"
        )


class RMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        normalized = x.float() * torch.rsqrt(
            x.float().square().mean(-1, keepdim=True) + self.eps
        )
        # Llama/Qwen normalize in FP32, then round before the learned scale.
        return self.weight * normalized.to(x.dtype)


class Rotary(nn.Module):
    def __init__(
        self,
        dim,
        theta=10000.0,
        factor=1.0,
        *,
        interleaved=False,
        rope_type="linear",
        original_context=8192,
        low_freq_factor=1.0,
        high_freq_factor=4.0,
        beta_fast=32.0,
        beta_slow=1.0,
        truncate=True,
        attention_factor=None,
        mscale=None,
        mscale_all_dim=0.0,
    ):
        super().__init__()
        if theta <= 0 or factor <= 0 or dim % 2:
            raise ValueError("invalid rotary configuration")
        if rope_type not in ("linear", "llama3", "yarn", "default"):
            raise ValueError("unsupported rotary scaling type")
        if original_context <= 0 or not 0 < low_freq_factor < high_freq_factor:
            raise ValueError("invalid frequency scaling configuration")
        self.dim, self.theta = dim, theta
        self.rope_type = rope_type
        self.original_context = original_context
        self.low_freq_factor = low_freq_factor
        self.high_freq_factor = high_freq_factor
        self.factor = factor
        self.interleaved = interleaved
        self.attention_factor = 1.0
        if rope_type == "yarn":
            if theta == 1 or beta_fast <= 0 or beta_slow <= 0 or type(truncate) is not bool:
                raise ValueError("invalid YARN correction configuration")
            low = dim * math.log(original_context / (beta_fast * 2 * math.pi)) / (2 * math.log(theta))
            high = dim * math.log(original_context / (beta_slow * 2 * math.pi)) / (2 * math.log(theta))
            if truncate:
                low, high = math.floor(low), math.ceil(high)
            self.yarn_low, self.yarn_high = max(low, 0), min(high, dim - 1)
            self.attention_factor = (attention_factor if attention_factor is not None else
                                     0.1 * math.log(factor) + 1.0 if factor > 1 else 1.0)
            if mscale is not None:
                if attention_factor is not None:
                    raise ValueError("DeepSeek mscale and attention_factor are mutually exclusive")
                self.attention_factor = yarn_mscale(factor, mscale) / yarn_mscale(factor, mscale_all_dim)
            if self.attention_factor <= 0:
                raise ValueError("YARN attention_factor must be positive")
        # Not a buffer: Module.to(dtype) must never round these FP32 values.
        self._frequency_cache = {}

    def _inv_freq(self, device):
        key = (device, self.dim, self.theta, self.factor, self.rope_type,
               self.original_context, self.low_freq_factor, self.high_freq_factor,
               getattr(self, "yarn_low", None), getattr(self, "yarn_high", None))
        if key in self._frequency_cache:
            return self._frequency_cache[key]
        # Construct in FP32: Module.to(bfloat16) must not round RoPE frequencies.
        # Use the released reciprocal construction. Negative powers differ by
        # an FP32 ULP, which becomes a visible phase error at long positions.
        pos_freqs = self.theta ** (
            torch.arange(0, self.dim, 2, dtype=torch.float32, device=device) / self.dim
        )
        frequency = 1.0 / pos_freqs
        if self.rope_type == "linear":
            frequency = frequency / self.factor
        elif self.rope_type == "yarn":
            # Match HF's reciprocal construction and unrounded correction range.
            low, high = self.yarn_low, self.yarn_high
            if low == high:
                high += 0.001
            ramp = ((torch.arange(self.dim // 2, dtype=torch.float32, device=device)
                     - low) / (high - low)).clamp(0, 1)
            extrapolation = 1 - ramp
            frequency = (1 / (self.factor * pos_freqs) * (1 - extrapolation)
                         + 1 / pos_freqs * extrapolation)
        elif self.rope_type == "llama3":
            wavelength = 2 * torch.pi / frequency
            smooth = (
                self.original_context / wavelength - self.low_freq_factor
            ) / (self.high_freq_factor - self.low_freq_factor)
            mixed = (1 - smooth) * frequency / self.factor + smooth * frequency
            frequency = torch.where(
                wavelength > self.original_context / self.low_freq_factor,
                frequency / self.factor,
                torch.where(
                    wavelength < self.original_context / self.high_freq_factor,
                    frequency,
                    mixed,
                ),
            )
        self._frequency_cache[key] = frequency
        return frequency

    def _apply(self, fn, recurse=True):
        # Drop old-device allocations on module moves; reconstruct in FP32.
        self._frequency_cache.clear()
        return super()._apply(fn, recurse=recurse)

    def forward(self, x, positions):
        angles = positions.float()[..., None, None] * self._inv_freq(x.device)
        cos, sin = angles.cos() * self.attention_factor, angles.sin() * self.attention_factor
        a, b = (
            (x[..., ::2], x[..., 1::2])
            if self.interleaved
            else x.chunk(2, dim=-1)
        )
        left, right = (
            a.float() * cos - b.float() * sin,
            b.float() * cos + a.float() * sin,
        )
        if self.interleaved:
            return torch.stack((left, right), dim=-1).flatten(-2).to(x.dtype)
        return torch.cat((left, right), dim=-1).to(x.dtype)


def yarn_mscale(factor, multiplier):
    if not math.isfinite(multiplier) or multiplier < 0:
        raise ValueError("YaRN mscale must be finite and nonnegative")
    return 1.0 if factor <= 1 else 1.0 + 0.1 * multiplier * math.log(factor)


class DraftMLAAttention(nn.Module):
    """MLA with replicated compressed KV and explicitly sharded attention heads."""

    def __init__(self, cfg, *, layout, reduce=None):
        super().__init__()
        if cfg.num_attention_heads % layout.tp_size:
            raise ValueError("draft attention heads must divide the TP layout")
        if layout.tp_size > 1 and not callable(reduce):
            raise ValueError("sharded draft attention requires a sum reduction")
        self.layout, self.reduce = layout, reduce
        self.num_heads = cfg.num_attention_heads // layout.tp_size
        self.nope_dim, self.rope_dim = cfg.qk_nope_head_dim, cfg.qk_rope_head_dim
        self.kv_rank, self.v_dim = cfg.kv_lora_rank, cfg.v_head_dim
        self.window = cfg.attention_window
        self.q_a_proj = nn.Linear(cfg.hidden_size, cfg.q_lora_rank, bias=False)
        self.q_a_layernorm = RMSNorm(cfg.q_lora_rank, cfg.rms_norm_eps)
        self.q_b_proj = nn.Linear(cfg.q_lora_rank, self.num_heads * (self.nope_dim + self.rope_dim), bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(cfg.hidden_size, self.kv_rank + self.rope_dim, bias=False)
        self.kv_a_layernorm = RMSNorm(self.kv_rank, cfg.rms_norm_eps)
        self.kv_b_proj = nn.Linear(self.kv_rank, self.num_heads * (self.nope_dim + self.v_dim), bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.v_dim, cfg.hidden_size, bias=False)
        self.rotary = Rotary(
            self.rope_dim, cfg.rope_theta, cfg.rope_scaling_factor,
            interleaved=cfg.rope_interleave, rope_type=cfg.rope_type,
            original_context=cfg.rope_original_context,
            beta_fast=cfg.rope_beta_fast, beta_slow=cfg.rope_beta_slow,
            mscale=cfg.rope_mscale, mscale_all_dim=cfg.rope_mscale_all_dim,
        )
        self.softmax_scale = ((self.nope_dim + self.rope_dim) ** -0.5
                              * yarn_mscale(cfg.rope_scaling_factor, cfg.rope_mscale_all_dim) ** 2)

    def project_kv(self, hidden, positions):
        latent, key = self.kv_a_proj_with_mqa(hidden).split((self.kv_rank, self.rope_dim), -1)
        return self.kv_a_layernorm(latent), self.rotary(key.unsqueeze(2), positions).squeeze(2)

    def forward(self, hidden, positions, *, context):
        if len(context) != hidden.shape[0]:
            raise ValueError("MLA context must contain exactly one slice per row")
        batch, width, _ = hidden.shape
        assert self.kv_b_proj.bias is None, "absorbed MLA requires a bias-free KV projection"
        if batch == 0 or width == 0:
            output = hidden.new_empty((batch, width, self.o_proj.out_features))
            return self.reduce(output) if self.layout.tp_size > 1 else output
        query = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden))).reshape(
            batch, width, self.num_heads, self.nope_dim + self.rope_dim)
        q_nope, q_rope = query.split((self.nope_dim, self.rope_dim), -1)
        query = torch.cat((q_nope, self.rotary(q_rope, positions)), -1)
        latent, rope_key = self.project_kv(hidden, positions)
        cache_width = context.latent.shape[1]
        key_width = cache_width + width
        # Bound batch stacking of compressed inputs; absorbed_mla separately
        # tiles scores, including heads/queries of a single long-context row.
        row_bytes = 4 * (
            key_width * (self.kv_rank + self.rope_dim)
            + width * self.num_heads * (self.kv_rank + self.v_dim)
        )
        batch_tile = max(1, _MLA_ATTENTION_WORKSPACE_BYTES // max(1, row_bytes))
        outputs = []
        for start in range(0, batch, batch_tile):
            stop = min(batch, start + batch_tile)
            outputs.append(self._attend_tile(
                query[start:stop], positions[start:stop], latent[start:stop],
                rope_key[start:stop], context[start:stop], cache_width,
            ))
        attended = torch.cat(outputs) if outputs else hidden.new_empty((0, width, self.num_heads * self.v_dim))
        output = self.o_proj(attended)
        return self.reduce(output) if self.layout.tp_size > 1 else output

    def _attend_tile(self, query, positions, latent, rope_key, context, cache_width):
        combined = torch.cat((context.latent, latent), 1)
        key_rope = torch.cat((context.rope_key, rope_key), 1)
        key_positions = torch.cat((context.positions, positions), 1)
        valid = torch.cat((context.mask, torch.ones_like(positions, dtype=torch.bool)), 1)
        distance = positions[:, :, None] - key_positions[:, None]
        mask = valid[:, None] & (distance >= 0) & (distance < self.window)
        q_nope, q_rope = query.split((self.nope_dim, self.rope_dim), -1)
        weight = self.kv_b_proj.weight.reshape(
            self.num_heads, self.nope_dim + self.v_dim, self.kv_rank)
        return absorbed_mla(q_nope, q_rope, combined, key_rope, weight, mask, scale=self.softmax_scale)


class GatedMLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


_SDPA_SCORE_ELEMENTS = 16 * 1024 * 1024
_SDPA_KV_ELEMENTS = 128 * 1024 * 1024


def attend(q, k, v, mask, *, sink=None):
    """Batched SDPA on [B,T,H,D]; True mask entries are visible.

    CUDA keeps the native query dtype and lets SDPA own GQA head sharing and
    accumulation. CPU reference math promotes BF16 inputs to FP32. The pinned
    PyTorch dependency supports enable_gqa; unsupported backends fail explicitly.
    """
    if q.shape[2] % k.shape[2] or k.shape[2] != v.shape[2]:
        raise ValueError("attention query heads must be divisible by KV heads")
    if q.device.type == "cuda" or not q.numel() or not k.numel():
        return _attend_tile(q, k, v, mask, sink)

    # The math backend can materialize scores. Keep the full key axis for
    # softmax and split only whole KV groups and independent queries.
    batch, width, heads, _ = q.shape
    groups = k.shape[2]
    ratio = heads // groups
    keys = k.shape[1] + int(sink is not None)
    scores = batch * ratio * keys
    kv = batch * keys * (k.shape[-1] + v.shape[-1])
    group_tile = min(groups, _SDPA_SCORE_ELEMENTS // scores, _SDPA_KV_ELEMENTS // kv)
    if not group_tile:
        raise ValueError("caller batch exceeds SDPA score budget or KV workspace")
    query_tile = _SDPA_SCORE_ELEMENTS // (scores * group_tile)
    if group_tile == groups and query_tile >= width:
        return _attend_tile(q, k, v, mask, sink)

    outputs = []
    for start in range(0, groups, group_tile):
        group = slice(start, start + group_tile)
        head = slice(start * ratio, (start + group_tile) * ratio)
        bias = None if sink is None else sink[head]
        dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        key = k[:, :, group].to(dtype)
        value = v[:, :, group].to(dtype)
        chunks = []
        for offset in range(0, width, query_tile):
            rows = slice(offset, offset + query_tile)
            visible = mask if mask.shape[1] == 1 else mask[:, rows]
            chunks.append(_attend_tile(q[:, rows, head], key, value, visible, bias))
        outputs.append(torch.cat(chunks, dim=1))
    return torch.cat(outputs, dim=2)


def _attend_tile(q, k, v, mask, sink):
    dtype = q.dtype if q.device.type == "cuda" or q.dtype == torch.float64 else torch.float32
    query = q.transpose(1, 2).to(dtype)
    key, value = k.transpose(1, 2).to(dtype), v.transpose(1, 2).to(dtype)
    visible = mask.unsqueeze(1)
    if sink is not None:
        key, value = F.pad(key, (0, 0, 0, 1)), F.pad(value, (0, 0, 0, 1))
        bias = torch.zeros_like(visible, dtype=dtype).masked_fill_(~visible, -torch.inf)
        bias = bias.expand(-1, q.shape[2], -1, -1)
        visible = torch.cat((bias, sink.to(dtype)[None, :, None, None].expand(
            q.shape[0], -1, q.shape[1], 1)), dim=-1)
    # SDPA defines an all-masked query (including K=0) as zero, avoiding the
    # NaN produced by a hand-written softmax over only negative infinities.
    output = F.scaled_dot_product_attention(
        query, key, value, attn_mask=visible, dropout_p=0.0,
        scale=q.shape[-1] ** -0.5, enable_gqa=q.shape[2] != k.shape[2])
    return output.transpose(1, 2).to(q.dtype)


class Attention(nn.Module):
    def __init__(self, cfg, input_size=None):
        super().__init__()
        h = cfg.hidden_size if input_size is None else input_size
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.sliding_window = getattr(cfg, "sliding_window", None)
        if self.sliding_window is not None and (
            type(self.sliding_window) is not int or self.sliding_window < 1
        ):
            raise ValueError("sliding_window must be a positive integer or None")
        bias = getattr(cfg, "attention_bias", False)
        self.q_proj = nn.Linear(h, self.num_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(
            h, self.num_kv_heads * self.head_dim, bias=bias
        )
        self.v_proj = nn.Linear(
            h, self.num_kv_heads * self.head_dim, bias=bias
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, cfg.hidden_size, bias=bias
        )
        self.q_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps) if getattr(cfg, "use_qk_norm", False) else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps) if getattr(cfg, "use_qk_norm", False) else nn.Identity()
        self.rotary = Rotary(
            self.head_dim,
            getattr(cfg, "rope_theta", 10000.0),
            getattr(cfg, "rope_scaling_factor", 1.0),
            rope_type=getattr(cfg, "rope_type", "linear"),
            original_context=getattr(cfg, "rope_original_context", 8192),
            low_freq_factor=getattr(cfg, "rope_low_freq_factor", 1.0),
            high_freq_factor=getattr(cfg, "rope_high_freq_factor", 4.0),
            beta_fast=getattr(cfg, "rope_beta_fast", 32.0),
            beta_slow=getattr(cfg, "rope_beta_slow", 1.0),
            truncate=getattr(cfg, "rope_truncate", True),
            attention_factor=getattr(cfg, "rope_attention_factor", None),
        )

    def project_kv(self, x, positions):
        shape = (*x.shape[:2], self.num_kv_heads, self.head_dim)
        return self.rotary(
            self.k_norm(self.k_proj(x).reshape(shape)), positions
        ), self.v_proj(x).reshape(shape)

    def forward(self, x, positions, *, context=None, causal=True):
        q = self.rotary(
            self.q_norm(self.q_proj(x).reshape(*x.shape[:2], self.num_heads, self.head_dim)),
            positions,
        )
        k, v = self.project_kv(x, positions)
        output = self._attend(q, k, v, context, causal)
        return self.o_proj(output), k, v

    def _attend(self, q, k, v, context, causal):
        batch, width = q.shape[:2]
        local = torch.arange(width, device=q.device)
        lengths = torch.zeros(batch, dtype=torch.int64, device=q.device) if context is None else context.lengths
        if lengths.shape != (batch,):
            raise ValueError("one draft KV row is required per input sequence")
        query_positions = lengths[:, None] + local
        if context is None:
            all_k, all_v = k, v
            key_positions = query_positions
            valid = torch.ones((batch, width), dtype=torch.bool, device=q.device)
        else:
            all_k, all_v = torch.cat((context.k, k), 1), torch.cat((context.v, v), 1)
            cached = torch.arange(context.k.shape[1], device=q.device).expand(batch, -1)
            key_positions = torch.cat((cached, query_positions), 1)
            valid = torch.cat((cached < lengths[:, None], torch.ones_like(query_positions, dtype=torch.bool)), 1)
        distance = query_positions[:, :, None] - key_positions[:, None, :]
        mask = valid[:, None, :].expand(-1, width, -1)
        if causal:
            mask = mask & (distance >= 0)
        if self.sliding_window is not None:
            mask = mask & (distance < self.sliding_window)
        return attend(q, all_k, all_v, mask).flatten(-2)


class DecoderLayer(nn.Module):
    """Dense Llama decoder; also an explicit injectable native-block test backend."""

    def __init__(self, cfg):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(
            cfg.hidden_size, cfg.rms_norm_eps
        )
        self.mlp = GatedMLP(cfg.hidden_size, cfg.intermediate_size)

    def forward(self, hidden, positions, *, context=None, metadata=None):
        update, k, v = self.self_attn(
            self.input_layernorm(hidden), positions, context=context
        )
        hidden = hidden + update
        return hidden + self.mlp(self.post_attention_layernorm(hidden)), k, v


def project_target_logits(hidden, target_lm_head, vocab_size):
    """Borrow a global-vocabulary head while preserving every token position."""
    batch, width, dim = hidden.shape
    logits = target_lm_head(hidden.reshape(batch * width, 1, dim))
    if logits.shape != (batch * width, 1, vocab_size):
        raise ValueError("target lm_head must preserve every position and return the complete global vocabulary")
    return logits.reshape(batch, width, vocab_size)


def checkpoint_state(path, state):
    if (path is None) == (state is None):
        raise ValueError("supply exactly one checkpoint path or state_dict")
    if path is not None:
        path = Path(path)
        if path.is_dir():
            path = path / "model.safetensors"
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file

            state = load_file(str(path), device="cpu")
        else:
            state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, Mapping):
        raise TypeError("checkpoint must contain a state_dict mapping")
    if "state_dict" in state:
        if len(state) != 1:
            raise ValueError("wrapped checkpoint must contain only state_dict")
        state = state["state_dict"]
    if not isinstance(state, Mapping) or any(
        not isinstance(v, torch.Tensor) for v in state.values()
    ):
        raise TypeError("state_dict values must be tensors")
    return dict(state)


def strict_load(module, state):
    expected = module.state_dict()
    if set(state) != set(expected):
        raise ValueError(
            f"checkpoint keys mismatch: missing={sorted(set(expected) - set(state))}, unexpected={sorted(set(state) - set(expected))}"
        )
    for name, tensor in state.items():
        if (
            tensor.shape != expected[name].shape
            or tensor.dtype != expected[name].dtype
        ):
            raise ValueError(
                f"checkpoint shape/dtype mismatch for {name}: "
                f"got shape={tuple(tensor.shape)} dtype={tensor.dtype}, "
                f"expected shape={tuple(expected[name].shape)} dtype={expected[name].dtype}"
            )
    module.load_state_dict(state, strict=True)
    module.train(False).requires_grad_(False)


class _PrefillChunkView:
    __slots__ = ("_view", "prefill_start", "prefill_width")

    def __init__(self, view, start: int, width: int):
        self._view = view
        self.prefill_start = start
        self.prefill_width = width

    def __getattr__(self, name: str):
        return getattr(self._view, name)


class AlgorithmBase:
    """Borrow model callables, own row features; shared row state remains immutable.

    The engine declares model_name, has_linear_attention_state, dtype and device.
    Lifecycle views carry state.batch_key/row_epochs/cache_seqlens. Full-context
    prefill/resume uses [B,T,H] taps and, for recurrent drafters, view.input_ids.
    Prefill lengths are state.cache_seqlens; padding is always a right suffix.
    """

    config_type = None
    name = ""

    @property
    def cache_geometry(self):
        return self.cfg.num_key_value_heads, self.cfg.head_dim

    def __init__(
        self,
        cfg=None,
        *,
        max_cache_tokens=4096,
        sampling="greedy",
        temperature=1.0,
    ):
        self.cfg = self.config_type(**cfg) if isinstance(cfg, Mapping) else cfg
        if self.cfg is not None and not isinstance(self.cfg, self.config_type):
            raise TypeError("invalid algorithm config")
        if sampling not in ("greedy", "stochastic") or not temperature > 0:
            raise ValueError("invalid sampling configuration")
        self.sampling = sampling
        self.temperature = temperature
        self.sampling_parameters = None
        self.uniform = torch.rand
        self.cache = DraftKVCacheStore(max_tokens=max_cache_tokens)
        self._rows = {}
        self._pending = {}
        self._proposals = 0
        self._loaded = False
        self.head = None

    def _configure(self, engine, cfg):
        if self._loaded or self._rows:
            raise RuntimeError("algorithm already loaded")
        options = dict(cfg) if isinstance(cfg, Mapping) else {}
        if isinstance(cfg, self.config_type):
            configured = cfg
        else:
            values = {
                f.name: options.pop(f.name)
                for f in fields(self.config_type)
                if f.name in options
            }
            configured = self.config_type(**values) if values else self.cfg
        if configured is None:
            raise ValueError("algorithm config is required")
        if self.cfg is not None and self.cfg != configured:
            raise ValueError("load config differs from constructor config")
        self.cfg = configured
        if set(options) - {"state_dict"}:
            raise ValueError(
                f"unknown load options: {sorted(set(options) - {'state_dict'})}"
            )
        if type(engine.has_linear_attention_state) is not bool:
            raise TypeError(
                "engine must declare linear attention state explicitly"
            )
        self.capability.validate_model(
            engine.model_name,
            has_linear_attention_state=engine.has_linear_attention_state,
            supports_kda_spec_rollback=getattr(engine, "supports_kda_spec_rollback", False),
        )
        if engine.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(
                "draft activations must use released BF16 or FP32 precision"
            )
        self.device, self.dtype = torch.device(engine.device), engine.dtype
        self.target_embed_tokens = engine.target_embed_tokens
        if not callable(self.target_embed_tokens):
            raise TypeError("target_embed_tokens must be callable")
        self.target_lm_head = getattr(engine, "target_lm_head", None)
        if self.capability.requires_target_lm_head_ref and not callable(
            self.target_lm_head
        ):
            raise TypeError("target_lm_head must be callable")
        return options.get("state_dict")

    def _require(self, view):
        if not self._loaded:
            raise RuntimeError("algorithm must be loaded before use")
        ids = view.state.batch_key
        for seq, epoch in zip(ids, view.state.row_epochs):
            if seq not in self._rows or self._rows[seq][0] != epoch:
                raise ValueError(
                    "sequence must be primed with the current row epoch"
                )
        return ids

    def _taps(self, taps, batch):
        result = {}
        for layer in self.cfg.hidden_state_layers:
            if layer not in taps:
                raise ValueError(f"missing hidden tap {layer}")
            x = taps[layer]
            if x.ndim == 2:
                x = x[:, None]
            if (
                x.ndim != 3
                or x.shape[0] != batch
                or x.shape[-1] != self.cfg.hidden_size
            ):
                raise ValueError("hidden taps must be [B,T,H]")
            if x.device != self.device or x.dtype != self.dtype:
                raise ValueError(
                    "hidden taps must match the released device and dtype"
                )
            result[layer] = x
        if len({x.shape[1] for x in result.values()}) != 1:
            raise ValueError("tap widths must agree")
        return result

    def _last_taps(self, ids):
        return {
            layer: torch.stack([self._rows[i][1][layer] for i in ids], dim=0)[:, None]
            if ids else torch.empty((0, 1, self.cfg.hidden_size), dtype=self.dtype, device=self.device)
            for layer in self.cfg.hidden_state_layers
        }

    def _save_taps(self, view, taps, counts, *, initial=False):
        chosen = {}
        for layer, x in taps.items():
            torch._assert_async(((counts >= 0) & (counts <= x.shape[1])).all(),
                                "hidden tap count exceeds the captured block")
            chosen[layer] = x.gather(
                1, (counts - 1).clamp_min(0)[:, None, None].expand(-1, 1, x.shape[-1])
            ).squeeze(1)
        ids = view.state.batch_key
        if not initial and ids:
            active = (counts > 0)[:, None]
            for layer, selected in chosen.items():
                previous = torch.stack([self._rows[seq][1][layer] for seq in ids])
                chosen[layer] = torch.where(active, selected, previous)
        # Only Python ownership bookkeeping is per row; the device mask is
        # applied once per tap layer, including zero-count preservation.
        rows = [dict(zip(chosen, values)) for values in zip(
            *(selected.unbind(0) for selected in chosen.values())
        )] if chosen else [{} for _ in ids]
        self._rows.update(zip(ids, zip(view.state.row_epochs, rows)))

    def _prime(self, view, hidden_taps):
        if not self._loaded:
            raise RuntimeError("algorithm must be loaded before prefill")
        ids = view.state.batch_key
        if any(seq in self._rows for seq in ids):
            raise ValueError("sequence already primed; evict before resume")
        taps = self._taps(hidden_taps, len(ids))
        tap_width = next(iter(taps.values())).shape[1]
        anchor_only = getattr(view, "anchor_only_taps", False)
        if anchor_only and ids and tap_width != 1:
            raise ValueError("anchor_only_taps requires exactly one tap per row")
        width = getattr(view, "history_width", tap_width) if anchor_only else tap_width
        counts = view.state.cache_seqlens.to(torch.int64)
        torch._assert_async(
            ((counts > 0) & (counts <= width)).all(),
            "prefill requires complete context taps",
        )
        self._save_taps(view, taps, torch.ones_like(counts) if anchor_only else counts, initial=True)
        if self.capability.has_draft_kv:
            self.cache.allocate(
                ids,
                self.capability.draft_kv_layers,
                *self.cache_geometry,
                self.dtype,
                self.device,
            )
        return taps, counts

    def _begin(self, view):
        ids = self._require(view)
        if not 0 <= view.draft_k <= self.capability.max_draft_k:
            raise ValueError("draft depth exceeds capability")
        if any(seq in self._pending for seq in ids):
            raise RuntimeError("proposal is already pending")
        for seq in ids:
            self._pending[seq] = True
        self._proposals += 1
        return ids

    def _end(self, view):
        ids = self._require(view)
        if any(seq not in self._pending for seq in ids):
            raise RuntimeError("commit requires a pending proposal")
        for seq in ids:
            del self._pending[seq]
        return ids

    def _probabilities(self, logits, *, active_mask=None):
        scores = logits.float()
        assert_valid_logits(scores, active_mask=active_mask)
        if active_mask is not None:
            # Inactive verification slots may contain arbitrary padding. Keep
            # their unused distributions valid for tensor-only acceptance.
            scores = torch.where(active_mask[..., None], scores, 0.0)
        if self.sampling_parameters is None:
            # Match request tensors when a positive host value rounds to FP32 zero.
            temperature = torch.full((), self.temperature, dtype=scores.dtype, device=scores.device)
            safe_temp = torch.where(temperature > 0, temperature, torch.ones_like(temperature))
            row_max = scores.amax(dim=-1, keepdim=True)
            safe_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))
            shifted_scores = scores - safe_max
            probabilities = torch.softmax(shifted_scores / safe_temp, dim=-1)
            greedy = torch.zeros_like(scores).scatter(-1, scores.argmax(-1, keepdim=True), 1)
            return torch.where(temperature > 0, probabilities, greedy)
        temperature, top_p, top_k = self.sampling_parameters
        filtered = compute_filtered_sampling_probs(scores, temperature, top_p, top_k)
        shape = (scores.shape[0],) + (1,) * (scores.ndim - 1)
        temperature = temperature.to(device=scores.device, dtype=torch.float32).reshape(shape)
        greedy = torch.zeros_like(scores).scatter(-1, scores.argmax(-1, keepdim=True), 1)
        return torch.where(temperature > 0, filtered, greedy)

    def _sample(self, logits):
        if logits.shape[-1] != self.cfg.vocab_size:
            raise ValueError(
                "target lm_head must return the complete global vocabulary"
            )
        if self.sampling == "greedy":
            assert_valid_logits(logits)
            return logits.argmax(dim=-1), None
        probs = self._probabilities(logits)
        # Inverse CDF uses resident random draws and handles empty batches.
        cdf = probs.cumsum(-1)
        total = cdf[..., -1:]
        # Keep draws strictly below the FP32 total, skipping zero mass.
        draws = torch.minimum(
            self.uniform((*probs.shape[:-1], 1), device=probs.device) * total,
            torch.nextafter(total, torch.zeros_like(total)),
        )
        tokens = (cdf <= draws).sum(-1).clamp_max(probs.shape[-1] - 1)
        return tokens, probs

    def _empty(self, batch, k=0):
        tokens = torch.empty((batch, k), dtype=torch.int64, device=self.device)
        probs = (
            torch.empty(
                (batch, k, self.cfg.vocab_size),
                dtype=torch.float32,
                device=self.device,
            )
            if self.sampling == "stochastic"
            else None
        )
        return SpecDraftPlan(k, tokens, probs)

    def accept(self, proposal, verify, view):
        args = dict(
            row_finished_mask=view.state.row_finished_mask,
            remaining_budget=view.write_widths.clamp(
                max=view.plan.step_advance_cap
            ),
            eos_token_ids=view.state.eos_token_ids,
            eos_enabled=getattr(view.state, "eos_enabled", None),
        )
        if self.sampling == "greedy":
            return greedy_chain_accept(proposal.tokens, verify.logits, **args)
        if proposal.draft_probs is None:
            raise ValueError(
                "stochastic acceptance requires sampled draft probabilities"
            )
        positions = torch.arange(verify.logits.shape[1], device=verify.logits.device)[None, :]
        active_mask = (~view.state.row_finished_mask)[:, None] & (
            positions < args["remaining_budget"].to(torch.int64)[:, None]
        )
        return stochastic_chain_accept(
            proposal.tokens,
            proposal.draft_probs,
            self._probabilities(verify.logits, active_mask=active_mask),
            uniform_samples=self.uniform(
                verify.logits.shape[:2], device=self.device
            ),
            **args,
        )

    def on_sequences_finished(self, ids):
        self.on_sequences_evicted(ids)

    def on_sequences_evicted(self, ids):
        if self.capability.has_draft_kv:
            self.cache.evict(ids)
        for seq in ids:
            self._rows.pop(seq, None)
            self._pending.pop(seq, None)

    def on_sequences_resumed(self, view, hidden_taps):
        self.on_prefill(view, hidden_taps, view.state.last_tokens)

    def stats(self):
        return {
            "name": self.name,
            "proposals": self._proposals,
            "active_sequences": len(self._rows),
            "draft_kv": self.cache.stats(),
        }


class AutoregressiveAlgorithm(AlgorithmBase):
    """Replay committed inputs with target features, never retain speculative features.

    A cache entry pairs target h[t-1] with embed(token[t]). Prefill therefore
    primes T-1 entries. Verify accepts n outputs but processes the anchor and
    n-1 drafts; replay adds n entries. The new bonus remains the next anchor.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._bases = {}

    def _run(self, view, taps, tokens, positions, counts=None):
        hidden = self.head.fuse(taps)
        return self._step(view, hidden, tokens, positions, counts)

    def _step(self, view, hidden, tokens, positions, counts=None):
        ids = view.state.batch_key
        context = (
            self.cache.slice_rows(ids, 0)
            if self.capability.has_draft_kv
            else None
        )
        embedded = self.target_embed_tokens(tokens)
        hidden, k, v = self.head.step(
            hidden,
            embedded,
            positions,
            context=context,
            metadata=self._metadata(view),
        )
        if self.capability.has_draft_kv:
            self.cache.append(ids, 0, k, v, counts=counts)
        return hidden

    def _metadata(self, view):
        return {"view": view}

    @torch.no_grad()
    def on_prefill(self, view, hidden_taps, first_tokens):
        taps, counts = self._prime(view, hidden_taps)
        source = getattr(view, "host_hidden_taps", taps)
        width = getattr(view, "history_width", next(iter(taps.values())).shape[1])
        inputs = getattr(view, "input_ids", None)
        batch = len(view.state.batch_key)
        if width > 1 and (inputs is None or inputs.ndim != 2 or inputs.shape[0] != batch):
            raise ValueError("autoregressive prefill/resume requires complete input_ids [B,T]")
        # All EP peers use the same window width and number of calls, including
        # empty ranks. Bound the native MoE's flattened activation rows to 512.
        rows = getattr(view, "prefill_rows", max(1, batch))
        if rows > 512:
            raise ValueError("prefill row count exceeds the 512-token native tile")
        chunk = max(1, 512 // rows)
        for start in range(1, width, chunk):
            end = min(width, start + chunk)
            count = end - start
            def tile(value, first, last):
                part = value[:, first:last]
                padding = last - first - part.shape[1]
                # Time is axis 1, including optional carrier axes.
                pad = (0, 0) * (part.ndim - 2) + (0, padding)
                return F.pad(part, pad).to(self.device)
            tokens = tile(inputs, start, end)
            local_taps = {layer: tile(value, start - 1, end - 1) for layer, value in source.items()}
            if not source:
                local_taps = {layer: value.expand(0, count, *value.shape[2:]) for layer, value in taps.items()}
            positions = torch.arange(start, end, device=self.device)[None].expand(batch, -1)
            # Model context may read only this host-known sparse-selection tile.
            chunk_view = _PrefillChunkView(view, start, count)
            self._run(chunk_view, local_taps, tokens, positions,
                      counts=(counts - start).clamp(min=0, max=count))

    @torch.no_grad()
    def propose(self, view, hidden_taps, last_tokens):
        ids = self._begin(view)
        if self.capability.has_draft_kv:
            # One batch snapshot; row views retain identity-based commit/evict.
            bases = self.cache.lengths(ids).clone()
            self._bases.update(zip(ids, bases.unbind()))
        if view.draft_k == 0:
            return self._empty(len(ids), view.draft_k)
        hidden = self.head.fuse(self._last_taps(ids))
        token = last_tokens[:, None]
        tokens, probabilities = [], []
        for step in range(view.draft_k):
            positions = view.state.cache_seqlens[:, None].to(torch.int64) + step
            hidden = self._step(view, hidden, token, positions)
            if self.sampling == "greedy":
                token, probs = self.head.greedy_project(hidden, self.target_lm_head), None
            else:
                logits = self.head.project(hidden, self.target_lm_head)
                token, probs = self._sample(logits)
            tokens.append(token)
            if probs is not None:
                probabilities.append(probs)
        return SpecDraftPlan(
            view.draft_k,
            torch.cat(tokens, dim=1),
            torch.cat(probabilities, dim=1) if probabilities else None,
        )

    @torch.no_grad()
    def on_commit(self, view, acc, verify):
        ids = self._end(view)
        taps = self._taps(verify.hidden_taps, len(ids))
        width = view.draft_k + 1
        if any(x.shape[1] != width for x in taps.values()):
            raise ValueError("verify hidden taps must have K+1 positions")
        if self.capability.has_draft_kv:
            self.cache.rollback(
                ids, torch.cat([self._bases.pop(seq).reshape(1) for seq in ids]
                               + [torch.empty(0, dtype=torch.int64, device=self.device)])
            )
        previous = self._last_taps(ids)
        paired = {
            l: torch.cat((previous[l], x[:, :-1]), dim=1)
            for l, x in taps.items()
        }
        inputs = torch.cat(
            (view.state.last_tokens[:, None], acc.tokens[:, :-1].clamp_min(0)),
            dim=1,
        )
        positions = view.state.cache_seqlens[:, None].to(
            torch.int64
        ) + torch.arange(width, device=self.device)
        self._run(view, paired, inputs, positions, counts=acc.counts)
        self._save_taps(view, taps, acc.counts)

    def on_sequences_evicted(self, ids):
        super().on_sequences_evicted(ids)
        for seq in ids:
            self._bases.pop(seq, None)
