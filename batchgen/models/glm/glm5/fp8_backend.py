"""GLM FP8 dispatch. SM120 projections own their activation quantization."""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module
from inspect import signature

import torch
from torch.nn import functional as F


# Optional kernel families declared by the open-source SM120 preflight.
_SM120_MODULES = {
    "sm120_block_fp8_linear": "sm120_fp8_gemm",
    "sm120_grouped_fp8_moe": "sm120_fp8_moe",
    "sm120_sparse_mla_forward": "sm120_sparse_mla",
    "sm120_causal_mqa_logits": "sm120_mqa_logits",
    "sm120_paged_mqa_logits": "sm120_mqa_logits",
}
_REQUIREMENT = "GLM-5.3 requires open-source SM120 preflight PR #1019 and compatible kernels"


@lru_cache(maxsize=None)
def require_sm120_kernel(name):
    module = "batchgen_kernels.triton." + _SM120_MODULES[name]
    try:
        kernel = getattr(import_module(module), name)
    except (ImportError, AttributeError, OSError) as exc:
        raise RuntimeError(f"{_REQUIREMENT}: missing {module}.{name}") from exc
    if not callable(kernel):
        raise RuntimeError(f"{_REQUIREMENT}: invalid {module}.{name}")
    if name == "sm120_grouped_fp8_moe" and "swiglu_limit" not in signature(kernel).parameters:
        raise RuntimeError(f"{_REQUIREMENT}: grouped MoE must support unclamped SwiGLU")
    return kernel


def validate_sm120_runtime():
    """Reject incomplete installations before planning or allocating weights."""
    for name in _SM120_MODULES:
        require_sm120_kernel(name)


def is_sm120(device=None) -> bool:
    if device is None:
        if not torch.cuda.is_available():
            return False
    elif torch.device(device).type != "cuda":
        return False
    return torch.cuda.get_device_capability(device) == (12, 0)


def w8a8_deepgemm(*args, **kwargs):
    """Keep the legacy GEMM and its runtime out of SM120 module imports."""
    from batchgen.ops.gemm.w8a8_deepgemm import w8a8_deepgemm as gemm

    return gemm(*args, **kwargs)


def sm120_linear(x, weight, scale, *, out=None):
    """Project BF16 rows using the checkpoint's native FP32 block scales."""
    sm120_block_fp8_linear = require_sm120_kernel("sm120_block_fp8_linear")

    if scale is None or scale.dtype != torch.float32:
        raise ValueError("SM120 requires native FP32 block scales")
    result = sm120_block_fp8_linear(x, weight, scale)
    return result if out is None else out.copy_(result)


def sm120_mlp(x, gate, gate_scale, up, up_scale, down, down_scale, *, out=None):
    if up is None:
        gate_out, up_out = sm120_linear(x, gate, gate_scale).chunk(2, dim=-1)
    else:
        gate_out = sm120_linear(x, gate, gate_scale)
        up_out = sm120_linear(x, up, up_scale)
    return sm120_linear(F.silu(gate_out) * up_out, down, down_scale, out=out)


def sm120_sparse_mla(q_pe, q_latent, kv, indices, lengths, softmax_scale):
    sm120_sparse_mla_forward = require_sm120_kernel("sm120_sparse_mla_forward")

    output, _ = sm120_sparse_mla_forward(
        q_pe.contiguous(), q_latent.contiguous(), kv, indices.contiguous(),
        lengths.contiguous(), float(softmax_scale), kv_format="bf16",
    )
    return output


def sm120_dense_prefill(
    self, hidden_states, position_ids, cu_seqlens, max_seqlen, num_sequences,
    weight_scale, sequence_lengths=None,
):
    """Dense packed MLA. The model entry builds one ragged plan per step."""
    from batchgen.ops.attention.gqa.flashinfer_gqa import ragged_attention
    from batchgen.ops.attention.mla.rotary_embedding import rotary_pos_emb_interleaved_native

    plan = (self.batchgen_phase_state.flashinfer_plans or {}).get("dense_mla")
    if plan is None:
        raise RuntimeError("SM120 dense MLA requires a prepared FlashInfer ragged plan")

    def project(name, x):
        return sm120_linear(x, getattr(self, name).weight, weight_scale[name + ".weight_scale_inv"])

    rows = hidden_states.shape[0]
    q_a = self.q_a_layernorm(project("q_a_proj", hidden_states))
    q = project("q_b_proj", q_a).view(rows, self.num_heads, self.q_head_dim)
    q_nope, q_pe = q.split((self.qk_nope_head_dim, self.qk_rope_head_dim), dim=-1)
    compressed = project("kv_a_proj_with_mqa", hidden_states)
    latent, k_pe = compressed.split((self.kv_lora_rank, self.qk_rope_head_dim), dim=-1)
    latent = self.kv_a_layernorm(latent)
    cos, sin = self.rotary_emb(q_pe.unsqueeze(0), seq_len=max_seqlen)

    def rotate(x):
        return rotary_pos_emb_interleaved_native(
            x.unsqueeze(0), cos, sin, position_ids.unsqueeze(0), 2,
        ).squeeze(0)

    query = torch.cat((q_nope, rotate(q_pe)), dim=-1)
    k_pe = rotate(k_pe.unsqueeze(1))
    offload_kv = torch.cat((latent, k_pe.squeeze(1)), dim=-1)
    kv = project("kv_b_proj", latent).view(rows, self.num_heads, -1)
    k_nope, value = kv.split((self.qk_nope_head_dim, self.v_head_dim), dim=-1)
    key = torch.cat((k_nope, k_pe.expand(-1, self.num_heads, -1)), dim=-1)
    del q, q_nope, q_pe, q_a, k_nope, k_pe, latent, compressed
    output, _ = ragged_attention(
        query, key, value.contiguous(), flashinfer_plan=plan, softmax_scale=float(self.softmax_scale),
    )
    del query, key, value, kv
    return project("o_proj", output.reshape(rows, -1)), offload_kv


def sm120_paged_score_and_topk(
    *, q, aux_blocked_k, block_table, head_gates, cache_seqlens, topk,
    max_seqlen, index_head_dim, page_size, top_k_indices=None, num_valid_tokens=None,
):
    """Score the page-split FP8 index cache in eager and captured decode."""
    from batchgen_kernels.attention.dsa.paged_mqa_logits import (
        check_logits_layout, plan_paged_mqa_logits, saturate_q_to_e4m3_range,
    )
    from batchgen_kernels.attention.dsa.paged_mqa_scorer import _topk_from_logits
    sm120_paged_mqa_logits = require_sm120_kernel("sm120_paged_mqa_logits")

    if (block_table.ndim != 2 or block_table.shape[0] != q.shape[0]
            or block_table.dtype != torch.int32 or block_table.stride(1) != 1):
        raise ValueError("SM120 paged MQA requires an int32 page table in batch order")
    plan = plan_paged_mqa_logits(
        q=q, aux_blocked_k=aux_blocked_k, head_gates=head_gates,
        cache_seqlens=cache_seqlens, max_pages_per_seq=block_table.shape[1],
        topk=topk, max_seqlen=max_seqlen, index_head_dim=index_head_dim, page_size=page_size,
    )
    # Graph RoPE already emitted the saturated bytes. The FP32 head gates
    # include the score scale and are applied after ReLU.
    if q.dtype != torch.float8_e4m3fn:
        q = saturate_q_to_e4m3_range(q).to(torch.float8_e4m3fn)
    lengths = cache_seqlens.reshape(plan.batch, 1).contiguous()
    logits = sm120_paged_mqa_logits(
        q.reshape(plan.q_shape).contiguous(), aux_blocked_k, head_gates, lengths,
        block_table, max_context_len=plan.max_context_len,
    )
    check_logits_layout(logits, plan)
    if top_k_indices is None:
        top_k_indices = torch.empty((plan.batch, plan.topk), dtype=torch.int32, device=q.device)
    return _topk_from_logits(logits, lengths, top_k_indices, plan, num_valid_tokens)
