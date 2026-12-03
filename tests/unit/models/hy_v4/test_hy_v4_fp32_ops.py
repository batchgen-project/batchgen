"""Unit tests verifying FP32 internal precision on BF16 HY4 ops.

Guards against bf16 pre-rounding in RMSNorm weight multiply, MLA attention
scores/sink/probs/output-gate, clamped routed SwiGLU, and dense/shared SwiGLU.
"""

import torch
import torch.nn.functional as F

from batchgen.models.hy.hy_v4.config import HyV4Config
from batchgen.models.hy.hy_v4.model import (
    HyV4MLA,
    HyV4MLP,
    HyV4RMSNorm,
    HyV4RotaryEmbedding,
    clamped_swiglu,
)


def _small_config() -> HyV4Config:
    return HyV4Config(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        qk_head_dim=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        v_head_dim=16,
        kv_lora_rank=16,
        q_lora_rank=16,
        compressed_kv_dim=32,
        index_n_heads=2,
        index_head_dim=32,
        index_topk=8,
        indexer_types=["full", "shared"],
        layer_types=["deepseek_sparse_attention", "deepseek_sparse_attention"],
        n_routed_experts=4,
        num_local_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        first_k_dense_replace=1,
        moe_intermediate_size=16,
        hc_mult=4,
        mrope_section=[4, 2, 2],
        mrope_interleaved=True,
        rope_parameters={
            "mrope_interleaved": True,
            "mrope_section": [4, 2, 2],
            "rope_theta": 10000000.0,
            "rope_type": "default",
        },
    )


def test_rmsnorm_multiplies_weight_in_fp32_for_bf16_inputs():
    torch.manual_seed(0)
    norm = HyV4RMSNorm(64, eps=1e-5).to(torch.bfloat16)
    norm.weight.data.copy_(torch.randn(64).to(torch.bfloat16))
    x = torch.randn(4, 64, dtype=torch.bfloat16)

    actual = norm(x)
    x_f = x.float()
    expected = (
        norm.weight.float()
        * x_f
        * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + 1e-5)
    ).to(torch.bfloat16)
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, expected)


def test_clamped_swiglu_computes_in_fp32_for_bf16_inputs():
    torch.manual_seed(1)
    gate = (torch.randn(8, 32) * 6.0).to(torch.bfloat16)
    up = (torch.randn(8, 32) * 6.0).to(torch.bfloat16)

    actual = clamped_swiglu(gate, up, 10.0)
    expected = (
        F.silu(torch.clamp(gate.float(), max=10.0))
        * torch.clamp(up.float(), min=-10.0, max=10.0)
    ).to(torch.bfloat16)
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, expected)


def test_dense_mlp_computes_swiglu_in_fp32_for_bf16_inputs():
    torch.manual_seed(2)
    cfg = _small_config()
    mlp = HyV4MLP(cfg).to(torch.bfloat16)
    x = torch.randn(3, cfg.hidden_size, dtype=torch.bfloat16)

    actual = mlp(x)
    act_expected = (
        F.silu(mlp.gate_proj(x).float()) * mlp.up_proj(x).float()
    ).to(torch.bfloat16)
    expected = mlp.down_proj(act_expected)
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, expected)


def test_mla_attend_keeps_scores_sink_probs_and_gate_in_fp32():
    torch.manual_seed(3)
    cfg = _small_config()
    mla = HyV4MLA(cfg, layer_idx=0).to(torch.bfloat16)
    # Keep learnable_sink_param in FP32 with sub-bf16 precision delta.
    mla.learnable_sink_param.data = torch.tensor([1.00390625, -2.12890625], dtype=torch.float32)
    mla.rotary_emb = HyV4RotaryEmbedding(cfg.qk_rope_head_dim, 64, base=cfg.rope_theta)

    h = torch.randn(1, 5, cfg.hidden_size, dtype=torch.bfloat16)
    mask = torch.full((5, 5), float("-inf"), dtype=torch.bfloat16).triu_(1)
    cos, sin = mla.rotary_emb(torch.arange(5))
    q = mla.project_query(h, cos, sin)
    kv_lat, k_rope = mla.project_kv(h, cos, sin)

    actual = mla.attend(h, q, kv_lat, k_rope, mask)

    kv_b = mla.kv_b_proj(kv_lat).view(1, 5, cfg.num_attention_heads, 32).transpose(1, 2)
    k_nope, v = torch.split(kv_b, [16, 16], dim=-1)
    k = torch.cat([k_nope, k_rope.unsqueeze(1).expand(-1, cfg.num_attention_heads, -1, -1)], dim=-1)
    scores = torch.matmul(q.float(), k.float().transpose(2, 3)) * mla.softmax_scale + mask.float()
    sink = mla.learnable_sink_param.float().view(1, cfg.num_attention_heads, 1, 1).expand(1, -1, 5, 1)
    probs = F.softmax(torch.cat([scores, sink], dim=-1), dim=-1)[..., :-1]
    attn_out = torch.matmul(probs, v.float()).to(torch.bfloat16)
    attn_out = attn_out.transpose(1, 2).contiguous().view(1, 5, -1)
    gate = torch.sigmoid(mla.linear_gate(h).float())
    expected = mla.o_proj((attn_out.float() * gate).to(torch.bfloat16))

    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, expected)
