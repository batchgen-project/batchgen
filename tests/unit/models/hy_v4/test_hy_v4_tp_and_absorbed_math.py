"""CPU mathematical equivalence tests for HY4 TP sharding, absorbed MLA sink, and indexer permute."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from batchgen.models.hy.hy_v4.config import HyV4Config
from batchgen.models.hy.hy_v4.model import (
    HyV4IndexerProjections,
    HyV4MLA,
    HyV4MLP,
    HyV4RotaryEmbedding,
    apply_rope_interleaved,
    indexer_scores,
)
from batchgen.models.hy.hy_v4.tp_weight_sharding import (
    permute_indexer_tail_rope_to_front,
    shard_hy4_attn_tensor,
    shard_hy4_mlp_tensor,
)


def _tiny_cfg() -> HyV4Config:
    return HyV4Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=12,
        qk_rope_head_dim=8,
        qk_head_dim=20,
        v_head_dim=16,
        compressed_kv_dim=24,
        index_n_heads=4,
        index_head_dim=16,
        index_topk=4,
        indexer_types=["full", "shared"],
        layer_types=["deepseek_sparse_attention", "deepseek_sparse_attention"],
        n_routed_experts=8,
        num_local_experts=8,
        moe_intermediate_size=16,
        first_k_dense_replace=1,
    )


def test_indexer_tail_to_front_permute_matches_exact_scores():
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    idx = HyV4IndexerProjections(cfg)
    rotary = HyV4RotaryEmbedding(cfg.qk_rope_head_dim, 64, base=cfg.rope_theta)

    t = 12
    q_lat = torch.randn(t, cfg.q_lora_rank)
    h = torch.randn(t, cfg.hidden_size)
    pos = torch.arange(t)
    cos, sin = rotary(pos)

    q_ref, k_ref, w_ref = idx(q_lat, h, cos, sin)
    valid = torch.ones(t, t, dtype=torch.bool).tril_()
    top_ref = indexer_scores(q_ref, k_ref, w_ref, valid_keys=valid, topk=cfg.index_topk)

    # Permute weights so leading rope_dim receives interleaved RoPE.
    wk_p = permute_indexer_tail_rope_to_front(
        idx.wk.weight, "wk.weight", index_head_dim=cfg.index_head_dim, rope_dim=cfg.qk_rope_head_dim
    )
    kn_w_p = permute_indexer_tail_rope_to_front(
        idx.k_norm.weight, "k_norm.weight", index_head_dim=cfg.index_head_dim, rope_dim=cfg.qk_rope_head_dim
    )
    kn_b_p = permute_indexer_tail_rope_to_front(
        idx.k_norm.bias, "k_norm.bias", index_head_dim=cfg.index_head_dim, rope_dim=cfg.qk_rope_head_dim
    )
    wqb_p = permute_indexer_tail_rope_to_front(
        idx.wq_b.weight, "wq_b.weight", index_head_dim=cfg.index_head_dim, rope_dim=cfg.qk_rope_head_dim
    )

    r = cfg.qk_rope_head_dim
    q_p = F.linear(q_lat, wqb_p).view(t, cfg.index_n_heads, cfg.index_head_dim)
    q_p = torch.cat(
        [apply_rope_interleaved(q_p[..., :r], cos.unsqueeze(1), sin.unsqueeze(1)), q_p[..., r:]],
        dim=-1,
    )
    k_p = F.linear(h, wk_p)
    k_p = F.layer_norm(k_p.float(), (cfg.index_head_dim,), kn_w_p.float(), kn_b_p.float(), idx.k_norm.eps).to(k_p.dtype)
    k_p = torch.cat(
        [apply_rope_interleaved(k_p[:, :r].unsqueeze(0), cos, sin).squeeze(0), k_p[:, r:]],
        dim=-1,
    )

    dots_ref = torch.einsum("qhd,kd->qhk", q_ref.float(), k_ref.float())
    dots_p = torch.einsum("qhd,kd->qhk", q_p.float(), k_p.float())
    assert torch.allclose(dots_ref, dots_p, atol=1e-5, rtol=1e-5)
    top_p = indexer_scores(q_p, k_p, w_ref, valid_keys=valid, topk=cfg.index_topk)
    assert torch.equal(top_ref, top_p)


def test_absorbed_mla_with_lse_sink_and_tp_sharding_matches_eager():
    torch.manual_seed(1)
    cfg = _tiny_cfg()
    mla = HyV4MLA(cfg, layer_idx=0)
    mla.rotary_emb = HyV4RotaryEmbedding(cfg.qk_rope_head_dim, 64, base=cfg.rope_theta)
    with torch.no_grad():
        mla.learnable_sink_param.copy_(torch.linspace(-1.5, 2.0, cfg.num_attention_heads))

    t = 10
    h = torch.randn(1, t, cfg.hidden_size)
    pos = torch.arange(t)
    causal = torch.zeros(t, t).masked_fill(~torch.ones(t, t, dtype=torch.bool).tril_(), -torch.inf)
    out_ref, _, _ = mla(h, attention_mask=causal, position_ids=pos)

    tp_size = 4
    cos, sin = mla.rotary_emb(pos)
    h2d = h[0]
    q_a_norm = mla.q_a_layernorm(mla.q_a_proj(h2d))
    kv_a, k_rope = torch.split(
        mla.kv_a_proj_with_mqa(h2d), [cfg.kv_lora_rank, cfg.qk_rope_head_dim], dim=-1
    )
    c_kv = mla.kv_a_layernorm(kv_a)
    k_rope = apply_rope_interleaved(k_rope.unsqueeze(0), cos, sin).squeeze(0)

    tp_sum = torch.zeros_like(h2d)
    h_local = cfg.num_attention_heads // tp_size
    for tp_rank in range(tp_size):
        qb_w = shard_hy4_attn_tensor(mla.q_b_proj.weight, "q_b_proj.weight", tp_size, tp_rank)
        kvb_w = shard_hy4_attn_tensor(mla.kv_b_proj.weight, "kv_b_proj.weight", tp_size, tp_rank)
        lg_w = shard_hy4_attn_tensor(mla.linear_gate.weight, "linear_gate.weight", tp_size, tp_rank)
        sink_w = shard_hy4_attn_tensor(
            mla.learnable_sink_param, "learnable_sink_param", tp_size, tp_rank
        )
        o_w = shard_hy4_attn_tensor(mla.o_proj.weight, "o_proj.weight", tp_size, tp_rank)

        q = F.linear(q_a_norm, qb_w).view(t, h_local, cfg.qk_head_dim)
        q_nope, q_rope = torch.split(q, [cfg.qk_nope_head_dim, cfg.qk_rope_head_dim], dim=-1)
        q_rope = apply_rope_interleaved(q_rope.transpose(0, 1), cos, sin).transpose(0, 1)

        kvb = kvb_w.view(h_local, cfg.qk_nope_head_dim + cfg.v_head_dim, cfg.kv_lora_rank)
        w_uk = kvb[:, : cfg.qk_nope_head_dim, :]
        w_uv = kvb[:, cfg.qk_nope_head_dim :, :]

        # Absorbed scores: (q_nope @ W_UK) @ c_kv^T + q_rope @ k_rope^T
        q_abs = torch.bmm(q_nope.transpose(0, 1), w_uk).transpose(0, 1)
        scores = (
            torch.einsum("qhc,kc->hqk", q_abs.float(), c_kv.float())
            + torch.einsum("qhr,kr->hqk", q_rope.float(), k_rope.float())
        ) * mla.softmax_scale + causal.unsqueeze(0)

        # Standard FlashMLA / FA3 output + natural-log LSE (without sink)
        lse = torch.logsumexp(scores, dim=-1)  # [h_local, t]
        probs = F.softmax(scores, dim=-1)
        o_lat = torch.einsum("hqk,kc->qhc", probs, c_kv.float())

        # Out-absorb + exact FP32 sink scaling + pre-o_proj elementwise gate
        o_v = torch.einsum("qhc,hvc->qhv", o_lat, w_uv.float())
        sink_scale = torch.sigmoid(lse.transpose(0, 1).unsqueeze(-1) - sink_w.float().view(1, h_local, 1))
        gate = torch.sigmoid(F.linear(h2d, lg_w).float()).view(t, h_local, cfg.v_head_dim)
        gated = (o_v * sink_scale * gate).reshape(t, h_local * cfg.v_head_dim)
        tp_sum = tp_sum + F.linear(gated, o_w)

    assert torch.allclose(out_ref[0], tp_sum, atol=1e-5, rtol=1e-5)


def test_mlp_tp_sharding_matches_unsharded():
    torch.manual_seed(2)
    cfg = _tiny_cfg()
    mlp = HyV4MLP(cfg)
    x = torch.randn(6, cfg.hidden_size)
    ref = mlp(x)

    tp_size = 4
    acc = torch.zeros_like(ref)
    for tp_rank in range(tp_size):
        gw = shard_hy4_mlp_tensor(mlp.gate_proj.weight, "gate_proj.weight", tp_size, tp_rank)
        uw = shard_hy4_mlp_tensor(mlp.up_proj.weight, "up_proj.weight", tp_size, tp_rank)
        dw = shard_hy4_mlp_tensor(mlp.down_proj.weight, "down_proj.weight", tp_size, tp_rank)
        act = (F.silu(F.linear(x, gw).float()) * F.linear(x, uw).float()).to(x.dtype)
        acc = acc + F.linear(act, dw)

    assert torch.allclose(ref, acc, atol=1e-5, rtol=1e-5)
