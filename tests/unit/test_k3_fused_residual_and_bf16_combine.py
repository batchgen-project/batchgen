"""CPU unit tests for BF16 MoE combine and fused residual add + AttnRes + RMSNorm."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from batchgen.models.moonshotai.kimi_linear.block_residual import (
    apply_attn_res_rmsnorm,
    apply_attn_res_rmsnorm_add,
    apply_attn_res_rmsnorm_gathered_add,
)
from batchgen.models.moonshotai.kimi_linear.layer_body import (
    KimiLayerBodyOps,
    run_kimi_block_residual_layer_body,
)
from batchgen.models.moonshotai.kimi_linear.moe_cuda_graph_segments import (
    K3MoEGraphBufferPool,
    K3MoEGraphSegment,
)


class _RMSNorm(nn.Module):
    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden, dtype=torch.bfloat16))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return (y * self.weight.float()).to(x.dtype)


def _make_layer(layer_idx: int, hidden: int = 32, block_size: int = 4):
    def _proj():
        p = nn.Linear(hidden, 1, bias=False, dtype=torch.bfloat16)
        nn.init.normal_(p.weight, std=0.1)
        return p

    return SimpleNamespace(
        layer_idx=layer_idx,
        attn_res_block_size=block_size,
        self_attention_res_proj=_proj(),
        self_attention_res_norm=_RMSNorm(hidden),
        mlp_res_proj=_proj(),
        mlp_res_norm=_RMSNorm(hidden),
        input_layernorm=_RMSNorm(hidden),
        post_attention_layernorm=_RMSNorm(hidden),
    )


def test_trtllm_sharded_combine_stays_bf16():
    """trtllm run_fused BF16 output goes straight to _reduce_sharded_latent without FP32 cast."""
    pool = K3MoEGraphBufferPool(
        world_size=8,
        tp_size=8,
        num_local_experts=48,
        intermediate_size=128,
        latent_size=64,
        hidden_size=256,
        top_k=16,
        expert_buckets=[8],
        device=torch.device("cpu"),
        decode_impl="flashinfer_trtllm",
    )
    pool.setup()
    bufs = pool.get(8)

    seen = {}
    fused_bf16 = torch.randn((8, 64), dtype=torch.bfloat16)

    def fake_run_fused(all_latent, all_indices, all_weights):
        return fused_bf16

    def fake_reduce_sharded(partials, rows_per_rank):
        seen["dtype"] = partials.dtype
        seen["is_same"] = partials is fused_bf16
        seen["rows"] = rows_per_rank
        return partials

    comm = SimpleNamespace(
        change_state=lambda enable=True: _NullCtx(),
        group_start=lambda: None,
        group_end=lambda: None,
        all_gather=lambda dst, src: dst.zero_(),
    )
    resident = SimpleNamespace(
        comm=comm,
        shard=SimpleNamespace(run_fused=fake_run_fused),
        _reduce_sharded_latent=fake_reduce_sharded,
        _decode_dispatch_comm=None,
    )
    seg = K3MoEGraphSegment.__new__(K3MoEGraphSegment)
    seg.resident = resident
    seg.pool = pool
    seg.decode_impl = "flashinfer_trtllm"
    seg.latent_sharded = True
    seg.latent_size = 64
    seg.latent_cols = 8
    seg.top_k = 16
    seg.tp_size = 8
    seg.world_size = 8

    out = seg._exchange_nccl(
        bufs,
        bufs.latent_slice,
        bufs.local_indices,
        bufs.local_weights,
    )
    assert out is fused_bf16
    assert seen == {"dtype": torch.bfloat16, "is_same": True, "rows": 1}


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


@pytest.mark.parametrize("layer_idx", [2, 4])
def test_pending_gathered_add_matches_unfused_bit_for_bit(layer_idx: int):
    """pending_gathered_add + boundary_write_target matches unfused body bit-for-bit."""
    torch.manual_seed(17)
    B, H, nb = 8, 32, 2
    layer = _make_layer(layer_idx=layer_idx, hidden=H, block_size=4)
    residual = torch.randn((B, 1, H), dtype=torch.bfloat16)
    moe_out = torch.randn((B, H), dtype=torch.bfloat16)
    idx = torch.tensor([3, 1, 7, 0, 5, 2, 6, 4], dtype=torch.int64)
    valid = torch.tensor([1, 1, 1, 1, 1, 0, 0, 0], dtype=torch.int32)
    bank_base = torch.randn((B, nb + 1, H), dtype=torch.bfloat16)
    bank_ref = bank_base.clone()
    bank_got = bank_base.clone()

    attn_w = torch.randn((H, H), dtype=torch.bfloat16) * 0.05

    def fake_attn(normed):
        return (normed @ attn_w), {}

    # Reference: eager gathered add then plain block-residual body
    gathered = moe_out.index_select(0, idx) * (valid != 0).to(torch.bfloat16).unsqueeze(-1)
    hidden_ref = residual + gathered.view_as(residual)

    def ref_append(flat_prefix, active):
        bank_ref[:, nb].copy_(flat_prefix)
        return bank_ref[:, : nb + 1]

    out_ref = run_kimi_block_residual_layer_body(
        layer=layer,
        ops=KimiLayerBodyOps(attn=fake_attn, ffn=None, append_boundary=ref_append),
        hidden_states=hidden_ref,
        block_residual=bank_ref[:, :nb],
    )

    # Fused: pass pending_gathered_add + boundary_write_target
    def got_append(flat_prefix, active):
        pytest.fail("boundary_write_target should absorb append_boundary on boundary layers")

    out_got = run_kimi_block_residual_layer_body(
        layer=layer,
        ops=KimiLayerBodyOps(
            attn=fake_attn,
            ffn=None,
            append_boundary=got_append,
            pending_gathered_add=(moe_out, idx, valid),
            boundary_write_target=lambda: (bank_got[:, nb], bank_got[:, : nb + 1]),
        ),
        hidden_states=residual,
        block_residual=bank_got[:, :nb],
    )

    assert torch.equal(out_got["normed"], out_ref["normed"])
    assert torch.equal(out_got["residual"], out_ref["residual"])
    assert torch.equal(out_got["block_residual"], out_ref["block_residual"])
    assert torch.equal(bank_got, bank_ref)


def test_apply_attn_res_rmsnorm_add_in_place_and_out_of_place():
    torch.manual_seed(23)
    B, H, nb = 6, 32, 3
    layer = _make_layer(layer_idx=5, hidden=H)
    prefix = torch.randn((B, H), dtype=torch.bfloat16)
    add_src = torch.randn((B, H), dtype=torch.bfloat16)
    bank = torch.randn((B, nb, H), dtype=torch.bfloat16)

    ref_prefix = prefix + add_src
    ref_normed = apply_attn_res_rmsnorm(
        ref_prefix, bank, layer.mlp_res_proj, layer.mlp_res_norm, layer.post_attention_layernorm
    )

    got_normed, got_prefix = apply_attn_res_rmsnorm_add(
        prefix.clone(),
        add_src,
        bank,
        layer.mlp_res_proj,
        layer.mlp_res_norm,
        layer.post_attention_layernorm,
        in_place=False,
    )
    assert torch.equal(got_prefix, ref_prefix)
    assert torch.equal(got_normed, ref_normed)

    buf = prefix.clone()
    got_normed_ip, got_prefix_ip = apply_attn_res_rmsnorm_add(
        buf,
        add_src,
        bank,
        layer.mlp_res_proj,
        layer.mlp_res_norm,
        layer.post_attention_layernorm,
        in_place=True,
    )
    assert got_prefix_ip is buf
    assert torch.equal(buf, ref_prefix)
    assert torch.equal(got_normed_ip, ref_normed)


def test_gathered_add_no_prefix_write():
    torch.manual_seed(29)
    B, H, nb = 6, 32, 2
    layer = _make_layer(layer_idx=5, hidden=H)
    prefix = torch.randn((B, H), dtype=torch.bfloat16)
    add_src = torch.randn((B, H), dtype=torch.bfloat16)
    idx = torch.tensor([5, 4, 3, 2, 1, 0], dtype=torch.int64)
    valid = torch.tensor([1, 1, 1, 0, 0, 0], dtype=torch.int32)
    bank = torch.randn((B, nb, H), dtype=torch.bfloat16)

    ref_prefix = prefix + add_src.index_select(0, idx) * (valid != 0).to(torch.bfloat16).unsqueeze(-1)
    ref_normed = apply_attn_res_rmsnorm(
        ref_prefix, bank, layer.mlp_res_proj, layer.mlp_res_norm, layer.post_attention_layernorm
    )
    got_normed, got_prefix = apply_attn_res_rmsnorm_gathered_add(
        prefix,
        add_src,
        idx,
        valid,
        bank,
        layer.mlp_res_proj,
        layer.mlp_res_norm,
        layer.post_attention_layernorm,
        write_prefix_out=False,
    )
    assert got_prefix is None
    assert torch.equal(got_normed, ref_normed)
