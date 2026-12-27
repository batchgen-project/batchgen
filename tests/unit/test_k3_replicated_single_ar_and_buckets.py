"""CPU unit tests for replicated single-AR MoE, merged 3-part front slab, and unpadded small buckets."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from batchgen.hardware.machine_family import MachineFamily
from batchgen.models.moonshotai.kimi_linear.layer_body import (
    KimiLayerBodyOps,
    run_kimi_block_residual_layer_body,
)
from batchgen.models.moonshotai.kimi_linear.machine_profile import (
    K3_FP8_PACKED_KV_BYTES_PER_TOKEN,
    K3_GEOMETRY,
    k3_engine_profile,
    single_node_replicated_latent_fits,
)
from batchgen.models.moonshotai.kimi_linear.moe_cuda_graph_segments import (
    K3MoEGraphBufferPool,
    K3MoEGraphSegment,
    fuse_router_down_and_shared_gate_up,
    k3_moe_graph_buckets,
)
from batchgen.models.moonshotai.kimi_linear.k3.fused_moe_mxfp4_resident import ResidentEPMXFP4MoELayer


class _RMSNorm(nn.Module):
    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden, dtype=torch.bfloat16))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return (y * self.weight.float()).to(x.dtype)


class _Situ(nn.Module):
    def __init__(self, beta: float = 1.0, linear_beta=None):
        super().__init__()
        self.beta = beta
        self.linear_beta = linear_beta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1] // 2
        g, u = x[..., :d].float(), x[..., d:].float()
        y = self.beta * torch.tanh(g / self.beta) * torch.sigmoid(g)
        if self.linear_beta is not None:
            u = self.linear_beta * torch.tanh(u / self.linear_beta)
        return (y * u).to(x.dtype)


def test_k3_replicated_latent_capacity_identity():
    b300_w8 = k3_engine_profile(MachineFamily.B300, 8)
    b300_w16 = k3_engine_profile(MachineFamily.B300, 16)
    h200_w16 = k3_engine_profile(MachineFamily.H200, 16)

    # Single-node B300 with FP8 packed KV sustains 360 slots after +7.704 GiB replication.
    assert single_node_replicated_latent_fits(
        b300_w8, kv_bytes_per_token=K3_FP8_PACKED_KV_BYTES_PER_TOKEN
    ) is True
    # BF16 KV on B300 W8 would drop below 360 slots -> stays sharded.
    assert single_node_replicated_latent_fits(
        b300_w8, kv_bytes_per_token=K3_GEOMETRY.kv_bytes_per_token
    ) is False
    # Multi-node B300 W16 and H200 never enable single-node replication.
    assert single_node_replicated_latent_fits(
        b300_w16, kv_bytes_per_token=K3_FP8_PACKED_KV_BYTES_PER_TOKEN
    ) is False
    assert single_node_replicated_latent_fits(
        h200_w16, kv_bytes_per_token=K3_FP8_PACKED_KV_BYTES_PER_TOKEN
    ) is False


def test_unpadded_buckets_and_max_group_tokens():
    assert k3_moe_graph_buckets([1, 2, 4, 8, 16, 360], tp_size=8, unpadded=False) == [8, 16, 360]
    assert k3_moe_graph_buckets([1, 2, 4, 8, 16, 360], tp_size=8, unpadded=True) == [1, 2, 4, 8, 16, 360]

    ResidentEPMXFP4MoELayer.set_rank_token_counts(torch.tensor([1, 1, 1, 1, 1, 1, 1, 1]))
    assert ResidentEPMXFP4MoELayer.decode_all_ranks_nonempty is True
    assert ResidentEPMXFP4MoELayer.max_group_tokens == 1

    ResidentEPMXFP4MoELayer.set_rank_token_counts(torch.tensor([4, 4, 4, 4, 4, 4, 4, 4]))
    assert ResidentEPMXFP4MoELayer.max_group_tokens == 4


def test_fused_front_slab_rebinds_shared_gate_up_fused_zero_copy():
    E, L, I_s, H = 16, 32, 8, 64
    gate = SimpleNamespace(weight=nn.Parameter(torch.randn(E, H, dtype=torch.bfloat16), requires_grad=False))
    down = SimpleNamespace(weight=nn.Parameter(torch.randn(L, H, dtype=torch.bfloat16), requires_grad=False))
    sg = SimpleNamespace(weight=nn.Parameter(torch.randn(I_s, H, dtype=torch.bfloat16), requires_grad=False), bias=None)
    su = SimpleNamespace(weight=nn.Parameter(torch.randn(I_s, H, dtype=torch.bfloat16), requires_grad=False), bias=None)
    sd = SimpleNamespace(weight=nn.Parameter(torch.randn(H, I_s, dtype=torch.bfloat16), requires_grad=False), bias=None)
    shared = SimpleNamespace(gate_proj=sg, up_proj=su, down_proj=sd, act_fn=_Situ(beta=2.0))
    moe = SimpleNamespace(gate=gate, shared_experts=shared)

    orig = (gate.weight.clone(), down.weight.clone(), sg.weight.clone(), su.weight.clone())
    slab = fuse_router_down_and_shared_gate_up(moe, down)
    assert slab is not None
    assert slab.shape == (E + L + 2 * I_s, H)
    assert torch.equal(moe.gate.weight, orig[0])
    assert torch.equal(down.weight, orig[1])
    assert torch.equal(shared.gate_proj.weight, orig[2])
    assert torch.equal(shared.up_proj.weight, orig[3])
    # C1/C6: _gate_up_fused shares the exact same storage pointer as gate_proj.weight.
    assert shared._gate_up_fused.data_ptr() == shared.gate_proj.weight.data_ptr()
    assert shared._gate_up_fused.shape == (2 * I_s, H)


@pytest.mark.parametrize("bucket", [1, 2, 4, 8])
def test_replicated_single_node_single_all_reduce_math(monkeypatch, bucket: int):
    torch.manual_seed(11 + bucket)
    E, L, I_s, H, K = 32, 32, 16, 64, 16
    pool = K3MoEGraphBufferPool(
        world_size=8,
        tp_size=8,
        num_local_experts=4,
        intermediate_size=32,
        latent_size=L,
        hidden_size=H,
        top_k=K,
        expert_buckets=[1, 2, 4, 8],
        device=torch.device("cpu"),
        decode_impl="flashinfer_trtllm",
        replicated_single_node=True,
        shared_intermediate_size=I_s,
    )
    pool.setup()

    down_proj = nn.Linear(H, L, bias=False, dtype=torch.bfloat16)
    up_proj = nn.Linear(L, H, bias=False, dtype=torch.bfloat16)
    norm = _RMSNorm(L)
    sg = nn.Linear(H, I_s, bias=False, dtype=torch.bfloat16)
    su = nn.Linear(H, I_s, bias=False, dtype=torch.bfloat16)
    sd = nn.Linear(I_s, H, bias=False, dtype=torch.bfloat16)
    act_fn = _Situ(beta=2.0)

    def shared_ffn(x):
        return sd(act_fn(torch.cat([sg(x), su(x)], dim=-1)))

    shared = SimpleNamespace(
        gate_proj=sg, up_proj=su, down_proj=sd, act_fn=act_fn, _ffn=shared_ffn,
        _tp_size=8, _tp_group="tp_grp",
    )

    gate_w = nn.Parameter(torch.randn(E, H, dtype=torch.bfloat16), requires_grad=False)

    def select_experts(logits):
        idx = torch.arange(K, dtype=torch.int32).unsqueeze(0).expand(logits.shape[0], K)
        w = torch.full((logits.shape[0], K), 1.0 / K, dtype=torch.float32)
        return idx, w

    gate = SimpleNamespace(
        weight=gate_w,
        select_experts=select_experts,
        __call__=lambda self_or_x, x=None: select_experts((x if x is not None else self_or_x).reshape(-1, H).float() @ gate_w.float().t()),
    )

    ar_calls = []

    def fake_ar(tensor):
        ar_calls.append((tuple(tensor.shape), tensor.dtype))
        return tensor * 2.0  # simulate sum across ranks

    moe = SimpleNamespace(
        hidden_dim=H,
        top_k=K,
        gate=gate,
        shared_experts=shared,
        attn_tp_size=8,
        attn_tp_rank=0,
        attn_tp_group="tp_grp",
        _decode_tp_all_reduce=fake_ar,
    )

    def fake_run_fused(all_latent, topk_idx, topk_weight, out=None):
        # Simple deterministic linear transform in latent space
        res = (all_latent * 0.5).to(torch.bfloat16)
        if out is not None:
            out.copy_(res)
            return out
        return res

    resident = SimpleNamespace(
        shard=SimpleNamespace(K_latent=L, N=32, num_local=4, run_fused=fake_run_fused),
        world_size=8,
        rank=0,
        expert_start=0,
        decode_impl="flashinfer_trtllm",
        latent_tp_size=1,
        down_proj=down_proj,
        up_proj=up_proj,
        norm=norm,
        comm=SimpleNamespace(),
    )

    seg = K3MoEGraphSegment(moe, resident, pool, layer_idx=1, device=torch.device("cpu"))
    assert seg.replicated_single_node is True
    # Force fused_front_has_shared on CPU using fuse_router_down_and_shared_gate_up
    seg.fused_front = fuse_router_down_and_shared_gate_up(moe, down_proj)
    seg.fused_front_has_shared = True

    # Emulate CUDA torch.mm(bf16, bf16, out_dtype=torch.float32) on CPU.
    _orig_mm = torch.mm

    def _cpu_mm(a, b, *, out=None, out_dtype=None):
        if out_dtype is torch.float32:
            return _orig_mm(a.float(), b.float())
        if out is not None:
            return _orig_mm(a, b, out=out)
        return _orig_mm(a, b)

    monkeypatch.setattr(torch, "mm", _cpu_mm)

    x = torch.randn((bucket, H), dtype=torch.bfloat16)
    valid = torch.tensor([bucket], dtype=torch.int32)
    with torch.no_grad():
        out = seg.forward(padded=x, local=x, num_valid_tokens=valid)["moe_output"]

        # Exactly ONE AllReduce of shape (bucket, L + H) BF16!
        assert ar_calls == [((bucket, L + H), torch.bfloat16)]

        # Compare against reference math: AR(routed_latent) -> norm -> up_proj + AR(shared_out)
        ref_routed = fake_run_fused(down_proj(x), None, None) * 2.0
        ref_shared = shared_ffn(x) * 2.0
        ref_out = up_proj(norm(ref_routed)) + ref_shared
    assert torch.allclose(out.float(), ref_out.float(), atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize("bucket", [1, 4, 8])
def test_wave4b_tp8_sharded_latent_single_node_math(monkeypatch, bucket: int):
    """Output columns are gathered after full-latent norm and added to shared sum."""
    torch.manual_seed(29 + bucket)
    E, L, tp, I_s, H, K = 32, 32, 8, 16, 64, 16
    L_shard = L // tp
    pool = K3MoEGraphBufferPool(
        world_size=tp,
        tp_size=tp,
        num_local_experts=4,
        intermediate_size=32,
        latent_size=L,
        hidden_size=H,
        top_k=K,
        expert_buckets=[1, 4, 8],
        device=torch.device("cpu"),
        decode_impl="flashinfer_trtllm",
        replicated_single_node=True,
        shared_intermediate_size=I_s,
    )
    pool.setup()

    down_proj = nn.Linear(H, L_shard, bias=False, dtype=torch.bfloat16)
    up_proj = nn.Linear(L, H // tp, bias=False, dtype=torch.bfloat16)
    norm = _RMSNorm(L)
    sg = nn.Linear(H, I_s, bias=False, dtype=torch.bfloat16)
    su = nn.Linear(H, I_s, bias=False, dtype=torch.bfloat16)
    sd = nn.Linear(I_s, H, bias=False, dtype=torch.bfloat16)
    act_fn = _Situ(beta=2.0)

    def shared_ffn(x):
        return sd(act_fn(torch.cat([sg(x), su(x)], dim=-1)))

    shared = SimpleNamespace(
        gate_proj=sg, up_proj=su, down_proj=sd, act_fn=act_fn, _ffn=shared_ffn,
        _tp_size=tp, _tp_group="tp_grp",
    )
    gate_w = nn.Parameter(torch.randn(E, H, dtype=torch.bfloat16), requires_grad=False)

    def select_experts(logits):
        idx = torch.arange(K, dtype=torch.int32).unsqueeze(0).expand(logits.shape[0], K)
        w = torch.full((logits.shape[0], K), 1.0 / K, dtype=torch.float32)
        return idx, w

    gate = SimpleNamespace(
        weight=gate_w,
        select_experts=select_experts,
        __call__=lambda self_or_x, x=None: select_experts((x if x is not None else self_or_x).reshape(-1, H).float() @ gate_w.float().t()),
    )

    ar_calls = []

    def fake_ar(tensor):
        ar_calls.append((tuple(tensor.shape), tensor.dtype))
        return tensor * 2.0

    ag_calls = []

    def fake_ag(out, inp, group=None):
        ag_calls.append((tuple(out.shape), tuple(inp.shape)))
        gathered = out.view(tp, inp.shape[0], inp.shape[1])
        for r in range(tp):
            gathered[r].copy_(inp * float(r + 1))

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", fake_ag)

    moe = SimpleNamespace(
        hidden_dim=H,
        top_k=K,
        gate=gate,
        shared_experts=shared,
        attn_tp_size=tp,
        attn_tp_rank=3,
        attn_tp_group="tp_grp",
        _decode_tp_all_reduce=fake_ar,
    )

    def fake_run_fused(all_latent, topk_idx, topk_weight, out=None):
        res = (all_latent * 0.5).to(torch.bfloat16)
        if out is not None:
            out.copy_(res)
            return out
        return res

    resident = SimpleNamespace(
        shard=SimpleNamespace(K_latent=L, N=32, num_local=4, run_fused=fake_run_fused),
        world_size=tp,
        rank=3,
        expert_start=0,
        decode_impl="flashinfer_trtllm",
        latent_tp_size=tp,
        down_proj=down_proj,
        up_proj=up_proj,
        norm=norm,
        comm=SimpleNamespace(),
    )

    seg = K3MoEGraphSegment(moe, resident, pool, layer_idx=1, device=torch.device("cpu"))
    assert seg.replicated_single_node is True
    assert seg.latent_sharded is True
    assert seg.latent_cols == L_shard
    seg.fused_front = fuse_router_down_and_shared_gate_up(moe, down_proj)
    seg.fused_front_has_shared = True

    _orig_mm = torch.mm

    def _cpu_mm(a, b, *, out=None, out_dtype=None):
        if out_dtype is torch.float32:
            return _orig_mm(a.float(), b.float())
        if out is not None:
            return _orig_mm(a, b, out=out)
        return _orig_mm(a, b)

    monkeypatch.setattr(torch, "mm", _cpu_mm)

    x = torch.randn((bucket, H), dtype=torch.bfloat16)
    valid = torch.tensor([bucket], dtype=torch.int32)
    with torch.no_grad():
        out = seg.forward(padded=x, local=x, num_valid_tokens=valid)["moe_output"]

        assert ag_calls == [((tp, bucket, L_shard), (bucket, L_shard)),
                            ((tp * bucket, H // tp), (bucket, H // tp))]
        assert ar_calls == [
            ((bucket, H), torch.bfloat16),
            ((bucket, L), torch.bfloat16),
        ]

        # Reference math on rank 3:
        local_lat = down_proj(x)
        full_lat = torch.cat([local_lat * float(r + 1) for r in range(tp)], dim=-1)
        routed_normed = norm(fake_run_fused(full_lat, None, None) * 2.0)
        up_local = up_proj(routed_normed)
        ref_out = torch.cat([up_local * float(r + 1) for r in range(tp)], dim=-1) + shared_ffn(x) * 2.0
    assert torch.allclose(out.float(), ref_out.float(), atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize("layer_idx", [2, 4])
def test_pending_add_in_layer_body_matches_unfused_bit_for_bit(layer_idx: int):
    torch.manual_seed(41)
    B, H, nb = 4, 32, 2

    def _proj():
        p = nn.Linear(H, 1, bias=False, dtype=torch.bfloat16)
        nn.init.normal_(p.weight, std=0.1)
        return p

    layer = SimpleNamespace(
        layer_idx=layer_idx,
        attn_res_block_size=4,
        self_attention_res_proj=_proj(),
        self_attention_res_norm=_RMSNorm(H),
        mlp_res_proj=_proj(),
        mlp_res_norm=_RMSNorm(H),
        input_layernorm=_RMSNorm(H),
        post_attention_layernorm=_RMSNorm(H),
    )
    residual = torch.randn((B, 1, H), dtype=torch.bfloat16)
    moe_out = torch.randn((B, H), dtype=torch.bfloat16)
    bank_base = torch.randn((B, nb + 1, H), dtype=torch.bfloat16)
    bank_ref = bank_base.clone()
    bank_got = bank_base.clone()
    attn_w = torch.randn((H, H), dtype=torch.bfloat16) * 0.05

    def fake_attn(normed):
        return (normed @ attn_w), {}

    out_ref = run_kimi_block_residual_layer_body(
        layer=layer,
        ops=KimiLayerBodyOps(
            attn=fake_attn,
            ffn=None,
            append_boundary=lambda p, a: (bank_ref[:, nb].copy_(p), bank_ref[:, : nb + 1])[1],
        ),
        hidden_states=residual + moe_out.view_as(residual),
        block_residual=bank_ref[:, :nb],
    )
    out_got = run_kimi_block_residual_layer_body(
        layer=layer,
        ops=KimiLayerBodyOps(
            attn=fake_attn,
            ffn=None,
            append_boundary=lambda p, a: pytest.fail("boundary_write_target should handle boundary"),
            pending_add=moe_out,
            boundary_write_target=lambda: (bank_got[:, nb], bank_got[:, : nb + 1]),
        ),
        hidden_states=residual,
        block_residual=bank_got[:, :nb],
    )
    assert torch.equal(out_got["normed"], out_ref["normed"])
    assert torch.equal(out_got["residual"], out_ref["residual"])
    assert torch.equal(bank_got, bank_ref)
