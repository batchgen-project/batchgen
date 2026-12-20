"""V4.1 TP8 layout, replicated-token collectives and paged attention."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.contracts.parallel_declaration import UnsupportedLayoutError
from batchgen.hardware.machine_family import MachineFamily
from batchgen.models.deepseek.deepseekv41_flash import (
    BackboneConfig,
    serving_csa2,
    serving_ep8,
    serving_model,
    serving_moe,
    serving_mxfp8,
    wrappers,
)
from batchgen.models.deepseek.deepseekv41_flash.Parallel_Strategy_Manager import (
    DeepSeekV41FlashParallelStrategyManager as Manager,
)
from batchgen.models.deepseek.deepseekv41_flash.Parallel_Strategy_Manager import (
    _rank_weights,
    plan_layout,
)
from batchgen.models.deepseek.deepseekv41_flash.tensor_contract import (
    build_v41_weight_contract,
)

MODULE_CONTRACT = {
    "purpose": "Check TP8 projections, collective ownership and local CSA2 heads.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.hardware.machine_family",
        "batchgen.contracts.parallel_declaration",
        "batchgen.models.deepseek.deepseekv41_flash",
        "batchgen.models.deepseek.deepseekv41_flash.Parallel_Strategy_Manager",
        "batchgen.models.deepseek.deepseekv41_flash.tensor_contract",
        "batchgen.models.deepseek.deepseekv41_flash.serving_ep8",
        "batchgen.models.deepseek.deepseekv41_flash.serving_model",
        "batchgen.models.deepseek.deepseekv41_flash.serving_moe",
        "batchgen.models.deepseek.deepseekv41_flash.serving_mxfp8",
        "batchgen.models.deepseek.deepseekv41_flash.serving_csa2",
        "batchgen.models.deepseek.deepseekv41_flash.wrappers",
        "batchgen_kernels.triton.dsv41_csa2",
        "batchgen_kernels.triton.dsv41_microops",
    ),
}


@pytest.mark.parametrize("family", [MachineFamily.H200, MachineFamily.PRO5000])
def test_tp_layout(family):
    args = SimpleNamespace(world_size=8, decode_attention_tp=8)
    layout = plan_layout(args, family)
    assert layout == Manager.resolve_layout(family, decode_attention_tp=8)
    basic = SimpleNamespace(machine_family=family, server_layout=layout,
                            enable_cuda_graphs=True, device_torch="cpu")
    manager = Manager(None, SimpleNamespace(Basic_Config=basic), None, None, None, 3, 3, 8)
    assert manager.parallel_declaration().rendered_slots() == {
        "prefill_attention": "dp:streamed", "prefill_moe": "dp:streamed",
        "decode_attention": "tp8:resident", "decode_moe": "ep8:resident",
    }
    assert manager.attn_tp_size == 8
    assert manager.attn_tp_group is None
    manager._active, manager.model = layout.decode, Mock()
    manager.set_num_tokens_per_rank(2)
    manager.set_rank_token_counts(torch.tensor([16] * 8))
    manager.set_num_tokens_per_rank(1)
    assert manager._group_rows == 16
    manager.model.set_num_tokens_per_rank.assert_called_once_with(16)
    manager.set_rank_token_counts([2, 8])
    assert manager._group_rows == 8
    manager.on_decode_round_cleanup()
    assert manager._group_rows is None
    for args.decode_attention_tp in (2, 4, 16):
        with pytest.raises(UnsupportedLayoutError):
            plan_layout(args, family)


def test_rank_weights():
    c = BackboneConfig()
    layout = Manager.resolve_layout(MachineFamily.H200, decode_attention_tp=8).decode
    shapes = {"attn.attn_sink": ((64,), (8,)),
              "attn.wo_a.weight": ((8192, 4096), (1024, 4096))}
    for name, full, shard in (
        ("attn.wq_b", (32768, 1280), (4096, 1280)),
        ("attn.wo_b", (5120, 8192), (5120, 1024)),
        ("ffn.shared_experts.w1", (2304, 5120), (288, 5120)),
        ("ffn.shared_experts.w3", (2304, 5120), (288, 5120)),
        ("ffn.shared_experts.w2", (5120, 2304), (5120, 288)),
    ):
        shapes[name + ".weight"] = full, shard
        shapes[name + ".scale"] = tuple(d // 32 for d in full), tuple(d // 32 for d in shard)
    contract = build_v41_weight_contract(c)
    weights = dict.fromkeys(contract, object())
    for i in range(40):
        for suffix, (full, _) in shapes.items():
            weights[f"layers.{i}.{suffix}"] = torch.empty(full, device="meta")
    weights["layers.0.attn.attn_sink"] = torch.arange(64)
    layers, other = _rank_weights(c, layout, 3, weights)
    assert torch.equal(layers[0]["attn"]["attn_sink"], torch.arange(24, 32))
    assert len(layers) == 40
    for i, layer in enumerate(layers):
        for suffix, (_, shard) in shapes.items():
            module, key = suffix.split(".", 1)
            value = layer[module][key]
            assert value.shape == shard and value.is_contiguous()
        for module, tensors in layer.items():
            for key, value in tensors.items():
                if f"{module}.{key}" not in shapes:
                    assert value is weights[f"layers.{i}.{module}.{key}"]
    for name, spec in contract.items():
        if name.startswith("mtp.") and spec.codec != "wo_a_scale":
            if spec.expert_id is None or 48 <= spec.expert_id < 64:
                assert other[name] is weights[name]
            else:
                assert name not in other


@pytest.mark.parametrize("capability", [(10, 0), (10, 3), (12, 0)])
def test_resident_shard_packing(monkeypatch, capability):
    monkeypatch.setattr(wrappers, "_expert_views", lambda *args: ((), {}))
    owner = wrappers.ResidentExperts.__new__(wrappers.ResidentExperts)
    owner.device, owner.arena, owner.backends = "cpu", Mock(), []
    weights = {
        f"shared_experts.w{i}.{kind}": torch.zeros(shape, dtype=torch.uint8)
        for i in (1, 3) for kind, shape in (("weight", (288, 5120)), ("scale", (9, 160)))
    }
    resident = owner.bind(Mock(), weights)
    assert resident["shared_experts.w13.weight"].shape == (576, 5120)
    assert resident["shared_experts.w13.scale"].shape == (18, 160)
    resident["wo_b.scale"] = torch.zeros(160, 32, dtype=torch.uint8)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    packed = wrappers._pack_dense_scales(resident, "cuda")
    assert packed["shared_experts.w13.scale"].shape == (5 * 40 * 512,)
    assert packed["wo_b.scale"].shape == (40 * 8 * 512,)


def _compare_ranks(run, expected):
    # Record eight independent partials, then replay each rank with their sum.
    partials = []
    comm = SimpleNamespace(change_state=lambda enable: nullcontext(),
                           all_reduce=lambda x: partials.append(x.clone()))
    for comm.rank in range(8):
        run(comm)
    assert len(partials) == 8
    total = torch.stack(partials).float().sum(0).bfloat16()
    comm.all_reduce = lambda x: x.copy_(total)
    for comm.rank in range(8):
        assert torch.equal(run(comm), expected)


def _batch(c):
    table = torch.tensor([[0]])
    pages = SimpleNamespace(count=2, page_size=64, lengths=torch.zeros(2, dtype=torch.long))
    host = SimpleNamespace(count=1, page_size=64, mapped=object())
    return serving_csa2.CSA2Batch(
        c, torch.tensor([0]), torch.tensor([1]), 1, 64, table, pages,
        [torch.zeros(64, c.head_dim + c.head_dim // 32, dtype=torch.uint8)], table, host,
        publish_host=False,
    )


def test_follower_commit():
    batch = _batch(BackboneConfig())
    batch.window[0] = torch.ones(1, 1, 528, dtype=torch.uint8)
    batch.commit(torch.tensor([1]))
    assert batch.primary[0][0].eq(1).all()
    assert batch.pages.lengths.tolist() == [1, 0]


def _projection(weights, name, matrix):
    weights[name + ".weight"] = matrix.to(torch.float8_e4m3fn)
    weights[name + ".scale"] = torch.full(tuple(d // 32 for d in matrix.shape), 127,
                                          dtype=torch.uint8)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_tp8_vocab_head(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    weight = torch.randn(256, 32, dtype=torch.bfloat16, device=device)
    hidden = torch.randn(2, 3, 32, device=device)
    full = serving_model._Head(weight, device)
    expected = full(hidden)
    shards = torch.stack([
        torch.nn.functional.linear(hidden.bfloat16().view(6, 32), part)
        for part in weight.chunk(8)
    ])

    def gather(out, local):
        assert local.dtype == out.dtype == torch.bfloat16
        assert torch.equal(local, shards[comm.rank])
        assert out.shape == shards.shape
        out.copy_(shards)

    comm = SimpleNamespace(
        world_size=8, change_state=lambda enable: nullcontext(), all_gather=gather
    )
    for rank in range(8):
        comm.rank = rank
        head = serving_model._Head(weight, device, tp_size=8, tp_rank=rank, comm=comm)
        assert torch.equal(head.weight, weight.chunk(8)[rank])
        actual = head(hidden)
        assert actual.dtype == torch.float32
        assert torch.equal(actual, expected)
    with pytest.raises(ValueError, match="vocabulary"):
        serving_model._Head(weight[:-1], device, tp_size=8, comm=comm)


def test_resident_qkv_projection(monkeypatch):
    linear = Mock(side_effect=serving_mxfp8.reference_mxfp8_linear)
    monkeypatch.setattr(serving_csa2, "mxfp8_linear", linear)
    weights = {"q_norm.weight": torch.ones(64), "kv_norm.weight": torch.ones(32)}
    _projection(weights, "wq_a", torch.randn(64, 32))
    _projection(weights, "wkv", torch.randn(32, 32))
    weights["wkv.scale"].fill_(126)
    x = torch.randn(3, 32, dtype=torch.bfloat16)
    expected = serving_csa2._project_q_kv(x, weights)
    linear.reset_mock()
    block = SimpleNamespace(attn=torch.nn.Identity(), ffn=torch.nn.Identity())
    wrappers.bind_layer_weights(
        SimpleNamespace(layers=[block]), [{"attn": weights, "ffn": {}}],
        SimpleNamespace(phase="decode"), "cpu",
    )
    resident = block.attn.resident
    assert not any(key.startswith(("wq_a.", "wkv.")) for key in resident)
    actual = serving_csa2._project_q_kv(x, resident)
    linear.assert_called_once()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_attention_sum(monkeypatch):
    monkeypatch.setattr(serving_csa2, "mxfp8_linear", serving_mxfp8.reference_mxfp8_linear)
    c = BackboneConfig(vision_config=None, hidden_size=32, head_dim=32, num_attention_heads=8,
                       q_lora_rank=32, o_lora_rank=32, qk_rope_head_dim=16, sliding_window=1)
    x = torch.ones(1, 32, dtype=torch.bfloat16)
    eye = torch.eye(32)

    def run(comm):
        ranks = range(8) if comm is None else [comm.rank]
        weights = {"q_norm.weight": x[0], "kv_norm.weight": x[0],
                   "attn_sink": torch.zeros(len(ranks)),
                   "wo_a.weight": eye.repeat(len(ranks), 1).bfloat16()}
        _projection(weights, "wq_a", eye)
        _projection(weights, "wkv", eye)
        _projection(weights, "wq_b", torch.zeros(32 * len(ranks), 32))
        _projection(weights, "wo_b", torch.cat([eye * (i + 1) for i in ranks], 1))
        op = serving_csa2.ServingCSA2Attention(c, 0, tp_size=1 if comm is None else 8, comm=comm)
        return op(x, [_batch(c)], weights=weights)

    expected = run(None)
    assert expected.eq(18).all()
    _compare_ranks(run, expected)


@pytest.mark.parametrize("draft", [False, True])
def test_moe_sum(monkeypatch, draft):
    c = BackboneConfig()
    local, k = (16, 3) if draft else (48, 6)
    ids = (torch.arange(8 * k).view(8, k) % 8) * local + 1
    monkeypatch.setattr(serving_moe, "route", lambda *args: (ids, torch.ones_like(ids).float()))
    for name in ("act_quant_fp8_ue8m0", "fp8_block32_gemm", "mxfp8_linear"):
        monkeypatch.setattr(serving_moe, name, getattr(serving_mxfp8, "reference_" + name))
    x = torch.ones(8, 32, dtype=torch.bfloat16)

    class Experts:
        def __init__(self, comm):
            self.experts = 8 * local if comm is None else local
            self.offset = 0 if comm is None else comm.rank * local

        def __call__(self, x, indices, scales, *, return_lanes):
            values = ((indices + self.offset) // local + indices % local) * scales
            lanes = (x[:, None] * values[..., None]).bfloat16()
            return lanes if return_lanes else lanes.sum(1)

    def run(comm):
        weights = {"gate.weight": torch.empty(8 * local, 32)}
        groups = 8 if comm is None or draft else 1
        eye = torch.eye(32).repeat(groups, 1)
        _projection(weights, "shared_experts.w1", eye * 10)
        _projection(weights, "shared_experts.w3", eye)
        _projection(weights, "shared_experts.w2", eye.T.contiguous())
        op = serving_moe.ServingMoE(c, comm, draft=draft, tp_size=1 if comm is None else 8)
        op.backend = Experts(comm)
        return op(x, weights=weights)

    _compare_ranks(run, run(None))


@pytest.mark.parametrize("major", [9, 12])
def test_tp_workspace(monkeypatch, major, caplog):
    comm = SimpleNamespace(rank=2, world_size=8, available=True, all_reduce=Mock(),
                           change_state=lambda enable: nullcontext())
    group = Mock(group_name="tp")
    group.size.return_value, group.rank.return_value = 8, 2
    monkeypatch.setattr(torch.distributed, "group", SimpleNamespace(WORLD=group))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (major, 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    x = torch.ones(2, 2, 32, dtype=torch.bfloat16)
    if major == 9:
        symm = SimpleNamespace(empty=torch.empty, rendezvous=Mock())
        monkeypatch.setitem(sys.modules, "torch.distributed._symmetric_memory", symm)
        monkeypatch.setattr(torch.distributed, "_symmetric_memory", symm, raising=False)
        monkeypatch.setattr(torch.ops, "symm_mem", SimpleNamespace(
            multimem_all_reduce_=lambda buf, op, name: buf.mul_(8),
        ))
    else:
        ws = Mock()
        ws.supports.side_effect = lambda rows: len(rows) == 4
        ws.all_reduce.side_effect = lambda rows: rows * 8
        monkeypatch.setitem(sys.modules, "flashinfer.comm",
                            SimpleNamespace(PcieIpcAllReduceWorkspace=Mock(return_value=ws)))
    serving_ep8.prewarm_ep8(comm, "cpu", 16, 32, 6, tp_size=8, graph_widths=(2, 4))
    serving_ep8.rebind_tp_stream(comm)
    y = serving_ep8.all_reduce_tp(x, comm)
    serving_ep8.all_reduce_tp(x * 2, comm)
    assert torch.equal(y, x * 8)
    if major == 9:
        borrowed = serving_ep8.all_reduce_tp(x, comm, borrow=True)
        assert borrowed.data_ptr() == comm._v41_tp8[1].data_ptr()
        assert torch.equal(borrowed, y)
    comm.all_reduce.assert_not_called()
    if major == 12:
        ws.rebind_stream.assert_called_once_with()
        ws.prepare.assert_called_once_with([(i, 32) for i in (1, 2, 4)],
                                           dtype=torch.bfloat16)
        for _ in range(2):
            serving_ep8.all_reduce_tp(x[0], comm)
        assert comm.all_reduce.call_count == 2
        assert caplog.text.count("unsupported PCIe shape") == 1
    serving_ep8.release_ep8(comm)
    assert not hasattr(comm, "_v41_tp8")
    if major == 12:
        ws.destroy.assert_called_once_with()


def test_pcie_prepare_failure(monkeypatch):
    ws = Mock()
    ws.prepare.side_effect = RuntimeError("unsupported graph width")
    monkeypatch.setitem(sys.modules, "flashinfer.comm",
                        SimpleNamespace(PcieIpcAllReduceWorkspace=Mock(return_value=ws)))
    comm = SimpleNamespace()
    with pytest.raises(RuntimeError, match="graph shapes"):
        serving_ep8._prepare_pcie(comm, Mock(), 16, 5120, (1, 6, 16))
    ws.destroy.assert_called_once_with()
    assert not hasattr(comm, "_v41_tp8")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("ratio", [0, 1, 2])
@pytest.mark.parametrize("b,n", [(2, 6), (128, 1)])
def test_local_heads_cuda(b, n, ratio):
    from batchgen_kernels.triton.dsv41_csa2 import dsv41_paged_csa2_attend

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    q = rand(b, n, 64, 512)
    sink = torch.linspace(-2, 2, 64, device="cuda")
    starts = torch.full((b,), 48, device="cuda", dtype=torch.long)
    widths = torch.full_like(starts, n)
    widths[-1] = 0
    table = torch.arange(b, device="cuda").view(b, 1)
    table[-1] = -1
    pos = starts[:, None] + torch.arange(n, device="cuda")
    window = serving_csa2.pack(serving_csa2.QuantizedKV.window(rand(b * 64, 512)))
    current = serving_csa2.pack(serving_csa2.QuantizedKV.window(rand(b, n, 512)))
    pool = extra = ids = None
    if ratio:
        def compressed(*shape):
            return serving_csa2.pack(serving_csa2.QuantizedKV.fp4(rand(*shape, 512), compressed=True))

        pool, extra = compressed(b * 64 // ratio), compressed(b, n)
        ids = ((pos[..., None] + 1) // ratio - 1 - torch.arange(64, device="cuda")).clamp_min(-1)

    def attend(query, bias):
        return dsv41_paged_csa2_attend(
            query, window, current, pool, extra, ids, table, starts, widths, pos, bias, ratio,
        )

    local = q[:, :, 24:32].contiguous()
    bias = sink[24:32]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        attend(local, bias)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = attend(local, bias)
    q.normal_()
    local.copy_(q[:, :, 24:32])
    graph.replay()
    expected = attend(q, sink)[:, :, 24:32]
    assert actual[-1].eq(0).all()
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fp4_min_scale_bits():
    from batchgen_kernels.triton.dsv41_microops import (
        dsv41_round_fp4_uncompressed,
    )

    raw = torch.tensor([0x60, 0x8060, 0x20, 0x8020, 0x40, 0x8040, 0, 0x8000])
    x = raw.repeat(16).to(torch.uint16).view(torch.bfloat16).reshape(1, 128).cuda()
    bits = dsv41_round_fp4_uncompressed(x).view(torch.uint16).cpu().flatten()
    assert bits.tolist() == [0x80, 0x8080, 0, 0x8000, 0x40, 0x8040, 0, 0x8000] * 16
