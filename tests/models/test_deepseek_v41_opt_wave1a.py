"""CPU contract tests for V4.1 short intervals and EP8 return traffic."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.models.deepseek.deepseekv41_flash import (
    serving_csa2 as csa,
)
from batchgen.models.deepseek.deepseekv41_flash import (
    serving_moe as moe,
)

MODULE_CONTRACT = {
    "purpose": "Verify paged candidate selection, resident projections and EP8 return traffic.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.models.deepseek.deepseekv41_flash.serving_csa2",
        "batchgen.models.deepseek.deepseekv41_flash.serving_ep8",
        "batchgen.models.deepseek.deepseekv41_flash.serving_moe",
        "batchgen.models.deepseek.deepseekv41_flash.wrappers",
    ),
}


def test_resident_pair_and_quant_reuse(monkeypatch):
    from batchgen.models.deepseek.deepseekv41_flash import wrappers

    weights = {
        f"shared_experts.w{i}.{kind}": torch.full((2, 1), i + offset)
        for i in (1, 2, 3) for kind, offset in (("weight", 0), ("scale", 10))
    }
    monkeypatch.setattr(wrappers, "_expert_views", lambda *args: ((), {}))
    owner = wrappers.ResidentExperts.__new__(wrappers.ResidentExperts)
    owner.device, owner.arena, owner.backends = "cpu", Mock(), []
    weights["gate.weight"] = torch.ones(8, 32, dtype=torch.bfloat16)
    resident = owner.bind(Mock(), weights)
    assert resident["gate.weight"].dtype == torch.bfloat16
    for kind in ("weight", "scale"):
        separate = [f"shared_experts.w{i}.{kind}" for i in (1, 3)]
        assert resident.keys().isdisjoint(separate)
        assert torch.equal(resident["shared_experts.w13." + kind],
                           torch.cat([weights[name] for name in separate]))
    x = torch.ones(1, 1)
    quant = Mock(return_value=(x, x))
    gemm = Mock(side_effect=lambda a, sa, w, sw: w.T)
    monkeypatch.setattr(moe, "act_quant_fp8_ue8m0", quant)
    monkeypatch.setattr(moe, "fp8_block32_gemm", gemm)
    monkeypatch.setattr(moe, "mxfp8_linear", lambda a, *args: a)
    fused = moe.shared_expert(x, resident, 6)
    assert gemm.call_count == 1
    assert torch.equal(fused, moe.shared_expert(x, weights, 6))
    assert gemm.call_count == 3

    quant.reset_mock()
    gemm.reset_mock()
    monkeypatch.setattr(csa, "act_quant_fp8_ue8m0", quant)
    monkeypatch.setattr(csa, "fp8_block32_gemm", gemm)
    src = Mock(is_cuda=True)
    src.contiguous.return_value = x
    csa._project_q_kv(src, {p + s: x for p in ("wq_a", "wkv") for s in (".weight", ".scale")})
    quant.assert_called_once_with(x)
    assert gemm.call_count == 2
    assert all(call.args[0] is x and call.args[1] is x for call in gemm.call_args_list)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_shared_projections_cuda():
    pytest.importorskip("triton")
    x = torch.randn(1, 2, 5120, device="cuda", dtype=torch.bfloat16)
    weights = {}
    for name, n in (("wq_a", 1280), ("wkv", 512), ("w1", 2304), ("w3", 2304)):
        weights[name + ".weight"] = torch.randn(n, 5120, device="cuda").to(torch.float8_e4m3fn)
        weights[name + ".scale"] = torch.full((n // 32, 160), 127, device="cuda", dtype=torch.uint8)
    qa, kv = csa._project_q_kv(x, weights)
    assert torch.equal(qa, csa.linear(x, weights, "wq_a"))
    assert torch.equal(kv, csa.linear(x, weights, "wkv"))
    weights["q_norm.weight"] = x.new_ones(1280)
    weights["kv_norm.weight"] = x.new_ones(512)
    for suffix in (".weight", ".scale"):
        weights["wqkv_a" + suffix] = torch.cat([weights[p + suffix] for p in ("wq_a", "wkv")])
        weights["w13" + suffix] = torch.cat([weights[p + suffix] for p in ("w1", "w3")])
    torch.testing.assert_close(csa._project_q_kv(x, weights), (qa, kv), atol=1e-2, rtol=1e-2)
    gate, up = csa.linear(x, weights, "w13").chunk(2, -1)
    assert torch.equal(gate, csa.linear(x, weights, "w1"))
    assert torch.equal(up, csa.linear(x, weights, "w3"))


@pytest.mark.parametrize("b,n,prefill,ratio", [(129, 1, False, 1), (3, 6, False, 2), (2, 4, True, 1)])
def test_short_interval(monkeypatch, b, n, prefill, ratio):
    config = SimpleNamespace(
        index_n_heads=32, index_head_dim=128, candidate_source_layer_id=2,
        candidate_block_size=8, candidate_topk_blocks=1, index_topk=1,
        compress_rope_theta=160000, original_seq_len=65536, rope_factor=16,
        beta_fast=32, beta_slow=1, qk_rope_head_dim=64,
        num_attention_heads=64, head_dim=512, sliding_window=128,
    )
    starts = torch.zeros(b, dtype=torch.long) if prefill else torch.arange(b) + 64
    widths = torch.full((b,), n)
    widths[-1] = 0
    window = torch.zeros(256, 528, dtype=torch.uint8)
    pages = SimpleNamespace(
        page_size=64, indexer={2: torch.zeros(4, 64, 68, dtype=torch.uint8)},
        compressed={2: torch.zeros(4, 64, 288, dtype=torch.uint8)},
    )
    batch = SimpleNamespace(
        config=config, width=n, context=256, pages=pages, starts=starts, widths=widths,
        positions=starts[:, None] + torch.arange(n), table=torch.arange(8).expand(b, -1)[:, ::2],
        source=2, candidates=None, prefill=prefill, primary=None if prefill else [window] * 4,
        keys={2: torch.zeros(b, n, 68, dtype=torch.uint8)},
        compressed={2: torch.zeros(b, n, 288, dtype=torch.uint8)},
    )
    x = torch.zeros(b, n, 1, dtype=torch.bfloat16)
    weights = {"indexer.weights_proj.weight": x.new_zeros(32, 1)}
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(csa, "linear", lambda *args: x.expand(b, n, 4096))
    monkeypatch.setattr(csa, "rotary", lambda q, *args, **kwargs: q)
    monkeypatch.setattr(csa.QuantizedKV, "fp4", lambda q, **kw: SimpleNamespace(dequantize=lambda: q))
    monkeypatch.setattr(torch.Tensor, "scatter_", Mock(side_effect=AssertionError("dense mask")))

    def score(q, coeff, history, delta, table, s, w, pos, k, r, candidate_blocks=None):
        assert q.shape == (len(s), n, 32, 128) and q.dtype == torch.bfloat16
        assert coeff.shape == (len(s), n, 32) and delta.shape == (len(s), n, 68)
        assert (history is None) == prefill
        assert all(t.is_contiguous() for t in (q, coeff, delta, table, s, w, pos))
        assert r == ratio and k == 256 // r
        ids = torch.arange(k)
        scores = ids.float().expand(len(s), n, k)
        valid = (ids < (pos[..., None] + 1) // r) & (w[:, None, None] > 0)
        if candidate_blocks is not None:
            assert candidate_blocks.shape == (len(s), n, 1)
            keys = candidate_blocks * 8 + torch.arange(8)
            mask = valid.gather(-1, keys)
            return keys.float().masked_fill(~mask, -torch.inf), keys.masked_fill(~mask, k)
        return scores.masked_fill(~valid, -torch.inf)

    def attend(q, old, current, pool, delta, ids, table, s, w, pos, sink, r, sliding_window):
        assert q.shape == (len(s), n, 64, 512) and q.is_contiguous()
        assert (old is None) == prefill and sliding_window == 128
        assert current.shape == (len(s), n, 528) and table.is_contiguous()
        if r:
            assert (pool is None) == prefill
            assert delta.shape == (len(s), n, 288) and ids.shape == (len(s), n, 1)
        else:
            assert pool is delta is ids is None
        return q

    def live_topk(scores, starts, widths, pos, ratio, k, *, chronological=True):
        vals, idx = scores.topk(k, dim=-1)
        idx = idx.masked_fill(torch.isneginf(vals), -1)
        return idx.sort(dim=-1).values if chronological else idx

    kernels = SimpleNamespace(
        dsv41_paged_fp4_indexer_scores=Mock(side_effect=score),
        dsv41_paged_fp4_indexer_candidate_scores_compact=Mock(side_effect=score),
        dsv41_paged_csa2_attend=Mock(side_effect=attend),
        dsv41_live_topk=Mock(side_effect=live_topk),
    )
    monkeypatch.setitem(sys.modules, "batchgen_kernels.triton.dsv41_csa2", kernels)
    monkeypatch.setitem(
        sys.modules,
        "batchgen_kernels.triton.dsv41_microops",
        SimpleNamespace(dsv41_rotary_round_fp4=lambda q, pos, **kwargs: q),
    )
    with pytest.raises(RuntimeError, match="missing CSA2"):
        csa._index(x, x, batch, weights, 3, ratio)
    csa._index(x, x, batch, weights, 2, ratio)
    csa._index(x, x, batch, weights, 3, ratio)
    assert torch.equal(batch.indices[:-1, :, 0], (batch.positions[:-1] + 1) // ratio - 1)
    q = x[..., None].expand(b, n, 64, 512)
    current = torch.zeros(b, n, 528, dtype=torch.uint8)
    for r in (ratio, 0):
        out = csa._attend(q, current, batch, 0, r, torch.zeros(64))
        assert out.shape == q.shape
    sizes = [128, 1] if b > 128 else [b]
    for fn in (
        kernels.dsv41_paged_fp4_indexer_scores,
        kernels.dsv41_paged_fp4_indexer_candidate_scores_compact,
    ):
        assert [len(call.args[0]) for call in fn.call_args_list] == sizes
        assert torch.equal(torch.cat([call.args[6] for call in fn.call_args_list]), widths)
    calls = kernels.dsv41_paged_csa2_attend.call_args_list
    assert [len(call.args[0]) for call in calls] == sizes * 2
    assert torch.equal(torch.cat([call.args[8] for call in calls]), widths.repeat(2))
    batch.context = 2048 * ratio
    batch.candidates = torch.arange(256).expand(b, n, -1)
    dense = kernels.dsv41_paged_fp4_indexer_scores
    dense.side_effect = lambda q, *args, candidate_blocks: q.new_zeros((*q.shape[:2], 2048))
    csa._index(x, x, batch, weights, 3, ratio)
    assert dense.call_args.kwargs["candidate_blocks"].size(-1) == 256
    batch.width = 7
    assert not csa._paged_supported(x, batch)


def _ordered_sum(lanes):
    total = torch.zeros_like(lanes[:, 0], dtype=torch.float32)
    for lane in lanes.unbind(1):
        total.add_(lane)
    return total


@pytest.mark.parametrize("local,k", [(48, 6), (16, 3)])
def test_peer_reduction(monkeypatch, local, k):
    from contextlib import nullcontext

    from batchgen.models.deepseek.deepseekv41_flash import serving_ep8 as ep

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    b, h = 3, 5120
    ids = torch.tensor([
        list(range(k)),
        [0, 1] + [peer * local for peer in range(1, k - 1)],
        list(range(k)),
    ])
    scales = torch.ones(b, k)
    scales[-1].zero_()
    xs = [torch.full((b, h), i + 1, dtype=torch.bfloat16) for i in range(8)]
    all_x = torch.cat(xs, dim=0)
    all_ids = ids.repeat(8, 1)
    all_scales = scales.repeat(8, 1)
    packets = ep._pack(all_x, all_ids, all_scales)

    def lanes(x, indices, weights):
        return (x[:, None].float() * ((indices + 1) * weights)[..., None]).bfloat16()

    per_peer = []
    for peer in range(8):
        owned = (all_ids // local) == peer
        loc_ids = torch.where(owned, all_ids % local, 0)
        loc_w = torch.where(owned, all_scales, 0)
        per_peer.append(_ordered_sum(lanes(all_x, loc_ids + peer * local, loc_w)).bfloat16())
    reduced = sum(p.float() for p in per_peer).bfloat16()

    for rank, x in enumerate(xs):
        def gather(out, local_pkt, r=rank):
            assert torch.equal(
                local_pkt.view(torch.int16),
                packets[r * b : (r + 1) * b].view(torch.int16),
            )
            out.copy_(packets)

        def scatter(out, partial, r=rank):
            assert partial.dtype == out.dtype == torch.bfloat16
            assert torch.equal(partial, per_peer[r])
            out.copy_(reduced[r * b : (r + 1) * b])

        comm = SimpleNamespace(
            rank=rank, world_size=8, available=True,
            change_state=lambda enable: nullcontext(),
            all_gather=gather, reduce_scatter=scatter,
        )

        def backend(a, indices, weights, *, return_lanes, peer=rank):
            assert not return_lanes
            return _ordered_sum(lanes(a, indices + peer * local, weights)).bfloat16()

        backend.experts = local
        actual = moe.routed_rows(x, ids, scales, backend, comm)
        expected = reduced[rank * b : (rank + 1) * b]
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    # The DP path keeps the low bits of each lane until after the shared addition.
    def dp(a, indices, weights, *, return_lanes):
        assert return_lanes
        return lanes(a, indices, weights)

    dp.experts = local * 8
    scales[0, 0] = 1 / 256
    expected = _ordered_sum(lanes(xs[0], ids, scales))
    torch.testing.assert_close(moe.routed_rows(xs[0], ids, scales, dp, None), expected, atol=0, rtol=0)


@pytest.mark.parametrize("local,k", [(48, 6), (16, 3)])
def test_peer_rounding_and_shared_expert(monkeypatch, local, k):
    from contextlib import nullcontext

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    config = SimpleNamespace(
        num_experts_per_tok=6, dspark_num_experts_per_tok=3,
        routed_scaling_factor=1, swiglu_limit=10,
    )
    x = torch.ones(1, 5120, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1, *range(local, local + k - 2)]])
    scales = torch.zeros(1, k)
    scales[0, :3] = torch.tensor([1., 1 / 512, 1 / 256])
    monkeypatch.setattr(moe, "route", lambda *args: (ids, scales))
    monkeypatch.setattr(moe, "shared_expert", lambda *args: -x)

    def backend(a, indices, weights, *, return_lanes):
        assert not return_lanes
        return _ordered_sum((a[:, None] * weights[..., None]).bfloat16()).bfloat16()

    backend.experts = local

    def gather(out, local_pkt):
        out.copy_(local_pkt.repeat(8, 1))

    def scatter(out, partial):
        # Peer zero rounds 1 + 1/512 to 1; peer one contributes 1/256.
        assert torch.equal(partial[0], x.float()[0])
        out.copy_(x.float() + x.float() / 256)

    comm = SimpleNamespace(
        rank=0, world_size=8, available=True,
        change_state=lambda enable: nullcontext(),
        all_gather=gather, reduce_scatter=scatter,
    )
    model = moe.ServingMoE(config, comm, draft=k == 3)
    model.backend = backend
    result = model(x, weights={"gate.weight": torch.empty(local * 8, 1)})
    # The BF16 collective rounds 1 + 1/256 to 1 before shared cancellation.
    torch.testing.assert_close(result, torch.zeros_like(x), rtol=0, atol=0)
    total = moe.routed_rows(x, ids, scales, backend, comm)
    torch.testing.assert_close(total, x, rtol=0, atol=0)


def test_shared_expert_reuses_quantized_input(monkeypatch):
    from unittest.mock import Mock

    x = torch.ones(2, 32, dtype=torch.bfloat16)
    q, sa = object(), object()
    quant = Mock(return_value=(q, sa))
    gemm = Mock(return_value=x)
    monkeypatch.setattr(moe, "act_quant_fp8_ue8m0", quant)
    monkeypatch.setattr(moe, "fp8_block32_gemm", gemm)
    monkeypatch.setattr(moe, "mxfp8_linear", lambda h, w, s: h)
    weights = {
        f"shared_experts.w{i}.{kind}": object()
        for i in (1, 2, 3) for kind in ("weight", "scale")
    }
    moe.shared_expert(x, weights, 10)
    quant.assert_called_once_with(x)
    assert gemm.call_count == 2
    assert all(c.args[:2] == (q, sa) for c in gemm.call_args_list)
