"""TRT-LLM decode routing ABI, graph preparation, and stream ordering."""

import sys
from collections import OrderedDict
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.ops.moe import fused_moe_mxfp4_flashinfer as flash
from batchgen_kernels.moe import routing


def map_to_hybrid_bucket(tokens, ceiling):
    return 32


@dataclass(frozen=True)
class _Slot:
    tile_n: int
    total_num_padded_tokens: torch.Tensor
    expanded_idx_to_permuted_idx: torch.Tensor
    permuted_idx_to_token_idx: torch.Tensor
    expert_weights: torch.Tensor
    expert_count_histogram: torch.Tensor
    num_tokens_per_expert: torch.Tensor
    cta_idx_xy_to_batch_idx: torch.Tensor
    cta_idx_xy_to_mn_limit: torch.Tensor
    num_non_exiting_ctas: torch.Tensor

    def tensors(self):
        return (
            self.total_num_padded_tokens,
            self.expanded_idx_to_permuted_idx,
            self.permuted_idx_to_token_idx,
            self.expert_weights,
            self.expert_count_histogram,
            self.num_tokens_per_expert,
            self.cta_idx_xy_to_batch_idx,
            self.cta_idx_xy_to_mn_limit,
            self.num_non_exiting_ctas,
        )


class _Layer:
    def __init__(self, runner):
        self.runners = [runner]
        self._winners = OrderedDict()
        self.config = SimpleNamespace(
            routing=SimpleNamespace(num_experts=896, top_k=16),
            experts=SimpleNamespace(local_expert_offset=112, local_num_experts=112),
            execution=SimpleNamespace(tune_max_num_tokens=512),
            finalize=SimpleNamespace(do_finalize=True),
        )

    def __call__(self, pack, weights):
        key = (map_to_hybrid_bucket(pack.num_tokens, 512), pack.routing_input_mode, (0,))
        self._winners[key] = self.runners[0], (8, 37)
        return torch.zeros_like(pack.hidden_states_q)


@pytest.fixture
def backend(monkeypatch):
    mode = "unpacked"
    allocate = Mock(side_effect=lambda **kw: _Slot(**kw))
    core = SimpleNamespace(RoutingInputMode=SimpleNamespace(UnpackedPrecomputed=mode),
                           TrtllmMoERoutingMetadataSlot=allocate)
    api = SimpleNamespace(MoEActivationPack=lambda **kw: SimpleNamespace(
        num_tokens=len(kw["topk_ids"]), **kw))
    fused_moe = SimpleNamespace(api=api, core=core)
    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(fused_moe=fused_moe))
    monkeypatch.setitem(sys.modules, "flashinfer.fused_moe", fused_moe)
    monkeypatch.setitem(sys.modules, "flashinfer.fused_moe.core", core)
    monkeypatch.setattr(routing, "has_build_trtllm_moe_routing_metadata_pdl", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    capture = Mock(return_value=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", capture)

    workspace = (object(), object())

    def forward(inputs, **kw):
        if kw.get("do_preparation"):
            return workspace
        inputs[0].fill_(23)
        return [inputs[0]]

    runner = Mock(supported_routing_modes=(mode,), backend_key="trtllm_fp4")
    runner._inner.forward.side_effect = forward
    runner.accepts.return_value = True
    runner.pack_inputs.side_effect = lambda pack, weights: [torch.empty_like(pack.hidden_states_q), weights]
    runner.launch_kwargs_for.return_value = {"launch_state": SimpleNamespace(static_kwargs={"enable_pdl": True})}
    layer = _Layer(runner)
    shard = flash.FlashinferTrtllmLayerShard(112, 3072, 3584, layer, None, object(), {})
    args = (torch.empty(8, 4), torch.empty(8, 1, dtype=torch.uint8),
            torch.zeros(8, 16, dtype=torch.int32), torch.ones(8, 16))
    return SimpleNamespace(shard=shard, args=args, out=torch.empty_like(args[0]), core=core,
                           allocate=allocate, capture=capture, runner=runner, workspace=workspace)


def test_eager_warmups_and_capture(backend, caplog):
    b = backend
    caplog.set_level("INFO", logger=flash.__name__)
    prepare = b.shard.get_or_prepare_da_routing_context
    assert prepare(*b.args, out=b.out) is None
    b.allocate.assert_not_called()
    b.shard.run_fused_prequantized(*b.args, out=b.out)
    assert b.shard._moe_layer._winners

    ctx = prepare(*b.args, out=b.out)
    assert ctx.tile_n == 8
    assert ctx.slot.expert_weights.data_ptr() != b.args[3].data_ptr()
    assert ctx.slot.expert_weights.dtype == torch.float32
    assert ctx.slot.num_tokens_per_expert.shape == (896,)
    assert ctx.slot.expanded_idx_to_permuted_idx.shape == (8 * 16,)
    b.allocate.assert_called_once()
    b.capture.return_value = True
    assert prepare(*b.args, out=b.out) is ctx
    b.runner._inner.forward.assert_called_once()
    call = b.runner._inner.forward.call_args
    assert call.args[0][0] is b.out
    assert call.kwargs == dict(do_preparation=True, da_routing_metadata=ctx.slot.tensors(),
                               tactic=[8, 37], enable_pdl=True)
    assert sum("[FLASHINFER_TRTLLM_DA_ROUTING]" in msg for msg in caplog.messages) == 1

    # Another shard reuses the slot but binds its own weights and output.
    other = flash.FlashinferTrtllmLayerShard(112, 3072, 3584, b.shard._moe_layer, None, object(), {})
    args = (*b.args[:3], torch.randn_like(b.args[3]))
    assert other.get_or_prepare_da_routing_context(*args, out=b.out) is ctx
    for out in (b.out, torch.empty(4, 8).t(), None):
        result = other.run_fused_prequantized_with_routing_metadata(*args, da_context=ctx, out=out)
        call = b.runner._inner.forward.call_args
        dst, weights = call.args[0]
        assert weights is other._weight_pack
        assert call.kwargs == dict(da_routing_metadata=ctx.slot.tensors(), da_body_workspace=b.workspace,
                                   tactic=[8, 37], enable_pdl=True)
        assert call.kwargs["da_body_workspace"] is ctx.da_body_workspace
        assert result is (dst if out is None else out)
        assert (dst is out) == (out is b.out)
        assert torch.all(result == 23)
    b.allocate.assert_called_once()


@pytest.mark.parametrize("condition", ["capture", "feature", "allocator", "mode", "over_bucket",
                                       "over_expanded", "over_experts", "no_finalize",
                                       "scalar_tactic", "short_tactic", "tile", "no_inner"])
def test_ineligible_never_prepares(backend, monkeypatch, condition):
    b = backend
    args = b.args
    cfg = b.shard._moe_layer.config
    runner, tactic = b.runner, (8, 37)
    if condition == "capture":
        b.capture.return_value = True
    elif condition == "feature":
        monkeypatch.setattr(routing, "has_build_trtllm_moe_routing_metadata_pdl", lambda: False)
    elif condition == "allocator":
        del b.core.TrtllmMoERoutingMetadataSlot
    elif condition == "mode":
        del b.core.RoutingInputMode
    elif condition == "over_bucket":
        cfg.routing.top_k = 8  # 513 * 8 <= 8192: only the M ceiling fires.
        args = (torch.empty(513, 4), *args[1:])
    elif condition == "over_expanded":
        cfg.routing.top_k = 32
        args = (torch.empty(257, 4), *args[1:])  # 257 * 32 = 8224 > 8192, M <= 512.
    elif condition == "over_experts":
        cfg.routing.num_experts = 1025
    elif condition == "no_finalize":
        cfg.finalize.do_finalize = False
    elif condition == "scalar_tactic":
        tactic = -1
    elif condition == "short_tactic":
        tactic = [8]
    elif condition == "tile":
        tactic = [0, 1]
    elif condition == "no_inner":
        runner = object()
    monkeypatch.setattr(b.shard, "_cached_winner", lambda pack, out: ((runner, tactic), None))
    assert b.shard.get_or_prepare_da_routing_context(*args, out=b.out) is None
    b.allocate.assert_not_called()
    b.runner._inner.forward.assert_not_called()


def test_boundary_bucket_512_prepares_via_hybrid_winner(backend):
    # 512 tokens * top_k 16 = 8192 expanded routes sits exactly at the DA
    # routing ceiling; the normal hybrid autotuning path must still resolve
    # the tactic and prepare a correctly sized slot.
    b = backend
    args = (torch.empty(512, 4), torch.empty(512, 1, dtype=torch.uint8),
            torch.zeros(512, 16, dtype=torch.int32), torch.ones(512, 16))
    out = torch.empty_like(args[0])
    assert b.shard.get_or_prepare_da_routing_context(*args, out=out) is None
    b.allocate.assert_not_called()
    b.shard.run_fused_prequantized(*args, out=out)
    assert b.shard._moe_layer._winners

    ctx = b.shard.get_or_prepare_da_routing_context(*args, out=out)
    assert ctx.tile_n == 8
    assert ctx.slot.expert_weights.shape == (512, 16)
    assert ctx.slot.expanded_idx_to_permuted_idx.shape == (512 * 16,)
    b.allocate.assert_called_once()
    b.capture.return_value = True
    assert b.shard.get_or_prepare_da_routing_context(*args, out=out) is ctx
    b.runner._inner.forward.assert_called_once()


def test_winner_change_requires_eager_preparation(backend, monkeypatch):
    b = backend
    winner = [8, 902]
    monkeypatch.setattr(b.shard, "_cached_winner", lambda pack, out: ((b.runner, winner), None))
    prepare = b.shard.get_or_prepare_da_routing_context
    first = prepare(*b.args)
    winner[:] = [16, 761]
    b.capture.return_value = True
    assert prepare(*b.args) is None
    assert b.allocate.call_count == 1
    assert b.runner._inner.forward.call_count == 1
    b.capture.return_value = False
    assert prepare(*b.args).tile_n == 16
    assert first.tactic == (8, 902)
    winner[:] = first.tactic
    assert prepare(*b.args) is first
    assert b.allocate.call_count == 2


def test_distinct_exact_buckets_with_same_hybrid_winner(backend):
    b = backend
    b.shard.run_fused_prequantized(*b.args, out=b.out)
    first = b.shard.get_or_prepare_da_routing_context(*b.args, out=b.out)
    args = tuple(torch.cat([tensor, tensor]) for tensor in b.args)
    out = torch.empty_like(args[0])
    b.capture.return_value = True
    assert b.shard.get_or_prepare_da_routing_context(*args, out=out) is None
    b.allocate.assert_called_once()
    b.runner._inner.forward.assert_called_once()
    b.capture.return_value = False
    second = b.shard.get_or_prepare_da_routing_context(*args, out=out)
    assert second.hybrid_key == first.hybrid_key
    assert second.slot is not first.slot
    assert second.slot.expert_weights.shape == (16, 16)
    assert b.allocate.call_count == 2


def _routes(m, k, experts, first, empty=False):
    gen = torch.Generator().manual_seed(312)
    ids = torch.randint(experts, (m, k), dtype=torch.int32, generator=gen)
    ids[:, 0] = first  # Include an expert spanning multiple CTAs.
    if k > 1:
        ids[:, -1] = -1
    ids[3::7] = -1
    if empty:
        ids.fill_(-1)
    return ids, torch.randn((m, k), generator=gen)


def _oracle(ids, weights, dtype, experts, first, local, tile):
    """Construct a stable permutation, grouping expanded positions by global id."""
    groups = [[] for _ in range(local)]
    for i, gid in enumerate(ids.flatten().tolist()):
        if first <= gid < first + local:
            groups[gid - first].append(i)
    counts = torch.zeros(experts, dtype=torch.int32)
    inverse = torch.full_like(ids, -1).view(-1)
    tokens, batches, limits = [], [], []
    for expert, entries in enumerate(groups):
        counts[first + expert] = len(entries)
        offset = len(tokens)
        for n, i in enumerate(entries):
            inverse[i] = offset + n
        for start in range(0, len(entries), tile):
            chunk = entries[start:start + tile]
            batches.append(expert)
            limits.append(len(tokens) + len(chunk))
            tokens.extend(i // ids.shape[1] for i in chunk)
            tokens.extend([-1] * (tile - len(chunk)))

    def ints(seq):
        return torch.tensor(seq, dtype=torch.int32)

    return dict(expert_weights=torch.where(ids >= 0, weights, 0).to(dtype),
                num_tokens_per_expert=counts, expanded_idx_to_permuted_idx=inverse,
                permuted_idx_to_token_idx=ints(tokens + [-1]), cta_idx_xy_to_batch_idx=ints(batches),
                cta_idx_xy_to_mn_limit=ints(limits), num_non_exiting_ctas=ints([len(batches)]),
                total_num_padded_tokens=ints([len(tokens)]))


def _assert_metadata(actual, ids, weights, dtype, experts, first, local, tile):
    expected = _oracle(ids, weights, dtype, experts, first, local, tile)
    # Atomics can reorder rows within an expert. All counts, CTA limits, and
    # padding positions are exact, as is each forward/inverse mapping pair.
    inverse = actual["expanded_idx_to_permuted_idx"].flatten()[:ids.numel()].long()
    tokens = actual["permuted_idx_to_token_idx"]
    for name in ("expert_weights", "num_tokens_per_expert", "cta_idx_xy_to_batch_idx",
                 "cta_idx_xy_to_mn_limit", "num_non_exiting_ctas", "total_num_padded_tokens"):
        ref = expected[name]
        torch.testing.assert_close(actual[name].flatten()[:ref.numel()], ref.flatten(), rtol=0, atol=0)
    live = ((ids >= first) & (ids < first + local)).flatten()
    assert torch.all(inverse[~live] == -1)
    positions = inverse[live]
    ref_tokens = expected["permuted_idx_to_token_idx"]
    assert torch.equal(positions.sort().values, torch.where(ref_tokens >= 0)[0])
    assert torch.all(tokens[:ref_tokens.numel()][ref_tokens < 0] == -1)
    assert torch.equal(tokens[positions], torch.where(live)[0] // ids.shape[1])
    assert torch.equal(actual["cta_idx_xy_to_batch_idx"][positions // tile], ids.flatten()[live] - first)


# (tokens, top-k, experts, first local expert, local experts, tile, all inactive)
_CASES = [(1, 1, 1, 0, 1, 8, False), (2, 16, 896, 0, 896, 32, False),
          (4, 16, 896, 0, 112, 64, False), (8, 16, 896, 112, 112, 8, True),
          (16, 16, 896, 0, 896, 8, False), (32, 16, 896, 784, 112, 16, False),
          (64, 32, 1024, 0, 1024, 32, False), (128, 16, 896, 224, 112, 8, False),
          (256, 16, 896, 112, 112, 64, False), (360, 16, 896, 0, 896, 16, False),
          (512, 16, 896, 112, 112, 8, False), (512, 16, 896, 0, 896, 32, False)]


@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_reference_invariants(case, dtype):
    m, k, experts, first, local, tile, empty = case
    ids, weights = _routes(m, k, experts, first, empty)
    actual = _oracle(ids, weights, dtype, experts, first, local, tile)
    live = (ids >= first) & (ids < first + local)
    counts = torch.bincount(ids[live].long(), minlength=experts)
    assert torch.equal(actual["num_tokens_per_expert"], counts)
    tiles = (counts[first:first + local] + tile - 1) // tile
    cta_experts = torch.repeat_interleave(torch.arange(local), tiles)
    last_row = (tiles.cumsum(0) - tiles) * tile + counts[first:first + local]
    limits = torch.minimum((torch.arange(len(cta_experts)) + 1) * tile, last_row[cta_experts])
    assert torch.equal(actual["cta_idx_xy_to_batch_idx"], cta_experts)
    assert torch.equal(actual["cta_idx_xy_to_mn_limit"], limits)
    assert actual["num_non_exiting_ctas"][0] == len(cta_experts)
    padded = len(cta_experts) * tile
    assert actual["total_num_padded_tokens"][0] == padded
    permuted = actual["expanded_idx_to_permuted_idx"].view_as(ids)
    tokens = actual["permuted_idx_to_token_idx"]
    assert torch.all(permuted[~live] == -1)
    assert torch.equal(permuted[live].sort().values, torch.where(tokens >= 0)[0])
    assert torch.equal(tokens[permuted[live].long()], torch.where(live)[0])
    assert torch.equal(cta_experts[permuted[live].long() // tile], ids[live] - first)
    assert tokens[padded] == -1
    torch.testing.assert_close(actual["expert_weights"], weights.masked_fill(ids < 0, 0).to(dtype))


@pytest.mark.parametrize("mapping", [True, False])
def test_extension_delegation(monkeypatch, mapping):
    ids, weights = _routes(8, 16, 896, 112)
    fields = _oracle(ids, weights, torch.bfloat16, 896, 112, 112, 8)
    fields["tile_n"] = 8
    ext = SimpleNamespace()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(routing, "_get_ext", lambda: ext)
    assert not routing.has_build_trtllm_moe_routing_metadata_pdl()
    ext.build_trtllm_moe_routing_metadata_pdl = Mock()
    assert routing.has_build_trtllm_moe_routing_metadata_pdl()
    routing.build_trtllm_moe_routing_metadata_pdl_cuda(
        ids, weights, fields if mapping else SimpleNamespace(**fields),
        local_expert_offset=112, num_local_experts=112,
    )
    ext.build_trtllm_moe_routing_metadata_pdl.assert_called_once_with(
        ids, weights, fields["expert_weights"], fields["expanded_idx_to_permuted_idx"],
        fields["permuted_idx_to_token_idx"], fields["cta_idx_xy_to_batch_idx"],
        fields["cta_idx_xy_to_mn_limit"], fields["num_tokens_per_expert"],
        fields["num_non_exiting_ctas"], fields["total_num_padded_tokens"], 896, 112, 112, 8,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_cuda_matches_oracle(case, dtype):
    m, k, experts, first, local, tile, empty = case
    ids, weights = _routes(m, k, experts, first, empty)
    ref = _oracle(ids, weights, dtype, experts, first, local, tile)
    slot = {name: torch.full_like(t, -7, device="cuda") for name, t in ref.items()}
    occupied = min(m * k, local)
    capacity = occupied + (m * k - occupied) // tile
    for name, size in (("cta_idx_xy_to_batch_idx", capacity), ("cta_idx_xy_to_mn_limit", capacity),
                       ("permuted_idx_to_token_idx", capacity * tile + 1)):
        slot[name] = torch.full((size,), -7, dtype=torch.int32, device="cuda")
    routing.build_trtllm_moe_routing_metadata_pdl_cuda(
        ids.cuda(), weights.cuda(), slot, local_expert_offset=first, num_local_experts=local,
        tile_tokens=tile,
    )
    _assert_metadata({n: t.cpu() for n, t in slot.items()}, ids, weights, dtype, experts, first, local, tile)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("m,k", [(513, 16), (257, 32)])
def test_cuda_rejects_just_above_ceiling(m, k):
    def i32(n):
        return torch.zeros(n, dtype=torch.int32, device="cuda")

    slot = dict(expert_weights=torch.zeros((m, k), device="cuda"),
                expanded_idx_to_permuted_idx=i32(m * k),
                permuted_idx_to_token_idx=i32(m * k + 1),
                cta_idx_xy_to_batch_idx=i32(m * k),
                cta_idx_xy_to_mn_limit=i32(m * k),
                num_tokens_per_expert=i32(896),
                num_non_exiting_ctas=i32(1),
                total_num_padded_tokens=i32(1))
    ids = torch.zeros((m, k), dtype=torch.int32, device="cuda")
    weights = torch.ones((m, k), device="cuda")
    with pytest.raises(RuntimeError, match=r"M\*K <= 8192"):
        routing.build_trtllm_moe_routing_metadata_pdl_cuda(
            ids, weights, slot, local_expert_offset=112, num_local_experts=112,
            tile_tokens=8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_flashinfer_slot_replay(dtype):
    core = pytest.importorskip("flashinfer.fused_moe.core")
    if not hasattr(core, "TrtllmMoERoutingMetadataSlot") or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("FlashInfer SM100 routing metadata slot required")
    ids, weights = _routes(360, 16, 896, 112)
    d_ids, d_weights = ids.cuda(), weights.cuda()
    slot = flash._allocate_da_routing_slot(
        core.TrtllmMoERoutingMetadataSlot,
        num_tokens=360,
        num_experts=896,
        top_k=16,
        num_local_experts=112,
        tile_n=16,
        weights_dtype=dtype,
        device=d_ids.device,
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        routing.build_trtllm_moe_routing_metadata_pdl_cuda(
            d_ids, d_weights, slot, local_expert_offset=112, num_local_experts=112,
        )
    for empty in (False, True):
        if empty:
            ids.fill_(-1)
            d_ids.copy_(ids)
        graph.replay()
        fields = {n: getattr(slot, n).cpu() for n in _oracle(ids, weights, dtype, 896, 112, 112, 16)}
        _assert_metadata(fields, ids, weights, dtype, 896, 112, 112, 16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_capacity_checks_and_optional_guard():
    ids, weights = _routes(1, 1, 1, 0)
    fields = _oracle(ids, weights, torch.float32, 1, 0, 1, 8)
    slot = {key: t.cuda() for key, t in fields.items()}
    ids, weights = ids.cuda(), weights.cuda()
    kwargs = dict(local_expert_offset=0, num_local_experts=1, tile_tokens=8)
    rows = slot["permuted_idx_to_token_idx"].fill_(-7)
    slot["permuted_idx_to_token_idx"] = rows[:8]
    routing.build_trtllm_moe_routing_metadata_pdl_cuda(ids, weights, slot, **kwargs)
    assert rows.cpu().tolist() == [0] + [-1] * 7 + [-7]
    slot["permuted_idx_to_token_idx"] = rows[:7]
    with pytest.raises(RuntimeError, match="permutation capacity"):
        routing.build_trtllm_moe_routing_metadata_pdl_cuda(ids, weights, slot, **kwargs)
    slot["permuted_idx_to_token_idx"] = rows
    slot["cta_idx_xy_to_batch_idx"] = slot["cta_idx_xy_to_batch_idx"][:0]
    with pytest.raises(RuntimeError, match="CTA tables"):
        routing.build_trtllm_moe_routing_metadata_pdl_cuda(ids, weights, slot, **kwargs)
