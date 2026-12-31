"""DFly paged gathers retain sparse semantics and reuse only consumed workspaces."""
from types import SimpleNamespace as NS

import pytest
import torch

from batchgen.models.spec_verify_contexts import ServingVerifyContexts
from tests.speculative.test_hotpath_contracts import forbid_host_readback
from tests.speculative.test_stage5_algorithms import build, config_for, make_state, make_view, prime


def context_fixture(cfg, batch):
    table = torch.tensor([[2, 0], [1, 3]], dtype=torch.int32)
    slots = torch.tensor([1, 0][:batch], dtype=torch.int32)
    dim = cfg.kv_lora_rank + cfg.qk_rope_head_dim
    caches = {layer: torch.randn(4, 64, 1, dim) for layer in cfg.dfly_target_kv_layers}
    primary = NS(config=NS(page_size_tokens=64), page_table_slot_index_tensor=slots,
                 get_layer_kv_with_page_table=lambda layer: (caches[layer], None, table))
    contexts = ServingVerifyContexts(model=NS(config=cfg), model_name="tencent/Hy4",
        primary=primary, auxiliary=None, capture=None, max_seqlen=128)
    for index in cfg.dfly_target_index_layer:
        # Duplicate, missing and future keys exercise sorting/deduplication.
        contexts.committed_topk[index] = torch.tensor([[2, 0, 2, -1, 70],
                                                       [1, -1, 0, 1, 71]][:batch], dtype=torch.int32)
    return contexts, table, caches


@pytest.mark.parametrize("batch", [1, 2])
def test_five_layer_proposal_has_no_host_reads_or_tensor_construction(monkeypatch, batch):
    cfg = config_for("dfly", dfly_block_size=7, dfly_num_hidden_layers=5,
                     dfly_target_kv_layers=(0, 1, 2, 3, 4),
                     dfly_target_index_layer=(0, 1, 2, 3, 4))
    algorithm, engine = build("dfly", cfg=cfg)
    contexts, _, _ = context_fixture(cfg, batch)
    algorithm.target_kv_provider = contexts.target_kv
    algorithm.target_greedy_lm_head = lambda h: engine.target_lm_head(h).argmax(-1)
    state = make_state(cfg, b=batch, ctx=3)
    prime(algorithm, state)
    view = make_view(state, 6)
    def no_construction(*a, **kw):
        raise AssertionError("proposal constructed a tensor from host data")
    with monkeypatch.context() as patch:
        forbid_host_readback(patch)
        patch.setattr(torch, "tensor", no_construction)
        proposal = algorithm.propose(view, {}, state.last_tokens)
    assert proposal.tokens.shape == (batch, 6)
    assert len(contexts._target_kv_buffers) == 5
    assert len(contexts._target_kv_tables) == 1
    assert algorithm.head.query_offsets.tolist() == list(range(7))
    assert all(layer.self_attn._local_mask.shape == (7, 7) for layer in algorithm.head.layers)
    assert "query_offsets" not in algorithm.head.state_dict()


def test_target_kv_reuses_workspaces_but_refreshes_rows_and_keeps_layers_distinct(monkeypatch):
    cfg = config_for("dfly", dfly_num_hidden_layers=2, dfly_target_kv_layers=(0, 1), dfly_target_index_layer=(0, 1))
    contexts, table, caches = context_fixture(cfg, 2)
    view = make_view(make_state(cfg, b=2, ctx=3), 3)
    query = view.state.cache_seqlens[:, None] + torch.arange(4)
    def gather(kv, index, positions):
        with torch.no_grad(), monkeypatch.context() as patch:
            forbid_host_readback(patch)
            return contexts.target_kv(view, kv_layer=kv, index_layer=index, query_positions=positions)
    with torch.inference_mode():
        first = gather(0, 0, query)
    first_bytes = first.latent.clone()
    gather(1, 1, query)
    torch.testing.assert_close(first.latent, first_bytes, rtol=0, atol=0)
    assert len(contexts._target_kv_tables) == 1
    pointers = {k: v.data_ptr() for k, v in contexts._target_kv_buffers.items()}
    # Different index selections for the same KV layer must not overwrite a
    # context that an earlier draft layer has not consumed yet.
    contexts.committed_topk[1].fill_(1)
    gather(0, 1, query)
    torch.testing.assert_close(first.latent, first_bytes, rtol=0, atol=0)
    table[:, 0] = torch.tensor([0, 3], dtype=torch.int32)
    current = gather(0, 0, query.clone())
    assert contexts._target_kv_buffers[0, 0].data_ptr() == pointers[0, 0]
    keys = contexts.committed_topk[0].long().sort(-1).values
    valid = (keys >= 0) & (keys < 3)
    valid[:, 1:] &= keys[:, 1:] != keys[:, :-1]
    expected = torch.zeros_like(contexts._target_kv_buffers[0, 0])
    for b in range(2):
        for t in range(keys.shape[1]):
            if valid[b, t]:
                expected[b, t] = caches[0][table[1 - b, 0], keys[b, t], 0]
    torch.testing.assert_close(current.latent, expected[..., :cfg.kv_lora_rank], rtol=0, atol=0)
    torch.testing.assert_close(current.rope, expected[..., cfg.kv_lora_rank:], rtol=0, atol=0)
    assert torch.equal(current.mask, valid[:, None].expand(-1, 4, -1))
    contexts.bind_rows([], [], torch.device("cpu"))
    assert contexts._target_kv_query is None
    assert contexts._target_kv_tables == contexts._target_kv_buffers == {}


def test_target_kv_ignores_unmapped_pages_for_all_invalid_selection(monkeypatch):
    cfg = config_for("dfly", dfly_num_hidden_layers=1, dfly_target_kv_layers=(0,), dfly_target_index_layer=(0,))
    contexts, table, _ = context_fixture(cfg, 1)
    contexts.committed_topk[0].fill_(-1)
    table.fill_(999)
    view = make_view(make_state(cfg, b=1, ctx=3), 3)
    positions = torch.arange(4)[None] + 3
    with torch.no_grad(), monkeypatch.context() as patch:
        forbid_host_readback(patch)
        result = contexts.target_kv(view, kv_layer=0, index_layer=0, query_positions=positions)
    assert not result.mask.any()
    assert not result.latent.any()
    assert not result.rope.any()


def _flash_fp8_context_fixture(batch):
    from batchgen.contracts.kv_profile import FP8_DS_MLA_BYTES_PER_TOKEN
    from batchgen.models.hy.hy_v4_flash.serving_attn import _pack_fp8_ds_mla
    from batchgen.models.hy.hy_v4_flash.serving_dfly import HyV4FlashDflySpec

    layers = HyV4FlashDflySpec.target_kv_layers
    dsa = "deepseek_sparse_attention"
    cfg = NS(
        model_type="hy_v4_flash",
        index_topk=2048,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        num_hidden_layers=42,
        rms_norm_eps=1e-5,
        index_head_dim=128,
        layer_types=[dsa if i in HyV4FlashDflySpec.dsa_layer_indices else "sliding_attention"
                     for i in range(42)],
        rope_parameters={dsa: {"rope_theta": 1e7}},
        compressed_indexer={"compress_ratio": 4},
        dfly_config=dict(dfly_block_size=6, dfly_num_hidden_layers=5,
                         dfly_target_kv_layers=list(layers), dfly_target_index_layer=list(layers)),
    )
    table = torch.tensor([[2, 0], [1, 3]], dtype=torch.int32)
    slots = torch.tensor([1, 0][:batch], dtype=torch.int32)
    rng = torch.Generator().manual_seed(91)
    raw_caches = {}
    packed_caches = {}
    for layer in layers:
        raw = torch.randn(4 * 64, 576, generator=rng, dtype=torch.bfloat16)
        raw[0, :128] = 0
        raw[65, 128:512:128] = torch.tensor([7.0, -14.0, 28.0], dtype=torch.bfloat16)
        packed = _pack_fp8_ds_mla(raw).reshape(4, 64, 1, FP8_DS_MLA_BYTES_PER_TOKEN)
        # Poison page 0 token 0 (slot 0) with NaN bytes to verify invalid slots never leak.
        packed[0, 0, 0, :].fill_(0xFF)
        raw_caches[layer] = raw.reshape(4, 64, 1, 576)
        packed_caches[layer] = packed
    primary = NS(
        config=NS(page_size_tokens=64, kv_dtype=torch.uint8, k_head_dim=FP8_DS_MLA_BYTES_PER_TOKEN),
        page_table_slot_index_tensor=slots,
        get_layer_kv_with_page_table=lambda layer: (packed_caches[layer], None, table),
    )
    contexts = ServingVerifyContexts(
        model=NS(config=cfg), model_name="tencent/Hy4-flash-FP8",
        primary=primary, auxiliary=None, capture=None, max_seqlen=128,
    )
    for index in layers:
        contexts.committed_topk[index] = torch.tensor(
            [[2, 0, 2, -1, 70], [1, -1, 0, 1, 71]][:batch], dtype=torch.int32,
        )
    return contexts, table, raw_caches, packed_caches, cfg


def _ref_unpack_row(packed_row):
    codes = packed_row[:512].contiguous().view(torch.float8_e4m3fn).float().reshape(4, 128)
    scales = packed_row[512:528].contiguous().view(torch.float32)
    latent = (codes * scales[:, None]).to(torch.bfloat16).reshape(512)
    rope = packed_row[528:].contiguous().view(torch.bfloat16)
    return latent, rope


def test_target_kv_fp8_ds_mla_unpack_exact_and_reuses_workspace(monkeypatch):
    contexts, table, raw_caches, packed_caches, cfg = _flash_fp8_context_fixture(2)
    view = NS(
        state=NS(cache_seqlens=torch.tensor([3, 3], dtype=torch.int32)),
        draft_k=5,
    )
    query = view.state.cache_seqlens[:, None] + torch.arange(6)

    def no_construction(*a, **kw):
        raise AssertionError("target_kv constructed a tensor from host data")

    with torch.inference_mode(), monkeypatch.context() as patch:
        forbid_host_readback(patch)
        patch.setattr(torch, "tensor", no_construction)
        first = contexts.target_kv(view, kv_layer=25, index_layer=25, query_positions=query)
        second = contexts.target_kv(view, kv_layer=29, index_layer=29, query_positions=query)
    first_ptr = contexts._target_kv_buffers[25, 25].data_ptr()
    assert first.latent.dtype == torch.bfloat16 and first.rope.dtype == torch.bfloat16
    assert first.latent.shape == (2, 5, 512) and first.rope.shape == (2, 5, 64)
    assert second.latent.data_ptr() != first.latent.data_ptr()

    keys = contexts.committed_topk[25].long().sort(-1).values
    valid = (keys >= 0) & (keys < 3)
    valid[:, 1:] &= keys[:, 1:] != keys[:, :-1]
    for b in range(2):
        for t in range(keys.shape[1]):
            if valid[b, t]:
                page = int(table[1 - b, 0])
                tok = int(keys[b, t])
                exp_latent, exp_rope = _ref_unpack_row(packed_caches[25][page, tok, 0])
                torch.testing.assert_close(first.latent[b, t], exp_latent, rtol=0, atol=0)
                assert torch.equal(first.rope[b, t].view(torch.uint8), raw_caches[25][page, tok, 0, 512:].view(torch.uint8))
                assert torch.equal(first.rope[b, t].view(torch.uint8), exp_rope.view(torch.uint8))
            else:
                assert torch.equal(first.latent[b, t], torch.zeros(512, dtype=torch.bfloat16))
                assert torch.equal(first.rope[b, t], torch.zeros(64, dtype=torch.bfloat16))
    assert torch.equal(first.mask, valid[:, None].expand(-1, 6, -1))

    # Next proposal reuses the workspace in-place.
    next_result = contexts.target_kv(view, kv_layer=25, index_layer=25, query_positions=query.clone())
    assert contexts._target_kv_buffers[25, 25].data_ptr() == first_ptr
    torch.testing.assert_close(next_result.latent, first.latent, rtol=0, atol=0)

    # All-invalid selection returns all zeros even with NaN-poisoned page 0 slot 0.
    contexts.committed_topk[25].fill_(-1)
    empty = contexts.target_kv(view, kv_layer=25, index_layer=25, query_positions=query.clone())
    assert not empty.mask.any()
    assert torch.equal(empty.latent, torch.zeros_like(empty.latent))
    assert torch.equal(empty.rope, torch.zeros_like(empty.rope))


def test_target_kv_non_flash_refuses_uint8_cache():
    cfg = config_for("dfly", dfly_num_hidden_layers=1, dfly_target_kv_layers=(0,), dfly_target_index_layer=(0,))
    contexts, table, _ = context_fixture(cfg, 1)
    packed = torch.zeros((4, 64, 1, 656), dtype=torch.uint8)
    contexts.primary.get_layer_kv_with_page_table = lambda layer: (packed, None, table)
    view = make_view(make_state(cfg, b=1, ctx=3), 3)
    positions = torch.arange(4)[None] + 3
    with pytest.raises(ValueError, match="HY4-Flash"):
        contexts.target_kv(view, kv_layer=0, index_layer=0, query_positions=positions)
