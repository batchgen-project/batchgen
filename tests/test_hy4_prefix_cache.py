"""CPU unit tests for HY4-A49B in-wave and cross-wave prefix-cache pooling."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from batchgen.models.hy.hy_v4.config import HyV4Config
from batchgen.models.hy.hy_v4.model import (
    HyV4IndexerProjections,
    HyV4IndexerSelection,
    HyV4MLA,
    HyV4RotaryEmbedding,
)
from batchgen.models.hy.hy_v4.serving_indexer import (
    build_hy4_pool_prefill,
    dense_pool_causal_slots,
    map_topk_to_pool_slots_,
)
from batchgen.models.hy.hy_v4.wrappers import HyV4AttnWrapper
from batchgen.models.wrappers import AttnWrapperBase
from batchgen.models.wrappers import phase_state as ps_mod


def _mini_hy4_config() -> HyV4Config:
    return HyV4Config(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=4,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        compressed_kv_dim=24,
        v_head_dim=8,
        index_n_heads=2,
        index_head_dim=16,
        index_topk=8,
        indexer_types=["full", "shared", "full"],
        first_k_dense_replace=1,
        intermediate_size=32,
        moe_intermediate_size=32,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        enable_ihc=True,
        hc_mult=4,
        quantization="bf16",
    )


def _build_attn_wrapper(cfg: HyV4Config, layer_idx: int) -> HyV4AttnWrapper:
    mla = HyV4MLA(cfg, layer_idx=layer_idx).to(torch.float32)
    mla.rotary_emb = HyV4RotaryEmbedding(
        cfg.qk_rope_head_dim, cfg.max_position_embeddings, base=cfg.rope_theta
    )
    if cfg.indexer_types[layer_idx] == "full":
        mla.indexer = HyV4IndexerProjections(cfg).to(torch.float32)
    else:
        mla.indexer = None
    wrapper = HyV4AttnWrapper(
        mla,
        layer_idx=layer_idx,
        core_engine=SimpleNamespace(),
        engine_config=SimpleNamespace(),
        model_config=cfg,
        persistent=True,
    )
    wrapper.serving_fast_path = True
    return wrapper


def _cpu_sparse_mla_ref(q_pe, q_latent, flat_kv, token_rows, lengths, softmax_scale, *, return_lse=False):
    """Exact CPU reference matching sparse_mla_prefill contract."""
    n, _, h, lora = q_latent.shape
    q_full = torch.cat([q_latent.squeeze(1), q_pe.squeeze(1)], dim=-1).float()  # [N, H, D]
    flat_f = flat_kv.float()
    out = torch.zeros((n, 1, h, lora), dtype=q_latent.dtype)
    lse = torch.zeros((n, h, 1), dtype=torch.float32)
    for i in range(n):
        k_len = int(lengths[i].item())
        rows = token_rows[i, :k_len].long()
        kv_i = flat_f[rows]  # [K, D]
        scores = torch.einsum("hd,kd->hk", q_full[i], kv_i) * float(softmax_scale)
        lse_i = torch.logsumexp(scores, dim=-1)  # [H]
        probs = torch.softmax(scores, dim=-1)
        out_i = torch.einsum("hk,kl->hl", probs, kv_i[:, :lora]).to(q_latent.dtype)
        out[i, 0] = out_i
        lse[i, :, 0] = lse_i
    if return_lse:
        return out, lse
    return out


def test_full_only_materialize_index_keys_contract():
    cfg = _mini_hy4_config()
    w0 = _build_attn_wrapper(cfg, 0)
    w1 = _build_attn_wrapper(cfg, 1)
    w2 = _build_attn_wrapper(cfg, 2)

    assert hasattr(w0, "materialize_pool_segment")
    assert hasattr(w1, "materialize_pool_segment")
    assert hasattr(w2, "materialize_pool_segment")
    assert hasattr(w0, "materialize_pool_segment_index_keys")
    assert not hasattr(w1, "materialize_pool_segment_index_keys")
    assert hasattr(w2, "materialize_pool_segment_index_keys")


def test_build_hy4_pool_prefill_and_dense_causal_slots():
    # Page size 4: row 0 = prefix segment of 4 tokens on page 2 (slots 8..11);
    # row 1 = suffix of 2 tokens on page 5 (slots 20..21) inheriting page 2.
    page_table = torch.tensor([[2, 0], [2, 5]], dtype=torch.int32)
    cache_seqlens = torch.tensor([4, 6], dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 4, 6], dtype=torch.int32)
    position_ids = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int64)
    slots = torch.tensor([8, 9, 10, 11, 20, 21], dtype=torch.int64)

    ctx = build_hy4_pool_prefill(
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        position_ids=position_ids,
        slots=slots,
        page_tokens=4,
        max_cache_seqlen=6,
    )
    assert ctx.key_slots.tolist() == [8, 9, 10, 11, 8, 9, 10, 11, 20, 21]
    assert ctx.causal_starts.tolist() == [0, 0, 0, 0, 4, 4]
    assert ctx.causal_ends.tolist() == [1, 2, 3, 4, 9, 10]
    assert ctx.causal_lengths.tolist() == [1, 2, 3, 4, 5, 6]

    dense = dense_pool_causal_slots(ctx)
    assert dense.shape == (6, 128)
    assert dense[0, :6].tolist() == [8, -1, -1, -1, -1, -1]
    assert dense[3, :6].tolist() == [8, 9, 10, 11, -1, -1]
    assert dense[4, :6].tolist() == [8, 9, 10, 11, 20, -1]
    assert dense[5, :6].tolist() == [8, 9, 10, 11, 20, 21]
    assert (dense[:, 6:] == -1).all()

    # Verify map_topk_to_pool_slots_ preserves -1 and maps valid offsets.
    topk = torch.tensor([[0, 2, -1], [4, 8, 9]], dtype=torch.int32)
    map_topk_to_pool_slots_(topk, ctx.key_slots)
    assert topk.tolist() == [[8, 10, -1], [8, 20, 21]]


@pytest.mark.parametrize("length,width", [(7, 128), (128, 128), (130, 256)])
def test_short_pooled_topk_reaches_blackwell_and_preserves_host_selections(monkeypatch, length, width):
    from contextlib import contextmanager
    from batchgen.ops.attention.mla import sparse_dispatch
    from batchgen.models.hy.hy_v4 import serving_indexer
    from batchgen.worker.spec_tap_store import SpecHiddenTapStore

    def forbid_cuda(*args, **kwargs):
        pytest.fail("pooled prefill regression must run entirely on CPU")

    monkeypatch.setattr(torch.cuda, "_lazy_init", forbid_cuda)
    # Noncontiguous physical slots exercise the inverse mapping at capture.
    slots = torch.arange(length - 1, -1, -1, dtype=torch.int64) * 2
    lengths = torch.arange(1, length + 1, dtype=torch.int32)
    ctx = serving_indexer.HyV4PoolPrefill(
        slots=slots, key_slots=slots, causal_starts=torch.zeros_like(lengths),
        causal_ends=lengths.clone(), causal_lengths=lengths.clone(), max_cache_seqlen=length)
    hidden = torch.zeros(length, 4)
    monkeypatch.setattr(serving_indexer, "compute_prefill_index_keys_bf16", lambda *args: hidden)
    _, topk = serving_indexer.prefill_pooled_index_keys_and_topk(
        None, hidden, hidden, None, None, indexer_flat=torch.empty(length * 2, 4),
        pool_ctx=ctx, index_topk=2048)
    assert topk.shape == (length, width) and topk.dtype == torch.int32
    expected = torch.full_like(topk, -1)
    for row in range(length):
        expected[row, :row + 1] = slots[:row + 1].int()
    torch.testing.assert_close(topk, expected)
    torch.testing.assert_close(ctx.causal_lengths, lengths)
    torch.testing.assert_close(dense_pool_causal_slots(ctx, rows_per_step=2), expected)
    calls = []

    def kernel(query, keys, indices, scale, *, d_v, topk_length, **kwargs):
        calls.append(True)
        torch.testing.assert_close(indices[:, 0], expected)
        torch.testing.assert_close(topk_length, lengths)
        return query.new_zeros((length, query.shape[1], d_v)), None, None

    monkeypatch.setitem(sys.modules, "flash_mla", SimpleNamespace(flash_mla_sparse_fwd=kernel))
    sparse_dispatch._flashmla_sparse_prefill(
        torch.zeros(length, 1, 2, 64), torch.zeros(length, 1, 2, 512),
        torch.zeros(length * 2, 576), topk, ctx.causal_lengths, 0.125)
    assert calls == [True]  # The real dispatch shape/alignment checks passed.

    class Taps(dict):
        pass

    taps = Taps({77: hidden})
    taps.selections = {77: (topk, ctx.key_slots, ctx.causal_starts)}

    @contextmanager
    def capture(*args):
        yield taps

    store = SpecHiddenTapStore((77,))
    with store.prefill_capture(SimpleNamespace(config=SimpleNamespace(index_topk=2048)),
                              capture, [("prompt", 0, length, 0)], torch.arange(length)):
        pass
    selected = store.entries["prompt"].selections[77]
    assert selected.shape == (length, 2048)
    for row in range(length):
        assert selected[row, :row + 1].tolist() == list(range(row + 1))
        assert (selected[row, row + 1:] == -1).all()


def test_pooled_prefix_suffix_matches_unpooled_full_prompt_and_offloads_ranges():
    torch.manual_seed(7)
    cfg = _mini_hy4_config()
    w0 = _build_attn_wrapper(cfg, 0)  # full
    w1 = _build_attn_wrapper(cfg, 1)  # shared

    # Shared prefix of 4 tokens + two distinct 2-token suffixes (all <= index_topk=8).
    x_prefix = torch.randn(4, cfg.hidden_size)
    x_suf_a = torch.randn(2, cfg.hidden_size)
    x_suf_b = torch.randn(2, cfg.hidden_size)

    full_a = torch.cat([x_prefix, x_suf_a], dim=0)
    full_b = torch.cat([x_prefix, x_suf_b], dim=0)
    pos_full = torch.arange(6, dtype=torch.int64)

    # Reference unpooled output through sparse_mla_prefill on full_a and full_b.
    def _run_unpooled(x_seq):
        from batchgen.models.hy.hy_v4.serving_attn import prefill_sparse_mla, project_mla_2d
        from batchgen.models.hy.hy_v4.serving_indexer import ensure_rotary_tables

        cos_c, sin_c = ensure_rotary_tables(w0.module.rotary_emb, 64, x_seq.device)
        cos = cos_c.index_select(0, pos_full)
        sin = sin_c.index_select(0, pos_full)
        causal_lens = pos_full.to(torch.int32) + 1
        topk_full = torch.full((6, 6), -1, dtype=torch.int32)
        for i in range(6):
            topk_full[i, : i + 1] = torch.arange(i + 1, dtype=torch.int32)
        outs = []
        for w in (w0, w1):
            _, q_nope, q_rope, new_kv = project_mla_2d(w.module, x_seq, cos, sin)
            outs.append(
                prefill_sparse_mla(w.module, x_seq, q_nope, q_rope, new_kv, topk_full, causal_lens)
            )
        return outs

    # Fake host views recording range offloads.
    primary_calls = []
    aux_calls = []

    class _FakeHostView:
        def __init__(self, sink, *, is_page_split=False):
            self.sink = sink
            self.is_page_split = is_page_split

        def async_offload_layer_kv_range_to_host(self, **kwargs):
            self.sink.append(kwargs)
            return SimpleNamespace(wait=lambda: None)

    primary_view = _FakeHostView(primary_calls, is_page_split=False)
    aux_view = _FakeHostView(aux_calls, is_page_split=True)

    # Pool with 4 pages of 4 tokens: page 1 = prefix (slots 4..7),
    # page 2 = suffix A (slots 8..11, uses 8..9), page 3 = suffix B (slots 12..15, uses 12..13).
    pool = SimpleNamespace(
        page_tokens=4,
        k=torch.zeros(3, 4, 4, 1, cfg.compressed_kv_dim, dtype=torch.float32),
        indexer=torch.zeros(2, 4, 4, 1, cfg.index_head_dim, dtype=torch.float32),
        indexer_row={0: 0, 2: 1},
    )

    def _fake_quant(k):
        return k.to(torch.float8_e4m3fn), torch.ones(k.shape[:-1], dtype=torch.float32)

    quant_mod = types.ModuleType("batchgen_kernels.attention.dsa.indexer_k_quant")
    quant_mod.quantize_indexer_k_fp8 = _fake_quant
    dsa_pkg = types.ModuleType("batchgen_kernels.attention.dsa")
    dsa_pkg.indexer_k_quant = quant_mod

    with (
        patch("batchgen.models.hy.hy_v4.serving_attn.sparse_mla_prefill", _cpu_sparse_mla_ref),
        pytest.MonkeyPatch.context() as modules,
    ):
        # Restore only these stubs, keeping any lazily imported PyTorch modules.
        # patch.dict(sys.modules) unloads them but leaves native op registrations.
        modules.setitem(sys.modules, "batchgen_kernels.attention.dsa", dsa_pkg)
        modules.setitem(sys.modules, "batchgen_kernels.attention.dsa.indexer_k_quant", quant_mod)
        ref_a_l0, ref_a_l1 = _run_unpooled(full_a)
        ref_b_l0, ref_b_l1 = _run_unpooled(full_b)

        # Chunk 1: compute prefix segment once (row 0, host_sid=-1, start=0).
        chunk1_batch = SimpleNamespace(
            page_table=torch.tensor([[1]], dtype=torch.int32),
            cache_seqlens=torch.tensor([4], dtype=torch.int32),
            cu_seqlens_q=torch.tensor([0, 4], dtype=torch.int32),
            slots=torch.tensor([4, 5, 6, 7], dtype=torch.int64),
            max_cache_seqlen=4,
            row_bounds=(0, 4),
            items=(SimpleNamespace(kind="segment"),),
        )
        ps_mod.bind_phase(AttnWrapperBase, phase="prefill")
        ps_mod.bind_decode_entry(
            AttnWrapperBase,
            host_paged_kv_worker_view=primary_view,
            host_paged_kv_worker_view_aux=aux_view,
        )
        ps_mod.bind_prepack(AttnWrapperBase, prepack_mode=True)
        ps_mod.bind_step(
            AttnWrapperBase,
            position_ids=torch.tensor([0, 1, 2, 3], dtype=torch.int64),
            cur_batch=[-1],
        )
        ps_mod.bind_prefill_pool(
            AttnWrapperBase,
            prefill_pool=pool,
            prefill_pool_batch=chunk1_batch,
            prefill_pool_row_starts=[0],
            prefill_pool_offload_recorder=None,
        )
        sel1 = HyV4IndexerSelection()
        p_out0, _, _ = w0(x_prefix.unsqueeze(0), indexer_selection=sel1)
        p_out1, _, _ = w1(x_prefix.unsqueeze(0), indexer_selection=sel1)

        # Chunk 2: compute both suffixes A and B attending over cached page 1.
        chunk2_batch = SimpleNamespace(
            page_table=torch.tensor([[1, 2], [1, 3]], dtype=torch.int32),
            cache_seqlens=torch.tensor([6, 6], dtype=torch.int32),
            cu_seqlens_q=torch.tensor([0, 2, 4], dtype=torch.int32),
            slots=torch.tensor([8, 9, 12, 13], dtype=torch.int64),
            max_cache_seqlen=6,
            row_bounds=(0, 2, 4),
            items=(SimpleNamespace(kind="tail"), SimpleNamespace(kind="tail")),
        )
        ps_mod.bind_step(
            AttnWrapperBase,
            position_ids=torch.tensor([4, 5, 4, 5], dtype=torch.int64),
            cur_batch=[101, 102],
        )
        ps_mod.bind_prefill_pool(
            AttnWrapperBase,
            prefill_pool=pool,
            prefill_pool_batch=chunk2_batch,
            prefill_pool_row_starts=[4, 4],
            prefill_pool_offload_recorder=None,
        )
        sel2 = HyV4IndexerSelection()
        s_in = torch.cat([x_suf_a, x_suf_b], dim=0).unsqueeze(0)
        s_out0, _, _ = w0(s_in, indexer_selection=sel2)
        s_out1, _, _ = w1(s_in, indexer_selection=sel2)

        # Verify exact numerical equivalence between pooled and unpooled paths.
        torch.testing.assert_close(p_out0[0], ref_a_l0[:4], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(p_out1[0], ref_a_l1[:4], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(s_out0[0, :2], ref_a_l0[4:], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(s_out1[0, :2], ref_a_l1[4:], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(s_out0[0, 2:], ref_b_l0[4:], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(s_out1[0, 2:], ref_b_l1[4:], atol=1e-5, rtol=1e-5)

        # Verify offload range destinations:
        # Chunk 1 offloaded seg -1 at start=0 (4 tokens) on both layers (primary) and layer 0 only (aux).
        # Chunk 2 offloaded seq 101 and 102 at start=4 (2 tokens each).
        assert [(c["layer_idx"], c["sequence_ids"], c["raw_start_positions"], c["token_counts"]) for c in primary_calls] == [
            (0, [-1], [0], [4]),
            (1, [-1], [0], [4]),
            (0, [101], [4], [2]),
            (0, [102], [4], [2]),
            (1, [101], [4], [2]),
            (1, [102], [4], [2]),
        ]
        assert [(c["layer_idx"], c["sequence_ids"], c["raw_start_positions"], c["token_counts"]) for c in aux_calls] == [
            (0, [-1], [0], [4]),
            (0, [101], [4], [2]),
            (0, [102], [4], [2]),
        ]

        # Verify cross-wave materialization writes exact latent & index keys into slots.
        latent_slab = torch.randn(4, cfg.compressed_kv_dim)
        index_slab = torch.randn(4, cfg.index_head_dim)
        mat_slots = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
        assert w0.materialize_pool_segment(latent=latent_slab, slots=mat_slots) == 4
        assert w0.materialize_pool_segment_index_keys(index_keys=index_slab, slots=mat_slots) == 4
        torch.testing.assert_close(pool.k[0].view(-1, cfg.compressed_kv_dim)[mat_slots], latent_slab)
        torch.testing.assert_close(pool.indexer[0].view(-1, cfg.index_head_dim)[mat_slots], index_slab)

        # Clean up shared phase state.
        ps_mod.bind_prefill_pool(
            AttnWrapperBase,
            prefill_pool=None,
            prefill_pool_batch=None,
            prefill_pool_row_starts=None,
            prefill_pool_offload_recorder=None,
        )
        ps_mod.bind_prepack(AttnWrapperBase, prepack_mode=False)
        ps_mod.bind_phase(AttnWrapperBase, phase=None)
        ps_mod.bind_decode_entry(
            AttnWrapperBase,
            host_paged_kv_worker_view=None,
            host_paged_kv_worker_view_aux=None,
        )
