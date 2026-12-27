"""Flat primary KV contracts, including the actual sparse MLA launch seam."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from batchgen.ops.attention.mla import sparse_dispatch, trtllm_gen_mla
from batchgen.models.moonshotai.kimi_linear import kv_layout
from batchgen.models.moonshotai.kimi_linear.kimi_initializer import (
    KimiLinearInitializer,
)


@pytest.mark.parametrize("major, flat", [(8, False), (9, False), (10, True), (11, True)])
def test_architecture_layout(major, flat):
    assert kv_layout.use_flat_fp8_primary_kv(sm_major=major) is flat
    layout = kv_layout.primary_kv_layout("fp8_e4m3", is_k3=True, sm_major=major)
    assert layout.k_head_dim == (576 if flat else 656)
    assert layout.storage_dtype == ("float8_e4m3fn" if flat else "uint8")
    assert layout.k_format == (None if flat else "fp8-packed-656")
    assert layout.prefill_pool_dtype == "bfloat16"
    assert layout.bytes_per_token == kv_layout.primary_kv_token_bytes("fp8_e4m3", sm_major=major)
    assert kv_layout.primary_kv_token_bytes("bf16", sm_major=major) == 1152


def test_cpu_default_and_explicit_override(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert not kv_layout.use_flat_fp8_primary_kv()
    assert kv_layout.use_flat_fp8_primary_kv(sm_major=10)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_flat_encoding_saturates_nope_and_rope_and_keeps_order(dtype):
    latent = torch.linspace(-1000, 1000, 3 * 576 * 2).to(dtype).view(3, 1152)[:, ::2]
    assert not latent.is_contiguous()
    actual = kv_layout.encode_primary_kv(latent, torch.float8_e4m3fn)
    expected = latent.float().clamp(-448, 448).to(torch.float8_e4m3fn)
    assert actual.shape == (3, 576) and actual.is_contiguous()
    assert actual.element_size() == 1
    assert torch.equal(actual.float(), expected.float())
    assert torch.isfinite(actual.float()).all()
    assert actual.float().min() == -448 and actual.float().max() == 448
    with pytest.raises(ValueError, match="576 channels"):
        kv_layout.encode_primary_kv(latent[:, :512], torch.float8_e4m3fn)


@pytest.mark.parametrize("flat", [False, True])
def test_fused_write_uses_one_launch_with_matching_storage(monkeypatch, flat):
    dtype, width = (torch.float8_e4m3fn, 576) if flat else (torch.uint8, 656)
    calls = []

    class Kernel:
        def __getitem__(self, grid):
            def launch(*args, **kw):
                calls.append((grid, args, kw))
            return launch

    monkeypatch.setattr(kv_layout, "_get_triton_rmsnorm_pack_write_kernel", Kernel)
    raw = torch.zeros(8, 608, dtype=torch.bfloat16)[:, 16:592]
    cache = torch.zeros(2, 64, 1, width, dtype=dtype)
    out = torch.empty(8, 1, 1, width, dtype=dtype)
    result = kv_layout.rmsnorm_pack_fp8_kv_and_write_paged_triton(
        raw, torch.ones(512, dtype=torch.bfloat16), 1e-6,
        k_cache=cache, page_table=torch.zeros(8, 2, dtype=torch.int32),
        slot_indices=torch.arange(8, dtype=torch.int32),
        token_indices=torch.zeros(8, dtype=torch.int32), page_size_tokens=64,
        num_valid_tokens=torch.tensor([7], dtype=torch.int32), k_out=out,
    )
    assert result is out
    assert len(calls) == 1
    grid, args, kw = calls[0]
    assert grid == (8,) and kw["FLAT_FP8"] is flat
    assert args[2].dtype == args[3].dtype == dtype
    assert args[2].shape == (8, width) and args[3].shape == (2, 64, width)
    assert args[2].data_ptr() == out.data_ptr()
    assert args[0].stride(0) == 608


@pytest.fixture
def trtllm_reference(monkeypatch):
    calls = []
    module = ModuleType("flashinfer.mla")

    def decode(**kw):
        calls.append(kw)
        q, cache, table, lens = (kw[k] for k in ("query", "kv_cache", "block_tables", "seq_lens"))
        assert q.dtype == cache.dtype == torch.float8_e4m3fn
        assert cache.shape == (4, 64, 576)
        assert kw["bmm1_scale"] == 0.125 and kw["bmm2_scale"] == 1.0
        assert kw["backend"] == "trtllm-gen"
        assert kw["sparse_mla_top_k"] == kw["max_seq_len"] == table.shape[-1]
        out = torch.empty(*q.shape[:-1], 512, dtype=torch.bfloat16)
        lse = torch.empty(q.shape[:-1], dtype=torch.float32)
        for row in range(q.shape[0]):
            ids = table[row, 0, :int(lens[row])].long()
            assert (ids >= 0).all() and (ids < 256).all()
            latent = cache.reshape(-1, 576).float()[ids]
            score = q[row, 0].float() @ latent.T * kw["bmm1_scale"]
            out[row, 0] = (score.softmax(-1) @ latent[:, :512]).bfloat16()
            lse[row, 0] = score.logsumexp(-1)
        if kw.get("return_lse"):
            assert kw["return_lse_base"] == "basee"
            return out, lse
        return out

    module.trtllm_batch_decode_with_kv_cache_mla = decode
    monkeypatch.setitem(sys.modules, "flashinfer.mla", module)
    monkeypatch.setattr(trtllm_gen_mla, "_FI_WORKSPACES", {})
    monkeypatch.setattr(trtllm_gen_mla, "_FI_WORKSPACE_BYTES", 64)
    monkeypatch.setattr(sparse_dispatch, "_BACKEND", "blackwell")
    return calls


@pytest.mark.parametrize("heads, topk", [(12, 2048), (96, 256)])
@pytest.mark.parametrize("return_lse", [False, True])
def test_flat_sparse_decode_quantization_heads_and_empty_rows(trtllm_reference, heads, topk, return_lse):
    generator = torch.Generator().manual_seed(31)
    query = torch.randn(3, 1, heads, 576, generator=generator).bfloat16()
    cache = torch.randn(4, 64, 1, 576, generator=generator).to(torch.float8_e4m3fn)
    table = torch.full((3, topk), -1, dtype=torch.int32)
    table[0, :3] = torch.tensor([129, 64, 2])
    table[2, 0] = 193
    lengths = torch.tensor([3, 0, 1], dtype=torch.int32)
    result = sparse_dispatch.sparse_mla_decode(
        query[..., 512:], query[..., :512], cache, table, lengths, 0.125,
        return_lse=return_lse,
    )
    out, lse = result if return_lse else (result, None)
    assert out.shape == (3, 1, heads, 512) and out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    (launch,) = trtllm_reference
    assert launch["query"].shape[2] == (128 if heads == 96 else heads)
    assert launch["query"].is_contiguous()
    assert not launch["query"][:, :, heads:].float().count_nonzero()
    actual_q = launch["query"][:, :, :heads].float()
    assert torch.equal(actual_q, query.to(torch.float8_e4m3fn).float())
    assert (table[1] == -1).all() and lengths.tolist() == [3, 0, 1]
    for row, ids in [(0, [129, 64, 2]), (2, [193])]:
        values = cache.reshape(-1, 576).float()[ids]
        scores = actual_q[row, 0] @ values.T * 0.125
        reference = (scores.softmax(-1) @ values[:, :512]).bfloat16()
        torch.testing.assert_close(out[row, 0], reference)
        if return_lse:
            torch.testing.assert_close(lse[row, 0], scores.logsumexp(-1))
    if return_lse:
        assert lse.shape == (3, 1, heads) and lse.dtype == torch.float32
        assert (out[1] == 0).all() and torch.isneginf(lse[1]).all()


@pytest.mark.parametrize("major, method", [(9, "_warmup_packed_mla"), (10, "_warmup_flat_mla")])
def test_initializer_selects_storage_backend_without_importing_the_other(monkeypatch, major, method):
    initializer = object.__new__(KimiLinearInitializer)
    initializer.primary_kv_decode_heads = 12
    initializer.global_rank = 0
    initializer.engine_config = SimpleNamespace(Host_Paged_KV_Config=kv_layout.primary_kv_layout(
        "fp8_e4m3", is_k3=True, sm_major=major,
    ))
    calls = []
    monkeypatch.setattr(initializer, "_warmup_packed_mla", lambda: calls.append("_warmup_packed_mla"))
    monkeypatch.setattr(initializer, "_warmup_flat_mla", lambda: calls.append("_warmup_flat_mla"))
    initializer.warmup_primary_kv_decode()
    assert calls == [method]


@pytest.mark.parametrize("major", [9, 10])
def test_prewarm_uses_architecture_storage(monkeypatch, major):
    from batchgen.models.moonshotai.kimi_linear import (
        dsa_prewarm,
        rmsnorm_triton,
        triton_prewarm,
    )

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (major, 0))
    monkeypatch.setattr(dsa_prewarm, "dsa_entries", lambda shapes, device: [])
    monkeypatch.setattr(triton_prewarm, "ROW_COUNTS", (1, 8))
    monkeypatch.setattr(rmsnorm_triton, "triton_rmsnorm_available", lambda: False)
    monkeypatch.setattr(kv_layout, "fuse_q_fp8_and_head_gates_triton", lambda *a, **kw: None)
    monkeypatch.setattr(kv_layout, "fused_sigmoid_mul_triton", lambda *a, **kw: None)
    selected = ModuleType("batchgen_kernels.attention.dsa.selected_page_table")
    selected.transform_selected_positions_out = lambda *a, **kw: None
    monkeypatch.setitem(sys.modules, selected.__name__, selected)
    calls = []
    monkeypatch.setattr(kv_layout, "rmsnorm_pack_fp8_kv_and_write_paged_triton", lambda *a, **kw: calls.append(kw))
    config = SimpleNamespace(dsa=lambda: SimpleNamespace(index_num_heads=32, index_head_dim=128, index_topk=2048))
    deployment = SimpleNamespace(page_size=64, max_model_len=4096, max_decode_rows=8, selected_counts=False)
    entries = triton_prewarm.dsa_prewarm_entries(config, deployment, torch.device("cpu"))
    entries[-1].run()
    assert len(calls) == 12
    assert {call["page_table"].shape[1] for call in calls} == {1, 2, 16}
    assert {call["num_valid_tokens"] is None for call in calls} == {False, True}
    for call in calls:
        expected_dtype = torch.float8_e4m3fn if major >= 10 else torch.uint8
        assert call["k_cache"].dtype == call["k_out"].dtype == expected_dtype
        assert call["k_cache"].shape[-1] == (576 if major >= 10 else 656)


@pytest.mark.parametrize("prepared", ["none", "joined", "split"])
def test_model_dispatch_preserves_fp8_and_lse(trtllm_reference, monkeypatch, prepared):
    from batchgen.models.moonshotai.kimi_linear import dsa_decode

    heads, topk = 12, 2048
    query = torch.ones(3, 1, heads, 576, dtype=torch.bfloat16)
    cache = torch.ones(4, 64, 1, 576, dtype=torch.float8_e4m3fn)
    lengths = torch.tensor([3, 0, 1], dtype=torch.int32)
    combined = []

    def gather(query):
        assert query.dtype == torch.bfloat16
        return query

    def combine(out, lse, step, *, present):
        combined.append((out, lse))
        return out

    shard = SimpleNamespace(gather_query=gather, needs_lse=True, combine=combine)
    module = SimpleNamespace(kv_shard=shard, scaling=0.125)

    def selected(table, lens, top_k, physical, selected_lengths, **kw):
        physical.fill_(-1)
        physical[0, :3] = torch.tensor([129, 64, 2])
        physical[2, 0] = 193
        selected_lengths.copy_(lengths)

    monkeypatch.setattr(dsa_decode, "_selected_positions", lambda: selected)
    kwargs = {}
    if prepared == "joined":
        kwargs["precomputed_query"] = query
    elif prepared == "split":
        kwargs.update(precomputed_q_pe=query[..., 512:], precomputed_q_nope=query[..., :512])
    out = dsa_decode.sparse_mla_attention(
        module, query[..., 512:], query[..., :512], cache,
        torch.zeros(3, 4, dtype=torch.int32), lengths,
        SimpleNamespace(positions=torch.zeros(3, topk, dtype=torch.int32), counts=None, present=None),
        64, SimpleNamespace(local_seqlens=lengths), **kwargs,
    )
    assert out.shape == (3, 1, heads, 512)
    assert out.dtype == torch.bfloat16 and len(combined) == 1
    assert (out[1] == 0).all() and torch.isneginf(combined[0][1][1]).all()


@pytest.mark.parametrize("replicated", [True, False])
def test_dcp_flat_query_keeps_real_counts_and_excludes_safe_empty_rows_by_presence(
    trtllm_reference, monkeypatch, replicated,
):
    from batchgen.ops.attention.mla.context_parallel import KVOwnership
    from batchgen.ops.attention.mla.kv_shard import ContextParallelKV, KVShardSelection
    from batchgen.models.moonshotai.kimi_linear import dsa_decode
    from tests.test_kimi_k31_dsa_decode import transform_ref

    # Rank 7 holds 255/256/256 local keys at the top-k boundary. Row 3
    # holds keys but no winners, row 4 has no keys, and row 5 is padding.
    kv = ContextParallelKV(KVOwnership(8, 64), 7, group=None,
                           replicated_query_heads=96 if replicated else None)
    lengths = torch.tensor([2047, 2048, 2049, 4096, 1, 2048], dtype=torch.int32)
    step = kv.step(lengths)
    positions = torch.full((6, 2048), -1, dtype=torch.int32)
    positions[2, :255] = torch.arange(255, 0, -1)
    counts = torch.tensor([0, 0, 255, 0, 0, 0], dtype=torch.int32)
    present = step.present.clone()
    present[kv.rank, 3] = False
    selection = KVShardSelection(positions, counts, present)
    query = torch.randn(6, 1, 96, 576, generator=torch.Generator().manual_seed(8)).bfloat16()
    packed = query.to(torch.float8_e4m3fn)
    local = query if replicated else query[:, :, -12:]
    local_packed = packed if replicated else packed[:, :, -12:].contiguous()
    cache = torch.ones(4, 64, 1, 576, dtype=packed.dtype)

    def gather(dst, src, group):
        assert not replicated and src.dtype == torch.uint8
        assert torch.equal(src, local_packed.view(torch.uint8))
        dst.view(8, 6, 1, 12, 576).copy_(
            packed.view(torch.uint8).view(6, 1, 8, 12, 576).permute(2, 0, 1, 3, 4)
        )

    def transform(*args, **kwargs):
        assert kwargs["selected_counts"] is counts
        # The selection's presence mask is exact, so empty shards take the
        # safe resident-token-zero form and MLA masks nothing.
        assert kwargs["safe_empty"] is True
        physical, selected = transform_ref(*args, **kwargs)
        assert selected.tolist() == [255, 256, 255, 1, 1, 1]
        assert (physical[3:, 0] == 0).all() and (physical[3:, 1:] == -1).all()

    def combine(out, lse, holders):
        assert holders is present
        assert out.shape == (6, 96, 512) and lse.shape == (6, 96)
        # Unmasked partials of the 128-head padded launch arrive as views; the
        # IPC combine reads strided rows.
        assert out.stride(-1) == 1 and lse.dtype == torch.float32
        assert (out[:3] == 1).all() and torch.isfinite(lse[:3]).all()
        # Rows 3 (keys, no winners) and 4 (no keys) carry unmasked finite
        # partials; the merge excludes them because this rank is absent.
        assert not holders[kv.rank, 3:5].any()
        return out[:, -12:]

    kv._nvlink_workspaces[False] = SimpleNamespace(
        max_batch=6, device=cache.device, num_heads=96, head_dim=512, dcp_push_combine=combine,
    )
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    monkeypatch.setattr(dsa_decode, "_selected_positions", lambda: transform)
    monkeypatch.setattr(torch, "cat", lambda *a, **kw: pytest.fail("unexpected query concat"))
    out = dsa_decode.sparse_mla_attention(
        SimpleNamespace(kv_shard=kv, scaling=0.125), local[..., 512:], local[..., :512],
        cache, torch.arange(8, dtype=torch.int32).expand(6, -1), lengths,
        selection, 64, step, num_valid_tokens=torch.tensor([5], dtype=torch.int32),
        precomputed_query=local_packed,
    )
    assert out.shape == (6, 1, 12, 512)
    (launch,) = trtllm_reference
    assert launch["seq_lens"].tolist() == [255, 256, 255, 1, 1, 1]
    assert (launch["block_tables"][3:, 0, 0] == 0).all()
    assert (launch["block_tables"][3:, 0, 1:] == -1).all()
    assert torch.equal(launch["block_tables"][2, 0, :255], positions[2, :255])
    assert torch.equal(launch["query"][:, :, :96].view(torch.uint8), packed.view(torch.uint8))


def test_model_passes_precomputed_fp8_query_without_split_or_cast(monkeypatch):
    from batchgen.models.moonshotai.kimi_linear import dsa_decode

    query = torch.ones(3, 1, 12, 576, dtype=torch.float8_e4m3fn)
    q_pe = torch.ones(3, 1, 12, 64, dtype=torch.bfloat16)
    q_latent = torch.ones(3, 1, 12, 512, dtype=torch.bfloat16)
    cache = torch.ones(4, 64, 1, 576, dtype=query.dtype)
    lengths = torch.tensor([3, 0, 1], dtype=torch.int32)

    def forbidden(*args, **kwargs):
        raise AssertionError("the joined FP8 query must be consumed directly")

    def selected(table, lens, top_k, physical, selected_lengths, **kwargs):
        assert kwargs["safe_empty"] is True
        physical.fill_(-1)
        physical[:, 0] = 0
        selected_lengths.copy_(lengths.clamp(min=1))

    def decode(pe, latent, blocked, rows, lens, scale, **kwargs):
        assert pe is q_pe and latent is q_latent and blocked is cache
        assert kwargs == {"lengths_are_safe": True, "precomputed_query": query}
        assert lens.tolist() == [3, 1, 1] and rows[1, 0] == 0
        return q_latent

    shard = SimpleNamespace(
        needs_lse=False, gather_query=forbidden,
        combine=lambda out, lse, step, present: out,
    )
    monkeypatch.setattr(dsa_decode, "_selected_positions", lambda: selected)
    monkeypatch.setattr(dsa_decode, "sparse_mla_decode", decode)
    monkeypatch.setattr(torch, "cat", forbidden)
    result = dsa_decode.sparse_mla_attention(
        SimpleNamespace(kv_shard=shard, scaling=0.125), q_pe, q_latent, cache,
        torch.zeros(3, 4, dtype=torch.int32), lengths,
        SimpleNamespace(positions=torch.zeros(3, 2048, dtype=torch.int32),
                        counts=None, present=None),
        64, SimpleNamespace(local_seqlens=lengths), precomputed_query=query,
    )
    assert result is q_latent


@pytest.mark.parametrize("context_parallel", [False, True])
def test_flat_startup_launches_real_head_and_topk_geometry(monkeypatch, context_parallel):
    from batchgen.contracts.parallel_declaration import KV_CONTEXT_PARALLEL

    initializer = object.__new__(KimiLinearInitializer)
    initializer.primary_kv_decode_heads = 96 if context_parallel else 12
    initializer.batchgen_config = SimpleNamespace(dsa=lambda: SimpleNamespace(index_topk=2048))
    initializer.engine_config = SimpleNamespace(
        Host_Paged_KV_Config=kv_layout.primary_kv_layout("fp8_e4m3", is_k3=True, sm_major=10),
        Basic_Config=SimpleNamespace(server_layout=SimpleNamespace(decode=SimpleNamespace(
            attention=SimpleNamespace(kv_shard=KV_CONTEXT_PARALLEL if context_parallel else "replicated", group_size=8),
        ))),
    )
    zeros, ones = torch.zeros, torch.ones
    monkeypatch.setattr(torch, "zeros", lambda *a, **kw: zeros(*a, **dict(kw, device="cpu")))
    monkeypatch.setattr(torch, "ones", lambda *a, **kw: ones(*a, **dict(kw, device="cpu")))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    calls = []
    monkeypatch.setattr(trtllm_gen_mla, "trtllm_gen_mla_decode", lambda *a, **kw: calls.append((a, kw)))
    initializer._warmup_flat_mla()
    assert len(calls) == 1
    (query, cache, table, lengths), kw = calls[0]
    assert query.dtype == cache.dtype == torch.float8_e4m3fn
    assert query.shape == (1, 1, initializer.primary_kv_decode_heads, 576)
    assert cache.shape == (1, 64, 1, 576)
    assert table.shape == (1, 1, 256 if context_parallel else 2048)
    assert kw["sparse_top_k"] == table.shape[-1] and kw["return_lse"] is context_parallel
    assert lengths.tolist() == [1]


def test_short_eager_flat_rows_use_sparse_decode(trtllm_reference, monkeypatch):
    from batchgen.ops.attention.mla.kv_shard import ReplicatedKV
    from batchgen.models.moonshotai.kimi_linear import dsa_decode

    batch = 3
    lengths = torch.tensor([3, 1, 2], dtype=torch.int32)
    cache = torch.ones(4, 64, 1, 576, dtype=torch.float8_e4m3fn)
    table = torch.zeros(batch, 1, dtype=torch.int32)
    query = torch.ones(batch, 12, 576, dtype=torch.bfloat16)
    latent = torch.full((batch, 1, 576), 500, dtype=torch.bfloat16)
    writes = []
    primary = SimpleNamespace(
        config=SimpleNamespace(kv_dtype=torch.float8_e4m3fn, page_size_tokens=64),
        device=torch.device("cpu"),
        get_layer_kv_with_page_table=lambda **kw: (cache, None, table),
        update_layer_decode_new_token=lambda **kw: writes.append(kw),
    )
    aux = SimpleNamespace(device=torch.device("cpu"),
                          _gpu_page_table_manager=SimpleNamespace(seq_id_to_slot={1: 0, 2: 1, 3: 2}))
    module = SimpleNamespace(indexer=SimpleNamespace(index_topk=2048), kv_shard=ReplicatedKV(), scaling=0.125)
    monkeypatch.setattr(dsa_decode, "write_decode_index_keys", lambda *a: (None, None))
    monkeypatch.setattr(dsa_decode, "_project", lambda *a: (None, query[..., :512], query[..., 512:], latent))
    monkeypatch.setattr(dsa_decode, "_absorb", lambda module, q: (q, None))
    monkeypatch.setattr(dsa_decode, "_finish", lambda module, out, *a: out.flatten(2))
    monkeypatch.setattr(dsa_decode, "mla_decoding_nope_with_pagekv", lambda *a: pytest.fail("dense FP8 path"))

    def selected(table, lens, top_k, physical, selected_lengths, **kw):
        physical.fill_(0)
        selected_lengths.copy_(lengths)

    monkeypatch.setattr(dsa_decode, "_selected_positions", lambda: selected)
    result = dsa_decode.dsa_decode_forward(
        module, torch.zeros(batch, 1, 8, dtype=torch.bfloat16), (lengths - 1)[:, None],
        lengths, 3, primary, aux, 0, [1, 2, 3],
    )
    assert result.mode == "sparse" and result.k_tensor.shape == (batch, 1, 1, 576)
    assert result.k_tensor.dtype == torch.float8_e4m3fn
    assert (result.k_tensor.float() == 448).all()
    assert len(writes) == 1 and writes[0]["k_tensor"] is result.k_tensor
    assert len(trtllm_reference) == 1


def test_raw_projection_defers_norm_to_the_fused_writer():
    from batchgen.models.moonshotai.kimi_linear.serving_modules import _project

    def unexpected_norm(raw):
        pytest.fail("raw projection must leave RMSNorm to the fused writer")

    module = SimpleNamespace(
        q_lora_rank=None, num_heads=12, q_head_dim=128, qk_nope_head_dim=64,
        qk_rope_head_dim=64, kv_lora_rank=512,
        q_proj=torch.nn.Linear(8, 12 * 128, bias=False, dtype=torch.bfloat16),
        kv_a_proj_with_mqa=torch.nn.Linear(8, 576, bias=False, dtype=torch.bfloat16),
        kv_a_layernorm=unexpected_norm,
    )
    hidden = torch.ones(3, 8, dtype=torch.bfloat16)
    _, q_nope, q_pe, raw = _project(module, hidden, normalize_kv=False)
    assert q_nope.shape == q_pe.shape == (3, 12, 64)
    torch.testing.assert_close(raw, module.kv_a_proj_with_mqa(hidden).view(3, 1, 576))


@pytest.mark.parametrize("dtype, width", [(torch.uint8, 656), (torch.float8_e4m3fn, 576)])
def test_empty_fused_writer_and_mismatched_staging(monkeypatch, dtype, width):
    monkeypatch.setattr(kv_layout, "_get_triton_rmsnorm_pack_write_kernel",
                        lambda: pytest.fail("empty write must not launch"))
    kwargs = dict(
        k_cache=torch.zeros(1, 64, 1, width, dtype=dtype),
        page_table=torch.zeros(0, 1, dtype=torch.int32),
        slot_indices=torch.zeros(0, dtype=torch.int32),
        token_indices=torch.zeros(0, dtype=torch.int32), page_size_tokens=64,
    )
    raw, weight = torch.empty(0, 576, dtype=torch.bfloat16), torch.ones(512, dtype=torch.bfloat16)
    result = kv_layout.rmsnorm_pack_fp8_kv_and_write_paged_triton(raw, weight, 1e-6, **kwargs)
    assert result.shape == (0, 1, 1, width) and result.dtype == dtype
    with pytest.raises(ValueError, match="k_out must match"):
        kv_layout.rmsnorm_pack_fp8_kv_and_write_paged_triton(
            raw, weight, 1e-6, k_out=torch.empty(0, 1, 1, width, dtype=torch.bfloat16), **kwargs,
        )


@pytest.mark.parametrize("major", [10, 12])
def test_sm100_or_newer_decode_backends(monkeypatch, major):
    from batchgen.ops.attention.mla import paged_decode

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (major, 0))
    monkeypatch.setattr(paged_decode, "_BACKEND", None)
    monkeypatch.setattr(sparse_dispatch, "_BACKEND", None)
    assert paged_decode.graph_capturable() and sparse_dispatch.graph_capturable()
