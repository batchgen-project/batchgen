"""CPU verification of real graph-body routing, addressing and output ownership.

Only accelerator kernels and CUDA replay are interpreted on CPU. These tests
do not certify device-kernel numerics, graph capture or accelerator performance.
"""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from batchgen.models.hy.hy_v4 import decode_cuda_graph as graphs
from batchgen.models.hy.hy_v4 import serving_attn as sa
from batchgen.models.hy.hy_v4 import serving_indexer as si
from batchgen.models.hy.hy_v4.model import HyV4IndexerProjections
from batchgen.models.spec_verify_contexts import (
    BoundedVerifyWriter,
    ServingVerifyContexts,
)
from batchgen.speculative.composition import (
    AcceptedKVOffload,
    TargetVerifyAdapter,
)
from tests.models.test_hy4_spec_seam import (
    bf16_model,
    install_page_transform,
    stub_module,
    tiny_config,
)
from tests.speculative.test_hotpath_contracts import forbid_host_readback
from tests.test_gpu_page_table_stability import (
    GPUPagedKVCacheManager,
    GPUPagedKVConfig,
)


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "_lazy_init", Mock(side_effect=AssertionError("CPU test")))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def pool(cfg, auxiliary=False):
    manager = GPUPagedKVCacheManager(config=GPUPagedKVConfig(
        num_layers=cfg.num_hidden_layers, num_pages=8, page_size_tokens=64,
        num_k_heads=1, k_head_dim=cfg.index_head_dim + 4 if auxiliary else cfg.compressed_kv_dim,
        num_v_heads=0, v_head_dim=0, kv_dtype=torch.uint8 if auxiliary else torch.bfloat16,
        max_model_len=128, cuda_graph_max_slots=3,
    ), device="cpu")
    manager.initialize()
    manager.allocate_pages_for_sequences([11, 22, 33], [128, 128, 128])
    manager.rebuild_page_table([11, 22, 33])
    # Test independent, nonidentity primary/auxiliary bindings.
    manager._gpu_page_table_manager._slot_index_tensor = torch.tensor(
        [1, 2] if auxiliary else [2, 0], dtype=torch.int32,
    )
    return manager


def write_tokens(*, k_cache, k_tokens, page_table, slot_indices, token_indices,
                 page_size_tokens, num_valid_tokens=None, v_cache=None, v_tokens=None):
    for row in range(k_tokens.shape[0]):
        if num_valid_tokens is not None and row >= num_valid_tokens[0]:
            continue
        slot = slot_indices[row]
        if slot < 0:
            continue
        pos = token_indices[row]
        page = page_table[slot, pos // page_size_tokens]
        assert 0 <= page < k_cache.shape[0]
        k_cache[page, pos % page_size_tokens].view(-1).copy_(k_tokens[row])
        if v_tokens is not None:
            v_cache[page, pos % page_size_tokens].view(-1).copy_(v_tokens[row])


def native_doubles(monkeypatch, cfg):
    """Keep projections/norms/RoPE/iHC/sinks real; interpret native kernels."""
    transform = install_page_transform(monkeypatch)
    stub_module(monkeypatch, "batchgen_kernels.triton.kv_cache",
                run_paged_kv_token_update_fused=write_tokens)
    monkeypatch.setitem(GPUPagedKVCacheManager._write_decode_tokens.__globals__,
                        "run_paged_kv_token_update_fused", write_tokens)

    def quantize(**kw):
        raw = kw["k_raw"]
        norm = nn.functional.layer_norm(raw.float(), (raw.shape[-1],),
            kw["ln_weight"].float(), kw["ln_bias"].float(), kw["ln_eps"]).bfloat16()
        pos = kw["positions"].long()
        cos, sin = kw["cos_cache"][pos], kw["sin_cache"][pos]
        rope = 2 * cos.shape[-1]
        norm = torch.cat((sa.apply_rope_interleaved(norm[:, :rope], cos, sin), norm[:, rope:]), -1)
        scale = norm.float().abs().amax(-1).clamp_min(1e-4) / 448
        fp8 = (norm.float() * scale.reciprocal()[:, None]).to(torch.float8_e4m3fn)
        kout = kw.get("k_fp8_out")
        sout = kw.get("scales_out")
        if kout is not None:
            kout.copy_(fp8)
            fp8 = kout
        if sout is not None:
            sout.copy_(scale)
            scale = sout
        cache = kw["aux_cache"]
        pages, page, _, dim = cache.shape
        base = cache.view(torch.uint8)
        data = base.as_strided((pages, page, dim - 4), (page * dim, dim - 4, 1))
        scales = base.as_strided((pages, page, 4), (page * dim, 4, 1),
                                storage_offset=base.storage_offset() + page * (dim - 4))
        write_tokens(k_cache=data, k_tokens=fp8.view(torch.uint8), v_cache=scales,
                     v_tokens=scale.view(torch.uint8).view(-1, 4), page_table=kw["page_table"],
                     slot_indices=kw["slot_indices"], token_indices=kw["token_indices"],
                     page_size_tokens=page, num_valid_tokens=kw.get("num_valid_tokens"))
        return fp8, scale

    stub_module(monkeypatch, "batchgen_kernels.attention.dsa.indexer.indexer_k_norm_rope_write_fp8",
                fused_indexer_k_norm_rope_write_fp8=quantize)
    stub_module(monkeypatch, "batchgen_kernels.attention.dsa.fused_indexer_score",
                compute_head_gates=lambda h, w, n, d: nn.functional.linear(h.float(), w.float()) / (n * d) ** .5)

    def score(**kw):
        lengths = kw["cache_seqlens"]
        topk = kw["topk"]
        dense = si.dense_causal_topk(lengths, topk)
        tail = lengths[:, None] - 1 - torch.arange(topk)
        kw["top_k_indices"].copy_(torch.where(lengths[:, None] <= topk, dense, tail))

    stub_module(monkeypatch, "batchgen_kernels.attention.dsa.paged_mqa_scorer",
                paged_mqa_score_and_topk_prepared_out=score,
                paged_mqa_score_and_topk_out=score,
                paged_mqa_step_prologue_out=lambda **kw: None)

    def attention(qr, qa, blocked, physical, lengths, scale, **kwargs):
        q = torch.cat((qa[:, 0], qr[:, 0]), -1).float()
        keys = blocked.reshape(-1, cfg.compressed_kv_dim)[physical.clamp_min(0).long()].float()
        scores = torch.einsum("nhd,nsd->nhs", q, keys) * scale
        live = torch.arange(physical.shape[1])[None] < lengths[:, None]
        scores.masked_fill_(~live[:, None], -torch.inf)
        # Native attention may leave empty rows undefined. The model must
        # normalize them before residuals or later-layer KV consume them.
        probs = scores.softmax(-1)
        out = torch.einsum("nhs,nsl->nhl", probs, keys[..., :cfg.kv_lora_rank])
        return out[:, None].bfloat16(), scores.logsumexp(-1)

    def dense(query, blocked, table, lengths, latent, scale, **kwargs):
        logical = si.dense_causal_topk(lengths, cfg.index_topk)
        physical, valid = torch.empty_like(logical), torch.empty_like(lengths)
        # Execute the same address transform used by sparse attention.
        from batchgen_kernels.attention.dsa.selected_page_table import (
            transform_selected_positions_out,
        )
        transform_selected_positions_out(table, lengths, logical, physical, valid, page_size=64)
        return attention(query[..., latent:], query[..., :latent], blocked, physical, valid, scale)

    monkeypatch.setattr(sa, "sparse_mla_decode", attention)
    monkeypatch.setattr(graphs, "sparse_mla_decode", attention)
    monkeypatch.setattr(graphs, "mla_paged_decode", dense)
    monkeypatch.setattr(graphs, "decode_schedule", lambda *a: None)
    return transform


def graph_fixture(monkeypatch, *, width=7, collapse=True):
    torch.manual_seed(991)
    cfg = tiny_config()
    cfg.first_k_dense_replace = cfg.num_hidden_layers
    cfg.dfly_config["dfly_target_index_layer"] = (0, 2)
    model = bf16_model(cfg)
    for layer in model.model.layers:
        module = layer.self_attn
        module.indexer = HyV4IndexerProjections(cfg).bfloat16()
        module.indexer.k_norm.float()
        wrapper = nn.Module()
        wrapper.module = module
        layer.self_attn = wrapper
    native_doubles(monkeypatch, cfg)
    primary, auxiliary = pool(cfg), pool(cfg, True)
    primary._k_cache.normal_(0, .1)
    auxiliary._k_cache.fill_(91)
    graph = graphs.HyV4DecodeStepGraph(model, cfg, device=torch.device("cpu"), rank=0,
        world_size=1, tp_size=1, tp_rank=0, tp_group=None, max_context_length=128,
        shared_expert_weights={}, buckets=(16,), capture_layer_indices=(0, 2),
        capture_collapse_ihc=collapse, verify_max_width=width)
    graph._bind_kv_caches(primary, auxiliary)
    graph._kv_signature = graph._kv_pool_signature(primary, auxiliary)
    graph._build_bucket_statics(16)
    segments = {graph._seg_dense_name: graphs._HyV4WholeSegment(graph, sparse=False),
                graph._seg_sparse_name: graphs._HyV4WholeSegment(graph, sparse=True)}
    calls = []
    def replay(name, bucket, **inputs):
        calls.append((name, bucket))
        return segments[name].forward(**inputs)
    graph._graph_manager = NS(replay=replay)
    graph._ladder_captured = True
    model._decode_step_graph = graph
    return cfg, model, graph, primary, auxiliary, calls


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("collapse", [False, True])
@pytest.mark.parametrize("first_width", [0, 3, 7])
def test_graph_eager_parity_and_replay_ownership(monkeypatch, sparse, collapse, first_width):
    cfg, model, graph, primary, auxiliary, calls = graph_fixture(monkeypatch, collapse=collapse)
    width, batch = 7, 2
    prefix = torch.tensor([128 if first_width == 0 else 63, 66] if sparse else [0, 1], dtype=torch.int32)
    widths = torch.tensor([first_width, width], dtype=torch.int32)
    ids = torch.arange(1, batch * width + 1).view(batch, width)
    view = NS(plan=NS(batch_key=(33, 11), step_id=0, draft_k=6), draft_k=6,
              write_widths=widths, state=NS(cache_seqlens=prefix))
    saved_primary, saved_aux = primary._k_cache.clone(), auxiliary._k_cache.clone()
    captured = []
    contexts = ServingVerifyContexts(model=model, model_name="tencent/Hy4", primary=primary,
        auxiliary=auxiliary, capture=lambda *a, **kw: captured.append(kw),
        max_seqlen=128 if sparse else 8, collapse_ihc=collapse)
    with torch.no_grad():
        expected = model.verify_forward(ids, capture_layer_indices=(0, 2), **contexts.metadata(view, ids))
    expected_topk = {i: t.clone() for i, t in contexts.last_topk.items()}
    expected_capture = captured[:]
    expected_primary, expected_aux = primary._k_cache.clone(), auxiliary._k_cache.clone()
    primary._k_cache.copy_(saved_primary)
    auxiliary._k_cache.copy_(saved_aux)
    captured.clear()
    ctx = sa.HyV4VerifyGraphContext(primary, auxiliary, contexts.max_seqlen,
        BoundedVerifyWriter(view, primary, auxiliary, contexts.capture).capture_graph, contexts.last_topk)
    with torch.no_grad():
        actual = model.verify_forward(ids, prefix_lengths=prefix, valid_token_widths=widths,
            verify_context=ctx, capture_layer_indices=(0, 2), capture_collapse_ihc=collapse)
    assert calls == [(graph._seg_sparse_name if sparse else graph._seg_dense_name, 16)]
    torch.testing.assert_close(actual["logits"], expected["logits"], rtol=0, atol=0)
    for idx in (0, 2):
        torch.testing.assert_close(actual["captured_hidden_states"][idx],
                                   expected["captured_hidden_states"][idx], rtol=0, atol=0)
        torch.testing.assert_close(contexts.last_topk[idx], expected_topk[idx], rtol=0, atol=0)
    torch.testing.assert_close(primary._k_cache, expected_primary, rtol=0, atol=0)
    torch.testing.assert_close(auxiliary._k_cache, expected_aux, rtol=0, atol=0)
    # Offload order may be batched by pool, but every layer/row byte must match.
    entries = {(e["auxiliary"], e["layer"]): e for e in expected_capture}
    for entry in captured:
        ref = entries[entry["auxiliary"], entry["layer"]]
        assert entry["k"].shape[:2] == (batch, width)
        torch.testing.assert_close(entry["k"].view(torch.uint8), ref["k"].view(torch.uint8), rtol=0, atol=0)
        if entry["scales"] is not None:
            torch.testing.assert_close(entry["scales"], ref["scales"], rtol=0, atol=0)
    st = graph._statics[16]
    assert st.positions[:14].tolist() == [p + t for p in prefix.tolist() for t in range(width)]
    assert st.write_slot_indices.tolist() == [i if i % width < widths[i // width] else -1
                                             for i in range(14)] + [-1, -1]
    kept = [(entry, entry["k"].view(torch.uint8).clone()) for entry in captured]
    taps = {i: t.clone() for i, t in actual["captured_hidden_states"].items()}
    with torch.no_grad():
        graph.verify_multi_token(ids.flip(1), prefix_lengths=prefix, valid_token_widths=widths,
            context=ctx, capture_layer_indices=(0, 2), capture_collapse_ihc=collapse)
    for entry, data in kept:
        torch.testing.assert_close(entry["k"].view(torch.uint8), data, rtol=0, atol=0)
    for idx, data in taps.items():
        torch.testing.assert_close(actual["captured_hidden_states"][idx], data, rtol=0, atol=0)


@pytest.mark.parametrize("batch", [0, 1, 3, 32])
@pytest.mark.parametrize("width", [1, 3, 7])
def test_flat_metadata_and_bucket_coverage(monkeypatch, batch, width):
    prefix = torch.arange(batch, dtype=torch.int32) * 63
    widths = torch.full((batch,), width, dtype=torch.int32)
    if batch:
        widths[0] = 0
    with monkeypatch.context() as patch:
        forbid_host_readback(patch)
        positions, lengths, valid = sa.verify_row_metadata(prefix, width, widths)
    assert positions.tolist() == [p + t for p in prefix.tolist() for t in range(width)]
    assert lengths.tolist() == [0 if b == 0 else p + t + 1
                               for b, p in enumerate(prefix.tolist()) for t in range(width)]
    assert valid.tolist() == [b > 0 for b in range(batch) for _ in range(width)]
    for tp in (1, 2, 4, 8):
        buckets = graphs.verify_graph_buckets(32, 7, tp)
        assert buckets[-1] == 224
        assert all(b <= min(tp, 8) or b % tp == 0 for b in buckets)
        assert graphs.BatchSizeBucketing(buckets).get_padded_size(max(1, batch * width)) >= batch * width


@pytest.mark.parametrize("reason", ["unwarmed", "width", "capture", "collapse", "counts", "pool"])
def test_verify_refuses_unprepared_graph_with_reason(monkeypatch, caplog, reason):
    cfg, model, graph, primary, auxiliary, calls = graph_fixture(monkeypatch)
    ctx = sa.HyV4VerifyGraphContext(primary, auxiliary, 8, Mock(), {})
    kwargs = dict(prefix_lengths=torch.tensor([0, 1], dtype=torch.int32),
                  valid_token_widths=torch.tensor([7, 7], dtype=torch.int32), verify_context=ctx,
                  capture_layer_indices=(0, 2), capture_collapse_ihc=True)
    if reason == "unwarmed":
        graph._ladder_captured = False
        monkeypatch.setattr(graph, "prewarm_decode_graphs", Mock(return_value=False))
    elif reason == "width":
        graph.verify_max_width = 3
    elif reason == "capture":
        kwargs["capture_layer_indices"] = (2,)
    elif reason == "collapse":
        kwargs["capture_collapse_ihc"] = False
    elif reason == "counts":
        graph.verify_group_tokens = 1
    else:
        primary._k_cache = primary._k_cache.clone()
    with pytest.raises((ValueError, RuntimeError)) as exc:
        model.verify_forward(torch.ones(2, 7, dtype=torch.int64), **kwargs)
    assert str(exc.value) in caplog.text and "WARNING" in caplog.text
    assert not calls


@pytest.mark.parametrize("batch,width", [(0, 7), (1, 1), (1, 3), (2, 7), (32, 7)])
def test_stage_full_capacity_and_empty_rank_without_host_reads(monkeypatch, batch, width):
    _, _, graph, primary, auxiliary, _ = graph_fixture(monkeypatch)
    st = graph._build_bucket_statics(224)
    prefix = torch.arange(batch, dtype=torch.int32) + 60
    widths = torch.full((batch,), width, dtype=torch.int64)
    widths[::2] = 0
    slots = torch.arange(batch, dtype=torch.int32).flip(0)
    table = torch.arange(batch * 2, dtype=torch.int32).view(batch, 2)
    cache = torch.empty(max(1, batch * 2), 64, 1, graph.kv_dim)
    for manager in (primary, auxiliary):
        monkeypatch.setattr(type(manager), "page_table_slot_index_tensor", property(lambda self: slots))
        monkeypatch.setattr(manager, "get_layer_kv_with_page_table", lambda layer: (cache, None, table))
        monkeypatch.setattr(manager, "get_layer_kv_cache", lambda layer: (cache, None))
    context = sa.HyV4VerifyGraphContext(primary, auxiliary, 128, Mock(), {})
    ids = torch.ones(batch, width, dtype=torch.int64)
    with monkeypatch.context() as patch:
        forbid_host_readback(patch)
        graph._stage_verify_rows(st, ids, prefix, widths, context)
    rows = batch * width
    assert st.num_valid_tokens.tolist() == [rows]
    assert st.positions[:rows].tolist() == [p + t for p in prefix.tolist() for t in range(width)]
    assert st.cache_seqlens[:rows].tolist() == [p + t + 1 if b % 2 else 0
        for b, p in enumerate(prefix.tolist()) for t in range(width)]
    assert st.write_slot_indices[:rows].tolist() == [i if i // width % 2 else -1 for i in range(rows)]
    assert (st.write_slot_indices[rows:] == -1).all()
    assert torch.equal(st.page_table[:rows], table.flip(0).repeat_interleave(width, 0))
    assert st.cache_seqlens.dtype == torch.int32


@pytest.mark.parametrize("sparse", [False, True])
def test_empty_rank_replays_agreed_bucket(monkeypatch, sparse):
    _, model, graph, primary, auxiliary, calls = graph_fixture(monkeypatch)
    for manager in (primary, auxiliary):
        manager._gpu_page_table_manager._slot_index_tensor = torch.empty(0, dtype=torch.int32)
    graph.verify_group_tokens = 14
    # CPU collective interpretation is unnecessary: the body sees a padded
    # local rank, and the replay bucket must still match the nonempty peer.
    ctx = sa.HyV4VerifyGraphContext(primary, auxiliary, 128 if sparse else 8, Mock(), {})
    with torch.no_grad():
        result = model.verify_forward(torch.empty(0, 7, dtype=torch.int64),
            prefix_lengths=torch.empty(0, dtype=torch.int32), valid_token_widths=None,
            verify_context=ctx, capture_layer_indices=(0, 2))
    assert result["logits"].shape == (0, model.config.vocab_size)
    assert calls == [(graph._seg_sparse_name if sparse else graph._seg_dense_name, 16)]
    assert all(t.shape == (0, graph.index_topk) for t in ctx.last_topk.values())


def test_adapter_and_delayed_host_offload_keep_graph_snapshots(monkeypatch):
    cfg, model, graph, primary, auxiliary, _ = graph_fixture(monkeypatch)
    append, events = Mock(return_value={}), Mock()
    offload = AcceptedKVOffload(positions={33: 63, 11: 66}, append=append, record_events=events)
    prefix = torch.tensor([63, 66], dtype=torch.int32)
    widths = torch.tensor([0, 7], dtype=torch.int32)
    def view(step):
        return NS(plan=NS(batch_key=(33, 11), row_epochs=(0, 0), step_id=step, draft_k=6),
                  draft_k=6, write_widths=widths,
                  state=NS(cache_seqlens=prefix, last_tokens=torch.tensor([2, 3])))
    def metadata(v, ids):
        return dict(prefix_lengths=prefix, valid_token_widths=widths,
            verify_context=sa.HyV4VerifyGraphContext(primary, auxiliary, 128,
                BoundedVerifyWriter(v, primary, auxiliary, offload.capture).capture_graph, {}))
    adapter = TargetVerifyAdapter(verify=model.verify_forward, metadata=metadata,
                                  capture_layer_indices=(0, 2))
    first = view(0)
    offload.begin(first)
    with torch.no_grad():
        result = adapter(first, NS(tokens=torch.ones(2, 6, dtype=torch.int64)))
    assert result.logits.shape == (2, 7, cfg.vocab_size)
    assert result.hidden_taps[2].shape == (2, 7, cfg.hidden_size)
    entries = offload.pending[0][1] + offload.pending[0][2]
    snapshots = [entry[1].view(torch.uint8).clone() for entry in entries]
    second = view(1)
    offload.begin(second)
    with torch.no_grad():
        adapter(second, NS(tokens=torch.full((2, 6), 5, dtype=torch.int64)))
    with monkeypatch.context() as patch:
        forbid_host_readback(patch)
        offload.retire(first.plan, NS(retired_token_counts=(0, 3)))
    payload = append.call_args.kwargs
    assert payload["sequence_ids"] == (33, 11)
    assert payload["raw_start_positions"] == (63, 66)
    assert payload["token_counts"] == (0, 3)
    assert offload.positions == {33: 63, 11: 69}
    for entry, snapshot in zip(payload["primary_entries"] + payload["auxiliary_entries"], snapshots):
        torch.testing.assert_close(entry[1].view(torch.uint8), snapshot, rtol=0, atol=0)
    assert len(payload["primary_entries"]) == cfg.num_hidden_layers
    assert len(payload["auxiliary_entries"]) == len(graph.full_layers)
    assert events.call_args.kwargs == dict(step_id=0, batch_key=(33, 11), row_epochs=(0, 0))


@pytest.mark.parametrize("oom", [False, True])
def test_prewarm_seals_both_regimes_and_never_reduces_ladder(monkeypatch, oom):
    _, _, graph, primary, auxiliary, _ = graph_fixture(monkeypatch)
    graph._ladder_captured, graph._graph_manager = False, None
    graph.bucketing = graphs.BatchSizeBucketing((8, 16))
    monkeypatch.setattr(graphs.AttnWrapperBase, "current_phase_state", lambda: NS(
        phase="decode", gpu_paged_kv_manager=primary, gpu_paged_kv_manager_aux=auxiliary))
    monkeypatch.setattr(torch.cuda, "empty_cache", Mock())
    monkeypatch.setattr(graph, "_collective_barrier", Mock())
    warms, captured, segments = [], [], {}
    stub_module(monkeypatch, "batchgen_kernels.attention.dsa.paged_mqa_scorer",
                warm_paged_mqa_logits=lambda **kw: warms.append(kw["batch"]))
    class Manager:
        def __init__(self, *a, **kw):
            pass
        def register_segment(self, name, segment):
            segments[name] = segment
        def warmup_and_capture_buckets(self, buckets):
            captured.extend(buckets)
            if oom:
                raise torch.OutOfMemoryError("test capacity")
            for b in buckets:
                for segment in segments.values():
                    segment.setup_static_buffers(b)
    monkeypatch.setattr(graphs, "CUDAGraphManager", Manager)
    if oom:
        with pytest.raises(RuntimeError, match="complete ladder must fit before replay"):
            graph.prewarm_decode_graphs()
        assert not graph.ladder_captured and graph._graph_manager is None
        assert captured == [16]
    else:
        # Lazy serving capture is entered from inference_mode. Its persistent
        # metadata must also be writable at the next ordinary phase boundary.
        with torch.inference_mode():
            assert graph.prewarm_decode_graphs()
        assert graph.prewarm_decode_graphs()  # Pool/signature reuse, no recapture.
        assert captured == [16, 8]
        assert set(segments) == {graph._seg_dense_name, graph._seg_sparse_name}
        for st in graph._statics.values():
            assert not torch.is_inference(st.cache_seqlens)
            assert (st.cache_seqlens == 0).all()
            st.cache_seqlens.zero_()
            assert (st.write_slot_indices == -1).all()
    assert warms == [8, 16]


@pytest.mark.parametrize("dfly", [False, True])
@pytest.mark.parametrize("tap", [None, 0, 2])
def test_manager_derives_verify_ladder_without_changing_vanilla(monkeypatch, dfly, tap):
    import importlib

    from batchgen.contracts.phase_lifecycle import PhaseEnterContext, PhaseKey
    from batchgen.speculative.algorithms.mtp import HyV4DflyConfig
    from batchgen.speculative.serving import native_config
    module = importlib.import_module("batchgen.models.hy.hy_v4.Parallel_Strategy_Manager")
    manager = module.HyV4ParallelStrategyManager.__new__(module.HyV4ParallelStrategyManager)
    cfg = tiny_config()
    cfg.num_hidden_layers = 78
    cfg.dfly_config = {"dfly_block_size": 7, "dfly_enable_ihc": True,
                       "dfly_num_hidden_layers": 1, "dfly_target_kv_layers": [77],
                       "dfly_target_index_layer": [77]}
    if tap is not None:
        cfg.dfly_config["hidden_state_layers"] = (tap,)
    config = NS(layout=NS(attention=NS(group_size=8)), first_k_dense_replace=cfg.num_hidden_layers)
    model = NS(model=NS(layers=[None] * cfg.num_hidden_layers))
    instance = NS(model=model, weight_copy_task={}, weights=None)
    manager.__dict__.update(
        loaded_model_config=cfg, parameter_server=NS(load_dfly=dfly), core_engine=None,
        world_size=8, global_rank=0, decode_instance=None, prefill_instance=None,
        _active_phase=None, _decode_graph=None, _resident_ep_built=True,
        engine_config=NS(GPU_Buffer_Config=NS(max_context_length=128)),
        default_prefill_moe_mode=lambda: "resident_ep", configure_decoding=lambda *a: config,
        _can_persist_phase_instances=lambda: True, _assemble_phase=lambda *a: instance,
        _materialize_phase=lambda *a: None, _cuda_device=lambda *a: torch.device("cpu"),
        _ensure_attn_tp_group=lambda *a: None, _ensure_dp_groups=lambda *a: (None, None),
    )
    monkeypatch.setattr(module, "_PhaseWeights", Mock())
    constructor = Mock(return_value=NS(tp_size=8))
    monkeypatch.setattr(graphs, "HyV4DecodeStepGraph", constructor)
    manager.phase_enter(PhaseKey("decode", "resident_ep"), PhaseEnterContext(object(), 32))
    args = constructor.call_args.kwargs
    assert args["verify_max_width"] == (7 if dfly else 1)
    expected_taps = HyV4DflyConfig.hidden_state_layers if tap is None else (tap,)
    assert args["capture_layer_indices"] == (expected_taps if dfly else ())
    assert args["capture_collapse_ihc"] is not dfly
    if dfly:
        native = native_config(NS(algorithm="dfly"), cfg)
        assert args["capture_layer_indices"] == tuple(native.hidden_state_layers)
        assert args["verify_max_width"] == native.dfly_block_size
        assert args["capture_collapse_ihc"] == (not native.dfly_enable_ihc)
    assert args["buckets"] == (graphs.verify_graph_buckets(32, 7, 8) if dfly else None)
    assert model._decode_step_graph is manager._decode_graph
    stub_module(monkeypatch, "batchgen.ops.moe.fused_moe_bf16_resident",
                ResidentEPMoELayer=NS(set_num_tokens_per_rank=Mock()))
    manager.set_num_tokens_per_rank(28)
    assert manager._decode_graph.verify_group_tokens == 224


def test_first_verify_refuses_unprewarmed_ladder_without_capturing(monkeypatch):
    _, model, graph, primary, auxiliary, calls = graph_fixture(monkeypatch)
    graph._ladder_captured = False
    prewarm = Mock(side_effect=AssertionError("late graph capture"))
    monkeypatch.setattr(graph, "prewarm_decode_graphs", prewarm)
    context = sa.HyV4VerifyGraphContext(primary, auxiliary, 8, Mock(), {})
    with torch.no_grad(), pytest.raises(RuntimeError, match=r"not prewarmed before readiness \(K1\)"):
        model.verify_forward(torch.ones(2, 7, dtype=torch.int64),
            prefix_lengths=torch.tensor([0, 1], dtype=torch.int32),
            verify_context=context, capture_layer_indices=(0, 2))
    prewarm.assert_not_called()
    assert not calls
    assert not graph._ladder_captured


def test_vanilla_body_uses_fixed_slots_without_staging_verify_masks(monkeypatch):
    _, _, graph, primary, auxiliary, _ = graph_fixture(monkeypatch, width=1)
    st = graph._statics[16]
    context = sa.HyV4VerifyGraphContext(primary, auxiliary, 8, Mock(), {})
    graph._stage_verify_rows(st, torch.ones(2, 1, dtype=torch.int64),
                             torch.tensor([0, 1], dtype=torch.int32), None, context)
    # Ordinary decode retains its old identity-slot path, so no per-step
    # copy or initialization of the verification write mask is necessary.
    st.write_slot_indices.fill_(-1)
    before = (primary._k_cache.clone(), auxiliary._k_cache.clone())
    with torch.no_grad():
        graph._graph_manager.replay(graph._seg_dense_name, 16,
            input_ids=st.input_ids, num_valid_tokens=st.num_valid_tokens)
    assert not torch.equal(primary._k_cache, before[0])
    assert not torch.equal(auxiliary._k_cache, before[1])


@pytest.mark.parametrize("local_bsz,ntp,expected", [
    (0, 1, 8), (3, 2, 16), (16, 2, 16), (2, 3, 24),
])
def test_synced_bucket_reuses_resident_rank_count(monkeypatch, local_bsz, ntp, expected):
    graph = graphs.HyV4DecodeStepGraph.__new__(graphs.HyV4DecodeStepGraph)
    graph.tp_size = 8
    graph.dp_size = 2
    graph.dp_gloo_group = object()
    graph.bucketing = graphs.BatchSizeBucketing((8, 16, 24, 32))
    stub_module(monkeypatch, "batchgen.ops.moe.fused_moe_bf16_resident",
                ResidentEPMoELayer=NS(num_tokens_per_rank=ntp))
    all_reduce = Mock(side_effect=AssertionError("redundant per-step Gloo all_reduce"))
    monkeypatch.setattr(graphs.dist, "all_reduce", all_reduce)
    for _ in range(3):
        assert graph._synced_bucket(local_bsz) == expected
    all_reduce.assert_not_called()


@pytest.mark.parametrize("ntp", [None, 0, -1])
def test_synced_bucket_refuses_unbound_multi_dp_without_gloo(monkeypatch, ntp):
    graph = graphs.HyV4DecodeStepGraph.__new__(graphs.HyV4DecodeStepGraph)
    graph.tp_size = 8
    graph.dp_gloo_group = object()
    graph.bucketing = graphs.BatchSizeBucketing((8, 16, 24, 32))
    stub_module(monkeypatch, "batchgen.ops.moe.fused_moe_bf16_resident",
                ResidentEPMoELayer=NS(num_tokens_per_rank=ntp))

    all_reduce = Mock(side_effect=AssertionError("unexpected per-step Gloo collective"))
    monkeypatch.setattr(graphs.dist, "all_reduce", all_reduce)
    with pytest.raises(RuntimeError, match="requires control-plane synchronized") as exc:
        graph._synced_bucket(3)
    assert str(exc.value) == (
        "HY4 decode graph requires control-plane synchronized "
        "ResidentEPMoELayer.num_tokens_per_rank > 0 on multi-DP; "
        "refusing unbounded per-step Gloo collective"
    )
    all_reduce.assert_not_called()


@pytest.fixture
def decode_step_case(monkeypatch):
    graph = graphs.HyV4DecodeStepGraph.__new__(graphs.HyV4DecodeStepGraph)
    graph._step_active = True
    graph._ladder_captured = True
    graph.tp_size = 8
    graph.dp_gloo_group = object()
    graph.bucketing = graphs.BatchSizeBucketing((8, 16, 24, 32))
    graph.max_bucket = 32
    graph._warn_fallback = Mock()
    graph._require_signature = Mock()
    graph._graph_manager = object()
    graph.verify_enabled = False
    graph.index_topk = 8
    graph._max_pages = graph._max_aux_pages = 2
    graph._aligned_page_table_slice = Mock(return_value=torch.zeros(3, 2, dtype=torch.int32))
    graph._statics = {bucket: NS(
        input_ids=torch.zeros(bucket, 1, dtype=torch.int64),
        positions=torch.zeros(bucket, dtype=torch.int32),
        cache_seqlens=torch.ones(bucket, dtype=torch.int32),
        num_valid_tokens=torch.zeros(1, dtype=torch.int32),
        page_table=torch.zeros(bucket, 2, dtype=torch.int32),
        aux_page_table=torch.zeros(bucket, 2, dtype=torch.int32),
        slot_indices=torch.arange(bucket, dtype=torch.int64),
        write_slot_indices=torch.full((bucket,), -2, dtype=torch.int64),
    ) for bucket in (8, 16, 24, 32)}
    phase = NS(phase="decode", gpu_paged_kv_manager=object(), gpu_paged_kv_manager_aux=object(),
               cur_batch=[0, 1, 2], max_seqlen=3, position_ids=torch.ones(3, 1, dtype=torch.int32),
               cache_seqlens=torch.full((3,), 2, dtype=torch.int32))
    monkeypatch.setattr(graphs.AttnWrapperBase, "current_phase_state", lambda: phase)
    resident = NS(num_tokens_per_rank=0)
    stub_module(monkeypatch, "batchgen.ops.moe.fused_moe_bf16_resident", ResidentEPMoELayer=resident)
    all_reduce = Mock(side_effect=AssertionError("unexpected per-step Gloo collective"))
    monkeypatch.setattr(graphs.dist, "all_reduce", all_reduce)
    yield graph, phase, resident
    all_reduce.assert_not_called()


@pytest.mark.parametrize("local_bsz", [17, 33])
@pytest.mark.parametrize("entry", ["_synced_bucket", "begin_decode_step"])
@pytest.mark.parametrize("with_group", [False, True])
def test_synced_capacity_overflow_raises(decode_step_case, local_bsz, entry, with_group):
    graph, phase, resident = decode_step_case
    resident.num_tokens_per_rank = 2
    if not with_group:
        graph.dp_gloo_group = None
    phase.cur_batch = list(range(local_bsz))
    phase.position_ids = torch.ones(local_bsz, 1, dtype=torch.int32)
    phase.cache_seqlens = torch.ones(local_bsz, dtype=torch.int32)
    argument = local_bsz if entry == "_synced_bucket" else torch.ones(local_bsz, 1, dtype=torch.int64)
    with pytest.raises(RuntimeError, match="refusing per-rank bucket divergence") as exc:
        getattr(graph, entry)(argument)
    assert str(exc.value) == (
        f"HY4 decode graph local bsz {local_bsz} exceeds control-plane synced capacity 16 "
        "(tp_size=8, ntp=2); refusing per-rank bucket divergence"
    )
    graph._warn_fallback.assert_not_called()
    graph._aligned_page_table_slice.assert_not_called()
    if entry == "begin_decode_step":
        graph._require_signature.assert_called_once_with(
            phase.gpu_paged_kv_manager, phase.gpu_paged_kv_manager_aux,
        )
        assert not graph._step_active
    else:
        graph._require_signature.assert_not_called()


@pytest.mark.parametrize("ntp,with_group", [(0, False), (0, True), (2, True)])
@pytest.mark.parametrize("bsz", [0, 3])
@pytest.mark.parametrize("unready,reason", [
    ("ladder", "ladder not captured"),
    ("manager", "manager not initialized"),
    ("primary", "missing primary or auxiliary KV manager"),
    ("auxiliary", "missing primary or auxiliary KV manager"),
    ("both", "missing primary or auxiliary KV manager"),
])
def test_begin_decode_step_unready_rank_raises(
    decode_step_case, ntp, with_group, bsz, unready, reason,
):
    graph, phase, resident = decode_step_case
    resident.num_tokens_per_rank = ntp
    if not with_group:
        graph.dp_gloo_group = None
    phase.cur_batch = list(range(bsz))
    if unready == "ladder":
        graph._ladder_captured = False
    if unready == "manager":
        graph._graph_manager = None
    if unready in ("primary", "both"):
        phase.gpu_paged_kv_manager = None
    if unready in ("auxiliary", "both"):
        phase.gpu_paged_kv_manager_aux = None

    with pytest.raises(RuntimeError, match=reason + "; refusing per-rank eager fallback"):
        graph.begin_decode_step(torch.ones(bsz, 1, dtype=torch.int64))
    graph._warn_fallback.assert_not_called()
    graph._require_signature.assert_not_called()
    assert not graph._step_active


@pytest.mark.parametrize("ntp", [None, 0, -1])
@pytest.mark.parametrize("bsz", [0, 3])
def test_begin_decode_step_refuses_unbound_multi_dp(decode_step_case, ntp, bsz):
    graph, phase, resident = decode_step_case
    resident.num_tokens_per_rank = ntp
    phase.cur_batch = list(range(bsz))
    with pytest.raises(RuntimeError, match="refusing unbounded per-step Gloo collective"):
        graph.begin_decode_step(torch.ones(bsz, 1, dtype=torch.int64))
    graph._warn_fallback.assert_not_called()
    graph._require_signature.assert_called_once_with(
        phase.gpu_paged_kv_manager, phase.gpu_paged_kv_manager_aux,
    )
    assert not graph._step_active


@pytest.mark.parametrize("invalid,reason", [
    ("bucket", "local bsz 3 > synced bucket 2; refusing per-rank eager fallback"),
    ("not_tensor", "unexpected decode input_ids shape"),
    ("flat", "unexpected decode input_ids shape"),
    ("extra_dim", "unexpected decode input_ids shape"),
    ("wrong_batch", "unexpected decode input_ids shape"),
    ("wrong_width", "unexpected decode input_ids shape"),
    ("positions", "unexpected decode position_ids shape"),
    ("seqlens", "unexpected decode cache_seqlens shape"),
    ("signature", "KV pool signature changed"),
])
@pytest.mark.parametrize("with_group", [False, True])
@pytest.mark.parametrize("verify_enabled", [False, True])
def test_begin_decode_step_invalid_local_state_raises(
    decode_step_case, invalid, reason, with_group, verify_enabled,
):
    graph, phase, resident = decode_step_case
    graph.verify_enabled = verify_enabled
    before = {bucket: {name: tensor.clone() for name, tensor in vars(st).items()}
              for bucket, st in graph._statics.items()}
    resident.num_tokens_per_rank = 2 if with_group else 0
    if not with_group:
        graph.dp_gloo_group = None
    input_ids = torch.ones(3, 1, dtype=torch.int64)
    if invalid == "bucket":
        graph._synced_bucket = Mock(return_value=2)
    elif invalid == "not_tensor":
        input_ids = [[1], [1], [1]]
    elif invalid in ("flat", "extra_dim", "wrong_batch", "wrong_width"):
        shape = {"flat": (3,), "extra_dim": (3, 1, 1), "wrong_batch": (2, 1), "wrong_width": (3, 2)}[invalid]
        input_ids = torch.ones(shape, dtype=torch.int64)
    elif invalid == "positions":
        phase.position_ids = None
    elif invalid == "seqlens":
        phase.cache_seqlens = None
    elif invalid == "signature":
        graph._require_signature.side_effect = RuntimeError(reason)
    with pytest.raises(RuntimeError, match=reason):
        graph.begin_decode_step(input_ids)
    graph._warn_fallback.assert_not_called()
    graph._aligned_page_table_slice.assert_not_called()
    assert not graph._step_active
    for bucket, tensors in before.items():
        for name, tensor in tensors.items():
            assert torch.equal(getattr(graph._statics[bucket], name), tensor), name


@pytest.mark.parametrize("field,shape,dtype", [
    ("position_ids", (1, 1), torch.int32),
    ("position_ids", (3,), torch.int32),
    ("position_ids", (3, 2), torch.int32),
    ("position_ids", (), torch.int32),
    ("cache_seqlens", (1,), torch.int32),
    ("cache_seqlens", (3, 1), torch.int32),
    ("cache_seqlens", (), torch.int32),
    ("input_ids", (1, 1), torch.int64),
    ("input_ids", (3,), torch.int64),
] + [
    (field, shape, dtype)
    for field, shape in (("input_ids", (3, 1)), ("position_ids", (3, 1)), ("cache_seqlens", (3,)))
    for dtype in (torch.float32, torch.bool, torch.complex64)
])
@pytest.mark.parametrize("verify_enabled", [False, True])
@pytest.mark.parametrize("ntp", [2, 5], ids=["within_bucket", "over_bucket"])
def test_begin_decode_step_validates_metadata_before_static_writes(
    decode_step_case, field, shape, dtype, verify_enabled, ntp,
):
    graph, phase, resident = decode_step_case
    resident.num_tokens_per_rank = ntp
    graph.verify_enabled = verify_enabled
    before = {bucket: {name: tensor.clone() for name, tensor in vars(st).items()}
              for bucket, st in graph._statics.items()}
    input_ids = torch.full((3, 1), 7, dtype=torch.int64)
    invalid = torch.ones(shape, dtype=dtype)
    if field == "input_ids":
        input_ids = invalid
    else:
        setattr(phase, field, invalid)
    with pytest.raises(RuntimeError, match=f"unexpected decode {field} shape"):
        graph.begin_decode_step(input_ids)
    assert not graph._step_active
    graph._warn_fallback.assert_not_called()
    graph._aligned_page_table_slice.assert_not_called()
    for bucket, tensors in before.items():
        for name, tensor in tensors.items():
            assert torch.equal(getattr(graph._statics[bucket], name), tensor), name


@pytest.mark.parametrize("max_seqlen", [None, 0, -1, True, False, 1.5])
@pytest.mark.parametrize("verify_enabled", [False, True])
@pytest.mark.parametrize("bsz,ntp,with_group", [
    (3, 2, True), (33, 0, False), (33, 5, True), (17, 2, True),
], ids=["within_bucket", "local_overflow", "synced_overflow", "synced_capacity_overflow"])
def test_begin_decode_step_validates_max_seqlen_before_bucket_and_static_writes(
    decode_step_case, max_seqlen, verify_enabled, bsz, ntp, with_group,
):
    graph, phase, resident = decode_step_case
    resident.num_tokens_per_rank = ntp
    graph.verify_enabled = verify_enabled
    if not with_group:
        graph.dp_gloo_group = None
    phase.cur_batch = list(range(bsz))
    phase.position_ids = torch.ones(bsz, 1, dtype=torch.int32)
    phase.cache_seqlens = torch.ones(bsz, dtype=torch.int32)
    phase.max_seqlen = max_seqlen
    graph._synced_bucket = Mock(wraps=graph._synced_bucket)
    before = {bucket: {name: tensor.clone() for name, tensor in vars(st).items()}
              for bucket, st in graph._statics.items()}

    with pytest.raises(RuntimeError, match="requires positive int max_seqlen") as error:
        graph.begin_decode_step(torch.full((bsz, 1), 7, dtype=torch.int64))
    assert str(error.value) == (
        f"HY4 decode graph requires positive int max_seqlen for bsz={bsz}, "
        f"got {max_seqlen!r}"
    )
    assert not graph._step_active
    graph._synced_bucket.assert_not_called()
    graph._warn_fallback.assert_not_called()
    graph._aligned_page_table_slice.assert_not_called()
    for bucket, tensors in before.items():
        for name, tensor in tensors.items():
            assert torch.equal(getattr(graph._statics[bucket], name), tensor), name


@pytest.mark.parametrize("moved", ["primary", "auxiliary"])
@pytest.mark.parametrize("bsz,ntp,with_group", [(33, 0, False), (3, 5, True), (0, 5, True)])
def test_begin_decode_step_moved_kv_pool_raises_before_overflow(
    decode_step_case, moved, bsz, ntp, with_group,
):
    graph, phase, resident = decode_step_case
    resident.num_tokens_per_rank = ntp
    if not with_group:
        graph.dp_gloo_group = None
    phase.cur_batch = list(range(bsz))
    phase.position_ids = torch.ones(bsz, 1, dtype=torch.int32)
    phase.cache_seqlens = torch.ones(bsz, dtype=torch.int32)
    graph.rank = 0
    graph.num_layers = 1
    graph.full_layers = [0]
    primary = NS(config=NS(page_size_tokens=64),
                 get_layer_kv_cache=Mock(return_value=(torch.zeros(2, 64, 4), None)))
    auxiliary = NS(config=NS(page_size_tokens=64),
                   get_layer_kv_cache=Mock(return_value=(torch.zeros(2, 64, 4), None)))
    phase.gpu_paged_kv_manager = primary
    phase.gpu_paged_kv_manager_aux = auxiliary
    graph._kv_signature = graph._kv_pool_signature(primary, auxiliary)
    graph._require_signature = graphs.HyV4DecodeStepGraph._require_signature.__get__(graph)
    manager = primary if moved == "primary" else auxiliary
    old_cache, _ = manager.get_layer_kv_cache(0)
    manager.get_layer_kv_cache.return_value = (old_cache.clone(), None)
    before = {bucket: {name: tensor.clone() for name, tensor in vars(st).items()}
              for bucket, st in graph._statics.items()}

    with pytest.raises(RuntimeError, match="GPU KV pool addresses changed"):
        graph.begin_decode_step(torch.ones(bsz, 1, dtype=torch.int64))
    assert not graph._step_active
    graph._warn_fallback.assert_not_called()
    graph._aligned_page_table_slice.assert_not_called()
    for bucket, tensors in before.items():
        for name, tensor in tensors.items():
            assert torch.equal(getattr(graph._statics[bucket], name), tensor), name


@pytest.mark.parametrize("field", ["input_ids", "position_ids", "cache_seqlens"])
def test_begin_decode_step_missing_metadata_raises_before_overflow(decode_step_case, field):
    graph, phase, resident = decode_step_case
    resident.num_tokens_per_rank = 5
    input_ids = torch.ones(3, 1, dtype=torch.int64)
    if field == "input_ids":
        input_ids = None
    else:
        setattr(phase, field, None)
    with pytest.raises(RuntimeError, match=f"unexpected decode {field} shape/dtype"):
        graph.begin_decode_step(input_ids)
    assert not graph._step_active
    graph._warn_fallback.assert_not_called()
    graph._aligned_page_table_slice.assert_not_called()


@pytest.mark.parametrize("verify_enabled", [False, True])
@pytest.mark.parametrize("max_seqlen", [None, 0])
def test_begin_decode_step_empty_replay_clears_stale_buffers(
    decode_step_case, verify_enabled, max_seqlen,
):
    graph, phase, resident = decode_step_case
    resident.num_tokens_per_rank = 2
    phase.cur_batch = []
    phase.position_ids = phase.cache_seqlens = None
    phase.max_seqlen = max_seqlen
    graph.verify_enabled = verify_enabled
    st = graph._statics[16]
    zeroed = ("input_ids", "positions", "num_valid_tokens", "page_table", "aux_page_table")
    for name in (*zeroed, "cache_seqlens"):
        getattr(st, name).fill_(7)

    assert graph.begin_decode_step(torch.empty(0, 1, dtype=torch.int64)) is True
    assert graph._step_active and graph._step_bsz == 0
    assert graph._step_bucket == 16 and graph._step_regime == "dense"
    for name in zeroed:
        assert torch.count_nonzero(getattr(st, name)) == 0, name
    assert torch.equal(st.cache_seqlens, torch.ones_like(st.cache_seqlens))
    if verify_enabled:
        assert torch.equal(st.write_slot_indices, torch.full_like(st.write_slot_indices, -1))
    graph._aligned_page_table_slice.assert_not_called()


@pytest.mark.parametrize("failed_manager", ["primary", "auxiliary"])
def test_begin_decode_step_prepares_page_tables_before_static_writes(decode_step_case, failed_manager):
    graph, _, resident = decode_step_case
    resident.num_tokens_per_rank = 2
    graph.verify_enabled = True
    st = graph._statics[16]
    before = {name: tensor.clone() for name, tensor in vars(st).items()}
    failure = RuntimeError("invalid page table")
    graph._aligned_page_table_slice.side_effect = (
        [failure] if failed_manager == "primary" else [torch.ones(3, 2, dtype=torch.int32), failure]
    )
    with pytest.raises(RuntimeError, match="invalid page table"):
        graph.begin_decode_step(torch.full((3, 1), 7, dtype=torch.int64))
    assert not graph._step_active
    for name, tensor in before.items():
        assert torch.equal(getattr(st, name), tensor), name


def test_non_decode_phase_does_not_warn(decode_step_case):
    graph, phase, _ = decode_step_case
    phase.phase = "prefill"
    graph._ladder_captured = False
    graph._graph_manager = None
    assert graph.begin_decode_step(None) is False
    assert not graph._step_active
    graph._warn_fallback.assert_not_called()
    graph._require_signature.assert_not_called()


@pytest.mark.parametrize("ntp", [None, 0, -1])
def test_begin_decode_step_empty_single_dp_does_not_warn(decode_step_case, ntp):
    graph, phase, resident = decode_step_case
    graph.dp_gloo_group = None
    resident.num_tokens_per_rank = ntp
    phase.cur_batch = []
    assert graph.begin_decode_step(torch.empty(0, 1, dtype=torch.int64)) is False
    assert not graph._step_active
    graph._warn_fallback.assert_not_called()
    graph._require_signature.assert_called_once_with(
        phase.gpu_paged_kv_manager, phase.gpu_paged_kv_manager_aux,
    )


@pytest.mark.parametrize("bsz,ntp,with_group", [(33, 0, False), (3, 5, True), (0, 5, True)])
def test_begin_decode_step_overflow_warns_at_rate_limit(
    decode_step_case, monkeypatch, caplog, bsz, ntp, with_group,
):
    graph, phase, resident = decode_step_case
    phase.cur_batch = list(range(bsz))
    phase.position_ids = torch.ones(bsz, 1, dtype=torch.int32)
    phase.cache_seqlens = torch.ones(bsz, dtype=torch.int32)
    resident.num_tokens_per_rank = ntp
    if not with_group:
        graph.dp_gloo_group = None
    graph._fallbacks_logged = {}
    graph.rank = 0
    warn = Mock(wraps=graphs.HyV4DecodeStepGraph._warn_fallback.__get__(graph))
    monkeypatch.setattr(graph, "_warn_fallback", warn)
    group_size = graph.tp_size * ntp if ntp > 0 else bsz
    reason = f"group batch {group_size} exceeds top bucket 32"
    for _ in range(11):
        assert graph.begin_decode_step(torch.ones(bsz, 1, dtype=torch.int64)) is False
        assert not graph._step_active
    assert warn.call_count == 11
    warn.assert_called_with(reason)
    records = [record for record in caplog.records if reason in record.message]
    assert len(records) == 2
    assert all(record.levelname == "WARNING" for record in records)
    assert "(x1)" in records[0].message and "(x10)" in records[1].message
    assert graph._require_signature.call_count == 11
    graph._require_signature.assert_called_with(
        phase.gpu_paged_kv_manager, phase.gpu_paged_kv_manager_aux,
    )


@pytest.mark.parametrize("ntp,with_group,expected", [(0, False, 8), (2, False, 16), (2, True, 16)])
@pytest.mark.parametrize("bsz", [0, 3])
def test_begin_decode_step_fast_or_local_path_has_no_gloo(
    decode_step_case, ntp, with_group, expected, bsz,
):
    graph, phase, resident = decode_step_case
    resident.num_tokens_per_rank = ntp
    phase.cur_batch = list(range(bsz))
    if not with_group:
        graph.dp_gloo_group = None
    active = bsz > 0 or ntp > 0
    assert graph.begin_decode_step(torch.ones(bsz, 1, dtype=torch.int64)) is active
    assert graph._step_active is active
    if active:
        assert graph._step_bucket == expected and graph._step_bsz == bsz
        assert graph._statics[expected].num_valid_tokens.item() == bsz
        graph._require_signature.assert_called_once_with(
            phase.gpu_paged_kv_manager, phase.gpu_paged_kv_manager_aux,
        )
    graph._warn_fallback.assert_not_called()
