"""CPU contracts for opt-in HY4 speculative weights, taps and flat verify queries."""

import ast
import inspect
import json
import sys
import textwrap
from contextlib import nullcontext
from dataclasses import fields
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from batchgen.models.hy.hy_v4 import hy_v4_parameter_server as ps
from batchgen.models.hy.hy_v4 import serving_attn as sa
from batchgen.models.hy.hy_v4 import decode_cuda_graph as graphs
from batchgen.models.hy.hy_v4.config import HyV4Config
from batchgen.models.hy.hy_v4.hy_v4_native import PublishedWeights
from batchgen.models.hy.hy_v4.hy_v4_publication import build_publication_manifest
from batchgen.models.hy.hy_v4.model import (
    HyV4ForCausalLM, HyV4HCHead, HyV4Model, hc_prepare_input, project_lm_head,
)
from batchgen.models.hy.hy_v4.weight_map import (
    GROUP_DFLY, GROUP_IHC, GROUP_VIT, _DFLY_FIXED, _DFLY_PER_LAYER,
    classify, expected_tensor_names, refuse_deferred_key,
)
from batchgen.models.hy.hy_v4.weights import _target_name


@pytest.fixture(autouse=True)
def forbid_cuda_execution(monkeypatch):
    def unexpected_cuda(*args, **kwargs):
        pytest.fail("spec seam tests must not initialize CUDA")
    monkeypatch.setattr(torch.cuda, "_lazy_init", unexpected_cuda)


def tiny_config():
    return HyV4Config(
        vocab_size=23, hidden_size=16, num_hidden_layers=3,
        num_attention_heads=2, num_key_value_heads=2, q_lora_rank=8,
        kv_lora_rank=8, qk_nope_head_dim=4, qk_rope_head_dim=4,
        qk_head_dim=8, compressed_kv_dim=12, v_head_dim=4,
        index_n_heads=2, index_head_dim=8, index_topk=8,
        indexer_types=["full", "shared", "full"],
        intermediate_size=24, moe_intermediate_size=8,
        first_k_dense_replace=1, n_routed_experts=2, num_local_experts=2,
        n_shared_experts=1, num_experts_per_tok=1, hc_mult=4,
        dfly_config={"dfly_num_hidden_layers": 5, "dfly_enable_ihc": False},
    )


def dfly_names(cfg):
    return set(_DFLY_FIXED) | {
        f"model.dfly_layers.{i}.{suffix}"
        for i in range(cfg.dfly_config["dfly_num_hidden_layers"])
        for suffix in _DFLY_PER_LAYER
    }


@pytest.fixture
def checkpoint(tmp_path):
    cfg = tiny_config()
    fixture = Path(__file__).resolve().parents[1] / "unit/models/hy_v4/hf_config_tencent_hy4.json"
    hf = json.loads(fixture.read_text())
    text = hf["text_config"]
    for field in fields(cfg):
        if field.name in text and field.name != "model_type":
            text[field.name] = getattr(cfg, field.name)
    text["mlp_layer_types"] = ["dense", "sparse", "sparse"]
    hf.update(cfg.dfly_config)
    (tmp_path / "config.json").write_text(json.dumps(hf))
    params = dict(ps._build_skeleton(cfg).named_parameters())
    from batchgen.models.hy.hy_v4.hy_v4_publication import _dfly_parameters
    dfly_params = _dfly_parameters(cfg)
    shards = [{}, {}]
    for i, name in enumerate(sorted(expected_tensor_names(cfg))):
        group, deferred = classify(name)
        if group == GROUP_VIT:
            continue
        fp32 = group != GROUP_DFLY and (
            group == GROUP_IHC or name.endswith("learnable_sink_param")
            or name.endswith("e_score_correction_bias"))
        dtype = torch.float32 if fp32 else torch.bfloat16
        # Publication and the head must agree on every checkpoint shape.
        shape = tuple(dfly_params[name].shape if deferred else params[_target_name(name)].shape)
        shards[i % 2][name] = torch.full(shape, (i % 13) / 16, dtype=dtype)
    index = {}
    for i, shard in enumerate(shards):
        filename = f"weights-{i}.safetensors"
        save_file(shard, tmp_path / filename)
        index.update(dict.fromkeys(shard, filename))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    return tmp_path, cfg, index


@pytest.mark.parametrize("load_dfly", [False, True])
def test_dfly_loading_and_publication(checkpoint, monkeypatch, load_dfly):
    directory, cfg, index = checkpoint
    fetched = []
    real_open = ps.safe_open

    class Reader:
        def __init__(self, *args, **kwargs):
            self.reader = real_open(*args, **kwargs)

        def __enter__(self):
            self.reader.__enter__()
            return self

        def __exit__(self, *args):
            return self.reader.__exit__(*args)

        def keys(self):
            return self.reader.keys()

        def get_slice(self, name):
            return self.reader.get_slice(name)

        def get_tensor(self, name):
            fetched.append(name)
            return self.reader.get_tensor(name)

    monkeypatch.setattr(ps, "safe_open", Reader)
    names = dfly_names(cfg)
    for name in names:
        assert classify(name, load_dfly=load_dfly) == (GROUP_DFLY, not load_dfly)
        if load_dfly:
            refuse_deferred_key(name, load_dfly=True)
        else:
            with pytest.raises(NotImplementedError, match="dfly"):
                refuse_deferred_key(name)
    with pytest.raises(NotImplementedError, match="vit"):
        refuse_deferred_key("vit", load_dfly=load_dfly)
    server = ps.HyV4ParameterServer(directory, cfg, load_dfly=load_dfly)
    assert names.intersection(fetched) == (names if load_dfly else set())
    assert server.load_summary["deferred"][GROUP_DFLY] == (0 if load_dfly else len(names))
    if load_dfly:
        assert set(server.dfly_state_dict) == names
        for name, tensor in server.get_weights("dfly").items():
            assert tensor is server.dfly_state_dict[name]
            assert tensor is server.skeleton_state_dict[name]
            torch.testing.assert_close(tensor, load_file(directory / index[name])[name])
        model = HyV4ForCausalLM(cfg, dfly_state_dict=server.dfly_state_dict)
        assert model.get_spec_target_interface()["dfly_state_dict"].keys() == names
        assert all(model.dfly_state_dict[n] is server.dfly_state_dict[n] for n in names)
    else:
        assert server.dfly_state_dict is None
        with pytest.raises(NotImplementedError):
            server.get_weights("dfly")
    fetched.clear()
    manifest = build_publication_manifest(directory, cfg, load_dfly=load_dfly)
    assert fetched == []  # Publication planning only reads headers.
    records = {name: record for shard in manifest.shards for name, record in shard.records.items()}
    assert names.intersection(records) == (names if load_dfly else set())
    converted = directory / "converted"
    converted.mkdir()
    for shard in manifest.shards:
        tensors = load_file(shard.source_path)
        with (converted / shard.bin_name).open("wb") as stream:
            for extent in shard.extents:
                stream.write(tensors[extent.source_name].view(torch.uint8).numpy().tobytes())
        (converted / shard.json_name).write_text(json.dumps(shard.metadata()))
    manifest.validate_converted(converted)
    if load_dfly:
        for name in names:
            assert records[name].module_key is None
            assert records[name].tensor.dtype == str(server.dfly_state_dict[name].dtype).removeprefix("torch.")
        published = PublishedWeights(None, server.skeleton_state_dict, load_dfly=True)
        assert published.get_weights("dfly").keys() == names
        with pytest.raises(NotImplementedError):
            PublishedWeights(None, server.skeleton_state_dict).get_weights("dfly")


def test_dfly_missing_key_and_wrong_precision_fail(checkpoint):
    directory, cfg, index = checkpoint
    missing = {n: shard for n, shard in index.items() if n != _DFLY_FIXED[0]}
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": missing}))
    for load in (ps.HyV4ParameterServer, build_publication_manifest):
        with pytest.raises(ValueError, match="missing"):
            load(directory, cfg, load_dfly=True)
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    name = "model.dfly_layers.0.self_attn.learnable_sink_param"
    shard = directory / index[name]
    tensors = load_file(shard)
    tensors[name] = tensors[name].half()
    save_file(tensors, shard)
    for load in (ps.HyV4ParameterServer, build_publication_manifest):
        with pytest.raises(ValueError, match="BF16|F32"):
            load(directory, cfg, load_dfly=True)
    with pytest.raises(ValueError, match="every configured"):
        HyV4ForCausalLM(cfg, dfly_state_dict={})
    with pytest.raises(ValueError, match="missing"):
        PublishedWeights(None, {}, load_dfly=True)


@pytest.mark.parametrize("sink_dtype", [torch.bfloat16, torch.float32])
def test_dfly_sink_checkpoint_precision_is_preserved(checkpoint, sink_dtype):
    directory, cfg, index = checkpoint
    for filename in set(index.values()):
        tensors = load_file(directory / filename)
        for name in tensors:
            if name.startswith("model.dfly_layers.") and name.endswith(".learnable_sink_param"):
                tensors[name] = tensors[name].to(sink_dtype)
        save_file(tensors, directory / filename)
    server = ps.HyV4ParameterServer(directory, cfg, load_dfly=True)
    model = HyV4ForCausalLM(cfg, dfly_state_dict=server.dfly_state_dict)
    assert all(t.dtype == sink_dtype for n, t in model.get_spec_target_interface()["dfly_state_dict"].items()
               if n.endswith(".learnable_sink_param"))


def test_main_sink_rejects_bf16_in_both_raw_loaders(checkpoint):
    directory, cfg, index = checkpoint
    name = "model.layers.0.self_attn.learnable_sink_param"
    tensors = load_file(directory / index[name])
    tensors[name] = tensors[name].bfloat16()
    save_file(tensors, directory / index[name])
    for load in (ps.HyV4ParameterServer, build_publication_manifest):
        with pytest.raises(ValueError, match="dtype mismatch.*expected F32"):
            load(directory, cfg, load_dfly=True)


@pytest.mark.parametrize("name", sorted(dfly_names(tiny_config())))
def test_every_dfly_shape_is_checked_by_both_raw_loaders(checkpoint, name):
    directory, cfg, index = checkpoint
    tensors = load_file(directory / index[name])
    tensors[name] = tensors[name].reshape(-1)[:1]
    # Confidence bias is already [1]; make even that shape invalid.
    tensors[name] = tensors[name].reshape(1, 1, 1)
    save_file(tensors, directory / index[name])
    for load in (ps.HyV4ParameterServer, build_publication_manifest):
        with pytest.raises(ValueError, match="shape mismatch"):
            load(directory, cfg, load_dfly=True)


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_opt_in_dfly_reaches_phase_model_without_dtype_conversion(checkpoint, monkeypatch, phase):
    from batchgen.models.hy.hy_v4.hy_v4_initializer import HyV4Initializer
    from batchgen.contracts.phase_lifecycle import PhaseEnterContext, PhaseKey
    from tests.unit.models.hy_v4.test_hy_v4_host_construction import _args, _build_manager

    initializer = HyV4Initializer(_args(checkpoint, load_dfly=True, requested_weight_keys=("dfly",)))
    manager = _build_manager(initializer)
    monkeypatch.setattr(manager, "_cuda_device", lambda operation: torch.device("cpu"))
    model, _ = manager.phase_enter(PhaseKey(phase, "streamed"), PhaseEnterContext(max_num_seq=2))
    state = model.get_spec_target_interface()["dfly_state_dict"]
    assert state.keys() == dfly_names(checkpoint[1])
    for name, tensor in state.items():
        source = initializer.parameter_server.dfly_state_dict[name]
        assert tensor.dtype == source.dtype
        torch.testing.assert_close(tensor, source, rtol=0, atol=0)


class CarrierLayer(nn.Module):
    def __init__(self, cfg, index):
        super().__init__()
        self.cfg, self.index = cfg, index

    def forward(self, x, **kwargs):
        return hc_prepare_input(x, self.cfg.hc_mult, self.cfg.hidden_size).add_(self.index + 1)


@pytest.mark.parametrize("collapse", [True, False])
def test_eager_taps_are_snapshots_and_default_is_unchanged(collapse):
    cfg = tiny_config()
    model = HyV4Model(cfg)
    model.layers = nn.ModuleList(CarrierLayer(cfg, i) for i in range(3))
    ids = torch.tensor([1, 2, 3])
    vanilla = model(ids)
    final, captured = model(ids, capture_layer_indices=(2, 0), capture_collapse_ihc=collapse)
    torch.testing.assert_close(final, vanilla, rtol=0, atol=0)
    base = hc_prepare_input(model.embed_tokens(ids), 4, cfg.hidden_size)
    for idx, increment in ((0, 1), (2, 6)):
        expected = base + increment
        torch.testing.assert_close(captured[idx], model.hc_head(expected) if collapse else expected)
    assert captured[0].shape == ((3, cfg.hidden_size) if collapse else (3, 4, cfg.hidden_size))
    model(ids + 1)
    torch.testing.assert_close(captured[0], model.hc_head(base + 1) if collapse else base + 1)
    assert isinstance(vanilla, torch.Tensor)


@pytest.mark.parametrize("indices", [(-1,), (3,), (0, 0), (True,), (1.0,), [0]])
def test_capture_indices_fail_before_embedding(indices):
    model = HyV4Model(tiny_config())
    with pytest.raises((ValueError, TypeError), match="capture_layer_indices"):
        model(torch.tensor([10000]), capture_layer_indices=indices)
    with pytest.raises((ValueError, TypeError), match="capture_layer_indices"):
        graph_owner(tiny_config(), indices)


def graph_owner(cfg, indices=(), collapse=True, model=None):
    return graphs.HyV4DecodeStepGraph(
        model=model or nn.Module(), model_config=cfg, device=torch.device("cpu"),
        rank=0, world_size=1, tp_size=1, tp_rank=0, tp_group=None,
        max_context_length=128, shared_expert_weights={}, buckets=(2,),
        capture_layer_indices=indices, capture_collapse_ihc=collapse,
    )


def stub_module(monkeypatch, name, **functions):
    mod = ModuleType(name)
    mod.__dict__.update(functions)
    monkeypatch.setitem(sys.modules, name, mod)


def install_page_transform(monkeypatch):
    calls = []

    def transform(table, lengths, topk, physical, valid, *, page_size, **kwargs):
        calls.append((table, physical, valid))
        width = topk.shape[1]
        slots = torch.arange(width).expand_as(topk)
        logical = torch.where(lengths[:, None] <= width, slots, topk)
        logical_page = logical.clamp(min=0) // page_size
        pages = table.gather(1, logical_page.clamp(max=table.shape[1] - 1).long())
        live = ((slots < lengths[:, None].clamp(max=width)) & (logical >= 0)
                & (logical < lengths[:, None]) & (logical_page < table.shape[1]) & (pages >= 0))
        physical.copy_(torch.where(live, pages * page_size + logical.clamp(min=0) % page_size, -1))
        valid.copy_(lengths.clamp(max=width))
    stub_module(monkeypatch, "batchgen_kernels.attention.dsa.selected_page_table",
                transform_selected_positions_out=transform)
    return calls


def install_sparse_cpu_attention(monkeypatch, cfg):
    def reference(qr, qa, blocked, physical, lens, scale, *, return_lse):
        assert return_lse
        flat = blocked.reshape(-1, cfg.compressed_kv_dim).float()
        q = torch.cat((qa[:, 0], qr[:, 0]), dim=-1).float()
        keys = flat[physical.clamp_min(0).long()]
        scores = torch.einsum("nhd,nsd->nhs", q, keys) * scale
        scores.masked_fill_(torch.arange(physical.shape[1])[None, None, :] >= lens[:, None, None], -torch.inf)
        out = torch.einsum("nhs,nsl->nhl", scores.softmax(-1), keys[..., :cfg.kv_lora_rank])
        return out[:, None].bfloat16(), scores.logsumexp(-1)
    monkeypatch.setattr(sa, "sparse_mla_decode", reference)


@pytest.mark.parametrize("change", ["same", "table", "page_size", "topk_only", "missing_lengths"])
def test_verify_physical_indices_reuse_matches_recomputation(monkeypatch, change):
    torch.manual_seed(37)
    cfg = tiny_config()
    attn = bf16_model(cfg).model.layers[0].self_attn
    transforms = install_page_transform(monkeypatch)
    install_sparse_cpu_attention(monkeypatch, cfg)
    hidden = torch.randn(3, cfg.hidden_size, dtype=torch.bfloat16)
    lengths = torch.tensor([0, 5, 12], dtype=torch.int32)
    table = torch.tensor([[2, 0], [1, 2], [0, 1]], dtype=torch.int32)
    cache = torch.randn(3, 8, 1, cfg.compressed_kv_dim, dtype=torch.bfloat16)
    selected = torch.tensor([[-1] * 8, [0, 1, 2, 3, 4, -1, -1, -1],
                             [11, 9, 7, 5, 3, 1, 0, 2]], dtype=torch.int32)
    writes = []
    context = sa.HyV4VerifyAttentionContext(cache, table, lambda *a: writes.append(a), lambda *a: selected)
    state = sa.HyV4ServingIndexerState()
    cos, sin = torch.ones(3, 2), torch.zeros(3, 2)
    with torch.no_grad():
        full = sa.verify_sparse_mla(attn, hidden, cos, sin, causal_lengths=lengths,
                                    context=context, indexer_state=state, full=True)
        assert len(transforms) == 1
        physical, valid = state.physical_indices, state.valid_lengths
        assert physical is transforms[0][1] and valid is transforms[0][2]
        context.select_topk = None
        if change == "table":
            context.block_table = table.roll(1, 0)
        elif change == "page_size":
            context.blocked_k = torch.randn(3, 16, 1, cfg.compressed_kv_dim, dtype=torch.bfloat16)
        elif change == "topk_only":
            state = sa.HyV4ServingIndexerState(topk_indices=selected)
        elif change == "missing_lengths":
            state.valid_lengths = None
        shared = sa.verify_sparse_mla(attn, hidden, cos, sin, causal_lengths=lengths,
                                      context=context, indexer_state=state, full=False)
        assert len(transforms) == (1 if change == "same" else 2)
        if change == "same":
            assert state.physical_indices is physical and state.valid_lengths is valid
            torch.testing.assert_close(shared, full, rtol=0, atol=0)
        reference = sa.verify_sparse_mla(attn, hidden, cos, sin, causal_lengths=lengths,
            context=context, indexer_state=sa.HyV4ServingIndexerState(topk_indices=selected), full=False)
        torch.testing.assert_close(shared, reference, rtol=0, atol=0)
        count = len(transforms)
        sa.verify_sparse_mla(attn, hidden, cos, sin, causal_lengths=lengths,
                             context=context, indexer_state=state, full=False)
        assert len(transforms) == count
        context.select_topk = lambda *a: selected.flip(1).contiguous()
        sa.verify_sparse_mla(attn, hidden, cos, sin, causal_lengths=lengths,
                             context=context, indexer_state=state, full=True)
        assert len(transforms) == count + 1  # each full layer replaces the cached selection
    assert len(writes) == 5


def test_empty_verify_clears_full_physical_state_without_projection(monkeypatch):
    cfg = tiny_config()
    stale = torch.ones(1, dtype=torch.int32)
    state = sa.HyV4ServingIndexerState(physical_indices=stale, valid_lengths=stale,
                                     physical_block_table=stale, physical_page_size=64)
    monkeypatch.setattr(sa, "project_mla_2d_with_gate", lambda *a: pytest.fail("empty verify projected QKV"))
    for full in (True, False):
        result = sa.verify_sparse_mla(SimpleNamespace(config=cfg), torch.empty(0, 16), None, None,
            causal_lengths=torch.empty(0, dtype=torch.int32), context=None, indexer_state=state, full=full)
        assert result.shape == (0, 16)
        assert state.topk_indices.shape == (0, cfg.index_topk)
        assert state.physical_indices is None and state.valid_lengths is None
        assert state.physical_block_table is None and state.physical_page_size is None


@pytest.mark.parametrize("bound", [4, 8])
def test_dense_short_selection_matches_scorer_and_sparse_decode(monkeypatch, bound):
    import importlib.util
    from batchgen.models.hy.hy_v4 import serving_indexer as si
    from tests.speculative.test_hotpath_contracts import verify_context_fixture, accepted_offload

    logits_path = Path(__file__).resolve().parents[2] / "batchgen_kernels/attention/dsa/paged_mqa_logits.py"
    spec = importlib.util.spec_from_file_location("_test_paged_mqa_logits", logits_path)
    logits_mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "_test_paged_mqa_logits", logits_mod)
    spec.loader.exec_module(logits_mod)
    topk_from_logits_reference = logits_mod.topk_from_logits_reference

    torch.manual_seed(83)
    cfg = tiny_config()
    attn = bf16_model(cfg).model.layers[0].self_attn
    attn.indexer = SimpleNamespace(index_n_heads=cfg.index_n_heads, index_head_dim=cfg.index_head_dim)
    lengths = torch.tensor([0, 1, bound - 1, bound], dtype=torch.int32)
    hidden = torch.randn(4, cfg.hidden_size, dtype=torch.bfloat16)
    q = torch.randn(4, cfg.q_lora_rank, dtype=torch.bfloat16)
    cos, sin = torch.ones(4, 2), torch.zeros(4, 2)
    contexts, view, _, _ = verify_context_fixture("hy4", 2, width=2)
    contexts.model.config.index_topk = cfg.index_topk
    contexts.auxiliary.config.page_size_tokens = 4
    offload = accepted_offload(contexts, {7: bound - 2, 3: 0})
    offload.begin(view)
    monkeypatch.setattr(si, "write_decode_index_keys_fp8", lambda *a, **kw:
                        (torch.ones(4, 8, dtype=torch.float8_e4m3fn), torch.ones(4)))
    actual = contexts._hy_select(view, SimpleNamespace(write=lambda *a, **kw: None), 0,
        attn, q, hidden, cos, sin, lengths)
    # Execute the real scorer wrapper and its padding/clamping around a CPU
    # implementation of the documented production top-k contract.
    scorer_calls = []
    def scorer(**kw):
        scorer_calls.append(kw)
        logits = torch.randn(4, bound)
        kw["top_k_indices"].copy_(topk_from_logits_reference(logits, kw["cache_seqlens"], kw["topk"]))
    stub_module(monkeypatch, "batchgen_kernels.attention.dsa.paged_mqa_scorer",
                paged_mqa_score_and_topk_out=scorer)
    monkeypatch.setattr(si, "project_index_q_and_gates", lambda *a:
                        (torch.randn(4, cfg.index_n_heads, cfg.index_head_dim), torch.ones(4, cfg.index_n_heads)))
    scored = si.score_decode_long_rows(attn.indexer, hidden, q, cos, sin, cache_seqlens=lengths,
        max_seqlen=bound, aux_blocked_k=None, aux_page_table=torch.zeros(4, 2, dtype=torch.int32),
        aux_slots=torch.arange(4, dtype=torch.int32), page_size=4, index_topk=cfg.index_topk).int()
    assert len(scorer_calls) == 1
    torch.testing.assert_close(actual, scored, rtol=0, atol=0)
    transforms = install_page_transform(monkeypatch)
    install_sparse_cpu_attention(monkeypatch, cfg)
    table = torch.tensor([[1, 0], [0, 1], [2, 0], [1, 2]], dtype=torch.int32)
    cache = torch.randn(3, 4, 1, cfg.compressed_kv_dim, dtype=torch.bfloat16)
    with torch.no_grad():
        _, q_nope, q_rope, _ = sa.project_mla_2d(attn, hidden, cos, sin)
        outputs = [sa.decode_sparse_mla(attn, hidden, q_nope, q_rope, cache,
                   table, lengths, selected, 4, return_physical=True) for selected in (actual, scored)]
    assert len(transforms) == 2
    for dense, reference in zip(*outputs):
        torch.testing.assert_close(dense, reference, rtol=0, atol=0)


@pytest.mark.parametrize("collapse", [True, False])
def test_graph_copies_taps_in_layer_loop_and_exports_static_outputs(monkeypatch, collapse):
    cfg = tiny_config()
    cfg.num_hidden_layers, cfg.hidden_size = 78, 6144
    cfg.indexer_types = ["full" if i in (0, 1, *range(5, 78, 4)) else "shared" for i in range(78)]
    cfg.first_k_dense_replace = 78
    inner = nn.Module()
    inner.embed_tokens = nn.Embedding(4, 6144, dtype=torch.bfloat16)
    inner.hc_head, inner.norm = HyV4HCHead(cfg), nn.Identity()

    class Pre(nn.Module):
        def __init__(self):
            super().__init__()
            self.hc_fn = SimpleNamespace(weight=None)
            self.hc_scale = self.hc_base = None
            self.magnitude = 1.0
            self.hc_eps = self.layernorm_epsilon = 1e-6

    # The capture loop now calls the fused pre/norm seam directly. Keep the
    # same deterministic carrier transform while exercising the real loop.
    monkeypatch.setattr(graphs, "fused_ihc_pre_rmsnorm",
                        lambda x, *a, **kw: (x[:, 0], torch.ones(x.shape[:2])))
    def _fused_post_and_pre(sub_out, x, prev_post, *a, num_valid_tokens=None, **kw):
        graphs.hy4_hc_post(sub_out, x, prev_post, inplace=True, num_valid_tokens=num_valid_tokens)
        return x[:, 0], torch.ones(x.shape[:2])
    monkeypatch.setattr(graphs, "fused_ihc_post_and_pre_rmsnorm", _fused_post_and_pre)
    norm = SimpleNamespace(weight=None, variance_epsilon=1e-6)

    class MLP(nn.Module):
        def forward(self, x):
            return torch.ones_like(x)

    rotary = SimpleNamespace(_cos_cache=torch.ones(128, 2), _sin_cache=torch.zeros(128, 2))
    attn = SimpleNamespace(rotary_emb=rotary, num_heads=2, softmax_scale=1.0, indexer=object())
    inner.layers = [SimpleNamespace(
        hc_attn_layer=Pre(), hc_mlp_layer=Pre(), input_layernorm=norm,
        post_attention_layernorm=norm, mlp=MLP(), self_attn=SimpleNamespace(module=attn),
    ) for _ in range(78)]
    owner = graph_owner(cfg, (0, 77), collapse, model=SimpleNamespace(model=inner))
    owner._max_pages = owner._max_aux_pages = 2
    owner._page_size = owner._aux_page_size = 64
    owner._primary_k_caches = [torch.zeros(2, 64, 1, 12, dtype=torch.bfloat16)] * 78
    owner._kv_key_buffer = torch.empty(78, 2, 1, 1, 12, dtype=torch.bfloat16)
    owner._aux_k_caches = {i: torch.empty(2, 64, 8) for i in owner.full_layers}
    owner._index_key_buffer = torch.empty(21, 2, 8, dtype=torch.float8_e4m3fn)
    owner._index_scale_buffer = torch.empty(21, 2, dtype=torch.float32)
    monkeypatch.setattr(graphs, "write_decode_index_keys_fp8", lambda *a, **kw: None)
    monkeypatch.setattr(graphs, "project_index_q_and_gates", lambda *a: (torch.zeros(2, 2, 8), None))
    monkeypatch.setattr(graphs, "quantize_index_q_and_fold_gates", lambda q, g: (q, g))
    stub_module(monkeypatch, "batchgen_kernels.attention.dsa.paged_mqa_scorer",
                paged_mqa_score_and_topk_prepared_out=lambda **kw: None,
                paged_mqa_step_prologue_out=lambda **kw: None)
    install_page_transform(monkeypatch)
    stub_module(monkeypatch, "batchgen_kernels.triton.kv_cache",
                run_paged_kv_token_update_fused=lambda **kw: None)
    monkeypatch.setattr(graphs, "project_mla_2d_with_gate",
                        lambda m, h, c, s: (None, h, h, h[:, :12], None))
    monkeypatch.setattr(graphs, "absorb_q", lambda m, q: q)
    monkeypatch.setattr(graphs, "sparse_mla_decode", lambda *a, **kw: (None, None))
    monkeypatch.setattr(graphs, "finish_absorbed_with_sink", lambda m, o, l, h, **kw: torch.ones_like(h))
    segment = graphs._HyV4WholeSegment(owner, sparse=True)
    segment.setup_static_buffers(2)
    st = owner._statics[2]
    output = segment.forward(input_ids=torch.tensor([[1], [2]]), num_valid_tokens=torch.tensor([1]))
    assert set(output) == set(segment.get_static_output_specs(2))
    first = output["capture_layer_000_hidden"].clone()
    assert first.shape == ((2, 6144) if collapse else (2, 4, 6144))
    assert torch.count_nonzero(first[1]) == 0
    assert not torch.equal(first, output["capture_layer_077_hidden"])
    vanilla = owner._forward_body(
        st, input_ids=torch.tensor([[1], [2]]), num_valid_tokens=torch.tensor([1]), sparse=True,
    )
    assert isinstance(vanilla, torch.Tensor)
    torch.testing.assert_close(vanilla, output["hidden_states"], rtol=0, atol=0)
    raw = hc_prepare_input(inner.embed_tokens(torch.tensor([1, 2])), 4, 6144)
    raw[1] = 0
    raw[0].add_(1).add_(1)
    torch.testing.assert_close(first, inner.hc_head(raw) if collapse else raw)
    ptr = st.capture_outputs["capture_layer_000_hidden"].data_ptr()
    segment.forward(input_ids=torch.tensor([[2], [1]]), num_valid_tokens=torch.tensor([2]))
    assert st.capture_outputs["capture_layer_000_hidden"].data_ptr() == ptr
    with pytest.raises(ValueError, match="allocated before"):
        owner._forward_body(st, input_ids=torch.ones(2, 1, dtype=torch.int64),
                            num_valid_tokens=torch.tensor([2]), sparse=True,
                            capture_layer_indices=(0,), capture_collapse_ihc=not collapse)
    plain = graph_owner(cfg)
    assert set(graphs._HyV4WholeSegment(plain, sparse=True).get_static_output_specs(2)) == {"hidden_states"}
    assert plain._build_bucket_statics(2).capture_outputs is None


@pytest.mark.parametrize("batch", [1, 8, 32])
@pytest.mark.parametrize("k", [1, 3, 15])
def test_pinned_verify_flat_rows_causal_lengths_and_wiring(monkeypatch, batch, k):
    cfg_path = Path(__file__).resolve().parents[1] / "unit/models/hy_v4/hf_config_tencent_hy4.json"
    cfg = HyV4Config.from_hf(json.loads(cfg_path.read_text()))
    assert (cfg.num_hidden_layers, cfg.hidden_size, cfg.hc_mult, cfg.compressed_kv_dim) == (78, 6144, 4, 576)
    assert [i for i, kind in enumerate(cfg.indexer_types) if kind == "full"] == [0, 1, *range(5, 78, 4)]
    assert cfg.index_head_dim + 4 == 132
    assert cfg.dfly_config["dfly_num_hidden_layers"] == 5
    n = batch * (k + 1)
    prefix = torch.arange(batch, dtype=torch.int32) * 3 + 61
    lengths = sa.verify_causal_lengths(prefix, k + 1)
    torch.testing.assert_close(lengths.reshape(batch, k + 1),
                               prefix[:, None] + torch.arange(1, k + 2, dtype=torch.int32))
    hidden = torch.zeros(n, 6144, dtype=torch.bfloat16)
    events = []
    module = SimpleNamespace(config=cfg, softmax_scale=0.125)
    kv = torch.zeros(batch * 2, 64, 1, 576, dtype=torch.bfloat16)
    table = torch.zeros(n, 8, dtype=torch.int32)
    topk = torch.arange(8, dtype=torch.int32).expand(n, -1).contiguous()

    gate_sentinel = torch.zeros(n, 2, 128, dtype=torch.bfloat16)

    def project(m, h, cos, sin):
        events.append("project")
        assert h is hidden
        return (
            h[:, :1536],
            h[:, :384].reshape(n, 2, 192),
            h[:, :128].reshape(n, 2, 64),
            h[:, :576],
            gate_sentinel,
        )

    def write(new_kv, positions):
        events.append("write")
        assert new_kv.shape == (n, 576) and new_kv.dtype == torch.bfloat16
        torch.testing.assert_close(positions, lengths - 1)

    def select(q, h, c, s, lens):
        events.append("select")
        assert lens is lengths
        return topk

    def absorb(m, q):
        events.append("absorb")
        return torch.zeros(n, 2, 512, dtype=torch.bfloat16)

    def kernel(qr, qa, bk, physical, valid, scale, **kwargs):
        events.append("attention")
        assert qr.shape == (n, 1, 2, 64) and qa.shape == (n, 1, 2, 512)
        assert bk is kv and kwargs["return_lse"] is True
        torch.testing.assert_close(valid, lengths.clamp(max=8))
        return qa, torch.zeros(n, 2, 1)

    comm = object()

    def finish(m, o, lse, h, *, tp_comm, gate_logits=None):
        events.append("finish")
        assert tp_comm is comm and h is hidden and lse.dtype == torch.float32
        assert gate_logits is gate_sentinel
        return h

    install_page_transform(monkeypatch)
    for name, fn in (("project_mla_2d_with_gate", project), ("absorb_q", absorb),
                     ("sparse_mla_decode", kernel), ("finish_absorbed_with_sink", finish)):
        monkeypatch.setattr(sa, name, fn)
    context = sa.HyV4VerifyAttentionContext(kv, table, write, select, comm)
    state = sa.HyV4ServingIndexerState()
    assert sa.verify_sparse_mla(module, hidden, None, None, causal_lengths=lengths,
                               context=context, indexer_state=state, full=True) is hidden
    assert events == ["project", "write", "select", "absorb", "attention", "finish"]
    context.select_topk = None
    events.clear()
    sa.verify_sparse_mla(module, hidden, None, None, causal_lengths=lengths,
                         context=context, indexer_state=state, full=False)
    assert events == ["project", "write", "absorb", "attention", "finish"]


def bf16_model(cfg):
    model = HyV4ForCausalLM(cfg).bfloat16()
    # The production skeleton intentionally leaves fused experts uninitialized.
    with torch.no_grad():
        for layer in model.model.layers[cfg.first_k_dense_replace:]:
            layer.mlp.experts_gate_up.normal_(0, 0.02)
            layer.mlp.experts_down.normal_(0, 0.02)
            layer.mlp.gate.weight.normal_(0, 0.02)
            layer.mlp.gate.e_score_correction_bias.data = layer.mlp.gate.e_score_correction_bias.float()
    model.model.hc_head.float()
    for layer in model.model.layers:
        layer.hc_attn_layer.float()
        layer.hc_mlp_layer.float()
        layer.self_attn.learnable_sink_param.data = layer.self_attn.learnable_sink_param.float()
    return model


@pytest.mark.parametrize("collapse", [False, True])
@pytest.mark.parametrize("width", [1, 4])
def test_verify_interface_numerical_causality_and_sink(monkeypatch, collapse, width):
    torch.manual_seed(11)
    cfg = tiny_config()
    model = bf16_model(cfg)
    iface = model.get_spec_target_interface()
    assert iface["embed_tokens"] is model.model.embed_tokens
    assert iface["dfly_config"] is cfg.dfly_config
    assert iface["dfly_state_dict"] is None
    assert iface["has_linear_attention_state"] is False
    hidden = torch.randn(3, cfg.hidden_size, dtype=torch.bfloat16)
    assert torch.equal(iface["lm_head"](hidden), project_lm_head(model.lm_head, hidden, enable_fp32=True))
    assert iface["lm_head"](hidden).dtype == torch.float32
    cfg.enable_lm_head_fp32 = False
    assert model.get_spec_target_interface()["lm_head"](hidden).dtype == torch.bfloat16
    cfg.enable_lm_head_fp32 = True
    install_page_transform(monkeypatch)
    kernel_calls = []

    def reference(qr, qa, blocked, physical, lens, scale, *, return_lse):
        kernel_calls.append(lens.clone())
        flat = blocked.reshape(-1, cfg.compressed_kv_dim).float()
        q = torch.cat((qa[:, 0], qr[:, 0]), dim=-1).float()
        keys = flat[physical.long()]
        scores = torch.einsum("nhd,nsd->nhs", q, keys) * scale
        scores.masked_fill_(torch.arange(physical.shape[1])[None, None, :] >= lens[:, None, None], -torch.inf)
        out = torch.einsum("nhs,nsl->nhl", scores.softmax(-1), keys[..., :cfg.kv_lora_rank])
        return out[:, None].bfloat16(), scores.logsumexp(-1)

    monkeypatch.setattr(sa, "sparse_mla_decode", reference)
    batch, page = 2, 16
    contexts, writes, selections = [], [], []
    prefix = torch.tensor([2, 5], dtype=torch.int32)
    table = torch.arange(batch, dtype=torch.int32)[:, None].repeat_interleave(width, 0)
    rows = torch.arange(batch).repeat_interleave(width)
    for i in range(cfg.num_hidden_layers):
        cache = torch.randn(batch, page, 1, cfg.compressed_kv_dim, dtype=torch.bfloat16)

        def writer(new, positions, cache=cache, i=i):
            writes.append(i)
            cache[rows, positions.long(), 0] = new

        def selector(q, h, c, s, lengths, i=i):
            selections.append(i)
            torch.testing.assert_close(lengths, sa.verify_causal_lengths(prefix, width))
            return (lengths[:, None] - 1 - torch.arange(cfg.index_topk)).clamp(min=0).int()

        contexts.append(sa.HyV4VerifyAttentionContext(
            cache, table, writer, selector if cfg.indexer_types[i] == "full" else None,
        ))
    ids = torch.arange(1, batch * width + 1).reshape(batch, width)
    call = dict(prefix_lengths=prefix, attention_contexts=contexts,
                capture_layer_indices=(0, 2), capture_collapse_ihc=collapse)
    with torch.no_grad():
        first = iface["verify_forward"](ids, **call)
        changed = ids.clone()
        changed[:, -1] += 1
        second = iface["verify_forward"](changed, **call)
    assert first["logits"].shape == (batch * width, cfg.vocab_size)
    assert first["logits"].dtype == torch.float32
    torch.testing.assert_close(first["logits"].view(batch, width, -1)[:, :-1],
                               second["logits"].view(batch, width, -1)[:, :-1], rtol=0, atol=0)
    assert not torch.equal(first["logits"], second["logits"])
    assert writes == [0, 1, 2] * 2 and selections == [0, 2] * 2
    assert first["captured_hidden_states"][0].shape == ((batch * width, 16) if collapse else (batch * width, 4, 16))
    assert len(kernel_calls) == 6
    changed[1] = 10
    with torch.no_grad():
        third = iface["verify_forward"](changed, **call)
    torch.testing.assert_close(second["logits"][:width], third["logits"][:width], rtol=0, atol=0)
    assert model.model.layers[0].self_attn.learnable_sink_param.dtype == torch.float32
    with torch.no_grad():
        model.model.layers[0].self_attn.learnable_sink_param.fill_(20)
        sunk = iface["verify_forward"](ids, **call)
    assert not torch.equal(sunk["logits"], first["logits"])


def test_verify_fail_fast_before_kv_writes():
    cfg = tiny_config()
    model = bf16_model(cfg)
    with pytest.raises(ValueError, match="one attention context"):
        model.verify_forward(torch.ones(1, 2, dtype=torch.int64),
                             prefix_lengths=torch.zeros(1, dtype=torch.int32), attention_contexts=[])
    with pytest.raises(ValueError, match="one-dimensional int32"):
        sa.verify_causal_lengths(torch.ones(1), 2)
    context = sa.HyV4VerifyAttentionContext(
        torch.zeros(2, 64, 1, 12, dtype=torch.bfloat16), torch.zeros(2, 1, dtype=torch.int32), None,
    )
    with pytest.raises(ValueError, match="KV writer"):
        context.validate(2, cfg, torch.device("cpu"), full=True)
    context.write_kv = lambda *a: pytest.fail("invalid request wrote KV")
    with pytest.raises(ValueError, match="select_topk"):
        context.validate(2, cfg, torch.device("cpu"), full=True)
    context.blocked_k = context.blocked_k.float()
    with pytest.raises(ValueError, match="BF16 primary"):
        context.validate(2, cfg, torch.device("cpu"), full=False)


@pytest.mark.parametrize("bsz", [0, 1, 2])
@pytest.mark.parametrize("indices", [(), (0, 2)])
def test_graph_replay_keeps_vanilla_api_and_slices_captures(monkeypatch, bsz, indices):
    cfg = tiny_config()
    model = bf16_model(cfg)
    owner = graph_owner(cfg, indices, False, model)
    owner._build_bucket_statics(2)
    owner._step_active, owner._step_bucket, owner._step_bsz = True, 2, bsz
    outputs = {"hidden_states": torch.randn(2, cfg.hidden_size, dtype=torch.bfloat16)}
    for i in indices:
        outputs[f"capture_layer_{i:03d}_hidden"] = torch.randn(2, 4, cfg.hidden_size, dtype=torch.bfloat16)
    owner._graph_manager = SimpleNamespace(replay=lambda *a, **kw: outputs)
    monkeypatch.setattr(graphs.AttnWrapperBase, "current_phase_state", lambda: SimpleNamespace(
        kv_append_callback=None, kv_append_callback_aux=None,
    ))
    result = owner.replay_whole_model_step(torch.zeros(bsz, 1, dtype=torch.int64))
    if indices:
        logits, captures = result
        assert captures.keys() == set(indices)
        for i in indices:
            assert captures[i].shape == (bsz, 4, cfg.hidden_size)
            torch.testing.assert_close(captures[i], outputs[f"capture_layer_{i:03d}_hidden"][:bsz])
    else:
        assert isinstance(result, torch.Tensor)
        logits = result
    expected = project_lm_head(model.lm_head, outputs["hidden_states"][:bsz], enable_fp32=True)
    torch.testing.assert_close(logits, expected.unsqueeze(1))


def test_sink_gate_projection_and_tp_reduce_preserve_released_precision():
    torch.manual_seed(17)
    cfg = tiny_config()
    attn = bf16_model(cfg).model.layers[0].self_attn
    attn.attn_tp_size = 2
    attn.learnable_sink_param.data = torch.tensor([0.123456, -0.987654], dtype=torch.float32)
    hidden = torch.randn(3, cfg.hidden_size, dtype=torch.bfloat16)
    latent = torch.randn(3, 1, 2, cfg.kv_lora_rank, dtype=torch.bfloat16)
    lse = torch.randn(3, 2, 1, dtype=torch.float32)
    weights = attn.kv_b_proj.weight.view(2, cfg.qk_nope_head_dim + cfg.v_head_dim, cfg.kv_lora_rank)
    uv = weights[:, cfg.qk_nope_head_dim:, :]
    values = torch.einsum("nhl,hvl->nhv", latent[:, 0], uv)
    sink = torch.sigmoid(lse - attn.learnable_sink_param.view(1, 2, 1))
    gate = torch.sigmoid(torch.nn.functional.linear(hidden, attn.linear_gate.weight).float()).view(3, 2, 4)
    gated = (values.float() * sink * gate).bfloat16().reshape(3, -1)
    projected = torch.nn.functional.linear(gated, attn.o_proj.weight)
    reduced = []

    class Comm:
        def change_state(self, enable):
            assert enable
            return nullcontext()

        def all_reduce(self, tensor, op):
            reduced.append(tensor.clone())
            tensor.mul_(2)

    out = sa.finish_absorbed_with_sink(attn, latent, lse, hidden, tp_comm=Comm())
    torch.testing.assert_close(reduced[0], projected, rtol=0, atol=0)
    torch.testing.assert_close(out, projected * 2, rtol=0, atol=0)


def test_no_host_sync_in_spec_hot_paths():
    from batchgen.models.spec_verify_contexts import ServingVerifyContexts

    functions = [HyV4Model.forward, HyV4ForCausalLM.verify_forward,
                 graphs.HyV4DecodeStepGraph._forward_body,
                 graphs._HyV4WholeSegment.forward, sa.verify_sparse_mla,
                 sa.verify_causal_lengths, sa.HyV4VerifyAttentionContext.validate,
                 ServingVerifyContexts.metadata, ServingVerifyContexts._hy_contexts,
                 ServingVerifyContexts._hy_max_active_seqlen, ServingVerifyContexts._hy_select]
    for fn in functions:
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        forbidden = [node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
                     and node.attr in {"item", "tolist", "synchronize", "cpu", "numpy"}]
        assert not forbidden, (fn.__qualname__, forbidden)


def test_verify_propagates_missing_lse_backend_without_fallback(monkeypatch):
    cfg = tiny_config()
    module = bf16_model(cfg).model.layers[0].self_attn
    hidden = torch.zeros(2, cfg.hidden_size, dtype=torch.bfloat16)
    lengths = sa.verify_causal_lengths(torch.zeros(1, dtype=torch.int32), 2)
    context = sa.HyV4VerifyAttentionContext(
        torch.zeros(1, 64, 1, cfg.compressed_kv_dim, dtype=torch.bfloat16),
        torch.zeros(2, 1, dtype=torch.int32), lambda *a: None,
        lambda *a: torch.zeros(2, 2, dtype=torch.int32),
    )
    install_page_transform(monkeypatch)

    def unsupported(*args, **kwargs):
        assert kwargs["return_lse"] is True
        raise NotImplementedError("backend does not implement return_lse")

    monkeypatch.setattr(sa, "sparse_mla_decode", unsupported)
    cos, sin = module.rotary_emb(lengths - 1)
    with pytest.raises(NotImplementedError, match="return_lse"):
        sa.verify_sparse_mla(module, hidden, cos, sin, causal_lengths=lengths,
                             context=context, indexer_state=sa.HyV4ServingIndexerState(), full=True)
