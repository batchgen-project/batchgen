"""CPU dispatch tests: real selector, graph constructors and MLA adapters.

AST loading excludes unrelated native projection imports. Only GPU kernel calls
and unrelated graph-construction policies are replaced; decode adapters run.
"""

import ast
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch

from batchgen.ops.attention.dsa.fa3_split_policy import GLM5_SPARSE_FA3_NUM_SPLITS
from batchgen.ops.attention.mla import paged_decode, sparse_dispatch, trtllm_gen_mla

ROOT = Path(__file__).resolve().parents[1]


def load_nodes(path, names, namespace, methods=None):
    tree = ast.parse((ROOT / path).read_text())
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    if methods:
        for node in nodes:
            if isinstance(node, ast.ClassDef):
                node.body = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[])),
                 str(ROOT / path), "exec"), namespace)


@pytest.fixture
def environment(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("CUDA execution or host synchronization is forbidden")

    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    monkeypatch.setattr(torch.cuda, "synchronize", forbidden)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (10, 3))
    monkeypatch.setattr(paged_decode, "_BACKEND", None)
    monkeypatch.setattr(sparse_dispatch, "_BACKEND", None)
    monkeypatch.setattr(sparse_dispatch, "_ANNOUNCED", set())
    monkeypatch.setattr(trtllm_gen_mla, "_FI_WORKSPACES", {})
    monkeypatch.setattr(trtllm_gen_mla, "_FI_WORKSPACE_BYTES", 64)
    selector = ModuleType("batchgen.models.glm.glm5.glm5_decode_selector")
    selector.__dict__.update(torch=torch, _fa3_with_kvcache=None,
                            GLM5_SPARSE_FA3_NUM_SPLITS=GLM5_SPARSE_FA3_NUM_SPLITS)
    load_nodes("batchgen/models/glm/glm5/glm5_decode_selector.py",
               {"_require_fa3", "_run_all_short_fa3", "_run_selected_fa3"}, selector.__dict__)
    monkeypatch.setitem(sys.modules, selector.__name__, selector)
    ns = dict(torch=torch, _fa3_with_kvcache=None,
              aux_cache_is_page_split=lambda *a: False,
              aux_cache_applies_hadamard=lambda *a: False,
              aux_cache_data_dim=lambda x: x.shape[-1],
              _InlineIndexerKPath=lambda: None,
              glm5_qb_wqb_merge_enabled=lambda: False,
              glm5_indexer_wk_is_deepgemm=lambda: False,
              glm5_norm_quant_fuse_site_enabled=lambda *a: False)
    methods = {"__init__", "_run_all_short_fa3", "_run_selected_fa3"}
    load_nodes("batchgen/models/glm/glm5/cuda_graph_segments.py", {"Glm5FullDsaAttnSegment"}, ns, methods)
    load_nodes("batchgen/models/glm/glm5/reuse_topk_segment.py", {"Glm5ReuseTopkAttnSegment"}, ns, methods)
    calls = []
    kernel = ModuleType("flashinfer.mla")

    def decode(**kwargs):
        calls.append(kwargs)
        return kwargs["query"][..., :kwargs["kv_lora_rank"]].clone()

    kernel.trtllm_batch_decode_with_kv_cache_mla = decode
    monkeypatch.setitem(sys.modules, "flashinfer.mla", kernel)
    return NS(selector=selector, ns=ns, calls=calls, forbidden=forbidden)


def inputs():
    attn = NS(kv_lora_rank=8, qk_rope_head_dim=4, softmax_scale=0.07,
              indexer=NS(index_head_dim=4))
    buffers = NS(q_rope_4d=torch.randn(2, 4, 1, 4).bfloat16(),
                 absorbed_q=torch.randn(2, 4, 8).bfloat16(),
                 safe_primary_slot_indices=torch.tensor([2, 0], dtype=torch.int32),
                 safe_cache_seqlens=torch.tensor([129, 64], dtype=torch.int32),
                 selected_token_ids=torch.tensor([[3, 9, 4, 1], [0, 7, -1, -1]], dtype=torch.int32),
                 selected_lengths=torch.tensor([4, 2], dtype=torch.int32))
    return NS(attn=attn, buffers=buffers, cache=torch.randn(8, 64, 1, 12).bfloat16(),
              table=torch.tensor([[1, 2, 3], [0, 6, 7], [5, 4, 2]], dtype=torch.int32))


def segment(env, data, kind, all_short):
    common = dict(wrapper=NS(module=data.attn, layer_idx=0), primary_blocked_k=data.cache,
                  primary_page_table=data.table, absorb_weights=None, cos_table=torch.ones(1),
                  sin_table=torch.zeros(1), max_seqlen=192, page_size=64, index_topk=4,
                  all_short=all_short)
    if kind == "full":
        return env.ns["Glm5FullDsaAttnSegment"](**common, aux_blocked_k=torch.zeros(8, 64, 1, 4),
            aux_page_table=data.table, wq_b_weights=None, cuda_module=None)
    return env.ns["Glm5ReuseTopkAttnSegment"](**common, topk_source=None)


def run(env, data, kind, all_short):
    if kind != "eager":
        obj = segment(env, data, kind, all_short)
        return (obj._run_all_short_fa3 if all_short else obj._run_selected_fa3)(data.buffers)
    b = data.buffers
    if all_short:
        return env.selector._run_all_short_fa3(data.attn, b.q_rope_4d, b.absorbed_q, data.cache,
            page_table=data.table, cache_batch_idx=b.safe_primary_slot_indices,
            cache_seqlens=b.safe_cache_seqlens)
    return env.selector._run_selected_fa3(data.attn, b.q_rope_4d, b.absorbed_q, data.cache,
                                        b.selected_token_ids, b.selected_lengths)


@pytest.mark.parametrize("kind", ["eager", "full", "reuse"])
@pytest.mark.parametrize("all_short", [False, True])
def test_blackwell_dispatch_through_real_mla_adapters(environment, monkeypatch, kind, all_short):
    env, data = environment, inputs()
    with monkeypatch.context() as guard:
        for name in ("item", "tolist", "cpu", "numpy", "__bool__", "__int__"):
            guard.setattr(torch.Tensor, name, env.forbidden)
        output = run(env, data, kind, all_short)
    assert output.shape == (2, 1, 4, 8)
    assert len(env.calls) == 1
    call = env.calls[0]
    assert call["backend"] == "trtllm-gen"
    assert call["bmm1_scale"] == 0.07
    torch.testing.assert_close(call["query"][..., :8], data.buffers.absorbed_q[:, None])
    torch.testing.assert_close(call["query"][..., 8:], data.buffers.q_rope_4d.transpose(1, 2))
    assert call["kv_cache"].data_ptr() == data.cache.data_ptr()
    if all_short:
        # Three 64-token pages must occupy four columns (128-token groups).
        assert paged_decode.block_table_width(3, 64) == 4
        assert call["max_seq_len"] == 256 and call["sparse_mla_top_k"] == 0
        torch.testing.assert_close(call["block_tables"][:, :3], data.table[[2, 0]])
        assert (call["block_tables"][:, 3] == -1).all()
        torch.testing.assert_close(call["seq_lens"], data.buffers.safe_cache_seqlens)
    else:
        assert call["max_seq_len"] == call["sparse_mla_top_k"] == 4
        torch.testing.assert_close(call["block_tables"][:, 0], data.buffers.selected_token_ids)
        torch.testing.assert_close(call["seq_lens"], data.buffers.selected_lengths)


def test_dense_batch_order_without_slot_indirection(environment):
    data = inputs()
    data.table = data.table[:2]
    data.buffers.safe_primary_slot_indices = None
    run(environment, data, "eager", True)
    torch.testing.assert_close(environment.calls[0]["block_tables"][:, :3], data.table)


@pytest.mark.parametrize("kind", ["eager", "full", "reuse"])
@pytest.mark.parametrize("all_short", [False, True])
def test_hopper_missing_fa3_still_fails(environment, monkeypatch, kind, all_short):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (9, 0))
    with pytest.raises(RuntimeError, match="FlashAttention-3"):
        run(environment, inputs(), kind, all_short)
    assert not environment.calls


@pytest.mark.parametrize("all_short", [False, True])
def test_hopper_fa3_call_unchanged(environment, monkeypatch, all_short):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (9, 0))
    calls = []
    environment.selector._fa3_with_kvcache = lambda **kw: calls.append(kw)
    data = inputs()
    run(environment, data, "eager", all_short)
    call = calls[0]
    assert call["causal"] and not call["return_softmax_lse"]
    assert call["num_splits"] == (0 if all_short else GLM5_SPARSE_FA3_NUM_SPLITS)
    assert call["page_table"] is (data.table if all_short else data.buffers.selected_token_ids)
    assert call["k_cache"].shape[1] == (64 if all_short else 1)
    assert call.get("cache_batch_idx") is (data.buffers.safe_primary_slot_indices if all_short else None)
    assert not environment.calls


@pytest.mark.parametrize("all_short", [False, True])
def test_blackwell_missing_backend_is_not_silently_replaced(environment, monkeypatch, all_short):
    monkeypatch.setitem(sys.modules, "flashinfer.mla", None)
    with pytest.raises(ModuleNotFoundError, match="flashinfer.mla"):
        run(environment, inputs(), "eager", all_short)
