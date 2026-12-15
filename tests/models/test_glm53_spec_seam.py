"""CPU execution of the model seam with GPU kernels replaced by tensor oracles.

AST loading isolates the real model/loader methods from unrelated native module
imports. Kernel doubles are installed with monkeypatch and never launch CUDA.
"""
import ast
import copy
import gc
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch
from torch import nn

from batchgen.cuda_graph.graph_manager import TensorSpec
from batchgen.models.glm.glm5.config import GLM53Config, dsa_layer_skips_topk
from batchgen.models.glm.glm5.layer_body import Glm5LayerBodyOps, run_glm5_layer_body
from batchgen.models.glm.glm5.spec_seam import Glm5VerifyContext, validate_capture_layers

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "batchgen/models/glm/glm5"


def load_classes(filename, names, namespace, methods=None):
    tree = ast.parse((DIR / filename).read_text())
    nodes = [copy.deepcopy(n) for n in tree.body if isinstance(n, ast.ClassDef) and n.name in names]
    if methods is not None:
        for node in nodes:
            node.body = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[])),
                 str(DIR / filename), "exec"), namespace)
    return namespace


def install(monkeypatch, name, **members):
    module = ModuleType(name)
    module.__dict__.update(members)
    monkeypatch.setitem(sys.modules, name, module)


def rms(x, weight, eps):
    return (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)).to(x.dtype) * weight


class TinyIndexer(nn.Module):
    index_head_dim = 4
    index_topk = 4

    def __init__(self, config, layer_idx):
        super().__init__()
        self.wk = nn.Linear(config.hidden_size, 4, bias=False)


class TinyMoE(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self._prefill_grouped_enabled = False
        self.gate = nn.Linear(config.hidden_size, 256, bias=False)
        self.shared_experts = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.experts = [NS() for _ in range(256)]
        self.seen = []

    def forward(self, x):
        self.seen.append(tuple(x.shape))
        return x * 0.125

    @staticmethod
    def reset_prefill_grouped_state():
        pass


@pytest.fixture
def model_ns(monkeypatch):
    install(monkeypatch, "batchgen.ops.attention.fused_kernels", cuda_rmsnorm=rms,
            cuda_add_rmsnorm=lambda a, b, w, eps, **kw: (rms(a + b, w, eps), a + b))
    ns = dict(torch=torch, nn=nn, Glm5Config=GLM53Config, Glm5MoE=TinyMoE,
              Glm5MLP=lambda c: nn.Identity(), Glm5Indexer=TinyIndexer,
              dsa_layer_skips_topk=dsa_layer_skips_topk,
              validate_capture_layers=validate_capture_layers, Glm5VerifyContext=Glm5VerifyContext,
              Glm5LayerBodyOps=Glm5LayerBodyOps, run_glm5_layer_body=run_glm5_layer_body)
    load_classes("model.py", {"Glm5RMSNorm", "Glm5MLA", "Glm5DecoderLayer", "Glm5MTPHead",
                              "Glm5Model", "Glm5ForCausalLM"}, ns)
    ns["Glm5RotaryEmbedding"] = lambda **kw: NS()
    return ns


def tiny_config():
    return NS(num_hidden_layers=78, num_nextn_predict_layers=1, hidden_size=8,
              vocab_size=17, pad_token_id=0, rms_norm_eps=1e-5, num_attention_heads=2,
              q_lora_rank=4, kv_lora_rank=3, qk_nope_head_dim=2, qk_rope_head_dim=2,
              v_head_dim=3, max_position_embeddings=128, rope_theta=10000,
              first_k_dense_replace=3, num_local_experts=256, phase="decode",
              index_share_for_mtp_iteration=True, index_topk_freq=4, index_skip_topk_offset=2)


def context(batch, width, **kw):
    return Glm5VerifyContext.build(
        cache_seqlens=torch.arange(batch, dtype=torch.int32) + width + 2,
        tokens_per_sequence=width, primary_slot_indices=torch.arange(batch),
        aux_slot_indices=torch.arange(batch), primary_manager=kw.get("primary", object()),
        aux_manager=kw.get("aux", object()), max_seqlen=128,
    )


def test_pinned_geometry_and_precision_contract():
    config = GLM53Config()
    assert (config.num_hidden_layers, config.hidden_size, config.vocab_size) == (78, 6144, 154880)
    assert config.kv_lora_rank + config.qk_rope_head_dim == 576
    assert config.num_local_experts == 256
    assert config.index_share_for_mtp_iteration
    full = tuple(i for i in range(78) if not dsa_layer_skips_topk(config, i))
    assert full == (0, 1, 2) + tuple(range(6, 78, 4))


@pytest.mark.parametrize("batch", [1, 8, 32])
@pytest.mark.parametrize("k", [1, 3, 15])
def test_causal_lengths_all_pinned_verify_shapes(batch, k):
    ctx = context(batch, k + 1)
    expected = torch.tensor([b + 3 + j for b in range(batch) for j in range(k + 1)], dtype=torch.int32)
    assert torch.equal(ctx.cache_seqlens, expected)
    assert torch.equal(ctx.position_ids[:, 0], expected - 1)
    assert torch.equal(ctx.primary_slot_indices, torch.arange(batch).repeat_interleave(k + 1))
    assert torch.equal(ctx.aux_slot_indices, ctx.primary_slot_indices)
    assert ctx.topk_indices is None


def test_mtp_math_and_target_topk_reuse(model_ns):
    head = model_ns["Glm5MTPHead"](tiny_config())
    assert head.self_attn.indexer is None
    assert head.self_attn.skip_topk
    assert head.layer_idx == 78
    assert len(head.mlp.experts) == 256
    ctx = context(2, 4)
    ctx.topk_indices = torch.arange(4).expand(8, -1)
    carried = ctx.topk_indices
    observed = []

    class Attention(nn.Module):
        def forward_verify(self, x, state):
            observed.append((x.clone(), state.topk_indices))
            return x * 0.25

    head.self_attn = Attention()
    torch.manual_seed(17)
    embed, h = torch.randn(2, 4, 8), torch.randn(2, 4, 8)
    with torch.no_grad():
        for norm in (head.enorm, head.hnorm, head.shared_head.norm):
            norm.weight.copy_(torch.rand(8) + 0.5)
    projected = torch.nn.functional.linear(torch.cat([
        rms(embed, head.enorm.weight, head.enorm.eps),
        rms(h, head.hnorm.weight, head.hnorm.eps),
    ], -1), head.eh_proj.weight)
    attn_in = rms(projected, head.input_layernorm.weight, head.input_layernorm.eps)
    residual = projected + 0.25 * attn_in
    mlp_in = rms(residual, head.post_attention_layernorm.weight, head.post_attention_layernorm.eps)
    expected = rms(residual + 0.125 * mlp_in, head.shared_head.norm.weight, head.shared_head.norm.eps)
    actual = head(embed, h, verify_context=ctx)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert observed[0][1] is carried and ctx.topk_indices is carried
    torch.testing.assert_close(observed[0][0].reshape_as(attn_in), attn_in)
    assert head.mlp.seen == [(8, 1, 8)]
    ctx.topk_indices = None
    with pytest.raises(ValueError, match="target layer 77"):
        head(embed, h, verify_context=ctx)


class AddLayer(nn.Module):
    def __init__(self, idx):
        super().__init__()
        self.idx = idx
        self.self_attn = NS(module=NS(kv_lora_rank=512, qk_rope_head_dim=64, indexer=TinyIndexer))

    def forward(self, x, *args, **kwargs):
        return x + self.idx + 1, None, None


def make_capture_model(model_ns):
    model = model_ns["Glm5Model"].__new__(model_ns["Glm5Model"])
    nn.Module.__init__(model)
    model.layers = nn.ModuleList([AddLayer(i) for i in range(78)])
    model.embed_tokens = nn.Embedding(17, 8)
    model.norm = nn.Identity()
    return model


@pytest.mark.parametrize("indices", [(1, 39, 77), (0, 15, 31, 47, 63), (77,), ()])
def test_eager_and_graph_capture_all_tokens_and_legacy_probes(model_ns, indices):
    model = make_capture_model(model_ns)
    ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    result = model(input_ids=ids, capture_layer_indices=indices)
    base = model.embed_tokens(ids)
    assert len(result) == (2 if indices else 1)
    ns = dict(torch=torch, TensorSpec=TensorSpec, validate_capture_layers=validate_capture_layers)
    load_classes("whole_model_cuda_graph_segments.py", {"Glm5WholeModelSegment"}, ns)
    segment = ns["Glm5WholeModelSegment"](
        model=NS(model=model, lm_head=nn.Identity()), device=torch.device("cpu"),
        world_size=1, max_pages_per_seq=4, max_aux_pages_per_seq=4,
        vocab_size=8, hidden_size=8, max_bucket_size=8, max_seqlen=128,
        capture_layer_indices=indices, compare_probe_layers=(0, 77),
    )
    outputs = segment.run_model_with_probes(input_ids=ids, position_ids=torch.zeros_like(ids))
    specs = segment.get_static_output_specs(8)
    for idx in indices:
        key = f"capture_layer_{idx:03d}_hidden"
        expected = (base + (idx + 1) * (idx + 2) // 2).reshape(8, 8)
        torch.testing.assert_close(result[1][key], expected)
        torch.testing.assert_close(outputs[key], expected)
        assert specs[key].resolve_shape(8) == (8, 8)
    torch.testing.assert_close(outputs["probe_layer_077_hidden"], result[0][:, -1])
    assert outputs["probe_layer_000_hidden"].shape == (2, 8)
    if not indices:
        assert set(specs) == {"hidden_states", "logits", "probe_layer_000_hidden", "probe_layer_077_hidden"}
    # Execute the real deferred-residual branch with graph operators mocked.
    class LayerSegment:
        def __init__(self, idx):
            self.idx = idx

        def forward(self, hidden_states, residual, **kw):
            previous = hidden_states if residual is None else hidden_states + residual
            return {"hidden_states": torch.full_like(previous, self.idx + 1), "residual": previous}
    segment.layer_segments = [LayerSegment(i) for i in range(78)]
    segment._run_row_validity_prologues = lambda *a, **kw: None
    segment._run_paged_mqa_preps = lambda *a, **kw: None
    segment._selected_positions_ready = lambda *a: (False,) * 78
    ctx = context(2, 4)
    graph = segment.run_model_with_probes(
        input_ids=ids, position_ids=ctx.position_ids,
        cache_seqlens=ctx.cache_seqlens, primary_slot_indices=ctx.primary_slot_indices,
        aux_slot_indices=ctx.aux_slot_indices, num_valid_tokens=torch.tensor([8]),
        rank_token_counts=torch.tensor([8]),
    )
    for key in outputs:
        torch.testing.assert_close(graph[key], outputs[key])


@pytest.mark.parametrize("indices", [(-1,), (78,), (1, 1), (1.0,)])
def test_capture_invalid_layers_fail_before_forward(model_ns, indices):
    with pytest.raises(ValueError, match="capture_layer_indices"):
        make_capture_model(model_ns)(input_ids=torch.ones(1, 1, dtype=torch.long), capture_layer_indices=indices)


@pytest.mark.parametrize("batch", [0, 1, 8, 32])
@pytest.mark.parametrize("k", [0, 1, 3, 15])
def test_interface_and_full_verify_logits(model_ns, batch, k):
    cls = model_ns["Glm5ForCausalLM"]
    model = cls(tiny_config())
    assert model.mtp_head is None
    assert model.weight_layers is model.model.layers
    assert all(not k.startswith("mtp_head") for k in model.state_dict())
    enabled = cls(tiny_config(), load_mtp_layer=True)
    assert isinstance(enabled.mtp_head, model_ns["Glm5MTPHead"])
    assert len(enabled.weight_layers) == 79 and len(enabled.model.layers) == 78
    api = model.get_spec_target_interface()
    assert set(api) == {"embed_tokens", "lm_head", "mtp_head", "index_share_for_mtp_iteration", "has_linear_attention_state", "verify_forward"}
    assert api["embed_tokens"] is model.model.embed_tokens and callable(api["lm_head"])
    assert api["mtp_head"] is None and api["index_share_for_mtp_iteration"] is True
    assert api["has_linear_attention_state"] is False
    model.model = make_capture_model(model_ns)
    width = k + 1
    ids = torch.ones(batch, width, dtype=torch.long)
    output = api["verify_forward"](
        ids, cache_seqlens=torch.full((batch,), width + 10, dtype=torch.int32),
        primary_slot_indices=torch.arange(batch), aux_slot_indices=torch.arange(batch),
        primary_manager=object(), aux_manager=object(), max_seqlen=128,
        capture_layer_indices=(1, 39, 77),
    )
    assert output.logits.shape == (batch, width, 17)
    for tensor in output.captured_hidden_states.values():
        assert tensor.shape == (batch * width, 8)
    torch.testing.assert_close(output.logits, model(ids).logits)


def parameter_map(model_ns, enabled):
    ns = dict(model_ns, gc=gc, trange=lambda n, **kw: range(n))
    ns["torch"] = NS(cuda=NS(empty_cache=lambda: None))
    load_classes("glm5_parameter_server.py", {"GLM5_Parameter_Server"}, ns, {"_parse_state_dict"})
    server = ns["GLM5_Parameter_Server"]()
    server.model_config = server.hf_config = tiny_config()
    server.weight_copy_task, server.state_dict_name_map = {}, {}
    server._parse_state_dict(load_mtp_layer=enabled)
    return server


def test_parameter_classification_opt_in_and_replicated_fixed_weights(model_ns):
    disabled, enabled = parameter_map(model_ns, False), parameter_map(model_ns, True)
    mapping = enabled.state_dict_name_map
    assert all(not key.startswith("model.layers.78.") for key in disabled.state_dict_name_map)
    assert all(not key.startswith(("attn_78", "shared_expert_78", "routed_expert_78_"))
               for keys in disabled.weight_copy_task.values() for key in keys)
    for expert in range(256):
        for projection in ("gate", "up", "down"):
            key = f"model.layers.78.mlp.experts.{expert}.{projection}_proj.weight"
            assert mapping[key]["module_key"] == f"routed_expert_78_{expert}"
    assert mapping["model.layers.78.self_attn.q_b_proj.weight"]["module_key"] == "attn_78"
    assert not any("model.layers.78.self_attn.indexer" in k for k in mapping)
    for name in ("enorm", "hnorm", "eh_proj", "shared_head.norm"):
        assert f"model.layers.78.{name}.weight" not in mapping
    ns = dict(torch=torch, logging=logging)
    load_classes("Parallel_Strategy_Manager.py", {"GLM5ParallelStrategyManager"}, ns,
                 {"_checkpoint_parameter_key", "_skeleton_bind_keys", "_load_model_skeleton"})
    psm = ns["GLM5ParallelStrategyManager"]()
    psm.model = model_ns["Glm5ForCausalLM"](tiny_config(), load_mtp_layer=True)
    psm.state_dict_name_map = mapping
    psm._SKELETON_KEY_REMAP = {}
    psm.skeleton_state_dict = {psm._checkpoint_parameter_key(k): torch.full_like(v, 2)
                               for k, v in psm.model.named_parameters()
                               if psm._checkpoint_parameter_key(k) not in mapping}
    keys = psm._skeleton_bind_keys()
    assert not keys.intersection(mapping)
    for name in ("enorm", "hnorm", "eh_proj", "shared_head.norm"):
        assert f"model.layers.78.{name}.weight" in keys
    psm.rank, psm._skeleton_on_device = 1, False
    psm._load_model_skeleton()
    assert torch.equal(psm.model.mtp_head.eh_proj.weight, torch.full((8, 16), 2.0))
    del psm.skeleton_state_dict["model.layers.78.hnorm.weight"]
    with pytest.raises(KeyError, match="missing MTP"):
        psm._load_model_skeleton()


@pytest.mark.parametrize("rank", [0, 1, 7])
def test_mtp_ep_mapping_and_actual_rank_loader(model_ns, rank):
    proxy = NS(cuda=NS(empty_cache=lambda: None, memory_allocated=lambda *a: 0))
    ns = dict(model_ns, torch=proxy, logging=logging, os=os, time=time, PHASE_DECODE="decode")
    load_classes("Parallel_Strategy_Manager.py", {"GLM5ParallelStrategyManager"}, ns,
                 {"configure_decoding", "_load_local_routed_experts", "_configure_decode_moe"})
    psm = ns["GLM5ParallelStrategyManager"]()
    psm.NUM_TOTAL_EXPERTS, psm.FIRST_K_DENSE = 256, 3
    psm.model_config = psm.loaded_model_config = tiny_config()
    psm.load_mtp_layer = True
    psm.global_rank = psm.rank = rank
    psm.world_size = 8
    psm.persistent_phase_instances = psm.reuse_phase_instances = psm._instances_are_reused = False
    psm.engine_config = NS(Basic_Config=NS(device_torch="cpu"))
    psm._plan_local_expert_split = lambda: (False, 32)
    psm._local_routed_experts_fully_resident = lambda: False
    for name in ("_check_late_deepgemm_compiles", "_extract_dequantize_scale", "_load_model_skeleton",
                 "_load_attn_module", "_load_shared_expert_module", "_config_attn_module",
                 "_config_expert_module", "_config_lm_head_hook", "_setup_fp8_scales",
                 "_init_fused_kernels", "_assert_skeleton_still_shared", "_prewarm_triton_kernels",
                 "_init_mode_decoding", "_init_decoding_padding_bsz"):
        setattr(psm, name, lambda *a, **kw: None)
    read = []
    def get_tensor(key):
        read.append(key)
        return {f"{p}_proj.weight": torch.zeros(2, 2, dtype=torch.float8_e4m3fn) for p in ("gate", "up", "down")}
    psm.core_engine = NS(get_tensor=get_tensor)
    model, _ = psm.configure_decoding()
    mtp_reads = [key for key in read if key.startswith("routed_expert_78_")]
    assert mtp_reads == [f"routed_expert_78_{e}" for e in range(rank * 32, (rank + 1) * 32)]
    assert model.mtp_head.mlp.routed_expert_start_idx == rank * 32
    for e, expert in enumerate(model.mtp_head.mlp.experts):
        assert hasattr(expert, "fp8_gate") == (rank * 32 <= e < (rank + 1) * 32)
        if hasattr(expert, "fp8_gate"):
            assert expert.fp8_gate.dtype == torch.float8_e4m3fn


def forbidden_calls(source):
    return [ast.dump(n, include_attributes=False) for n in ast.walk(ast.parse(source))
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and (n.func.attr in {"item", "tolist"} or ast.unparse(n.func) == "torch.cuda.synchronize")]


def test_no_new_hot_path_host_syncs():
    for name in ("model.py", "wrappers.py", "whole_model_cuda_graph_segments.py",
                 "glm5_parameter_server.py", "Parallel_Strategy_Manager.py", "spec_seam.py"):
        current = forbidden_calls((DIR / name).read_text())
        if name == "spec_seam.py":
            assert not current
            continue
        baseline = subprocess.check_output(["git", "show", f"origin/main:batchgen/models/glm/glm5/{name}"],
                                           cwd=ROOT, text=True)
        from collections import Counter
        assert not (Counter(current) - Counter(forbidden_calls(baseline)))


@pytest.mark.parametrize("batch", [1, 8, 32])
@pytest.mark.parametrize("k", [1, 3, 15])
@pytest.mark.parametrize("deployment_length", [128, 32768])
def test_sparse_verify_causal_rows_and_shared_carry(model_ns, monkeypatch, batch, k, deployment_length):
    class WrapperBase(nn.Module):
        @staticmethod
        def current_phase_state():
            return NS(host_paged_kv_worker_view_aux=NS(is_page_split=True))

    ns = dict(torch=torch, nn=nn, AttnWrapperBase=WrapperBase)
    load_classes("wrappers.py", {"GLM5AttnWrapper"}, ns,
                 {"forward_verify", "_project_dsa_attn_heads", "_indexer_applies_hadamard"})
    config = tiny_config()
    attn = model_ns["Glm5MLA"](config, 0)
    attn.rotary_emb = lambda *a, **kw: (None, None)
    ns["absorb_out"] = lambda x, weights: x
    install(monkeypatch, "batchgen.models.glm.glm5.glm5_decode_selector",
            _q_b_wq_b_merged_operand=lambda wrapper: None,
            _absorb_q_nope=lambda wrapper, q: torch.zeros(q.shape[0], 2, 3))
    install(monkeypatch, "batchgen.ops.attention.mla.fa3_backend", act_quant=lambda x: (x, None))
    install(monkeypatch, "batchgen.ops.gemm.w8a8_deepgemm",
            w8a8_deepgemm=lambda x, xs, w, ws: torch.nn.functional.linear(x, w))
    install(monkeypatch, "batchgen_kernels.triton.fused_rmsnorm_rope",
            fused_rmsnorm_rope_with_q_native=lambda compressed, *a, **kw: compressed)
    quant_tree = ast.parse((ROOT / "batchgen_kernels/attention/dsa/indexer_k_quant.py").read_text())
    predicate = next(n for n in quant_tree.body
                     if isinstance(n, ast.FunctionDef) and n.name == "indexer_applies_hadamard")
    predicate_ns = {}
    exec(compile(ast.Module(body=[predicate], type_ignores=[]), "indexer_k_quant.py", "exec"), predicate_ns)
    predicate_inputs = []
    def resolve_hadamard(*, page_split):
        predicate_inputs.append(page_split)
        return predicate_ns["indexer_applies_hadamard"](page_split=page_split)
    install(monkeypatch, "batchgen_kernels.attention.dsa.indexer_k_quant",
            cache_is_page_split=lambda *a: True,
            indexer_applies_hadamard=resolve_hadamard)
    install(monkeypatch, "batchgen_kernels.attention.dsa.indexer_projection",
            project=lambda x, *a: torch.zeros(x.shape[0], 4))

    class Manager:
        config = NS(page_size_tokens=64)
        def __init__(self):
            self.table = torch.arange(batch * 32, dtype=torch.int32).reshape(batch, 32)
            self.cache = torch.zeros(batch * 32, 64, 1, 5)
            self.writes = []
            self.reads = []

        def get_layer_kv_with_page_table(self, idx):
            self.reads.append(idx)
            return self.cache, None, self.table

        def get_layer_kv_with_scoring_page_table(self, idx):
            self.reads.append(idx)
            width = (deployment_length + 63) // 64
            fixed = torch.full((batch, width), -1, dtype=torch.int32)
            count = min(width, self.table.shape[1])
            fixed[:, :count] = self.table[:, :count]
            return self.cache, None, fixed

        def update_layer_decode_tokens(self, k, v, layer, slots, starts, *, valid_token_widths, scale_tensor=None):
            self.writes.append(dict(k_tensor=k, sequence_lengths=starts, slot_indices=slots,
                                    widths=valid_token_widths, scales=scale_tensor))
            assert torch.equal(valid_token_widths, torch.ones_like(starts))
            if scale_tensor is None:
                pos = starts.long()
                pages = self.table[slots.long(), pos // 64].long()
                self.cache[pages, pos % 64] = k[:, 0]
            else:
                assert k.dtype == torch.float8_e4m3fn
                assert scale_tensor.dtype == torch.float32

    primary, aux = Manager(), Manager()
    ctx = Glm5VerifyContext.build(
        cache_seqlens=torch.full((batch,), (1150 if deployment_length == 32768 else 2) + k + 1,
                                 dtype=torch.int32), tokens_per_sequence=k + 1,
        primary_slot_indices=torch.arange(batch), aux_slot_indices=torch.arange(batch),
        primary_manager=primary, aux_manager=aux, max_seqlen=deployment_length,
    )
    rows = batch * (k + 1)
    observed_lengths, aux_writes, sparse_calls = [], [], []
    def score(**kw):
        observed_lengths.append(kw["cache_seqlens"].clone())
        assert kw["block_table"].shape == (rows, (deployment_length + 63) // 64)
        assert kw["max_seqlen"] == deployment_length
        return (kw["cache_seqlens"][:, None] - 1 - torch.arange(4)).clamp(min=0).long()
    attn.indexer = nn.Module()
    attn.indexer.k_norm = nn.Identity()
    attn.indexer.index_head_dim = 4
    rotations = []
    def rotate(x, *args, apply_hadamard, **kwargs):
        rotations.append(apply_hadamard)
        return x
    attn.indexer._fused_rope_hadamard_or_fallback = rotate
    attn.indexer.score_and_select_paged = score
    def write_aux(**kw):
        aux_writes.append(kw)
        return kw["indexer_k"].to(torch.float8_e4m3fn), torch.ones(rows, dtype=torch.float32)
    install(monkeypatch, "batchgen.ops.attention.dsa.aux_indexer_k_writer", write_aux_indexer_k=write_aux)
    def sparse(q_pe, q_latent, blocked_k, token_rows, lengths, scale):
        sparse_calls.append((token_rows.clone(), lengths.clone()))
        assert q_pe.shape == (rows, 1, 2, 2)
        assert q_latent.shape == (rows, 1, 2, 3)
        for row in range(rows):
            n = int(lengths[row])
            physical = token_rows[row, :n].long()
            logical = physical - (row // (k + 1)) * (32 * 64)
            assert torch.all(logical >= 0)
            assert torch.all(logical < ctx.cache_seqlens[row])
            assert len(torch.unique(logical)) == n
            assert torch.all(token_rows[row, n:] == -1)
        return torch.zeros_like(q_latent)
    install(monkeypatch, "batchgen.ops.attention.mla.sparse_dispatch", sparse_mla_decode=sparse)
    wrapper = ns["GLM5AttnWrapper"]()
    wrapper.module, wrapper.layer_idx, wrapper.persistent = attn, 0, True
    wrapper._indexer_cuda_weights = wrapper._indexer_cuda_module = wrapper._fp8_absorb_weights = object()
    wrapper.weight_dequant_scale = {f"{name}.weight_scale_inv": None
                                   for name in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "o_proj")}
    callbacks = []
    ctx.kv_callback = lambda *args: callbacks.append(args)
    hidden = torch.randn(rows, 1, 8)
    assert wrapper.forward_verify(hidden, ctx).shape == hidden.shape
    assert predicate_inputs == [True]
    assert rotations == [False]
    carried = ctx.topk_indices
    assert carried.dtype == torch.int32
    torch.testing.assert_close(observed_lengths[0], ctx.cache_seqlens)
    assert len(aux_writes) == 1
    assert callbacks[0][2].dtype == torch.float8_e4m3fn
    assert callbacks[0][3].dtype == torch.float32
    torch.testing.assert_close(primary.writes[0]["sequence_lengths"], ctx.position_ids[:, 0].int())
    torch.testing.assert_close(primary.writes[0]["slot_indices"], ctx.primary_slot_indices)
    attn.indexer = None
    wrapper.layer_idx = 77
    assert wrapper.forward_verify(hidden, ctx).shape == hidden.shape
    assert ctx.topk_indices is carried
    assert len(aux_writes) == 1 and len(observed_lengths) == 1
    assert aux.reads == [0]
    assert callbacks[-1][2:] == (None, None)
    torch.testing.assert_close(sparse_calls[0][0], sparse_calls[1][0])
    ctx.topk_indices = None
    with pytest.raises(RuntimeError, match="preceding target top-k"):
        wrapper.forward_verify(hidden, ctx)


def test_sparse_verify_masks_sentinel_and_future_carried_topk_and_fails_on_unmapped_page(
    model_ns, monkeypatch,
):
    """Carried MTP top-k crossing the topk width must mask -1/future entries and pack valid prefix."""
    class WrapperBase(nn.Module):
        @staticmethod
        def current_phase_state():
            return NS(host_paged_kv_worker_view_aux=NS(is_page_split=True))

    ns = dict(torch=torch, nn=nn, AttnWrapperBase=WrapperBase)
    load_classes("wrappers.py", {"GLM5AttnWrapper"}, ns,
                 {"forward_verify", "_project_dsa_attn_heads", "_indexer_applies_hadamard"})
    config = tiny_config()
    attn = model_ns["Glm5MLA"](config, 78, reuse_topk=True)
    attn.indexer = None
    attn.rotary_emb = lambda *a, **kw: (None, None)
    ns["absorb_out"] = lambda x, weights: x
    install(monkeypatch, "batchgen.models.glm.glm5.glm5_decode_selector",
            _q_b_wq_b_merged_operand=lambda wrapper: None,
            _absorb_q_nope=lambda wrapper, q: torch.zeros(q.shape[0], 2, 3))
    install(monkeypatch, "batchgen.ops.attention.mla.fa3_backend", act_quant=lambda x: (x, None))
    install(monkeypatch, "batchgen.ops.gemm.w8a8_deepgemm",
            w8a8_deepgemm=lambda x, xs, w, ws: torch.nn.functional.linear(x, w))
    install(monkeypatch, "batchgen_kernels.triton.fused_rmsnorm_rope",
            fused_rmsnorm_rope_with_q_native=lambda compressed, *a, **kw: compressed)
    install(monkeypatch, "batchgen.ops.attention.dsa.aux_indexer_k_writer",
            write_aux_indexer_k=lambda **kw: None)

    class Manager:
        config = NS(page_size_tokens=64)

        def __init__(self, pages_per_row):
            self.table = torch.arange(2 * pages_per_row, dtype=torch.int32).reshape(2, pages_per_row)
            self.cache = torch.zeros(2 * pages_per_row, 64, 1, 5)

        def get_layer_kv_with_page_table(self, idx):
            return self.cache, None, self.table

        def update_layer_decode_tokens(self, *args, **kwargs):
            pass

    observed = []

    def sparse(q_pe, q_latent, blocked_k, token_rows, lengths, scale):
        observed.append((token_rows.clone(), lengths.clone()))
        return torch.zeros_like(q_latent)

    install(monkeypatch, "batchgen.ops.attention.mla.sparse_dispatch", sparse_mla_decode=sparse)
    wrapper = ns["GLM5AttnWrapper"]()
    wrapper.module, wrapper.layer_idx, wrapper.persistent = attn, 78, True
    wrapper._indexer_cuda_weights = wrapper._indexer_cuda_module = wrapper._fp8_absorb_weights = object()
    wrapper.weight_dequant_scale = {f"{name}.weight_scale_inv": None
                                   for name in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "o_proj")}

    # Two rows with cache_seqlens > topk width (width=4):
    # row 0 (len=64, 1 page): carried topk has a -1 sentinel and a causal-future index >= 64 (page 1 >= table.shape[1]).
    # row 1 (len=63, 1 page): carried topk has -1 in the middle and valid entries after it.
    primary = Manager(pages_per_row=1)
    ctx = Glm5VerifyContext.build(
        cache_seqlens=torch.tensor([64, 63], dtype=torch.int32),
        tokens_per_sequence=1,
        primary_slot_indices=torch.tensor([0, 1], dtype=torch.int32),
        aux_slot_indices=torch.tensor([0, 1], dtype=torch.int32),
        primary_manager=primary,
        aux_manager=None,
        max_seqlen=128,
    )
    ctx.topk_indices = torch.tensor(
        [
            [0, 64, 5, -1],   # 64 is causal-future (>= 64, page 1 OOB); -1 is sentinel
            [1, -1, 62, 63],  # -1 is sentinel in middle; 63 is causal-future (>= 63)
        ],
        dtype=torch.int32,
    )
    hidden = torch.randn(2, 1, 8)
    out = wrapper.forward_verify(hidden, ctx)
    assert out.shape == hidden.shape
    token_rows, lengths = observed[-1]
    assert lengths.tolist() == [2, 2]
    # Row 0 uses page 0 -> physical rows 0, 5 then -1, -1
    assert token_rows[0].tolist() == [0, 5, -1, -1]
    # Row 1 uses page 1 (offset 64) -> physical rows 65, 126 then -1, -1
    assert token_rows[1].tolist() == [65, 126, -1, -1]

    # Fail-closed when a valid in-range logical token exceeds the page table width.
    ctx_oob = Glm5VerifyContext.build(
        cache_seqlens=torch.tensor([65, 65], dtype=torch.int32),
        tokens_per_sequence=1,
        primary_slot_indices=torch.tensor([0, 1], dtype=torch.int32),
        aux_slot_indices=torch.tensor([0, 1], dtype=torch.int32),
        primary_manager=primary,
        aux_manager=None,
        max_seqlen=128,
    )
    ctx_oob.topk_indices = torch.tensor([[0, 64, 1, 2], [0, 1, 2, 3]], dtype=torch.int32)
    with pytest.raises(RuntimeError, match="exceeds page table"):
        wrapper.forward_verify(hidden, ctx_oob)

    # Fail-closed when a valid entry resolves to an unmapped page (-1).
    primary.table[0, 0] = -1
    ctx_unmapped = Glm5VerifyContext.build(
        cache_seqlens=torch.tensor([64, 63], dtype=torch.int32),
        tokens_per_sequence=1,
        primary_slot_indices=torch.tensor([0, 1], dtype=torch.int32),
        aux_slot_indices=torch.tensor([0, 1], dtype=torch.int32),
        primary_manager=primary,
        aux_manager=None,
        max_seqlen=128,
    )
    ctx_unmapped.topk_indices = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.int32)
    with pytest.raises(RuntimeError, match="not resident"):
        wrapper.forward_verify(hidden, ctx_unmapped)


@pytest.mark.parametrize("fused", [False, True])
def test_mtp_preallocated_experts_alias_only_rank_shard(model_ns, fused):
    ns = dict(torch=torch)
    load_classes("Parallel_Strategy_Manager.py", {"GLM5ParallelStrategyManager"}, ns,
                 {"_bind_local_routed_expert_stacks"})
    psm = ns["GLM5ParallelStrategyManager"]()
    psm.NUM_TOTAL_EXPERTS, psm.FIRST_K_DENSE = 256, 78
    psm.global_rank, psm.world_size, psm.num_local_expert_per_layer = 3, 8, 32
    psm.model = model_ns["Glm5ForCausalLM"](tiny_config(), load_mtp_layer=True)
    psm.model.mtp_head.mlp.glm5_deepep_ll = fused
    psm._local_routed_experts_fully_resident = lambda: True
    psm.local_routed_experts = [f"routed_expert_78_{e}" for e in range(96, 128)]
    store = {key: {f"{p}_proj.weight": torch.zeros(2, 2, dtype=torch.float8_e4m3fn)
                   for p in ("gate", "up", "down")} for key in psm.local_routed_experts}
    psm.core_engine = NS(get_tensor=store.__getitem__)
    allocated = []
    def carve(shape, dtype):
        tensor = torch.empty(shape, dtype=dtype)
        allocated.append(tensor)
        return tensor
    pairs = psm._bind_local_routed_expert_stacks(carve)
    assert len(pairs) == 32 * 3
    assert sum(t.numel() for t in allocated) == 32 * 3 * 2 * 2
    for i, expert in enumerate(psm.model.mtp_head.mlp.experts):
        assert hasattr(expert, "fp8_gate") == (96 <= i < 128)
        if 96 <= i < 128:
            assert expert.fp8_gate.untyped_storage().data_ptr() == allocated[0].untyped_storage().data_ptr()


@pytest.mark.parametrize("length", [1, 129])
def test_verify_rejects_invalid_causal_extent(length):
    with pytest.raises(RuntimeError, match="verify cache lengths"):
        Glm5VerifyContext.build(
            cache_seqlens=torch.tensor([length], dtype=torch.int32), tokens_per_sequence=2,
            primary_slot_indices=torch.tensor([0]), aux_slot_indices=torch.tensor([0]),
            primary_manager=object(), aux_manager=object(), max_seqlen=128,
        )


def test_prefill_excludes_mtp_layer_from_weight_copy_tasks_and_wrappers(model_ns):
    ns = dict(
        model_ns,
        torch=torch,
        logging=logging,
        time=time,
        PHASE_PREFILL="prefill",
        SPARSE_PREFILL_MODEL_TYPES=(),
        _synchronize_prefill_preloads=lambda: None,
    )
    load_classes(
        "Parallel_Strategy_Manager.py",
        {"GLM5ParallelStrategyManager"},
        ns,
        {
            "configure_prefill",
            "_active_weight_layers",
            "_checkpoint_parameter_key",
            "_skeleton_bind_keys",
        },
    )
    psm = ns["GLM5ParallelStrategyManager"]()
    psm.NUM_TOTAL_EXPERTS, psm.FIRST_K_DENSE = 256, 3
    psm.model_config = psm.loaded_model_config = tiny_config()
    psm.load_mtp_layer = True
    psm.rank = 1
    psm.is_fp8_experts = False
    psm._instances_are_reused = False
    psm._SKELETON_KEY_REMAP = {}
    psm.skeleton_state_dict = {}
    psm.engine_config = NS(Basic_Config=NS(device_torch="cpu"))
    wrapped_counts = {}
    for name in (
        "_check_late_deepgemm_compiles",
        "_extract_dequantize_scale",
        "_load_model_skeleton",
        "_config_lm_head_hook",
        "_setup_fp8_scales",
        "_init_fused_kernels",
        "_assert_skeleton_still_shared",
        "_prewarm_triton_kernels",
    ):
        setattr(psm, name, (lambda *_a, **_kw: 0.0) if name == "_prewarm_triton_kernels" else (lambda *_a, **_kw: None))
    psm._config_attn_module = lambda: wrapped_counts.__setitem__("attn", len(psm._active_weight_layers()))
    psm._config_expert_module = lambda: wrapped_counts.__setitem__("expert", len(psm._active_weight_layers()))

    model, tasks = psm.configure_prefill()

    assert len(model.weight_layers) == 79
    assert len(model.model.layers) == 78
    assert wrapped_counts == {"attn": 78, "expert": 78}
    assert tasks["attn"] == [f"attn_{i}" for i in range(78)]
    assert tasks["shared_expert"] == [f"shared_expert_{i}" for i in range(3, 78)]
    assert all(not key.startswith("routed_expert_78_") for key in tasks["routed_expert"])
    assert len(tasks["routed_expert"]) == 75 * 256
    assert "model.layers.78.self_attn.q_b_proj.weight" in psm.state_dict_name_map
    assert "model.layers.78.mlp.shared_experts.gate_proj.weight" in psm.state_dict_name_map
    assert "model.layers.78.mlp.experts.0.gate_proj.weight" in psm.state_dict_name_map
    for key, param in model.mtp_head.named_parameters():
        ckpt_key = psm._checkpoint_parameter_key(f"mtp_head.{key}")
        if ckpt_key in psm.state_dict_name_map:
            assert param.numel() == 0
    psm.loaded_model_config.phase = "decode"
    assert len(psm._active_weight_layers()) == 79


def _selection_contexts():
    from batchgen.models.spec_verify_contexts import ServingVerifyContexts

    return ServingVerifyContexts(
        model=NS(config=NS(index_topk=8), mtp_head=object()), model_name="test",
        primary=None, auxiliary=None, capture=None, max_seqlen=32,
    )


def test_mtp_selection_replay_synthesizes_only_requested_causal_rows(monkeypatch):
    ctx = _selection_contexts()
    keys = torch.arange(8, dtype=torch.int32)[None, :]
    causal = torch.where(keys <= torch.arange(8)[:, None], keys, -1)
    captured = torch.arange(40, dtype=torch.int32).reshape(5, 8)
    entries = [NS(selections={}), NS(selections={77: captured})]
    shapes = []
    original_where = torch.where

    def record_where(*args, **kwargs):
        result = original_where(*args, **kwargs)
        shapes.append(result.shape)
        return result

    monkeypatch.setattr(torch, "where", record_where)
    ctx.bind_rows(entries, [8, 5], "cpu")
    assert shapes == [(8,)]
    assert ctx.selection_history[77][1] is captured
    assert torch.equal(ctx.committed_topk[77], torch.stack([causal[-1], captured[-1]]))
    for start in (0, 1, 5, 8, 11):
        first = max(start - 1, 0)
        expected = torch.full((2, 3, 8), -1, dtype=torch.int32)
        for row, history in enumerate((causal, captured)):
            tile = history[first:first + 3]
            expected[row, :len(tile)] = tile
        actual = ctx.selected(NS(prefill_start=start), torch.empty(2, 3), 77)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert all(rows <= 3 and cols == 8 for rows, cols in shapes[1:])


def test_selection_rebind_discards_history_and_keeps_only_committed_rows():
    ctx = _selection_contexts()
    ctx.bind_rows([], [], "cpu")
    assert ctx.selected(NS(prefill_start=1), torch.empty(0, 3), 77).shape == (0, 3, 8)
    anchor = torch.arange(8, dtype=torch.int32).flip(0)[None, :]
    history = torch.arange(40, dtype=torch.int32).reshape(5, 8)
    entries = [NS(selections={}), NS(selections={77: anchor}), NS(selections={77: history})]
    ctx.bind_rows(entries, [3, 12, 4], "cpu", retain_selection_history=False)
    assert not ctx.selection_history
    expected = torch.stack([torch.tensor([0, 1, 2, -1, -1, -1, -1, -1], dtype=torch.int32),
                            anchor[0], history[3]])
    torch.testing.assert_close(ctx.selected(NS(), torch.empty(3, 2), 77),
                               expected[:, None].expand(3, 2, 8))
    with pytest.raises(RuntimeError, match="prefill selection replay requires retain_selection_history"):
        ctx.selected(NS(prefill_start=1), torch.empty(3, 2), 77)


@pytest.mark.parametrize("retain", [True, False])
def test_long_sparse_rows_require_captured_selection(retain):
    with pytest.raises(ValueError, match="omitted native draft index selection"):
        _selection_contexts().bind_rows([NS(selections={})], [9], "cpu",
                                        retain_selection_history=retain)


def test_selection_bind_rows_rejects_short_and_malformed_selections():
    ctx = _selection_contexts()
    anchor = torch.arange(8, dtype=torch.int32).unsqueeze(0)
    with pytest.raises(ValueError, match="selection history is shorter than sequence length"):
        ctx.bind_rows([NS(selections={77: anchor})], [6], "cpu", retain_selection_history=True)
    partial = torch.arange(16, dtype=torch.int32).reshape(2, 8)
    with pytest.raises(ValueError, match="selection is shorter than sequence length"):
        ctx.bind_rows([NS(selections={77: partial})], [6], "cpu", retain_selection_history=False)
    with pytest.raises(ValueError, match="nonempty 2D"):
        ctx.bind_rows([NS(selections={77: torch.arange(8, dtype=torch.int32)})], [6], "cpu",
                      retain_selection_history=True)
