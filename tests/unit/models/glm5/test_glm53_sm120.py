"""CPU contracts for GLM-5.3 on SM120. No GPU runtimes or device allocations."""

import importlib
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from tests.triton_cpu_stub import install_triton_cpu_stub

install_triton_cpu_stub()

from batchgen.config.config import EngineConfig
from batchgen.models.glm.glm5 import (
    cuda_graph_segments as graphs,
    deepgemm_prewarm as warmup,
    fp8_backend as fp8,
    glm5_decode_selector as selector,
    jit_coverage,
    model,
    moe_backend as moe,
    reuse_topk_segment as reuse,
    sparse_prefill as prefill,
    triton_prewarm,
    weight_ue8m0,
    wrappers,
)
from batchgen.models.glm.glm5.config import GLM53Config
from batchgen.models.glm.glm5.indexer_wk_backend import Sm120IndexerBackend
from batchgen.models.glm.glm5.planner import GLM5Planner, _Sm120Memory
from batchgen.models.glm.glm5.set_basic_config import set_basic_config
from batchgen_kernels import jit_site_registry

psm = importlib.import_module("batchgen.models.glm.glm5.Parallel_Strategy_Manager")
FP8 = torch.float8_e4m3fn
BF16 = torch.bfloat16
GIB = 1 << 30


def forbidden(*args, **kwargs):
    raise AssertionError("Unexpected CUDA, legacy backend or host synchronization")


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    monkeypatch.setattr(torch.cuda, "synchronize", forbidden)
    monkeypatch.setitem(sys.modules, "deep_gemm", None)
    monkeypatch.setitem(sys.modules, "batchgen.ops.attention.mla.fa3_backend", None)
    monkeypatch.setitem(sys.modules, "batchgen.ops.gemm.w8a8_deepgemm", None)


@pytest.fixture
def sm120(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (12, 0))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert fp8.is_sm120("cuda:0")
    # Only the dispatch predicate sees CUDA. Every tensor remains on CPU.
    for module in (model, wrappers, prefill, selector, graphs):
        monkeypatch.setattr(module, "is_sm120", lambda device=None: True)
    monkeypatch.setattr(selector, "_fa3_with_kvcache", None)
    monkeypatch.setattr(selector, "act_quant", forbidden)
    monkeypatch.setattr(selector, "w8a8_deepgemm", forbidden)
    monkeypatch.setattr(graphs, "_fa3_with_kvcache", None)
    monkeypatch.setattr(reuse, "_fa3_with_kvcache", None)


def test_parallel_kernel_imports_are_lazy():
    assert set(fp8._SM120_MODULES) == set(jit_coverage.SM120_INVENTORY.callees)
    assert jit_site_registry.check_slot_backend(
        "glm5", "prefill_grouped_gemm", "sm120"
    ).default == "deepgemm"


@pytest.mark.parametrize("major, count", [(9, 0), (10, 1), (12, 0)])
def test_scale_policy_preserves_native_fp32(major, count):
    w = torch.full((128, 128), 4.0).to(FP8)
    scale = torch.tensor([[0.75]])
    state = {"a.weight": w, "a.weight_scale_inv": scale}
    before = w.view(torch.uint8).clone()
    assert weight_ue8m0.requantize_fp8_weights_(state, arch_major=major) == (count, 0.0)
    if count:
        assert torch.equal(scale, torch.ones_like(scale))
        assert torch.equal(w.float(), torch.full_like(w.float(), 3.0))
        with pytest.raises(RuntimeError, match="get_fp8_state_dict"):
            weight_ue8m0.require_parameter_server_ue8m0(object(), arch_major=major)
    else:
        assert torch.equal(before, w.view(torch.uint8))
        assert scale.dtype == torch.float32 and scale.item() == 0.75
        assert weight_ue8m0.prepare_parameter_server_weights(object(), {}, arch_major=major) == (0, 0.0)


class Args(dict):
    __getattr__ = dict.__getitem__


def engine(arch="sm120", world=8, ratio=None, **options):
    args = Args(device=0, gpu_arch=arch, max_prompt_length=8192, max_decoding_length=16,
                num_queries=4, rank=0, world_size=world, enable_ep_with_offloading=ratio is not None,
                ep_offloading_ratio=ratio)
    args.update(options)
    return set_basic_config(EngineConfig(), args)


@pytest.mark.parametrize("cap, expected", [((10, 0), "blackwell"), ((10, 3), "blackwell"),
                                          ((12, 0), "sm120")])
def test_arch_resolved_on_selected_device(monkeypatch, cap, expected):
    query = Mock(return_value=cap)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", query)
    assert engine(arch="blackwell", device=2).Basic_Config.gpu_arch == expected
    query.assert_called_once_with(torch.device("cuda:2"))


def plan(monkeypatch, *, total=72, config=None, **options):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: NS(total_memory=total * GIB))
    planner = GLM5Planner("GLM-5.3-FP8", model_config=config)
    return planner.generate_config(engine(**options), GLM53Config.model_type)


def test_k3_geometry_and_streamed_workspace(sm120, monkeypatch):
    geometry = _Sm120Memory(GLM53Config())
    assert geometry.expert == 37_757_952
    assert geometry.decode_base == 21_776_835_648
    assert geometry.prefill_kv == 2 * (78 * 576 + 21 * 128)
    assert geometry.decode_kv == 78 * 576 * 2 + 21 * 132
    assert (geometry.decode_base + 75 * 32 * geometry.expert) / GIB == pytest.approx(104.68, abs=0.01)
    assert (geometry.decode_base + 75 * 8 * geometry.expert) / GIB == pytest.approx(41.38, abs=0.01)
    cfg = plan(monkeypatch, ratio=0.75)
    assert cfg.GPU_Buffer_Config.num_prefill_module_buffer == {
        "routed_expert": 512, "shared_expert": 2, "attn": 2,
    }
    batch = cfg.Module_Batching_Config
    workspace = batch.prefill_prefix_pool_workspace_bytes
    assert workspace + geometry.prefill_base + batch.prefill_micro_batch_token_cap * geometry.prefill_kv == int(
        72 * GIB * 0.85
    )
    assert 2 * (165_019_648 + 257 * 37_748_736) + 256 * geometry.expert < workspace < 56 * GIB
    larger = plan(monkeypatch, total=80, ratio=0.75)
    assert larger.Module_Batching_Config.prefill_prefix_pool_workspace_bytes > workspace


@pytest.mark.parametrize("ratio", [None, 0, 0.5])
def test_ep8_rejects_excess_residency(sm120, monkeypatch, ratio):
    with pytest.raises(RuntimeError, match="resident experts/rank"):
        plan(monkeypatch, ratio=ratio)


@pytest.mark.parametrize("world,ratio,resident,buffers", [
    (8, 0.75, 8, 26), (8, 0.875, 4, 30), (8, 1.0, 0, 34), (32, None, 8, 0),
])
def test_ep_residency_and_streaming_slots(sm120, monkeypatch, world, ratio, resident, buffers):
    cfg = plan(monkeypatch, world=world, ratio=ratio)
    assert cfg.EP_Config.num_local_expert_per_layer == resident
    assert cfg.GPU_Buffer_Config.num_decoding_module_buffer["routed_expert"] == buffers
    assert cfg.Module_Batching_Config.MoE_decoding_micro_batch_size >= 1
    assert cfg.Module_Batching_Config.attn_decoding_micro_batch_size >= 1


@pytest.mark.parametrize("arch,cap,total,world", [
    ("hopper", (9, 0), 96, 16), ("hopper", (9, 0), 141, 8),
    ("blackwell", (10, 0), 180, 8), ("blackwell", (10, 3), 288, 8),
])
def test_other_architectures_keep_workspace(monkeypatch, arch, cap, total, world):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: cap)
    cfg = plan(monkeypatch, arch=arch, total=total, world=world)
    assert cfg.Module_Batching_Config.prefill_prefix_pool_workspace_bytes == 56 * GIB
    assert cfg.EP_Config.num_local_expert_per_layer == 256 // world


def test_bad_layouts_fail_before_allocating(sm120, monkeypatch):
    with pytest.raises(ValueError, match="128x128"):
        plan(monkeypatch, config=GLM53Config(quantization_config={"weight_block_size": [64, 64]}))
    with pytest.raises(ValueError, match="world EP"):
        plan(monkeypatch, config=GLM53Config(enable_deepep=True))
    with pytest.raises(ValueError, match="BF16"):
        engine(kv_dtype="fp8")
    with pytest.raises(ValueError, match="divide"):
        plan(monkeypatch, world=3)
    with pytest.raises(ValueError, match="ratio"):
        plan(monkeypatch, ratio=1.1)
    with pytest.raises(RuntimeError, match="streamed prefill"):
        plan(monkeypatch, total=48, ratio=1.0)


def test_deepgemm_prewarm_skipped_before_dependencies(sm120, monkeypatch):
    monkeypatch.setattr(warmup._dg, "installed_version", forbidden)
    assert warmup.deepgemm_num_sms() == 0
    assert warmup.check_version(0) is None
    assert warmup.prefill_entries(None, "cuda:0", max_rows=32, num_sms=0) == []
    assert warmup.decode_entries(None, "cuda", max_rows=32, num_sms=0,
                                 merge_q_b_wq_b=True, wk_deepgemm=False) == []
    assert warmup.geometry_entries(None, "cuda", max_decode_rows=32, num_sms=0,
                                   merge_q_b_wq_b=True, page_split=True) == []
    assert not triton_prewarm.prewarm_glm5_prefill(None, max_rows=8)
    assert not triton_prewarm.prewarm_glm5_decode(None, None, decode_buckets=[1], max_rows=1)
    assert not triton_prewarm.prewarm_glm5_geometry(None, None, None, decode_buckets=[1])
    manager = object.__new__(psm.GLM5ParallelStrategyManager)
    manager.engine_config = engine()
    assert manager.prewarm_decode_graphs() == 0.0
    for phase in (psm.PHASE_PREFILL, psm.PHASE_DECODE, psm.PHASE_GEOMETRY):
        assert manager._prewarm_triton_kernels(phase) == 0.0
    manager._check_late_deepgemm_compiles("decode")
    monkeypatch.setattr(model, "_glm5_moe_debug_dict", lambda: {})
    assert model._glm5_prefill_grouped_gemm_backend() == "sm120"
    monkeypatch.setattr(model, "_glm5_moe_debug_dict", lambda: {"prefill_grouped_gemm": "deepgemm"})
    with pytest.raises(ValueError, match="SM120"):
        model._glm5_prefill_grouped_gemm_backend()


@pytest.fixture
def linear(sm120, monkeypatch):
    def project(x, w_fp8, w_scale_inv):
        assert x.dtype == BF16 and w_fp8.dtype == FP8
        assert w_scale_inv.dtype == torch.float32
        assert w_fp8.shape[1] == x.shape[-1]
        assert w_scale_inv.shape == tuple((d + 127) // 128 for d in w_fp8.shape)
        return x.new_ones((*x.shape[:-1], w_fp8.shape[0]))

    call = Mock(side_effect=project)
    def resolve(name):
        assert name == "sm120_block_fp8_linear"
        return call

    monkeypatch.setattr(fp8, "require_sm120_kernel", resolve)
    return call


def attention():
    attn = NS(num_heads=2, q_head_dim=128, qk_nope_head_dim=64, qk_rope_head_dim=64,
              kv_lora_rank=128, v_head_dim=64, hidden_size=128, softmax_scale=0.125,
              q_a_layernorm=lambda x: x, kv_a_layernorm=lambda x: x,
              rotary_emb=lambda x, seq_len: (None, None))
    scales = {}
    for name, n in (("q_a_proj", 128), ("q_b_proj", 256), ("kv_a_proj_with_mqa", 192),
                    ("kv_b_proj", 256), ("o_proj", 128)):
        setattr(attn, name, NS(weight=torch.zeros(n, 128, dtype=FP8)))
        scales[name + ".weight_scale_inv"] = torch.full(((n + 127) // 128, 1), 0.75)
    return attn, scales


def test_psm_binds_dense_flashinfer_prefill(linear, monkeypatch):
    from batchgen.ops.attention.gqa import flashinfer_gqa
    from batchgen.ops.attention.mla import rotary_embedding

    attn, scales = attention()
    layer = NS(self_attn=attn)
    manager = object.__new__(psm.GLM5ParallelStrategyManager)
    manager.engine_config = engine()
    manager.loaded_model_config = NS(phase="prefill")
    manager.model_config = manager.core_engine = None
    manager.skeleton_state_dict = manager.weight_copy_task = {}
    manager._active_weight_layers = lambda: [layer]
    plan = object()
    state = NS(flashinfer_plans={"dense_mla": plan})
    monkeypatch.setattr(psm.AttnWrapperBase, "current_phase_state", lambda: state)
    monkeypatch.setattr(psm, "GLM5AttnWrapper", Mock())
    manager._config_attn_module()
    assert attn.prefill_attn_w8a16_prepacked.__func__ is fp8.sm120_dense_prefill
    assert attn.batchgen_phase_state is state
    monkeypatch.setattr(rotary_embedding, "rotary_pos_emb_interleaved_native", lambda x, *args: x)

    def run(q, k, v, *, flashinfer_plan, softmax_scale):
        assert flashinfer_plan is plan and softmax_scale == attn.softmax_scale
        assert q.shape == k.shape == (3, 2, 128)
        assert v.shape == (3, 2, 64)
        return v, None

    monkeypatch.setattr(flashinfer_gqa, "ragged_attention", run)
    args = (torch.ones(3, 128, dtype=BF16), torch.arange(3), torch.tensor([0, 3]), 3, 1, scales)
    output, kv = attn.prefill_attn_w8a16_prepacked(*args)
    assert output.shape == (3, 128) and kv.shape == (3, 192)
    assert linear.call_count == 5
    assert linear.call_args.args[2] is scales["o_proj.weight_scale_inv"]
    state.flashinfer_plans = {}
    with pytest.raises(RuntimeError, match="ragged plan"):
        attn.prefill_attn_w8a16_prepacked(*args)


@pytest.mark.parametrize("fused", [False, True])
def test_unclamped_shared_expert_uses_bf16_and_native_scales(linear, fused):
    w = torch.zeros(128, 128, dtype=FP8)
    scale = torch.full((1, 1), 0.7)
    expert = NS(
        cached_gate_up=torch.zeros(256, 128, dtype=FP8) if fused else None,
        cached_gate_up_scale=scale.repeat(2, 1), cached_gate=w, cached_up=w, cached_down=w,
        weight_dequant_scale={p + "_proj.weight_scale_inv": scale for p in ("gate", "up", "down")},
    )
    x = torch.zeros(3, 128, dtype=BF16)
    out = torch.empty_like(x)
    forward = wrappers.GLM5ExpertWrapper._forward_impl
    assert forward(expert, x, out) is out
    assert linear.call_count == (2 if fused else 3)
    torch.testing.assert_close(linear.call_args.args[0], torch.nn.functional.silu(torch.ones_like(x)))
    with pytest.raises(ValueError, match="unquantized"):
        forward(expert, x, x_fp8=x.to(FP8))


def test_indexer_projection_and_sparse_prefill_linear(linear):
    from batchgen_kernels.attention.dsa.indexer_projection import project

    x = torch.zeros(2, 128, dtype=BF16)
    w = torch.zeros(128, 128, dtype=FP8)
    scale = torch.tensor([[0.37]])
    backend = Sm120IndexerBackend()
    weights = backend.weights(w, scale)
    assert weights.w_scale is scale and weights.w_fp8 is w
    assert project(x, weights, backend).shape == x.shape
    assert prefill._fp8_linear_from_quantized(w, scale, x, None).shape == x.shape
    assert linear.call_count == 2
    assert linear.call_args.args[0] is x and linear.call_args.args[2] is scale
    with pytest.raises(ValueError, match="native FP32"):
        fp8.sm120_linear(x, w, scale.to(BF16))
    with pytest.raises(ValueError, match="unquantized"):
        prefill._fp8_linear_from_quantized(w, scale, x.to(FP8), scale)
    assert weights.release() > 0 and weights.released



@pytest.mark.parametrize("name", sorted(fp8._SM120_MODULES))
def test_missing_sm120_kernel_names_preflight(monkeypatch, name):
    fp8.require_sm120_kernel.cache_clear()
    monkeypatch.setattr(fp8, "import_module", Mock(side_effect=ModuleNotFoundError))
    with pytest.raises(RuntimeError, match=f"#1019.*{name}"):
        fp8.require_sm120_kernel(name)


def test_clamped_only_moe_is_rejected(monkeypatch):
    fp8.require_sm120_kernel.cache_clear()
    module = NS(sm120_grouped_fp8_moe=lambda x, weights, ids, experts: None)
    monkeypatch.setattr(fp8, "import_module", lambda name: module)
    with pytest.raises(RuntimeError, match="#1019.*unclamped"):
        fp8.require_sm120_kernel("sm120_grouped_fp8_moe")


def test_sm120_startup_checks_every_kernel(monkeypatch):
    resolve = Mock()
    monkeypatch.setattr(fp8, "require_sm120_kernel", resolve)
    fp8.validate_sm120_runtime()
    assert {call.args[0] for call in resolve.call_args_list} == set(jit_coverage.SM120_INVENTORY.callees)


def test_short_mla_uses_batch_order_and_physical_slots(sm120, monkeypatch):
    forward = Mock(return_value=(torch.zeros(2, 1, 16, 512, dtype=BF16), None))
    monkeypatch.setattr(fp8, "require_sm120_kernel", lambda name: forward)
    lengths = torch.tensor([3, 1], dtype=torch.int32)
    selector._run_all_short_fa3(
        NS(config=NS(index_topk=4), softmax_scale=0.125),
        torch.zeros(2, 16, 1, 64, dtype=BF16),
        torch.zeros(2, 16, 512, dtype=BF16),
        torch.zeros(4, 2, 1, 576, dtype=BF16),
        page_table=torch.tensor([[1, 2], [3, 0]], dtype=torch.int32),
        cache_batch_idx=torch.tensor([1, 0]), cache_seqlens=lengths,
    )
    args = forward.call_args.args
    assert args[0].shape == (2, 1, 16, 64)
    assert args[3].dtype == torch.int32
    assert args[3].tolist() == [[6, 7, 0, 1], [2, 3, 4, 5]]
    assert torch.equal(args[4], lengths)
    assert forward.call_args.kwargs == {"kv_format": "bf16"}


def test_grouped_moe_keeps_expert_order_and_disables_clamping(monkeypatch):
    kernel = Mock()
    resolve = Mock(return_value=kernel)
    monkeypatch.setattr(fp8, "require_sm120_kernel", resolve)
    gate = [torch.full((128, 128), i, dtype=BF16).to(FP8) for i in (1, 2)]
    up = [torch.full((128, 128), i, dtype=BF16).to(FP8) for i in (3, 4)]
    scales = [torch.ones(1, 1), torch.ones(1, 1)]
    experts = moe.sm120_pack_experts(gate, scales, up, scales, gate, scales)
    assert experts.gate_up_proj.float()[:, ::128, 0].tolist() == [[1, 3], [2, 4]]
    x = torch.ones(1, 128, dtype=BF16)
    weights = torch.ones(1, 2)
    ids = torch.tensor([[0, 1]], dtype=torch.int32)
    moe.sm120_grouped_moe(x, weights, ids, experts)
    resolve.assert_called_once_with("sm120_grouped_fp8_moe")
    kernel.assert_called_once_with(x, weights, ids, experts, swiglu_limit=None)


@pytest.mark.parametrize("longest,pooled", [(2048, False), (2049, False), (3, True)])
def test_worker_prepares_only_dense_mla_before_layers(sm120, monkeypatch, longest, pooled):
    from batchgen.models import attention_plans
    from batchgen.worker.prefill_engine import PrefillEngine

    config = GLM53Config()
    ps = psm.AttnWrapperBase.current_phase_state()
    lengths = [2, longest]
    for key, value in dict(
        phase="prefill", prepack_mode=True, prepack_seq_lengths=lengths,
        prepack_max_seqlen=longest, prefill_pool_batch=object() if pooled else None,
        flashinfer_plans=None,
    ).items():
        monkeypatch.setattr(ps, key, value)
    wrapper = object.__new__(wrappers.GLM5AttnWrapper)
    wrapper.module = NS(config=config, num_heads=64, qk_nope_head_dim=192,
                        qk_rope_head_dim=64, v_head_dim=256, softmax_scale=0.0625)
    plan = object()
    prepare = Mock(return_value=plan)
    monkeypatch.setattr(attention_plans.fi, "prepare_ragged", prepare)
    dense = not pooled and longest <= config.index_topk

    def layer(hidden, **kwargs):
        assert wrapper._glm52_sparse_prefill_active() is not dense
        if dense:
            assert ps.flashinfer_plans == {"dense_mla": plan}
        else:
            assert ps.flashinfer_plans is None
        return (hidden,)

    layer.self_attn = wrapper
    lm = object.__new__(model.Glm5ForCausalLM)
    torch.nn.Module.__init__(lm)
    lm.model = object.__new__(model.Glm5Model)
    torch.nn.Module.__init__(lm.model)
    lm.model.config = config
    lm.model.embed_tokens = torch.nn.Embedding(1, 4, dtype=BF16)
    lm.model.layers = [layer, layer]
    ids = torch.zeros(sum(lengths), dtype=torch.long)
    PrefillEngine._run_prefill_model_pass(
        NS(_model=lm), ids, None, lmhead_fp32=False, trace=None, layer_probe=None,
    )
    if dense:
        prepare.assert_called_once()
        assert len(prepare.call_args.args) == 2
        for cu in prepare.call_args.args:
            torch.testing.assert_close(cu, torch.tensor([0, 2, 2050], dtype=torch.int32))
        assert prepare.call_args.kwargs == dict(
            num_q_heads=64, num_kv_heads=64, head_dim_qk=256, head_dim_vo=256,
            softmax_scale=0.0625, dtype=BF16, device=ids.device, previous=None,
        )
    else:
        prepare.assert_not_called()


def test_pooled_causal_ranges_without_device_scalar_read(sm120, monkeypatch):
    # The first row continues a two-token prefix, the second starts from zero.
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "__int__", forbidden)
        patch.setattr(torch.Tensor, "item", forbidden)
        pool = prefill.build_glm52_pool_prefill(
            page_table=torch.tensor([[2, 0], [1, 1]], dtype=torch.int32),
            cache_seqlens=torch.tensor([3, 2], dtype=torch.int32),
            cu_seqlens_q=torch.tensor([0, 1, 3], dtype=torch.int32),
            position_ids=torch.tensor([2, 0, 1]), slots=torch.tensor([0, 2, 3]),
            page_tokens=2, max_cache_seqlen=3, total_keys=5,
        )
    assert pool.key_slots.tolist() == [4, 5, 0, 2, 3]
    assert pool.causal_starts.tolist() == [0, 3, 3]
    assert pool.causal_ends.tolist() == [3, 4, 5]


@pytest.mark.parametrize("full_lengths,expected", [(None, 3), ([7], 7)])
def test_dense_indexer_uses_host_rope_bound(sm120, monkeypatch, full_lengths, expected):
    ps = psm.AttnWrapperBase.current_phase_state()
    for key, value in dict(
        prepack_mode=True, prepack_seq_lengths=[3], prepack_full_seq_lengths=full_lengths,
        prepack_max_seqlen=3, prepack_num_sequences=1, prefill_pool_batch=None,
        position_ids=torch.arange(expected - 3, expected),
        prepack_cu_seqlens=torch.tensor([0, 3], dtype=torch.int32),
        host_paged_kv_worker_view_aux=NS(is_page_split=True),
    ).items():
        monkeypatch.setattr(ps, key, value)
    wrapper = object.__new__(wrappers.GLM5AttnWrapper)
    wrapper.layer_idx = 0
    wrapper.weight_dequant_scale = {}
    hidden = torch.zeros(1, 3, 4, dtype=BF16)
    index_k = Mock(return_value=torch.zeros(1, 3, 1, 128, dtype=BF16))
    wrapper.module = NS(
        config=GLM53Config(), indexer=NS(compute_indexer_kv=index_k),
        prefill_attn_w8a16_prepacked=Mock(return_value=(hidden[0], torch.empty(3, 576))),
    )
    wrapper._offload_prepacked_kv = Mock()
    wrapper._offload_prepacked_indexer_kv = Mock()
    wrapper._forward_prefill(hidden)
    assert index_k.call_args.kwargs["max_seqlen"] == expected
    assert index_k.call_args.kwargs["apply_hadamard"] is False
    assert wrapper._offload_prepacked_indexer_kv.call_args.args[0].shape == (3, 1, 128)
