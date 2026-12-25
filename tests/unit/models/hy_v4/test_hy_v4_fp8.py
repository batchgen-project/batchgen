"""Contracts from the published compressed-tensors HY4 checkpoint."""

import hashlib
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from batchgen.ckpt_converter.ckpt_converter import ckpt_converter
from batchgen.models.hy.hy_v4.config import HyV4Config
from batchgen.models.hy.hy_v4.convert_checkpoint import _shard_arguments
from batchgen.models.hy.hy_v4.hy_v4_parameter_server import (
    HyV4ParameterServer,
    _build_skeleton,
)
from batchgen.models.hy.hy_v4.hy_v4_publication import (
    build_publication_manifest,
)
from batchgen.models.hy.hy_v4.model import HyV4BlockFP8Linear
from batchgen.models.hy.hy_v4.serving_attn import _project
from batchgen.models.hy.hy_v4.store_builder import (
    build_hy4_distributed_store,
    build_hy4_store_plan,
)
from batchgen.models.hy.hy_v4.tp_weight_sharding import shard_hy4_attn_tensor
from batchgen.models.hy.hy_v4.weight_map import (
    audit,
    classify,
    expected_header_dtype,
    expected_tensor_names,
)
from batchgen.models.hy.hy_v4.weights import _target_name

from .test_hy_v4_config import _fresh


def release_config():
    hf = _fresh()
    fixture = Path(__file__).parent / "fixtures" / "fp8_quantization.json"
    hf["quantization_config"] = json.loads(fixture.read_text())
    return hf


def test_release_inventory():
    cfg = HyV4Config.from_hf(release_config())
    assert cfg.quantization == "fp8"
    names = expected_tensor_names(cfg)
    # Digest of sorted names in the published release index.
    assert hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest() == (
        "8d37d5693e5e494c86a878b384c0a3ed0d456a6c53e26e31a1a179ed369c04b4"
    )
    scale = "model.layers.1.mlp.experts.0.up_proj.weight_scale"
    assert audit(names - {scale}, cfg) == ["MISSING " + scale]
    assert len(expected_tensor_names(HyV4Config.from_hf(_fresh()))) == 2710


@pytest.mark.parametrize("field,value", [
    ("targets", []), ("output_activations", {}), ("input_activations", {"dynamic": False}),
    ("weights", {"block_structure": [64, 128]}),
])
def test_reject_invalid_quantizer(field, value):
    hf = release_config()
    hf["quantization_config"]["config_groups"]["block_fp8_w8a8"][field] = value
    with pytest.raises(ValueError):
        HyV4Config.from_hf(hf)


def test_reference_dequant_and_serving_refusal_on_cpu():
    proj = HyV4BlockFP8Linear(130, 129)
    proj.weight.data.copy_(torch.ones(129, 130))
    proj.weight_scale_inv.data.copy_(torch.tensor([[0.5, 1], [2, 4]]))
    x = torch.ones(1, 130, dtype=torch.bfloat16)
    want = torch.tensor([66.] * 128 + [264.], dtype=torch.bfloat16)
    torch.testing.assert_close(proj(x)[0], want, rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="SM90"):
        _project(x, proj)


@pytest.mark.parametrize("name,dim", [("o_proj", 1), ("linear_gate", 0)])
def test_split_weights_and_scales(name, dim):
    w = torch.empty(512, 512, dtype=torch.float8_e4m3fn)
    s = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    for rank in range(2):
        weight = shard_hy4_attn_tensor(w, name + ".weight", 2, rank)
        scale = shard_hy4_attn_tensor(s, name + ".weight_scale_inv", 2, rank)
        assert weight.dtype == w.dtype
        torch.testing.assert_close(scale, s.chunk(2, dim)[rank])
        assert tuple(v // 128 for v in weight.shape) == scale.shape
    with pytest.raises(ValueError, match="128"):
        shard_hy4_attn_tensor(w[:384, :384], name + ".weight", 2, 0)


def test_fp8_host_publication_and_store(tmp_path):
    hf = release_config()
    hf.pop("vision_config")
    hf["text_config"].update(
        num_hidden_layers=2, indexer_types=["full", "shared"],
        layer_types=["deepseek_sparse_attention"] * 2, mlp_layer_types=["dense", "sparse"],
        hidden_size=128, vocab_size=128, num_attention_heads=4,
        q_lora_rank=64, kv_lora_rank=64, v_head_dim=32,
        intermediate_size=256, moe_intermediate_size=128, n_routed_experts=32,
    )
    cfg = HyV4Config.from_hf(hf)
    (tmp_path / "config.json").write_text(json.dumps(hf))
    params = dict(_build_skeleton(cfg).named_parameters())
    tensors = {}
    dtypes = {"BF16": torch.bfloat16, "F32": torch.float32, "F8_E4M3": torch.float8_e4m3fn}
    for name in expected_tensor_names(cfg):
        group, deferred = classify(name)
        if deferred:
            continue
        dtype, = expected_header_dtype(name, group, "fp8")
        shape = params[_target_name(name)].shape
        tensors[name] = torch.ones(shape).to(dtypes[dtype])
    save_file(tensors, tmp_path / "model.safetensors")
    index = {"weight_map": dict.fromkeys(tensors, "model.safetensors")}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    ps = HyV4ParameterServer(tmp_path, cfg)
    weights = ps.get_weights("routed_expert_1_4")
    expected = 3 * (128 * 128 + 4)
    assert sum(t.nbytes for t in weights.values()) == expected
    assert weights["down_proj.weight"].dtype == torch.float8_e4m3fn
    assert weights["down_proj.weight_scale_inv"].dtype == torch.float32
    manifest = build_publication_manifest(tmp_path, cfg)
    assert manifest.payload_bytes == sum(t.nbytes for t in tensors.values())
    converted = tmp_path / "converted"
    for shard in manifest.shards:
        names, records = _shard_arguments(shard)
        ckpt_converter().convert(str(shard.source_path), str(converted),
                                 served_tensor_names=names, logical_records=records)
    manifest.validate_converted(converted)
    for rank in range(2):
        plan = build_hy4_store_plan(converted, tmp_path, 2, rank, publication=False)
        assert plan.module_bytes == expected
        assert plan.store_bytes == plan.replicated_bytes + 16 * expected
        path = build_hy4_distributed_store(
            converted_ckpt=converted, cache_dir=tmp_path, output_dir=tmp_path / f"node{rank}",
            num_nodes=2, node_rank=rank, node_ips=["node0", "node1"],
            publication=False, workers=2,
        )
        config = json.loads(path.read_text())
        with open(config["store_path"], "rb") as store:
            for rec in plan.local_records:
                if rec.owner != rank:
                    continue
                store.seek(rec.compact_offset)
                expected_bytes = weights[rec.tensor_key].view(torch.uint8).numpy().tobytes()
                assert store.read(rec.byte_size) == expected_bytes


def _expert_tensors(expert, hidden=128, inter=128, *, device="cpu"):
    result = {}
    for index, (name, rows, cols) in enumerate((
        ("gate_proj", inter, hidden), ("up_proj", inter, hidden), ("down_proj", hidden, inter),
    )):
        result[f"{name}.weight"] = torch.eye(rows, cols, device=device).to(torch.float8_e4m3fn)
        result[f"{name}.weight_scale_inv"] = torch.full(
            (rows // 128, cols // 128), float(expert + index + 1), device=device)
    return result


def test_expert_stack_layout_and_scale_validation():
    from batchgen.models.hy.hy_v4.fp8_moe import ExpertStack

    stack = ExpertStack.empty(2, 256, 128, "cpu")
    # A rank owning global experts 6 and 7 must use local slots 0 and 1.
    for slot in (1, 0):
        src = _expert_tensors(slot + 6, 256, 128)
        stack.copy_expert(slot, src)
        for dst, name in zip((*stack.w13_fp8[slot].chunk(2), stack.w2_fp8[slot]),
                             ("gate_proj", "up_proj", "down_proj"), strict=True):
            assert dst.is_contiguous() and dst.dtype == torch.float8_e4m3fn
            assert torch.equal(dst.view(torch.uint8), src[f"{name}.weight"].view(torch.uint8))
        for dst, name in zip((*stack.w13_scale[slot].chunk(2), stack.w2_scale[slot]),
                             ("gate_proj", "up_proj", "down_proj"), strict=True):
            torch.testing.assert_close(dst, src[f"{name}.weight_scale_inv"])
    assert stack.w13_scale.shape == (2, 2, 2)
    assert stack.w2_scale.shape == (2, 2, 1)
    for invalid in (torch.zeros(2, 1), torch.zeros(1, 2, dtype=torch.bfloat16)):
        with pytest.raises(ValueError, match="gate_proj.weight_scale_inv"):
            stack.copy_expert(0, {**src, "gate_proj.weight_scale_inv": invalid})
    with pytest.raises(ValueError, match="aligned"):
        ExpertStack.empty(1, 128, 192, "cpu")


@pytest.mark.parametrize("tokens,experts", [(1, 2), (3, 8), (1025, 8)])
def test_grouped_workspace_identity(tokens, experts):
    from batchgen.models.hy.hy_v4 import fp8_moe

    hidden, inter, k = 256, 128, 2
    slots = min(tokens, 1024) * k
    rows = ((slots + min(slots, experts) * 127) // 128) * 128
    buffers = fp8_moe.allocate(fp8_moe.scratch_layout(min(tokens, 1024), experts, k, hidden, inter), "meta")
    metadata = (2 * experts + slots + 2 * rows) * 4
    bf16_bytes = rows * (2 * hidden + 3 * inter) * 2
    quantized = rows * (hidden + inter) + 4 * rows * ((hidden + inter) // 128)
    assert sum(buf.nbytes for buf in buffers.values()) == metadata + bf16_bytes
    assert fp8_moe.workspace_bytes(tokens, experts, k, hidden, inter) == metadata + bf16_bytes + quantized
    assert fp8_moe.quant_bytes(3, hidden) == 3 * hidden + 4 * 4 * 2


@pytest.mark.parametrize("mode", ["streamed", "resident_ep"])
def test_fp8_planner_residency_and_prefill_budget(mode):
    from types import SimpleNamespace

    from batchgen.models.hy.hy_v4.hy_v4_initializer import _HyV4HostPlanner

    cfg = HyV4Config.from_hf(release_config())
    assert cfg.intermediate_size == 18432
    fields = dict(_expert_tensors(0))
    class WeightSource:
        def get_weights(self, key):
            if key == "attn_0":
                return {"weight": torch.empty(1, dtype=torch.bfloat16)}
            if key == "attn_fp8_1":
                return {"o_proj.weight_scale_inv": torch.empty(1)}
            return fields

    plan = _HyV4HostPlanner(
        SimpleNamespace(world_size=32, prefill_attention_tp=8, prefill_moe_mode=mode),
        cfg, WeightSource())
    one = 3 * (6144 * 2048 + 4 * 48 * 16)
    assert plan.decode_routed_weight_bytes == 77 * 8 * one
    assert plan.prefill_routed_weight_bytes == (256 * one if mode == "streamed" else 77 * 8 * one)
    assert plan.config.GPU_Buffer_Config.tensor_dtypes["attn_fp8"]["o_proj.weight_scale_inv"] == torch.float32
    for kv in (plan.config.Host_Paged_KV_Config, plan.config.Device_Paged_KV_Config):
        assert kv.kv_dtype == "bfloat16" and kv.k_head_dim == 576
    assert plan.decode_fp8_weight_bytes == 77 * (8 * one + 2 * (16384 * 6144 + 128 * 48 * 4))
    attention = 77 * 2 * (2048 * 6144 + 16 * 48 * 4)
    slots = 2 * one if mode == "streamed" else 0
    assert plan.prefill_fp8_weight_bytes == attention + plan.prefill_routed_weight_bytes + slots
    # Decode defaults to TP1 here. The largest bucket gathers 32 * 128 rows.
    # The grouped path processes them in chunks of 1024; max 8 local experts.
    routed_rows = 9088
    scratch = 4 * (16 + 8192 + 2 * routed_rows) + 2 * routed_rows * (2 * 6144 + 3 * 2048)
    assert plan.decode_graph_fp8_scratch_bytes == scratch
    assert plan.decode_graph_fp8_quant_bytes == routed_rows * (6144 + 2048 + 4 * (48 + 16))
    # Golden byte count for the released config, a 128Ki-token chunk and TP8.
    assert plan.config.Module_Batching_Config.prefill_prefix_pool_workspace_bytes == 17_400_070_144


@pytest.mark.parametrize("missing", ["deep_gemm", "act_quant"])
def test_fp8_dependencies_fail_closed(monkeypatch, missing):
    import sys
    from types import SimpleNamespace

    from batchgen.models.hy.hy_v4 import fp8_moe

    fp8_moe.require_kernels.cache_clear()
    monkeypatch.setitem(sys.modules, "batchgen_kernels.triton", SimpleNamespace(hy4_fp8_routing=object()))
    gemm = SimpleNamespace(fp8_gemm_nt=lambda: None, m_grouped_fp8_gemm_nt_contiguous=lambda: None,
                           fp8_m_grouped_gemm_nt_masked=lambda: None,
                           get_m_alignment_for_contiguous_layout=lambda: 128)
    monkeypatch.setitem(sys.modules, "deep_gemm", None if missing == "deep_gemm" else gemm)
    monkeypatch.setitem(sys.modules, "batchgen.ops.quantization.act_quant", SimpleNamespace(act_quant=None))
    with pytest.raises((ImportError, RuntimeError), match=missing):
        fp8_moe.require_kernels()


def test_streamed_moe_copies_and_releases_each_slot_before_gemm(monkeypatch):
    from types import SimpleNamespace

    from batchgen.models.hy.hy_v4 import Parallel_Strategy_Manager as psm
    from batchgen.models.hy.hy_v4.fp8_moe import ExpertStack

    events = []
    class Expert(torch.nn.Module):
        def __init__(self, slot):
            super().__init__()
            self.slot = slot
            self.module_key = f"routed_expert_1_{slot}"
            self.core_engine = SimpleNamespace(free_weights_buffer_async=lambda key: events.append(("free", key)))
        def load_weights(self, key):
            events.append(("load", key))
            return _expert_tensors(self.slot)

    class Gate(torch.nn.Linear):
        def route_local_ep(self, x, *, expert_start, num_local_experts):
            assert (expert_start, num_local_experts) == (0, 2)
            return torch.ones((len(x), 1)), torch.zeros((len(x), 1), dtype=torch.int32)

    shared = torch.nn.Identity()
    shared.model_config = SimpleNamespace(swiglu_limit=10.)
    moe = psm._PhaseMoE(Gate(128, 2), shared, {str(i): Expert(i) for i in range(2)},
                        phase="prefill", expert_range=range(2), comm=None)
    moe._streamed_fp8_stack = ExpertStack.empty(2, 128, 128, "cpu")
    def grouped(stack, x, weights, ids, *, swiglu_limit, total_experts=None):
        assert swiglu_limit == 10.0 and stack is moe._streamed_fp8_stack
        assert total_experts == 2
        assert stack.w2_scale.flatten().tolist() == [3, 4]
        assert ids.dtype == torch.int32 and weights.dtype == torch.float32
        events.append(("gemm", None))
        return x * 2
    monkeypatch.setattr(psm, "grouped_moe", grouped)
    x = torch.ones(2, 128, dtype=torch.bfloat16)
    torch.testing.assert_close(moe._forward_serving(x), x * 3)
    assert events == [(op, f"routed_expert_1_{i}") for i in range(2)
                      for op in ("load", "free")] + [("gemm", None)]


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_wrapper_dispatches_native_attention(monkeypatch, phase):
    from batchgen.models.hy.hy_v4 import fp8_moe
    from batchgen.models.hy.hy_v4.model import HyV4MLA
    from batchgen.models.hy.hy_v4.wrappers import HyV4AttnWrapper
    from batchgen.models.wrappers import AttnWrapperBase

    from .test_hy_v4_config import _tiny_cfg
    from .test_hy_v4_wrappers import _attention_module

    cfg = _tiny_cfg()
    cfg.quantization = "fp8"
    cfg.quantization_config = release_config()["quantization_config"]
    cfg.indexer_types[1] = "shared"
    layer0 = _attention_module(cfg)
    assert HyV4AttnWrapper(layer0, 0, None, None, cfg).module_key == "attn_0"
    assert not hasattr(layer0.linear_gate, "weight_scale_inv")
    attn = HyV4MLA(cfg, 1)
    attn.rotary_emb = layer0.rotary_emb
    wrapper = HyV4AttnWrapper(attn, 1, None, None, cfg)
    assert wrapper.module_key == "attn_fp8_1"
    monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "phase", phase)
    calls = []
    def native(x, projection):
        assert projection.weight.dtype == torch.float8_e4m3fn
        assert projection.weight_scale_inv.dtype == torch.float32
        calls.append(projection)
        return x.new_zeros((len(x), projection.weight.shape[0]))
    monkeypatch.setattr(fp8_moe, "native_linear", native)
    from batchgen.models.hy.hy_v4.model import HyV4IndexerSelection
    x = torch.ones(1, 3, cfg.hidden_size)
    selection = HyV4IndexerSelection()
    query_rows = 1 if phase == "decode" else 3
    selection.indices = torch.zeros(query_rows, cfg.index_topk, dtype=torch.int64)
    if phase == "decode":
        wrapper(x[:, -1:], past_hidden_states=x[:, :-1], indexer_selection=selection)
    else:
        wrapper(x, indexer_selection=selection)
    assert calls == [attn.linear_gate, attn.o_proj]


def test_decode_graph_fixed_scratch_and_fp8_dispatch(monkeypatch):
    from types import SimpleNamespace

    from batchgen.models.hy.hy_v4 import decode_cuda_graph as graph_mod
    from batchgen.models.hy.hy_v4 import fp8_moe

    cfg = HyV4Config.from_hf(release_config())
    cfg.hidden_size = cfg.moe_intermediate_size = 128
    cfg.n_routed_experts = cfg.num_experts_per_tok = 2
    shared_weight = torch.eye(128, dtype=torch.bfloat16)
    graph = graph_mod.HyV4DecodeStepGraph(
        torch.nn.Identity(), cfg, device=torch.device("cpu"), rank=0, world_size=1,
        tp_size=1, tp_rank=0, tp_group=None, max_context_length=16, buckets=(1, 4),
        shared_expert_weights={1: (shared_weight,) * 3})
    stack = fp8_moe.ExpertStack.empty(2, 128, 128, "cpu")
    for i in range(2):
        stack.copy_expert(i, _expert_tensors(i))
    resident = SimpleNamespace(stack=stack, w13=stack.w13_fp8, w2=stack.w2_fp8, expert_start=0,
                               num_local_experts=2, swiglu_limit=10.)
    def route(x, *, expert_start, num_local_experts, valid_mask):
        assert (expert_start, num_local_experts) == (0, 2)
        return torch.ones(len(x), 2), torch.tensor([[1, 0]], dtype=torch.int32).repeat(len(x), 1)
    moe = SimpleNamespace(_resident_ep_moe=resident, gate=SimpleNamespace(route_local_ep=route))
    calls = []
    expected_ms = []
    def masked_gemm(activations, operand, out, masked_m, expected_m, *, disable_ue8m0_cast):
        weight, scale = operand
        assert disable_ue8m0_cast and masked_m.dtype == torch.int32 and scale.dtype == torch.float32
        assert activations[0].dtype == weight.dtype == torch.float8_e4m3fn
        assert activations[1].stride(1) == 1 and out.dtype == torch.bfloat16
        assert out.data_ptr() in (graph._fp8_scratch["pair"].data_ptr(), graph._fp8_scratch["values"].data_ptr())
        calls.append(weight)
        expected_ms.append(expected_m)
    def masked_route(ids, masked_m, positions, sources, max_m):
        assert max_m == 64 and positions.shape[0] == len(ids)
        assert positions.data_ptr() == graph._fp8_scratch["positions"].data_ptr()
        masked_m.fill_(len(ids))
    def masked_gather_quant(x, sources, masked_m, out_fp8, out_scale_mn, block_k):
        assert block_k == 128 and out_fp8.data_ptr() == graph._fp8_scratch["x_fp8"].data_ptr()
    def masked_swiglu(pair, masked_m, out_fp8, out_scale_mn, limit, block_k):
        assert limit == 10.0 and block_k == 128 and out_fp8.data_ptr() == graph._fp8_scratch["act_fp8"].data_ptr()
    def combine(values, pos, weights, out, shared, offset, group_rows, stride, origin):
        assert offset == origin == 0 and group_rows == stride == len(out)
        assert values.shape == (2 * 64, 128)
        out.copy_(shared)
    kernels = SimpleNamespace(fp8_m_grouped_gemm_nt_masked=masked_gemm)
    routing = SimpleNamespace(
        masked_route=masked_route,
        masked_gather_quant=masked_gather_quant,
        masked_clamped_swiglu_quant=masked_swiglu,
        combine=combine,
    )
    monkeypatch.setattr(fp8_moe, "require_kernels", lambda: (kernels, None, routing))
    for rows in (4, 1):
        # Packed H2D route metadata leaves a gap between token rows.
        x = torch.ones((rows, 144), dtype=torch.bfloat16)[:, :128]
        result = graph._run_resident_ep_moe_graph(1, moe, x, bucket=rows, all_valid_mask=None)
        torch.testing.assert_close(result, torch.nn.functional.silu(x))
    assert all(actual is expected for actual, expected in zip(
        calls, [stack.w13_fp8, stack.w2_fp8] * 2, strict=True))
    assert expected_ms == [4, 4, 1, 1]
    graph.release()
    assert graph._fp8_scratch is None


def test_fp8_masked_and_contiguous_boundaries_and_planner_tp8(monkeypatch):
    from types import SimpleNamespace

    from batchgen.models.hy.hy_v4 import fp8_moe
    from batchgen.models.hy.hy_v4.hy_v4_initializer import _HyV4HostPlanner

    cfg = HyV4Config.from_hf(release_config())
    fields = dict(_expert_tensors(0))
    class WeightSource:
        def get_weights(self, key):
            if key == "attn_0":
                return {"weight": torch.empty(1, dtype=torch.bfloat16)}
            if key == "attn_fp8_1":
                return {"o_proj.weight_scale_inv": torch.empty(1)}
            return fields

    plan_tp8 = _HyV4HostPlanner(
        SimpleNamespace(world_size=32, prefill_attention_tp=8, decode_attention_tp=8, prefill_moe_mode="resident_ep"),
        cfg, WeightSource(),
    )
    masked_layout = fp8_moe.masked_scratch_layout(512, 8, 8, 6144, 2048)
    assert plan_tp8.decode_graph_fp8_scratch_bytes == fp8_moe.layout_bytes(masked_layout)
    assert plan_tp8.decode_graph_fp8_quant_bytes == fp8_moe.quant_bytes(128, 6144)

    stack = fp8_moe.ExpertStack.empty(2, 128, 128, "cpu")
    contig_calls = []
    masked_calls = []
    kernels = SimpleNamespace(
        m_grouped_fp8_gemm_nt_contiguous=lambda a, w, o, l: contig_calls.append(len(l)),
        fp8_m_grouped_gemm_nt_masked=lambda a, w, o, m, em, *, disable_ue8m0_cast: masked_calls.append(em),
    )
    routing = SimpleNamespace(
        dispatch=lambda x, ids, buf, align: buf["input"].zero_(),
        activate=lambda pair, act, limit: act.zero_(),
        masked_route=lambda ids, mm, pos, src, max_m: mm.zero_(),
        masked_gather_quant=lambda *args: None,
        masked_clamped_swiglu_quant=lambda *args: None,
        combine=lambda values, pos, weights, out, *args: out.zero_(),
    )
    quant = lambda x, *, block_size, scale_tma_aligned: (x.to(torch.float8_e4m3fn), torch.ones((len(x), 1)))
    monkeypatch.setattr(fp8_moe, "require_kernels", lambda: (kernels, quant, routing))

    # tokens <= 1024 uses masked path when scratch is None; total_experts required.
    x_small = torch.ones(384, 128, dtype=torch.bfloat16)
    w_small = torch.ones(384, 8)
    ids_small = torch.zeros(384, 8, dtype=torch.int32)
    with pytest.raises(ValueError, match="total_experts"):
        fp8_moe.grouped_moe(stack, x_small, w_small, ids_small, swiglu_limit=10.0)
    fp8_moe.grouped_moe(stack, x_small, w_small, ids_small, swiglu_limit=10.0, total_experts=256)
    assert masked_calls == [12, 12] and contig_calls == []

    # Scratch layout is the single source of truth (P1-1): contiguous scratch
    # routes small buckets through the contiguous path without crashing.
    contig_scratch = fp8_moe.allocate(fp8_moe.scratch_layout(1024, 2, 8, 128, 128), "cpu")
    fp8_moe.grouped_moe(stack, x_small, w_small, ids_small, swiglu_limit=10.0,
                        scratch=contig_scratch, total_experts=256)
    assert len(contig_calls) == 2 and len(masked_calls) == 2

    # Undersized or malformed scratch must fail closed.
    bad_masked_scratch = fp8_moe.allocate(fp8_moe.masked_scratch_layout(64, 2, 8, 128, 128), "cpu")
    with pytest.raises(ValueError, match="incompatible"):
        fp8_moe.grouped_moe(stack, x_small, w_small, ids_small, swiglu_limit=10.0,
                            scratch=bad_masked_scratch, total_experts=256)
    bad_sources = fp8_moe.allocate(fp8_moe.masked_scratch_layout(384, 2, 8, 128, 128), "cpu")
    bad_sources["sources"] = torch.empty(1, dtype=torch.int32)
    with pytest.raises(ValueError, match="incompatible"):
        fp8_moe.grouped_moe(stack, x_small, w_small, ids_small, swiglu_limit=10.0,
                            scratch=bad_sources, total_experts=256)
    with pytest.raises(ValueError, match="masked_scratch_layout"):
        fp8_moe.grouped_moe(stack, x_small, w_small, ids_small, swiglu_limit=10.0,
                            scratch={"bogus": torch.empty(1)}, total_experts=256)

    # tokens > 1024 uses contiguous chunked path when scratch is None.
    contig_calls.clear()
    x_big = torch.ones(1025, 128, dtype=torch.bfloat16)
    w_big = torch.ones(1025, 2)
    ids_big = torch.zeros(1025, 2, dtype=torch.int32)
    fp8_moe.grouped_moe(stack, x_big, w_big, ids_big, swiglu_limit=10.0)
    assert len(contig_calls) == 4  # 2 chunks (1024 + 1) x 2 GEMMs each
    with pytest.raises(ValueError, match="incompatible"):
        fp8_moe.grouped_moe(stack, x_big, w_big, ids_big, swiglu_limit=10.0,
                            scratch=fp8_moe.allocate(fp8_moe.masked_scratch_layout(64, 2, 2, 128, 128), "cpu"),
                            total_experts=256)


@pytest.mark.parametrize("absorbed", [False, True])
def test_serving_attention_uses_native_gate_and_output(monkeypatch, absorbed):
    from types import SimpleNamespace

    from batchgen.models.hy.hy_v4 import serving_attn as attn

    module = SimpleNamespace(
        linear_gate=HyV4BlockFP8Linear(128, 256), o_proj=HyV4BlockFP8Linear(256, 128),
        learnable_sink_param=torch.zeros(2), num_heads=2, v_head_dim=128,
        _w_uv_t=torch.eye(128, dtype=torch.bfloat16).expand(2, 128, 128))
    x = torch.ones(3, 128, dtype=torch.bfloat16)
    value = torch.ones(3, 2, 128, dtype=torch.bfloat16)
    lse = torch.zeros(3, 2)
    calls = []
    def native(x, projection, out=None):
        calls.append(projection)
        result = x.new_zeros((len(x), projection.weight.shape[0])) if out is None else out
        if projection is module.o_proj:
            torch.testing.assert_close(x, torch.full_like(x, 0.25))
        return result.zero_()
    monkeypatch.setattr(attn, "native_linear", native)
    if absorbed:
        monkeypatch.setattr(attn, "project_mla_2d", lambda *args: (None,) * 4)
        *_, gate = attn.project_mla_2d_with_gate(module, x, None, None)
        dest = torch.empty_like(x)
        assert attn.finish_absorbed_with_sink(
            module, value, lse, x, gate_logits=gate, out_buf=dest) is dest
    else:
        attn.finish_dense_with_sink(module, value, lse.t(), x)
    assert calls == [module.linear_gate, module.o_proj]


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
                    reason="requires SM90 and native DeepGEMM")
def test_native_grouped_graph_replay_changes_routes():
    from batchgen.models.hy.hy_v4.fp8_moe import ExpertStack, grouped_moe

    stack = ExpertStack.empty(2, 128, 128, "cuda")
    for i in range(2):
        stack.copy_expert(i, _expert_tensors(i, device="cuda"))
    x = torch.full((2, 128), 8., device="cuda", dtype=torch.bfloat16)
    weights = torch.tensor([[1., 0.], [0.25, 0.75]], device="cuda")
    ids = torch.tensor([[0, -1], [0, 1]], dtype=torch.int32, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        grouped_moe(stack, x, weights, ids, swiglu_limit=10., total_experts=2)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = grouped_moe(stack, x, weights, ids, swiglu_limit=10., total_experts=2)
    for routes in ([[0, -1], [0, 1]], [[1, -1], [-1, -1]]):
        ids.copy_(torch.tensor(routes, device="cuda", dtype=torch.int32))
        graph.replay()
        partials = []
        for i in range(2):
            gate = (x.float() * (i + 1)).clamp(max=10)
            up = (x.float() * (i + 2)).clamp(-10, 10)
            activation = (torch.nn.functional.silu(gate) * up).to(x.dtype)
            partials.append((activation * (i + 3)).float() * ((ids == i) * weights).sum(-1, keepdim=True))
        torch.testing.assert_close(out, sum(partials).to(x.dtype), rtol=0.02, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
                    reason="requires SM90 and native DeepGEMM")
def test_native_masked_matches_contiguous():
    from batchgen.models.hy.hy_v4 import fp8_moe

    torch.manual_seed(0)
    experts, hidden, inter, rows, topk = 8, 256, 256, 37, 4
    stack = fp8_moe.ExpertStack.empty(experts, hidden, inter, "cuda")
    for slot in range(experts):
        stack.w13_fp8[slot].copy_(torch.randn(2 * inter, hidden, device="cuda").clamp(-2, 2).to(torch.float8_e4m3fn))
        stack.w2_fp8[slot].copy_(torch.randn(hidden, inter, device="cuda").clamp(-2, 2).to(torch.float8_e4m3fn))
        stack.w13_scale[slot].fill_(0.05)
        stack.w2_scale[slot].fill_(0.05)
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts * 2, device="cuda", dtype=torch.int32)[:topk] for _ in range(rows)])
    ids = torch.where(ids < experts, ids, torch.full_like(ids, -1))
    weights = torch.softmax(torch.randn(rows, topk, device="cuda"), dim=-1)
    shared = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    masked_scratch = fp8_moe.allocate(fp8_moe.masked_scratch_layout(64, experts, topk, hidden, inter), "cuda")
    contig_scratch = fp8_moe.allocate(fp8_moe.scratch_layout(64, experts, topk, hidden, inter), "cuda")
    out_masked = fp8_moe.grouped_moe(
        stack, x, weights, ids, swiglu_limit=10.0,
        scratch=masked_scratch, shared_add=shared, total_experts=experts * 2,
    )
    out_contig = fp8_moe.grouped_moe(
        stack, x, weights, ids, swiglu_limit=10.0,
        scratch=contig_scratch, shared_add=shared, total_experts=experts * 2,
    )
    torch.testing.assert_close(out_masked, out_contig, rtol=1e-2, atol=2e-2)


def test_native_linear_quantization_and_destination(monkeypatch):
    from types import SimpleNamespace

    from batchgen.models.hy.hy_v4 import fp8_moe

    class Input(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    x = torch.ones((3, 256), dtype=torch.bfloat16).as_subclass(Input)
    projection = HyV4BlockFP8Linear(256, 128)
    out = torch.empty(3, 128, dtype=torch.bfloat16)
    def quant(x, *, block_size, scale_tma_aligned):
        assert block_size == 128 and scale_tma_aligned and x.is_contiguous()
        return x.to(torch.float8_e4m3fn), torch.empty(2, 4).t()[:3]
    def gemm(lhs, rhs, dest, *, disable_ue8m0_cast):
        assert disable_ue8m0_cast and dest is out
        assert rhs[0] is projection.weight and rhs[1] is projection.weight_scale_inv
        assert lhs[0].dtype == torch.float8_e4m3fn and lhs[1].stride() == (1, 4)
        dest.fill_(8)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (9, 0))
    monkeypatch.setattr(fp8_moe, "require_kernels", lambda: (SimpleNamespace(fp8_gemm_nt=gemm), quant, None))
    assert fp8_moe.native_linear(x, projection, out) is out
    assert torch.all(out == 8)
    with pytest.raises(ValueError, match="output buffer"):
        fp8_moe.native_linear(x, projection, out.float())


def test_resident_ep_uses_local_stack_and_reduces_gathered_rows(monkeypatch):
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace

    from batchgen.models.hy.hy_v4.fp8_moe import ExpertStack

    # Stub the parent's GPU-only BF16 kernel import on CPU. Exercise its
    # actual padding and chunk schedule and the FP8 subclass's collectives.
    if not torch.cuda.is_available():
        monkeypatch.setitem(sys.modules, "batchgen_kernels.triton.fused_moe_bf16",
                            SimpleNamespace(fused_moe_bf16=None))
    from batchgen.models.hy.hy_v4 import fp8_resident
    from batchgen.ops.moe.fused_moe_bf16_resident import ResidentEPMoELayer

    class Comm:
        def change_state(self, *, enable):
            assert enable
            return nullcontext()
        def all_gather(self, output, local):
            output.copy_(torch.cat([torch.ones_like(local), local]))
        def reduce_scatter(self, output, partial, *, op):
            assert op == torch.distributed.ReduceOp.SUM
            output.copy_(partial.chunk(2)[1])

    stack = ExpertStack.empty(2, 128, 128, "cpu")
    for slot in range(2):
        stack.copy_expert(slot, _expert_tensors(2 + slot))
    resident = fp8_resident.ResidentFP8MoE(stack, layer_idx=1, comm=Comm(), world_size=2,
                                           rank=1, expert_start=2, swiglu_limit=10.)
    def route(x, *, expert_start, num_local_experts):
        assert (expert_start, num_local_experts) == (2, 2)
        assert x[:, 0].tolist() == [1, 1, 2, 0]
        return torch.ones(4, 1), torch.zeros(4, 1, dtype=torch.int32)
    def grouped(operand, x, weights, ids, *, swiglu_limit, total_experts=None):
        assert operand is stack and operand.w2_scale.flatten().tolist() == [5, 6]
        assert swiglu_limit == 10. and ids.dtype == torch.int32 and weights.dtype == torch.float32
        assert total_experts == 4
        return x * 3
    monkeypatch.setattr(ResidentEPMoELayer, "num_tokens_per_rank", 2)
    monkeypatch.setattr(fp8_resident, "grouped_moe", grouped)
    local = torch.full((1, 128), 2., dtype=torch.bfloat16)
    out = resident.forward(local, SimpleNamespace(route_local_ep=route))
    torch.testing.assert_close(out, local * 3)


def test_graph_hierarchical_fp8_route_views_and_shared_offsets(monkeypatch):
    from types import SimpleNamespace

    from batchgen.models.hy.hy_v4 import decode_cuda_graph as graph_mod
    from batchgen.models.hy.hy_v4.fp8_moe import ExpertStack

    cfg = HyV4Config.from_hf(release_config())
    cfg.hidden_size = cfg.moe_intermediate_size = 128
    cfg.n_routed_experts, cfg.num_experts_per_tok = 8, 2
    shared = torch.eye(128, dtype=torch.bfloat16)
    graph = graph_mod.HyV4DecodeStepGraph(
        torch.nn.Identity(), cfg, device=torch.device("cpu"), rank=2, world_size=4,
        tp_size=2, tp_rank=0, tp_group=None, max_context_length=32, buckets=(16,),
        shared_expert_weights={1: (shared,) * 3})
    graph._symm_h2d_ready = True
    graph._symm_rs_buf = torch.empty((32, 128), dtype=torch.bfloat16)
    monkeypatch.setattr(graph, "_h2d_gather", lambda packed: packed.repeat(4, 1))
    monkeypatch.setattr(graph, "_h2d_reduce", lambda partial, bucket: partial[:bucket])
    stack = ExpertStack.empty(2, 128, 128, "cpu")
    resident = SimpleNamespace(w13=stack.w13_fp8, w2=stack.w2_fp8, stack=stack,
                               expert_start=4, num_local_experts=2, swiglu_limit=10.)
    def route(local, *, expert_start, num_local_experts, valid_mask):
        assert (expert_start, num_local_experts) == (0, 8)
        assert len(local) == len(valid_mask) == 8
        return torch.ones(8, 2), torch.tensor([[4, 1]], dtype=torch.int32).repeat(8, 1)
    gate = SimpleNamespace(route_local_ep=route, weight=torch.empty(8, 128), num_experts_per_tok=2)
    def grouped(operand, x, weights, ids, *, out, scratch, shared_add, shared_add_row_offset,
                shared_add_rows_per_group, shared_add_group_stride, swiglu_limit, total_experts=None):
        assert x.shape == (32, 128) and x.stride(0) > 128
        assert operand is stack and scratch is graph._fp8_scratch and swiglu_limit == 10.
        assert total_experts == 8
        assert ids.tolist() == [[0, -1]] * 32 and weights.tolist() == [[1., 0.]] * 32
        assert (shared_add_row_offset, shared_add_rows_per_group, shared_add_group_stride) == (8, 8, 16)
        assert shared_add.shape == (16, 128)
        assert out.data_ptr() == graph._symm_rs_buf.data_ptr()
        return out.fill_(42)
    monkeypatch.setattr(graph_mod, "grouped_moe", grouped)
    x = torch.ones(16, 128, dtype=torch.bfloat16)
    result = graph._run_resident_ep_moe_graph(1, SimpleNamespace(_resident_ep_moe=resident, gate=gate), x,
                                              bucket=16, all_valid_mask=None, local_valid_mask=torch.ones(8))
    torch.testing.assert_close(result, torch.full_like(x, 42))


def test_hy4_fp8_host_kv_profile_registered():
    from batchgen.models.kv_profiles import DEFAULT_KV_CATALOG, HY4_INDEXER_PROFILE, HY4_MLA_PROFILE

    assert DEFAULT_KV_CATALOG.resolve_primary("tencent/Hy4-FP8") == HY4_MLA_PROFILE
    assert DEFAULT_KV_CATALOG.resolve_aux("tencent/Hy4-FP8") == HY4_INDEXER_PROFILE
    assert DEFAULT_KV_CATALOG.is_dsa_model("tencent/Hy4-FP8") is True
