"""CPU contracts for the released V4.1 layout, KV pools and shared weight publication."""

from types import SimpleNamespace

import pytest
import torch

from batchgen.config.model_registry import load_config
from batchgen.contracts.parameter_server import LocalParameterServerRequest
from batchgen.hardware.machine_family import MachineFamily
from batchgen.models.composition import create_local_parameter_server
from batchgen.models.deepseek.deepseekv41_flash.set_basic_config import (
    DeepSeekV41FlashBasicConfig,
    checkpoint_shapes,
)
from batchgen.models.deepseek.deepseekv41_flash.tensor_contract import (
    build_v41_weight_contract,
)
from batchgen.models.get_initializer import get_initializer
from batchgen.models.get_parallel_strategy_manager import (
    get_parallel_strategy_manager,
)
from batchgen.models.host_weight_budgets import get_model_byte_size
from batchgen.models.kv_profiles import (
    DEEPSEEK_V41_FLASH_PROFILE,
    DEFAULT_KV_CATALOG,
)
from batchgen.runtime import runtime_preflight

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214"


@pytest.mark.parametrize("name", [MODEL, "deepseek_v41", "deepseek-v4.1-flash"])
def test_registry(name, tmp_path):
    assert get_initializer(name).__name__ == "DeepSeekV41FlashInitializer"
    assert (
        get_parallel_strategy_manager(name).__name__
        == "DeepSeekV41FlashParallelStrategyManager"
    )
    assert get_model_byte_size(name) == get_model_byte_size(MODEL)
    request = LocalParameterServerRequest(
        name, tmp_path, tmp_path, False, False, allowed_numa_nodes=(2, 65)
    )
    server = create_local_parameter_server(request)
    assert server.allowed_numa_nodes == (2, 65)
    assert (
        type(server).__name__
        == "DeepSeekV41FlashParameterServer"
    )
    assert (
        load_config(name).model_type
        == runtime_preflight._resolve_model_type(name)
        == "deepseek_v41"
    )
    assert (
        DEFAULT_KV_CATALOG.resolve_primary(name) is DEEPSEEK_V41_FLASH_PROFILE
    )


@pytest.mark.parametrize(
    "arch, family",
    [
        ("hopper", MachineFamily.H20),
        ("hopper", MachineFamily.H200),
        ("blackwell", MachineFamily.PRO5000),
    ],
)
def test_initializer(arch, family):
    from batchgen.models.deepseek.deepseekv41_flash.serving_model import (
        create_serving_model,
    )

    args = SimpleNamespace(
        gpu_arch=arch,
        machine_family=family,
        world_size=8,
        host_kv_cache_size=1,
        max_prompt_length=4096,
        max_decoding_length=257,
    )
    initializer = get_initializer(MODEL)(args)
    config, engine, model = initializer.get_configs()
    assert config.serving_model_factory is create_serving_model
    assert config.serving_max_length == 4096 + 257
    assert (
        config.num_hidden_layers == 40
        and config.candidate_source_layer_id == 20
    )
    assert (model.hidden_size, model.num_attention_heads, model.head_dim) == (
        5120,
        64,
        512,
    )
    assert (
        config.n_routed_experts,
        config.num_experts_per_tok,
        config.n_shared_experts,
    ) == (384, 6, 1)
    assert (
        config.dspark_n_routed_experts,
        config.dspark_num_experts_per_tok,
        config.dspark_block_size,
    ) == (128, 3, 5)
    basic = engine.Basic_Config
    assert (
        basic.weight_dtype_torch == basic.kv_dtype_torch == torch.float8_e4m3fn
    )
    assert basic.activation_dtype_torch == torch.bfloat16
    assert basic.expert_dtype_torch == torch.float4_e2m1fn_x2
    assert basic.scale_dtype_torch == torch.float8_e8m0fnu
    assert basic.server_layout.decode.moe.group_size == 8
    assert engine.EP_Config.num_local_expert_per_layer == 48
    groups = engine.GPU_Buffer_Config.module_shapes
    assert len([g for g in groups if g.startswith("layers.")]) == 40
    assert groups["layers.0"]["layers.0.attn.wo_a.weight"] == [8192, 4096]
    assert "layers.0.attn.wo_a.scale" not in groups["layers.0"]
    assert groups["layers.39"]["layers.39.ffn.experts.383.w2.weight"] == [
        5120,
        1152,
    ]
    assert groups["layers.2"]["layers.2.attn.indexer.wq_b.scale"] == [128, 40]
    assert groups["vision"]["vision.blocks.31.mlp.w1.weight"] == [5632, 1024]
    assert groups["aligner"]["aligner.w1.weight"] == [5120, 9216]
    assert groups["aligner"]["aligner.w2.weight"] == [5120, 5120]
    assert groups["engram_L1"]["layers.1.engram.embed.weight"] == [
        384006168,
        256,
    ]
    assert groups["engram_L14"]["layers.14.engram.embed.scale"] == [
        384016682,
        8,
    ]
    assert groups["mtp.0"]["mtp.0.main_proj.weight"] == [5120, 15360]
    assert groups["mtp.2"]["mtp.2.markov_head.head.weight"] == [129280, 256]
    profile = DEEPSEEK_V41_FLASH_PROFILE
    assert profile.window_bytes == 40 * 128 * 528 == 2703360
    assert profile.compressed_bytes_per_token == 720
    assert profile.indexer_bytes_per_token == 170
    assert profile.compressor_tail_bytes == 24 * 1024
    kv = engine.KV_Storage_Config
    assert kv.slot_byte_size == 2703360 + 24 * 1024 + 4353 * 890
    assert kv.num_host_slots == 2**30 // kv.slot_byte_size
    assert (
        engine.Host_Paged_KV_Config.total_byte_size
        == kv.num_host_slots * 2703360
    )


def test_release_budget_and_schema():
    shapes = checkpoint_shapes()
    assert shapes.keys() == build_v41_weight_contract().keys()
    engram = sum(
        shape[0] * shape[1]
        for k, shape in shapes.items()
        if ".engram.embed." in k
    )
    assert engram == (384006168 + 384016682) * (256 + 8)
    assert get_model_byte_size(MODEL) == 510310000000 + engram + 43 * (
        8192 * 4096 - 256 * 128
    )


def test_fail_closed():
    for field, value in [
        ("gpu_arch", "ampere"),
        ("kv_dtype", "bf16"),
        ("weight_dtype", "fp16"),
        ("expert_dtype", "fp8"),
    ]:
        with pytest.raises(ValueError, match=field):
            DeepSeekV41FlashBasicConfig(**{"gpu_arch": "hopper", field: value})
    for lookup in (get_initializer, get_parallel_strategy_manager):
        with pytest.raises(ValueError, match="Pro"):
            lookup("DeepSeek-V4.1-Pro")
    with pytest.raises(
        runtime_preflight.RuntimePreflightError, match="capability"
    ):
        runtime_preflight._contract_for_capability("deepseek_v41", (8, 0))


@pytest.mark.parametrize(
    "capability, modules, hopper_extensions",
    [
        ((9, 0), ("libucx",), ("batchgen_kernels.moe._C_marlin_grouped_gemm",)),
        ((10, 0), ("flashinfer", "libucx"), ()),
        ((10, 3), ("flashinfer", "libucx"), ()),
        ((12, 0), ("flashinfer", "libucx"), ()),
    ],
)
def test_dependencies(capability, modules, hopper_extensions):
    contract = runtime_preflight._contract_for_capability(
        "deepseek_v41", capability
    )
    assert contract.modules == modules
    assert contract.extensions == ()
    assert contract.hopper_extensions == hopper_extensions
    assert not (contract.deepgemm_symbols or contract.require_deepgemm)


@pytest.fixture
def v41_shards(tmp_path, monkeypatch):
    import torch

    from batchgen.models.deepseek.deepseekv41_flash import (
        deepseekv41_flash_parameter_server as ps,
    )

    fp8 = torch.float8_e4m3fn
    tensors = {
        "model.layers.2.self_attn.compressor.wkv.weight": torch.ones(
            4, 8, dtype=torch.bfloat16
        ),
        "model.layers.0.self_attn.wo_a.weight": torch.ones(32, 32).to(fp8),
        "model.layers.0.self_attn.wo_a.weight_scale_inv": torch.tensor(
            [[128]], dtype=torch.uint8
        ),
        "model.layers.0.mlp.experts.0.w1.weight": torch.arange(
            -8, 8, dtype=torch.int8
        )[None],
        "model.layers.0.mlp.experts.0.w2.weight": torch.arange(
            16, dtype=torch.uint8
        )[None].view(torch.float4_e2m1fn_x2),
        "model.layers.0.mlp.experts.0.w2.weight_scale_inv": torch.tensor(
            [[127]], dtype=torch.uint8
        ),
        "model.layers.0.mlp.experts.0.w1.weight_scale_inv": torch.tensor(
            [[126]], dtype=torch.uint8
        ).view(torch.float8_e8m0fnu),
    }
    for layer in (1, 14):
        prefix = f"model.layers.{layer}.engram.embed."
        tensors[prefix + "weight"] = torch.ones(2, 32).to(fp8)
        tensors[prefix + "weight_scale_inv"] = torch.full(
            (2, 1), 127, dtype=torch.uint8
        )
    # Keep the released names, codecs and group placement with miniature tensors.
    contract = ps.build_v41_weight_contract()
    shapes = {
        ps.normalize_checkpoint_key(k): tuple(t.shape)
        for k, t in tensors.items()
    }
    monkeypatch.setattr(
        ps,
        "build_v41_weight_contract",
        lambda: {k: contract[k] for k in shapes},
    )
    monkeypatch.setattr(ps, "checkpoint_shapes", lambda: shapes)
    server = ps.DeepSeekV41FlashParameterServer("deepseek_v41", tmp_path)
    return ps, server, tensors


def test_v41_sharded_publication(v41_shards, tmp_path, monkeypatch):
    import json
    from pathlib import Path

    import torch
    from safetensors.torch import save_file

    ps, server, tensors = v41_shards
    split = {
        k: "a.safetensors" if k.endswith(".weight") else "b.safetensors"
        for k in tensors
    }
    for filename in set(split.values()):
        save_file(
            {k: t for k, t in tensors.items() if split[k] == filename},
            tmp_path / filename,
        )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": split})
    )

    class CPUStorage:
        """Read the same byte ranges and module keys as the native publisher."""

        def Init(self, shm, meta, size, directory, names, files, ignored):
            self.groups = {}
            offset = 0
            for filename in files:
                record = json.loads((Path(directory) / filename).read_bytes())
                data = bytearray(
                    (Path(directory) / record["file_name"]).read_bytes()
                )
                assert len(data) == record["total_byte_size"]
                offset = (offset + 4095) // 4096 * 4096 + len(data)
                for key, desc in record["state_dict"].items():
                    start = desc["offset"]
                    raw = memoryview(data)[start : start + desc["byte_size"]]
                    view = torch.frombuffer(
                        raw, dtype=getattr(torch, desc["dtype"])
                    ).reshape(desc["shape"])
                    destination = names[key]
                    group = self.groups.setdefault(
                        destination["module_key"], {}
                    )
                    group[destination["tensor_key"]] = view
            assert offset == size

        def get_tensor(self, group):
            return self.groups[group]

    monkeypatch.setattr(ps, "_native_owner", lambda *args: CPUStorage())
    labels = server.Init()
    assert server.Init() == labels
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda t: False)
    with pytest.raises(ValueError, match=r"engram.embed.*requires pinned"):
        ps.published_weights(server.parameter_server)
    checked = set()

    def pinned(t):
        checked.add(t.data_ptr())
        return True

    monkeypatch.setattr(torch.Tensor, "is_pinned", pinned)
    weights = ps.published_weights(server.parameter_server)
    assert "layers.0.attn.wo_a.scale" not in weights
    wo = weights["layers.0.attn.wo_a.weight"]
    assert wo.dtype == torch.bfloat16 and torch.all(wo == 2)
    for name, source in tensors.items():
        key = ps.normalize_checkpoint_key(name)
        if ".wo_a." in key:
            continue
        value = weights[key]
        assert torch.equal(source.view(torch.uint8), value.view(torch.uint8))
        if ".engram.embed." in key:
            assert value.device.type == "cpu" and value.data_ptr() in checked


@pytest.mark.parametrize(
    "error, match",
    [
        ("unknown", "unknown checkpoint tensor extra"),
        ("missing", "missing .*layers.0.attn.wo_a.scale"),
        ("duplicate", "duplicate checkpoint tensor layers.0.attn.wo_a.weight"),
        ("dtype", "layers.0.attn.wo_a.weight: unsupported dtype"),
        ("shape", "layers.0.attn.wo_a.weight: shape"),
    ],
)
def test_v41_bad_checkpoint(v41_shards, tmp_path, error, match):
    from safetensors.torch import save_file

    _, server, tensors = v41_shards
    weight = "model.layers.0.self_attn.wo_a.weight"
    if error == "unknown":
        tensors["extra"] = tensors[weight].clone()
    elif error == "missing":
        del tensors[weight + "_scale_inv"]
    elif error == "duplicate":
        tensors["layers.0.attn.wo_a.weight"] = tensors[weight].clone()
    elif error == "dtype":
        tensors[weight] = tensors[weight].float()
    else:
        tensors[weight] = tensors[weight][:16]
    save_file(tensors, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match=match):
        server.Init()
    assert server.parameter_server is None


def _v41_manager(family, config=None):
    from types import SimpleNamespace

    from batchgen.models.deepseek.deepseekv41_flash.Parallel_Strategy_Manager import (
        DeepSeekV41FlashParallelStrategyManager,
    )

    basic = SimpleNamespace(
        machine_family=family,
        server_layout=DeepSeekV41FlashParallelStrategyManager.resolve_layout(
            family
        ),
        enable_cuda_graphs=True,
        device_torch="cpu",
    )
    return DeepSeekV41FlashParallelStrategyManager(
        config,
        SimpleNamespace(Basic_Config=basic),
        None,
        None,
        None,
        3,
        3,
        8,
    )


@pytest.mark.parametrize("family", ["H20", "H200", "PRO5000"])
def test_v41_worker_declarations(family):
    from batchgen.contracts.model_hooks import verify_model_hooks
    from batchgen.contracts.parallel_declaration import (
        DecodeGraphDeclaration,
        resolve_server_layout,
    )
    from batchgen.contracts.phase_lifecycle import (
        PhaseEnterContext,
        PhaseKey,
        verify_phase_contract,
    )
    from batchgen.hardware.machine_family import MachineFamily

    manager = _v41_manager(MachineFamily[family])
    assert verify_model_hooks(manager) == verify_phase_contract(manager) == []
    layout, declaration = resolve_server_layout(manager, 8)
    assert layout == manager.server_layout
    assert layout.prefill.num_dp_workers == 8
    assert declaration.rendered_slots() == {
        "prefill_attention": "dp:streamed",
        "prefill_moe": "dp:streamed",
        "decode_attention": "dp:resident",
        "decode_moe": "ep8:resident",
    }
    graph = DecodeGraphDeclaration("graph", (1, 2, 4))
    assert manager.parallel_declaration(graph).decode_graph == graph
    with pytest.raises(RuntimeError, match="serving_model_factory"):
        manager.phase_enter(
            PhaseKey("prefill", "streamed"), PhaseEnterContext()
        )


def test_v41_layout_refusals():
    from types import SimpleNamespace

    from batchgen.contracts.parallel_declaration import UnsupportedLayoutError
    from batchgen.hardware.machine_family import MachineFamily
    from batchgen.models.deepseek.deepseekv41_flash.Parallel_Strategy_Manager import (
        plan_layout,
    )

    with pytest.raises(UnsupportedLayoutError, match="GB300"):
        plan_layout(SimpleNamespace(world_size=8), MachineFamily.GB300)
    for options, message in (
        (dict(world_size=4), "world_size"),
        (dict(world_size=8, decode_eplb_mode="replicate"), "decode_eplb"),
        (dict(world_size=8, prefill_attention_tp=2), "--prefill-attention-tp"),
        (dict(world_size=8, decode_moe_ep=4), "--decode-moe-ep"),
        (dict(world_size=8, prefill_moe_mode="resident_ep"), "resident_ep"),
        (dict(world_size=8, enable_ep_with_offloading=True), "offloading"),
    ):
        with pytest.raises(UnsupportedLayoutError, match=message):
            plan_layout(SimpleNamespace(**options), MachineFamily.H200)


def test_v41_resident_rank_and_graph_lifetime(monkeypatch):
    from collections import defaultdict

    import torch

    from batchgen.contracts.phase_lifecycle import (
        ExitMode,
        PhaseEnterContext,
        PhaseKey,
    )
    from batchgen.hardware.machine_family import MachineFamily
    from batchgen.models.deepseek.deepseekv41_flash import (
        deepseekv41_flash_parameter_server as ps,
    )
    from batchgen.models.deepseek.deepseekv41_flash.set_basic_config import (
        DeepSeekV41FlashConfig,
    )

    class Projection(torch.nn.Module):
        def forward(self, *, weights):
            return weights

    class Runtime(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.layers = torch.nn.ModuleList()
            for _ in range(kwargs["config"].num_hidden_layers):
                block = torch.nn.Module()
                block.attn, block.ffn = Projection(), Projection()
                self.layers.append(block)
            self.other = kwargs["weights"]

        def prewarm_decode_graphs(self, gpu_manager, decode_buckets):
            return decode_buckets

    byte = torch.tensor([177], dtype=torch.uint8)
    monkeypatch.setattr(
        ps, "published_weights", lambda storage: defaultdict(lambda: byte)
    )
    config = DeepSeekV41FlashConfig()
    config.serving_model_factory = Runtime
    config.parameter_server = object()
    manager = _v41_manager(MachineFamily.H200, config)
    key = PhaseKey("decode", "streamed")
    ctx = PhaseEnterContext(comm=object(), max_num_seq=4)
    model, tasks = manager.phase_enter(key, ctx)
    assert not tasks
    assert "wo_a.scale" not in model.layers[0].attn()
    ffn = model.layers[0].ffn()
    assert ffn is model.layers[0].ffn()
    assert ffn["experts.144.w1.weight"] is byte
    assert {
        int(k.split(".")[1]) for k in ffn if k.startswith("experts.")
    } == set(range(144, 192))
    assert "mtp.0.ffn.experts.48.w1.weight" in model.other
    assert "mtp.0.ffn.experts.47.w1.weight" not in model.other
    assert model.other["layers.14.engram.embed.weight"] is byte
    manager.prewarm_decode_graphs(None, [1, 2, 4])
    manager.arm_late_compile_guard()
    manager.phase_exit(key, ExitMode.SUSPEND)
    assert manager.parallel_declaration().decode_graph.buckets == (1, 2, 4)
    assert manager.phase_enter(key, ctx)[0] is model
    manager.phase_exit(key, ExitMode.RETIRE)
    with pytest.raises(RuntimeError, match="after readiness"):
        manager.phase_enter(key, ctx)


def test_manager_forwards_worker_events_and_seals_before_suspend(monkeypatch):
    from unittest.mock import Mock

    from batchgen.contracts.phase_lifecycle import (
        AdmitContext,
        ExitMode,
        PhaseEnterContext,
        PhaseKey,
    )

    manager = _v41_manager(MachineFamily.H200)
    decode = Mock()
    decode.expert_store = None
    decode.prewarm_decode_graphs.return_value = (1, 2, 4)
    decode.primary = object()
    prefill = Mock()
    built = Mock(side_effect=[decode, prefill])
    monkeypatch.setattr(manager, "_build", built)
    key = PhaseKey("decode", "streamed")
    ctx = PhaseEnterContext(comm=object(), max_num_seq=4)
    with pytest.raises(RuntimeError, match="before readiness"):
        manager.arm_late_compile_guard()
    manager.set_num_tokens_per_rank(3)
    assert manager.phase_enter(key, ctx)[0] is decode
    decode.set_num_tokens_per_rank.assert_called_once_with(3)
    admitted = AdmitContext(["first"], [0])
    manager.admit(key, admitted)
    decode.admit.assert_called_once_with(admitted)
    manager.prewarm_decode_graphs(decode.primary, (1, 2, 4))
    manager.prewarm_decode_graphs(decode.primary, (1, 2, 4))
    decode.prewarm_decode_graphs.assert_called_once()
    with pytest.raises(RuntimeError, match="GPU page pool"):
        manager.prewarm_decode_graphs(object(), (1, 2, 4))
    manager.arm_late_compile_guard()
    decode.seal.assert_called_once()
    lengths = torch.tensor([1], dtype=torch.int32)
    manager.on_decode_step_metadata(lengths, 512)
    decode.on_decode_step_metadata.assert_called_once_with(lengths, 512)
    manager.on_decode_step_empty()
    decode.on_decode_step_empty.assert_called_once()
    manager.on_decode_round_cleanup()
    decode.on_decode_round_cleanup.assert_called_once()
    manager.phase_exit(key, ExitMode.SUSPEND)
    decode.suspend.assert_called_once()
    assert manager.decode_graphs_persist_across_suspend
    assert not manager.decode_experts_resident
    prompt = PhaseKey("prefill", "streamed")
    assert manager.phase_enter(prompt, PhaseEnterContext())[0] is prefill
    manager.admit(prompt, AdmitContext(["next"]))
    prefill.admit.assert_called_once()
    manager.phase_exit(prompt, ExitMode.RETIRE)
    prefill.close.assert_called_once()
    assert manager.phase_enter(key, ctx)[0] is decode
    assert decode.resume.call_count == 2
    assert built.call_count == 2
    manager.phase_exit(key, ExitMode.RETIRE)
    decode.close.assert_called_once()


def test_v41_prefill_copy_stream_order(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch

    from batchgen.models.deepseek.deepseekv41_flash.wrappers import _LayerCopies

    stream = Mock(device="cuda:0")
    compute = Mock()
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext(s))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: compute)
    monkeypatch.setattr(torch.cuda, "Event", Mock)
    monkeypatch.setattr(
        torch,
        "empty_like",
        lambda t, device: Mock(shape=t.shape, dtype=t.dtype),
    )
    sources = [
        SimpleNamespace(
            device=torch.device("cpu"),
            is_pinned=lambda: True,
            is_contiguous=lambda: True,
            shape=(1,),
            dtype=torch.uint8,
        )
        for _ in range(3)
    ]
    copies = _LayerCopies([{"weight": t} for t in sources], stream)
    for i in range(3):
        buf = copies.run(i, lambda weights: weights["weight"], (), {})
        buf.copy_.assert_called_with(sources[i], non_blocking=True)
        compute.wait_event.assert_called_with(copies.ready[i % 2])
        copies.consumed[i % 2].record.assert_called_with(compute)
    stream.wait_event.assert_called_with(copies.consumed[0])
    assert copies.buffers[0]["weight"].copy_.call_count == 2
    sources[0].is_pinned = lambda: False
    with pytest.raises(ValueError, match="pinned host storage"):
        _LayerCopies([{"weight": sources[0]}], stream)


def test_exact_slot_boundary_and_phase_factory():
    length = 256
    slot = DEEPSEEK_V41_FLASH_PROFILE.bytes_per_sequence(length)
    args = SimpleNamespace(
        gpu_arch="hopper",
        machine_family=MachineFamily.H200,
        world_size=8,
        max_prompt_length=128,
        max_decoding_length=128,
        host_kv_cache_size=(slot - 1) / 2**30,
    )
    with pytest.raises(ValueError, match=str(slot)):
        get_initializer(MODEL)(args)
    args.host_kv_cache_size = slot / 2**30
    initializer = get_initializer(MODEL)(
        args, serving_model_factory=torch.nn.Module
    )
    assert initializer.engine_config.KV_Storage_Config.num_host_slots == 1
    assert (
        initializer.loaded_model_config.serving_model_factory is torch.nn.Module
    )
    with pytest.raises(ValueError, match="weights_storage"):
        initializer.Init(None)


def test_local_config_rejects_unsupported_precision_and_geometry(tmp_path):
    import json

    config = load_config(MODEL)
    path = tmp_path / "config.json"
    raw = dict(
        model_type="deepseek_v41",
        dtype="bfloat16",
        quantization_config=config.quantization_config,
        text_config=dict(num_key_value_heads=2),
    )
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="num_key_value_heads"):
        load_config(str(tmp_path))
    raw["quantization_config"]["weight_block_size"] = [128, 128]
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="quantization_config"):
        load_config(str(tmp_path))


def test_sm90_deepgemm_block32_probe_routes_to_triton(monkeypatch, caplog):
    import sys
    from contextlib import nullcontext
    from unittest.mock import Mock

    from batchgen.models.deepseek.deepseekv41_flash import serving_mxfp8 as mx

    probe = Mock(side_effect=RuntimeError("Unknown SF transformation"))
    monkeypatch.setitem(sys.modules, "deep_gemm", SimpleNamespace(fp8_gemm_nt=probe))
    monkeypatch.setattr(mx, "_DEEPGEMM_BLOCK32_CACHE", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    orig_zeros, orig_ones, orig_empty = torch.zeros, torch.ones, torch.empty
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda shape, *a, device=None, **kw: orig_zeros(shape, *a, device="cpu", **kw),
    )
    monkeypatch.setattr(
        torch,
        "ones",
        lambda shape, *a, device=None, **kw: orig_ones(shape, *a, device="cpu", **kw),
    )
    monkeypatch.setattr(
        torch,
        "empty",
        lambda shape, *a, device=None, **kw: orig_empty(shape, *a, device="cpu", **kw),
    )
    fake_cuda = torch.device("cuda:0")
    with caplog.at_level("WARNING"):
        assert mx._deepgemm_nt(fake_cuda) is None
        assert mx._deepgemm_nt(fake_cuda) is None
    assert probe.call_count == 1
    assert "Unknown SF transformation" in caplog.text
