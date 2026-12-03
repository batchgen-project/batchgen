"""HY4-A49B host construction through the worker's planning seams."""

import sys
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from batchgen.get_initializer import get_initializer
from batchgen.get_parallel_strategy_manager import get_parallel_strategy_manager
from batchgen.models.hy.hy_v4 import hy_v4_initializer
from batchgen.models.hy.hy_v4.hy_v4_parameter_server import HyV4ParameterServer
from batchgen.parallel_declaration import (
    SCHEME_TP,
    DecodeGraphDeclaration,
    ParallelDeclarationError,
    UnsupportedLayoutError,
    check_built_layout_is_planned,
    check_planned_server_layout,
    resolve_server_layout,
)
from batchgen.phase_lifecycle import (
    AdmitContext,
    ExitMode,
    PhaseEnterContext,
    PhaseKey,
    verify_phase_contract,
)

from .test_hy_v4_native_publication import full_publication
from .test_hy_v4_parameter_server import _initializer_args, checkpoint


def _args(checkpoint, **options):
    directory, _, _ = checkpoint
    args = _initializer_args(directory)
    vars(args).update(options)
    return args


def _build_manager(initializer, world_size=1, rank=0):
    core, engine, model, rich = initializer.Init(None)
    manager_class = get_parallel_strategy_manager(initializer.model_name)
    return manager_class(
        rich, engine, model, core, initializer.skeleton_state_dict,
        rank, rank, world_size,
    )


@pytest.mark.parametrize(
    "world_size, rank, offload_ratio, residency, resident",
    [(1, 0, 0.0, "resident", 3), (1, 0, 0.5, "partial", 1), (3, 2, 0.0, "resident", 1)],
)
def test_build_matches_plan(checkpoint, world_size, rank, offload_ratio, residency, resident, monkeypatch):
    def unexpected_cuda(method, *args, **kwargs):
        pytest.fail(f"host construction called torch.cuda.{method}")

    for method in ("is_available", "get_device_properties", "set_device"):
        monkeypatch.setattr(torch.cuda, method, partial(unexpected_cuda, method))

    args = _args(
        checkpoint, world_size=world_size, rank=rank, global_rank=rank, local_rank=rank,
        prefill_attention_tp=1, prefill_moe_ep=1, decode_attention_tp=1, decode_moe_ep=world_size,
        enable_ep_with_offloading=bool(offload_ratio), ep_offloading_ratio=offload_ratio,
    )
    initializer = get_initializer(args.huggingface_ckpt_name)(args)
    core, engine, model, rich = initializer.Init(None)
    planned = engine.Basic_Config.server_layout
    assert initializer.get_server_layout() is planned
    assert initializer.planner.config is engine is initializer.engine_config
    manager_class = get_parallel_strategy_manager(args.huggingface_ckpt_name)
    check_planned_server_layout(manager_class, planned, world_size)

    manager = manager_class(
        rich, engine, model, core, initializer.skeleton_state_dict,
        rank, rank, world_size,
    )
    built, declaration = resolve_server_layout(manager, world_size)
    check_built_layout_is_planned(manager_class.__name__, planned, built)
    assert manager.server_layout is planned
    assert built == planned
    assert declaration == planned.declaration()
    assert declaration.decode_graph == DecodeGraphDeclaration.off()
    assert declaration.decode_graph.buckets is None
    assert declaration.rendered_slots() == {
        "prefill_attention": "dp:streamed",
        "prefill_moe": "dp:streamed",
        "decode_attention": "dp:resident",
        "decode_moe": f"ep{world_size}:{residency}",
    }
    assert built.prefill.attention_groups == built.prefill.moe_groups == built.decode.attention_groups
    assert built.decode.attention_groups == tuple((i,) for i in range(world_size))
    assert built.decode.moe_groups == (tuple(range(world_size)),)
    assert engine.Basic_Config.world_size == manager.world_size == world_size
    assert engine.Basic_Config.rank == manager.local_rank == manager.global_rank == rank
    assert engine.EP_Config.num_local_expert_per_layer == resident
    assert manager.engine_config is engine and manager.model_config is model
    assert manager.loaded_model_config is rich
    assert manager.core_engine is None
    assert manager.skeleton_state_dict is initializer.skeleton_state_dict
    assert manager.weight_copy_task == {}
    assert manager.model is None
    assert verify_phase_contract(manager) == []
    assert manager.holds_instance("prefill") is False
    assert manager.holds_instance("decode") is False


def test_engine_projects_checkpoint_geometry_and_precision(checkpoint):
    initializer = get_initializer("tencent/Hy4")(_args(checkpoint))
    _, engine, model, rich = initializer.Init(None)
    assert (model.num_hidden_layers, model.num_local_experts, model.first_k_dense_replace) == (
        rich.num_hidden_layers, rich.n_routed_experts, rich.first_k_dense_replace,
    )
    assert (model.num_attention_heads, model.num_key_value_heads, model.head_dim) == (
        rich.num_attention_heads, rich.num_key_value_heads, rich.qk_head_dim,
    )
    assert (model.compressed_kv_dim, model.index_head_dim, model.index_topk) == (
        rich.compressed_kv_dim, rich.index_head_dim, rich.index_topk,
    )
    assert all(tensor.is_meta for tensor in initializer.skeleton.parameters())
    assert all(tensor.device.type == "cpu" for tensor in initializer.skeleton_state_dict.values())
    basic = engine.Basic_Config
    assert basic.device_torch == torch.device("cpu")
    assert basic.weight_dtype_torch == basic.kv_dtype_torch == basic.activation_dtype_torch == torch.bfloat16
    buffers = engine.GPU_Buffer_Config
    assert basic.module_types == ["attn", "routed_expert", "shared_expert"]
    for module, key in {
        "attn": "attn_0",
        "routed_expert": f"routed_expert_{rich.first_k_dense_replace}_0",
        "shared_expert": f"shared_expert_{rich.first_k_dense_replace}",
    }.items():
        weights = initializer.parameter_server.get_weights(key)
        assert buffers.module_shapes[module] == {
            name: list(tensor.shape) for name, tensor in weights.items()
        }
        assert buffers.weight_dtypes[module] == torch.bfloat16
    assert buffers.tensor_dtypes == {"attn": {"learnable_sink_param": torch.float32}}
    for kv in (engine.Host_Paged_KV_Config, engine.Device_Paged_KV_Config):
        assert (kv.num_layers, kv.num_k_heads, kv.k_head_dim) == (
            rich.num_hidden_layers, 1, rich.compressed_kv_dim,
        )
        assert kv.kv_dtype == "bfloat16" and kv.num_v_heads == 0
        assert kv.num_pages_per_layer == 0


@pytest.mark.parametrize(
    "options, refusal",
    [
        ({"prefill_moe_mode": "resident_ep"}, r"resident_ep .*full-resident prefill.*BF16"),
        ({"world_size": 3, "prefill_attention_tp": 3}, r"--prefill-attention-tp 3 .*prefill attention=dp:streamed"),
        ({"world_size": 2}, r"decode world-EP layout over 2 ranks cannot evenly partition 3"),
        ({"world_size": 9}, r"requires world_size in \[1, 8\] or a multiple of 8.*9"),
        ({"world_size": 16}, r"decode world-EP layout over 16 ranks cannot evenly partition 3"),
        ({"enable_ep_with_offloading": True, "ep_offloading_ratio": 1.0}, r"decode ep1 layout refuses 0 resident"),
    ],
)
def test_planner_refuses_unsupported_layout_by_name(checkpoint, options, refusal):
    with pytest.raises(UnsupportedLayoutError, match=refusal):
        get_initializer("tencent/Hy4")(_args(checkpoint, **options))


def test_manager_rejects_undeclared_layout(checkpoint):
    initializer = get_initializer("tencent/Hy4")(_args(checkpoint, world_size=3))
    basic = initializer.engine_config.Basic_Config
    prefill = basic.server_layout.prefill
    tp_attention = replace(prefill.attention, scheme=SCHEME_TP, group_size=3)
    basic.server_layout = replace(basic.server_layout, prefill=replace(prefill, attention=tp_attention))
    with pytest.raises(UnsupportedLayoutError, match=r"layout prefill attention=tp3:streamed"):
        _build_manager(initializer, world_size=3)


def test_manager_rejects_mismatched_decode_residency(checkpoint):
    initializer = get_initializer("tencent/Hy4")(
        _args(checkpoint, enable_ep_with_offloading=True, ep_offloading_ratio=0.5)
    )
    ep = initializer.engine_config.EP_Config
    ep.enable_offloading = False
    ep.offloading_ratio = 0.0
    with pytest.raises(ParallelDeclarationError, match=r"decode layout .*ep1:partial.*conflicts with the EP split"):
        _build_manager(initializer)


def test_device_paths_refuse_by_name(checkpoint, monkeypatch):
    initializer = get_initializer("tencent/Hy4")(_args(checkpoint))
    manager = _build_manager(initializer)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    decode_ctx = PhaseEnterContext(comm=object(), max_num_seq=1)
    for phase in ("prefill", "decode"):
        key = PhaseKey(phase, "streamed")
        with pytest.raises(NotImplementedError, match=r"phase_enter: CUDA is unavailable"):
            manager.phase_enter(key, decode_ctx if phase == "decode" else PhaseEnterContext())
        with pytest.raises(RuntimeError, match=rf"admit: no live {phase} instance"):
            manager.admit(key, AdmitContext([]))
        for mode in ExitMode:
            if mode is ExitMode.SUSPEND:
                with pytest.raises(NotImplementedError, match=rf"phase_exit: {phase} suspend requires"):
                    manager.phase_exit(key, mode)
            else:
                assert manager.phase_exit(key, mode) is None
        assert manager.holds_instance(phase) is False
    with pytest.raises(NotImplementedError, match=r"HyV4Initializer.Init: CUDA is unavailable"):
        initializer.Init(object())
    assert initializer.get_cuda_graph_adapter() is None
    with pytest.raises(NotImplementedError, match=r"parallel_declaration: decode CUDA graph"):
        manager.parallel_declaration(DecodeGraphDeclaration(mode="graph", buckets=(1,)))
    assert manager.configure_prefill().layout is manager.server_layout.prefill
    assert manager.configure_decoding(1, decode_ctx.comm).layout is manager.server_layout.decode
    with pytest.raises(NotImplementedError, match=r"share_skeleton_on_device: CUDA is unavailable"):
        manager.share_skeleton_on_device()
    assert manager.decode_prewarm_compiles_kernels is False
    monkeypatch.setattr(torch, "compile", lambda *a, **kw: pytest.fail("HY4 decode prewarm compiled"))
    assert manager.prewarm_decode_graphs(object()) is None
    with pytest.raises(NotImplementedError, match=r"prewarm_decode_graphs: decode CUDA graph buckets"):
        manager.prewarm_decode_graphs(None, decode_buckets=(1,))
    assert manager.default_prefill_moe_mode() == "streamed"
    assert manager.set_prefill_moe_mode("streamed") is None
    with pytest.raises(UnsupportedLayoutError, match=r"set_prefill_moe_mode: prefill_moe_mode 'resident_ep'"):
        manager.set_prefill_moe_mode("resident_ep")


def test_native_init_passes_the_worker_storage_to_core_before_initializing(full_publication, monkeypatch):
    directory, config, _ = full_publication
    published = HyV4ParameterServer(directory, config)
    storage = SimpleNamespace(get_tensor=published.get_weights)
    monkeypatch.setattr(
        hy_v4_initializer, "HyV4ParameterServer",
        lambda *args: pytest.fail("native initializer reread the checkpoint"),
    )
    initializer = get_initializer("tencent/Hy4")(_args(
        full_publication, device=1, local_rank=1, rank=1, world_size=3,
        skeleton_state_dict=published.skeleton_state_dict,
    ))
    calls = []
    core = SimpleNamespace(Init=lambda: calls.append("Init"))

    def construct(engine, model, weights_storage):
        calls.append("construct")
        assert weights_storage is storage
        assert engine is initializer.engine_config and model is initializer.model_config
        assert engine.Basic_Config.device == 1
        assert engine.Basic_Config.device_torch == torch.device("cuda:1")
        assert engine.GPU_Buffer_Config.num_prefill_module_buffer == {
            "attn": 1, "routed_expert": 1, "shared_expert": 1,
        }
        assert engine.GPU_Buffer_Config.num_decoding_module_buffer == {"routed_expert": 0}
        assert engine.GPU_Buffer_Config.tensor_dtypes == {
            "attn": {"learnable_sink_param": torch.float32},
        }
        return core

    monkeypatch.setitem(sys.modules, "batchgen.native_loader", SimpleNamespace(
        core_engine=SimpleNamespace(batchgen=construct),
    ))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: calls.append(("set_device", device)))
    assert initializer.Init(storage) == (
        core, initializer.engine_config, initializer.model_config, initializer.loaded_model_config,
    )
    assert calls == [("set_device", 1), "construct", "Init"]


def test_expert_split_accepts_whole_node_multiples():
    """4x8 H20 (world=32): 256 routed experts split 8 per rank (the e12 form)."""
    from types import SimpleNamespace

    from batchgen.models.hy.hy_v4.Parallel_Strategy_Manager import (
        resolve_decode_expert_split,
    )

    config = SimpleNamespace(n_routed_experts=256)
    ep = SimpleNamespace(enable_offloading=False, offloading_ratio=0.0)
    assert resolve_decode_expert_split(config, ep, 32) == (8, 8)
    assert resolve_decode_expert_split(config, ep, 8) == (32, 32)
    with pytest.raises(UnsupportedLayoutError, match=r"multiple of 8.*12"):
        resolve_decode_expert_split(config, ep, 12)
