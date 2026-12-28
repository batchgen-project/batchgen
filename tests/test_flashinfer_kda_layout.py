"""FlashInfer pool selection, decode indices and state views on CPU."""

from types import SimpleNamespace

import pytest
import torch

from tests.triton_cpu_stub import install_triton_cpu_stub

install_triton_cpu_stub()

from batchgen.kv_cache.kda_state_gpu_manager import (
    KDAStateGPUConfig,
    KDAStateGPUManager,
)
from batchgen.models.moonshotai.kimi_linear import serving_modules as serving
from batchgen.models.moonshotai.kimi_linear import triton_prewarm
from batchgen.models.moonshotai.kimi_linear.cuda_graph_segments import (
    KimiLinearDecodeGraph,
    KimiLinearSpanSegment,
)
from batchgen.models.moonshotai.kimi_linear.wrappers import (
    KDALayerState,
    KDASlotManager,
)


def make_module(heads=12, device="cpu"):
    module = torch.nn.Module()
    module.config = SimpleNamespace(model_type="kimi_k3")
    module.num_heads, module.head_dim, module.conv_size = heads, 128, 4
    module.use_full_rank_gate = True
    module.gate_lower_bound = -5.
    channels = heads * 128
    for name in ("q_conv1d", "k_conv1d", "v_conv1d"):
        conv = torch.nn.Conv1d(channels, channels, 4, groups=channels, bias=False)
        setattr(module, name, conv)
    module.A_log = torch.zeros(heads, device=device)
    module.dt_bias = torch.zeros(channels, device=device)
    module.o_norm = torch.nn.LayerNorm(128)
    hidden = 32
    for name in ("q_proj", "k_proj", "v_proj", "g_proj"):
        setattr(module, name, torch.nn.Linear(hidden, channels, bias=False))
    module.f_a_proj = torch.nn.Linear(hidden, 128, bias=False)
    module.f_b_proj = torch.nn.Linear(128, channels, bias=False)
    module.b_proj = torch.nn.Linear(hidden, heads, bias=False)
    module.o_proj = torch.nn.Linear(channels, hidden, bias=False)
    for projection in (module.q_proj, module.k_proj, module.v_proj, module.g_proj,
                       module.f_a_proj, module.f_b_proj, module.b_proj, module.o_proj):
        projection.bfloat16()
    module.to(device)
    assert serving.fuse_kda_decode_projections(module)
    return module


def make_state(layout="vk", heads=12, device="cpu"):
    config = KDAStateGPUConfig(
        num_kda_layers=1, num_state_items=4, num_heads=heads,
        cuda_graph_max_slots=4, recurrent_layout=layout,
    )
    manager = KDAStateGPUManager(config=config, device=device)
    manager.initialize()
    state = KDALayerState(
        KDASlotManager(manager), *manager.get_layer_conv_views(0),
        manager.get_layer_recurrent_view(0), *manager.get_layer_pools_with_null(0),
        recurrent_layout=manager.recurrent_layout,
    )
    return state


def test_unknown_layout_fails_at_config_creation():
    with pytest.raises(ValueError, match="recurrent_layout"):
        make_state("auto")


def test_backend_probe_checks_capability_and_upstream_availability(monkeypatch):
    import sys

    api = SimpleNamespace(_FUSED_KDA_DECODE_AVAILABLE=False, fused_kda_decode=lambda: None)
    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(kda_decode=api))
    probe = serving._flashinfer_kda_backend.__wrapped__
    device = torch.device("cuda:0")
    assert probe(torch.device("cpu")) is None
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (9, 0))
    assert probe(device) is None
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (10, 0))
    assert probe(device) is None
    api._FUSED_KDA_DECODE_AVAILABLE = True
    assert probe(device) is None
    api.fused_kda_decode = lambda *, backend: None
    with pytest.raises(RuntimeError, match="state_indices_mode"):
        probe(device)
    api.fused_kda_decode = lambda *, backend, state_indices_mode: (backend, state_indices_mode)
    assert probe(device) is api.fused_kda_decode


@pytest.mark.parametrize("defect", [
    "backend", "gate", "bias", "weight_shape", "weight_dtype", "conv_size",
    "head_dim", "heads", "dt_bias", "o_norm", "conv_dtype", "recurrent_dtype",
    "conv_qkv_pool", "conv_strides", "recurrent_pool_with_null", "cur_decode_slots_plus1",
])
def test_vk_decode_refuses_incompatible_inputs(monkeypatch, defect):
    module = make_module()
    serving.prepare_flashinfer_kda_conv_weight(module)
    state = make_state()
    state.cur_decode_slots_plus1 = torch.ones(1, dtype=torch.int32)

    def unexpected(**kwargs):
        pytest.fail("incompatible state reached the kernel")

    monkeypatch.setattr(serving, "_flashinfer_kda_backend",
                        lambda device: None if defect == "backend" else unexpected)
    if defect == "gate":
        module.use_full_rank_gate = False
    elif defect == "bias":
        module.k_conv1d.bias = torch.nn.Parameter(torch.ones(12 * 128))
    elif defect == "weight_shape":
        module.q_conv1d.weight = torch.nn.Parameter(torch.zeros(12 * 128, 4))
    elif defect == "weight_dtype":
        module.v_conv1d.bfloat16()
    elif defect in ("conv_size", "head_dim"):
        setattr(module, defect, 1)
    elif defect == "heads":
        module.num_heads = 6
    elif defect == "dt_bias":
        module.dt_bias = module.dt_bias.bfloat16()
    elif defect == "o_norm":
        module.o_norm.bfloat16()
    elif defect == "conv_dtype":
        state.conv_qkv_pool = state.conv_qkv_pool.float()
    elif defect == "conv_strides":
        state.conv_qkv_pool = state.conv_qkv_pool.contiguous()
    elif defect == "recurrent_dtype":
        state.recurrent_pool_with_null = state.recurrent_pool_with_null.bfloat16()
    elif defect in ("conv_qkv_pool", "recurrent_pool_with_null", "cur_decode_slots_plus1"):
        setattr(state, defect, None)
    with pytest.raises(RuntimeError, match="vk KDA"):
        serving._kda_fused_decode(module, torch.empty(1), None, None, None, state, None)


def test_eager_graph_and_compare_use_private_or_stable_shifted_slots():
    state = make_state()
    manager = state.slot_manager.state_manager
    for sid in (10, 20, 30):
        state.slot_manager.alloc(sid)
    with pytest.raises(ValueError, match="distinct state slots"):
        manager.prepare_decode_step([10, 10])
    manager.prepare_decode_step([10, 30, 30], live_count=1)
    assert manager.get_prepared_state_slots_plus1()[1:].tolist() == [0, 0]
    state.set_decode_batch([20, 10])
    assert torch.equal(state.cur_decode_slots_plus1, state.cur_decode_slots + 1)
    slots = manager.prepare_decode_step([10, 20, 30], live_count=2)
    buf = SimpleNamespace(kda_slots=slots, kda_slots_plus1=manager.get_prepared_state_slots_plus1(),
                          kda_output=None)
    segment = SimpleNamespace(_statics={3: buf}, is_kda=True, kda_state=state,
                              attn=SimpleNamespace(num_heads=12, head_dim=128))
    KimiLinearSpanSegment.setup_static_buffers(segment, 3)
    assert state.cur_decode_slots_plus1[-1] == 0
    manager.prepare_decode_step([20, 10, 30], live_count=1)
    assert state.cur_decode_slots_plus1.tolist() == [slots[0].item() + 1, 0, 0]
    assert state.cur_decode_slots_plus1.data_ptr() == buf.kda_slots_plus1.data_ptr()
    state.conv_qkv_pool.normal_()
    state.recurrent_pool_with_null.normal_()
    graph = SimpleNamespace(_slot_index_long=torch.tensor([2, 0]),
                            _compare_arange=torch.arange(2, dtype=torch.int32))
    clone = KimiLinearDecodeGraph._clone_kda_state(graph, state)
    assert clone.recurrent_layout == "vk"
    assert clone.conv_qkv_pool.stride() == state.conv_qkv_pool.stride()
    assert clone.cur_decode_slots_plus1.tolist() == [1, 2]
    assert torch.equal(clone.conv_qkv_pool, state.conv_qkv_pool[[0, 3, 1]])
    assert torch.equal(clone.recurrent_pool_with_null, state.recurrent_pool_with_null[[0, 3, 1]])
    assert clone.conv_q.data_ptr() == clone.conv_qkv_pool[1].data_ptr()
    assert clone.recurrent_pool.data_ptr() == clone.recurrent_pool_with_null[1].data_ptr()
    assert clone.recurrent_pool.data_ptr() != state.recurrent_pool[2].data_ptr()


def test_vk_reset_clears_only_selected_slots_across_layers():
    manager = KDAStateGPUManager(config=KDAStateGPUConfig(
        num_kda_layers=2, num_state_items=3, num_heads=1, head_dim=2, recurrent_layout="vk",
    ), device="cpu")
    manager.initialize()
    for layer in range(2):
        conv, _ = manager.get_layer_pools_with_null(layer)
        assert conv.stride() == (18, 1, 6)
        conv.fill_(1)
    manager.reset_state_items([0, 2])
    for layer in range(2):
        conv, _ = manager.get_layer_pools_with_null(layer)
        assert torch.all(conv[[0, 2]] == 1)
        for plane in manager.get_layer_conv_views(layer):
            assert plane.stride() == conv.stride()
            assert torch.all(plane[[0, 2]] == 0)


def test_prewarm_dispatch_uses_live_layout_and_packed_weight(monkeypatch):
    module = make_module()
    template = make_state()
    calls = []

    def backend(**kwargs):
        calls.append(kwargs)
        return torch.zeros_like(kwargs["raw_gate"])

    monkeypatch.setattr(serving, "_flashinfer_kda_backend", lambda device: backend)
    assert serving.supports_flashinfer_kda_decode(module, template.conv_q.device,
                                                 torch.float32, torch.bfloat16)
    serving.prepare_flashinfer_kda_conv_weight(module)
    weight = module._flashinfer_kda_conv_weight
    for packed, conv in zip(weight, (module.q_conv1d, module.k_conv1d, module.v_conv1d)):
        assert torch.equal(packed, conv.weight[:, 0].T)
    module.kda_decode_serving = serving.kda_decode_serving.__get__(module)
    for rows in (1, 3, 16):
        triton_prewarm._run_kda_decode(module, template, rows)
        call = calls[-1]
        assert call["backend"] == "auto"
        assert call["state_indices_mode"] == "unique_or_null"
        assert call["weight"] is weight
        assert call["state_indices"].tolist() == list(range(1, rows + 1))
        assert call["state"].shape == (rows + 1, 12, 128, 128)
        assert call["conv_state"].stride() == template.conv_qkv_pool.stride() == (3 * 4608, 1, 4608)
        assert call["conv_state"].data_ptr() != template.conv_qkv_pool.data_ptr()


def test_vk_prewarm_runs_every_active_decode_bucket(monkeypatch):
    seen = []
    monkeypatch.setattr(triton_prewarm, "_run_kda_decode",
                        lambda module, state, rows: seen.append(rows))
    buckets = [1, 8, 16, 32, 64, 128, 256, 360, 512]
    template = SimpleNamespace(recurrent_layout="vk")
    entries = triton_prewarm.kda_decode_entries(None, template, buckets)
    assert all(entry.required for entry in entries)
    triton_prewarm.run_prewarm(entries, sync=lambda: None)
    assert seen == buckets


def test_vk_prewarm_failure_stops_startup(monkeypatch):
    def fail(*args):
        raise RuntimeError("cannot compile")

    monkeypatch.setattr(triton_prewarm, "_run_kda_decode", fail)
    entries = triton_prewarm.kda_decode_entries(None, make_state(), [2])
    with pytest.raises(RuntimeError, match="Required prewarm entry kda_decode/b2"):
        triton_prewarm.run_prewarm(entries, sync=lambda: None)


@pytest.mark.parametrize("source_layout,target_layout", [("kv", "vk"), ("vk", "kv"), ("vk", "vk")])
def test_snapshot_restores_canonical_matrices(source_layout, target_layout):
    from batchgen.prefix_reuse.trajectory_commit import (
        KDAStateSnapshotReader,
        profile_from_kda_state_config,
        snapshot_chunks_digest,
    )
    from batchgen.prefix_reuse.trajectory_restore import KDAStateSnapshotWriter

    source = make_state(source_layout)
    target = make_state(target_layout)
    source_slot = source.slot_manager.alloc(10)
    target_slot = target.slot_manager.alloc(11)
    canonical = torch.randn_like(source.recurrent_pool[source_slot])
    source.recurrent_pool[source_slot].copy_(
        canonical.transpose(-1, -2) if source_layout == "vk" else canonical
    )
    manager = source.slot_manager.state_manager
    profile = profile_from_kda_state_config(manager.config)
    reader = KDAStateSnapshotReader(state_manager_provider=lambda: manager, profile=profile)
    writer = KDAStateSnapshotWriter(state_manager_provider=lambda: target.slot_manager.state_manager,
                                    profile=profile)
    chunks = reader.read_slot(10)
    writer.write_slot(11, chunks)
    assert writer.slot_digest(11) == snapshot_chunks_digest(chunks)
    restored = target.recurrent_pool[target_slot]
    assert torch.equal(restored.transpose(-1, -2) if target_layout == "vk" else restored,
                       canonical)
