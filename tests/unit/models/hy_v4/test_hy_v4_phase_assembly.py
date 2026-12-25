"""Exercise the HY4 phase assembly and lease lifecycle on the host."""

from collections import deque
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from batchgen.models.get_initializer import get_initializer
from batchgen.models.hy.hy_v4.model import HyV4ForCausalLM
from batchgen.models.hy.hy_v4.wrappers import HyV4AttnWrapper, HyV4ExpertWrapper
from batchgen.models.wrappers import AttnWrapperBase
from batchgen.contracts.phase_lifecycle import (
    AdmitContext,
    ExitMode,
    PhaseEnterContext,
    PhaseKey,
)
from tests.test_worker_weight_passes import FakeEngine, WeightPasses

from .test_hy_v4_host_construction import _args, _build_manager
from .test_hy_v4_paged_kv import _bind_step, _HostView, _Pages


@pytest.fixture
def make_manager(checkpoint, monkeypatch):
    def build(**options):
        initializer = get_initializer("tencent/Hy4")(_args(checkpoint, **options))
        manager = _build_manager(initializer, options.get("world_size", 1), options.get("rank", 0))
        server = initializer.parameter_server
        acquired, released, outstanding = [], [], set()
        get_weights = server.get_weights

        def acquire(key):
            assert key not in outstanding
            tensors = get_weights(key)
            acquired.append(key)
            outstanding.add(key)
            return tensors

        def release(key):
            outstanding.remove(key)
            released.append(key)

        monkeypatch.setattr(server, "get_weights", acquire)
        monkeypatch.setattr(server, "free_weights_buffer_async", release)
        assert manager.parameter_server is initializer.loaded_model_config.parameter_server is server
        return manager, acquired, released, outstanding

    return build


@pytest.mark.parametrize(
    "phase, world, rank, offload, resident, streamed",
    [
        ("prefill", 1, 0, 0.5, (), (0, 1, 2)),
        ("decode", 1, 0, 0.5, (0,), (1, 2)),
        ("decode", 3, 2, 0.0, (2,), ()),
    ],
)
def test_phase_build_uses_plan_and_retires_leases(
    make_manager, monkeypatch, phase, world, rank, offload, resident, streamed,
):
    manager, acquired, released, outstanding = make_manager(
        world_size=world, rank=rank, enable_ep_with_offloading=bool(offload),
        ep_offloading_ratio=offload,
    )
    monkeypatch.setattr(manager, "_cuda_device", lambda operation: torch.device("cpu"))
    ctx = PhaseEnterContext(comm=object() if world > 1 else None, max_num_seq=2)
    key = PhaseKey(phase, "streamed")
    config = (
        manager.configure_prefill() if phase == "prefill"
        else manager.configure_decoding(ctx.max_num_seq, ctx.comm)
    )
    assert config.layout is getattr(manager.server_layout, phase)
    assert config.weight_mode == config.layout.moe.residency
    assert config.indexer_types == ("full", "shared", "full")
    assert config.first_k_dense_replace == 1
    assert tuple(config.resident_experts) == resident
    assert tuple(config.streamed_experts) == streamed
    if phase == "decode":
        assert config.comm is ctx.comm and config.padding_bsz == ctx.max_num_seq
    else:
        assert config.comm is config.padding_bsz is None

    model, task = manager.phase_enter(key, ctx)
    instance = getattr(manager, f"{phase}_instance")
    assert instance.config == config
    assert manager.model is model and manager.weight_copy_task is task
    assert manager.holds_instance(phase) is False
    assert manager.holds_instance("prefill" if phase == "decode" else "decode") is False
    assert model.config.phase == phase and manager.loaded_model_config.phase is None
    assert all(not parameter.is_meta for parameter in model.parameters())
    assert model.model.embed_tokens.weight.dtype == torch.bfloat16
    assert model.model.hc_head.hc_head_fn.weight.dtype == torch.float32
    assert task == {
        "attn": ["attn_0", "attn_1", "attn_2"] if phase == "prefill" else [],
        "routed_expert": [f"routed_expert_{i}_{j}" for i in (1, 2) for j in streamed],
        "shared_expert": ["shared_expert_1", "shared_expert_2"] if phase == "prefill" else [],
    }

    expected_keys = ["attn_0", "indexer_0", "attn_1"]
    expected_keys.extend(f"routed_expert_1_{j}" for j in (*resident, *streamed))
    expected_keys.append("shared_expert_1")
    expected_keys.extend(("attn_2", "indexer_2"))
    expected_keys.extend(f"routed_expert_2_{j}" for j in (*resident, *streamed))
    expected_keys.append("shared_expert_2")
    assert acquired == expected_keys
    assert outstanding == set(expected_keys) and not released

    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        assert isinstance(attn, HyV4AttnWrapper)
        assert attn.core_engine is instance.weights
        assert attn.persistent is (phase == "decode")
        assert attn.module.learnable_sink_param.dtype == torch.float32
        assert attn.module.q_a_proj.weight.dtype == torch.bfloat16
        assert (attn.module.q_a_proj.weight.numel() > 0) is (phase == "decode")
        assert attn.module.rotary_emb.inv_freq.device.type == "cpu"
        assert hasattr(attn.module, "indexer") is (i in (0, 2))
        if hasattr(attn.module, "indexer"):
            assert attn.module.indexer.wq_b.weight.dtype == torch.bfloat16
            assert attn.module.indexer.k_norm.weight.dtype == torch.float32
            assert attn.module.indexer.k_norm.bias.dtype == torch.float32
        if i == 0:
            continue
        assert tuple(layer.mlp.experts) == tuple(map(str, (*resident, *streamed)))
        assert tuple(layer.mlp.expert_range) == (*resident, *streamed)
        assert layer.mlp.phase == phase and layer.mlp.comm is config.comm
        shared = layer.mlp.shared_expert
        assert isinstance(shared, HyV4ExpertWrapper) and shared.expert_idx == -1
        for j in resident:
            expert = layer.mlp.experts[str(j)]
            assert isinstance(expert, HyV4ExpertWrapper) and expert.expert_idx == j
            cache = expert.load_weights(expert.module_key)
            source = manager.parameter_server.state_dict[f"model.layers.{i}.mlp.experts_gate_up"]
            torch.testing.assert_close(cache["gate_proj.weight"], source[j].chunk(2)[0].bfloat16())
        for j in streamed:
            expert = layer.mlp.experts[str(j)]
            assert isinstance(expert, HyV4ExpertWrapper) and expert.expert_idx == j
            with pytest.raises(NotImplementedError, match="streamed device weight lease"):
                expert.load_weights(expert.module_key)
        with pytest.raises(NotImplementedError, match="unsupported device.type='meta'"):
            layer.mlp(torch.empty(1, model.config.hidden_size, device="meta"))

    # Decode indices are rank-local slot IDs, so their values may exceed the
    # per-wave padding width. The rank may own only a subset of the UUIDs.
    assert manager.admit(
        key, AdmitContext(["a", "b", "c"], [17, 29] if phase == "decode" else None),
    ) is None
    reentered_model, reentered_task = manager.phase_enter(key, ctx)
    assert reentered_model is model and reentered_task is task
    assert acquired == expected_keys

    manager.phase_exit(key, ExitMode.RETIRE)
    assert released == expected_keys[::-1] and not outstanding
    assert manager.holds_instance(phase) is False
    assert manager.model is None and manager.weight_copy_task == {}
    assert instance.weights.host == instance.weights.resident_experts == {}


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_cuda_refusal_releases_all_phase_leases(make_manager, monkeypatch, phase):
    manager, acquired, released, outstanding = make_manager()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(NotImplementedError, match="phase_enter: CUDA is unavailable"):
        manager.phase_enter(PhaseKey(phase, "streamed"), PhaseEnterContext(object(), 1))
    assert acquired[:3] == ["attn_0", "indexer_0", "attn_1"]
    assert acquired[-1] == "shared_expert_2"
    assert released == acquired[::-1] and not outstanding
    assert not any(manager.holds_instance(phase) for phase in ("prefill", "decode"))
    assert manager.model is None and manager.weight_copy_task == {}


def test_failed_acquisition_releases_earlier_leases_and_allows_retry(make_manager, monkeypatch):
    manager, acquired, released, outstanding = make_manager()
    monkeypatch.setattr(manager, "_cuda_device", lambda operation: torch.device("cpu"))
    get_weights = manager.parameter_server.get_weights

    def fail_at_first_expert(key):
        if key == "routed_expert_1_0":
            raise KeyError(key)
        return get_weights(key)

    key = PhaseKey("prefill", "streamed")
    ctx = PhaseEnterContext()
    with monkeypatch.context() as patch:
        patch.setattr(manager.parameter_server, "get_weights", fail_at_first_expert)
        with pytest.raises(KeyError, match="routed_expert_1_0"):
            manager.phase_enter(key, ctx)
    assert acquired == ["attn_0", "indexer_0", "attn_1"]
    assert released == acquired[::-1] and not outstanding
    assert not manager.holds_instance("prefill")
    manager.phase_enter(key, ctx)
    manager.phase_exit(key, ExitMode.RETIRE)
    assert not outstanding


@pytest.mark.parametrize(
    "ctx, missing",
    [
        (PhaseEnterContext(), "comm"),
        (PhaseEnterContext(max_num_seq=1), "comm"),
        (PhaseEnterContext(comm=object()), "max_num_seq"),
        (PhaseEnterContext(comm=object(), max_num_seq=0), "max_num_seq"),
    ],
)
def test_decode_rejects_incomplete_context_before_acquiring_leases(make_manager, ctx, missing):
    manager, acquired, _, outstanding = make_manager(world_size=3)
    with pytest.raises(ValueError, match=rf"phase_enter: decode requires .*PhaseEnterContext\.{missing}"):
        manager.phase_enter(PhaseKey("decode", "streamed"), ctx)
    assert not acquired and not outstanding and not manager.holds_instance("decode")


def test_admission_and_transition_require_compatible_live_instance(make_manager, monkeypatch):
    manager, _, _, outstanding = make_manager()
    monkeypatch.setattr(manager, "_cuda_device", lambda operation: torch.device("cpu"))
    key = PhaseKey("decode", "streamed")
    ctx = PhaseEnterContext(comm=object(), max_num_seq=1)
    manager.phase_enter(key, ctx)
    other = PhaseKey("prefill", "streamed")
    with pytest.raises(RuntimeError, match="phase_enter: retire the live phase"):
        manager.phase_enter(other, PhaseEnterContext())
    with pytest.raises(RuntimeError, match="admit: no live prefill instance"):
        manager.admit(other, AdmitContext([]))
    with pytest.raises(ValueError, match="admit: decode requires local_indices"):
        manager.admit(key, AdmitContext(["a"]))
    with pytest.raises(ValueError, match="admit: decode local_indices exceed"):
        manager.admit(key, AdmitContext(["a", "b"], [5, 6]))
    with pytest.raises(NotImplementedError, match="phase_exit: decode suspend requires"):
        manager.phase_exit(key, ExitMode.SUSPEND)
    assert outstanding and manager.decode_instance is not None
    assert not manager.holds_instance("decode")
    manager.phase_exit(key, ExitMode.RETIRE)
    assert not outstanding
    rebuilt, _ = manager.phase_enter(other, PhaseEnterContext())
    assert rebuilt is manager.model and manager.decode_instance is None
    manager.phase_exit(other, ExitMode.RETIRE)


def test_assembled_eager_prefill_obeys_worker_surface_and_streamed_lease_order(
    make_manager, monkeypatch,
):
    manager, _, _, outstanding = make_manager()
    monkeypatch.setattr(manager, "_cuda_device", lambda operation: torch.device("cpu"))
    server = manager.parameter_server
    # Synthetic fixture tensors have large values. Scale them before building
    # either model so a numerical comparison exercises all three layers.
    with torch.no_grad():
        for tensor in server.state_dict.values():
            tensor.mul_(0.001)
    loads = []
    releases = []
    installed = set()

    def get_weights(key):
        assert key in installed and loads == releases
        loads.append(key)
        return {
            name: tensor.to(torch.float32 if name == "learnable_sink_param" else torch.bfloat16)
            for name, tensor in server._module_weights[key].items()
        }

    def release(key):
        assert loads == [*releases, key]
        releases.append(key)

    manager.core_engine = SimpleNamespace(get_weights=get_weights, free_weights_buffer_async=release)
    key = PhaseKey("prefill", "streamed")
    monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "phase", "prefill")
    model, task = manager.phase_enter(key, PhaseEnterContext())
    installed.update(name for keys in task.values() for name in keys)
    ids = torch.tensor([[1, 2, 3]])
    padding_mask = torch.tensor([[1, 1, 0]])
    position_ids = torch.arange(ids.size(1)).unsqueeze(0)
    outputs = model(ids, attention_mask=padding_mask, position_ids=position_ids, use_cache=False)
    assert outputs.logits.shape == (1, ids.size(1), model.config.vocab_size)
    assert torch.isfinite(outputs.logits[:, -1, :]).all()
    assert loads == releases == [
        "attn_0", "attn_1", *task["routed_expert"][:3], "shared_expert_1",
        "attn_2", *task["routed_expert"][3:], "shared_expert_2",
    ]
    assert model.model.layers[0].self_attn.module.q_a_proj.weight.numel() == 0
    assert "attn_0" in outstanding

    reference = HyV4ForCausalLM(model.config).eval()
    for name, tensor in server.state_dict.items():
        if ".indexer." in name:
            continue
        fp32 = "learnable_sink_param" in name or ".hc_" in name
        reference.get_parameter(name).data = tensor.to(torch.float32 if fp32 else torch.bfloat16)
    causal = torch.full((3, 3), float("-inf"), dtype=torch.bfloat16).triu_(1)
    expected = reference(ids, attention_mask=causal.masked_fill(~padding_mask.bool(), float("-inf")))
    torch.testing.assert_close(outputs.logits[0], expected)

    layer = model.model.layers[0]
    with monkeypatch.context() as patch:
        patch.setattr(AttnWrapperBase.current_phase_state(), "prepack_mode", True)
        with pytest.raises(NotImplementedError, match="packed prefill"):
            layer(model.model.embed_tokens(ids), past_key_value=None, output_attentions=False, use_cache=False)
    manager.phase_exit(key, ExitMode.RETIRE)

    decode_key = PhaseKey("decode", "streamed")
    decode, _ = manager.phase_enter(decode_key, PhaseEnterContext(object(), 2))
    monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "phase", "decode")
    monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "gpu_paged_kv_manager", object())
    with pytest.raises(NotImplementedError, match="paged decode requires bound per-step KV metadata"):
        decode(ids[:, :1].expand(2, -1), position_ids=position_ids[:, :1], use_cache=False)
    manager.phase_exit(decode_key, ExitMode.RETIRE)


class _OneSlotWeightEngine(FakeEngine):
    """Check each type's producer order with independent queues per open pass."""

    def __init__(self, parameter_server):
        super().__init__(installed=False)
        self.parameter_server = parameter_server
        self.remaining = {}
        self.leased = {}

    def set_weight_copy_queue(self, task):
        assert not self.open and not self.remaining and not self.leased
        self.task = {kind: tuple(names) for kind, names in task.items() if names}
        self.kind_by_key = {key: kind for kind, names in self.task.items() for key in names}
        self.installed = bool(self.task)
        self._next = 1

    def begin_weight_pass(self, produce_only=False):
        assert not produce_only
        pass_id = super().begin_weight_pass(produce_only)
        if pass_id:
            self.remaining[pass_id] = {kind: deque(names) for kind, names in self.task.items()}
        return pass_id

    def get_weights(self, key):
        pass_id = self.open[0]
        kind = self.kind_by_key[key]
        queue = self.remaining[pass_id][kind]
        assert kind not in self.leased
        head = queue[0] if queue else None
        assert key == head, f"pass {pass_id} requested {key}, slot holds {head}"
        self.leased[kind] = key
        return {
            name: tensor.to(torch.float32 if name == "learnable_sink_param" else torch.bfloat16)
            for name, tensor in self.parameter_server._module_weights[key].items()
        }

    def free_weights_buffer_async(self, key):
        kind = self.kind_by_key[key]
        assert self.leased.pop(kind) == key
        self.remaining[self.open[0]][kind].popleft()

    def end_weight_pass(self, pass_id):
        assert not self.leased and not any(self.remaining[pass_id].values())
        report = super().end_weight_pass(pass_id)
        del self.remaining[pass_id]
        return dict(
            report, copied={kind: len(names) for kind, names in self.task.items()},
            skipped={}, carried=0,
        )


@torch.no_grad()
def test_assembled_weight_passes_span_two_micro_batches_and_prefill_reentry(
    make_manager, monkeypatch,
):
    manager, _, _, outstanding = make_manager(
        enable_ep_with_offloading=True, ep_offloading_ratio=0.5,
    )
    monkeypatch.setattr(manager, "_cuda_device", lambda operation: torch.device("cpu"))
    server = manager.parameter_server
    for tensor in server.state_dict.values():
        tensor.mul_(0.001)
    engine = _OneSlotWeightEngine(server)
    manager.core_engine = engine
    passes = WeightPasses(engine, rank=0)

    host, host_aux = _HostView(), _HostView()
    monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "host_paged_kv_worker_view", host)
    monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "host_paged_kv_worker_view_aux", host_aux)
    monkeypatch.setattr(AttnWrapperBase, "pending_prefill_offload_tensors", [])
    monkeypatch.setattr(AttnWrapperBase, "pending_prefill_offload_tasks", [])
    monkeypatch.setattr(AttnWrapperBase, "pending_prefill_offload_layer_idx", None)
    prefill_key = PhaseKey("prefill", "streamed")

    def prefill_wave(prompts, expected_open):
        monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "phase", "prefill")
        model, task = manager.phase_enter(prefill_key, PhaseEnterContext())
        engine.set_weight_copy_queue(task)
        with passes.scope("prefill"):
            for i, (seq_id, tokens) in enumerate(prompts):
                passes.begin(carry=i + 1 < len(prompts))
                assert tuple(engine.open) == expected_open[i]
                ids = torch.tensor([tokens])
                mask = torch.ones_like(ids)
                monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "cur_batch", [seq_id])
                monkeypatch.setattr(AttnWrapperBase.current_phase_state(), "attention_mask", mask)
                assert model(ids, attention_mask=mask).logits.isfinite().all()
                passes.end()
        assert passes.totals["passes"] == len(prompts)
        assert not engine.open and not engine.remaining
        AttnWrapperBase.retire_pending_prefill_offloads()
        manager.phase_exit(prefill_key, ExitMode.RETIRE)
        assert not outstanding
        return model

    first = prefill_wave([(11, [1, 2]), (12, [3, 4])], [(1, 2), (2,)])

    decode_key = PhaseKey("decode", "streamed")
    decode, task = manager.phase_enter(decode_key, PhaseEnterContext(max_num_seq=2))
    engine.set_weight_copy_queue(task)
    assert task["routed_expert"] and not task["attn"] and not task["shared_expert"]
    cfg = decode.config
    allocation = {11: [0, 1], 12: [2, 3]}
    primary = _Pages(range(3), cfg.compressed_kv_dim, allocation, dtype=torch.bfloat16)
    auxiliary = _Pages((0, 2), cfg.index_head_dim, allocation, dtype=torch.bfloat16)
    host.stage(primary)
    host_aux.stage(auxiliary)
    with monkeypatch.context() as patch:
        patch.setattr(AttnWrapperBase.current_phase_state(), "phase", "decode")
        patch.setattr(AttnWrapperBase.current_phase_state(), "gpu_paged_kv_manager", primary)
        patch.setattr(AttnWrapperBase.current_phase_state(), "gpu_paged_kv_manager_aux", auxiliary)
        _bind_step(patch, [11, 12], [3, 3])
        with passes.scope("decode"):
            passes.begin()
            assert engine.open == [1]
            assert decode(torch.tensor([[5], [6]])).logits.isfinite().all()
            passes.end()
    manager.phase_exit(decode_key, ExitMode.RETIRE)
    assert not outstanding

    second = prefill_wave([(13, [7, 8])], [(1,)])
    assert second is not first
    assert engine.calls == [
        ("begin", 1), ("begin", 2), ("end", 1), ("end", 2),
        ("begin", 1), ("end", 1),  # Decode has its own installed schedule.
        ("begin", 1), ("end", 1),  # Re-entry starts at the head of the prefill schedule.
    ]


def test_phase_entry_refuses_unplanned_prefill_mode(make_manager):
    manager, acquired, _, _ = make_manager()
    with pytest.raises(ValueError, match="phase_enter: prefill_moe_mode 'resident_ep'"):
        manager.phase_enter(PhaseKey("prefill", "resident_ep"), PhaseEnterContext())
    assert not acquired and not manager.holds_instance("prefill")


def test_shared_skeleton_is_bound_in_both_phases(make_manager, monkeypatch):
    manager, _, _, outstanding = make_manager()
    materializations = []

    def cpu_device(operation):
        materializations.append(operation)
        return torch.device("cpu")

    monkeypatch.setattr(manager, "_cuda_device", cpu_device)
    manager.share_skeleton_on_device()
    manager.share_skeleton_on_device()
    ctx = PhaseEnterContext(comm=object(), max_num_seq=1)
    pointers = []
    for phase in ("prefill", "decode"):
        key = PhaseKey(phase, "streamed")
        model, _ = manager.phase_enter(key, ctx)
        pointers.append(model.model.embed_tokens.weight.data_ptr())
        assert pointers[-1] == manager._device_skeleton["model.embed_tokens.weight"].data_ptr()
        manager.phase_exit(key, ExitMode.RETIRE)
        assert not outstanding
    assert materializations == ["share_skeleton_on_device", "phase_enter", "phase_enter"]
    assert pointers[0] == pointers[1]
    assert all(tensor.device.type == "cpu" for tensor in manager.parameter_server.skeleton_state_dict.values())


def test_manager_refuses_missing_initializer_parameter_server(checkpoint):
    initializer = get_initializer("tencent/Hy4")(_args(checkpoint))
    initializer.loaded_model_config = replace(initializer.loaded_model_config)
    with pytest.raises(ValueError, match=r"__init__: loaded_model_config\.parameter_server"):
        _build_manager(initializer)


@pytest.mark.parametrize("share", [False, True])
def test_vision_weights_only_materialize_in_prefill(make_manager, monkeypatch, share):
    from batchgen.models.hy.hy_v4.vision import HyV4VisionConfig, HyV4VisionEncoder

    manager, _, _, _ = make_manager()
    monkeypatch.setattr(manager, "_cuda_device", lambda operation: torch.device("cpu"))
    config = manager.loaded_model_config
    vision = SimpleNamespace(**vars(HyV4VisionConfig()))
    vision.hidden_size, vision.intermediate_size = 16, 32
    vision.max_image_size, vision.out_hidden_size = 32, config.hidden_size
    config.vision_config = vision
    state = HyV4VisionEncoder(vision).state_dict()
    manager.parameter_server.skeleton_state_dict.update({"vit." + k: v for k, v in state.items()})
    if share:
        manager.share_skeleton_on_device()
        assert not any(k.startswith("vit.") for k in manager._device_skeleton)
    ctx = PhaseEnterContext(comm=object(), max_num_seq=1)
    for phase in ("prefill", "decode"):
        key = PhaseKey(phase, "streamed")
        model, _ = manager.phase_enter(key, ctx)
        if phase == "prefill":
            torch.testing.assert_close(model.vit.state_dict(), state)
        else:
            assert not hasattr(model, "vit")
        manager.phase_exit(key, ExitMode.RETIRE)
