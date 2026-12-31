"""Published HY4 weights through phase binding, startup, draft and verification.

Released dimensions use FakeTensor CPU dispatch, not multi-GB payloads. The
numerical case reduces compute dimensions but retains all 82 draft parameters,
five draft layers, 78 target layers and the six-token proposal. Native target
attention/MoE and distributed collectives have explicit CPU doubles; this is a
loading/lifecycle regression, not released-weight or accelerator parity.
"""

from contextlib import nullcontext
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from tests.triton_cpu_stub import install_triton_cpu_stub
install_triton_cpu_stub()

from batchgen.models.hy.hy_v4.config import HyV4Config
from batchgen.models.hy.hy_v4.hy_v4_initializer import _HyV4HostPlanner
from batchgen.models.hy.hy_v4.hy_v4_native import PublishedWeights
from batchgen.models.hy.hy_v4.hy_v4_parameter_server import _build_skeleton, _partition_weights
from batchgen.models.hy.hy_v4.Parallel_Strategy_Manager import HyV4ParallelStrategyManager
from batchgen.models.hy.hy_v4 import serving_attn
from batchgen.contracts.phase_lifecycle import PhaseEnterContext, PhaseKey
from batchgen.speculative.algorithms.mtp import DflyTargetKV
from batchgen.speculative.composition import TargetVerifyAdapter
from batchgen.speculative.serving import ServingSpecRuntime, native_config, resolve_serving_spec_settings
from batchgen.worker.spec_tap_store import SpecHiddenTapStore
from tests.speculative.test_checkpoint_module_initialization import install_server_initializer
from tests.speculative.test_stage5_algorithms import make_state, make_view, prime

FIXTURES = Path(__file__).resolve().parents[1] / "unit/models/hy_v4"
SHAPES = json.loads((FIXTURES / "dfly_tensor_shapes.json").read_text())


def _published(cfg, shapes, sink_dtype):
    skeleton = _build_skeleton(cfg)
    state = {}
    for name, parameter in skeleton.named_parameters():
        fp32 = ("hc_" in name or name.endswith("learnable_sink_param")
                or name.endswith("e_score_correction_bias"))
        state[name] = torch.full(parameter.shape, 0.01,
                                 dtype=torch.float32 if fp32 else torch.bfloat16)
    for name, shape in shapes.items():
        dtype = sink_dtype if name.endswith("learnable_sink_param") else torch.bfloat16
        state[name] = torch.full(shape, 0.01, dtype=dtype)
    resident, modules = _partition_weights(skeleton, state)
    storage = NS(get_tensor=modules.__getitem__)
    return PublishedWeights(storage, resident, load_dfly=True)


def _phase_model(cfg, published, monkeypatch, tp_size):
    # Use the actual planner and manager; only the device/collective boundary
    # is substituted. The 8-rank case also exercises target TP sharding.
    world_size = 8 if tp_size == 8 else 1
    cfg.parameter_server = published
    engine = _HyV4HostPlanner(NS(world_size=world_size, decode_attention_tp=tp_size),
                              cfg, published).config
    manager = HyV4ParallelStrategyManager(
        cfg, engine, None, None, published.skeleton_state_dict, 0, 0, world_size,
        load_dfly=True,
    )
    monkeypatch.setattr(manager, "_cuda_device", lambda operation: torch.device("cpu"))
    monkeypatch.setattr(manager, "_ensure_attn_tp_group", lambda size: object())
    model, _ = manager.phase_enter(PhaseKey("decode", "streamed"),
                                 PhaseEnterContext(max_num_seq=1, comm=NS()))
    return model


def _check_anchor_binding(runtime, monkeypatch):
    from tests.worker.test_stage3_per_step_decode_loop import sequence

    store = runtime.store
    assert not store.retain_hidden_history and not store.retain_selection_history
    seq = sequence()
    taps = torch.randn(7, runtime.algorithm.cfg.hidden_size, dtype=torch.bfloat16)
    store.capture(seq.uuid, {77: taps}, torch.arange(7), 7)
    restore = Mock(side_effect=AssertionError("anchor-only binding restored history"))
    prefill = Mock(wraps=runtime.algorithm.on_prefill)
    control = Mock()
    contexts = NS(bind_rows=Mock(), committed_topk={}, metadata=Mock())
    with monkeypatch.context() as patch:
        patch.setattr(store, "restore", restore)
        patch.setattr(runtime.algorithm, "on_prefill", prefill)
        patch.setattr(runtime, "control", control)
        patch.setattr(runtime, "contexts", contexts)
        patch.setattr(runtime, "offload", NS(positions={}, retire=Mock()), raising=False)
        for epoch in (1, 2):
            runtime.bind_rows([seq], batch_key=(0,), row_epochs=(epoch,), model_context_length=128)
            contexts.bind_rows.assert_called_once_with(
                [store.entries[seq.uuid]], [7], runtime.device, retain_selection_history=False)
            control.bind_rows.assert_called_once_with(1, deadline_check=None, shutdown_probe=None)
            contexts.bind_rows.reset_mock()
            control.bind_rows.reset_mock()
        torch.testing.assert_close(runtime.algorithm._rows[0][1][77], taps[-1])
        runtime.bind_rows([], batch_key=(), row_epochs=(), model_context_length=128)
        control.bind_rows.assert_called_once_with(0, deadline_check=None, shutdown_probe=None)
        control.history_width.assert_not_called()
        restore.assert_not_called()
        prefill.assert_called_once()
        view = prefill.call_args.args[0]
        assert view.anchor_only_taps and view.history_width == 7 and view.prefill_rows == 1
        assert not hasattr(view, "host_hidden_taps")


def _round(runtime, monkeypatch, *, fake):
    cfg, model = runtime.algorithm.cfg, runtime.model
    state = make_state(cfg, b=1, ctx=3, dtype=torch.bfloat16)
    view = make_view(state, 6)
    selected, verified = [], []

    def target_kv(view, *, kv_layer, index_layer, query_positions):
        selected.append((kv_layer, index_layer))
        return DflyTargetKV(
            torch.zeros(1, 3, cfg.kv_lora_rank, dtype=torch.bfloat16),
            torch.zeros(1, 3, cfg.qk_rope_head_dim, dtype=torch.bfloat16),
            torch.ones(1, 7, 3, dtype=torch.bool),
        )

    runtime.contexts = NS(target_kv=target_kv)
    # Exercise the actual HY4 verification entry and every target layer body.
    # Native target compute is outside this CPU DFly loading regression.
    def attention(module, hidden, cos, sin, **kwargs):
        verified.append(hidden.shape)
        assert kwargs["causal_lengths"].shape == (7,)
        return hidden * 0.01

    monkeypatch.setattr(serving_attn, "verify_sparse_mla", attention)
    for layer in model.model.layers:
        layer.mlp = torch.nn.Identity()
    contexts = [NS(validate=lambda *a, **kw: None) for _ in model.model.layers]
    adapter = TargetVerifyAdapter(
        verify=runtime.verify, capture_layer_indices=(77,),
        metadata=lambda view, inputs: dict(prefix_lengths=view.state.cache_seqlens,
                                          attention_contexts=contexts),
    )
    prime(runtime.algorithm, state)
    proposal = runtime.algorithm.propose(view, state.hidden_taps, state.last_tokens)
    result = adapter(view, proposal)
    accepted = runtime.algorithm.accept(proposal, result, view)
    runtime.algorithm.on_commit(view, accepted, result)
    assert proposal.tokens.shape == (1, 6)
    assert result.logits.shape == (1, 7, cfg.vocab_size)
    assert result.logits.dtype == torch.float32
    assert result.hidden_taps[77].shape == (1, 7, cfg.hidden_size)
    assert selected == list(zip(cfg.dfly_target_kv_layers, cfg.dfly_target_index_layer))
    assert verified == [torch.Size((7, cfg.hidden_size))] * 78
    assert runtime.algorithm.stats()["confidence"].shape == (1, 6)
    assert not runtime.algorithm._pending
    if not fake:
        assert torch.isfinite(result.logits).all()
        assert torch.isfinite(runtime.algorithm.stats()["confidence"]).all()
        assert 1 <= accepted.counts.item() <= 7
        # A second round proves commit saved a usable final accepted tap.
        next_view = make_view(state, 6, step=1)
        assert runtime.algorithm.propose(next_view, {}, state.last_tokens).tokens.shape == (1, 6)


@pytest.mark.parametrize("released,tp_size,sink_dtype", [
    (True, 1, torch.bfloat16), (True, 8, torch.float32), (False, 1, torch.float32),
])
def test_published_dfly_startup_draft_and_verify(monkeypatch, released, tp_size, sink_dtype):
    def forbidden(*args, **kwargs):
        pytest.fail("CUDA execution is forbidden in this CPU startup regression")

    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    monkeypatch.setattr(torch.cuda, "init", forbidden)
    monkeypatch.setattr(torch.cuda, "synchronize", forbidden)
    cfg = HyV4Config.from_hf(json.loads((FIXTURES / "hf_config_tencent_hy4.json").read_text()))
    if not released:
        cfg = replace(cfg, hidden_size=16, intermediate_size=48, moe_intermediate_size=8,
                      num_attention_heads=2, num_key_value_heads=2, q_lora_rank=8,
                      kv_lora_rank=8, qk_nope_head_dim=4, qk_rope_head_dim=4,
                      qk_head_dim=8, compressed_kv_dim=12, v_head_dim=4,
                      n_routed_experts=2, num_local_experts=2, num_experts_per_tok=1,
                      index_n_heads=2, index_head_dim=8, index_topk=8, vocab_size=23)
        cfg.dfly_config = {**cfg.dfly_config, "dfly_mask_token_id": 9, "dfly_target_index_topk": 8}
    settings = resolve_serving_spec_settings(model_name="tencent/Hy4", algorithm="dfly",
                                            draft_path=None, num_tokens=6, target_config=cfg)
    install_server_initializer(monkeypatch)
    assert torch.nn.Linear(3, 4).weight.shape == (1,)
    # Real dimensions are never allocated. Numerical tensors use reduced widths.
    with FakeTensorMode() if released else nullcontext() as mode:
        if released:
            shapes = SHAPES
        else:
            from batchgen.models.hy.hy_v4.hy_v4_parameter_server import _dfly_parameters
            shapes = {n: tuple(p.shape) for n, p in _dfly_parameters(cfg).items()}
        published = _published(cfg, shapes, sink_dtype)
        model = _phase_model(cfg, published, monkeypatch, tp_size)
        bound = model.get_spec_target_interface()["dfly_state_dict"]
        assert len(bound) == 82 and bound.keys() == SHAPES.keys()
        for name, tensor in bound.items():
            assert tuple(tensor.shape) == tuple(shapes[name])
            assert tensor.dtype == published.dfly_state_dict[name].dtype
            assert tensor.device.type == "cpu"
        # TP doubles return the full-vocabulary shape at the borrowed target seam.
        if tp_size > 1:
            def gather(output, local, **kwargs):
                output.copy_(local.repeat((tp_size,) + (1,) * (local.ndim - 1)))
            monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
        if released:
            # PyTorch memoizes fresh meta outputs with weak references, which
            # prevent Module.to() from swapping the draft head parameters.
            # Keep the real swap and conversion, without caching these outputs.
            monkeypatch.setattr(mode.fake_tensor_converter, "set_tensor_memo", lambda t, v: None)
            # Fake storage has no address; allocation accounting only needs
            # distinct storage identities and metadata, not real CPU pointers.
            monkeypatch.setattr(torch.UntypedStorage, "data_ptr", lambda storage: storage._cdata)
        runtime = ServingSpecRuntime(
            settings=settings, model=model, store=SpecHiddenTapStore(capture_spec=settings.capture_spec),
            device="cpu", max_cache_tokens=128,
            contexts_factory=None, max_rows=1, native_resources_factory=lambda **kw: (None, 0),
        )
        expected_cfg = native_config(settings, cfg)
        assert runtime.algorithm.cfg == expected_cfg
        assert expected_cfg.intermediate_size == cfg.intermediate_size
        assert expected_cfg.intermediate_size != cfg.moe_intermediate_size
        assert expected_cfg.dfly_enable_ihc is False and expected_cfg.dfly_block_size == 7
        assert expected_cfg.dfly_mlp_type == "dense"
        parameters = dict(runtime.algorithm.head.named_parameters())
        assert len(parameters) == 82
        assert runtime.algorithm.head.state_dict().keys() == parameters.keys()
        # Query metadata is allocated at load, excluded from checkpoint keys,
        # and included in the runtime's measured resident allocation.
        buffers = dict(runtime.algorithm.head.named_buffers())
        assert buffers["query_offsets"].shape == (7,)
        assert len(buffers) == 6
        for name, value in buffers.items():
            if name != "query_offsets":
                assert value.shape == (7, 7) and value.dtype == torch.bool
        for name, parameter in parameters.items():
            source = bound["model.dfly_layers." + name.removeprefix("layers.")]
            assert parameter.shape == source.shape and parameter.dtype == source.dtype
            assert parameter.device == source.device
            if not released:
                torch.testing.assert_close(parameter, source, rtol=0, atol=0)
        if not released:
            _check_anchor_binding(runtime, monkeypatch)
        _round(runtime, monkeypatch, fake=released)
    assert torch.nn.Linear(3, 4).weight.shape == (1,)


def test_unsupported_dfly_mlp_type_fails_at_configuration():
    cfg = HyV4Config.from_hf(json.loads((FIXTURES / "hf_config_tencent_hy4.json").read_text()))
    cfg.dfly_config["dfly_mlp_type"] = "moe"
    settings = resolve_serving_spec_settings(model_name="tencent/Hy4", algorithm="dfly",
                                            draft_path=None, num_tokens=6)
    with pytest.raises(ValueError, match="unsupported DFly MLP type: 'moe'"):
        native_config(settings, cfg)


def test_non_flash_dfly_rejects_fp8_ds_mla():
    cfg = HyV4Config.from_hf(json.loads((FIXTURES / "hf_config_tencent_hy4.json").read_text()))
    with pytest.raises(ValueError, match="kv_dtype"):
        resolve_serving_spec_settings(
            model_name="tencent/Hy4", algorithm="dfly", draft_path=None, num_tokens=6,
            target_config=cfg, kv_dtype="fp8_ds_mla",
        )
    with pytest.raises(ValueError, match="kv_dtype"):
        resolve_serving_spec_settings(
            model_name="hy4-a49b", algorithm="dfly", draft_path=None, num_tokens=6,
            kv_dtype="fp8_ds_mla",
        )


def test_flash_dfly_fp8_ds_mla_startup_verify_capture_and_offload(tmp_path):
    from batchgen.contracts.kv_profile import FP8_DS_MLA_BYTES_PER_TOKEN
    from batchgen.models.hy.hy_v4_flash.hy_v4_flash_initializer import HyV4FlashInitializer
    from batchgen.models.hy.hy_v4_flash.serving_attn import _pack_fp8_ds_mla
    from batchgen.models.spec_verify_contexts import BoundedVerifyWriter, ServingVerifyContexts
    from batchgen.speculative.composition import AcceptedKVOffload
    from tests.kv_cache.test_multi_token_decode_kv_write import HOST

    flash_fixture = FIXTURES.parent / "hy_v4_flash" / "hf_config_tencent_hy4_flash.json"
    (tmp_path / "config.json").write_text(flash_fixture.read_text())
    init_args = NS(
        cache_dir=str(tmp_path),
        world_size=1,
        nnodes=1,
        gpu_arch="hopper",
        kv_dtype="fp8_ds_mla",
        load_dfly=True,
        prefill_moe_mode="streamed",
        gpu_memory_frac=0.9,
    )
    initializer = HyV4FlashInitializer(init_args)
    assert initializer.load_dfly is True
    assert initializer.engine_config.Basic_Config.kv_dtype == "fp8_ds_mla"
    assert initializer.engine_config.Basic_Config.kv_dtype_torch == torch.uint8
    assert initializer.engine_config.Device_Paged_KV_Config.k_head_dim == FP8_DS_MLA_BYTES_PER_TOKEN
    assert initializer.engine_config.Host_Paged_KV_Config.kv_dtype == "uint8"

    cfg = initializer.loaded_model_config
    settings = resolve_serving_spec_settings(
        model_name="tencent/Hy4-flash-FP8", algorithm="dfly", draft_path=None, num_tokens=5,
        target_config=cfg, kv_dtype="fp8_ds_mla",
    )
    assert settings.capture_layer_indices == (41,)

    # Verify target_kv unpack + verify KV capture + variable-count host append validation.
    layers = tuple(cfg.dfly_config["dfly_target_kv_layers"])
    raw = torch.randn(128, 576, generator=torch.Generator().manual_seed(7), dtype=torch.bfloat16)
    packed = _pack_fp8_ds_mla(raw).reshape(2, 64, 1, FP8_DS_MLA_BYTES_PER_TOKEN)
    table = torch.tensor([[0, 1]], dtype=torch.int32)
    primary = NS(
        config=NS(kv_dtype=torch.uint8, page_size_tokens=64, k_head_dim=FP8_DS_MLA_BYTES_PER_TOKEN),
        page_table_slot_index_tensor=torch.tensor([0], dtype=torch.int32),
        get_layer_kv_with_page_table=lambda layer: (packed, None, table),
    )
    appended = []

    def append(**kwargs):
        HOST.async_append_decode_kv_to_host_variable_count_batched_kernel(
            NS(async_append_decode_kv_to_host_variable_count_batched_kernel=lambda **kw: appended.append(kw)),
            entries=kwargs["primary_entries"],
            sequence_ids=list(kwargs["sequence_ids"]),
            raw_start_positions=list(kwargs["raw_start_positions"]),
            token_counts=list(kwargs["token_counts"]),
        )
        return {}

    offload = AcceptedKVOffload(positions={10: 65}, append=append, record_events=lambda **kw: None)
    model = NS(config=cfg, model=NS(hc_head=lambda h: h[:, 0]), bind_speculative_rows=Mock())
    contexts = ServingVerifyContexts(
        model=model, model_name="tencent/Hy4-flash-FP8", primary=primary,
        auxiliary=None, capture=offload.capture, max_seqlen=128,
    )
    sel = torch.full((1, 2048), -1, dtype=torch.int32)
    sel[0, :3] = torch.tensor([0, 1, 64])
    contexts.bind_rows([NS(selections=dict.fromkeys(layers, sel))], [65], "cpu", retain_selection_history=False)
    plan = NS(step_id=1, batch_key=(10,), row_epochs=(0,), draft_k=5)
    view = NS(plan=plan, state=NS(cache_seqlens=torch.tensor([65], dtype=torch.int32)),
              write_widths=torch.tensor([6], dtype=torch.int32), draft_k=5)
    pos = torch.arange(65, 71)[None]
    kv = contexts.target_kv(view, kv_layer=25, index_layer=25, query_positions=pos)
    assert kv.latent.dtype == torch.bfloat16 and kv.rope.dtype == torch.bfloat16
    assert kv.mask.sum(-1).eq(3).all()

    offload.begin(view)
    writer = BoundedVerifyWriter(view, primary, None, offload.capture)
    captured_window = packed.view(-1, 1, FP8_DS_MLA_BYTES_PER_TOKEN)[torch.arange(65, 71)[None]].contiguous()
    writer.capture_graph(0, captured_window)
    offload.retire(plan, NS(retired_token_counts=(4,)))
    assert len(appended) == 1
    assert offload.positions[10] == 69
