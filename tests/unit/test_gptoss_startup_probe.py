"""CUDA-free contracts for the GPT-OSS startup decode probe."""

import pytest
import torch

from batchgen.models.openai.gpt_oss_120b.Parallel_Strategy_Manager import (
    GptOssParallelStrategyManager,
    StartupDecodeProbeError,
    StartupDecodeProbePlan,
    plan_startup_decode_probe,
    uniform_expert_assignment,
)


def test_probe_shape_plan_uses_requested_width_and_one_past_token():
    plan = plan_startup_decode_probe(8, 16)
    assert plan == StartupDecodeProbePlan(batch_size=8, past_tokens=1)


def test_probe_shape_plan_refuses_width_above_configured_cap():
    with pytest.raises(StartupDecodeProbeError, match="exceeds configured decode cap"):
        plan_startup_decode_probe(17, 16)


def test_probe_shape_plan_refuses_non_integer_width_without_truncation():
    with pytest.raises(StartupDecodeProbeError, match="requires integer"):
        plan_startup_decode_probe(8.5, 16)


def test_uniform_expert_assignment_balances_topk_rows():
    assignment = uniform_expert_assignment(32, 8, 2)
    counts = torch.bincount(assignment.reshape(-1), minlength=8)
    assert assignment.shape == (32, 2)
    assert int(counts.max()) - int(counts.min()) <= 1
    assert torch.all((assignment >= 0) & (assignment < 8))


def test_uniform_expert_assignment_refuses_fractional_dimensions():
    with pytest.raises(StartupDecodeProbeError, match="requires integer dimensions"):
        uniform_expert_assignment(8.5, 8, 2)


def test_probe_refuses_without_cuda(monkeypatch):
    manager = object.__new__(GptOssParallelStrategyManager)
    manager.padding_bsz = 8
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(StartupDecodeProbeError, match="requires CUDA"):
        manager.startup_decode_probe_step(8)


def _build_probe_manager(monkeypatch, k, world_size=8):
    import importlib
    from types import SimpleNamespace as NS
    from torch import nn
    from batchgen.models.wrappers.attention import AttnWrapperBase
    from tests.models.test_gpt_oss_graph_verify_contract import moe
    module = importlib.import_module('batchgen.models.openai.gpt_oss_120b.Parallel_Strategy_Manager')
    state = NS(phase='decode', gpu_paged_kv_manager=None, cache_seqlens=None,
               cache_seqlens_cpu=None, flashinfer_plans=None, max_seqlen=128,
               cur_batch=None, position_ids=None, attention_mask=None,
               kv_append_callback=None, kv_append_callback_aux=None)
    saved = vars(state).copy()
    monkeypatch.setattr(AttnWrapperBase, 'current_phase_state', classmethod(lambda cls: state))
    def bind(cls, **values):
        vars(state).update(values)
    for name in ('bind_decode_entry', 'bind_step', 'bind_kv_append'):
        monkeypatch.setattr(module.phase_state, name, bind)
    monkeypatch.setattr(module.phase_state, 'restore_saved_state', lambda cls, values: vars(state).update(values))
    writes = []
    kernels = importlib.import_module('batchgen.kv_cache.gpu_kv_kernels')
    monkeypatch.setattr(kernels, 'run_paged_kv_token_update_fused', lambda **kw: writes.append(kw))
    class CPUTorch:
        cuda = NS(is_available=lambda: True)
        @staticmethod
        def device(*args):
            return torch.device('cpu')
        def __getattr__(self, name):
            return getattr(torch, name)
    monkeypatch.setattr(module, 'torch', CPUTorch())
    import batchgen.ops.sampling as sampling
    monkeypatch.setattr(sampling, 'sample_tokens', lambda logits, **kw: logits.argmax(-1))
    layer = nn.Module()
    layer.mlp = moe(world=world_size)
    layer.mlp.init_num_tokens(2 * (k + 1))
    layer.mlp.set_num_tokens_per_rank(1)
    layer.self_attn = NS(num_kv_heads=1, head_dim=4, sinks=None)
    layer.cuda_graph_manager = object()
    layer._full_attn_segment_name, layer._moe_segment_name = 'attn', 'moe'
    graph = layer.cuda_graph_manager
    calls = []
    class Probe(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([layer])
        def forward(self, *, input_ids, position_ids, verify, **kwargs):
            assert torch.is_inference_mode_enabled()
            calls.append(input_ids.shape)
            assert input_ids.shape == (2, k + 1)
            assert verify == (k > 0)
            assert state.cache_seqlens_cpu == (k + 2,) * 2
            assert layer.mlp.num_tokens_per_rank == 2 * (k + 1)
            logits = layer.mlp.router(layer.mlp.all_tokens_buffer)
            assert logits.shape == (2 * (k + 1) * world_size, layer.mlp.total_experts)
            assert logits.dtype == layer.mlp.all_tokens_buffer.dtype
            assert torch.all((logits > 0).sum(-1) == layer.mlp.num_experts_per_tok)
            manager = state.gpu_paged_kv_manager
            table = manager.export_cpu_page_table(state.cur_batch)
            active_table = manager.get_active_page_table(state.cur_batch)
            assert manager.config.page_size_tokens == 4
            assert table.shape == (2, (k + 5) // 4)
            assert torch.equal(active_table, table)
            assert active_table.dtype == torch.int32
            values = torch.zeros(2, k + 1, 1, 4, dtype=torch.bfloat16)
            manager.update_layer_decode_tokens(values, values, 0,
                manager.page_table_slot_index_tensor,
                token_indices=position_ids.flatten(),
                valid_token_widths=torch.full((2,), k + 1, dtype=torch.int32))
            return NS(logits=torch.zeros(2, k + 1, 3))
    manager = GptOssParallelStrategyManager(None, NS(Device_Paged_KV_Config=NS(page_size=4)),
        NS(num_hidden_layers=1), None, None, 0, 0, world_size, max_draft_k=k)
    manager.model, manager.padding_bsz, manager.comm = Probe(), 2, object()
    return manager, calls, writes, layer, graph, state, saved


@pytest.mark.parametrize('k', [0, 3, 9])
def test_startup_probe_exercises_verify_width_and_restores_state(monkeypatch, k):
    manager, calls, writes, layer, graph, state, saved = _build_probe_manager(monkeypatch, k)
    manager.startup_decode_probe_step(2)
    assert calls == [(2, k + 1)]
    assert writes[0]['k_tokens'].shape == (2 * (k + 1), 4)
    assert layer.mlp.num_tokens_per_rank == 1
    assert layer.cuda_graph_manager is graph
    assert vars(state) == saved


@pytest.mark.parametrize('k', [0, 3])
def test_startup_probe_blackwell_prepare_gqa_uses_active_page_table(monkeypatch, k):
    """Blackwell model-entry prepare_gqa must work against _SyntheticPagedKV."""
    from types import SimpleNamespace as NS
    from batchgen.models import attention_plans as ap
    from batchgen.ops.attention import flashinfer_plan as fi

    manager, _, _, layer, _, state, saved = _build_probe_manager(monkeypatch, k)
    layer.self_attn = NS(
        num_heads=4, num_kv_heads=1, head_dim=4, scale=0.5, sliding_window=None, sinks=None,
        current_phase_state=lambda: state,
        bind_step_state=lambda **kw: vars(state).update(kw),
    )
    prepared, refreshed = [], []

    class FakePlan:
        def __init__(self, sig):
            self.sig = sig
        def matches_paged(self, sig, *, fixed_schedule=False):
            return fixed_schedule and sig == self.sig
        def refresh_paged(self, live_table, live_lengths):
            refreshed.append((tuple(live_table.shape), tuple(live_lengths.tolist())))

    monkeypatch.setattr(fi, "is_blackwell", lambda: True)
    monkeypatch.setattr(fi, "paged_signature", lambda **kw: (kw["num_queries"], kw["max_pages"], kw["sliding_window"]))
    def fake_prepare_paged(qo, table_cpu, lengths, *, sliding_window, fixed_schedule, **kw):
        sig = (len(qo) - 1, table_cpu.shape[1], sliding_window)
        prepared.append((tuple(table_cpu.shape), tuple(lengths.tolist()), fixed_schedule))
        return FakePlan(sig)
    monkeypatch.setattr(fi, "prepare_paged", fake_prepare_paged)

    orig_forward = manager.model.forward
    def forward_with_plan(*, input_ids, position_ids, verify, **kwargs):
        ap.prepare_gqa(
            manager.model.model,
            device=input_ids.device,
            dtype=torch.bfloat16,
            batch=input_ids.shape[0],
            query_length=input_ids.shape[1],
        )
        return orig_forward(input_ids=input_ids, position_ids=position_ids, verify=verify, **kwargs)
    manager.model.forward = forward_with_plan

    with manager.prepare_startup_decode_probe(2) as run_step:
        run_step()
        run_step()
    assert len(prepared) == 1 and prepared[0][2] is True
    assert len(refreshed) == 2
    assert vars(state) == saved


def test_prepare_oom_releases_partial_kv_before_consensus_and_capture(monkeypatch, caplog):
    import gc
    import importlib
    import weakref
    from types import SimpleNamespace

    from batchgen.eventlog import process
    from batchgen.worker import startup_transient as st
    from tests.unit.test_startup_transient import FakeCuda, _worker_probe, _worker

    module = importlib.import_module(GptOssParallelStrategyManager.__module__)
    manager, *_ = _build_probe_manager(monkeypatch, k=3, world_size=2)
    refs = []
    exceptions = []
    order = []
    gloo = object()

    def fail_v_cache(k_cache):
        refs.append(weakref.ref(k_cache))
        try:
            raise MemoryError()
        except MemoryError as cause:
            failure = RuntimeError("CUDA out of memory")
            exceptions.append(failure)
            raise failure from cause

    monkeypatch.setattr(module.torch, "zeros_like", fail_v_cache)

    def assert_released():
        gc.collect()
        assert len(refs) == 1 and refs[0]() is None
        assert exceptions[0].__traceback__ is None
        assert exceptions[0].__cause__.__traceback__ is None

    def gather(out, payload, *, group):
        assert group is gloo and not caplog.messages
        if isinstance(payload, list):
            order.append("gather")
        else:
            assert payload == "probe prepare failed (RuntimeError)"
            assert_released()
            order.append("consensus")
        out[:] = [payload, payload]

    def capture():
        assert_released()
        order.append("capture")

    dist = SimpleNamespace(is_initialized=lambda: True, group=SimpleNamespace(WORLD=gloo),
                           get_backend=lambda group: "gloo", all_gather_object=gather)
    monkeypatch.setattr(st, "dist", dist)
    probe = _worker_probe(cuda_available=True, cuda=FakeCuda(), dist=dist)
    worker = _worker(world_size=2, _decode_padding_bsz=2, parallel_manager=manager)
    probe(worker, seam="startup", capture=capture)
    assert process.wait_deferred_startup_log_flushes()
    assert order == ["consensus", "capture", "gather"]
    record, = [record for record in caplog.records if "local_trace=" in record.getMessage()]
    summary = record.getMessage()
    assert ":__init__ -> " in summary and ":fail_v_cache)" in summary
    assert "CUDA out of memory" not in summary and record.exc_info is None


def test_single_rank_eager_failure_releases_tensor_and_preserves_outer_logs(caplog):
    import gc
    import weakref
    from types import SimpleNamespace

    from batchgen.eventlog import process
    from batchgen.worker import startup_transient as st
    from tests.unit.test_startup_transient import FakeCuda, _worker_probe, _worker

    refs = []
    exceptions = []

    def fail_forward(padding_bsz):
        tensor = torch.empty(padding_bsz)
        refs.append(weakref.ref(tensor))
        process.emit_or_defer_startup_log(lambda: st.logger.error("failed probe tensor %s", tensor))
        try:
            raise MemoryError()
        except MemoryError as cause:
            failure = RuntimeError("CUDA out of memory")
            exceptions.append(failure)
            raise failure from cause

    def capture():
        gc.collect()
        assert len(refs) == 1 and refs[0]() is None
        assert exceptions[0].__traceback__ is None
        assert exceptions[0].__cause__.__traceback__ is None
        assert not caplog.records

    worker = _worker(world_size=1, parallel_manager=SimpleNamespace(startup_decode_probe_step=fail_forward))
    probe = _worker_probe(cuda_available=True, cuda=FakeCuda())
    with process.defer_startup_logs():
        process.emit_or_defer_startup_log(lambda: st.logger.warning("outer deployment log"))
        probe(worker, seam="startup", capture=capture)
    assert process.flush_deferred_startup_logs()
    eager, captured = worker._startup_probe.deployment
    assert eager["unavailable"] == "probe step failed (RuntimeError)"
    assert captured["unavailable"] is None
    assert caplog.messages[0] == "outer deployment log"
    assert all("failed probe tensor" not in message for message in caplog.messages)
    record, = [record for record in caplog.records if "eager probe step failed" in record.getMessage()]
    assert "RuntimeError:" in record.getMessage() and ":fail_forward)" in record.getMessage()
    assert "CUDA out of memory" not in record.getMessage() and record.exc_info is None
