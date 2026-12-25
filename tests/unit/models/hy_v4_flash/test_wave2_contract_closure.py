"""Architecture contracts for HY4 Flash."""

import ast
import inspect
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.contracts.phase_lifecycle import ExitMode, PhaseEnterContext, PhaseKey
from batchgen.models.hy.hy_v4_flash.Parallel_Strategy_Manager import FlashPhase
from batchgen.models.hy.hy_v4_flash.expert_storage import WaveTiming, prepare_host_tensor, stream_buffers
from batchgen.models.hy.hy_v4_flash.worker_runtime import FlashWorkerModel
from batchgen.models.wrappers.attention import AttnWrapperBase

pytest_plugins = ("tests.unit.models.hy_v4_flash.test_serving_components",)


def test_flash_has_no_sibling_imports():
    root = Path(__file__).resolve().parents[4] / "batchgen/models/hy/hy_v4_flash"
    sources = sorted(root.rglob("*.py"))
    assert sources
    violations = []
    for source in sources:
        for node in ast.walk(ast.parse(source.read_text(), filename=str(source))):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [alias.name for alias in node.names]
                if isinstance(node, ast.ImportFrom):
                    names.append(node.module or "")
                if any("hy_v4" in name.split(".") for name in names):
                    violations.append((source.relative_to(root), node.lineno))
    assert not violations


def test_arena_suspend_alias_refill_and_retire(worker_manager):
    pm = worker_manager
    key = PhaseKey("decode", "streamed")
    ctx = PhaseEnterContext(max_num_seq=4)
    phase = pm.phase_enter(key, ctx)[0].phase
    phase.streamed = False
    arena = pm._expert_arena
    assert arena is phase.resident.arena and pm.decode_experts_resident
    dst = phase.resident.views[1]["w"]
    ptr = dst.data_ptr()
    pm.phase_exit(key, ExitMode.SUSPEND)
    assert not arena.is_mapped and not pm.decode_experts_resident
    with pytest.raises(RuntimeError, match="unmapped"):
        FlashPhase.alias(phase, phase.layout)
    phase.resident.host[1]["w"].fill_(7)
    assert pm.phase_enter(key, ctx)[0].phase is phase
    assert pm.decode_experts_resident and dst.data_ptr() == ptr and torch.all(dst == 7)
    phase.resident.suspend()
    assert not pm.decode_experts_resident
    phase.resident.resume()
    pm.phase_exit(key, ExitMode.RETIRE)
    assert not arena.is_mapped and pm._expert_arena is None


def test_stream_scales_and_buffer_deficit(monkeypatch, caplog):
    cpu = torch.device("cpu")
    weight = torch.zeros(8, dtype=torch.float8_e4m3fn)
    scale = torch.tensor([0.5], dtype=torch.bfloat16)
    assert prepare_host_tensor("weight", weight, cpu) is weight
    prepared = prepare_host_tensor("weight_scale_inv", scale, cpu)
    assert prepared.dtype == torch.float32 and prepared.item() == 0.5
    assert ".float(" not in inspect.getsource(FlashPhase.forward)
    template = {"weight": weight, "weight_scale_inv": prepared}
    assert len(stream_buffers(template, cpu)) == 2
    monkeypatch.setattr(torch.cuda, "empty_cache", Mock())
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (20, 64))
    monkeypatch.setattr(torch, "empty_like", Mock(side_effect=[torch.cuda.OutOfMemoryError(), weight, prepared]))
    assert len(stream_buffers(template, torch.device("cuda"))) == 1
    assert "HBM deficit=4 bytes" in caplog.text and caplog.records[-1].levelno == logging.WARNING
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (24, 64))
    monkeypatch.setattr(torch, "empty_like", Mock(side_effect=torch.cuda.OutOfMemoryError()))
    with pytest.raises(torch.cuda.OutOfMemoryError, match="Cannot justify"):
        stream_buffers(template, torch.device("cuda"))


def test_wave_cuda_events(monkeypatch, caplog):
    events = [Mock() for _ in range(4)]
    record = Mock(side_effect=events)
    monkeypatch.setattr(torch.cuda, "Event", record)
    stream, ready = Mock(), Mock()
    wave = WaveTiming(stream)
    wave.wait(ready)
    wave.finish()
    stream.wait_event.assert_called_once_with(ready)
    for event in events:
        event.record.assert_called_once_with(stream)
    events[0].elapsed_time.return_value = 20
    events[1].elapsed_time.return_value = 0.125
    with caplog.at_level(logging.INFO):
        wave.report()
    events[0].elapsed_time.assert_called_once_with(events[3])
    events[1].elapsed_time.assert_called_once_with(events[2])
    assert "weight_wait=0.125 ms compute_wall=20.000 ms" in caplog.text


def test_prefill_prewarm_required_and_sealed(worker_manager, monkeypatch):
    from batchgen.models.hy.hy_v4_flash.wrappers import PagedFlashBatch

    pm = worker_manager
    pm.device = torch.device("cpu")
    pm.engine_config.Basic_Config.enable_cuda_graphs = False
    pm._decode_state = object()
    worker = pm.phase_enter(PhaseKey("prefill", "streamed"), PhaseEnterContext())[0]
    with pytest.raises(RuntimeError, match="prefill"):
        pm.arm_late_compile_guard()
    prefill = Mock(side_effect=RuntimeError("compile failed"))
    monkeypatch.setattr(PagedFlashBatch, "prefill", prefill)
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    with pytest.raises(RuntimeError, match="compile failed"):
        pm.prewarm_prefill(worker)
    assert not pm._prefill_prewarmed
    prefill.side_effect = None
    pm.prewarm_prefill(worker)
    assert [c.kwargs["dense_cu_seqlens"] is None for c in prefill.call_args_list[-2:]] == [False, True]
    pm.arm_late_compile_guard()
    with pytest.raises(RuntimeError, match="after readiness"):
        pm.prewarm_prefill(worker)


def test_worker_replays_selected_graph_with_only_live_outputs(monkeypatch):
    shape = SimpleNamespace(index_topk=2048, compressed_kv_dim=576)
    phase = SimpleNamespace(model=torch.nn.Identity(), config=shape, device=torch.device("cpu"),
                            layout=SimpleNamespace(phase="decode"))
    basic = SimpleNamespace(enable_cuda_graphs=True, kv_dtype="bfloat16")
    owner = SimpleNamespace(engine_config=SimpleNamespace(Basic_Config=basic), world_size=1, graphs=Mock())
    model = FlashWorkerModel(owner, phase)
    model.free_pages = []
    model.widths = (1, 2, 4)
    model.group_table = torch.zeros(4, 10, dtype=torch.int32)
    model.seq_lengths = torch.tensor([2047, 7, 11, 0], dtype=torch.int32)
    model.bound = {i: SimpleNamespace(slot=i, length=model.seq_lengths[i], reservation=int(model.seq_lengths[i]),
                                      pages=list(range(10)),
                                      shared_keys=[None] * 10)
                   for i in range(3)}
    table = torch.zeros(3, 34, dtype=torch.int32)
    model.kv_manager = SimpleNamespace(get_cuda_graph_page_table_storage=lambda: table,
                                       get_cuda_graph_page_table=lambda: table,
                                       config=SimpleNamespace(page_size_tokens=64),
                                       _gpu_page_table_manager=SimpleNamespace(seq_id_to_slot={i: i for i in range(3)}))
    view = SimpleNamespace(build_page_table=lambda sids: [list(range(34)) for _ in sids])
    monkeypatch.setattr(model, "_host", lambda: (view, SimpleNamespace(page_tokens=64)))
    state = SimpleNamespace(kv_append_callback=None)
    monkeypatch.setattr(AttnWrapperBase, "current_phase_state", lambda: state)
    owner.graphs.replay.side_effect = lambda **kw: kw["input_ids"][:, None].float()
    for sids, positions, regime, width in (([0, 1, 2], [2047, 7, 11], "dense", 4),
                                           ([0, 1], [2048, 7], "sparse", 2),
                                           ([], [], "dense", 1)):
        state.cur_batch = sids
        state.position_ids = torch.tensor(positions, dtype=torch.int32)
        state.max_seqlen = max(positions, default=-1) + 1
        inputs = torch.arange(len(sids)).view(-1, 1)
        out = model(inputs).logits
        args = owner.graphs.replay.call_args.kwargs
        assert (args["regime"], len(args["input_ids"])) == (regime, width)
        assert (args["positions"][len(sids):] == -1).all()
        assert torch.equal(out, inputs.float().unsqueeze(1))
        if regime == "sparse":
            assert args["positions"].tolist() == [2048, -1]
            assert args["host_pages"][1] == -1
            assert model.bound[1].length == 8
            assert model.bound[0].length == 2049


def test_flash_runtime_capture_and_teardown(monkeypatch):
    from batchgen.worker.graph_runtime import CapturedGraphOwner, GraphRuntime
    from batchgen.models.hy.hy_v4_flash.decode_cuda_graph import FlashDecodeGraphs, HyV4FlashCudaGraphAdapter
    from batchgen.models.hy.hy_v4_flash.hy_v4_flash_initializer import HyV4FlashInitializer

    runtime = GraphRuntime()
    runtime.adopt_adapter(HyV4FlashInitializer.__new__(HyV4FlashInitializer), model_name="hy_v4_flash")
    adapter = runtime.cuda_graph_adapter
    assert isinstance(adapter, HyV4FlashCudaGraphAdapter)
    args = SimpleNamespace(cuda_graph_max_bucket_size=8, cuda_graph_num_buckets=4)
    buckets = lambda: runtime.decode_graph_bucket_sizes(args, 4)
    assert buckets() == [1, 2, 4, 8]
    graphs = FlashDecodeGraphs()
    def prewarm(pool, *, decode_buckets):
        if not graphs.segments:
            graphs.prepare({n: dict(input_ids=torch.zeros(n, dtype=torch.long)) for n in decode_buckets}, Mock())
    owner = SimpleNamespace(graphs=graphs, _sealed=False, prewarm_decode_graphs=prewarm)
    model = SimpleNamespace(owner=owner, _decode_shape=lambda n, length: (4, "sparse"))
    manager = Mock()
    dropped = set()
    manager.is_captured = True
    def _drop_bucket(bucket):
        dropped.add(bucket)
        if dropped >= set(buckets()):
            manager.is_captured = False
    manager.drop_bucket.side_effect = _drop_bucket
    monkeypatch.setattr(GraphRuntime, "new_manager", lambda self, bucketing, device: manager)
    pool = object()
    runtime.capture_startup_decode_graphs(
        rank=0, requested=lambda: True,
        prewarm=lambda: runtime.prewarm_decode_jit(prewarm=prewarm, requested=lambda: True,
                                                  bucket_sizes=buckets, gpu_manager=pool),
        warmup=lambda: runtime.setup_cuda_graphs(
            pool, model_name="hy_v4_flash", args=args, torch_device=torch.device("cpu"),
            model_config=None, model=model, core_engine=None, rank=0, world_size=1,
            decode_graph_bucket_sizes=buckets, max_decode_rank_bsz=lambda: 4,
            bind_graph_capture_kv_manager=Mock(), bind_graph_capture_kv_managers=Mock()))
    manager.warmup_and_capture_all.assert_called_once()
    assert adapter.captured_buckets == tuple(runtime.whole_model_bucketing.bucket_sizes) == tuple(buckets())
    assert runtime.decode_graph_captures == 1
    assert {c.args[0] for c in manager.register_segment.call_args_list} == {"dense", "sparse"}
    model.prepare_decode_step = Mock(return_value=(graphs.examples[4], (1,)))
    model.finish_decode_step = Mock()
    batch = SimpleNamespace(input_ids=torch.arange(3), local_bsz=3, max_rank_bsz=3,
                            position_ids=None, max_seqlen=2049, cur_batch_sequence_ids=(0, 1, 2))
    decision = adapter.eligibility(batch)
    inputs = adapter.prepare_replay_inputs(decision=decision, batch_state=batch, segment_name="whole_model")
    manager.replay.return_value = {"logits": torch.ones(4, 1)}
    outputs = runtime.cuda_graph_manager.replay("whole_model", decision.bucket, **inputs)
    assert manager.replay.call_args.args == ("sparse", 4)
    adapter.stage_post_graph_kv(decision=decision, batch_state=batch, graph_outputs=outputs)
    model.finish_decode_step.assert_called_once_with(1)
    provider = SimpleNamespace(has_captured_verify_graphs=True)
    def release():
        assert runtime.cuda_graph_manager is not None and adapter.model is model
        provider.has_captured_verify_graphs = False
    provider.release_verify_graphs = release
    runtime.record_capture(CapturedGraphOwner.verify("verify", provider))
    runtime.release_decode_instance()
    assert not provider.has_captured_verify_graphs
    assert adapter.model is None and not runtime.state_present()
