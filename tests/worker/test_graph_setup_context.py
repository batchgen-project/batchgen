"""Run GraphRuntime.setup_cuda_graphs directly with CPU capture collaborators."""

from __future__ import annotations

import gc
import inspect
import logging
import math
import sys
from types import MethodType, ModuleType, SimpleNamespace
from typing import Sequence

import pytest
import torch

from batchgen.sequence import SequenceStatus
from batchgen.worker.decode_state import DecodeRuntimeState
from batchgen.worker.graph_runtime import GraphRuntime
from batchgen.worker.step_observability_engine import StepObservabilityEngine
from tests.worker_method_source import load_worker_methods


def _harness(monkeypatch, *, probe_requested=True, failure=None, prior_probe=None):
    events = []
    probe = object()

    def module(name, **values):
        fake = ModuleType(name)
        fake.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, fake)

    try:
        from batchgen.native_loader import core_engine as _real_core_engine  # noqa: F401
    except Exception:
        module("batchgen.native_loader", core_engine=SimpleNamespace())
    try:
        import triton as _real_triton  # noqa: F401
    except Exception:
        class _DummyTL(ModuleType):
            def __getattr__(self, _name):
                return object

        tl_mod = _DummyTL("triton.language")
        tl_mod.__path__ = []
        extra_mod = ModuleType("triton.language.extra")
        extra_mod.libdevice = SimpleNamespace()
        monkeypatch.setitem(sys.modules, "triton.language", tl_mod)
        monkeypatch.setitem(sys.modules, "triton.language.extra", extra_mod)
        module(
            "triton",
            jit=lambda fn=None, **kw: (fn if fn is not None else (lambda f: f)),
            autotune=lambda *a, **kw: (lambda f: f),
            heuristics=lambda *a, **kw: (lambda f: f),
            Config=lambda *a, **kw: SimpleNamespace(),
            cdiv=lambda a, b: (a + b - 1) // b,
            language=tl_mod,
        )

    graph = GraphRuntime()
    graph.criticality_probe_request = object() if probe_requested else None
    graph.criticality_probe_recapture = True
    if prior_probe is not None:
        graph.criticality_probe = prior_probe

    decode_state = DecodeRuntimeState()
    decode_state.current_decode_local_batch_size = 1
    decode_state.current_decode_max_rank_batch_size = 1
    decode_state.current_decode_rank_token_counts = torch.ones((1,), dtype=torch.int64)

    class Segment:
        def __init__(self, *args, **kwargs):
            self.__dict__.update(kwargs)

        def set_capture_inputs(self, **kwargs):
            events.append(("inputs", kwargs))

    class Manager:
        def __init__(self, bucketing, device):
            self.bucketing = bucketing

        def register_segment(self, name, segment):
            self.segment = segment

        def warmup_and_capture_buckets(self, buckets):
            # Segment spin nodes must see the installed probe during capture;
            # GraphRuntime commits criticality_probe after capture succeeds.
            assert getattr(self.segment, "installed_probe", None) is (
                probe if probe_requested else None
            )
            assert graph.criticality_probe is (
                None if "release" in events else prior_probe
            )
            assert graph.criticality_probe_recapture is True
            assert graph.decode_graph_ladder_logged is True
            events.append(("capture", tuple(buckets)))
            if failure == "capture":
                raise torch.OutOfMemoryError("capture failed")

        def warmup_and_capture_all(self):
            events.append(("capture_all", tuple(self.bucketing.bucket_sizes)))

        def drop_bucket(self, bucket):
            events.append(("drop", bucket))

        def get_capture_stats(self):
            return {"total_capture_time_ms": 0.0}

    class KVManager:
        config = SimpleNamespace(page_size_tokens=64, kv_dtype=torch.bfloat16)

        def ensure_cuda_graph_page_table(self, sequence_ids):
            events.append(("ensure", tuple(sequence_ids)))

        def get_cuda_graph_page_table_storage(self):
            return torch.zeros((1, 4), dtype=torch.int32)

        def get_kv_tensors(self):
            return [torch.zeros((1, 4))], None

        def resolve_physical_layer(self, layer):
            return layer

    module(
        "batchgen.models.openai.gpt_oss_120b.cuda_graph_segments",
        **{
            name: Segment
            for name in (
                "FullAttnSegment",
                "MoESegment",
                "MoEComputeSegment",
                "SharedMoEBufferPool",
                "WholeModelSegment",
            )
        },
    )
    attention = SimpleNamespace(cur_batch=[7], max_seqlen=128)
    attention.current_phase_state = lambda: attention
    module("batchgen.models.wrappers.attention", AttnWrapperBase=attention)
    module(
        "batchgen.models.glm.glm5.whole_model_cuda_graph_segments",
        Glm5WholeModelSegment=Segment,
        make_glm5_whole_model_graph_segment_name=lambda: "whole_model",
    )
    module("batchgen.models.glm.glm5.cuda_graph_segments", Glm5FullDsaAttnSegment=Segment)
    module("batchgen.models.glm.glm5.layer_cuda_graph_segments", Glm5DecoderLayerGraphSegment=Segment)
    module("batchgen.models.glm.glm5.model", Glm5MoE=type("MoE", (), {}), resolve_glm5_3d_mtp=int)
    module(
        "batchgen.models.glm.glm5.moe_cuda_graph_segments",
        Glm5MoEGraphBufferPool=Segment,
        Glm5MoEGraphSegment=Segment,
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_: events.append("sync"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty_cache"))
    monkeypatch.setattr(torch.distributed, "barrier", lambda: events.append("barrier"))
    monkeypatch.setattr(
        GraphRuntime,
        "new_manager",
        lambda self, bucketing, *, device: Manager(bucketing, device),
    )

    indexer = SimpleNamespace(
        rope_head_dim=4,
        index_topk=8,
        rotary_emb=lambda *args, **kwargs: (None, None),
    )
    wrapper = SimpleNamespace(
        module=SimpleNamespace(indexer=indexer, num_heads=4, rotary_emb=indexer.rotary_emb),
        sinks=None,
        persistent=False,
        num_kv_heads=1,
        head_dim=4,
        _fp8_absorb_weights=object(),
        _fp8_qkv_a_proj=object(),
        _fp8_qkv_a_scale=object(),
        _fused_wqb_weights=object(),
        _indexer_cuda_module=object(),
    )
    obs = StepObservabilityEngine()
    state = SimpleNamespace(
        events=events,
        rank=0,
        world_size=1,
        model_name="glm5",
        torch_device=torch.device("cpu"),
        args=SimpleNamespace(cuda_graph_max_bucket_size=4, cuda_graph_num_buckets=3),
        model_config=SimpleNamespace(max_position_embeddings=256),
        model=SimpleNamespace(
            model=SimpleNamespace(layers=[SimpleNamespace(self_attn=wrapper, mlp=None)]),
            config=SimpleNamespace(vocab_size=16, hidden_size=4, max_position_embeddings=256),
        ),
        core_engine=SimpleNamespace(),
        _graph=graph,
        decode_state=decode_state,
        obs=obs,
        disable_decode_host_kv_staging=False,
        model_context_length=256,
        global_batch=None,
        _debug_state_values=None,
        _assert_capture_allowed=lambda: events.append("allowed"),
        _bind_kv=lambda *args: events.append("bind_kv"),
    )

    def install(*args, **kwargs):
        assert graph.criticality_probe is (None if "release" in events else prior_probe)
        events.append("install")
        if failure == "install":
            raise ValueError("install failed")
        kwargs["whole_model_segment"].installed_probe = probe
        return probe

    def warn_span(step_max_seqlen, span):
        obs._warn_decode_graph_span_exceeded(
            SimpleNamespace(facts=SimpleNamespace(rank=0)),
            step_max_seqlen,
            span,
            graph_state=graph,
        )

    def release_stale(*, empty_cuda_cache=True):
        graph.cuda_graph_manager = None
        graph.whole_model_segment = None
        graph.whole_model_bucketing = None
        graph.whole_model_graph = False
        graph.whole_model_segment_name = None
        graph.criticality_probe = None
        if graph.cuda_graph_adapter is not None:
            graph.cuda_graph_adapter.release_all(empty_cuda_cache=empty_cuda_cache)

    def record():
        events.append("record")
        graph.decode_graph_captures += 1

    def release(**kwargs):
        events.append("release")
        assert graph.criticality_probe is None
        assert graph.cuda_graph_manager is None
        assert graph.whole_model_segment is None
        assert graph.whole_model_graph is False

    from batchgen.models.glm.glm5.cuda_graph_adapter import Glm5CudaGraphAdapter

    adapter = Glm5CudaGraphAdapter(
        model_config=state.model_config,
        engine_config=SimpleNamespace(),
        world_size=1,
        rank=0,
    )
    adapter.install_criticality_probe = install
    adapter.release_all = release
    adapter.capture_signature = lambda **kwargs: ()
    adapter.record_capture = lambda **kwargs: None

    real_bind = adapter.bind_capture_inputs

    def bind_inputs(segment, bucket, setup_ctx):
        events.append(("make_inputs", bucket))
        if failure == "helper":
            raise torch.OutOfMemoryError("input helper failed")
        return real_bind(segment, bucket, setup_ctx)

    adapter.bind_capture_inputs = bind_inputs
    graph.cuda_graph_adapter = adapter
    manager = SimpleNamespace(
        primary=KVManager(),
        auxiliary=KVManager(),
        config=KVManager.config,
    )

    def run():
        assert not inspect.isgeneratorfunction(graph.setup_cuda_graphs)
        return graph.setup_cuda_graphs(
            manager,
            model_name=state.model_name,
            args=state.args,
            torch_device=state.torch_device,
            model_config=state.model_config,
            model=state.model,
            core_engine=state.core_engine,
            rank=state.rank,
            world_size=state.world_size,
            disable_decode_host_kv_staging=state.disable_decode_host_kv_staging,
            decode_state=state.decode_state,
            cur_batch=tuple(attention.cur_batch or ()),
            current_max_seqlen=int(attention.max_seqlen or 0),
            deployment_context_tokens=256,
            debug_values=state._debug_state_values,
            decode_graph_bucket_sizes=lambda: [1, 2, 4],
            max_decode_rank_bsz=lambda: 4,
            assert_decode_graph_capture_allowed=state._assert_capture_allowed,
            bind_graph_capture_kv_manager=state._bind_kv,
            bind_graph_capture_kv_managers=state._bind_kv,
            record_decode_graph_capture=record,
            warn_decode_graph_span_exceeded=warn_span,
            deployment_context_bound_tokens=lambda: 256,
            release_stale_graph_state=release_stale,
        )

    return state, run, probe


@pytest.mark.parametrize("probe_requested", [False, True])
def test_success_installs_probe_before_capture_and_commits_after_record(
    monkeypatch, probe_requested
):
    state, run, probe = _harness(monkeypatch, probe_requested=probe_requested)
    assert run() is None
    assert [e for e in state.events if isinstance(e, tuple) and e[0] == "capture"] == [
        ("capture", (4,)),
        ("capture", (2,)),
        ("capture", (1,)),
    ]
    assert state._graph.decode_graph_ladder_logged is True
    assert state._graph.criticality_probe is (probe if probe_requested else None)
    assert state._graph.criticality_probe_recapture is False
    assert state._graph.decode_graph_captures == 1


@pytest.mark.parametrize("failure", ["capture", "helper"])
def test_oom_rolls_back_graph_and_preserves_prior_probe_on_reraise(monkeypatch, failure):
    prior_probe = object()
    state, run, _ = _harness(monkeypatch, failure=failure, prior_probe=prior_probe)
    with pytest.raises(torch.OutOfMemoryError, match="failed"):
        run()
    assert state._graph.criticality_probe is prior_probe
    assert state._graph.criticality_probe_recapture is True
    assert state._graph.cuda_graph_adapter._failed_buckets == {4}
    assert state._graph.cuda_graph_manager is None
    assert state._graph.whole_model_segment is None
    assert state._graph.decode_graph_captures == 0
    assert state.events[-2:] == [("drop", 4), "empty_cache"]


def test_install_failure_keeps_prior_probe(monkeypatch):
    prior_probe = object()
    state, run, _ = _harness(monkeypatch, failure="install", prior_probe=prior_probe)
    with pytest.raises(ValueError, match="install failed"):
        run()
    assert state._graph.criticality_probe is prior_probe
    assert state._graph.criticality_probe_recapture is True
    assert "record" not in state.events


def test_early_return_does_not_clear_probe_attributes(monkeypatch):
    state, run, _ = _harness(monkeypatch)
    state.decode_state.current_decode_max_rank_batch_size = 0
    assert run() is None
    assert state._graph.criticality_probe is None
    assert state._graph.criticality_probe_recapture is True
    assert state._graph.decode_graph_ladder_logged is True
    assert state.events == []


def test_changed_state_without_armed_recapture_preserves_probe(monkeypatch):
    state, run, probe = _harness(monkeypatch)
    state._graph.criticality_probe = probe
    state._graph.criticality_probe_recapture = False
    state._graph.cuda_graph_manager = SimpleNamespace(has_bucket_for_all_segments=lambda _: False)
    state._graph.whole_model_graph = True
    state._graph.cuda_graph_adapter._whole_model_active = True
    state._graph.cuda_graph_adapter._table_sig = ("prior",)
    state._graph.cuda_graph_adapter._capture_attempted = True
    state.events.clear()
    run()
    assert state.events == []
    assert state._graph.criticality_probe is probe
    assert state._graph.decode_graph_ladder_logged is True


def test_gpt_oss_capture_keeps_probe_fields_untouched(monkeypatch):
    from batchgen.models.openai.gpt_oss_120b.cuda_graph_adapter import GptOssCudaGraphAdapter

    state, run, probe = _harness(monkeypatch)
    state.model_name = "openai/gpt-oss-120b"
    state._graph.criticality_probe = probe
    state._graph.cuda_graph_adapter = GptOssCudaGraphAdapter(
        model_config=state.model_config,
        engine_config=SimpleNamespace(),
        world_size=1,
        rank=0,
    )
    state.events.clear()
    run()
    assert state.events.index("allowed") < state.events.index(("capture_all", (1, 2, 4)))
    assert state.events.index(("capture_all", (1, 2, 4))) < state.events.index("record")
    assert state._graph.criticality_probe is probe
    assert state._graph.criticality_probe_recapture is True
    assert state._graph.whole_model_graph is True
    assert state._graph.decode_graph_captures == 1


def test_armed_recapture_releases_before_install_and_clears_after_record(monkeypatch):
    state, run, probe = _harness(monkeypatch)
    state._graph.cuda_graph_manager = SimpleNamespace(has_bucket_for_all_segments=lambda _: False)
    state._graph.whole_model_graph = True
    state._graph.cuda_graph_adapter._whole_model_active = True
    state._graph.cuda_graph_adapter._table_sig = ("prior",)
    state._graph.cuda_graph_adapter._capture_attempted = True
    run()
    assert state.events.index("release") < state.events.index("install")
    assert state.events.index("install") < state.events.index("record")
    assert state._graph.criticality_probe is probe
    assert state._graph.criticality_probe_recapture is False


@pytest.mark.parametrize("failure", [None, "capture"])
def test_span_warning_helper_keeps_its_live_cache_even_on_failure(monkeypatch, failure):
    state, run, _ = _harness(monkeypatch, failure=failure)
    attention = sys.modules["batchgen.models.wrappers.attention"].AttnWrapperBase
    attention.max_seqlen = 512
    if failure:
        with pytest.raises(torch.OutOfMemoryError, match="failed"):
            run()
        assert state._graph.criticality_probe is None
    else:
        run()
        assert state._graph.criticality_probe_recapture is False
    assert state._graph.decode_graph_span_warn_monotonic is not None


def test_existing_graph_and_signature_return_without_touching_probe(monkeypatch):
    prior_probe = object()
    state, run, _ = _harness(monkeypatch, prior_probe=prior_probe)
    manager = SimpleNamespace(has_bucket_for_all_segments=lambda _: True)
    state._graph.cuda_graph_manager = manager
    state._graph.whole_model_graph = True
    state._graph.cuda_graph_adapter._whole_model_active = True
    state._graph.cuda_graph_adapter._table_sig = ("same",)
    state._graph.cuda_graph_adapter._table_signature = lambda _ctx: ("same",)
    run()
    assert state._graph.cuda_graph_manager is manager
    assert state._graph.cuda_graph_adapter._capture_attempted is True
    assert state._graph.criticality_probe is prior_probe
    assert state._graph.criticality_probe_recapture is True
    assert state.events == []


def test_real_capture_guard_reads_recapture_before_clear(monkeypatch):
    state, run, _ = _harness(monkeypatch)
    state._graph.decode_graph_captures = 1
    state._assert_capture_allowed = lambda: state._graph.assert_capture_allowed(
        rank=0, persistent_phase=True
    )
    run()
    assert state._graph.decode_graph_captures == 2
    assert state._graph.criticality_probe_recapture is False
    with pytest.raises(RuntimeError, match="captured once"):
        state._graph.assert_capture_allowed(rank=0, persistent_phase=True)


@pytest.mark.parametrize(
    "value, expected",
    [(None, ()), ("all", (0, 1)), ("1, 0", (1, 0)), ([1], (1,))],
)
def test_probe_layers_use_debug_values(monkeypatch, value, expected):
    state, run, _ = _harness(monkeypatch)
    state._debug_state_values = {"glm5_whole_model_graph_probe_layers": value}
    seen = []
    real_parse = state._graph.cuda_graph_adapter._parse_probe_layers

    def observe(debug_values, num_layers):
        seen.append(real_parse(debug_values, 2))
        return seen[-1]

    state._graph.cuda_graph_adapter._parse_probe_layers = observe
    run()
    assert seen == [expected]
