"""CPU-only execution of GraphRuntime.setup_cuda_graphs OOM & K5 fail-loud contracts.

With Phase E2-b's `ModelCudaGraphAdapter` capture-strategy seam and Wave 2E-2's
direct `GraphRuntime.setup_cuda_graphs` instance method, both non-fatal and
fatal OOM handling run directly on `GraphRuntime` with a minimal mock adapter
(zero AST slicing and zero ferry contexts/outcomes).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, Hashable, List, Sequence

import pytest
import torch

from batchgen.cuda_graph.adapter import (
    BatchState,
    CapturePlan,
    CaptureReuseDecision,
    CaptureSetupContext,
    DebugOpts,
    GraphDecision,
    GraphMode,
    ModelCudaGraphAdapter,
    SegmentBundle,
)
from batchgen.worker.graph_runtime import GraphRuntime


class _MockCaptureAdapter(ModelCudaGraphAdapter):
    """Minimal ModelCudaGraphAdapter exercising per-bucket OOM & probe lifecycle."""

    def __init__(
        self,
        *,
        events: list,
        installed_probe: Any,
        probe_requested: bool,
        failure_site: str,
        suppress_oom: bool,
    ):
        self._events = events
        self._installed_probe = installed_probe
        self._probe_requested = probe_requested
        self._failure_site = failure_site
        self._suppress_oom = suppress_oom

    def is_supported(self, engine_config: Any) -> bool:
        return True

    def select_buckets(self, engine_config: Any) -> List[int]:
        return [1, 4]

    def advertised_modes(self) -> List[GraphMode]:
        return [GraphMode.WHOLE_MODEL]

    def build_segments(self, **kwargs) -> SegmentBundle:
        return SegmentBundle()

    def capture_signature(self, *, bucket: int, gpu_kv_manager: Any, max_seqlen: int) -> Hashable:
        return (bucket, max_seqlen)

    def capture_inputs_for(self, **kwargs) -> Dict[str, torch.Tensor]:
        return {}

    def eligibility(self, batch_state: BatchState) -> GraphDecision:
        return GraphDecision(mode=GraphMode.EAGER, bucket=None)

    def prepare_replay_inputs(self, **kwargs) -> Dict[str, torch.Tensor]:
        return {}

    def stage_post_graph_kv(self, **kwargs) -> None:
        return None

    def run_eager_reference(self, **kwargs) -> Dict[str, torch.Tensor]:
        return {}

    def debug_options(self, batch_state: BatchState) -> DebugOpts:
        return DebugOpts()

    def check_capture_reuse(self, existing_manager, setup_ctx: CaptureSetupContext) -> CaptureReuseDecision:
        return CaptureReuseDecision(action="capture", capture_buckets=(1, 4))

    def prepare_capture(self, setup_ctx: CaptureSetupContext, capture_buckets: Sequence[int]) -> CapturePlan:
        probe = None
        if setup_ctx.criticality_probe_request is not None:
            self._events.append("install")
            probe = self._installed_probe
        seg = SimpleNamespace(set_capture_inputs=lambda **kw: None)
        return CapturePlan(
            segments=(("mock_whole", seg),),
            whole_model_segment=seg,
            whole_model_segment_name="mock_whole",
            whole_model_graph=True,
            capture_buckets=(4, 1),
            per_bucket_capture=True,
            requires_collective_barrier=True,
            max_seqlen_cap=256,
            criticality_probe=probe,
            update_criticality_probe=True,
        )

    def bind_capture_inputs(self, segment, bucket: int, setup_ctx: CaptureSetupContext) -> None:
        self._events.append("inputs")
        if self._failure_site == "capture_inputs":
            raise torch.OutOfMemoryError("input allocation failed")

    def on_capture_oom(self, bucket, manager, exc, setup_ctx: CaptureSetupContext) -> bool:
        if bucket is not None:
            self._failed_buckets.add(int(bucket))
        return self._suppress_oom


@pytest.mark.parametrize("probe_requested", [False, True])
@pytest.mark.parametrize("recapture_armed", [False, True])
@pytest.mark.parametrize("failure_site", ["capture_inputs", "capture"])
def test_nonfatal_capture_oom_matches_original_worker_terminal_state(
    monkeypatch, probe_requested, recapture_armed, failure_site,
):
    expected_probe, expected_recapture = None, False
    installed_probe, prior_probe = object(), object()
    request = object() if probe_requested else None
    events = []

    class FakeManager:
        def __init__(self, bucketing, device):
            self.bucketing = bucketing

        def register_segment(self, name, seg):
            pass

        def warmup_and_capture_buckets(self, buckets):
            assert buckets == [4]
            events.append("capture")
            raise torch.OutOfMemoryError("capture failed")

        def drop_bucket(self, bucket):
            events.append(("drop", bucket))

    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty_cache"))
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(
        GraphRuntime,
        "new_manager",
        lambda self, bucketing, *, device: FakeManager(bucketing, device),
    )

    graph = GraphRuntime()
    graph.decode_graph_ladder_logged = True
    graph.criticality_probe_request = request
    graph.criticality_probe = prior_probe
    graph.criticality_probe_recapture = recapture_armed
    adapter = _MockCaptureAdapter(
        events=events,
        installed_probe=installed_probe,
        probe_requested=probe_requested,
        failure_site=failure_site,
        suppress_oom=True,
    )
    adapter._failed_buckets = set()
    graph.cuda_graph_adapter = adapter

    result = graph.setup_cuda_graphs(
        SimpleNamespace(),
        model_name="mock-model",
        args=SimpleNamespace(cuda_graph_max_bucket_size=4, cuda_graph_num_buckets=2),
        torch_device="cpu",
        model_config=SimpleNamespace(max_position_embeddings=256),
        model=None,
        core_engine=None,
        rank=0,
        world_size=1,
        disable_decode_host_kv_staging=False,
        decode_graph_bucket_sizes=lambda: [1, 4],
        max_decode_rank_bsz=lambda: 4,
        assert_decode_graph_capture_allowed=lambda: None,
        bind_graph_capture_kv_manager=lambda *_: None,
        bind_graph_capture_kv_managers=lambda *_: None,
        record_decode_graph_capture=lambda: events.append("record"),
        warn_decode_graph_span_exceeded=lambda *_: None,
        deployment_context_bound_tokens=lambda: 256,
        release_stale_graph_state=lambda **_: None,
    )
    assert result is None

    assert graph.criticality_probe is expected_probe
    assert graph.criticality_probe_recapture is expected_recapture
    assert ("install" in events) is probe_requested
    assert ("capture" in events) is (failure_site == "capture")
    assert events[-2:] == [("drop", 4), "empty_cache"]
    assert adapter._failed_buckets == {4}
    assert graph.cuda_graph_manager is None
    assert graph.whole_model_segment is None
    assert "record" not in events


def test_setup_cuda_graphs_without_adapter_fails_loud_k5():
    """K5 fail-loud: invoking setup_cuda_graphs without an adapter raises RuntimeError."""
    graph = GraphRuntime()
    graph.decode_graph_ladder_logged = True
    assert graph.cuda_graph_adapter is None
    with pytest.raises(RuntimeError, match="without a ModelCudaGraphAdapter"):
        graph.setup_cuda_graphs(
            SimpleNamespace(),
            model_name="unknown/model-without-adapter",
            args=SimpleNamespace(cuda_graph_max_bucket_size=4, cuda_graph_num_buckets=2),
            torch_device="cpu",
            model_config=SimpleNamespace(),
            model=None,
            core_engine=None,
            rank=0,
            world_size=1,
            disable_decode_host_kv_staging=False,
            decode_graph_bucket_sizes=lambda: [1, 4],
            max_decode_rank_bsz=lambda: 4,
            assert_decode_graph_capture_allowed=lambda: None,
            bind_graph_capture_kv_manager=lambda *_: None,
            bind_graph_capture_kv_managers=lambda *_: None,
            record_decode_graph_capture=lambda: None,
            warn_decode_graph_span_exceeded=lambda *_: None,
            deployment_context_bound_tokens=lambda: 256,
            release_stale_graph_state=lambda **_: None,
        )
