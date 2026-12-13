"""Direct CPU tests for Wave 3 Slice 8 (GraphRuntime K15 + model hooks)."""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path

import torch

from batchgen.worker import graph_runtime
from tests.unit.test_model_hooks_contract import _isolated_psm_hooks_class

REPO = Path(__file__).resolve().parents[2]


def test_graph_runtime_declares_k15_contract() -> None:
    contract = graph_runtime.MODULE_CONTRACT
    assert contract["state_lifetime"] == "process"
    assert isinstance(contract["purpose"], str) and contract["purpose"].strip()
    assert "GraphRuntime.cuda_graph_manager" in contract["owned_mutable_state"]
    assert "GraphRuntime.decode_graph_captures" in contract["owned_mutable_state"]
    assert "batchgen.cuda_graph" in contract["allowed_collaborators"]
    assert "batchgen.worker.engine.batchgen_worker" not in contract["allowed_collaborators"]


def test_batchgen_worker_has_no_model_family_wrapper_imports() -> None:
    worker_src = (REPO / "batchgen" / "worker" / "engine" / "batchgen_worker.py").read_text(encoding="utf-8")
    tree = ast.parse(worker_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("batchgen.models.glm."), node.module
            assert not node.module.startswith("batchgen.models.openai."), node.module
    assert "GLM5AttnWrapper" not in worker_src
    assert "PrefillTimingStats" not in worker_src
    assert "DecodeTimingStats" not in worker_src


def test_glm5_decode_step_and_round_cleanup_hooks(monkeypatch) -> None:
    cls = _isolated_psm_hooks_class(
        "batchgen/models/glm/glm5/Parallel_Strategy_Manager.py",
        "GLM5ParallelStrategyManager",
    )
    mgr = cls()

    class _FakeGLM5AttnWrapper:
        _dsa_short_count = None
        _dsa_prev_topk_indices = "stale"
        glm5_dsa_graph_forward_state = "stale_graph"
        glm5_dispatch_trace_enabled = True
        glm5_dispatch_trace_id = "trace-1"
        glm5_dispatch_trace_context = {"rank": 0}
        glm5_dispatch_counts = {"a": 1}
        glm5_dispatch_seen = {"a"}
        glm5_decode_primary_slot_indices = [1]
        glm5_decode_aux_slot_indices = [2]

    fake_mod = types.SimpleNamespace(GLM5AttnWrapper=_FakeGLM5AttnWrapper)
    monkeypatch.setitem(sys.modules, "batchgen.models.glm.glm5.wrappers", fake_mod)

    # Non-empty metadata computes dense short-circuit count and clears prev top-k.
    mgr.on_decode_step_metadata(torch.tensor([16, 64, 128], dtype=torch.int32), 64)
    assert _FakeGLM5AttnWrapper._dsa_short_count == 2
    assert _FakeGLM5AttnWrapper._dsa_prev_topk_indices is None

    # Empty tensor sets short count to 0 and clears prev top-k.
    _FakeGLM5AttnWrapper._dsa_prev_topk_indices = "stale2"
    mgr.on_decode_step_metadata(torch.zeros((0,), dtype=torch.int32), 64)
    assert _FakeGLM5AttnWrapper._dsa_short_count == 0
    assert _FakeGLM5AttnWrapper._dsa_prev_topk_indices is None

    # Empty step clears short count and DSA graph forward state.
    _FakeGLM5AttnWrapper._dsa_short_count = 9
    _FakeGLM5AttnWrapper.glm5_dsa_graph_forward_state = "active"
    mgr.on_decode_step_empty()
    assert _FakeGLM5AttnWrapper._dsa_short_count == 0
    assert _FakeGLM5AttnWrapper.glm5_dsa_graph_forward_state is None

    # Round cleanup clears all GLM-5 dispatch trace and decode slot fields.
    _FakeGLM5AttnWrapper.glm5_dsa_graph_forward_state = "active2"
    mgr.on_decode_round_cleanup()
    assert _FakeGLM5AttnWrapper.glm5_dispatch_trace_enabled is False
    assert _FakeGLM5AttnWrapper.glm5_dispatch_trace_id is None
    assert _FakeGLM5AttnWrapper.glm5_dispatch_trace_context is None
    assert _FakeGLM5AttnWrapper.glm5_dispatch_counts == {}
    assert _FakeGLM5AttnWrapper.glm5_dispatch_seen == set()
    assert _FakeGLM5AttnWrapper.glm5_decode_primary_slot_indices is None
    assert _FakeGLM5AttnWrapper.glm5_decode_aux_slot_indices is None
    assert _FakeGLM5AttnWrapper.glm5_dsa_graph_forward_state is None


def test_gpt_oss_timing_hooks_log_and_reset_when_enabled(monkeypatch) -> None:
    cls = _isolated_psm_hooks_class(
        "batchgen/models/openai/gpt_oss_120b/Parallel_Strategy_Manager.py",
        "GptOssParallelStrategyManager",
    )
    mgr = cls()
    events = []

    class _FakePrefillTimingStats:
        enabled = True

        @classmethod
        def log_summary(cls):
            events.append("prefill_log")

        @classmethod
        def reset(cls):
            events.append("prefill_reset")

    class _FakeDecodeTimingStats:
        enabled = True

        @classmethod
        def log_summary(cls):
            events.append("decode_log")

        @classmethod
        def reset(cls):
            events.append("decode_reset")

    fake_mod = types.SimpleNamespace(
        PrefillTimingStats=_FakePrefillTimingStats,
        DecodeTimingStats=_FakeDecodeTimingStats,
    )
    monkeypatch.setitem(
        sys.modules, "batchgen.models.openai.gpt_oss_120b.wrappers", fake_mod
    )

    mgr.log_prefill_timing()
    mgr.log_decode_timing()
    assert events == ["prefill_log", "prefill_reset", "decode_log", "decode_reset"]

    events.clear()
    _FakePrefillTimingStats.enabled = False
    _FakeDecodeTimingStats.enabled = False
    mgr.log_prefill_timing()
    mgr.log_decode_timing()
    assert events == []
