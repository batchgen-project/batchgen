"""Static input lifetime and compatibility without a CUDA runtime."""
from contextlib import nullcontext

import pytest
import torch

from batchgen.cuda_graph.graph_manager import (
    BatchSizeBucketing,
    CUDAGraphManager,
    TensorSpec,
)


@pytest.fixture
def manager(monkeypatch):
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: object())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: object())
    monkeypatch.setattr(torch.cuda, "graph", lambda *a, **k: nullcontext())
    manager = CUDAGraphManager(BatchSizeBucketing([1, 3]), device=torch.device("cpu"))

    class Segment:
        def get_static_input_specs(self, bucket):
            return {"x": TensorSpec(("batch_size", 2), torch.int64, -1)}

        def forward(self, *, x):
            assert torch.equal(x, torch.full_like(x, -1))
            return {"out": x}

    manager.register_segment("test", Segment())
    return manager


@pytest.mark.parametrize("prepare", [False, True])
def test_capture_reuses_prepared_inputs_and_supports_existing_callers(manager, monkeypatch, prepare):
    allocated = []
    full = torch.full
    def allocate(*args, **kwargs):
        result = full(*args, **kwargs)
        allocated.append(result)
        return result
    monkeypatch.setattr(torch, "full", allocate)
    if prepare:
        manager.prepare_static_inputs("test", (1, 3))
        assert len(allocated) == 2
        manager.prepare_static_inputs("test", (3, 1))
        monkeypatch.setattr(torch, "full", lambda *a, **k: pytest.fail("late allocation"))
    manager.warmup_and_capture_all()
    assert len(allocated) == 2
    for bucket, tensor in zip((1, 3), allocated):
        captured = manager._graphs["test"][bucket]
        assert captured.static_inputs["x"] is tensor
        assert captured.input_fill_values == {"x": -1}
    assert manager.is_captured


@pytest.mark.parametrize("capture", [False, True])
def test_drop_bucket_releases_prepared_and_captured_inputs(manager, capture):
    manager.prepare_static_inputs("test", (1, 3))
    old = manager._static_inputs["test"][3]["x"]
    if capture:
        manager.warmup_and_capture_all()
    manager.drop_bucket(3)
    assert 3 not in manager._static_inputs["test"]
    assert 3 not in manager._static_input_fill_values["test"]
    assert 3 not in manager._graphs["test"]
    manager.prepare_static_inputs("test", (3,))
    assert manager._static_inputs["test"][3]["x"] is not old
    assert 1 in manager._static_inputs["test"]


def test_prepare_refuses_unknown_segment_and_bucket(manager):
    with pytest.raises(KeyError):
        manager.prepare_static_inputs("missing", (1,))
    with pytest.raises(ValueError, match="unknown CUDA graph buckets"):
        manager.prepare_static_inputs("test", (1, 2))
    assert not manager._static_inputs["test"]
