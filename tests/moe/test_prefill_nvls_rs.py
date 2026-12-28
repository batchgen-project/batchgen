"""Unit tests for prefill NVLS reduce-scatter workspace and standalone packaging."""

from __future__ import annotations

import ast
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch

from batchgen_kernels import _jit_registry
from batchgen_kernels.common.peer_storage import NvlinkUnavailable
from batchgen_kernels.moe import prefill_nvls_rs as nvls_mod
from batchgen_kernels.moe.prefill_nvls_rs import PrefillNvlsReduceScatterWorkspace

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_prefill_nvls_rs_is_standalone_and_registered():
    py_path = _REPO_ROOT / "batchgen_kernels" / "moe" / "prefill_nvls_rs.py"
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "batchgen" and not alias.name.startswith("batchgen.")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert mod != "batchgen" and not mod.startswith("batchgen.")

    reg = _jit_registry.get_registry()
    assert "batchgen_kernels.moe._C_prefill_nvls_rs" in reg
    assert reg["batchgen_kernels.moe._C_prefill_nvls_rs"]["sources"] == [
        "src/moe/prefill_nvls_rs.cu"
    ]
    setup_text = (_REPO_ROOT / "batchgen_kernels" / "setup.py").read_text(encoding="utf-8")
    assert "batchgen_kernels.moe._C_prefill_nvls_rs" in setup_text
    assert "src/moe/prefill_nvls_rs.cu" in setup_text


def test_workspace_init_validation_errors():
    with pytest.raises(ValueError, match="max_rows"):
        PrefillNvlsReduceScatterWorkspace(None, "cpu", 0, 3584)
    with pytest.raises(ValueError, match="hidden_size"):
        PrefillNvlsReduceScatterWorkspace(None, "cpu", 64, 3580)
    with pytest.raises(ValueError, match="max_ctas"):
        PrefillNvlsReduceScatterWorkspace(None, "cpu", 64, 3584, max_ctas=0)
    with pytest.raises(NvlinkUnavailable, match="not initialized"):
        PrefillNvlsReduceScatterWorkspace(None, "cpu", 64, 3584)


def test_workspace_slot_reduce_scatter_stream_and_idempotent_close(monkeypatch):
    streams_seen = []

    @contextmanager
    def fake_stream_ctx(stream):
        streams_seen.append(stream)
        yield

    monkeypatch.setattr(torch.cuda, "stream", fake_stream_ctx)
    monkeypatch.setattr(nvls_mod.dist, "is_initialized", lambda: False)

    class FakeNative:
        def __init__(self, max_rows, hidden_size, rank, world_size):
            self.slots = [
                torch.zeros((max_rows, hidden_size), dtype=torch.bfloat16)
                for _ in range(2)
            ]
            self.rank = rank
            self.world_size = world_size
            self.released = 0
            self.calls = []

        def slot_tensor(self, slot_idx, rows):
            return self.slots[slot_idx][:rows]

        def reduce_scatter(self, slot_idx, rows, out_shard):
            self.calls.append((slot_idx, rows))
            rpr = rows // self.world_size
            lo = self.rank * rpr
            hi = (self.rank + 1) * rpr
            out_shard.copy_(
                (self.slots[slot_idx][lo:hi].float() * self.world_size).to(torch.bfloat16)
            )

        def release(self):
            self.released += 1

    ws = PrefillNvlsReduceScatterWorkspace.__new__(PrefillNvlsReduceScatterWorkspace)
    ws.group = None
    ws.device = torch.device("cpu")
    ws.rank = 1
    ws.world_size = 4
    ws.max_rows = 32
    ws.hidden_size = 16
    ws.max_ctas = 24
    ws._local = torch.empty(1, dtype=torch.uint8)
    ws._multicast_handle = object()
    ws._native = FakeNative(32, 16, rank=1, world_size=4)
    ws._closed = False

    slot0 = ws.get_slot(0, 16)
    assert slot0.shape == (16, 16) and slot0.dtype == torch.bfloat16
    slot0.copy_(torch.arange(16 * 16, dtype=torch.bfloat16).reshape(16, 16))

    with pytest.raises(ValueError, match="slot_idx"):
        ws.get_slot(2, 16)
    with pytest.raises(ValueError, match="rows"):
        ws.get_slot(0, 33)
    with pytest.raises(ValueError, match="divisible by world_size"):
        ws.reduce_scatter(0, 14, torch.empty((3, 16), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="out_shard"):
        ws.reduce_scatter(0, 16, torch.empty((4, 16), dtype=torch.float32))

    out_shard = torch.empty((4, 16), dtype=torch.bfloat16)
    sentinel_stream = object()
    ret = ws.reduce_scatter(0, 16, out_shard, stream=sentinel_stream)
    assert ret is out_shard
    assert streams_seen == [sentinel_stream]
    assert ws._native.calls == [(0, 16)]
    torch.testing.assert_close(out_shard, (slot0[4:8].float() * 4).to(torch.bfloat16))

    native = ws._native
    ws.close()
    ws.close()  # Idempotent.
    assert ws.is_closed
    assert native.released == 1
    assert ws._local is None and ws._multicast_handle is None
    with pytest.raises(RuntimeError, match="closed"):
        ws.get_slot(0, 16)
    with pytest.raises(RuntimeError, match="closed"):
        ws.reduce_scatter(0, 16, out_shard)
