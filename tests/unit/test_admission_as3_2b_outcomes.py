from types import SimpleNamespace

import pytest

from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel
from tests.worker_method_source import load_worker_methods


_METHOD = load_worker_methods(["_finalize_async_load_minimal"], {})[
    "_finalize_async_load_minimal"
]


class _Worker(SimpleNamespace):
    def _ensure_async_dma(self):
        return self.channel

    def _decode_phase_context(self):
        return "context"

    def _bump_decode_row_epoch(self):
        self.bumps += 1


def test_finalize_async_load_clears_channel_and_stamps_row_epoch():
    class Engine:
        def _finalize_async_load_minimal(self, ctx, *args, **kwargs):
            assert ctx == "context"
            assert kwargs["query_book"] == {1: "entry"}
            assert worker.channel.async_load_tensors == ("tensors",)
            kwargs["on_async_load_complete"]()
            return ["a"], [7]

    worker = _Worker(
        _kv_capacity_engine=Engine(),
        bumps=0,
        channel=DecodeRoundAsyncChannel(),
        query_book={1: "entry"},
    )

    worker.channel.hold_async_load_tensors("tensors")
    assert _METHOD(worker, "task", [], [], [], [], [], object()) == (["a"], [7])
    assert worker.bumps == 1
    assert worker.channel.async_load_tensors is None


def test_finalize_async_load_failure_before_clear_keeps_tensors():
    class Engine:
        def _finalize_async_load_minimal(self, ctx, *args, **kwargs):
            raise RuntimeError("invalid pending")

    tensors = object()
    worker = _Worker(
        _kv_capacity_engine=Engine(), bumps=0, channel=DecodeRoundAsyncChannel(), query_book={}
    )
    worker.channel.hold_async_load_tensors(tensors)
    with pytest.raises(RuntimeError, match="invalid pending"):
        _METHOD(worker, "task", [], [], [], [], [], object())
    assert worker.channel.async_load_tensors == (tensors,)
    assert worker.bumps == 0


def test_finalize_async_load_failure_after_clear_keeps_the_clear():
    class Engine:
        def _finalize_async_load_minimal(self, ctx, *args, **kwargs):
            kwargs["on_async_load_complete"]()
            raise ValueError("sort failed")

    worker = _Worker(
        _kv_capacity_engine=Engine(), bumps=0, channel=DecodeRoundAsyncChannel(), query_book={}
    )
    worker.channel.hold_async_load_tensors(object())
    with pytest.raises(ValueError, match="sort failed"):
        _METHOD(worker, "task", [], [], [], [], [], object())
    assert worker.channel.async_load_tensors is None
    assert worker.bumps == 0


def test_finalize_async_load_with_empty_channel():
    class Engine:
        def _finalize_async_load_minimal(self, ctx, *args, **kwargs):
            kwargs["on_async_load_complete"]()
            return [], []

    worker = _Worker(_kv_capacity_engine=Engine(), channel=DecodeRoundAsyncChannel(), bumps=0, query_book={})
    _METHOD(worker, "task", [], [], [], [], [], object())
    assert not hasattr(worker, "_async_load_tensors")
