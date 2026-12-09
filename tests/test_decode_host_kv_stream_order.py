"""Steady-state decode host-KV stream-order regressions.

These tests extract the shipping worker methods instead of importing the full
GPU worker. GPU integration remains covered by the paged-KV custom-stream
tests; this file pins the Python hot-path contract around that implementation.
"""

import ast
import os
import textwrap
from pathlib import Path
from types import SimpleNamespace

import math

from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel
from batchgen.worker.kv_plan import effective_chunk_size


from tests.worker_method_source import delegated_method_names, worker_shaped_method_node

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "batchgen" / "batchgen_worker.py"
ENGINE = ROOT / "batchgen" / "worker" / "decode_engine.py"
HOST_VIEW = ROOT / "core" / "KV_Storage" / "host_paged_kv_worker_view.h"


def _worker_method(name):
    # S10c: a delegated method's text is its engine body in the worker's shape.
    if name in delegated_method_names():
        return ast.unparse(worker_shaped_method_node(name)) + "\n"
    source = WORKER.read_text()
    tree = ast.parse(source)
    worker = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name == "BatchGenWorker"
    )
    target_name = "_run_decoupled_gpu_decode" if name == "decoding_continuous" else name
    method = next(
        node
        for node in worker.body
        if isinstance(node, ast.FunctionDef)
        and node.name == target_name
    )
    lines = source.splitlines(keepends=True)
    return textwrap.dedent("".join(lines[method.lineno - 1 : method.end_lineno]))


class _Tensor:
    shape = (2, 1, 1)

    def dim(self):
        return 3

    def unsqueeze(self, dim):
        assert dim == 2
        return self


class _Task:
    pass


def test_deferred_host_kv_launch_does_not_touch_cuda_from_python(monkeypatch):
    source = _worker_method("_flush_deferred_kv_to_host")

    class _ForbiddenCuda:
        def __getattr__(self, name):
            raise AssertionError(f"Python host-KV flush touched torch.cuda.{name}")

    namespace = {
        "os": os,
        "torch": SimpleNamespace(cuda=_ForbiddenCuda(), Tensor=object),
        "RuntimeError": RuntimeError,
    }
    exec(compile(source, str(WORKER), "exec"), namespace)

    trace = []
    task = _Task()

    class _View:
        def async_append_decode_kv_to_host_batched_kernel(self, **kwargs):
            trace.append(("launch", kwargs))
            return task

    tensor = _Tensor()
    worker = SimpleNamespace(
        _deferred_kv_entries=[(7, tensor, None)],
        _deferred_kv_entries_aux=[],
        _deferred_kv_worker_view=_View(),
        _deferred_kv_worker_view_aux=None,
        _deferred_kv_batch=([11, 12], [63, 64]),
        _async_dma=DecodeRoundAsyncChannel(),
        _ensure_host_kv_append_capacity=lambda ids, lengths: trace.append(
            ("capacity", ids, lengths)
        ),
        _wait_pending_kv_append_tasks=lambda **kwargs: trace.append(
            ("throttle", kwargs)
        ),
    )
    monkeypatch.delenv("BATCHGEN_KV_OFFLOAD_UVA_KERNEL", raising=False)

    namespace["_flush_deferred_kv_to_host"](worker)

    assert trace[0] == ("capacity", [11, 12], [63, 64])
    assert trace[1][0] == "launch"
    assert trace[1][1]["entries"] == [(7, tensor, None)]
    assert worker._async_dma.pending_kv_append_tasks == (task,)
    assert worker._async_dma.pending_kv_append_tensors == (tensor,)
    assert worker._deferred_kv_entries == []
    assert worker._deferred_kv_batch is None


def test_effective_host_chunk_covers_the_exact_step_runway():
    """Host growth is planned before forward, never after a sample."""
    source = _worker_method("_get_effective_chunk_size")
    class _Entry:
        PAGE_SIZE = 64

    namespace = {
        "math": math, "SequenceEntry": _Entry,
        "effective_chunk_size": effective_chunk_size,
    }
    exec(compile(source, str(WORKER), "exec"), namespace)
    worker = SimpleNamespace(
        adaptive_chunk_sizer=None,
        host_kv_chunk_size=64,
        max_decoding_length=8192,
        PAGE_SIZE=64,
        max_step_tokens=1,
        DECISION_INTERVAL=128,
    )
    assert namespace["_get_effective_chunk_size"](worker) == 64
    worker.max_step_tokens = 25
    assert namespace["_get_effective_chunk_size"](worker) == 128
    worker.DECISION_INTERVAL = 1024
    assert namespace["_get_effective_chunk_size"](worker) == 128

    full_source = WORKER.read_text()
    assert "_reserve_host_kv_capacity_for_decoded_context" not in full_source
    assert "[HOST_KV_APPEND_GROW]" not in full_source


def test_cpp_append_orders_copy_stream_after_producer_stream():
    source = HOST_VIEW.read_text()
    start = source.index("    KVAsyncTask AsyncAppendDecodeKVToHostBatchedKernel(")
    end = source.index("\n    // ================================================================\n    // Direct host", start)
    method = source[start:end]

    # The producer position is recorded on the ISSUING thread, before the
    # task is launched; the copy stream waits on that event before the
    # kernel; completion is signalled after it.
    record = method.index("auto producer_event = RecordProducerEvent();")
    launch_task = method.index("return LaunchAsyncTask([this")
    wait = method.index(
        "this->WaitForProducerEvent(cuda_stream, *producer_event);"
    )
    launch = method.index("worker_detail::LaunchUvaPageCopyKernel(")
    completion = method.index("this->SynchronizeWithEvent(cuda_stream);")
    assert record < launch_task < wait < launch < completion


def test_cpp_every_async_copy_records_the_producer_on_the_issuing_thread():
    """Regression for the Kimi-K3 decode collapse (2026-09-06): the copy
    streams are non-blocking pool streams and the model runs on the default
    stream (handle 0). The old WaitForProducerStream skipped the wait for a
    null handle, so nothing ordered a d2h offload behind the kernel that
    filled its source, nor an h2d page load behind the K-cache memset."""
    for header in (
        HOST_VIEW,
        ROOT / "core" / "KV_Storage" / "compressed_state_host_manager.h",
    ):
        source = header.read_text()
        assert "WaitForProducerStream" not in source, header.name
        assert "producer_cuda_stream" not in source, header.name
        # RecordProducerEvent must record unconditionally (no null-handle
        # early return) on the caller's current stream.
        start = source.index("RecordProducerEvent() const {")
        body = source[start:source.index("return event;", start)]
        assert "cudaEventRecord(event->get(), stream)" in body, header.name
        assert "return;" not in body, header.name
        assert "== nullptr" not in body, header.name
        records = source.count("auto producer_event = RecordProducerEvent();")
        waits = source.count("WaitForProducerEvent(cuda_stream, *producer_event);")
        assert records == waits, (header.name, records, waits)
    view = HOST_VIEW.read_text()
    # two h2d loads, fixed-stride and packed prefill offloads, the per-layer
    # append, and the batched append
    assert view.count("auto producer_event = RecordProducerEvent();") == 6
    state = (ROOT / "core" / "KV_Storage" / "compressed_state_host_manager.h").read_text()
    assert state.count("auto producer_event = RecordProducerEvent();") == 3


def test_cpp_packed_prefill_offload_orders_copy_after_producer():
    source = HOST_VIEW.read_text()
    start = source.index("    KVAsyncTask AsyncOffloadPackedLayerKVToHost(")
    end = source.index("\n    KVAsyncTask AsyncAppendDecodeKVToHost(", start)
    method = source[start:end]

    record = method.index("auto producer_event = RecordProducerEvent();")
    launch_task = method.index("return LaunchAsyncTask([", record)
    wait = method.index(
        "this->WaitForProducerEvent(cuda_stream, *producer_event);"
    )
    copy = method.index("EnqueueCopy(")
    completion = method.index("this->SynchronizeWithEvent(cuda_stream);")
    assert record < launch_task < wait < copy < completion


def test_decode_waits_only_for_token_event_after_host_kv_launch():
    engine_src = ENGINE.read_text()
    engine_tree = ast.parse(engine_src)
    rb_fn = next(
        node for node in engine_tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "complete_decode_step_readback"
    )
    source = ast.get_source_segment(engine_src, rb_fn)
    tree = ast.parse(source)
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]

    launches = [n for n in calls if ast.unparse(n.func) == "readback_ring.launch"]
    assert len(launches) == 2  # count-free vanilla or count-aware verify, exclusive branches
    kv_launch, = [n for n in calls if ast.unparse(n.func) == "flush_deferred_kv_to_host"]
    immediate = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                     and ast.unparse(n.test) == "not deferred_readback")
    token_wait, = [n for n in ast.walk(immediate) if isinstance(n, ast.Call)
                   and ast.unparse(n.func) == "finish_deferred_decode_step"]
    assert max(n.lineno for n in launches) < kv_launch.lineno < token_wait.lineno
    assert "torch.cuda.synchronize" not in source
    assert ".synchronize()" not in source

    ring_tree = ast.parse((ENGINE.parent / "deferred_readback.py").read_text())
    launch = next(n for n in ast.walk(ring_tree) if isinstance(n, ast.FunctionDef)
                  and n.name == "launch")
    copies = [n for n in ast.walk(launch) if isinstance(n, ast.Call)
              and isinstance(n.func, ast.Attribute) and n.func.attr == "copy_"]
    record, = [n for n in ast.walk(launch) if isinstance(n, ast.Call)
               and ast.unparse(n.func) == "self._events[slot].record"]
    assert copies and all(n.lineno < record.lineno for n in copies)
    assert all(any(k.arg == "non_blocking" and ast.unparse(k.value) == "True"
                   for k in n.keywords) for n in copies)
    finish = ast.parse(_worker_method("_finish_deferred_decode_step"))
    wait, = [n for n in ast.walk(finish) if isinstance(n, ast.Call)
             and ast.unparse(n.func) == "self._wait_decode_tokens"]
    assert [ast.unparse(arg) for arg in wait.args] == ["ring.event(step.slot)"]
    read, = [n for n in ast.walk(finish) if isinstance(n, ast.Call)
             and ast.unparse(n.func) == "ring.read_tokens_and_counts"]
    assert wait.lineno < read.lineno

    # The helper waits for the event it was handed and for nothing else: no
    # device-wide sync, no stream sync, no other event.
    helper = _worker_method("_wait_decode_tokens")
    waits = sorted(
        ast.unparse(node.func)
        for node in ast.walk(ast.parse(helper))
        if isinstance(node, ast.Call)
        and ast.unparse(node.func).endswith((".synchronize", ".query"))
    )
    assert waits == ["event.query", "event.query", "event.query"]
    assert "torch.cuda" not in helper
    assert "current_stream" not in helper


def test_cpp_host_kv_tasks_make_no_device_allocations_or_pageable_copies():
    """Regression for the GPT-OSS H200 decode deadlock (2026-09-22): the task
    lambdas run on std::async threads, and a per-call cudaMalloc/cudaFree plus
    a pageable cudaMemcpyAsync of std::vector pointer arrays there serialized
    with the compute stream and hung every rank at 1,400 concurrent requests.
    The UVA kernel reads pinned pointer slots allocated on the issuing thread."""
    state_header = ROOT / "core" / "KV_Storage" / "compressed_state_host_manager.h"
    for header in (HOST_VIEW, state_header):
        source = header.read_text()
        assert "DeviceBuffer" not in source, header.name
        assert "cudaMalloc(" not in source, header.name
        assert "cudaFree(" not in source, header.name
        assert "pinned_memory(true)" in source, header.name

    view = HOST_VIEW.read_text()
    # two h2d layer loads and the batched decode append
    assert view.count("auto pointer_slots = PinnedPointerSlots(") == 3
    assert view.count("pointer_slots = std::move(pointer_slots)") == 3
    start = view.index("    KVAsyncTask AsyncAppendDecodeKVToHostBatchedKernel(")
    method = view[start:view.index("return LaunchAsyncTask([this", start) + 1]
    assert "PinnedPointerSlots(" in method
    state = state_header.read_text()
    assert state.count("pointer_slots = std::move(pointer_slots)") == 1
