"""Failed DMA sources stay owned after retirement and native event errors drain."""

import gc
import re
import weakref
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest

from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel


class Tensor:
    """Weak-referenceable stand-in that must never be compared by value."""

    def __eq__(self, other):
        raise AssertionError("keepalives must use object identity")


@pytest.mark.parametrize("failed", [False, True])
def test_retired_offload_retains_only_failed_sources(failed):
    channel = DecodeRoundAsyncChannel()
    sources = [Tensor(), Tensor()]
    refs = [weakref.ref(source) for source in sources]
    task = Future()
    channel.record_offload_events(
        step_id=0, batch_key=(1,), row_epochs=(2,),
        primary_event=SimpleNamespace(query=lambda: True),
        tasks=(task,), keepalive_tensors=(*sources, None),
    )
    if failed:
        task.set_exception(RuntimeError("offload failed"))
    else:
        task.set_result(None)
    del sources, task
    retired = channel.poll_retired_offloads()
    assert len(retired) == 1 and retired[0].task_count == 1
    assert not channel.has_pending_offload_slots()
    gc.collect()
    if failed:
        assert all(ref() is not None for ref in refs)
        assert len(channel.failed_offload_keepalives) == len(refs)
        assert all(held is ref() for held, ref in zip(channel.failed_offload_keepalives, refs))
        assert channel.take_deferred_wait_errors() == ("offload step 0: offload failed",)
        assert channel.needs_shutdown_quiesce()
        with pytest.raises(RuntimeError):
            channel.reset_round()
        gc.collect()
        assert all(ref() is not None for ref in refs)
    else:
        assert all(ref() is None for ref in refs)
        assert channel.failed_offload_keepalives == ()
        assert not channel.needs_shutdown_quiesce()
        channel.reset_round()


def test_failed_append_keepalives_survive_clear_and_refuse_reset():
    channel = DecodeRoundAsyncChannel()
    source = Tensor()
    ref = weakref.ref(source)
    channel.record_kv_append(object(), source, None)
    del source
    assert channel.retain_failed_kv_append_keepalives() == 1
    snapshot = channel.failed_offload_keepalives
    assert isinstance(snapshot, tuple)
    with pytest.raises(AttributeError):
        channel.failed_offload_keepalives = ()
    del snapshot
    channel.clear_pending_kv_appends()
    assert channel.retain_failed_kv_append_keepalives() == 0
    assert not channel.has_pending_kv_appends()
    assert not channel.deferred_kv_append_wait_errors
    assert not channel.failed_offload_epochs
    gc.collect()
    assert ref() is not None
    assert channel.failed_offload_keepalives[0] is ref()
    assert channel.needs_shutdown_quiesce()
    with pytest.raises(RuntimeError, match="failed offload keepalives"):
        channel.reset_round()
    gc.collect()
    assert ref() is not None


def test_deferred_errors_alone_refuse_reset():
    channel = DecodeRoundAsyncChannel()
    channel.record_deferred_wait_errors(["append failed"])
    with pytest.raises(RuntimeError, match="deferred KV append errors"):
        channel.reset_round()
    assert channel.take_deferred_wait_errors() == ("append failed",)
    channel.reset_round()


NATIVE_HEADER = Path(__file__).resolve().parents[2] / "core/KV_Storage/host_paged_kv_worker_view.h"


def _native_source():
    # Ignore comments and string literals when checking C++ scopes and calls.
    return re.sub(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"',
                  lambda match: " " * len(match[0]), NATIVE_HEADER.read_text(), flags=re.S)


def _braced_body(source, start):
    assert source[start] == "{"
    depth = 0
    for end in range(start, len(source)):
        depth += (source[end] == "{") - (source[end] == "}")
        if depth == 0:
            return source[start + 1:end]
    raise AssertionError("unclosed C++ scope")


def test_all_native_async_copies_allocate_completion_event_before_enqueue():
    source = _native_source()
    copy_bodies = []
    for launch in re.finditer(r"return LaunchAsyncTask\s*\(\s*\[", source):
        body_start = re.search(r"\]\s*(?:\(\)\s*)?(?:mutable\s*)?\{", source[launch.end():])
        assert body_start is not None
        body = _braced_body(source, launch.end() + body_start.end() - 1)
        if "CopyStream(" in body:
            copy_bodies.append(body)
    assert len(copy_bodies) == 6
    assert len(re.findall(r"\bSynchronizeWithEvent\s*\(", source)) == 7
    launch_names = set()
    for body in copy_bodies:
        event = "worker_detail::ScopedCudaEvent done_event(logger_);"
        assert body.count(event) == 1
        event_pos = body.index(event)
        assert body.index("OptionalCUDAGuard") < event_pos < body.index("CopyStream(")
        prefix = body[:event_pos]
        assert prefix.count("{") == prefix.count("}")  # outside every loop/branch
        copies = list(re.finditer(
            r"\b(cudaMemcpyAsync|EnqueueCopy|LaunchPlanFromPinned|LaunchUvaPageCopyKernel)\s*\(", body,
        ))
        assert copies
        launch_names.update(copy[1] for copy in copies)
        sync = re.search(r"this->SynchronizeWithEvent\(cuda_stream,\s*done_event\)", body)
        assert sync is not None
        assert all(event_pos < copy.start() < sync.start() for copy in copies)
    assert {"EnqueueCopy", "LaunchPlanFromPinned", "LaunchUvaPageCopyKernel"} <= launch_names


def test_native_event_errors_drain_copy_stream_before_throwing():
    source = _native_source()
    signature = re.search(
        r"void SynchronizeWithEvent\(\s*cudaStream_t stream,\s*"
        r"worker_detail::ScopedCudaEvent& event\) const\s*\{", source,
    )
    assert signature is not None
    body = _braced_body(source, signature.end() - 1)
    assert "ScopedCudaEvent" not in body  # creation belongs before enqueue
    end_of_previous_check = -1
    for name, call in (("rec_err", "cudaEventRecord(event.get(), stream)"),
                       ("sync_err", "cudaEventSynchronize(event.get())")):
        assignment = body.index(f"cudaError_t {name} = {call};")
        failure = re.search(rf"if\s*\({name} != cudaSuccess\)\s*\{{", body)
        assert failure is not None
        assert end_of_previous_check < assignment < failure.start()
        block = _braced_body(body, failure.end() - 1)
        assert block.index("(void)cudaStreamSynchronize(stream);") < block.index(f"CUDA_CHECK({name});")
        end_of_previous_check = failure.end() + len(block)
