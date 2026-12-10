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


@pytest.mark.parametrize("failure", [None, "returned", "raised"])
def test_retired_offload_retains_only_failed_sources_and_tasks(failure):
    class Task(Future):
        def exception(self, timeout=0):
            error = super().exception(timeout=timeout)
            if failure == "raised" and error is not None:
                raise error
            return error

    channel = DecodeRoundAsyncChannel()
    sources = [Tensor(), Tensor()]
    refs = [weakref.ref(source) for source in sources]
    tasks = [Task(), Task()]
    for task in tasks:
        task.native_resource = Tensor()
    task_refs = [weakref.ref(task) for task in tasks]
    native_refs = [weakref.ref(task.native_resource) for task in tasks]
    channel.record_offload_events(
        step_id=0, batch_key=(1,), row_epochs=(2,),
        primary_event=SimpleNamespace(query=lambda: True),
        tasks=tasks, keepalive_tensors=(*sources, None),
    )
    if failure is not None:
        tasks[0].set_exception(RuntimeError("offload failed"))
    else:
        tasks[0].set_result(None)
    tasks[1].set_result(None)
    del sources, tasks, task
    retired = channel.poll_retired_offloads()
    assert len(retired) == 1 and retired[0].task_count == 2
    assert not channel.has_pending_offload_slots()
    gc.collect()
    if failure is not None:
        assert all(ref() is not None for ref in refs + task_refs + native_refs)
        assert len(channel.failed_offload_keepalives) == len(refs + task_refs)
        assert all(held is ref() for held, ref in zip(
            channel.failed_offload_keepalives, refs + task_refs,
        ))
        assert all(task_ref().native_resource is native_ref()
                   for task_ref, native_ref in zip(task_refs, native_refs))
        assert channel.take_deferred_wait_errors() == ("offload step 0: offload failed",)
        assert channel.needs_shutdown_quiesce()
        with pytest.raises(RuntimeError):
            channel.reset_round()
        gc.collect()
        assert all(ref() is not None for ref in refs + task_refs + native_refs)
    else:
        assert all(ref() is None for ref in refs + task_refs + native_refs)
        assert channel.failed_offload_keepalives == ()
        assert not channel.needs_shutdown_quiesce()
        channel.reset_round()


@pytest.mark.parametrize("failed", [False, True])
def test_append_sources_and_native_tasks_survive_clear_only_on_failure(failed):
    channel = DecodeRoundAsyncChannel()
    source = Tensor()
    ref = weakref.ref(source)
    tasks = [Future(), Future()]
    for task in tasks:
        task.native_resource = Tensor()
        channel.record_kv_append(task)
    task_refs = [weakref.ref(task) for task in tasks]
    native_refs = [weakref.ref(task.native_resource) for task in tasks]
    channel.record_kv_append(None, source, None)
    del source, task, tasks
    if failed:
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
    if not failed:
        assert all(ref() is None for ref in [ref, *task_refs, *native_refs])
        assert channel.failed_offload_keepalives == ()
        channel.reset_round()
        return
    assert ref() is not None
    assert channel.failed_offload_keepalives[0] is ref()
    assert len(channel.failed_offload_keepalives) == 3
    assert all(held is task_ref() for held, task_ref in zip(
        channel.failed_offload_keepalives[1:], task_refs,
    ))
    assert all(task_ref().native_resource is native_ref()
               for task_ref, native_ref in zip(task_refs, native_refs))
    assert channel.needs_shutdown_quiesce()
    with pytest.raises(RuntimeError, match="failed offload keepalives"):
        channel.reset_round()
    gc.collect()
    assert all(ref() is not None for ref in [ref, *task_refs, *native_refs])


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


def test_all_native_async_copies_track_resources_and_arm_before_enqueue():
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
    owned_resources = (
        ("pointer_slots", "batch"),
        ("prepared_k", "prepared_v", "prepared_scales"),
        ("prepared_k", "prepared_v", "prepared_scales"),
        ("pointer_slots", "entries"),
        ("prepared_k", "prepared_v", "prepared_scales"),
        ("pointer_slots", "k_tensor", "v_tensor"),
    )
    for body, resources in zip(copy_bodies, owned_resources):
        event = "worker_detail::ScopedCudaEvent done_event(logger_);"
        assert body.count(event) == 1
        event_pos = body.index(event)
        assert body.index("OptionalCUDAGuard") < event_pos < body.index("CopyStream(")
        prefix = body[:event_pos]
        assert prefix.count("{") == prefix.count("}")  # outside every loop/branch
        guard = "worker_detail::CopyStreamDrainGuard drain_guard(cuda_stream);"
        assert body.count(guard) == 1
        guard_pos = body.index(guard)
        prefix = body[:guard_pos]
        assert prefix.count("{") == prefix.count("}")
        arm = body.index("drain_guard.arm();")
        assert event_pos < guard_pos < arm
        assert "drain_guard.disarm()" not in body
        assert "drain_guard.track(host_mapping);" in body[guard_pos:arm]
        for resource in resources:
            assert (f"drain_guard.track(std::make_shared<decltype({resource})>"
                    f"({resource}));") in re.sub(r"\s+", "", body[guard_pos:arm])
        assert "drain_guard.track(" not in body[arm:]
        copies = list(re.finditer(
            r"\b(cudaMemcpyAsync|EnqueueCopy|LaunchPlanFromPinned|LaunchUvaPageCopyKernel)\s*\(", body,
        ))
        assert copies
        launch_names.update(copy[1] for copy in copies)
        sync = re.search(
            r"this->SynchronizeWithEvent\(cuda_stream,\s*done_event,\s*drain_guard\)", body,
        )
        assert sync is not None
        assert all(arm < copy.start() < sync.start() for copy in copies)
        assert re.fullmatch(
            r"\s*(?:worker_detail::)?",
            body[arm + len("drain_guard.arm();"):copies[0].start()],
        )
    assert {"EnqueueCopy", "LaunchPlanFromPinned", "LaunchUvaPageCopyKernel"} <= launch_names


def test_native_copy_guard_checks_drain_and_retains_resources_on_failure():
    source = _native_source()
    guard = re.search(r"struct CopyStreamDrainGuard\s*\{", source)
    assert guard is not None
    body = _braced_body(source, guard.end() - 1)
    destructor = re.search(r"~CopyStreamDrainGuard\(\) noexcept\s*\{", body)
    assert destructor is not None
    drain = _braced_body(body, destructor.end() - 1)
    assert re.fullmatch(
        r"\s*if \(!armed\) return;\s*"
        r"const cudaError_t err = cudaStreamSynchronize\(stream\);\s*"
        r"if \(err != cudaSuccess\) \{\s*"
        r"RetainUndrainedCopyResources\(std::move\(pin_on_undrained\)\);\s*\}\s*",
        drain,
    )
    assert not re.search(r"\(void\)\s*cudaStreamSynchronize", source)
    assert "std::static_pointer_cast<void>(ptr)" in body
    assert "pin_on_undrained.clear();" in body
    sink = re.search(r"inline void RetainUndrainedCopyResources\([^)]*\)\s*\{", source)
    assert sink is not None
    retained = _braced_body(source, sink.end() - 1)
    assert "static std::mutex mu;" in retained
    assert "new std::vector<std::shared_ptr<void>>()" in retained
    assert retained.index("std::lock_guard<std::mutex> lock(mu);") < retained.index(
        "pinned->push_back(std::move(res));"
    )


def test_native_event_sync_disarms_only_after_both_checks_succeed():
    source = _native_source()
    signature = re.search(
        r"void SynchronizeWithEvent\(\s*cudaStream_t stream,\s*"
        r"worker_detail::ScopedCudaEvent& event,\s*"
        r"worker_detail::CopyStreamDrainGuard& drain_guard\) const\s*\{", source,
    )
    assert signature is not None
    body = _braced_body(source, signature.end() - 1)
    assert "ScopedCudaEvent" not in body  # creation belongs before enqueue
    assert re.fullmatch(
        r"\s*CUDA_CHECK\(cudaEventRecord\(event.get\(\), stream\)\);\s*"
        r"CUDA_CHECK\(cudaEventSynchronize\(event.get\(\)\)\);\s*"
        r"drain_guard.disarm\(\);\s*", body,
    )


def test_native_host_mapping_and_registration_share_the_copy_lifetime():
    source = _native_source()
    assert source.count("host_mapping = pinned_mapping_") == 6
    assert source.count("drain_guard.track(host_mapping);") == 6
    mapping = re.search(r"struct PinnedHostMapping\s*\{", source)
    assert mapping is not None
    body = _braced_body(source, mapping.end() - 1)
    assert "std::shared_ptr<HostPagedKVBackend> backend;" in body
    assert "UnregisterPinnedRange(segments.back(), device_index, logger);" in body
    assert body.index("UnregisterPinnedRange(") < body.index("segments.pop_back();")
    assert "RetainUndrainedCopyResources({backend});" in body
    unregister = re.search(r"void UnregisterPinnedMemory\(\)\s*\{", source)
    assert unregister is not None
    body = _braced_body(source, unregister.end() - 1)
    assert "if (pinned_mapping_ && pinned_mapping_.use_count() == 1)" in body
    assert body.index("pinned_mapping_->Unregister();") < body.index("pinned_mapping_.reset();")
    assert "pinned_mapping_.reset();" in body
    assert "UnregisterPinnedRange(" not in body
