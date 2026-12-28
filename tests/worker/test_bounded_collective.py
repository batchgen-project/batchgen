"""Deterministic CPU transport and CUDA-event regressions for bounded waits."""
import json
import pickle
import queue
import time
from datetime import timedelta
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from batchgen.worker import bounded_collective as bc


@pytest.fixture
def transport(monkeypatch):
    dist = NS(is_initialized=Mock(return_value=True), get_world_size=Mock(return_value=2),
              get_backend=Mock(return_value="gloo"), all_gather=Mock(), broadcast=Mock(),
              barrier=Mock(), all_reduce=Mock())
    monkeypatch.setattr(bc, "dist", dist)
    monkeypatch.setattr(bc, "time", NS(sleep=Mock()))
    return dist


@pytest.fixture
def cuda(monkeypatch):
    stream = object()
    event = NS(record=Mock(), query=Mock(return_value=True))
    api = NS(Event=Mock(return_value=event), current_stream=Mock(return_value=stream),
             is_available=lambda: False)
    monkeypatch.setattr(bc, "torch", NS(cuda=api, tensor=torch.tensor, zeros=torch.zeros,
                                       empty_like=torch.empty_like, int64=torch.int64, uint8=torch.uint8))
    monkeypatch.setattr(bc, "time", NS(sleep=Mock()))
    transfers = []
    real_to = torch.Tensor.to

    def transfer(tensor, device, **kwargs):
        transfers.append((str(device), kwargs))
        return real_to(tensor, "cpu", **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", transfer)
    return NS(event=event, api=api, stream=stream, transfers=transfers)


def done_work():
    return NS(is_completed=Mock(return_value=True), wait=Mock(return_value=True))


def _gloo_work_rank(rank, store_path):
    dist = torch.distributed
    store = dist.FileStore(store_path, 2)
    # Keep interpreter startup outside the short collective timeout.
    store.set(f"ready/{rank}", "1")
    store.wait([f"ready/{1 - rank}"], timedelta(seconds=15))
    dist.init_process_group("gloo", store=store, rank=rank, world_size=2,
                            timeout=timedelta(milliseconds=300))
    try:
        value = torch.tensor([rank + 1])
        work = dist.all_reduce(value, async_op=True)
        work.wait()
        assert isinstance(work, dist.Work) and work.is_completed()
        assert bc.check_dist_work_error(work) is True
        assert bc.poll_dist_work_bounded(work, comm_device="cpu", probe=None)
        assert value.item() == 3

        if rank == 1:
            store.wait(["second reduction submitted"], timedelta(seconds=2))
            return  # Leave the group without participating in the second reduction.
        work = dist.all_reduce(value, async_op=True)
        store.set("second reduction submitted", "1")
        deadline = time.monotonic() + 2
        while not work.is_completed():
            assert time.monotonic() < deadline, "failed Gloo Work never completed"
            time.sleep(0.001)
        with pytest.raises(RuntimeError) as caught:
            bc.check_dist_work_error(work)
        with pytest.raises(RuntimeError) as backend:
            work.wait()
        assert type(caught.value) is type(backend.value)
        assert str(caught.value) == str(backend.value)
    finally:
        dist.destroy_process_group()


def test_real_gloo_work_success_and_peer_failure(tmp_path):
    # Fresh interpreters isolate both default process groups from pytest.
    torch.multiprocessing.spawn(_gloo_work_rank, args=(str(tmp_path / "store"),), nprocs=2)


@pytest.fixture
def work_nccl_29():
    return NS(
        is_completed=Mock(return_value=True),
        wait=Mock(return_value=True),
        block_current_stream=Mock(),
        is_success=Mock(side_effect=NotImplementedError("WorkNCCL::isSuccess() is deprecated")),
        exception=Mock(side_effect=TypeError(
            "Unable to convert function return value to a Python type! ... -> std::exception_ptr")),
    )


@pytest.mark.parametrize("completed", [False, True])
def test_work_nccl_29_wait_only_after_completion(work_nccl_29, completed):
    work = work_nccl_29
    work.is_completed.return_value = completed
    assert bc.check_dist_work_error(work) is completed
    if completed:
        work.wait.assert_called_once_with()
    else:
        work.wait.assert_not_called()
    work.is_success.assert_not_called()
    work.exception.assert_not_called()


@pytest.mark.parametrize("error", [RuntimeError("NCCL peer aborted"), TypeError("wait body failed")])
def test_work_nccl_29_propagates_wait_error(work_nccl_29, error):
    work = work_nccl_29
    work.wait.side_effect = error
    with pytest.raises(type(error)) as caught:
        bc.check_dist_work_error(work)
    assert caught.value is error
    work.wait.assert_called_once_with()
    work.is_success.assert_not_called()
    work.exception.assert_not_called()


def test_completed_work_requires_wait():
    with pytest.raises(RuntimeError, match=r"^distributed Work handle does not support wait\(\)$"):
        bc.check_dist_work_error(NS(is_completed=lambda: True))


def test_work_nccl_29_bounded_poll_verifies_once(cuda, work_nccl_29):
    cuda.event.query.side_effect = [False, False, True]
    assert bc.poll_dist_work_bounded(work_nccl_29, comm_device="cuda:3", probe=None) is True
    assert cuda.event.query.call_count == 3
    work_nccl_29.block_current_stream.assert_called_once_with()
    work_nccl_29.wait.assert_called_once_with()
    work_nccl_29.is_success.assert_not_called()
    work_nccl_29.exception.assert_not_called()


def test_wait_probe_shutdown_precedes_deadline():
    assert bc.make_wait_probe("phase") is None
    deadline = Mock()
    assert bc.make_wait_probe("phase", deadline_check=deadline, shutdown_probe=lambda: True)()
    deadline.assert_not_called()
    assert not bc.make_wait_probe("phase", deadline_check=deadline)()
    deadline.assert_called_once_with("phase")
    deadline.side_effect = TimeoutError("deadline")
    with pytest.raises(TimeoutError, match="deadline"):
        bc.make_wait_probe("phase", deadline_check=deadline)()


@pytest.mark.parametrize("abort", [None, "shutdown", "deadline"])
@pytest.mark.parametrize("stream_arg", ["omitted", "none", "custom"])
def test_stream_drain_polls_without_synchronize(cuda, abort, stream_arg):
    custom_stream = object()
    kwargs = {} if stream_arg == "omitted" else dict(stream=custom_stream if stream_arg == "custom" else None)
    cuda.event.query.side_effect = [False, True]
    def probe():
        if cuda.event.query.called and abort:
            if abort == "deadline":
                raise TimeoutError("stream deadline")
            return True
        return False
    if abort == "deadline":
        with pytest.raises(TimeoutError, match="stream deadline"):
            bc.drain_cuda_stream_bounded("cuda:3", probe=probe, **kwargs)
    else:
        assert bc.drain_cuda_stream_bounded("cuda:3", probe=probe, **kwargs) is (abort is None)
    cuda.event.record.assert_called_once_with(custom_stream if stream_arg == "custom" else cuda.stream)
    if stream_arg == "custom":
        cuda.api.current_stream.assert_not_called()
    else:
        cuda.api.current_stream.assert_called_once_with("cuda:3")


@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("abort", ["shutdown", "deadline"])
def test_stream_drain_pre_entry_abort_does_not_record(cuda, custom, abort):
    probe = Mock(return_value=True, side_effect=TimeoutError("deadline") if abort == "deadline" else None)
    kwargs = dict(probe=probe, stream=object() if custom else None)
    if abort == "deadline":
        with pytest.raises(TimeoutError, match="deadline"):
            bc.drain_cuda_stream_bounded("cuda:3", **kwargs)
    else:
        assert bc.drain_cuda_stream_bounded("cuda:3", **kwargs) is False
    cuda.api.Event.assert_not_called()
    cuda.api.current_stream.assert_not_called()
    cuda.event.record.assert_not_called()


@pytest.mark.parametrize("ready", [False, True])
def test_nccl_work_error_raises_during_or_after_event(cuda, ready):
    cuda.event.query.return_value = ready
    error = RuntimeError("NCCL peer failed")
    work = done_work()
    work.block_current_stream = Mock()
    work.wait.side_effect = error
    probe = Mock(side_effect=AssertionError("must surface Work error first"))
    with pytest.raises(RuntimeError) as caught:
        bc.poll_dist_work_bounded(work, comm_device="cuda:3", probe=probe)
    assert caught.value is error
    work.block_current_stream.assert_called_once_with()
    work.wait.assert_called_once_with()
    probe.assert_not_called()


@pytest.mark.parametrize("device", ["cpu", "cuda:3"])
@pytest.mark.parametrize("abort", [None, "shutdown", "deadline"])
def test_work_without_stream_block_polls_before_wait(cuda, device, abort):
    work = done_work()
    work.is_completed.side_effect = lambda: work.is_completed.call_count > 2
    def probe():
        if abort == "deadline":
            raise TimeoutError("work deadline")
        return abort == "shutdown"
    if abort == "deadline":
        with pytest.raises(TimeoutError):
            bc.poll_dist_work_bounded(work, comm_device=device, probe=probe)
    else:
        assert bc.poll_dist_work_bounded(work, comm_device=device, probe=probe) is (abort is None)
    if abort:
        work.wait.assert_not_called()
    else:
        work.wait.assert_called_once_with()


def test_missing_work_fails_loudly():
    with pytest.raises(RuntimeError, match="no Work handle"):
        bc.poll_dist_work_bounded(None, comm_device="cpu", probe=lambda: False)


@pytest.mark.parametrize("initialized,size", [(False, 2), (True, 0), (True, 1)])
@pytest.mark.parametrize("device", ["cpu", "cuda:3"])
@pytest.mark.parametrize("abort", [None, False, "shutdown", "deadline"])
def test_barrier_skips_without_peers_but_honors_probe(transport, cuda, initialized, size, device, abort):
    transport.is_initialized.return_value = initialized
    transport.get_world_size.return_value = size
    probe = None if abort is None else Mock(return_value=abort == "shutdown")
    group = object()
    if abort == "deadline":
        error = TimeoutError("barrier deadline")
        probe.side_effect = error
        with pytest.raises(TimeoutError, match="^barrier deadline$") as caught:
            bc.bounded_barrier(device=device, probe=probe, group=group)
        assert caught.value is error
    else:
        assert bc.bounded_barrier(device=device, probe=probe, group=group) is (abort != "shutdown")
    if probe is not None:
        probe.assert_called_once_with()
    if initialized:
        transport.get_world_size.assert_called_once_with(group)
    else:
        transport.get_world_size.assert_not_called()
    transport.barrier.assert_not_called()
    transport.get_backend.assert_not_called()
    cuda.api.Event.assert_not_called()


@pytest.mark.parametrize("kind", ["barrier", "all_reduce", "all_gather"])
@pytest.mark.parametrize("abort", [None, "shutdown", "deadline"])
def test_tensor_collectives_use_async_group_and_bounded_poll(transport, kind, abort):
    group, op = object(), object()
    work = done_work()
    work.is_completed.return_value = abort is None
    getattr(transport, kind).return_value = work
    tensor = torch.tensor([7])
    outputs = [torch.empty_like(tensor) for _ in range(2)]
    def probe():
        if getattr(transport, kind).called:
            if abort == "deadline":
                raise TimeoutError("collective deadline")
            return abort == "shutdown"
        return False
    def run():
        if kind == "barrier":
            return bc.bounded_barrier(device="cpu", probe=probe, group=group)
        if kind == "all_reduce":
            return bc.bounded_all_reduce(tensor, op=op, probe=probe, group=group)
        return bc.bounded_all_gather(outputs, tensor, probe=probe, group=group)
    if abort == "deadline":
        with pytest.raises(TimeoutError):
            run()
    else:
        assert run() is (abort is None)
    assert getattr(transport, kind).call_args.kwargs == (
        dict(group=group, async_op=True) | (dict(op=op) if kind == "all_reduce" else {}))
    if abort:
        work.wait.assert_not_called()
    else:
        work.wait.assert_called_once_with()


@pytest.mark.parametrize("kind", ["barrier", "all_reduce", "all_gather", "object", "broadcast"])
def test_stalled_stream_aborts_before_collective_or_h2d(transport, cuda, kind):
    transport.get_backend.return_value = "nccl"
    cuda.event.query.return_value = False
    def probe():
        if cuda.event.query.called:
            raise TimeoutError("stalled stream")
        return False
    tensor = NS(device="cuda:3")
    with pytest.raises(TimeoutError, match="stalled stream"):
        if kind == "barrier":
            bc.bounded_barrier(device="cuda:3", probe=probe)
        elif kind == "all_reduce":
            bc.bounded_all_reduce(tensor, op=object(), probe=probe)
        elif kind == "all_gather":
            bc.bounded_all_gather([], tensor, probe=probe)
        elif kind == "object":
            bc.bounded_all_gather_object(None, world_size=2, device="cuda:3", probe=probe)
        else:
            bc.bounded_broadcast_object_list([None], rank=0, device="cuda:3", probe=probe)
    for operation in (transport.all_gather, transport.broadcast, transport.barrier, transport.all_reduce):
        operation.assert_not_called()
    assert cuda.transfers == []


@pytest.mark.parametrize("serializer", ["pickle", "json"])
@pytest.mark.parametrize("objects", [[None, None], [None, {"error": "远端失败"}], [{"n": 2**53+17}, None]])
def test_object_gather_exact_shapes_padding_and_roundtrip(transport, serializer, objects):
    encode = pickle.dumps if serializer == "pickle" else lambda x: json.dumps(x).encode("utf-8")
    encoded = [b"" if obj is None else encode(obj) for obj in objects]
    group = object()
    calls = []
    def gather(outputs, local, **kwargs):
        assert kwargs == dict(group=group, async_op=True)
        header = not calls
        calls.append(local.clone())
        assert local.dtype == (torch.int64 if header else torch.uint8)
        assert local.shape == ((1,) if header else (max(map(len, encoded)),))
        assert all(out.shape == local.shape and out.dtype == local.dtype for out in outputs)
        if not header:
            assert local.tolist() == list(encoded[0]) + [0] * (local.numel()-len(encoded[0]))
        work = done_work()
        def publish():
            for out, data in zip(outputs, encoded):
                out.zero_()
                if header:
                    out[0] = len(data)
                elif data:
                    out[:len(data)] = torch.tensor(list(data), dtype=torch.uint8)
        work.wait.side_effect = publish
        return work
    transport.all_gather.side_effect = gather
    assert bc.bounded_all_gather_object(objects[0], world_size=2, device="cpu", probe=lambda: False,
                                        group=group, serializer=serializer) == (True, objects)
    assert len(calls) == (1 if all(obj is None for obj in objects) else 2)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("stalled_phase", [None, 1, 2])
def test_broadcast_two_phase_inplace_update_only_on_success(transport, rank, stalled_phase):
    wanted = [{"n": 2**53 + 17, "message": "完成"}, None]
    payload = pickle.dumps(wanted)
    values = wanted.copy() if rank == 0 else ["unchanged"]
    before = values.copy()
    group = object()
    calls = []
    def broadcast(tensor, **kwargs):
        assert kwargs == dict(src=0, group=group, async_op=True)
        calls.append(tensor.clone())
        phase = len(calls)
        assert tensor.dtype == (torch.int64 if phase == 1 else torch.uint8)
        assert tensor.shape == ((1,) if phase == 1 else (len(payload),))
        work = done_work()
        work.is_completed.return_value = phase != stalled_phase
        def publish():
            if phase == 1:
                tensor[0] = len(payload)
            else:
                tensor[:] = torch.tensor(list(payload), dtype=torch.uint8)
        work.wait.side_effect = publish
        return work
    transport.broadcast.side_effect = broadcast
    probe = lambda: stalled_phase is not None and len(calls) == stalled_phase
    assert bc.bounded_broadcast_object_list(values, rank=rank, device="cpu", probe=probe, group=group) is (stalled_phase is None)
    assert values == (wanted if stalled_phase is None else before)
    assert len(calls) == (stalled_phase or 2)


@pytest.mark.parametrize("phase", [1, 2])
def test_object_gather_aborts_each_phase(transport, phase):
    calls = []
    def gather(outputs, local, **kwargs):
        calls.append(local)
        for out in outputs:
            out.fill_(8)
        work = done_work()
        work.is_completed.return_value = len(calls) != phase
        return work
    transport.all_gather.side_effect = gather
    assert bc.bounded_all_gather_object(None, world_size=2, device="cpu",
                                        probe=lambda: len(calls) == phase) == (False, [])
    assert len(calls) == phase


def load_engine_method(file, owner, name, **values):
    """Execute the unchanged method body without importing native initializers."""
    import ast
    from pathlib import Path
    source = Path(__file__).resolve().parents[2] / 'batchgen/worker' / file
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner)
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    namespace = dict(vars(bc)) | dict(torch=torch, BATCHGEN_MULTI_BATCH_DIAG=False) | values
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, node], type_ignores=[])),
                 str(source), 'exec'), namespace)
    return namespace[name]


@pytest.mark.parametrize("method", ["_host_capacity_due_all_ranks", "_integrate_pending_async_load",
                                    "_put_sequences_on_hold"])
@pytest.mark.parametrize("abort", [None, "deadline", "shutdown"])
def test_post_boundary_kv_collectives(transport, method, abort):
    import logging
    transport.ReduceOp = NS(MAX=object())
    work = done_work()
    work.is_completed.return_value = abort is None
    transport.barrier.return_value = work
    transport.all_reduce.return_value = work
    run = load_engine_method("kv_capacity_engine.py", "KVCapacityEngine", method,
                             logging=logging, SeqEvent=NS(ON_HOLD=object()),
                             StatusEdge=NS(CAPACITY_HOLD=object()),
                             SequenceStatus=NS(ON_HOLD=object()),
                             Transition=lambda *args: args, TransitionPlan=lambda *args: args,
                             apply_or_raise=Mock())
    sequence = NS(release_gpu_pages=Mock(), log_event=Mock())
    ctx = NS(facts=NS(device="cpu", world_size=2, rank=0), gpu_kv=None,
             lifecycle_observer=None, sched=NS(pool=NS(get_sequence=lambda uuid: sequence)))
    metadata = Mock()
    finalize = Mock(return_value=(["loaded"], [0]))
    engine = NS(_host_capacity_due_local=Mock(return_value=True))
    def deadline(where):
        if abort == "deadline" and (transport.barrier.called or transport.all_reduce.called):
            raise TimeoutError(where)
    hooks = dict(deadline_check=deadline, shutdown_probe=lambda: abort == "shutdown" and
                 (transport.barrier.called or transport.all_reduce.called))
    def invoke():
        if method == "_host_capacity_due_all_ranks":
            return run(engine, ctx, [0], _is_sequence_completed=Mock(), **hooks)
        if method == "_put_sequences_on_hold":
            return run(engine, ctx, ["row"], _sync_sequence_metadata=metadata, **hooks)
        return run(engine, ctx, None, ["loaded"], [0], [1], [], [], None,
                   _finalize_async_load_minimal=finalize, **hooks)
    if abort:
        with pytest.raises(TimeoutError if abort == "deadline" else bc.BoundedCollectiveShutdown):
            invoke()
        work.wait.assert_not_called()
        finalize.assert_not_called()
    else:
        result = invoke()
        if method == "_host_capacity_due_all_ranks":
            assert result is True
        elif method == "_integrate_pending_async_load":
            assert result == (["loaded"], [0])
    if method == "_put_sequences_on_hold":
        metadata.assert_called_once_with(["row"], **hooks)
    operation = transport.all_reduce if method == "_host_capacity_due_all_ranks" else transport.barrier
    assert operation.call_args.kwargs["async_op"] is True


@pytest.mark.parametrize("abort", [None, "deadline", "shutdown"])
def test_pending_load_task_is_polled_before_barrier(transport, abort):
    run = load_engine_method("kv_capacity_engine.py", "KVCapacityEngine", "_integrate_pending_async_load")
    task = NS(done=Mock(side_effect=[False, True]), result=Mock(), wait=Mock())
    finalize = Mock(return_value=(["loaded"], [0]))
    transport.barrier.return_value = done_work()
    def deadline(where):
        if abort == "deadline":
            raise TimeoutError(where)
    def invoke():
        return run(None, NS(facts=NS(device="cpu")), task, ["loaded"], [0], [1], [], [], None,
                   _finalize_async_load_minimal=finalize, deadline_check=deadline,
                   shutdown_probe=lambda: abort == "shutdown")
    if abort:
        with pytest.raises(TimeoutError if abort == "deadline" else bc.BoundedCollectiveShutdown):
            invoke()
        task.result.assert_not_called()
        transport.barrier.assert_not_called()
        finalize.assert_not_called()
    else:
        assert invoke() == (["loaded"], [0])
        task.result.assert_called_once_with()
        finalize.assert_called_once()
    task.wait.assert_not_called()


@pytest.mark.parametrize("phase", [1, 2, 3, 4])
@pytest.mark.parametrize("abort", [None, "deadline", "shutdown"])
def test_boundary_admission_broadcasts_are_bounded(transport, phase, abort):
    poll = load_engine_method("engine/batchgen_worker.py", "BatchGenWorker", "_poll_admissions", queue_mod=queue)
    received = Mock(return_value=True)
    message = {"type": "admit"}
    q = Mock()
    q.get_nowait.side_effect = [message, queue.Empty]
    worker = NS(rank=0, torch_device="cpu", _worker_lifecycle_engine=NS(shutdown_requested=False, set_shutdown_requested=Mock()),
                _admission_queue=q,
                _QUEUE_MESSAGE_TYPES=("admit", "debug_state"), _take_queue_message=received)
    calls = []
    def broadcast(tensor, **kwargs):
        assert kwargs == dict(src=0, group=None, async_op=True)
        calls.append(tensor)
        work = done_work()
        work.is_completed.return_value = not (abort and len(calls) == phase)
        return work
    transport.broadcast.side_effect = broadcast
    def deadline(where):
        if abort == "deadline" and len(calls) == phase:
            raise TimeoutError(where)
    hooks = dict(deadline_check=deadline,
                 shutdown_probe=lambda: abort == "shutdown" and len(calls) == phase)
    if abort:
        with pytest.raises(TimeoutError if abort == "deadline" else bc.BoundedCollectiveShutdown):
            poll(worker, **hooks)
        received.assert_not_called()
    else:
        assert poll(worker, **hooks) is True
        received.assert_called_once_with(message)
        assert len(calls) == 4


@pytest.mark.parametrize("phase", [1, 2])
@pytest.mark.parametrize("abort", [None, "deadline", "shutdown"])
def test_on_hold_metadata_gather_is_bounded(transport, phase, abort):
    from batchgen.worker.rank_sync_engine import sync_sequence_metadata

    def sync(worker, uuids, **hooks):
        return sync_sequence_metadata(
            uuids, NS(), {}, NS(), 0, 2, device="cpu", collective=transport,
            decode_group_size=lambda: 1, sync_trajectory_metadata=Mock(),
            owns_host_kv=Mock(), owner_reports=lambda states, group_size: {}, **hooks,
        )
    worker = NS()
    calls = []
    def gather(outputs, local, **kwargs):
        assert kwargs == dict(group=None, async_op=True)
        calls.append(local)
        work = done_work()
        work.is_completed.return_value = not (abort and len(calls) == phase)
        work.wait.side_effect = lambda: [out.copy_(local) for out in outputs]
        return work
    transport.all_gather.side_effect = gather
    def deadline(where):
        if abort == "deadline" and len(calls) == phase:
            raise TimeoutError(where)
    hooks = dict(deadline_check=deadline,
                 shutdown_probe=lambda: abort == "shutdown" and len(calls) == phase)
    if abort:
        with pytest.raises(TimeoutError if abort == "deadline" else bc.BoundedCollectiveShutdown):
            sync(worker, ["remote"], **hooks)
    else:
        sync(worker, ["remote"], **hooks)
        assert len(calls) == 2


def test_boundary_executor_passes_wait_hooks_to_completion():
    apply = load_engine_method(
        "admission/boundary_executor.py", "BoundaryExecutor", "apply",
        update_batch_status=Mock(), SequenceStatus=NS(IN_DECODE=object(), COMPLETED=object()),
        StatusEdge=NS(COMPLETION=object()),
    )
    deadline, shutdown = Mock(), Mock(return_value=False)
    gather = Mock(side_effect=TimeoutError("completion deadline"))
    ctx = NS(sched=NS(pool=NS(get_sequences_by_status=lambda status: ["row"])), facts=NS(rank=0))
    decisions = NS(completed_uuids=["row"], host_evicted_uuids=[], onhold_uuids=[])
    with pytest.raises(TimeoutError, match="completion deadline"):
        apply(None, ctx, NS(gather_completed_tokens=gather), decisions, ["row"], [0],
              None, None, {}, 64, NS(), 0, 0, register_async_load=Mock(),
              kv_capacity_engine=NS(), deadline_check=deadline, shutdown_probe=shutdown)
    gather.assert_called_once_with(["row"], deadline_check=deadline, shutdown_probe=shutdown)


@pytest.mark.parametrize('abort', [None, 'deadline', 'shutdown'])
def test_moe_count_sync_uses_bounded_gather_and_retains_exact_counts(transport, abort):
    from batchgen.worker.decode_state import DecodeRuntimeState
    from batchgen.worker.rank_sync_engine import RankSyncEngine
    sync = RankSyncEngine.sync_decode_moe_rank_counts
    state = DecodeRuntimeState()
    work = done_work()
    work.is_completed.return_value = abort is None
    def gather(outputs, local, **kwargs):
        assert kwargs == dict(group=None, async_op=True)
        assert local.tolist() == [1]
        assert all(out.shape == (1,) and out.dtype == torch.int64 for out in outputs)
        work.wait.side_effect = lambda: [out.fill_(n) for out, n in zip(outputs, [1, 4])]
        return work
    transport.all_gather.side_effect = gather
    def deadline(phase):
        if abort == 'deadline' and transport.all_gather.called:
            raise TimeoutError(phase)
    ctx = NS(facts=NS(device='cpu', rank=0, world_size=2), parallel_manager=None)
    kwargs = dict(reason='page_boundary', decode_state=state, deadline_check=deadline,
                  shutdown_probe=lambda: abort == 'shutdown' and transport.all_gather.called)
    if abort:
        with pytest.raises(TimeoutError if abort == 'deadline' else bc.BoundedCollectiveShutdown):
            sync(None, ctx, [0], **kwargs)
        work.wait.assert_not_called()
    else:
        result = sync(None, ctx, [0], **kwargs)
        assert result == state.current_decode_max_rank_batch_size == 4
        assert state.current_decode_rank_token_counts.tolist() == [1, 4]
        assert state.current_decode_local_batch_size == 1


@pytest.mark.parametrize('method,phase', [
    ('_gather_host_kv_stats_by_node', 1), ('_collective_gpu_kv_allocation_preflight', 1),
    ('_collective_host_kv_growth_capacity_ok', 1), ('_collective_host_kv_growth_capacity_ok', 2),
])
@pytest.mark.parametrize('shutdown', [False, True])
def test_transitive_kv_capacity_collectives_are_bounded(transport, method, phase, shutdown):
    import logging
    from batchgen.worker.kv_plan import NodeCapacityReport, verdict_node_capacity
    transport.ReduceOp = NS(MIN=object())
    run = load_engine_method('kv_capacity_engine.py', 'KVCapacityEngine', method,
                             logging=logging, NodeCapacityReport=NodeCapacityReport,
                             verdict_node_capacity=verdict_node_capacity)
    calls = []
    def collective(*args, **kwargs):
        assert kwargs['async_op'] is True and kwargs['group'] is None
        calls.append(args)
        work = done_work()
        work.is_completed.return_value = len(calls) != phase
        if len(args) == 2:
            outputs, local = args
            def publish():
                for i, out in enumerate(outputs):
                    out.copy_(local)
                    if i:
                        out[1] = 0
                        out[2:4] = -1
            work.wait.side_effect = publish
        return work
    transport.all_gather.side_effect = collective
    transport.all_reduce.side_effect = collective
    host_view = NS(get_stats=lambda: NS(num_free_pages=10, num_total_pages=20))
    ctx = NS(facts=NS(device='cpu', world_size=2, rank=0, local_rank=0, enable_prefix_cache=False,
                      rank_ctx=NS(node_id=0, num_nodes=1, node_of=lambda rank: 0)), host_view=host_view)
    args = (host_view,) if method == '_gather_host_kv_stats_by_node' else (
        (1, 10) if method == '_collective_gpu_kv_allocation_preflight' else ([(0, 1)], host_view))
    def deadline(where):
        if not shutdown and len(calls) == phase:
            raise TimeoutError(where)
    with pytest.raises(bc.BoundedCollectiveShutdown if shutdown else TimeoutError):
        run(None, ctx, *args, deadline_check=deadline,
            shutdown_probe=lambda: shutdown and len(calls) == phase)
    assert len(calls) == phase


@pytest.mark.parametrize('phase', ['release', 'growth'])
@pytest.mark.parametrize('shutdown', [False, True])
def test_boundary_executor_bounds_release_barrier_and_growth_consensus(transport, phase, shutdown):
    import time
    transport.ReduceOp = NS(MIN=object())
    apply = load_engine_method(
        'admission/boundary_executor.py', 'BoundaryExecutor', 'apply', time=time,
        IndexManager=NS(get_local_indices_for_uuids=lambda ctx, uuids: [0]),
        _index_request=lambda ctx: ctx,
    )
    stalled = []
    def collective(label):
        stalled[:] = [label == phase]
        work = done_work()
        work.is_completed.return_value = not stalled[0]
        return work
    transport.barrier.side_effect = lambda **kwargs: collective('release')
    transport.all_reduce.side_effect = lambda *args, **kwargs: collective('growth')
    seq = NS(global_idx=0)
    ctx = NS(facts=NS(world_size=2, rank=0, device='cpu', enable_prefix_cache=False,
                      rank_ctx=NS(owns_host_kv=lambda seq: True)),
             sched=NS(pool=NS(get_sequence=lambda uuid: seq)))
    decisions = NS(completed_uuids=[], host_evicted_uuids=[], onhold_uuids=[], active_uuids=['row'],
                   growth_feasible=True, host_growth_uuids=['row'], host_growth_pages=[1])
    kv = NS(_collective_host_kv_growth_capacity_ok=Mock(return_value=True))
    view = NS(grow_pages_for_sequences=Mock())
    def deadline(where):
        if not shutdown and stalled and stalled[0]:
            raise TimeoutError(where)
    hooks = dict(deadline_check=deadline, shutdown_probe=lambda: shutdown and bool(stalled) and stalled[0])
    with pytest.raises(bc.BoundedCollectiveShutdown if shutdown else TimeoutError):
        apply(None, ctx, NS(), decisions, ['row'], [0], None, view, {}, 64, NS(), 0, 0,
              register_async_load=Mock(), kv_capacity_engine=kv, **hooks)
    transport.barrier.assert_called_once_with(group=None, async_op=True)
    if phase == 'release':
        view.grow_pages_for_sequences.assert_not_called()
        transport.all_reduce.assert_not_called()
    else:
        assert kv._collective_host_kv_growth_capacity_ok.call_args.kwargs == hooks
        view.grow_pages_for_sequences.assert_called_once_with([(0, 1)])
        assert transport.all_reduce.call_args.kwargs == dict(op=transport.ReduceOp.MIN, group=None, async_op=True)
