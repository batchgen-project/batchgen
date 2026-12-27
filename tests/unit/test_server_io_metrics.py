"""Exercise the scheduler against the real batch store without worker imports."""

import asyncio
import errno
import json
import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests.test_batch_request_counts import _Server, io


@pytest.fixture
def scheduler(tmp_path):
    # On Python 3.9 asyncio.Queue binds to the current loop at construction.
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        server = _Server(tmp_path)
    finally:
        asyncio.set_event_loop(None)
        loop.close()
    server.create("b", {"c": "prompt"})
    server.incremental.mkdir()
    sched = server.scheduler
    sched._scheduling_pool.register_batch("b", 1)
    sched._pool_request_meta["b"] = {"r": {"custom_id": "c"}}
    return sched


def source(sched):
    return Path(sched.server_args.incremental_output_dir) / "b.jsonl"


def complete(sched):
    sched._scheduling_pool.get_batch_tracker("b").completed_requests = 1
    sched._append_pool_result_item("b", "r", {"value": 1})


@pytest.mark.parametrize("cross_device", [False, True])
def test_publish_both(scheduler, monkeypatch, cross_device):
    complete(scheduler)
    replacements = []
    if cross_device:
        monkeypatch.setattr(os, "link", Mock(side_effect=OSError(errno.EXDEV, "cross")))
        replace = os.replace

        def track(src, dst):
            if Path(dst).parent in (scheduler.storage.files_dir, scheduler.storage.output_dir):
                assert Path(src).parent == Path(dst).parent
                replacements.append(dst)
            replace(src, dst)

        monkeypatch.setattr(os, "replace", track)
    scheduler._finalize_batch_output("b", [])
    batch = scheduler.storage.load_batch("b")
    assert batch.status == io.BatchStatus.COMPLETED
    api = scheduler.storage.files_dir / batch.output_file_id
    output = scheduler.storage.output_dir / f"{batch.output_file_id}.jsonl"
    for target in (api, output):
        assert target.samefile(source(scheduler)) == (not cross_device)
        assert target.read_bytes() == source(scheduler).read_bytes()
    assert replacements == ([api, output] if cross_device else [])


@pytest.mark.parametrize("failure", ["second", "metadata", "status"])
def test_rollback_and_retry(scheduler, monkeypatch, failure):
    complete(scheduler)
    storage = scheduler.storage
    with monkeypatch.context() as patch:
        if failure == "second":
            link = os.link

            def fail_second(src, dst):
                if dst.parent == storage.output_dir:
                    raise OSError(errno.EXDEV, "cross")
                link(src, dst)

            patch.setattr(os, "link", fail_second)
            patch.setattr(os, "replace", Mock(side_effect=OSError("cannot publish")))
        else:
            patch.setattr(storage, "save_metadata" if failure == "metadata"
                          else "update_batch_status", Mock(side_effect=OSError("disk full")))
        with pytest.raises(OSError):
            scheduler._finalize_batch_output("b", [])
    assert not list(storage.output_dir.iterdir())
    assert [p.name for p in storage.files_dir.iterdir()] == ["file-b"]
    assert [p.name for p in storage.files_meta_dir.iterdir()] == ["file-b.json"]
    assert storage.load_batch("b").status != io.BatchStatus.COMPLETED
    assert json.loads(source(scheduler).read_text()) == {"value": 1}
    scheduler._finalize_batch_output("b", [])
    assert storage.load_batch("b").status == io.BatchStatus.COMPLETED


def test_buffering(scheduler):
    complete(scheduler)
    writer = scheduler._result_writers["b"]
    scheduler._append_pool_result_item("b", "s", {"value": 2})
    assert scheduler._result_writers["b"] is writer
    assert len(source(scheduler).read_text().splitlines()) == 1
    scheduler._finalize_batch_output("b", [])
    assert writer.closed
    assert len(source(scheduler).read_text().splitlines()) == 2


@pytest.mark.parametrize("outcome", ["complete", "error", "removed", "timeout", "write", "flush"])
def test_event_driven_wait(scheduler, outcome):
    async def run():
        scheduler._batch_timeout = 0.01 if outcome == "timeout" else 20
        waiter = asyncio.create_task(scheduler._wait_and_finalize_batch("b", []))
        await asyncio.sleep(0)
        assert "b" in scheduler._result_events
        if outcome == "removed":
            await asyncio.to_thread(scheduler._discard_failed_batch, "b", "removed")
        elif outcome == "error":
            scheduler._scheduling_pool.get_batch_tracker("b").error = "worker fatal"
            await asyncio.to_thread(scheduler._wake_result_waiter, "b")
        elif outcome != "timeout":
            if outcome in ("write", "flush"):
                writer = Mock()
                writer.write.side_effect = len
                getattr(writer, outcome).side_effect = OSError("disk full")
                scheduler._result_writers = {"b": writer}
            await asyncio.to_thread(
                scheduler._record_pool_result, "b", "r", {"error": {"message": "bad"}}
            )
        await asyncio.wait_for(waiter, 0.4)
        assert not scheduler._result_events

    asyncio.run(run())
    batch = scheduler.storage.load_batch("b")
    if outcome == "complete":
        assert batch.status == io.BatchStatus.COMPLETED
    else:
        assert batch.status == io.BatchStatus.FAILED
        assert not list(scheduler.storage.output_dir.iterdir())
        if outcome in ("write", "flush"):
            assert "disk full" in batch.error
