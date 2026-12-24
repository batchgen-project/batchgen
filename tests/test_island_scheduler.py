"""CPU tests for multi-island startup and server-owned admission accounting."""

import asyncio
import queue
from types import SimpleNamespace

import pytest

# The existing CPU loader stubs the GPU-backed imports only.
from tests.test_pool_request_identity import bs


def _scheduler():
    worker = SimpleNamespace(
        num_islands=2,
        response_generation=1,
        response_queue=queue.Queue(),
        request_queues=[queue.Queue(), queue.Queue()],
        record_code_identity=lambda *args: None,
        record_server_config=lambda *args: None,
    )
    return bs.BatchScheduler(None, worker, SimpleNamespace())


def _deployment(island):
    return dict(
        type="deployment_capacity", generation=1, cohort=1,
        island_id=island, local_rank=0, max_model_len=128,
        startup_transient=[dict(flavor="eager", seam="ready", padding_bsz=4)],
        code_identity={}, server_config={},
    )


def _capacity(island, total, free):
    return dict(
        type="trajectory_pool_capacity", generation=1, island_id=island, local_rank=0,
        capacity_semantics_version=1, total_capacity=total, free_reservations=free,
    )


def test_scheduler_needs_both_publications_from_each_island():
    scheduler = _scheduler()
    for report in (_deployment(1), _capacity(0, 2, 0), _deployment(0), _deployment(1)):
        scheduler._record_island_snapshot(report)
        assert not scheduler._deployment_ready.is_set()
    scheduler._record_island_snapshot(_capacity(1, 1, 0))
    assert scheduler._deployment_ready.is_set()
    pool = scheduler._scheduling_pool
    assert pool.island_loads() == ([2, 1], [0, 0])
    scheduler._record_island_snapshot(_capacity(1, 20, 20))
    assert pool.capacity == 3
    scheduler._clear_deployment()
    for report in (_deployment(1), _capacity(0, 4, 1), _deployment(0)):
        scheduler._record_island_snapshot(report)
        assert not scheduler._deployment_ready.is_set()
    scheduler._record_island_snapshot(_capacity(1, 5, 0))
    assert pool.island_loads() == ([4, 5], [0, 0])


def test_scheduler_commit_before_enqueue_and_release_on_error():
    async def scenario():
        scheduler = _scheduler()
        pool = scheduler._scheduling_pool
        wire = scheduler.worker.response_queue
        at_put = []

        class Admissions(queue.Queue):
            def put(self, msg):
                at_put.append(pool.island_loads())
                super().put(msg)

        queues = scheduler.worker.request_queues = [Admissions(), Admissions()]
        pool.register_batch("batch", total_requests=2)
        scheduler._intake_pool.submit_batch("batch", [
            bs.IntakeEntry(str(i), "batch", dict(input_ids=[i] * 20, max_tokens=4),
                        bs.Priority.NORMAL)
            for i in range(2)
        ])
        await scheduler.start()
        try:
            wire.put(dict(_capacity(1, 9, 9), generation=0))
            for report in (_deployment(0), _capacity(0, 1, 0), _capacity(1, 1, 0), _deployment(1)):
                wire.put(report)
            await asyncio.wait_for(scheduler.wait_for_deployment(), timeout=2)
            async with asyncio.timeout(2):
                while any(q.empty() for q in queues):
                    await asyncio.sleep(.01)
            assert at_put == [([0, 0], [20, 20])] * 2
            for i, q in enumerate(queues):
                msg = q.get_nowait()
                assert msg["type"] == "admit" and q.empty()
                entry, = msg["entries"]
                wire.put(_capacity(i, 1, 1))
                wire.put(dict(
                    type="completion", request_id=entry["request_id"],
                    generation=1, island_id=i, local_rank=0, error="rejected",
                ))
            async with asyncio.timeout(2):
                while pool.num_active_slots():
                    await asyncio.sleep(.01)
            assert pool.island_loads() == ([1, 1], [0, 0])
        finally:
            await scheduler.stop()
            wire.put(None)

    asyncio.run(scenario())


def test_island_ledger_rejects_cross_island_release_and_resets_on_failure():
    pool = bs.SchedulingPool(capacity=0)
    pool.set_island_capacities((1, 2))
    pool.allocate_slot("x", island_id=0, prompt_tokens=100)
    with pytest.raises(RuntimeError):
        pool.allocate_slot("y", island_id=0, prompt_tokens=5)
    with pytest.raises(ValueError):
        pool.free_slot("x", island_id=1)
    assert pool.island_loads() == ([0, 2], [100, 0])
    assert pool.clear_active_slots() == 1
    assert pool.island_loads() == ([1, 2], [0, 0])


def test_scheduler_accepts_island_startup_transient_counter_jitter():
    scheduler = _scheduler()
    d0 = _deployment(0)
    d1 = _deployment(1)
    d0["startup_transient"] = [
        {"flavor": "capture", "seam": "startup-deployment-prepare", "padding_bsz": 128,
         "allocator_gib": 0.601830, "external_gib": 0.470703, "retained_gib": None, "unavailable": None},
    ]
    d1["startup_transient"] = [
        {"flavor": "capture", "seam": "startup-deployment-prepare", "padding_bsz": 128,
         "allocator_gib": 0.606647, "external_gib": 0.470764, "retained_gib": None, "unavailable": None},
    ]
    for msg in (d0, _capacity(0, 10, 10), _capacity(1, 10, 10), d1):
        scheduler._record_island_snapshot(msg)
    assert scheduler._deployment_ready.is_set()
