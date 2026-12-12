"""Unit and golden-parity tests for Wave 2a L1 server pool immutable snapshots."""

from __future__ import annotations

import ast
import importlib.util
import json
import subprocess
import sys
import threading
import types
from dataclasses import FrozenInstanceError, fields, replace
from pathlib import Path
from types import MappingProxyType

import pytest

ROOT = Path(__file__).resolve().parents[2]
SERVER_DIR = ROOT / "batchgen" / "server"


def _load_pool_modules():
    """Load intake_pool and scheduling_pool directly without executing server/__init__.py."""
    names = [
        "batchgen",
        "batchgen.server",
        "batchgen.server.intake_pool",
        "batchgen.server.scheduling_pool",
    ]
    saved = {name: sys.modules.get(name) for name in names}
    try:
        pkg = types.ModuleType("batchgen")
        pkg.__path__ = [str(ROOT / "batchgen")]
        sys.modules["batchgen"] = pkg

        server_pkg = types.ModuleType("batchgen.server")
        server_pkg.__path__ = [str(SERVER_DIR)]
        sys.modules["batchgen.server"] = server_pkg

        loaded = {}
        for mod_name in ("intake_pool", "scheduling_pool"):
            full_name = f"batchgen.server.{mod_name}"
            spec = importlib.util.spec_from_file_location(
                full_name, SERVER_DIR / f"{mod_name}.py"
            )
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[full_name] = mod
            spec.loader.exec_module(mod)
            loaded[mod_name] = mod
        return loaded["intake_pool"], loaded["scheduling_pool"]
    finally:
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod


intake_mod, sched_mod = _load_pool_modules()
Priority = intake_mod.Priority
IntakeEntry = intake_mod.IntakeEntry
IntakePool = intake_mod.IntakePool
IntakeBatchSnapshot = intake_mod.IntakeBatchSnapshot
IntakePoolSnapshot = intake_mod.IntakePoolSnapshot

SchedulingPool = sched_mod.SchedulingPool
BatchTrackerSnapshot = sched_mod.BatchTrackerSnapshot
SchedulingPoolSnapshot = sched_mod.SchedulingPoolSnapshot


def _make_entries(
    batch_id: str,
    count: int,
    priority: Priority = Priority.NORMAL,
) -> list:
    return [
        IntakeEntry(
            request_id=f"req-{i}@{batch_id}",
            batch_id=batch_id,
            raw_request={"input_ids": [1, 2, 3], "max_tokens": 8},
            priority=priority,
        )
        for i in range(count)
    ]


def test_k15_module_contracts_and_zero_disallowed_imports() -> None:
    expected_contracts = {
        "intake_pool.py": (),
        "scheduling_pool.py": ("batchgen.server.intake_pool",),
    }
    for filename, expected_collabs in expected_contracts.items():
        path = SERVER_DIR / filename
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        contract = None
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "MODULE_CONTRACT" for t in node.targets
            ):
                contract = ast.literal_eval(node.value)
                break
        assert contract is not None, filename
        assert tuple(contract["allowed_collaborators"]) == expected_collabs

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported = [node.module]
            else:
                continue
            for mod_name in imported:
                root = mod_name.split(".")[0]
                assert root in sys.stdlib_module_names or mod_name in expected_collabs, (
                    f"{filename} imported disallowed module {mod_name!r}"
                )


def test_isolated_subprocess_zero_torch_import() -> None:
    script = """
import importlib.util
import pathlib
import sys
import types

root = pathlib.Path(sys.argv[1])
server_dir = root / "batchgen" / "server"

pkg = types.ModuleType("batchgen")
pkg.__path__ = [str(root / "batchgen")]
sys.modules["batchgen"] = pkg

server_pkg = types.ModuleType("batchgen.server")
server_pkg.__path__ = [str(server_dir)]
sys.modules["batchgen.server"] = server_pkg

for mod_name in ("intake_pool", "scheduling_pool"):
    full = f"batchgen.server.{mod_name}"
    spec = importlib.util.spec_from_file_location(full, server_dir / f"{mod_name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full] = mod
    spec.loader.exec_module(mod)

intake = sys.modules["batchgen.server.intake_pool"].IntakePool(max_capacity=4)
sched = sys.modules["batchgen.server.scheduling_pool"].SchedulingPool(capacity=2)
assert intake.export_snapshot().max_capacity == 4
assert sched.export_snapshot().max_slots == 2
forbidden = {"torch", "numpy", "batchgen.worker", "batchgen.models"}
assert not forbidden.intersection(sys.modules), forbidden.intersection(sys.modules)
"""
    subprocess.run(
        [sys.executable, "-I", "-S", "-c", script, str(ROOT)],
        check=True,
    )


def test_empty_pools_export_and_json_roundtrip() -> None:
    intake = IntakePool(max_capacity=16)
    intake_snap = intake.export_snapshot()
    assert intake_snap == IntakePoolSnapshot(
        max_capacity=16,
        high_queue_request_ids=(),
        normal_queue_request_ids=(),
        batches=(),
    )
    assert IntakePoolSnapshot.from_dict(json.loads(json.dumps(intake_snap.to_dict()))) == intake_snap

    sched_zero = SchedulingPool(capacity=0)
    sched_zero_snap = sched_zero.export_snapshot()
    assert sched_zero_snap == SchedulingPoolSnapshot(
        max_slots=0,
        free_slot_ids=(),
        active_slot_ids=(),
        active_request_ids=(),
        batches=(),
    )
    assert (
        SchedulingPoolSnapshot.from_dict(json.loads(json.dumps(sched_zero_snap.to_dict())))
        == sched_zero_snap
    )

    sched = SchedulingPool(capacity=4)
    sched_snap = sched.export_snapshot()
    assert sched_snap == SchedulingPoolSnapshot(
        max_slots=4,
        free_slot_ids=(0, 1, 2, 3),
        active_slot_ids=(),
        active_request_ids=(),
        batches=(),
    )
    assert SchedulingPoolSnapshot.from_dict(MappingProxyType(sched_snap.to_dict())) == sched_snap


def test_intake_pool_lifecycle_priority_partial_drain_requeue_and_cancel() -> None:
    pool = IntakePool(max_capacity=10)
    assert pool.submit_batch("b_norm", _make_entries("b_norm", 3, Priority.NORMAL), Priority.NORMAL)
    assert pool.submit_batch("b_high", _make_entries("b_high", 2, Priority.HIGH), Priority.HIGH)
    # Overflow rejected atomically without disturbing state.
    assert not pool.submit_batch("b_over", _make_entries("b_over", 6, Priority.HIGH), Priority.HIGH)

    snap1 = pool.export_snapshot()
    assert snap1.max_capacity == 10
    assert snap1.high_queue_request_ids == ("req-0@b_high", "req-1@b_high")
    assert snap1.normal_queue_request_ids == (
        "req-0@b_norm",
        "req-1@b_norm",
        "req-2@b_norm",
    )
    # Batches sorted deterministically by batch_id.
    assert snap1.batches == (
        IntakeBatchSnapshot(
            batch_id="b_high",
            priority=Priority.HIGH,
            total_requests=2,
            remaining_in_intake=2,
        ),
        IntakeBatchSnapshot(
            batch_id="b_norm",
            priority=Priority.NORMAL,
            total_requests=3,
            remaining_in_intake=3,
        ),
    )

    # Partial drain: consumes both HIGH + 1 NORMAL.
    drained = pool.drain(3)
    assert [e.request_id for e in drained] == ["req-0@b_high", "req-1@b_high", "req-0@b_norm"]
    snap2 = pool.export_snapshot()
    assert snap2.high_queue_request_ids == ()
    assert snap2.normal_queue_request_ids == ("req-1@b_norm", "req-2@b_norm")
    assert snap2.batches == (
        IntakeBatchSnapshot("b_high", Priority.HIGH, 2, 0),
        IntakeBatchSnapshot("b_norm", Priority.NORMAL, 3, 2),
    )

    # Requeue one HIGH entry back to head of HIGH queue.
    assert pool.requeue(drained[1]) is True
    snap3 = pool.export_snapshot()
    assert snap3.high_queue_request_ids == ("req-1@b_high",)
    assert snap3.normal_queue_request_ids == ("req-1@b_norm", "req-2@b_norm")
    assert snap3.batches == (
        IntakeBatchSnapshot("b_high", Priority.HIGH, 2, 1),
        IntakeBatchSnapshot("b_norm", Priority.NORMAL, 3, 2),
    )

    # Cancel/drop remaining entries of b_norm and remove finalized batch info.
    assert pool.remove_batch_entries("b_norm") == 2
    pool.remove_batch_info("b_norm")
    snap4 = pool.export_snapshot()
    assert snap4.high_queue_request_ids == ("req-1@b_high",)
    assert snap4.normal_queue_request_ids == ()
    assert snap4.batches == (IntakeBatchSnapshot("b_high", Priority.HIGH, 2, 1),)

    # Prior snapshots are completely untouched by subsequent pool mutations.
    assert len(snap1.high_queue_request_ids) == 2
    assert len(snap1.normal_queue_request_ids) == 3
    assert len(snap2.normal_queue_request_ids) == 2

    # JSON roundtrip across all lifecycle states.
    for snap in (snap1, snap2, snap3, snap4):
        wire = snap.to_dict()
        assert wire["batches"][0]["priority"] in (0, 1)
        assert type(wire["batches"][0]["priority"]) is int
        assert IntakePoolSnapshot.from_dict(json.loads(json.dumps(wire))) == snap


def test_intake_pool_unlimited_capacity_snapshot() -> None:
    pool = IntakePool(max_capacity=0)
    assert pool.submit_batch("b0", _make_entries("b0", 2, Priority.NORMAL), Priority.NORMAL)
    snap = pool.export_snapshot()
    assert snap.max_capacity == 0
    assert snap.normal_queue_request_ids == ("req-0@b0", "req-1@b0")
    assert IntakePoolSnapshot.from_dict(json.loads(json.dumps(snap.to_dict()))) == snap


def test_intake_requeue_after_batch_removal_drops_stale_entry_and_exports() -> None:
    """Failed-batch purge followed by quiesce requeue never orphans entries."""
    pool = IntakePool(max_capacity=10)
    assert pool.submit_batch("b_fail", _make_entries("b_fail", 2, Priority.HIGH), Priority.HIGH)
    assert pool.submit_batch("b_live", _make_entries("b_live", 1, Priority.NORMAL), Priority.NORMAL)

    drained = pool.drain(2)
    assert [e.request_id for e in drained] == ["req-0@b_fail", "req-1@b_fail"]

    # Simulate _discard_failed_batch purging b_fail before quiesce requeues drained entries.
    assert pool.remove_batch_entries("b_fail") == 0
    pool.remove_batch_info("b_fail")

    for entry in reversed(drained):
        assert pool.requeue(entry) is False

    snap = pool.export_snapshot()
    assert snap == IntakePoolSnapshot(
        max_capacity=10,
        high_queue_request_ids=(),
        normal_queue_request_ids=("req-0@b_live",),
        batches=(IntakeBatchSnapshot("b_live", Priority.NORMAL, 1, 1),),
    )
    assert IntakePoolSnapshot.from_dict(json.loads(json.dumps(snap.to_dict()))) == snap

    # Inter-lock race: requeue runs between remove_batch_entries and remove_batch_info.
    assert pool.submit_batch("b_race", _make_entries("b_race", 2, Priority.HIGH), Priority.HIGH)
    raced = pool.drain(1)
    assert pool.remove_batch_entries("b_race") == 1
    assert pool.requeue(raced[0]) is True
    mid_snap = pool.export_snapshot()
    assert mid_snap.high_queue_request_ids == ("req-0@b_race",)
    pool.remove_batch_info("b_race")
    after_snap = pool.export_snapshot()
    assert after_snap.high_queue_request_ids == ()
    assert [b.batch_id for b in after_snap.batches] == ["b_live"]
    assert IntakePoolSnapshot.from_dict(json.loads(json.dumps(after_snap.to_dict()))) == after_snap


def test_intake_requeue_may_temporarily_exceed_max_capacity_and_exports() -> None:
    """Drain -> fill to max_capacity -> quiesce requeue temporarily exceeds max_capacity."""
    pool = IntakePool(max_capacity=2)
    assert pool.submit_batch("b1", _make_entries("b1", 2, Priority.HIGH), Priority.HIGH)
    drained = pool.drain(2)
    assert pool.size() == 0

    # Fill the pool back to max_capacity with a new batch before quiesce requeues b1.
    assert pool.submit_batch("b2", _make_entries("b2", 2, Priority.NORMAL), Priority.NORMAL)
    for entry in reversed(drained):
        assert pool.requeue(entry) is True

    assert pool.size() == 4
    # New submissions remain rejected while pool is at/above max_capacity.
    assert not pool.submit_batch("b3", _make_entries("b3", 1, Priority.NORMAL), Priority.NORMAL)

    snap = pool.export_snapshot()
    assert snap == IntakePoolSnapshot(
        max_capacity=2,
        high_queue_request_ids=("req-0@b1", "req-1@b1"),
        normal_queue_request_ids=("req-0@b2", "req-1@b2"),
        batches=(
            IntakeBatchSnapshot("b1", Priority.HIGH, 2, 2),
            IntakeBatchSnapshot("b2", Priority.NORMAL, 2, 2),
        ),
    )
    assert IntakePoolSnapshot.from_dict(json.loads(json.dumps(snap.to_dict()))) == snap


def test_scheduling_pool_slot_release_refill_and_failure_parity() -> None:
    intake = IntakePool(max_capacity=16)
    sched = SchedulingPool(capacity=0)
    sched.set_capacity(3)

    assert intake.submit_batch("b2", _make_entries("b2", 3, Priority.NORMAL), Priority.NORMAL)
    assert intake.submit_batch("b1", _make_entries("b1", 2, Priority.HIGH), Priority.HIGH)
    sched.register_batch("b2", total_requests=3, priority=Priority.NORMAL)
    sched.register_batch("b1", total_requests=2, priority=Priority.HIGH)

    # First refill: fills all 3 slots (2 HIGH + 1 NORMAL).
    wave1 = sched.select_from_intake(intake)
    assert [e.request_id for e in wave1] == ["req-0@b1", "req-1@b1", "req-0@b2"]
    allocated_wave1 = {e.request_id: sched.allocate_slot(e.request_id) for e in wave1}

    snap_full = sched.export_snapshot()
    assert snap_full.max_slots == 3
    assert snap_full.free_slot_ids == ()
    assert snap_full.active_slot_ids == (0, 1, 2)
    assert dict(zip(snap_full.active_slot_ids, snap_full.active_request_ids)) == {
        slot: req for req, slot in allocated_wave1.items()
    }
    assert [b.batch_id for b in snap_full.batches] == ["b1", "b2"]

    # Complete req-0@b1, fail req-1@b1 (and verify duplicate result is ignored).
    freed_0 = sched.free_slot("req-0@b1")
    assert sched.record_request_result("req-0@b1", "b1", failed=False) is False
    assert sched.record_request_result("req-0@b1", "b1", failed=True) is None
    freed_1 = sched.free_slot("req-1@b1")
    assert sched.record_request_result("req-1@b1", "b1", failed=True) is True

    snap_after_release = sched.export_snapshot()
    assert snap_after_release.free_slot_ids == tuple(sorted((freed_0, freed_1)))
    assert len(snap_after_release.active_slot_ids) == 1
    assert snap_after_release.active_request_ids == ("req-0@b2",)
    assert snap_after_release.batches[0] == BatchTrackerSnapshot(
        batch_id="b1",
        priority=Priority.HIGH,
        total_requests=2,
        completed_requests=1,
        failed_requests=1,
        pending_requests=0,
        is_complete=True,
        is_failed=False,
        error=None,
    )

    # Refill the 2 freed slots from intake.
    wave2 = sched.select_from_intake(intake)
    assert [e.request_id for e in wave2] == ["req-1@b2", "req-2@b2"]
    for entry in wave2:
        sched.allocate_slot(entry.request_id)

    snap_refilled = sched.export_snapshot()
    assert snap_refilled.free_slot_ids == ()
    assert snap_refilled.active_slot_ids == (0, 1, 2)
    assert set(snap_refilled.active_request_ids) == {"req-0@b2", "req-1@b2", "req-2@b2"}
    assert intake.export_snapshot().normal_queue_request_ids == ()

    # Fatal failure on b2 + clear_active_slots.
    tracker_b2 = sched.get_batch_tracker("b2")
    assert tracker_b2 is not None
    tracker_b2.error = "worker_fatal: rank 0 exited"
    assert sched.clear_active_slots() == 3

    snap_failed = sched.export_snapshot()
    assert snap_failed.free_slot_ids == (0, 1, 2)
    assert snap_failed.active_slot_ids == ()
    assert snap_failed.active_request_ids == ()
    assert snap_failed.batches[1] == BatchTrackerSnapshot(
        batch_id="b2",
        priority=Priority.NORMAL,
        total_requests=3,
        completed_requests=0,
        failed_requests=0,
        pending_requests=3,
        is_complete=False,
        is_failed=True,
        error="worker_fatal: rank 0 exited",
    )

    # JSON roundtrip on every snapshot.
    for snap in (snap_full, snap_after_release, snap_refilled, snap_failed):
        wire = snap.to_dict()
        assert SchedulingPoolSnapshot.from_dict(json.loads(json.dumps(wire))) == snap


def test_deterministic_ordering_independent_of_insertion_order() -> None:
    pool_a = SchedulingPool(capacity=4)
    pool_b = SchedulingPool(capacity=4)

    pool_a.register_batch("z_batch", total_requests=2, priority=Priority.NORMAL)
    pool_a.register_batch("a_batch", total_requests=1, priority=Priority.HIGH)
    pool_b.register_batch("a_batch", total_requests=1, priority=Priority.HIGH)
    pool_b.register_batch("z_batch", total_requests=2, priority=Priority.NORMAL)

    # pool_a inserts r2 (slot 2) before r3 (slot 3), leaving free slots [0, 1].
    slot_a1 = pool_a.allocate_slot("r1")  # 3
    slot_a2 = pool_a.allocate_slot("r2")  # 2
    pool_a.free_slot("r1")  # free: [0, 1, 3]
    slot_a3 = pool_a.allocate_slot("r3")  # 3
    assert (slot_a1, slot_a2, slot_a3) == (3, 2, 3)

    # pool_b inserts r3 (slot 3) before r2 (slot 2) and scrambles free list to [1, 0].
    s_b3 = pool_b.allocate_slot("r3")  # 3
    s_b2 = pool_b.allocate_slot("r2")  # 2
    s_tmp1 = pool_b.allocate_slot("tmp1")  # 1
    s_tmp0 = pool_b.allocate_slot("tmp0")  # 0
    pool_b.free_slot("tmp1")  # free: [1]
    pool_b.free_slot("tmp0")  # free: [1, 0]
    assert (s_b3, s_b2, s_tmp1, s_tmp0) == (3, 2, 1, 0)
    assert list(pool_a._active_slots.keys()) == ["r2", "r3"]
    assert list(pool_b._active_slots.keys()) == ["r3", "r2"]
    assert pool_a._free_slots == [0, 1]
    assert pool_b._free_slots == [1, 0]

    assert pool_a.export_snapshot() == pool_b.export_snapshot()
    assert pool_a.export_snapshot().free_slot_ids == (0, 1)
    assert pool_a.export_snapshot().active_slot_ids == (2, 3)
    assert pool_a.export_snapshot().active_request_ids == ("r2", "r3")

    # IntakePool batches are also sorted deterministically by batch_id.
    intake_a = IntakePool(max_capacity=8)
    intake_b = IntakePool(max_capacity=8)
    intake_a.submit_batch("z_batch", _make_entries("z_batch", 1, Priority.NORMAL), Priority.NORMAL)
    intake_a.submit_batch("a_batch", _make_entries("a_batch", 1, Priority.HIGH), Priority.HIGH)
    intake_b.submit_batch("a_batch", _make_entries("a_batch", 1, Priority.HIGH), Priority.HIGH)
    intake_b.submit_batch("z_batch", _make_entries("z_batch", 1, Priority.NORMAL), Priority.NORMAL)
    assert intake_a.export_snapshot() == intake_b.export_snapshot()
    assert [b.batch_id for b in intake_a.export_snapshot().batches] == ["a_batch", "z_batch"]


def test_immutability_slots_and_detached_wire_dicts() -> None:
    intake_batch = IntakeBatchSnapshot("b1", Priority.HIGH, 2, 1)
    intake_snap = IntakePoolSnapshot(4, ("r1",), (), (intake_batch,))
    sched_batch = BatchTrackerSnapshot("b1", Priority.HIGH, 2, 1, 0, 1, False, False, None)
    sched_snap = SchedulingPoolSnapshot(2, (0,), (1,), ("r1",), (sched_batch,))

    for record in (intake_batch, intake_snap, sched_batch, sched_snap):
        assert not hasattr(record, "__dict__")
        with pytest.raises(FrozenInstanceError):
            setattr(record, fields(record)[0].name, "mutated")

        data = record.to_dict()
        rebuilt = type(record).from_dict(data)
        assert rebuilt == record
        with pytest.raises(TypeError):
            type(record).from_dict(list(data.items()))
        with pytest.raises(ValueError):
            type(record).from_dict({**data, "unexpected_key": 1})
        for key in data:
            with pytest.raises(ValueError):
                type(record).from_dict({k: v for k, v in data.items() if k != key})

    # Mutating wire dicts after from_dict must not affect snapshots.
    intake_wire = intake_snap.to_dict()
    rebuilt_intake = IntakePoolSnapshot.from_dict(intake_wire)
    intake_wire["high_queue_request_ids"].clear()
    intake_wire["batches"].clear()
    assert rebuilt_intake == intake_snap

    sched_wire = sched_snap.to_dict()
    rebuilt_sched = SchedulingPoolSnapshot.from_dict(sched_wire)
    sched_wire["free_slot_ids"].clear()
    sched_wire["active_slot_ids"].clear()
    sched_wire["active_request_ids"].clear()
    sched_wire["batches"].clear()
    assert rebuilt_sched == sched_snap


def test_invalid_intake_snapshots_fail_loud() -> None:
    valid_batch = IntakeBatchSnapshot("b1", Priority.NORMAL, 2, 2)
    valid_pool = IntakePoolSnapshot(4, ("r1",), ("r2",), (valid_batch,))

    # IntakeBatchSnapshot invalid cases.
    with pytest.raises(ValueError):
        replace(valid_batch, batch_id="")
    with pytest.raises(TypeError):
        replace(valid_batch, priority=1)  # bare int rejected
    with pytest.raises(TypeError):
        replace(valid_batch, priority=True)
    with pytest.raises(TypeError):
        replace(valid_batch, total_requests=True)
    with pytest.raises(ValueError):
        replace(valid_batch, total_requests=-1)
    with pytest.raises(ValueError):
        replace(valid_batch, remaining_in_intake=-1)
    with pytest.raises(ValueError):
        replace(valid_batch, remaining_in_intake=3)
    with pytest.raises(TypeError):
        IntakeBatchSnapshot.from_dict({**valid_batch.to_dict(), "priority": True})
    with pytest.raises(ValueError):
        IntakeBatchSnapshot.from_dict({**valid_batch.to_dict(), "priority": 99})

    # IntakePoolSnapshot invalid cases.
    with pytest.raises(ValueError):
        replace(valid_pool, max_capacity=-1)
    with pytest.raises(TypeError):
        replace(valid_pool, max_capacity=False)
    with pytest.raises(TypeError):
        replace(valid_pool, high_queue_request_ids=["r1"])
    with pytest.raises(TypeError):
        replace(valid_pool, normal_queue_request_ids=["r2"])
    with pytest.raises(TypeError):
        replace(valid_pool, batches=[valid_batch])
    # Duplicate request ID within high queue.
    with pytest.raises(ValueError, match="duplicate request_id"):
        replace(
            valid_pool,
            high_queue_request_ids=("r1", "r1"),
            normal_queue_request_ids=(),
        )
    # Duplicate request ID across high and normal queues.
    with pytest.raises(ValueError, match="duplicate request_id"):
        replace(valid_pool, high_queue_request_ids=("r1",), normal_queue_request_ids=("r1",))
    # Queued count temporarily exceeding max_capacity (after quiesce requeue) is allowed.
    over_cap = replace(valid_pool, max_capacity=1)
    assert over_cap.max_capacity == 1
    assert IntakePoolSnapshot.from_dict(json.loads(json.dumps(over_cap.to_dict()))) == over_cap
    # Sum of remaining_in_intake disagrees with total queued entries.
    with pytest.raises(ValueError, match="remaining_in_intake"):
        replace(valid_pool, batches=(IntakeBatchSnapshot("b1", Priority.NORMAL, 2, 1),))
    # Duplicate batch_id.
    with pytest.raises(ValueError, match="duplicate batch_id"):
        replace(
            valid_pool,
            batches=(
                IntakeBatchSnapshot("b1", Priority.NORMAL, 2, 1),
                IntakeBatchSnapshot("b1", Priority.NORMAL, 2, 1),
            ),
        )
    # Wire rejects non-list arrays.
    with pytest.raises(TypeError):
        IntakePoolSnapshot.from_dict({**valid_pool.to_dict(), "high_queue_request_ids": ("r1",)})


def test_invalid_scheduling_snapshots_fail_loud() -> None:
    valid_tracker = BatchTrackerSnapshot(
        batch_id="b1",
        priority=Priority.NORMAL,
        total_requests=3,
        completed_requests=1,
        failed_requests=1,
        pending_requests=1,
        is_complete=False,
        is_failed=False,
        error=None,
    )
    valid_pool = SchedulingPoolSnapshot(
        max_slots=4,
        free_slot_ids=(0, 2),
        active_slot_ids=(1, 3),
        active_request_ids=("r1", "r3"),
        batches=(valid_tracker,),
    )

    # BatchTrackerSnapshot invalid cases.
    with pytest.raises(ValueError):
        replace(valid_tracker, batch_id="")
    with pytest.raises(TypeError):
        replace(valid_tracker, priority=0)
    with pytest.raises(TypeError):
        replace(valid_tracker, completed_requests=True)
    with pytest.raises(ValueError):
        replace(valid_tracker, pending_requests=2)  # sum 4 != 3
    with pytest.raises(ValueError):
        replace(valid_tracker, is_complete=True)  # pending=1 != 0
    with pytest.raises(ValueError):
        replace(valid_tracker, is_failed=True)  # error=None
    with pytest.raises(ValueError):
        replace(valid_tracker, error="boom")  # is_failed=False
    with pytest.raises(TypeError):
        replace(valid_tracker, is_complete=1)
    with pytest.raises(TypeError):
        replace(valid_tracker, error=123)
    with pytest.raises(ValueError):
        BatchTrackerSnapshot.from_dict({**valid_tracker.to_dict(), "priority": -1})

    # SchedulingPoolSnapshot invalid cases.
    with pytest.raises(ValueError):
        replace(valid_pool, max_slots=-1)
    with pytest.raises(TypeError):
        replace(valid_pool, free_slot_ids=[0, 2])
    with pytest.raises(TypeError):
        replace(valid_pool, active_slot_ids=[1, 3])
    with pytest.raises(TypeError):
        replace(valid_pool, active_request_ids=["r1", "r3"])
    with pytest.raises(TypeError):
        replace(valid_pool, batches=[valid_tracker])
    # Misaligned active_slot_ids and active_request_ids.
    with pytest.raises(ValueError, match="align"):
        replace(valid_pool, active_request_ids=("r1",))
    # Overlapping free and active slots.
    with pytest.raises(ValueError, match="overlapping"):
        replace(valid_pool, free_slot_ids=(0, 1), active_slot_ids=(1, 3))
    # Duplicate slot inside free_slot_ids.
    with pytest.raises(ValueError, match="duplicate or overlapping"):
        replace(valid_pool, free_slot_ids=(0, 0), active_slot_ids=(1, 3))
    # Missing slot in range(max_slots).
    with pytest.raises(ValueError, match="partition"):
        replace(valid_pool, free_slot_ids=(0,), active_slot_ids=(1, 3))
    # Out-of-range slot.
    with pytest.raises(ValueError, match="out of range"):
        replace(valid_pool, free_slot_ids=(0, 4), active_slot_ids=(1, 3))
    # Negative slot.
    with pytest.raises(ValueError):
        replace(valid_pool, free_slot_ids=(-1, 2), active_slot_ids=(1, 3))
    # Duplicate active request_id.
    with pytest.raises(ValueError, match="duplicate active request_id"):
        replace(valid_pool, active_request_ids=("r1", "r1"))
    # Empty active request_id.
    with pytest.raises(ValueError):
        replace(valid_pool, active_request_ids=("r1", ""))
    # Duplicate batch_id.
    with pytest.raises(ValueError, match="duplicate batch_id"):
        replace(valid_pool, batches=(valid_tracker, valid_tracker))
    # Wire validation rejects overlapping/missing slots too.
    bad_wire = valid_pool.to_dict()
    bad_wire["free_slot_ids"] = [0, 1]
    with pytest.raises(ValueError, match="overlapping"):
        SchedulingPoolSnapshot.from_dict(bad_wire)


def test_concurrent_export_snapshot_thread_safety() -> None:
    intake = IntakePool(max_capacity=256)
    sched = SchedulingPool(capacity=16)
    stop = threading.Event()
    errors: list[BaseException] = []

    def writer() -> None:
        try:
            for step in range(40):
                bid = f"b-{step}"
                entries = _make_entries(bid, 2, Priority.HIGH if step % 2 else Priority.NORMAL)
                sched.register_batch(bid, total_requests=2)
                intake.submit_batch(bid, entries, entries[0].priority)
                drained = sched.select_from_intake(intake, max_n=2)
                for entry in drained:
                    sched.allocate_slot(entry.request_id)
                for entry in drained:
                    sched.free_slot(entry.request_id)
                    sched.record_request_result(entry.request_id, entry.batch_id, failed=False)
                intake.remove_batch_info(bid)
                sched.remove_batch_tracker(bid)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)
        finally:
            stop.set()

    def reader() -> None:
        try:
            while not stop.is_set():
                i_snap = intake.export_snapshot()
                s_snap = sched.export_snapshot()
                assert len(s_snap.free_slot_ids) + len(s_snap.active_slot_ids) == s_snap.max_slots
                assert (
                    sum(b.remaining_in_intake for b in i_snap.batches)
                    == len(i_snap.high_queue_request_ids) + len(i_snap.normal_queue_request_ids)
                )
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t_writer = threading.Thread(target=writer)
    t_reader = threading.Thread(target=reader)
    t_reader.start()
    t_writer.start()
    t_writer.join(timeout=10.0)
    t_reader.join(timeout=10.0)
    assert not errors, errors


def test_scheduling_export_snapshot_immune_to_torn_tracker_mutation() -> None:
    """Single-read local derivation prevents torn-read crashes on tracker mutation."""
    BatchTracker = sched_mod.BatchTracker

    class _FlippingTracker(BatchTracker):
        """Mutates error on a second attribute access to catch double-read bugs."""

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.field_reads: dict[str, int] = {}

        def __getattribute__(self, name: str):
            if name in ("total_requests", "completed_requests", "failed_requests", "error"):
                reads = object.__getattribute__(self, "field_reads")
                reads[name] = reads.get(name, 0) + 1
                if name == "error" and reads[name] > 1:
                    return "torn-second-read-error"
                if name == "completed_requests" and reads[name] > 1:
                    return 999
            return object.__getattribute__(self, name)

    sched = SchedulingPool(capacity=2)
    tracker = _FlippingTracker(
        batch_id="b_flip",
        total_requests=3,
        completed_requests=1,
        failed_requests=0,
        priority=Priority.HIGH,
        error=None,
    )
    sched._batch_trackers["b_flip"] = tracker

    snap = sched.export_snapshot()
    assert snap.batches == (
        BatchTrackerSnapshot(
            batch_id="b_flip",
            priority=Priority.HIGH,
            total_requests=3,
            completed_requests=1,
            failed_requests=0,
            pending_requests=2,
            is_complete=False,
            is_failed=False,
            error=None,
        ),
    )
    assert tracker.field_reads == {
        "total_requests": 1,
        "completed_requests": 1,
        "failed_requests": 1,
        "error": 1,
    }

    # Verify locked set_batch_error helper contract on a standard BatchTracker.
    err_pool = SchedulingPool(capacity=2)
    err_pool.register_batch("b_err", total_requests=2, priority=Priority.NORMAL)
    assert err_pool.set_batch_error("missing", "err") is False
    assert err_pool.set_batch_error("b_err", "worker_fatal: rank 0") is True
    assert err_pool.export_snapshot().batches[0].is_failed is True
    assert err_pool.export_snapshot().batches[0].error == "worker_fatal: rank 0"
    assert err_pool.set_batch_error("b_err", None) is True
    assert err_pool.export_snapshot().batches[0].is_failed is False
    with pytest.raises(TypeError):
        err_pool.set_batch_error("b_err", 123)  # type: ignore[arg-type]

    # Stress-test concurrent unlocked tracker.error writes vs export_snapshot().
    stress_pool = SchedulingPool(capacity=2)
    stress_pool.register_batch("b_race", total_requests=4, priority=Priority.NORMAL)
    live_tracker = stress_pool.get_batch_tracker("b_race")
    assert live_tracker is not None
    stop = threading.Event()
    errors: list[BaseException] = []

    def mutator() -> None:
        try:
            for i in range(500):
                live_tracker.error = None if i % 2 == 0 else f"worker_fatal: {i}"
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)
        finally:
            stop.set()

    def reader() -> None:
        try:
            while not stop.is_set():
                s = stress_pool.export_snapshot()
                b = s.batches[0]
                assert b.is_failed == (b.error is not None)
                assert b.completed_requests + b.failed_requests + b.pending_requests == b.total_requests
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t_mut = threading.Thread(target=mutator)
    t_read = threading.Thread(target=reader)
    t_read.start()
    t_mut.start()
    t_mut.join(timeout=10.0)
    t_read.join(timeout=10.0)
    assert not errors, errors
