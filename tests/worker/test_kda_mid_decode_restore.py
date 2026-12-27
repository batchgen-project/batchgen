"""Regression tests: mid-decode KDA host-record restore on DECODE_ENTRY."""

from __future__ import annotations

import ast
import logging
from pathlib import Path
from types import SimpleNamespace

from batchgen.sequence import SequenceStatus
from batchgen.worker.admission.plan import StatusEdge
from batchgen.worker.state.trajectory_store import TrajectoryStore


KV_CAPACITY_SOURCE = (
    Path(__file__).resolve().parents[2]
    / "batchgen"
    / "worker"
    / "kv_capacity_engine.py"
)


def _load_kv_method(name: str, extra_ns: dict):
    tree = ast.parse(KV_CAPACITY_SOURCE.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "KVCapacityEngine":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == name:
                    mod = ast.Module(body=[item], type_ignores=[])
                    ns = dict(extra_ns)
                    exec(compile(mod, str(KV_CAPACITY_SOURCE), "exec"), ns)
                    return ns[name]
    raise AssertionError(f"method {name} not found in KVCapacityEngine")


class _FakeKDAStore:
    def __init__(self, live_slots: set[int]):
        self.live_slots = set(live_slots)
        self.restored_calls: list[tuple[tuple[int, ...], int, int]] = []

    def state_writer_has_slot(self, sid: int) -> bool:
        return int(sid) in self.live_slots

    def restore_rank_units_batch(self, sids, *, group_size: int, group_rank: int):
        self.restored_calls.append((tuple(int(s) for s in sids), int(group_size), int(group_rank)))
        for s in sids:
            self.live_slots.add(int(s))
        return tuple((0, 0) for _ in sids)


class _FakeSeq:
    def __init__(self, uuid: str, gid: int, decode_dp_group: int = 0):
        self.uuid = uuid
        self.global_idx = gid
        self.assigned_rank = 0
        self.decode_dp_group = decode_dp_group
        self.gpu_pages_allocated = 0
        self.gpu_lookahead_pages = 0
        self.current_context_length = 128
        self.host_pages_allocated = 2
        self.events = []

    def get_gpu_pages_for_two_page_buffer(self) -> int:
        return 2

    def get_gpu_pages_for_initial_load(self, **kwargs) -> int:
        return 2

    def grant_gpu_pages(self, n: int, *, initial: bool = False) -> None:
        self.gpu_pages_allocated = n

    def validate_metadata(self, _where: str) -> None:
        return None

    def log_event(self, event, rank: int, msg: str) -> None:
        self.events.append((event, rank, msg))


def test_finalize_async_load_minimal_restores_prefilled_kda_and_skips_onhold():
    """Mid-decode async load must restore PREFILLED KDA records and skip ON_HOLD."""
    events: list[str] = []
    store = _FakeKDAStore(live_slots={100})  # seq 100 is ON_HOLD (keeps live slot), seq 465 is PREFILLED
    trajectories = TrajectoryStore()
    trajectories.kda_record_store = store

    seq_live = _FakeSeq("u_live", 10)
    seq_onhold = _FakeSeq("u_onhold", 100)
    seq_prefilled = _FakeSeq("u_prefilled", 465)
    pool_map = {s.uuid: s for s in (seq_live, seq_onhold, seq_prefilled)}

    ctx = SimpleNamespace(
        facts=SimpleNamespace(
            rank=4,
            world_size=8,
            attn_tp_size=8,
            max_step_tokens=1,
            crossing_reserve_pages=0,
            draft_kv_pages_per_seq=0,
        ),
        sched=SimpleNamespace(
            pool=SimpleNamespace(get_sequence=pool_map.get),
            seq_table=SimpleNamespace(
                local_to_uuid={0: "u_live", 1: "u_onhold", 2: "u_prefilled"},
                local_of=lambda u: {"u_live": 0, "u_onhold": 1, "u_prefilled": 2}[u],
            ),
            trajectories=trajectories,
        ),
        gpu_resident=SimpleNamespace(mark_resident=lambda u: events.append(f"resident:{u}")),
        lifecycle_observer=None,
    )

    def _update_status(_pool, _rank, uuids, status, edge):
        # Restoration must happen BEFORE transitioning to IN_DECODE.
        assert 465 in store.live_slots, "KDA state must be restored before DECODE_ENTRY"
        events.append(f"status:{tuple(uuids)}:{status.name}:{edge.name}")

    fn = _load_kv_method(
        "_finalize_async_load_minimal",
        {
            "DualKVCacheCoordinator": type("DualKVCacheCoordinator", (), {}),
            "SeqEvent": SimpleNamespace(KV_LOAD_DONE="KV_LOAD_DONE"),
            "SequenceStatus": SequenceStatus,
            "StatusEdge": StatusEdge,
            "logging": logging,
            "update_batch_status": _update_status,
        },
    )
    engine = SimpleNamespace()
    updated_uuids, updated_batch = fn(
        engine,
        ctx,
        None,
        ["u_onhold", "u_prefilled"],
        [1, 2],
        [100, 465],
        ["u_live"],
        [0],
        None,
        {},
        on_async_load_complete=lambda: None,
    )

    assert updated_uuids == ["u_live", "u_onhold", "u_prefilled"]
    assert updated_batch == [0, 1, 2]
    assert store.restored_calls == [((465,), 8, 4)]
    assert "status:('u_onhold', 'u_prefilled'):IN_DECODE:DECODE_ENTRY" in events


def test_finalize_async_load_minimal_noop_when_no_kda_record_store():
    """Models without recurrent state (kda_record_store=None) stay a clean no-op."""
    trajectories = TrajectoryStore()
    assert trajectories.kda_record_store is None
    seq_prefilled = _FakeSeq("u_prefilled", 465)
    ctx = SimpleNamespace(
        facts=SimpleNamespace(
            rank=0,
            world_size=8,
            attn_tp_size=8,
            max_step_tokens=1,
            crossing_reserve_pages=0,
            draft_kv_pages_per_seq=0,
        ),
        sched=SimpleNamespace(
            pool=SimpleNamespace(get_sequence={"u_prefilled": seq_prefilled}.get),
            seq_table=SimpleNamespace(
                local_to_uuid={2: "u_prefilled"},
                local_of=lambda _u: 2,
            ),
            trajectories=trajectories,
        ),
        gpu_resident=SimpleNamespace(mark_resident=lambda _u: None),
        lifecycle_observer=None,
    )
    fn = _load_kv_method(
        "_finalize_async_load_minimal",
        {
            "DualKVCacheCoordinator": type("DualKVCacheCoordinator", (), {}),
            "SeqEvent": SimpleNamespace(KV_LOAD_DONE="KV_LOAD_DONE"),
            "SequenceStatus": SequenceStatus,
            "StatusEdge": StatusEdge,
            "logging": logging,
            "update_batch_status": lambda *_a, **_kw: None,
        },
    )
    updated_uuids, updated_batch = fn(
        SimpleNamespace(),
        ctx,
        None,
        ["u_prefilled"],
        [2],
        [465],
        [],
        [],
        None,
        {},
        on_async_load_complete=lambda: None,
    )
    assert updated_uuids == ["u_prefilled"]
    assert updated_batch == [2]
