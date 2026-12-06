"""Direct CPU tests for ``batchgen.worker.prefill_mirror`` (Wave 2 Slice 7)."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from batchgen.worker import prefill_mirror
from batchgen.worker.prefill_mirror import MODULE_CONTRACT, mirror_group_host_kv


class _FakeDist:
    def __init__(self, world_size: int) -> None:
        self.slots = [None] * world_size
        self.rank = 0
        self.gather_calls = 0

    def all_gather_object(self, out, payload) -> None:
        self.gather_calls += 1
        self.slots[self.rank] = payload
        out[:] = list(self.slots)


def test_prefill_mirror_declares_k15_contract() -> None:
    assert MODULE_CONTRACT["state_lifetime"] == "phase"
    assert MODULE_CONTRACT["owned_mutable_state"] == ()
    assert "batchgen.decode_dp_group" in MODULE_CONTRACT["allowed_collaborators"]
    assert "batchgen.worker.trajectory_store" in MODULE_CONTRACT["allowed_collaborators"]
    assert "batchgen.batchgen_worker" not in MODULE_CONTRACT["allowed_collaborators"]


def test_mirror_group_host_kv_is_noop_when_group_size_is_one() -> None:
    called = []
    fake_dist = _FakeDist(world_size=1)
    mirror_group_host_kv(
        uuids=["s1"],
        prefix_states={},
        trajectory=True,
        group_size=1,
        rank=0,
        world_size=1,
        local_world_size=1,
        global_batch=SimpleNamespace(get_sequence=lambda u: called.append(u)),
        host_views={},
        wave=None,
        prefix_state_owner=SimpleNamespace(install_state=lambda *a: None),
        traj_store=None,
        owns_host_kv=lambda seq: True,
        finalize_trajectory_frontiers=lambda: called.append("finalize"),
        recurrent_record_mirror_payload=lambda uuids: {},
        adopt_recurrent_record_mirror=lambda payload: None,
        reserve_trajectory_arenas=lambda uuids: {},
        trajectory_restore_payload=lambda: {},
        trajectory_session_summary=lambda: {},
        fold_trajectory_session_groups=lambda gathered: called.append("fold"),
        adopt_mirrored_trajectory_arenas=lambda payload: None,
        trajectory_group_geometry=lambda: (0, 0),
        dist_module=fake_dist,
    )
    assert fake_dist.gather_calls == 0
    assert called == []


def test_mirror_group_host_kv_folds_sessions_on_leader_and_errors_on_missing_payload() -> None:
    fake_dist = _FakeDist(world_size=2)
    folded = []
    finalized = []

    # Leader with no uuids still publishes session summary and folds before returning.
    fake_dist.rank = 0
    mirror_group_host_kv(
        uuids=[],
        prefix_states={},
        trajectory=True,
        group_size=2,
        rank=0,
        world_size=2,
        local_world_size=2,
        global_batch=SimpleNamespace(get_sequence=lambda u: None),
        host_views={},
        wave=None,
        prefix_state_owner=SimpleNamespace(install_state=lambda *a: None),
        traj_store=SimpleNamespace(),
        owns_host_kv=lambda seq: True,
        finalize_trajectory_frontiers=lambda: finalized.append(0),
        recurrent_record_mirror_payload=lambda uuids: {},
        adopt_recurrent_record_mirror=lambda payload: None,
        reserve_trajectory_arenas=lambda uuids: {},
        trajectory_restore_payload=lambda: {},
        trajectory_session_summary=lambda: {"sess-1": 0},
        fold_trajectory_session_groups=lambda gathered: folded.append(list(gathered)),
        adopt_mirrored_trajectory_arenas=lambda payload: None,
        trajectory_group_geometry=lambda: (0, 0),
        dist_module=fake_dist,
    )
    assert finalized == [0]
    assert fake_dist.gather_calls == 1
    assert fake_dist.slots[0] == {"frontier_sessions": {"sess-1": 0}}
    assert len(folded) == 1

    # Follower with non-empty uuids when leader published summary-only payload fails loud.
    fake_dist.rank = 1
    with pytest.raises(RuntimeError, match="mirrored no host KV"):
        mirror_group_host_kv(
            uuids=["u1"],
            prefix_states={},
            trajectory=True,
            group_size=2,
            rank=1,
            world_size=2,
            local_world_size=2,
            global_batch=SimpleNamespace(get_sequence=lambda u: SimpleNamespace(uuid=u)),
            host_views={},
            wave=None,
            prefix_state_owner=SimpleNamespace(install_state=lambda *a: None),
            traj_store=SimpleNamespace(),
            owns_host_kv=lambda seq: False,
            finalize_trajectory_frontiers=lambda: finalized.append(1),
            recurrent_record_mirror_payload=lambda uuids: {},
            adopt_recurrent_record_mirror=lambda payload: None,
            reserve_trajectory_arenas=lambda uuids: {},
            trajectory_restore_payload=lambda: {},
            trajectory_session_summary=lambda: {},
            fold_trajectory_session_groups=lambda gathered: folded.append(list(gathered)),
            adopt_mirrored_trajectory_arenas=lambda payload: None,
            trajectory_group_geometry=lambda: (0, 1),
            dist_module=fake_dist,
        )
    assert len(folded) == 2


def test_prefill_mirror_keeps_gather_unconditional_and_fold_before_leader_return() -> None:
    tree = ast.parse(Path(prefill_mirror.__file__).read_text(encoding="utf-8"))
    fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "mirror_group_host_kv"
    )
    gather_line = next(
        node.lineno
        for node in ast.walk(fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "all_gather_object"
    )
    fold_line = next(
        node.lineno
        for node in ast.walk(fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "fold_trajectory_session_groups"
    )
    leader_line = next(
        node.lineno
        for node in ast.walk(fn)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "leader" for t in node.targets)
    )
    assert gather_line < fold_line < leader_line
