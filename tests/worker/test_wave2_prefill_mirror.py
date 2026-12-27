"""Direct CPU tests for ``batchgen.worker.prefill_mirror`` (Wave 3 Lane 3E-1)."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from batchgen.worker import prefill_mirror
from batchgen.worker.prefill_mirror import MODULE_CONTRACT, mirror_group_host_kv
from batchgen.worker.prefill_state import PrefillRuntimeState
from batchgen.worker.prefix_reuse_state import PrefixReuseState
from batchgen.worker.rank_context import RankContext
from batchgen.worker.state.trajectory_store import TrajectoryStore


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
    assert "batchgen.distributed.decode_dp_group" in MODULE_CONTRACT["allowed_collaborators"]
    assert "batchgen.worker.prefill_state" in MODULE_CONTRACT["allowed_collaborators"]
    assert "batchgen.worker.prefix_reuse_state" in MODULE_CONTRACT["allowed_collaborators"]
    assert "batchgen.worker.rank_context" in MODULE_CONTRACT["allowed_collaborators"]
    assert "batchgen.worker.state.trajectory_store" in MODULE_CONTRACT["allowed_collaborators"]
    assert "batchgen.worker.engine.batchgen_worker" not in MODULE_CONTRACT["allowed_collaborators"]


def test_mirror_group_host_kv_is_noop_when_group_size_is_one() -> None:
    called = []
    fake_dist = _FakeDist(world_size=1)
    rank_ctx = RankContext(
        rank=0, world_size=1, local_rank=0, local_world_size=1, decode_group_size=1
    )
    mirror_group_host_kv(
        uuids=["s1"],
        trajectory=True,
        rank_ctx=rank_ctx,
        global_batch=SimpleNamespace(get_sequence=lambda u: called.append(u)),
        host_views={},
        prefill_state=PrefillRuntimeState(),
        prefix_reuse=PrefixReuseState(rank=0, world_size=1),
        traj_store=TrajectoryStore(),
        finalize_trajectory_frontiers=lambda: called.append("finalize"),
        reserve_trajectory_arenas=lambda uuids: {},
        adopt_mirrored_trajectory_arenas=lambda payload: None,
        dist_module=fake_dist,
    )
    assert fake_dist.gather_calls == 0
    assert called == []


def test_mirror_group_host_kv_folds_sessions_on_leader_and_errors_on_missing_payload() -> None:
    fake_dist = _FakeDist(world_size=2)
    folded = []
    finalized = []

    class _FakeTrajStore:
        kda_record_store = None
        trajectory_arena_payload = {}
        trajectory_mirrored_restores = {}

        def __init__(self, summary: dict) -> None:
            self._summary = summary

        def group_geometry(self, *, decode_attn_tp_size: int, rank: int) -> tuple:
            group_rank = rank % decode_attn_tp_size
            return decode_attn_tp_size, group_rank, group_rank == 0

        def session_summary(self, *, group_size: int, is_leader: bool, rank: int) -> dict:
            return dict(self._summary)

        def restore_payload(self, *, group_size: int, is_leader: bool, planned_boundary_for) -> dict:
            return {}

        def fold_session_groups(self, gathered, *, rank: int = 0) -> None:
            folded.append((rank, list(gathered)))

    # Leader with no uuids still publishes session summary and folds before returning.
    fake_dist.rank = 0
    leader_ctx = RankContext(
        rank=0, world_size=2, local_rank=0, local_world_size=2, decode_group_size=2
    )
    mirror_group_host_kv(
        uuids=[],
        trajectory=True,
        rank_ctx=leader_ctx,
        global_batch=SimpleNamespace(get_sequence=lambda u: None),
        host_views={},
        prefill_state=PrefillRuntimeState(),
        prefix_reuse=PrefixReuseState(rank=0, world_size=2),
        traj_store=_FakeTrajStore({"sess-1": 0}),
        finalize_trajectory_frontiers=lambda: finalized.append(0),
        dist_module=fake_dist,
    )
    assert finalized == [0]
    assert fake_dist.gather_calls == 1
    assert fake_dist.slots[0] == {"frontier_sessions": {"sess-1": 0}}
    assert len(folded) == 1 and folded[0][0] == 0

    # Follower with non-empty uuids when leader published summary-only payload fails loud.
    fake_dist.rank = 1
    follower_ctx = RankContext(
        rank=1, world_size=2, local_rank=1, local_world_size=2, decode_group_size=2
    )
    with pytest.raises(RuntimeError, match="mirrored no host KV"):
        mirror_group_host_kv(
            uuids=["u1"],
            trajectory=True,
            rank_ctx=follower_ctx,
            global_batch=SimpleNamespace(
                get_sequence=lambda u: SimpleNamespace(
                    uuid=u, decode_dp_group=0, assigned_rank=0
                )
            ),
            host_views={},
            prefill_state=PrefillRuntimeState(),
            prefix_reuse=PrefixReuseState(rank=1, world_size=2),
            traj_store=_FakeTrajStore({}),
            finalize_trajectory_frontiers=lambda: finalized.append(1),
            dist_module=fake_dist,
        )
    assert len(folded) == 2 and folded[1][0] == 1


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
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "fold_session_groups"
    )
    leader_line = next(
        node.lineno
        for node in ast.walk(fn)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "leader" for t in node.targets)
    )
    assert gather_line < fold_line < leader_line


def test_config_prefill_keeps_decode_group_ownership_separate_from_prefill_subset() -> None:
    """Under cross-group prefill (DP8 prefill + TP8 decode), every decode
    participant must bind and mirror the full decode group's sequences via
    owns_seq_fn, while owns_prefill_sequence filters only resident-EP sizing.
    """
    from batchgen.worker import prefill_engine

    tree = ast.parse(Path(prefill_engine.__file__).read_text(encoding="utf-8"))
    fn = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_config_prefill_for_batch"
    )
    owns_seq_assigns = [
        ast.unparse(node.value)
        for node in ast.walk(fn)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "owns_seq_fn" for t in node.targets)
    ]
    assert len(owns_seq_assigns) == 1
    assert "owns_prefill_sequence" not in owns_seq_assigns[0]
    assert "rank_ctx.owns_sequence" in owns_seq_assigns[0]


def test_prefill_engine_default_attn_group_size_prefers_prefill_group() -> None:
    from batchgen.worker.prefill_engine import PrefillEngine

    engine = PrefillEngine.__new__(PrefillEngine)
    engine._rank_ctx = RankContext(
        rank=0,
        world_size=8,
        local_rank=0,
        local_world_size=8,
        decode_group_size=8,
        prefill_group_size=1,
    )
    assert engine._attn_group_size(None) == 1
    assert engine._attn_group_size(4) == 4


def test_kv_capacity_engine_imports_sharded_replicated_host_kv_loader() -> None:
    kv_path = (
        Path(__file__).resolve().parents[2]
        / "batchgen"
        / "worker"
        / "kv_capacity_engine.py"
    )
    tree = ast.parse(kv_path.read_text(encoding="utf-8"))
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.module == "batchgen.kv_cache.dual_host_kv_coordinator"
        for alias in node.names
    }
    assert "load_replicated_host_kv_sharded" in imported


