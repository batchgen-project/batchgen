"""Unit tests covering extended state owners in Option A Wave 1C."""

from __future__ import annotations

from batchgen.worker.phase_runtime import PhaseRuntime
from batchgen.worker.graph_runtime import GraphRuntime
from batchgen.worker.state.trajectory_store import TrajectoryStore
from batchgen.worker.prefix_reuse_state import PrefixReuseState


def test_phase_runtime_extensions():
    runtime = PhaseRuntime()
    assert runtime.phase is None
    assert runtime.decode_padding_bsz == 0

    runtime.update_phase_state(
        phase="decode",
        live_phase_key="phase-1",
        decode_padding_bsz=16,
    )
    assert runtime.phase == "decode"
    assert runtime.live_phase_key == "phase-1"
    assert runtime.decode_padding_bsz == 16


def test_graph_runtime_extensions():
    graph_rt = GraphRuntime()
    assert graph_rt.criticality_probe is None
    assert not graph_rt.decode_graph_ladder_logged

    graph_rt.update_graph_state(
        criticality_probe="probe-1",
        decode_graph_ladder_logged=True,
    )
    assert graph_rt.criticality_probe == "probe-1"
    assert graph_rt.decode_graph_ladder_logged


def test_trajectory_store_extensions():
    traj_store = TrajectoryStore()
    assert traj_store.buffer_pool is None
    assert traj_store.max_pool_size == 0

    traj_store.update_trajectory_buffer_state(
        buffer_pool="pool-obj",
        max_pool_size=1024,
        input_ids_pool_size_gb=2.5,
    )
    assert traj_store.buffer_pool == "pool-obj"
    assert traj_store.max_pool_size == 1024
    assert traj_store.input_ids_pool_size_gb == 2.5


def test_prefix_reuse_state_extensions():
    pref_state = PrefixReuseState(rank=0, world_size=1)
    assert pref_state.prefix_cache_coordinator is None
    assert pref_state.prefix_cache_debug_stats is False
    assert pref_state.shared_prefix_admission is True

    pref_state.update_prefix_cache_state(
        coordinator="coord-obj",
        debug_stats=True,
        shared_prefix_admission=False,
    )
    assert pref_state.prefix_cache_coordinator == "coord-obj"
    assert pref_state.prefix_cache_debug_stats is True
    assert pref_state.shared_prefix_admission is False


def test_trajectory_store_direct_owner_kda_and_frontier_helpers():
    from types import SimpleNamespace
    from batchgen.sequence import SequenceBatch, SequenceEntry
    from batchgen.worker.rank_context import RankContext

    reserved = []
    rolled = []
    adopted = []
    retained = []
    store = SimpleNamespace(
        record_pages=3,
        reserve=reserved.append,
        rollback_reserved=rolled.extend,
        mirror_payload=lambda gids: {gid: {"pages": [1]} for gid in gids},
        adopt=adopted.append,
        retain_written=lambda: retained.append(1),
    )
    traj = TrajectoryStore()
    traj.kda_record_store = store

    pool = SequenceBatch()
    pool.add_sequence(SequenceEntry(uuid="s1", global_idx=11, prompt_length=8, max_decode_length=4))
    rank_ctx = RankContext(
        rank=0, world_size=2, local_rank=0, local_world_size=2, decode_group_size=2
    )

    assert traj.kda_record_pages_per_sequence() == 3
    traj.reserve_kda_records(["s1"], global_batch=pool)
    assert reserved == [11]
    assert traj.kda_mirror_payload(["s1"], global_batch=pool) == {11: {"pages": [1]}}
    traj.adopt_kda_mirror({11: {"pages": [1]}}, rank_ctx=rank_ctx)
    assert adopted == [{11: {"pages": [1]}}]
    traj.retain_written_kda_records()
    assert retained == [1]
    traj.rollback_kda_record_reservations([11])
    assert rolled == [11]
