"""Cross-node migration must not change trajectory-book reservations.

Every rank keeps its own QueryBook allocator over one token store shared by
the ranks of its node. Admission binds every admitted sequence on every rank
of every node, and completion or rejection releases it on every rank, so the
allocators of all ranks evolve identically. Migration moves token content
only.

Each simulated rank runs ``KVCapacityEngine(KVCapacityState())`` and
``TrajectoryStore`` directly from a ``DecodePhaseContext`` across threads,
with point-to-point messages and barriers provided by an in-process fake of
``torch.distributed``.
"""

import importlib
import sys
import threading
import types
from collections import defaultdict
from queue import Queue
from types import MethodType, SimpleNamespace

import pytest
import torch

from tests.triton_cpu_stub import install_triton_cpu_stub

install_triton_cpu_stub()


def _install_native_loader_stub() -> None:
    if "batchgen.native_loader" in sys.modules:
        return
    try:
        importlib.import_module("batchgen.native_loader")
    except Exception:
        stub = types.ModuleType("batchgen.native_loader")
        stub.core_engine = SimpleNamespace()
        sys.modules["batchgen.native_loader"] = stub


_install_native_loader_stub()

import batchgen.worker.kv_capacity_engine as kv_capacity_engine_module  # noqa: E402
from batchgen.query_book import QueryBook, QueryBookPoolCapacityError  # noqa: E402
from batchgen.sequence import SequenceEntry  # noqa: E402
from batchgen.worker.admission.context import (  # noqa: E402
    DecodePhaseContext,
    RankFacts,
    SchedulingState,
)
from batchgen.worker.gpu_residency import GpuResidencySet  # noqa: E402
from batchgen.worker.kv_capacity_engine import KVCapacityEngine  # noqa: E402
from batchgen.worker.kv_capacity_state import KVCapacityState  # noqa: E402
from batchgen.worker.kv_migration_types import MigrationOp  # noqa: E402
from batchgen.worker.rank_context import RankContext  # noqa: E402
from batchgen.worker.sequence_table import SequenceTable  # noqa: E402
from batchgen.worker.trajectory_store import TrajectoryStore  # noqa: E402

LOCAL_WORLD_SIZE = 2
NUM_NODES = 2
WORLD_SIZE = LOCAL_WORLD_SIZE * NUM_NODES
PAGE_TOKENS = 4
CONTEXT = 16  # four pages per reservation
PAGE_COUNT = 40
TIMEOUT_S = 30


class _FakeDist:
    """Point-to-point queues and a world barrier for threads acting as ranks."""

    def __init__(self, world_size):
        self._barrier = threading.Barrier(world_size, timeout=TIMEOUT_S)
        self._channels = defaultdict(Queue)
        self._local = threading.local()

    def reset(self):
        self._barrier = threading.Barrier(WORLD_SIZE, timeout=TIMEOUT_S)

    def bind_rank(self, rank):
        self._local.rank = rank

    def abort(self):
        self._barrier.abort()

    def barrier(self, *args, **kwargs):
        self._barrier.wait()

    def send(self, tensor, dst, group=None):
        self._channels[(self._local.rank, dst)].put(tensor.clone())

    def recv(self, tensor, src, group=None):
        tensor.copy_(self._channels[(src, self._local.rank)].get(timeout=TIMEOUT_S))


class _HostKV:
    """Host-KV lifecycle view that carries one page of placeholder KV."""

    def read_sequence_kv_to_cpu(self, global_idx):
        return torch.zeros((1, 4), dtype=torch.float32), torch.empty(0)

    def write_sequence_kv_from_cpu(self, global_idx, k, v):
        pass

    def register_sequences(self, global_indices):
        pass

    def allocate_pages_for_sequences(self, requests):
        pass

    def release_sequence_pages(self, global_indices):
        pass


class _GlobalBatch:
    def __init__(self):
        self._sequences = {}

    def add(self, seq):
        self._sequences[seq.uuid] = seq

    def get_sequence(self, uuid):
        return self._sequences.get(uuid)

    def assign_rank(self, uuid, rank):
        self._sequences[uuid].assigned_rank = rank


def _node(rank):
    return rank // LOCAL_WORLD_SIZE


def _make_cluster():
    storages = [
        torch.zeros((PAGE_COUNT, PAGE_TOKENS), dtype=torch.int32)
        for _ in range(NUM_NODES)
    ]
    fake = _FakeDist(WORLD_SIZE)
    ranks = []
    for rank in range(WORLD_SIZE):
        traj = TrajectoryStore()
        traj.trajectory_book = QueryBook(
            capacity_bytes=PAGE_COUNT * PAGE_TOKENS * QueryBook.TOKEN_BYTES,
            page_tokens=PAGE_TOKENS,
            storage=storages[_node(rank)],
        )
        pool = _GlobalBatch()
        seq_table = SequenceTable()
        host_view = _HostKV()
        gpu_resident = GpuResidencySet()
        kv_state = KVCapacityState(gpu_residency_set=gpu_resident)
        kv_state.update_host_kv_views(worker_view=host_view)
        kv_engine = KVCapacityEngine(kv_state, seq_table=seq_table)
        rank_ctx = RankContext(
            rank=rank,
            world_size=WORLD_SIZE,
            local_rank=rank % LOCAL_WORLD_SIZE,
            local_world_size=LOCAL_WORLD_SIZE,
            decode_group_size=1,
        )
        ctx = DecodePhaseContext(
            facts=RankFacts(
                rank=rank,
                world_size=WORLD_SIZE,
                local_rank=rank % LOCAL_WORLD_SIZE,
                local_world_size=LOCAL_WORLD_SIZE,
                rank_ctx=rank_ctx,
                attn_tp_size=1,
                device="cpu",
                page_size=PAGE_TOKENS,
                decision_interval=8,
                enable_prefix_cache=False,
                enable_host_kv_eviction=False,
                host_kv_chunk_size=PAGE_TOKENS,
            ),
            sched=SchedulingState(
                pool=pool,
                seq_table=seq_table,
                trajectories=traj,
            ),
            gpu_kv=None,
            host_view=host_view,
            core_engine=None,
            gpu_resident=gpu_resident,
            prefix_coordinator=None,
            prefix_runtime=None,
            chunk_sizer=None,
        )
        ranks.append(
            SimpleNamespace(
                rank=rank,
                fake_dist=fake,
                ctx=ctx,
                kv_engine=kv_engine,
                kv_state=kv_state,
                global_batch=pool,
                seq_table=seq_table,
                _traj=traj,
                _trajectory_book=traj.trajectory_book,
                query_book={},
            )
        )
    return ranks


def _admit(workers, prompts, owners):
    """Replay worker admission: bind_batch + write_prompt on every rank."""
    uuids = list(prompts)
    for worker in workers:
        for global_idx, uuid in enumerate(uuids, start=len(worker.global_batch._sequences)):
            length = len(prompts[uuid])
            seq = SimpleNamespace(
                uuid=uuid, global_idx=global_idx, assigned_rank=owners[uuid],
                host_pages_allocated=1, host_owned_pages=1, host_token_capacity=PAGE_TOKENS,
                prompt_length=length, original_prompt_length=length,
                current_context_length=length, decoded_length=0,
                text="", input_ids=None, decoded_tokens=None, kv_token_budget=CONTEXT,
                _buffer_slot=-1, log_event=lambda *args, **kwargs: None,
                PAGE_SIZE=PAGE_TOKENS,
            )
            # The real owner methods (never re-implemented in tests): the
            # rebalance under test commits the migrated host reservation and
            # rebases the length pair through the SequenceEntry owner.
            seq.commit_host_reservation = MethodType(
                SequenceEntry.commit_host_reservation, seq
            )
            seq.rebase_decoded_length = MethodType(
                SequenceEntry.rebase_decoded_length, seq
            )
            seq.assign_buffer_slot = MethodType(SequenceEntry.assign_buffer_slot, seq)
            seq.restore_migrated_lengths = MethodType(
                SequenceEntry.restore_migrated_lengths, seq
            )
            worker.global_batch.add(seq)
        slots = worker._trajectory_book.bind_batch(uuids, [CONTEXT] * len(uuids))
        for uuid, slot in zip(uuids, slots):
            worker._trajectory_book.write_prompt(slot, torch.tensor(prompts[uuid]))
            worker.global_batch.get_sequence(uuid)._buffer_slot = slot
    for uuid, owner in owners.items():
        workers[owner].seq_table.bind(uuid)


def _decode(workers, uuid, owner, tokens):
    """The owning rank appends generated tokens; every rank syncs the length."""
    book = workers[owner]._trajectory_book
    for token in tokens:
        book.append_token(book.slot_for(uuid), token)
    for worker in workers:
        worker.global_batch.get_sequence(uuid).decoded_length += len(tokens)


def _migrate(workers, migrations):
    """Run ``KVCapacityEngine._rebalance_host_kv`` on every rank concurrently."""
    fake = workers[0].fake_dist
    fake.reset()
    errors = [None] * WORLD_SIZE
    orig_dist = kv_capacity_engine_module.dist
    kv_capacity_engine_module.dist = fake

    def run(rank):
        fake.bind_rank(rank)
        w = workers[rank]
        try:
            w.kv_engine._rebalance_host_kv(
                w.ctx,
                True,
                w.query_book,
                _plan_kv_migration=lambda: list(migrations),
                _execute_kv_migrations_parallel=lambda migs: w.kv_engine._execute_kv_migrations_parallel(
                    w.ctx,
                    migs,
                    _get_or_create_gloo_group=lambda: None,
                    _execute_single_kv_migration=lambda uuid, from_rank, to_rank: w.kv_engine._execute_single_kv_migration(
                        w.ctx,
                        uuid,
                        from_rank,
                        to_rank,
                        _trajectory_tokens=w._traj.tokens,
                        _trajectory_slot=w._traj.slot_for_sequence,
                        _get_or_create_gloo_group=lambda: None,
                    ),
                ),
                _sync_sequence_metadata=lambda uuids: None,
                _bump_decode_row_epoch=w.seq_table.bump_row_epoch,
                _get_host_kv_utilization=lambda: {
                    "node_id": 0,
                    "num_used_pages": 0,
                    "num_total_pages": 1,
                    "free_percent": 100,
                },
            )
        except BaseException as exc:  # surfaced below with the rank
            errors[rank] = exc
            fake.abort()

    try:
        threads = [threading.Thread(target=run, args=(rank,)) for rank in range(WORLD_SIZE)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=2 * TIMEOUT_S)
    finally:
        kv_capacity_engine_module.dist = orig_dist
    assert not any(thread.is_alive() for thread in threads), "migration replay hung"
    root = [(rank, exc) for rank, exc in enumerate(errors)
            if exc is not None and not isinstance(exc, threading.BrokenBarrierError)]
    if root:
        rank, exc = root[0]
        raise AssertionError(f"rank {rank} failed during migration: {exc!r}") from exc
    assert all(exc is None for exc in errors), errors


def _page_range(worker, uuid):
    book = worker._trajectory_book
    if not book.has_sequence(uuid):
        return None
    return book._page_ranges[book.slot_for(uuid)]


def _tokens(worker, uuid):
    book = worker._trajectory_book
    return book.tokens(book.slot_for(uuid)).tolist()


def test_migrate_away_and_back_keeps_node_page_ranges_identical():
    workers = _make_cluster()
    prompts = {"s0": [11, 12, 13, 14, 15], "s1": [21, 22, 23]}
    _admit(workers, prompts, owners={"s0": 0, "s1": 3})
    _decode(workers, "s0", owner=0, tokens=[101, 102, 103])
    trajectory = prompts["s0"] + [101, 102, 103]

    _migrate(workers, [MigrationOp("s0", from_rank=0, to_rank=2, pages=1, host_pages=1)])
    _migrate(workers, [MigrationOp("s0", from_rank=2, to_rank=1, pages=1, host_pages=1)])
    late_prompts = {"s2": [31, 32, 33, 34, 35, 36]}
    _admit(workers, late_prompts, owners={"s2": 0})

    for node in range(NUM_NODES):
        ranks = [r for r in range(WORLD_SIZE) if _node(r) == node]
        for uuid in ("s0", "s1", "s2"):
            ranges = {r: _page_range(workers[r], uuid) for r in ranks}
            assert len(set(ranges.values())) == 1, (node, uuid, ranges)
    assert _tokens(workers[1], "s0") == trajectory
    for worker in workers:
        assert _tokens(worker, "s2") == late_prompts["s2"]
        assert _tokens(worker, "s1") == prompts["s1"]


def _evict_and_reenter(workers, uuid, owner):
    """Replay the eviction boundary and the all-rank re-entry validation."""
    owner_book = workers[owner]._trajectory_book
    owner_slot = owner_book.slot_for(uuid)
    reentry_len = owner_book.metadata(owner_slot).token_length
    owner_book.begin_reentry_turn(owner_slot, prompt_length=reentry_len)
    record = owner_book.metadata(owner_slot)
    state = {
        "prompt_length": reentry_len,
        "decoded_length": record.decoded_length,
        "trajectory_token_length": record.token_length,
        "trajectory_decoded_length": record.decoded_length,
    }
    for worker in workers:
        seq = worker.global_batch.get_sequence(uuid)
        seq.prompt_length = reentry_len
        if worker.rank != owner:
            worker._traj.sync_seq_metadata(seq, state)
        # Mirrors the re-entry loop in _config_prefill_for_batch, which runs on
        # every rank for every re-entering sequence of the wave.
        book = worker._trajectory_book
        if not book.has_sequence(uuid):
            raise QueryBookPoolCapacityError(
                f"Rank {worker.rank}: re-entry of {uuid} has no trajectory slot"
            )
        slot = worker._traj.slot_for_sequence(seq)
        assert book.metadata(slot).token_length >= seq.prompt_length
        book.begin_reentry_turn(slot, prompt_length=seq.prompt_length)


def test_reentry_after_on_hold_migration_finds_a_reservation_on_every_rank():
    workers = _make_cluster()
    prompts = {"s0": [41, 42, 43, 44], "s1": [51, 52]}
    _admit(workers, prompts, owners={"s0": 1, "s1": 2})
    _decode(workers, "s0", owner=1, tokens=[201, 202])

    # s0 is ON_HOLD (host KV only) when the planner moves it to node 1.
    _migrate(workers, [MigrationOp("s0", from_rank=1, to_rank=3, pages=1, host_pages=1)])
    _evict_and_reenter(workers, "s0", owner=3)

    for worker in workers:
        assert worker._trajectory_book.turns(worker._trajectory_book.slot_for("s0"))[-1] \
            .prompt_length == len(prompts["s0"]) + 2
    assert _tokens(workers[3], "s0") == prompts["s0"] + [201, 202]


def test_free_extents_stay_equal_across_nodes_after_migrations():
    workers = _make_cluster()
    prompts = {"s0": [1, 2, 3], "s1": [4, 5], "s2": [6, 7, 8, 9]}
    _admit(workers, prompts, owners={"s0": 0, "s1": 1, "s2": 2})
    _decode(workers, "s1", owner=1, tokens=[61])

    _migrate(workers, [
        MigrationOp("s0", from_rank=0, to_rank=2, pages=1, host_pages=1),
        MigrationOp("s2", from_rank=2, to_rank=1, pages=1, host_pages=1),
    ])
    _migrate(workers, [MigrationOp("s1", from_rank=1, to_rank=3, pages=1, host_pages=1)])

    extents = {rank: list(w._trajectory_book._free_extents) for rank, w in enumerate(workers)}
    assert len({tuple(value) for value in extents.values()}) == 1, extents
    assert {w._trajectory_book.free_page_count for w in workers} == {
        PAGE_COUNT - 3 * (CONTEXT // PAGE_TOKENS)
    }


def test_receiving_rank_without_admission_reservation_fails_by_name():
    workers = _make_cluster()
    _admit(workers, {"s0": [7, 8, 9]}, owners={"s0": 0})
    destination = workers[2]._trajectory_book
    destination.release(destination.slot_for("s0"))

    with pytest.raises(AssertionError, match="no admission reservation"):
        _migrate(workers, [MigrationOp("s0", from_rank=0, to_rank=2, pages=1, host_pages=1)])
