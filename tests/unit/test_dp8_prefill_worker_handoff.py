"""CPU checks for disjoint prefill groups handing a wave to shared decode."""

import ast
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from itertools import count
from pathlib import Path
from threading import Barrier, local
from types import SimpleNamespace
from typing import List, Tuple

import pytest
import torch
import torch.distributed as dist

from batchgen.contracts.parallel_declaration import (
    ModuleParallelism,
    PhaseLayout,
    ServerLayout,
)
from batchgen.prefix_reuse import trajectory_commit, trajectory_restore
from batchgen.prefix_reuse.kda_record_map import (
    KDARecordMapGeometry,
    KDARecordSharedMap,
)
from batchgen.prefix_reuse.kda_record_store import (
    KDARecordMissing,
    KDARecordStateInvalid,
)
from batchgen.worker.state.query_book import QueryBook
from batchgen.sequence import SequenceEntry
from batchgen.worker import kda_lifecycle
from batchgen.worker.admission import decode_entry as _decode_entry_mod
from batchgen.worker.admission.prefill_selection import (
    _make_prefill_selection_request,
)
from batchgen.worker.prefill import PrefillScheduler
from batchgen.worker.prefill_engine import PrefillDeploymentConfig, PrefillEngine
from batchgen.worker.prefill_mirror import mirror_group_host_kv
from batchgen.worker.prefill_state import PrefillRuntimeState
from batchgen.worker.prefix_reuse_state import PrefixReuseState
from batchgen.worker.rank_context import RankContext
from batchgen.worker.rank_sync_engine import (
    StreamedPrefillSync,
    require_phase_group,
)
from batchgen.worker.state.sequence_table import SequenceTable
from batchgen.worker.state.trajectory_store import TrajectoryStore
from tests.unit import test_kda_record_store as kda
from tests.unit import test_trajectory_restore as frontier

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_worker_methods(names, namespace):
    path = REPO_ROOT / "batchgen" / "worker" / "engine" / "batchgen_worker.py"
    tree = ast.parse(path.read_text())
    cls = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "BatchGenWorker"
    )
    wanted = set(names)
    selected = [
        node for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    assert len(selected) == len(wanted), wanted - {n.name for n in selected}
    scope = {"__name__": __name__, **namespace}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), scope)
    return {name: scope[name] for name in names}


@pytest.fixture
def kda_wave(monkeypatch):
    """One allocator, eight views of its durable map and real CPU state pools."""
    # Only the copy-engine transfers and CUDA events are simulated.
    def copy_rows(source, destination):
        destination.copy_(source)

    monkeypatch.setattr(trajectory_commit, "_copy_kda_rows_to_host", copy_rows)
    monkeypatch.setattr(trajectory_restore, "_copy_kda_rows_from_host", copy_rows)
    monkeypatch.setattr(trajectory_commit, "_PREFILL_STAGING_TARGET_BYTES", 8192)
    monkeypatch.setattr(trajectory_restore, "_RESTORE_STAGING_TARGET_BYTES", 8192)
    host = frontier._FakeHostView(num_pages=512, page_bytes=4096)
    pseudo_ids = count(-1, -1)
    host_args = dict(
        host_views_provider=lambda: {
            0: trajectory_commit._SnapshotHostView(host, (0,), host.page_bytes, 512)
        },
        next_pseudo_sid=lambda: next(pseudo_ids),
    )
    region = bytearray()

    def shared_map(pages):
        geometry = KDARecordMapGeometry(
            capacity=8, group_ids=(0,), pages_per_group=pages, unit_count=8,
            host_page_bytes_all_layers=host.page_bytes,
        )
        if not region:
            region.extend(bytes(KDARecordSharedMap.required_bytes(geometry)))
        return KDARecordSharedMap(region, geometry=geometry)

    full = replace(kda._full_profile(), num_heads=96, conv_dim=96 * 4)
    shard = replace(full, num_heads=12, conv_dim=12 * 4)
    decode = [kda._state_manager(shard, 2, "vk") for _ in range(8)]
    prefill = [None] * 8
    trajectories = [TrajectoryStore() for _ in range(8)]
    stores = []
    for rank, traj in enumerate(trajectories):
        # Admission prices the record before the ephemeral pool exists.
        psm = SimpleNamespace(
            get_prefill_kda_state_manager=lambda r=rank: prefill[r],
            get_decode_kda_state_manager=lambda r=rank: decode[r],
        )
        store = traj.build_kda_record_store(
            rank=rank, parallel_manager=psm, group_geometry=(8, rank, rank == 0),
            prefill_group_geometry=(1, 0, True), unit_count=8,
            page_tokens=frontier.PAGE_TOKENS, host_page_bytes_all_layers=host.page_bytes,
            shared_map_factory=shared_map, **host_args,
        )
        assert store._write_unit_indices == tuple(range(8))
        assert store._snapshot_reader.profile == full
        assert store._state_writer.profile == shard
        cuda = kda._FakePrefillCUDA()
        cuda.allow_copy.set()
        store._snapshot_reader._torch = kda._make_fake_cuda_torch(cuda, [])
        store._state_writer._torch = kda._make_fake_cuda_torch(kda._FakeRestoreCUDA(), [])
        stores.append(store)
    stores[0].reserve(7)
    mirror = stores[0].mirror_payload([7])
    for store in stores[1:]:
        store.adopt(mirror)
    return SimpleNamespace(
        stores=stores, trajectories=trajectories, prefill=prefill, decode=decode,
        full=full, host=host, host_args=host_args,
    )


def _write_peer_kda(wave):
    """A follower writes the entire sequence, then drops its prefill pool."""
    source = wave.prefill[5] = kda._state_manager(wave.full, 1, "kv")
    wave.decode[5].allocate_state_item(100)
    frontier._seed_slot(source, 7, seed=93)
    writer = wave.stores[5]
    chunks = writer._snapshot_reader.read_slot(7)
    tokens = len(frontier.BASE_PROMPT)
    written = kda_lifecycle.offload_prefill_states(writer, [(7, tokens)])
    assert written == (7,) and not wave.stores[0].is_written(7)
    for rank, store in enumerate(wave.stores):
        store.mark_external_written(7, tokens)
        assert store.record_for(7).token_count == tokens
        assert store.record_for(7).written_bytes == (wave.full.total_bytes if rank == 5 else 0)
        assert store.retain_written() == ((7,) if rank == 0 else ())
    kda_lifecycle.free_prefill_states(
        writer, wave.trajectories[5].free_prefill_kda_sequences, written, rank=5
    )
    assert not source.has_sequence_state_item(7)
    assert wave.decode[5].has_sequence_state_item(100)
    wave.prefill[5] = None
    return chunks


def test_kda_peer_write_and_decode_unit_per_rank(kda_wave):
    wave = kda_wave
    chunks = _write_peer_kda(wave)
    units = trajectory_commit.split_chunks_into_units(
        chunks, profile=wave.full, unit_count=8
    )
    for rank, store in enumerate(wave.stores):
        entry = store.shared_map.get(7)
        assert entry.owner_rank == 0 and entry.written and entry.retained
        assert entry.token_count == len(frontier.BASE_PROMPT)
        assert kda_lifecycle.restore_decode_states(
            store, [7], group_size=8, group_rank=rank, rank=rank
        ) == (7,)
        manager = wave.decode[rank]
        pools = (manager.get_recurrent_tensors().transpose(-1, -2), *manager.get_conv_tensors())
        slot = manager.get_sequence_state_item(7)
        assert kda._pool_slot_bytes(pools, slot) == kda._chunk_bytes(units[rank])


def test_external_write_rejects_unknown_invalid_and_conflicting_metadata(kda_wave):
    store = kda_wave.stores[0]
    with pytest.raises(KDARecordMissing):
        store.mark_external_written(8, 1)
    for sid, length in [(-1, 8), (7.5, 8), (7, 0), (7, -1), (7, True)]:
        with pytest.raises(KDARecordStateInvalid):
            store.mark_external_written(sid, length)
    assert not store.is_written(7)
    store.mark_external_written(7, 8)
    store.mark_external_written(7, 8)
    with pytest.raises(KDARecordStateInvalid):
        store.mark_external_written(7, 9)
    assert store.shared_map.get(7).token_count == 8


def test_kda_refuses_decode_width_pool_for_disjoint_prefill(kda_wave):
    kda_wave.prefill[3] = kda_wave.decode[3]
    with pytest.raises(trajectory_commit.TrajectorySnapshotShapeMismatch):
        kda_wave.stores[3].write_rank_units(7, token_count=8)


def test_frontier_reads_host_shards_and_restores_full_prefill_slots(kda_wave):
    wave = kda_wave
    runtime = SimpleNamespace(
        group_specs=[SimpleNamespace(raw_page_tokens=frontier.PAGE_TOKENS)],
        host_page_bytes_all_layers=wave.host.page_bytes,
    )
    committers = [
        traj.build_committer(
            rank=r, runtime=runtime, group_geometry=(8, r, r == 0),
            unit_count=8, **wave.host_args,
        )
        for r, traj in enumerate(wave.trajectories)
    ]
    for committer in committers:
        with pytest.raises(KDARecordStateInvalid):
            committer._snapshot_reader.read_slot(7)
    expected = _write_peer_kda(wave)
    # All prefill pools are gone. Each rank can only read its host shard.
    tokens = frontier.BASE_PROMPT
    namespace = frontier.NAMESPACE
    arena = committers[0].reserve_arena(
        sequence_id=7, prefix_page_count=2, namespace_digest=namespace,
        frontier_token_ids=tokens,
    )
    assert arena.pseudo_sid != wave.stores[0].record_for(7).arena.pseudo_sid
    for follower in committers[1:]:
        follower.adopt_arena(sequence_id=7, arena=arena)
        follower.write_units(
            sequence_id=7, frontier_token_ids=tokens, prompt_token_count=len(tokens)
        )
    committers[0].commit(
        sequence_id=7, frontier_token_ids=tokens, prompt_token_count=len(tokens),
        namespace_digest=namespace, page_ids_by_group=frontier.FRONTIER_PAGES,
        owning_group_id=0,
    )
    assert len(committers[0].finalize().installed) == 1
    for follower in committers[1:]:
        follower.finalize()
    wave.stores[0].release(7)
    for store in wave.stores[1:]:
        store.drop_mirror(7)

    leader = wave.trajectories[0]
    restorer = leader.build_restorer(rank=0, **wave.host_args)
    for rank in (0, 4):
        sid = 10 + rank
        attachment = restorer.lookup(
            namespace_digest=namespace, prompt_token_ids=tokens + (99,), sequence_id=sid
        )
        manager = wave.prefill[rank] = kda._state_manager(wave.full, 1, "kv")
        if rank == 0:
            restorer.restore(attachment, serving_group_id=0, compute_cached_tokens=len(tokens))
        else:
            leader.trajectory_attachments[sid] = attachment
            entry = leader.restore_payload(
                group_size=8, is_leader=True, planned_boundary_for=lambda _: len(tokens)
            )[sid]
            peer = wave.trajectories[rank]
            peer.build_restorer(rank=rank, **wave.host_args).restore_mirrored_units(
                sequence_id=sid, arena=peer.arena_from_payload(entry),
                layout=committers[rank].unit_layout, session_key=entry["session_key"],
                boundary_tokens=entry["boundary_tokens"], lcp_tokens=entry["lcp_tokens"],
                owning_group_id=entry["owning_group_id"], serving_group_id=0,
                compute_cached_tokens=len(tokens),
            )
            leader.release_attachments([sid])
        assert restorer.live_attachments == 0
        slot = manager.get_sequence_state_item(sid)
        assert b"".join(frontier._slot_chunks(manager, slot)) == kda._chunk_bytes(expected)
        assert not wave.decode[rank].has_sequence_state_item(sid)


@pytest.mark.parametrize("size", [1, 8])
def test_equal_groups_keep_the_declared_single_manager(size):
    manager = kda._state_manager(kda._full_profile(), 2, "kv")
    released = []
    owner = SimpleNamespace(
        state_manager=manager, slot_manager=object(), free_sequences=released.extend
    )
    traj = TrajectoryStore(recurrent_state_owner=lambda: owner)
    store = traj.build_kda_record_store(
        rank=0, group_geometry=(size, 0, True), prefill_group_geometry=(size, 0, True),
        parallel_manager=SimpleNamespace(), unit_count=8, host_views_provider=lambda: {},
        next_pseudo_sid=lambda: -1, page_tokens=4, host_page_bytes_all_layers=4096,
        shared_map_factory=lambda pages: SimpleNamespace(
            pages_per_group=pages, unit_count=8, host_page_bytes_all_layers=4096,
            generation=0, entries=dict,
        ),
    )
    assert store._snapshot_reader._state_manager() is manager
    assert store._state_writer._manager() is manager
    assert store._write_unit_indices == tuple(range(8 // size))
    traj.free_prefill_kda_sequences([7])
    traj.free_kda_sequences([8])
    assert released == [7, 8]


@pytest.fixture(scope="module")
def worker_class():
    # Exercise the real BatchGenWorker methods without importing the CUDA/UCX runtime.
    namespace = dict(
        torch=torch, dist=dist, logging=logging, require_phase_group=require_phase_group,
        SequenceEntry=SequenceEntry, List=List, Tuple=Tuple,
        _decode_entry_mod=_decode_entry_mod,
    )
    methods = _load_worker_methods(
        [
            "_assign_decode_dp_groups",
            "_sync_prefill_handoff", "_decode_attention_group", "_prefill_attention_group",
            "_prefill_pass_alignment", "_prefill_group_pool_budgets",
            "_run_prefill_padding_passes",
        ],
        namespace,
    )
    return type("Worker", (), methods)


def _worker(worker_class, rank, prefill=1, world=8):
    worker = worker_class()
    worker.rank = rank
    worker.world_size = world
    worker.local_world_size = 8
    worker.rank_ctx = RankContext(rank, world, rank % 8, 8, 8, prefill)
    worker.parallel_manager = SimpleNamespace()
    worker.enable_prefix_cache = False
    worker._debug_state_values = None
    worker._server_prefill_token_cap = lambda: 64
    worker._owns_host_kv = worker.rank_ctx.owns_host_kv
    worker._prefix = PrefixReuseState(rank=rank, world_size=world)
    worker._traj = TrajectoryStore()
    worker._prefill_state = PrefillRuntimeState()
    worker.seq_table = SequenceTable()
    worker._phase_runtime = SimpleNamespace(
        server_layout=SimpleNamespace(
            prefill=SimpleNamespace(attention=SimpleNamespace(group_size=prefill)),
            decode=SimpleNamespace(attention=SimpleNamespace(group_size=8)),
        )
    )
    worker._cross_transport = SimpleNamespace(replica_plan_installed=False)
    worker.engine_config = None
    worker.feed_watchdog = lambda: None
    worker.sequences = {}
    batch_cls = type(
        "_FakeBatch",
        (SimpleNamespace,),
        {"__iter__": lambda self: iter(worker.sequences.values())},
    )
    worker.global_batch = batch_cls(get_sequence=worker.sequences.get)
    worker._local_to_uuid_map = {}
    worker._prefill_engine = PrefillEngine(
        prefill_state=worker._prefill_state,
        prefix_reuse=worker._prefix,
        traj_store=worker._traj,
        seq_table=worker.seq_table,
        phase_runtime=worker._phase_runtime,
    )
    worker._prefill_engine.bind_runtime(
        config=PrefillDeploymentConfig(
            kv_dtype=torch.bfloat16,
            huggingface_ckpt_name="test",
            model_name="test",
            torch_device=torch.device("cpu"),
            enable_prefix_cache=False,
            enable_prepack=True,
            enable_host_kv_eviction=False,
        ),
        rank_ctx=worker.rank_ctx,
        parallel_manager=worker.parallel_manager,
        global_batch=worker.global_batch,
    )
    worker._prefill_engine._prefill_prefix_pool_enabled = lambda: False
    worker._prefill_engine._prefix_rank_packing_mode = lambda seqs: False
    worker._prefill_engine.prefix_rank_cost_profile_for_seqs = lambda seqs: None
    return worker


class _Collective:
    """Eight CPU ranks must enter every collective in the same order."""

    def __init__(self, monkeypatch):
        self.caller = local()
        self.barrier = Barrier(8, timeout=20)
        self.values = [None] * 8
        monkeypatch.setattr(dist, "all_gather_object", self.gather)
        monkeypatch.setattr(dist, "all_reduce", self.maximum)

    def run(self, operation):
        def enter(rank):
            self.caller.rank = rank
            return operation(rank)

        with ThreadPoolExecutor(max_workers=8) as pool:
            return list(pool.map(enter, range(8)))

    def gather(self, out, value, group=None):
        assert group is None and len(out) == 8
        self.values[self.caller.rank] = value
        self.barrier.wait()
        out[:] = self.values
        self.barrier.wait()

    def maximum(self, tensor, op, group):
        assert op == dist.ReduceOp.MAX
        assert tensor.dtype == torch.int64 and tensor.numel() == 1
        values = [None] * 8
        self.gather(values, tensor.item(), group)
        tensor.fill_(max(values))


@pytest.mark.parametrize("prefill", [1, 2, 4])
def test_prefill_partition_with_one_allocator_per_decode_group(worker_class, prefill):
    workers = [_worker(worker_class, rank, prefill, world=16) for rank in range(16)]
    for rank in range(16):
        seq = SequenceEntry(str(rank), rank, 3, 7)
        seq.assigned_rank = rank
        workers[0].sequences[seq.uuid] = seq
        workers[0]._assign_decode_dp_groups([seq.uuid])
        assert seq.decode_dp_group == rank // 8
        owners = [w.rank for w in workers if w.rank_ctx.owns_prefill_sequence(seq)]
        assert owners == list(range(rank - rank % prefill, rank - rank % prefill + prefill))
        group_start = rank - rank % 8
        assert [w.rank for w in workers if w.rank_ctx.owns_sequence(seq)] == list(
            range(group_start, group_start + 8)
        )
        assert [w.rank for w in workers if w._owns_host_kv(seq)] == [group_start]
    seq.assigned_rank = 1
    with pytest.raises(RuntimeError, match="changed its assigned decode group"):
        workers[0]._assign_decode_dp_groups([seq.uuid])


def _layout(prefill, decode=8, experts=8):
    def attention(size):
        return ModuleParallelism("dp" if size == 1 else "tp", "resident", group_size=size)

    return ServerLayout(
        prefill=PhaseLayout("prefill", attention(prefill), ModuleParallelism(
            "ep", "streamed", group_size=experts,
        ), 8),
        decode=PhaseLayout("decode", attention(decode), ModuleParallelism(
            "ep", "resident", group_size=experts,
        ), 8),
    )


@pytest.mark.parametrize("size", [1, 8])
def test_equal_groups_use_original_ownership_and_no_new_collectives(worker_class, size):
    worker = _worker(worker_class, 3, prefill=size)
    ctx = worker.rank_ctx = RankContext(3, 8, 3, 8, size)
    seq = SimpleNamespace(assigned_rank=4, decode_dp_group=0)
    assert ctx.owns_prefill_sequence(seq) == ctx.owns_sequence(seq) == (size == 8)
    assert StreamedPrefillSync.from_layout(
        _layout(size, size), worker.parallel_manager, device="cpu", world_size=8
    ) is None
    worker._sync_prefill_handoff([0], ())


@pytest.mark.parametrize("prefill", [1, 2])
def test_first_token_and_reentry_handoff(worker_class, monkeypatch, prefill):
    collective = _Collective(monkeypatch)
    storage = torch.zeros((32, 4), dtype=torch.int32)
    workers = [_worker(worker_class, rank, prefill) for rank in range(8)]
    for worker in workers:
        book = QueryBook(storage.nbytes, page_tokens=4, storage=storage)
        worker._traj.trajectory_book = book
        worker.written = {}
        worker._traj.kda_record_store = SimpleNamespace(
            record_for=worker.written.__getitem__,
            mark_external_written=lambda sid, n, w=worker: w.written.update(
                {sid: SimpleNamespace(token_count=n)}
            ),
        )
        for index, owner in enumerate([7, 2, 5]):
            seq = SequenceEntry(f"seq-{index}", 17 + index, 3, 1 if index == 0 else 6)
            seq.assigned_rank = owner
            seq.assign_decode_group(0)
            worker.sequences[seq.uuid] = seq
            worker._local_to_uuid_map[index] = seq.uuid
            slot = book.bind(seq.uuid, 12)
            book.write_prompt(slot, torch.tensor([10, 11, 12], dtype=torch.int32))
            if index == 1:
                book.append_token(slot, 42)
                seq.advance_one_token()
                seq.mirror_prompt_length(4)
                book.begin_reentry_turn(slot, prompt_length=4)
            if worker.rank_ctx.owns_prefill_sequence(seq):
                book.append_token(slot, 20 + index)
                seq.advance_one_token()
                seq.eos_reached = index == 2
                seq._rep_last_token = 20 + index
                seq._rep_count = 1
                worker.written[seq.global_idx] = SimpleNamespace(token_count=seq.prompt_length)

    def handoff(rank):
        worker = workers[rank]
        worker._sync_prefill_handoff(range(3), tuple(worker.written))

    collective.run(handoff)
    for worker in workers:
        book = worker._traj.trajectory_book
        assert {sid: record.token_count for sid, record in worker.written.items()} == {
            17: 3, 18: 4, 19: 3,
        }
        for index, seq in enumerate(worker.sequences.values()):
            slot = worker._traj.slot_for(seq.uuid)
            expected = [42, 21] if index == 1 else [20 + index]
            assert book.generated_tokens(slot).tolist() == expected
            assert book.last_generated_token(slot).item() == expected[-1]
            assert book.metadata(slot).decoded_length == seq.decoded_length == len(expected)
            assert book.metadata(slot).token_length == seq.current_context_length == 3 + len(expected)
            assert book.turns(slot)[-1].generated_length == 1
            assert seq.eos_reached == (index == 2)
            assert (seq._rep_last_token, seq._rep_count) == (expected[-1], 1)
            assert seq.check_completion(22) == (index != 1)
            if index == 1:
                book.append_token(slot, 99)
                assert book.generated_tokens(slot).tolist() == [42, 21, 99]
                assert [turn.generated_length for turn in book.turns(slot)] == [1, 2]


def _pooled_wave(rank, prompts):
    from batchgen.prefix_reuse.wave_plan import plan_wave_prefix_sharing
    from batchgen.prefix_reuse.wave_runtime import PoolWave

    plan = plan_wave_prefix_sharing(
        prompts, block_tokens=4, pool_pages=8, chunk_tokens=9, same_chunk_ancestors=True,
    )
    ids = [10 * rank + i for i in range(len(prompts))]
    return PoolWave(plan, prompts, [str(sid) for sid in ids], ids, 4, 16)


def _waves():
    return {
        1: _pooled_wave(1, [list(range(100, 108)) + tail for tail in (
            [1, 2, 3, 4, 5], [6, 7, 8, 9, 10],
        )]),
        3: _pooled_wave(3, [[13, 14, 15, 16, 4], [13, 14, 15, 16, 7]]),
    }


def test_idle_allocator_mirrors_all_sequences_but_only_the_local_wave(worker_class, monkeypatch):
    from tests.unit.test_k3_prefix_pool_group import FakeBackend, FakeView

    collective = _Collective(monkeypatch)
    workers = [_worker(worker_class, rank) for rank in range(8)]
    backends = [FakeBackend(100), FakeBackend(900)]
    waves = _waves()
    workers[0]._prefill_state.update_pool_state(pool_group_waves=waves)
    for worker in workers:
        worker.views = {g: FakeView(backend, worker.rank) for g, backend in enumerate(backends)}
        worker._traj.kda_record_store = SimpleNamespace(
            mirror_payload=lambda gids: {str(gid): gid for gid in gids},
            adopt=lambda entries, w=worker: setattr(w, "mirrored", entries),
        )
        worker._prefill_state.update_pool_state(
            pool_page_budget=16 + worker.rank,
            pool_state_slots=33 - worker.rank,
        )
        prompts = {}
        for rank, wave in waves.items():
            for sid, prompt in zip(wave.global_ids, wave.prompts, strict=True):
                seq = SequenceEntry(str(sid), sid, len(prompt), 3)
                seq.assigned_rank = rank
                seq.assign_decode_group(0)
                worker.sequences[seq.uuid] = seq
                prompts[seq.uuid] = torch.tensor(prompt)
        worker._trajectory_tokens = lambda seq, length, p=prompts: p[seq.uuid][:length]
        assert worker._prefill_engine._prefill_pool_group() is None

    leader = workers[0]
    uuids = list(leader.sequences)
    ids = [int(u) for u in uuids]
    for view in leader.views.values():
        view.register_sequences(ids)
        view.allocate_pages_for_sequences([(sid, 4) for sid in ids])
    states = {}
    for wave in waves.values():
        for index, sid in enumerate(wave.global_ids):
            shared = sum(wave.plan.segments[i].tokens for i in wave.chains[index])
            states[sid] = leader._prefix.new_sequence_state(
                lookup_result=None, attached_tokens=shared, compute_cached_tokens=shared,
            )
            leader._prefix.install_state(sid, states[sid])
    assert leader._prefill_engine._prefill_pool_segment_host_pages() == 3
    leader._prefill_engine._allocate_prefill_pool_host_pages(leader.views, states)
    segment_sids = [sid for wave in waves.values() for sid in wave.segment_sids.values()]
    assert len(segment_sids) == len(set(segment_sids)) == 2
    assert all(sid < 0 for sid in segment_sids)
    for view in leader.views.values():
        pages = [page for row in view.table.values() for page in row]
        assert len(pages) == len(set(pages))

    def mirror(rank):
        worker = workers[rank]
        limits = worker._prefill_group_pool_budgets()
        mirror_group_host_kv(
            uuids=uuids,
            rank_ctx=worker.rank_ctx,
            global_batch=worker.global_batch,
            host_views=worker.views,
            prefill_state=worker._prefill_state,
            prefix_reuse=worker._prefix,
            traj_store=worker._traj,
            prefix_states=worker._prefix.prefix_sequence_states,
            dist_module=dist,
            trajectory_tokens=worker._trajectory_tokens,
        )
        return limits

    for limits in collective.run(mirror):
        assert limits == {rank: (16 + rank, 33 - rank) for rank in range(8)}
    for worker in workers:
        if worker.rank:
            assert worker.mirrored == {str(sid): sid for sid in ids}
        for g, view in worker.views.items():
            assert view.build_page_table(ids) == leader.views[g].build_page_table(ids)
            for sid in ids:
                mirrored = worker._prefix.prefix_sequence_states[sid]
                assert mirrored.shared_page_ids_for_group(g) == states[sid].shared_page_ids_for_group(g)
        wave = worker._prefill_state.pool_wave
        if worker.rank in waves:
            expected = waves[worker.rank]
            assert wave is not expected and wave.prompts == expected.prompts
            assert wave.segment_sids == expected.segment_sids
            assert wave.segment_host_pages == expected.segment_host_pages
            for view in worker.views.values():
                assert set(view.table) == set(ids) | set(wave.segment_sids.values())
        else:
            assert wave is None


@pytest.mark.parametrize("pooled", [True, False])
def test_unequal_pass_counts_and_ep_participation(worker_class, monkeypatch, pooled):
    collective = _Collective(monkeypatch)
    waves = _waves()
    inputs = {1: [8, 5, 5], 3: [6]}

    def run(rank):
        worker = _worker(worker_class, rank)
        events = []
        manager = worker.parallel_manager
        manager.run_streamed_sp8_transport_only_prefill = pytest.fail
        manager.set_streamed_sp8_local_rows_pad = lambda n: events.append(("pad", n))
        manager.run_streamed_sp8_empty_prefill_pass = lambda n: events.append(("empty", n))
        sync = worker._streamed_prefill_sync = StreamedPrefillSync.from_layout(
            _layout(1), manager, device="cpu", world_size=8,
        )
        if pooled:
            wave = waves.get(rank)
            worker._prefill_state.update_pool_state(pool_wave=wave)
            rows = [sum(item.tokens for item in chunk.items) for chunk in wave.plan.chunks] if wave else []
            batch = list(range(len(wave.prompts))) if wave else []
        else:
            rows = inputs.get(rank, [])
            batch = list(range(len(rows)))
            for i, length in enumerate(rows):
                worker.sequences[str(i)] = SequenceEntry(str(i), i, length + 4, 2)
                worker.seq_table.bind(str(i), i)
                worker._prefix.install_state(i, SimpleNamespace(compute_cached_tokens=4))

            def plan(lengths, full, cached, **kwargs):
                assert lengths == rows
                return [(i, i + 1) for i in batch], None, False

            worker._prefill_engine._plan_prefill_micro_batches = plan
        local_count, global_count = worker._prefill_pass_alignment(batch)
        assert (local_count, global_count) == (len(rows), 3)
        def embed(ids):
            events.append(("forward", ids.numel()))
            return ids.float().unsqueeze(-1)

        model = SimpleNamespace(
            model=SimpleNamespace(embed_tokens=embed, layers=[], norm=lambda x: x),
            lm_head=SimpleNamespace(weight=torch.ones((1, 1)), bias=None),
        )
        worker._prefill_engine.bind_runtime(model=model)
        worker._prefill_engine._record_unsharded_epilogue_gather = pytest.fail
        for i, n in enumerate(rows):
            tail = None if pooled and rank == 1 and i == 0 else [n - 1]
            logits = worker._prefill_engine._prefill_model_pass(
                torch.arange(n), tail, lmhead_fp32=False, streamed_prefill=sync
            )
            if tail is None:
                assert logits is None
            else:
                assert logits.item() == n - 1
        weight_events = []
        worker._weight_passes = SimpleNamespace(
            scope=nullcontext,
            begin=lambda **options: weight_events.append(options),
            end=lambda: weight_events.append("end"),
        )
        worker._cross_transport = SimpleNamespace(replica_plan_installed=True)
        padding = global_count - local_count
        worker._run_prefill_padding_passes(padding, sync)
        assert weight_events == [
            event for i in range(padding)
            for event in ({"carry": i + 1 < padding, "produce_only": False}, "end")
        ]
        return events

    for rank, events in enumerate(collective.run(run)):
        expected = []
        rows = inputs.get(rank, [])
        for i, maximum in enumerate([8, 5, 5]):
            if i < len(rows):
                expected.extend([("pad", maximum), ("forward", rows[i]), ("pad", None)])
            else:
                expected.append(("empty", maximum))
        assert events == expected


def test_ep_group_and_forward_failure_reset(monkeypatch):
    group = object()
    events = []
    monkeypatch.setattr(dist, "get_world_size", lambda pg: 8 if pg is group else 16)

    def reduce(tensor, op, **kwargs):
        assert kwargs["group"] is group
        if tensor.item() > 0:
            tensor.fill_(21)

    monkeypatch.setattr(dist, "all_reduce", reduce)
    manager = SimpleNamespace(_weight_tp_group=group)
    with pytest.raises(RuntimeError, match="run_streamed_sp8_empty_prefill_pass"):
        StreamedPrefillSync.from_layout(_layout(1), manager, device="cpu", world_size=16)
    manager.set_streamed_sp8_local_rows_pad = events.append
    manager.run_streamed_sp8_empty_prefill_pass = pytest.fail
    sync = StreamedPrefillSync.from_layout(_layout(1), manager, device="cpu", world_size=16)
    sync.forward(0)

    def fail():
        raise ArithmeticError("forward failed")

    with pytest.raises(ArithmeticError, match="forward failed"):
        sync.forward(4, fail)
    assert events == [21, None]
    manager._weight_tp_group = None
    with pytest.raises(RuntimeError, match="process group"):
        StreamedPrefillSync.from_layout(_layout(1), manager, device="cpu", world_size=16)


def test_admission_charges_distinct_segment_copies_and_group_slots(worker_class):
    worker = _worker(worker_class, 0)
    ctx = SimpleNamespace(
        facts=SimpleNamespace(
            rank_ctx=worker.rank_ctx,
            attn_tp_size=8,
            local_world_size=8,
            enable_prefix_cache=False,
            max_step_tokens=1,
            crossing_reserve_pages=0,
        ),
        sched=SimpleNamespace(pool=worker.global_batch, trajectories=worker._traj),
        prefix=worker._prefix, wave_compute_tokens=1_000_000, prefill_attn_group_size=1,
    )
    for rank in (0, 1):
        seq = SequenceEntry(str(rank), rank, 2 * SequenceEntry.PAGE_SIZE, 1)
        seq.assigned_rank = rank
        seq.assign_decode_group(0)
        worker.sequences[seq.uuid] = seq

    def request():
        return _make_prefill_selection_request(
            ctx, ["0", "1"], {"0": ((123, 1),), "1": ((123, 1),)}, [100], 1, 0,
        )

    dp = request()
    pages = sum(PrefillScheduler.required_host_pages(c, dp) for c in dp.candidates)
    select = PrefillScheduler.select_prefill_batch
    assert select(replace(dp, per_node_host_free=(pages,))) == ["0", "1"]
    assert select(replace(dp, per_node_host_free=(pages - 1,))) == ["0"]
    ctx.prefill_attn_group_size = 2
    tp = request()
    assert select(replace(tp, per_node_host_free=(pages - 1,))) == ["0", "1"]
    assert select(replace(tp, per_rank_sequence_free=(2, 1) + (2,) * 6)) == ["0"]
    assert select(replace(tp, per_rank_sequence_free=(2,) * 8)) == ["0", "1"]


@pytest.mark.parametrize("different_page", [False, True])
def test_unpooled_mirrored_hit_needs_a_local_attachment(different_page):
    prefix = PrefixReuseState(rank=2, world_size=8)
    seq = SequenceEntry("hit", 3, 8, 1)
    prefix.install_state(3, prefix.new_sequence_state(
        lookup_result=None, attached_tokens=4, compute_cached_tokens=4,
        planned_shared_page_ids={0: (7,)},
    ))
    released = []
    span = SimpleNamespace(
        group_id=0, raw_end_token=4, pages=[SimpleNamespace(page_id=8 if different_page else 7)],
    )

    def lookup(namespace, ids):
        assert namespace == [31] and ids == [1, 2, 3, 4]
        return SimpleNamespace(
            attachment_handle=19, common_cached_tokens=4, materialization_spans=[span],
        )

    def attach():
        prefix.attach_mirrored_hits(
            [seq],
            runtime=SimpleNamespace(
                group_specs=[SimpleNamespace(group_id=0, raw_page_tokens=4)], namespace_digest=[31],
            ),
            coordinator=SimpleNamespace(lookup_and_attach=lookup, release_attachment=released.append),
            tokens_for=lambda seq, length: torch.arange(1, length + 1),
        )

    if different_page:
        with pytest.raises(RuntimeError, match="differs from mirrored"):
            attach()
        assert released == [19]
        assert prefix.prefix_sequence_states[3].attachment_handle == 0
    else:
        attach()
        assert released == []
        assert prefix.prefix_sequence_states[3].attachment_handle == 19
        assert prefix.prefix_sequence_states[3].compute_cached_tokens == 4


@pytest.mark.parametrize("prefill", [1, 8])
def test_writer_failure_rolls_back_all_replicas(worker_class, monkeypatch, prefill):
    collective = _Collective(monkeypatch)
    aborted = [None] * 8

    def run(rank):
        worker = _worker(worker_class, rank, prefill)
        worker._traj.kda_record_store = SimpleNamespace(
            abort_prefill_wave=lambda ids: aborted.__setitem__(rank, ids)
        )
        seq = SequenceEntry("seq", 17, 3, 1)
        seq.assigned_rank = 2
        seq.assign_decode_group(0)
        worker.sequences["seq"] = seq
        worker._local_to_uuid_map[0] = "seq"
        if prefill == 1:
            worker._traj.trajectory_book = SimpleNamespace(
                slot_for=lambda uuid: 0,
                metadata=lambda slot: SimpleNamespace(token_length=3, decoded_length=0),
                last_generated_token=lambda slot: torch.tensor(1),
            )
        with pytest.raises(RuntimeError, match="unit 2"):
            worker._sync_prefill_handoff(
                [0], (), OSError("unit 2") if rank == 2 else None
            )

    collective.run(run)
    assert aborted == [(17,)] * 8
