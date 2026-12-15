"""The serve-group map, the local rows and the KDA state must agree (G>1).

``rank_in_decode_group`` resolves ownership from each rank's OWN copy of the
``decode_dp_group`` map, while ``_get_local_indices_for_uuids`` resolves a wave
from ``_uuid_to_local_map`` alone and silently skips what it cannot find. So
two independent failures used to surface only as ``KeyError: Sequence <n> has
no KDA state item`` from ``prepare_decode_step``, on a rank that never ran the
sequence's prefill: a map that diverged across ranks, and a local row that
disagrees with the map. Both are checked directly through the real admission
and ``SequenceTable`` owners here.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from batchgen.distributed.decode_dp_group import (
    decode_group_plan_digest,
    first_group_disagreement,
)
from batchgen.worker.admission.decode_entry import (
    check_decode_dp_group_plan_identical,
)
from batchgen.worker.rank_context import RankContext
from tests.worker.worker_fakes import make_rank_context, make_sequence_table


WORKER_DIR = Path(__file__).resolve().parents[2] / "batchgen" / "worker"


class _Dist:
    """``dist.all_gather`` replaced by a scripted per-round answer."""

    def __init__(self, rounds):
        self.rounds = [list(values) for values in rounds]
        self.calls = 0

    def all_gather(self, out, tensor):
        if self.calls >= len(self.rounds):
            raise AssertionError("unexpected extra all_gather")
        values = self.rounds[self.calls]
        self.calls += 1
        assert len(out) == len(values), (len(out), len(values))
        for slot, value in zip(out, values):
            slot.copy_(torch.tensor(value, dtype=slot.dtype))


class _Batch:
    def __init__(self, seqs):
        self._by_uuid = {seq.uuid: seq for seq in seqs}

    def get_sequence(self, uuid):
        return self._by_uuid.get(uuid)

    def __iter__(self):
        return iter(self._by_uuid.values())


def _seq(uuid, global_idx, group, *, assigned_rank=0):
    return SimpleNamespace(
        uuid=uuid, global_idx=global_idx, decode_dp_group=group,
        assigned_rank=assigned_rank, prompt_length=128,
    )


def _rank_ctx(*, rank: int, world_size: int, G: int) -> RankContext:
    return make_rank_context(
        rank=rank,
        world_size=world_size,
        local_world_size=world_size,
        decode_group_size=G,
    )


def _engine_method_body(rel_path: str, class_name: str | None, func_name: str) -> str:
    tree = ast.parse((WORKER_DIR / rel_path).read_text(encoding="utf-8"))
    if class_name is None:
        fn = next(
            n for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == func_name
        )
    else:
        cls = next(
            n for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == class_name
        )
        fn = next(
            n for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name == func_name
        )
    return "\n".join(ast.unparse(stmt) for stmt in fn.body)


# --------------------------------------------------------------- digest --- #


def test_digest_depends_on_the_map_not_the_enumeration_order():
    forward = [(0, 0), (1, 1), (2, 0), (3, 1)]
    shuffled = [(2, 0), (0, 0), (3, 1), (1, 1)]
    assert decode_group_plan_digest(forward) == decode_group_plan_digest(shuffled)


def test_digest_separates_one_moved_sequence():
    base = [(0, 0), (1, 1), (2, 0)]
    moved = [(0, 0), (1, 0), (2, 0)]
    assert decode_group_plan_digest(base) != decode_group_plan_digest(moved)


def test_digest_separates_unstamped_from_group_zero():
    assert (decode_group_plan_digest([(7, None)])
            != decode_group_plan_digest([(7, 0)]))


def test_digest_separates_a_missing_sequence():
    assert (decode_group_plan_digest([(0, 0), (1, 0)])
            != decode_group_plan_digest([(0, 0)]))


def test_first_disagreement_is_none_when_every_rank_agrees():
    assert first_group_disagreement([0, 1, 2], [[0, 1, 0], [0, 1, 0]]) is None


def test_first_disagreement_names_the_lowest_diverging_sequence():
    named = first_group_disagreement(
        [4, 5, 6], [[0, 1, 1], [0, 0, 1], [0, 1, 1]]
    )
    assert named == (5, (1, 0, 1))


def test_first_disagreement_refuses_ragged_views():
    with pytest.raises(ValueError, match="entries for 3 sequences"):
        first_group_disagreement([0, 1, 2], [[0, 1, 0], [0, 1]])


# ------------------------------------------------- map agreement check --- #


def _two_group_seqs():
    return [_seq(f"u{i}", i, i % 2) for i in range(4)]


def test_identical_maps_pass_with_one_collective():
    seqs = _two_group_seqs()
    digest = decode_group_plan_digest(
        [(seq.global_idx, seq.decode_dp_group) for seq in seqs]
    )
    fake = _Dist([[[digest, 4], [digest, 4]]])
    check_decode_dp_group_plan_identical(
        [seq.uuid for seq in seqs],
        _Batch(seqs),
        device=torch.device("cpu"),
        collective=fake,
        rank_ctx=_rank_ctx(rank=0, world_size=2, G=8),
    )
    assert fake.calls == 1


def test_diverged_map_names_the_first_disagreeing_sequence():
    seqs = _two_group_seqs()
    local = decode_group_plan_digest(
        [(seq.global_idx, seq.decode_dp_group) for seq in seqs]
    )
    # Same sequence count on both ranks, so the second round compares the
    # group vectors column by column: rank 1 put global_idx 1 on group 0.
    fake = _Dist([
        [[local, 4], [local + 1, 4]],
        [[0, 1, 0, 1], [0, 0, 0, 1]],
    ])
    with pytest.raises(RuntimeError) as excinfo:
        check_decode_dp_group_plan_identical(
            [seq.uuid for seq in seqs],
            _Batch(seqs),
            device=torch.device("cpu"),
            collective=fake,
            rank_ctx=_rank_ctx(rank=0, world_size=2, G=8),
        )
    message = str(excinfo.value)
    assert "diverged across ranks" in message
    assert "first disagreement global_idx=1" in message
    # This rank's own view leads, then the gathered ones: it put global_idx 1
    # on group 1, rank 1 put it on group 0.
    assert "groups_by_rank=(1, 1, 0)" in message
    assert fake.calls == 2


def test_diverged_counts_report_without_a_second_collective():
    seqs = _two_group_seqs()
    local = decode_group_plan_digest(
        [(seq.global_idx, seq.decode_dp_group) for seq in seqs]
    )
    fake = _Dist([[[local, 4], [local + 1, 3]]])
    with pytest.raises(RuntimeError, match=r"sequence counts \[3, 4\]"):
        check_decode_dp_group_plan_identical(
            [seq.uuid for seq in seqs],
            _Batch(seqs),
            device=torch.device("cpu"),
            collective=fake,
            rank_ctx=_rank_ctx(rank=0, world_size=2, G=8),
        )
    assert fake.calls == 1


def test_pure_dp_and_single_rank_run_no_collective():
    seqs = _two_group_seqs()
    uuids = [seq.uuid for seq in seqs]
    fake = _Dist([])
    check_decode_dp_group_plan_identical(
        uuids,
        _Batch(seqs),
        device=torch.device("cpu"),
        collective=fake,
        rank_ctx=_rank_ctx(rank=0, world_size=2, G=1),
    )
    check_decode_dp_group_plan_identical(
        uuids,
        _Batch(seqs),
        device=torch.device("cpu"),
        collective=fake,
        rank_ctx=_rank_ctx(rank=0, world_size=1, G=8),
    )
    assert fake.calls == 0


def test_unstamped_sequence_still_enters_the_digest():
    seqs = [_seq("u0", 0, 0), _seq("u1", 1, None)]
    stamped = decode_group_plan_digest([(0, 0), (1, 1)])
    fake = _Dist([
        [[stamped, 2], [stamped, 2]],
        [[0, 1], [0, 1]],
    ])
    # Both peers reported the stamped map; this rank's own copy still has
    # global_idx 1 unstamped, so its local digest differs and is refused.
    with pytest.raises(RuntimeError) as excinfo:
        check_decode_dp_group_plan_identical(
            ["u0", "u1"],
            _Batch(seqs),
            device=torch.device("cpu"),
            collective=fake,
            rank_ctx=_rank_ctx(rank=0, world_size=2, G=8),
        )
    assert "diverged across ranks" in str(excinfo.value)
    # The local group vector reports -1 for the unstamped sequence, which is
    # how the column comparison sees it against the peers' group 1.
    assert "first disagreement global_idx=1" in str(excinfo.value)


# ---------------------------------------------- binding/group equivalence --- #


def test_binding_matching_the_group_passes():
    # G=8, rank 3 -> group 0: it must hold exactly the group-0 sequences.
    seqs = [_seq("u0", 0, 0), _seq("u1", 1, 1), _seq("u2", 2, 0)]
    batch = _Batch(seqs)
    seq_table = make_sequence_table(("u0", "u2"))
    seq_table.check_binding_matches_group(
        [seq.uuid for seq in seqs],
        "unit",
        rank_ctx=_rank_ctx(rank=3, world_size=16, G=8),
        get_sequence=batch.get_sequence,
    )


def test_row_without_group_ownership_is_refused():
    # The crash shape: rank 3 (group 0) holds a row for a group-1 sequence,
    # whose KDA state item only group 1 ever created.
    seqs = [_seq("u0", 0, 0), _seq("u1", 1, 1)]
    batch = _Batch(seqs)
    seq_table = make_sequence_table(("u0", "u1"))
    with pytest.raises(RuntimeError) as excinfo:
        seq_table.check_binding_matches_group(
            ["u0", "u1"],
            "decode entry",
            rank_ctx=_rank_ctx(rank=3, world_size=16, G=8),
            get_sequence=batch.get_sequence,
        )
    message = str(excinfo.value)
    assert "[SCHED_INVARIANT] decode entry" in message
    assert "global_idx=1 group=1 bound=1 owns=0" in message
    assert "G=8, rank//G=0" in message


def test_owned_sequence_without_a_row_is_refused():
    seqs = [_seq("u0", 0, 1), _seq("u1", 1, 1)]
    batch = _Batch(seqs)
    seq_table = make_sequence_table(("u0",))
    with pytest.raises(RuntimeError,
                       match="global_idx=1 group=1 bound=0 owns=1"):
        seq_table.check_binding_matches_group(
            ["u0", "u1"],
            "prefill config",
            rank_ctx=_rank_ctx(rank=9, world_size=16, G=8),
            get_sequence=batch.get_sequence,
        )


def test_unstamped_group_with_a_row_is_refused():
    # An unstamped sequence is owned by nobody, so a row for it is a stale
    # binding from before a re-grouping.
    seqs = [_seq("u0", 0, None)]
    batch = _Batch(seqs)
    seq_table = make_sequence_table(("u0",))
    with pytest.raises(RuntimeError,
                       match="global_idx=0 group=None bound=1 owns=0"):
        seq_table.check_binding_matches_group(
            ["u0"],
            "decode entry",
            rank_ctx=_rank_ctx(rank=0, world_size=16, G=8),
            get_sequence=batch.get_sequence,
        )


def test_pure_dp_binding_check_is_a_noop():
    # G==1 binds on assigned_rank, which this check does not model.
    seqs = [_seq("u0", 0, None, assigned_rank=5)]
    batch = _Batch(seqs)
    seq_table = make_sequence_table(("u0",))
    seq_table.check_binding_matches_group(
        ["u0"],
        "decode entry",
        rank_ctx=_rank_ctx(rank=0, world_size=16, G=1),
        get_sequence=batch.get_sequence,
    )


def test_missing_sequences_are_skipped_not_refused():
    batch = _Batch([_seq("u0", 0, 0)])
    seq_table = make_sequence_table(("u0",))
    seq_table.check_binding_matches_group(
        ["u0", "gone"],
        "decode entry",
        rank_ctx=_rank_ctx(rank=0, world_size=16, G=8),
        get_sequence=batch.get_sequence,
    )


# --------------------------------------------------------- call sites --- #


def test_wave_selection_checks_the_map_before_it_derives_anything():
    body = _engine_method_body(
        "prefill_engine.py", "PrefillEngine", "_prepare_prefill_batch"
    )
    stamp = body.index("assign_decode_dp_groups(all_candidates)")
    check = body.index(
        "check_decode_dp_group_plan_identical(all_candidates, pool=global_batch, "
        "device=device, collective=dist, rank_ctx=rank_ctx)"
    )
    request = body.index("make_prefill_selection_request(")
    assert stamp < check < request


def test_prefill_config_checks_bindings_after_it_creates_them():
    body = _engine_method_body(
        "prefill_engine.py", "PrefillEngine", "_config_prefill_for_batch"
    )
    bind = body.index("bind_query_book_slot(uuid, seq, query_book=self._query_book, table=seq_table)")
    check = body.index("check_binding_matches_group(prefill_uuids")
    check_cb = body.index("check_local_binding_matches_group(prefill_uuids")
    assert bind < check
    assert bind < check_cb


def test_decode_entry_checks_bindings_before_resolving_local_rows():
    body = _engine_method_body(
        "decode_engine.py", None, "configure_decode_wave_local_rows_and_graphs"
    )
    check = body.index(
        "deps.seq_table.check_binding_matches_group(decode_uuids, 'decode entry',"
    )
    resolve = body.index(
        "local_decode_indices = IndexManager.get_local_indices_for_uuids(index_req, decode_uuids)"
    )
    assert check < resolve


def test_host_eviction_releases_the_kda_state_before_dropping_the_group():
    # Host eviction is carried out by the boundary executor.
    source = (WORKER_DIR / "admission" / "boundary_executor.py").read_text(
        encoding="utf-8"
    )
    release = source.index("kv._release_kda_state_slots(ctx, [int(seq.global_idx)])")
    drop = source.index("evict_from_decode_dp_group(seq)")
    assert release < drop
