"""The distributed indexer selection equals the replicated top-k, key for key.

CPU gloo processes: each rank holds the index scores of only the tokens it
owns (``KVOwnership``), builds its local top-k candidates exactly the way the
scorer side does (``-1`` positions / ``-inf`` scores for slots that name no
key), and ``dcp_select_topk`` must reproduce the replicated top-k of the full
sequence under the same tie-break (higher score first, then lower global
position):

* the union of the ranks' winners, mapped back to global positions, equals
  the replicated selection as a set per row (and both have min(k, n) keys);
* every winner a rank reports is a token that rank owns, at its true local
  position, in descending score order, ``-1``-padded past the count;
* ``holders`` matches the per-rank counts and is identical on every rank;
* candidate slot ORDER does not matter (odd ranks reverse theirs);
* exact ties (including ``-0.0`` vs ``0.0``) break by lower global position.
"""

import os
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from batchgen.ops.attention.mla.context_parallel import ContextParallelError, KVOwnership
from batchgen.ops.attention.mla.dcp_select import dcp_select_topk


def _full_scores(lengths, tie):
    """One score vector per row, every rank reproducing the same values."""
    rows = []
    for n in lengths:
        if tie:
            # Few distinct values -> ties everywhere, including across ranks.
            row = torch.randint(0, 3, (n,)).float() - 1.0
            # Half the zero scores become exact -0.0: equal to +0.0, so the
            # tie-break must still be by position, never by the sign bit.
            row[(row == 0) & (torch.arange(n) % 2 == 0)] = -0.0
        else:
            row = torch.randn(n)
        rows.append(row)
    return rows


def _reference_topk(row, k):
    """Replicated top-k with the contract tie-break, in exact python floats."""
    scores = row.tolist()
    order = sorted(range(len(scores)), key=lambda t: (-scores[t], t))
    return order[: min(k, len(scores))]


def _local_candidates(own, rank, row, k):
    """What the integration hands dcp_select_topk: the rank's local top-k with
    scores, dead slots as position -1 / score -inf."""
    owned = [t for t in range(row.numel()) if own.owner(t) == rank]
    order = sorted(owned, key=lambda t: (-float(row[t]), t))[:k]
    scores = torch.full((k,), float("-inf"), dtype=torch.float32)
    positions = torch.full((k,), -1, dtype=torch.long)
    for slot, t in enumerate(order):
        scores[slot] = row[t]
        positions[slot] = own.local_position(t)
    return scores, positions


def _worker(rank, group_size, interleave, init_file, lengths, k, tie, out_path):
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=group_size
    )
    try:
        torch.manual_seed(20261129)  # every rank builds the same full problem
        own = KVOwnership(group_size, interleave)
        rows = _full_scores(lengths, tie)
        per_row = [_local_candidates(own, rank, row, k) for row in rows]
        scores = torch.stack([s for s, _ in per_row])
        positions = torch.stack([p for _, p in per_row])
        if rank % 2 == 1:  # candidate slot order must not matter
            scores = scores.flip(1).contiguous()
            positions = positions.flip(1).contiguous()
        sel = dcp_select_topk(
            scores,
            positions,
            ownership=own,
            rank=rank,
            group=dist.group.WORLD,
            k=k,
            # The non-IPC fallback must still return all short-row winners.
            total_seqlen=torch.tensor(lengths, dtype=torch.int32) if k == 2048 else None,
        )
        assert sel.local_positions.shape == (len(lengths), k)
        assert sel.counts.dtype == torch.int32
        assert sel.holders.shape == (group_size, len(lengths))
        torch.save(
            (sel.local_positions, sel.counts, sel.holders), f"{out_path}.{rank}"
        )
    finally:
        dist.destroy_process_group()


def _check_group(group_size, interleave, lengths, k, tie):
    torch.manual_seed(20261129)
    own = KVOwnership(group_size, interleave)
    rows = _full_scores(lengths, tie)

    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(
            _worker,
            args=(
                group_size,
                interleave,
                os.path.join(tmp, "init"),
                lengths,
                k,
                tie,
                os.path.join(tmp, "result"),
            ),
            nprocs=group_size,
            join=True,
        )
        results = [torch.load(f"{os.path.join(tmp, 'result')}.{r}")
                   for r in range(group_size)]

    holders0 = results[0][2]
    for positions, counts, holders in results:
        assert torch.equal(holders, holders0)  # identical on every rank

    for b, (n, row) in enumerate(zip(lengths, rows)):
        reference = set(_reference_topk(row, k))
        union = []
        for rank, (positions, counts, holders) in enumerate(results):
            count = int(counts[b])
            kept = positions[b, :count].tolist()
            assert (positions[b, count:] == -1).all(), (rank, b)
            assert all(p >= 0 for p in kept), (rank, b)
            winners = [own.global_position(int(p), rank) for p in kept]
            assert all(own.owner(t) == rank for t in winners), (rank, b)
            # Descending score, ties by lower global position, within the rank.
            keys = [(-float(row[t]), t) for t in winners]
            assert keys == sorted(keys), (rank, b)
            assert bool(holders0[rank, b]) == (count > 0), (rank, b)
            union.extend(winners)
        assert len(union) == len(set(union)) == min(k, n), b
        assert set(union) == reference, b


@pytest.mark.parametrize(
    "group_size, interleave",
    [(2, 64), (2, 3), (8, 64), (8, 3)],
)
def test_distributed_selection_equals_replicated_topk(group_size, interleave):
    k = 16
    # Mixed lengths: rows only rank 0 holds, rows shorter than k, a row of
    # exactly k keys, ragged multi-cycle rows, and a whole-cycle row.
    lengths = [
        1,
        min(k - 1, interleave),
        k,
        interleave + 1,
        3 * group_size * interleave + 7,
        2 * group_size * interleave,
    ]
    _check_group(group_size, interleave, lengths, k, tie=False)


def test_eight_rank_selection_at_k31_topk_boundary():
    # Exercise real Gloo collectives with the serving page and score widths,
    # including one empty row and a row that only the first rank owns.
    _check_group(8, 64, [0, 1, 2047, 2048, 2049, 4096], 2048, tie=False)


@pytest.mark.parametrize("group_size, interleave", [(2, 64), (8, 4)])
def test_exact_ties_break_by_lower_global_position(group_size, interleave):
    k = 16
    lengths = [k, 4 * group_size * interleave + 5, 2 * group_size * interleave]
    _check_group(group_size, interleave, lengths, k, tie=True)


@pytest.mark.parametrize(
    "mutate, error",
    [
        (lambda a: a.update(scores=torch.zeros(2, 4, dtype=torch.float64)),
         ContextParallelError),
        (lambda a: a.update(positions=torch.zeros(2, 3, dtype=torch.long)),
         ContextParallelError),
        (lambda a: a.update(positions=torch.zeros(2, 4, dtype=torch.float32)),
         ContextParallelError),
        (lambda a: a.update(rank=8), ContextParallelError),
        (lambda a: a.update(k=0), ContextParallelError),
        (lambda a: a.update(k=True), ContextParallelError),
    ],
)
def test_contract_violations_are_named_errors(mutate, error):
    args = dict(
        scores=torch.zeros(2, 4, dtype=torch.float32),
        positions=torch.zeros(2, 4, dtype=torch.long),
        rank=0,
        k=4,
    )
    mutate(args)
    with pytest.raises(error):
        dcp_select_topk(
            args["scores"],
            args["positions"],
            ownership=KVOwnership(8, 64),
            rank=args["rank"],
            group=None,
            k=args["k"],
        )
