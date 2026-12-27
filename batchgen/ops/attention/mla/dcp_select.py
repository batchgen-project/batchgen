# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                         #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
# ---------------------------------------------------------------------------- #

"""Distributed top-k selection for a context-parallel sparse-attention indexer.

Under decode context parallel (``kv_shard = "context_parallel"``) every rank
of the attention group stores, and therefore scores, only the index keys it
owns (``KVOwnership``). The model's selection is the GLOBAL top-k over the
whole sequence, so the group must agree on one winner set and each rank must
keep exactly the winners it stores:

    local top-k WITH scores over local keys      (the scorer's new scores out)
    -> one int64 sort key per candidate          (score + tie-break, packed)
    -> ONE all-gather over the attention group   ([B, w] int64)
    -> global top-k per row, identical on every rank
    -> this rank's winners' LOCAL positions (dense ``-1``-padded prefix, in
       descending score order) and a per-row count — what the sparse
       attention's position transform takes
    -> which ranks hold at least one winner of each row ([G, B] bool — the
       LSE merge's ``present``), from the winner set alone, nothing exchanged

Static shapes, no host synchronization, one collective: the whole selection
runs inside a captured decode graph (K8). It is model-agnostic — it depends
only on the ownership arithmetic and a process group — which is why it lives
beside ``context_parallel``/``kv_shard``/``lse_merge`` rather than under one
model.

**The sort key.** Score and position travel packed in one int64, so the
gather moves exactly the bytes of a (float32 score, int32 position) pair and
the global top-k needs no second tensor:

    high 32 bits: the score's order-preserving integer image (bits ``b`` of
        a non-negative float map to ``b``, of a negative float to
        ``-b - (2**31 + 1)``; integer order == float order)
    low 32 bits:  ``2**32 - 1 - global_position``

so int64 key order is exactly (score descending, then global position
ascending) — the deterministic tie-break. Key ties are impossible between
live candidates: global positions are unique across the group (ownership is
a partition) and within a rank's selection.

**Dead slots.** A candidate slot is live iff its local position is ``>= 0``
AND its score is ``> -inf`` — precisely the two paddings the scorer side
produces (``-1`` indices from the top-k kernels; ``-inf`` scores from
``gather_topk_scores`` for every slot that names no key, repair tails
included). Dead slots take the absolute minimum key, so they are selected
only when a row has fewer than ``k`` live keys in the whole group — exactly
the rows that must select ALL their keys, which this procedure gives without
a separate branch. ``-inf`` is reserved as the dead marker (a genuine DSA
logit is a finite sum of gated ReLU terms, and a NaN score is dead too since
``NaN > -inf`` is false).

**Caller contract (unverifiable without a collective, so stated):** every
rank passes the same ``[B, w]`` shape and the same ``k``; a live slot names a
key the rank actually stores; and ``w`` is wide enough that no potential
winner is truncated locally — ``w >= min(k, that rank's largest local
length)``, which ``w == k`` always satisfies. Positions are ``< 2**31``.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import NamedTuple, Optional

import torch

from .context_parallel import ContextParallelError, KVOwnership

logger = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def _warn_nvlink_fallback(operation, reason):
    logger.warning("DCP NVLink %s unavailable: %s", operation, reason)


def owner_of(own: KVOwnership, positions: torch.Tensor) -> torch.Tensor:
    """Rank that stores each global token position."""
    return torch.div(positions, own.interleave, rounding_mode="floor") % own.group_size


def local_positions(own: KVOwnership, positions: torch.Tensor) -> torch.Tensor:
    """Each global position's index in its owner's local KV."""
    run = torch.div(positions, own.interleave, rounding_mode="floor")
    return (
        torch.div(run, own.group_size, rounding_mode="floor") * own.interleave
        + positions % own.interleave
    )


def global_positions(own: KVOwnership, local: torch.Tensor, rank: int) -> torch.Tensor:
    """Inverse of ``local_positions`` for the tokens of ``rank``."""
    cycle = torch.div(local, own.interleave, rounding_mode="floor")
    return (cycle * own.group_size + rank) * own.interleave + local % own.interleave


_to_global = global_positions
_to_local = local_positions
_owner_of = owner_of

_DEAD_KEY = torch.iinfo(torch.int64).min
_POSITION_SPAN = 1 << 32
_SIGN_FOLD = (1 << 31) + 1


class DcpSelection(NamedTuple):
    """One layer step's global selection, as this rank consumes it.

    ``local_positions`` [B, k], the input positions' integer dtype: the LOCAL
        positions of the winners THIS rank owns, a dense prefix in descending
        score order (ties: lower global position first), ``-1`` beyond
        ``counts[b]``.
    ``counts`` [B] int32: winners this rank owns per row.
    ``holders`` [G, B] bool: rank ``g`` owns at least one winner of row ``b``
        — identical on every rank. IPC-skipped rows have no winners and use
        the step's presence mask for LSE merging.
    """

    local_positions: torch.Tensor
    counts: torch.Tensor
    holders: torch.Tensor


def dcp_select_topk(
    local_scores: torch.Tensor,
    local_positions: torch.Tensor,
    *,
    ownership: KVOwnership,
    rank: int,
    group,
    k: int,
    workspace=None,
    total_seqlen: Optional[torch.Tensor] = None,
) -> DcpSelection:
    """Global top-``k`` over the group's sharded index keys; see the module
    docstring.

    ``local_scores``    [B, w] float32: this rank's candidate scores.
    ``local_positions`` [B, w] int32/int64: the candidates' LOCAL positions
        in this rank's KV; a slot is dead iff its position is ``< 0`` or its
        score is ``-inf`` (or NaN). Read, never written.
    ``group``           the attention-group process group the KV is sharded
        over (``ownership.group_size`` ranks).
    ``workspace``    optional prepared IPC workspace. Its output views are
        valid until the next selection on that workspace.
    ``total_seqlen`` replicated global int32 [B], identical on every rank.
        IPC skips rows of length <= k, returning -1 positions and zero counts.
        Local shard lengths here would desynchronize the peer ring.
    """
    if not isinstance(ownership, KVOwnership):
        raise ContextParallelError(
            f"ownership must be a KVOwnership, got {type(ownership).__name__}"
        )
    group_size = ownership.group_size
    if not isinstance(rank, int) or isinstance(rank, bool) or not (
        0 <= rank < group_size
    ):
        raise ContextParallelError(
            f"rank {rank!r} is outside the context-parallel group of {group_size}"
        )
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ContextParallelError(f"k must be a positive int, got {k!r}")
    if local_scores.dim() != 2:
        raise ContextParallelError(
            f"local_scores must be [B, w], got {tuple(local_scores.shape)}"
        )
    if local_scores.dtype != torch.float32:
        raise ContextParallelError(
            f"local_scores must be float32, got {local_scores.dtype}"
        )
    if local_positions.shape != local_scores.shape:
        raise ContextParallelError(
            f"local_positions {tuple(local_positions.shape)} must match "
            f"local_scores {tuple(local_scores.shape)}"
        )
    if local_positions.dtype not in (torch.int32, torch.int64):
        raise ContextParallelError(
            f"local_positions must be int32 or int64, got {local_positions.dtype}"
        )
    if local_positions.device != local_scores.device:
        raise ContextParallelError(
            f"local_scores on {local_scores.device} but local_positions on "
            f"{local_positions.device}"
        )

    import torch.distributed as dist

    batch, width = (int(x) for x in local_scores.shape)
    device = local_scores.device

    if workspace is not None:
        if (rank, group_size) != (workspace.rank, workspace.size) or workspace.group is not group:
            raise ContextParallelError("IPC workspace must belong to this context-parallel group")
        if (device == workspace.device and 0 < batch <= workspace.max_batch
                and width <= workspace.max_width and k <= workspace.max_k):
            return DcpSelection(*workspace.dcp_topk_merge(
                local_scores, local_positions, k, ownership.interleave,
                total_seqlen=total_seqlen,
            ))
        _warn_nvlink_fallback("top-k", "candidates outside prepared geometry")
    elif local_scores.is_cuda:
        _warn_nvlink_fallback("top-k", "workspace was not prepared")

    # --- this rank's candidates as sort keys ------------------------------- #
    # + 0.0 canonicalizes -0.0 to +0.0 (every other value is unchanged): the
    # two are EQUAL scores and must tie-break by position, not by sign bit.
    # Zero scores are routine here — a DSA logit is a sum of gate * relu terms.
    scores = (local_scores + 0.0).contiguous()
    lpos = local_positions.to(torch.long)
    live = (lpos >= 0) & (scores > float("-inf"))
    gpos = _to_global(ownership, lpos.clamp(min=0), rank)
    bits = scores.view(torch.int32).to(torch.long)
    score_key = torch.where(bits >= 0, bits, -bits - _SIGN_FOLD)
    key = score_key * _POSITION_SPAN + (_POSITION_SPAN - 1 - gpos)
    key = torch.where(live, key, torch.full_like(key, _DEAD_KEY)).contiguous()

    # --- the one collective ------------------------------------------------ #
    gathered = key.new_empty((group_size * batch, width))
    dist.all_gather_into_tensor(gathered, key, group=group)
    all_keys = (
        gathered.view(group_size, batch, width)
        .permute(1, 0, 2)
        .reshape(batch, group_size * width)
    )

    # --- global top-k, identical on every rank ----------------------------- #
    # k may exceed the gathered width only when it exceeds the group's whole
    # key capacity; the surplus slots are structurally dead.
    select = min(k, group_size * width)
    win_keys = torch.topk(all_keys, select, dim=1, sorted=True).values
    win_live = win_keys != _DEAD_KEY
    win_gpos = (_POSITION_SPAN - 1) - (win_keys & (_POSITION_SPAN - 1))

    owners = _owner_of(ownership, win_gpos)
    holders = (
        (
            owners.unsqueeze(0)
            == torch.arange(group_size, device=device, dtype=owners.dtype).view(
                group_size, 1, 1
            )
        )
        & win_live.unsqueeze(0)
    ).any(dim=2)

    # --- keep this rank's winners: dense -1-padded prefix, score order ----- #
    mine = win_live & (owners == rank)
    slots = torch.cumsum(mine.to(torch.long), dim=1) - 1
    # Non-owned slots land in a dump column that is sliced off; everything
    # written there is -1, so write order does not matter.
    slots = torch.where(mine, slots, torch.full_like(slots, k))
    winner_lpos = torch.where(
        mine, _to_local(ownership, win_gpos), torch.full_like(win_gpos, -1)
    )
    packed = torch.full((batch, k + 1), -1, dtype=torch.long, device=device)
    packed.scatter_(1, slots, winner_lpos)
    counts = mine.sum(dim=1, dtype=torch.int32)
    return DcpSelection(
        packed[:, :k].to(local_positions.dtype), counts, holders
    )
