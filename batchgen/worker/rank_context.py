"""Frozen rank identity of one ``BatchGenWorker`` process.

Responsibility: Derive node membership and sequence and host KV ownership from immutable rank facts.
Owns: None (stateless).
Depends on: Decode group topology and worker rank configuration.
Out of scope: Initializing process groups or moving sequence state.

``RankContext`` is built once, after the parallel strategy manager exists
(that is when the decode attention TP group size G becomes known), and never
changes afterwards. It is the single owner of:

* "node of a rank": ``node_of_rank`` / ``RankContext.node_of``. Every
  host-KV, trajectory-book and memfd computation that needs a rank's physical
  node goes through it.
* the physical node COUNT: ``RankContext.num_nodes``.
* prefill execution: ``owns_prefill_sequence`` selects the attention group
  that produces a sequence's prompt state and first token.
* decode-group ownership of a sequence: ``owns_sequence`` (which ranks bind
  the sequence into their local maps) and ``owns_host_kv`` (the single rank
  that drives the per-node shared host-KV region). The decode-group geometry
  itself (``rank_in_decode_group``, ``host_kv_owner_rank``) is owned by
  ``batchgen.distributed.decode_dp_group`` and is called, not re-implemented, here.

Imports: stdlib plus ``batchgen.distributed.decode_dp_group`` (a torch-free term-owner
module). Nothing else.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": (
        "Provide the immutable rank/world/node/decode-group identity value "
        "object and pure ownership predicates for one worker rank."
    ),
    "state_lifetime": "process",
    "owned_mutable_state": (),
    "allowed_collaborators": ("batchgen.distributed.decode_dp_group",),
}

import math
from dataclasses import dataclass

from batchgen.distributed.decode_dp_group import host_kv_owner_rank, rank_in_decode_group


def node_of_rank(rank: int, local_world_size: int) -> int:
    """Physical node id of a global rank: ``rank // local_world_size``.

    Module-level so call sites that run before a ``RankContext`` exists (the
    trajectory-book and memfd setup inside core initialization) use the same
    single definition that ``RankContext.node_of`` uses.
    """
    return rank // local_world_size


@dataclass(frozen=True)
class RankContext:
    """Immutable identity of this rank.

    ``decode_group_size`` is G, the decode attention TP group size
    (``BatchGenWorker._decode_attn_tp_size()`` captured at construction).
    G == 1 is pure DP: a sequence's single ``assigned_rank`` owns it. G > 1 is
    resident TP-G: the G ranks of the sequence's ``decode_dp_group`` hold it.
    """

    rank: int
    world_size: int
    local_rank: int
    local_world_size: int
    decode_group_size: int
    prefill_group_size: int | None = None

    def __post_init__(self) -> None:
        # Callers that only supply decode geometry describe a single layout.
        if self.prefill_group_size is None:
            object.__setattr__(self, "prefill_group_size", self.decode_group_size)
        if self.prefill_group_size < 1 or self.decode_group_size % self.prefill_group_size:
            raise ValueError(
                f"prefill attention group {self.prefill_group_size} must divide "
                f"decode attention group {self.decode_group_size}"
            )

    @property
    def cross_group_prefill(self) -> bool:
        return self.prefill_group_size < self.decode_group_size

    def prefill_leader(self, seq) -> int:
        """First rank of the attention group executing this prompt."""
        if not self.cross_group_prefill:
            if self.decode_group_size == 1:
                return seq.assigned_rank
            return host_kv_owner_rank(seq.decode_dp_group, self.decode_group_size)
        rank = seq.assigned_rank
        if (rank is None or not 0 <= rank < self.world_size
                or rank // self.decode_group_size != seq.decode_dp_group):
            raise ValueError(
                f"prefill rank {rank} outside decode group {seq.decode_dp_group} "
                f"of size {self.decode_group_size}"
            )
        return rank - rank % self.prefill_group_size

    def owns_prefill_sequence(self, seq) -> bool:
        """Select forward rows independently of replicated decode bindings."""
        if not self.cross_group_prefill:
            return self.owns_sequence(seq)
        return self.prefill_leader(seq) == self.rank - self.rank % self.prefill_group_size

    def node_of(self, rank: int) -> int:
        """Physical node id of ``rank`` (any global rank, not only this one)."""
        return node_of_rank(rank, self.local_world_size)

    @property
    def node_id(self) -> int:
        """Physical node id of this rank."""
        return node_of_rank(self.rank, self.local_world_size)

    @property
    def num_nodes(self) -> int:
        """Number of physical host-KV nodes: ``ceil(world / local_world)``,
        at least 1.

        An uneven world (a partial last node) still counts that node.
        """
        return max(1, math.ceil(self.world_size / self.local_world_size))

    def owns_sequence(self, seq) -> bool:
        """Bind the row for every decode participant, including during prefill."""
        G = self.decode_group_size
        if G <= 1:
            return seq.assigned_rank == self.rank
        return rank_in_decode_group(seq.decode_dp_group, self.rank, G)

    def owns_host_kv(self, seq) -> bool:
        """Whether this is the SINGLE rank that drives the per-node SHARED
        host-KV region for ``seq``.

        The host paged KV cache is ONE run-namespaced shm region per node,
        keyed by ``global_idx``, so register / allocate / grow / release must
        fire EXACTLY once per sequence. This is NARROWER than
        ``owns_sequence``: G > 1 replicates a sequence onto all G ranks of its
        group (they each hold GPU KV and head-sharded KDA state), but only the
        group LEADER ``decode_dp_group * G`` may touch the shared host region.
        Otherwise the G ranks double-register (G x host reservation) and
        double-release (the second releaser hits ``IndexError: Sequence ID ...
        not found during release``). G == 1 is the validated single-owner
        path: the ``assigned_rank`` owner, identical to "uuid is bound in the
        local sequence table".
        """
        G = self.decode_group_size
        if G <= 1:
            return seq.assigned_rank == self.rank
        return (
            seq.decode_dp_group is not None
            and host_kv_owner_rank(seq.decode_dp_group, G) == self.rank
        )
