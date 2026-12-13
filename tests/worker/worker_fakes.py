"""Shared helper for attaching real worker identity state to a test fake.

Many worker tests build a ``SimpleNamespace`` (or a small hand-written class)
carrying only the fields the method under test reads, then bind the method's
source onto it. Rank identity and the local slot binding now live in
``RankContext`` and ``SequenceTable``, so a fake needs real instances of
those two rather than loose attributes.

``attach_identity`` is the single way tests install them. It is deliberately
explicit: no ``__getattr__`` magic, no defaults that hide a missing rank.
Later worker-decouple slices extend this module as more state moves into
owned components. S3.5 installs real ``TrajectoryStore`` and
``PrefixReuseState`` instances through the two ``attach_*`` helpers below.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Optional, Union

from batchgen.worker.graph_runtime import GraphRuntime
from batchgen.worker.rank_context import RankContext
from batchgen.worker.state.sequence_table import SequenceTable
from batchgen.worker.state.trajectory_store import TrajectoryStore
from batchgen.worker.prefix_reuse_state import PrefixReuseState

Bindings = Union[Mapping[str, int], Iterable[str], None]


def make_sequence_table(bound: Bindings = None) -> SequenceTable:
    """A ``SequenceTable`` pre-bound with ``bound``.

    ``bound`` is either a ``{uuid: local_idx}`` mapping, an iterable of uuids
    (bound to 0, 1, 2, ... in order), or ``None`` for an empty table.
    """
    table = SequenceTable()
    if bound is None:
        return table
    if isinstance(bound, Mapping):
        for uuid, local_idx in bound.items():
            table.bind(uuid, local_idx)
    else:
        for local_idx, uuid in enumerate(bound):
            table.bind(uuid, local_idx)
    return table


def make_rank_context(
    *,
    rank: int,
    world_size: int,
    local_world_size: int,
    local_rank: Optional[int] = None,
    decode_group_size: int = 1,
) -> RankContext:
    """A ``RankContext`` with ``local_rank`` defaulting to ``rank %
    local_world_size`` (what a real launch computes)."""
    if local_rank is None:
        local_rank = rank % local_world_size
    return RankContext(
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        local_world_size=local_world_size,
        decode_group_size=decode_group_size,
    )


def attach_identity(
    fake,
    *,
    rank: int,
    world_size: int,
    local_world_size: int,
    local_rank: Optional[int] = None,
    decode_group_size: int = 1,
    bound: Bindings = None,
    table: Optional[SequenceTable] = None,
):
    """Set ``rank_ctx`` and ``seq_table`` on ``fake``, and return ``fake``.

    Also sets ``rank``, ``world_size``, ``local_rank`` and
    ``local_world_size`` on the fake, because worker code reads both the
    context and those plain fields. Pass ``table`` to share one table between
    several fakes (e.g. ranks of one serve group that must observe the same
    binding); otherwise one is built from ``bound``.
    """
    rank_ctx = make_rank_context(
        rank=rank,
        world_size=world_size,
        local_world_size=local_world_size,
        local_rank=local_rank,
        decode_group_size=decode_group_size,
    )
    if table is None:
        table = make_sequence_table(bound)
    elif bound is not None:
        raise TypeError("pass either `bound` or `table`, not both")

    fake.rank_ctx = rank_ctx
    fake.seq_table = table
    fake.rank = rank_ctx.rank
    fake.world_size = rank_ctx.world_size
    fake.local_rank = rank_ctx.local_rank
    fake.local_world_size = rank_ctx.local_world_size
    # A real BatchGenWorker exposes these as read-only properties over
    # `seq_table`, so on a real instance there is nothing to attach (and
    # assigning them would raise). A duck-typed fake is not an instance of
    # it, so the same live views are attached here: worker code that reads
    # them keeps working, and a stray write raises instead of silently
    # desyncing the table.
    for name, view in (
        ("_local_to_uuid_map", table.local_to_uuid),
        ("_uuid_to_local_map", table.uuid_to_local),
        ("_free_local_indices", table.free_local_indices),
    ):
        if not isinstance(getattr(type(fake), name, None), property):
            setattr(fake, name, view)
    return fake


def make_graph_state(**overrides) -> GraphRuntime:
    """A real ``GraphRuntime`` with ``overrides`` applied to its fields.

    Field names are the component's own (the worker attribute minus its
    leading underscore, e.g. ``cuda_graph_manager``). An unknown name is a
    typo in the test, not a new field, so it raises instead of planting a
    silent attribute the worker will never read.
    """
    graph = GraphRuntime()
    for name, value in overrides.items():
        if not hasattr(graph, name):
            raise AttributeError(f"GraphRuntime has no field {name!r}")
        setattr(graph, name, value)
    return graph


def attach_graph_state(fake, **overrides):
    """Set ``_graph`` on ``fake`` to a real ``GraphRuntime``, return ``fake``.

    The decode CUDA-graph state used to be ~29 loose worker attributes that
    every fake re-declared one by one; worker code now reads it through
    ``self._graph``. Installing the real component (not a namespace) is what
    gives a fake the same "absent means falsy" defaults the old getattr sites
    relied on.
    """
    fake._graph = make_graph_state(**overrides)
    return fake


def _apply_component_overrides(component, overrides):
    """Apply only real component fields; typos must fail loudly."""
    for name, value in overrides.items():
        if not hasattr(component, name):
            raise AttributeError(
                f"{type(component).__name__} has no field {name!r}"
            )
        setattr(component, name, value)
    return component


def _kimi_recurrent_state_owner():
    # What the Kimi-Linear PSM declares through ``recurrent_state_owner``;
    # production reads it from the PSM, the fakes have none to ask.
    from batchgen.models.moonshotai.kimi_linear.wrappers import KimiLinearKDAWrapper
    return KimiLinearKDAWrapper


def attach_trajectory_state(fake, **overrides):
    """Attach a real ``TrajectoryStore`` to a worker fake."""
    owner = overrides.pop("recurrent_state_owner", _kimi_recurrent_state_owner)
    fake._traj = _apply_component_overrides(
        TrajectoryStore(recurrent_state_owner=owner), overrides
    )
    return fake


def attach_prefix_state(fake, **overrides):
    """Attach a real ``PrefixReuseState`` to a worker fake."""
    rank = int(overrides.pop("rank", getattr(fake, "rank", 0)))
    world_size = int(overrides.pop("world_size", getattr(fake, "world_size", 1)))
    fake._prefix = _apply_component_overrides(
        PrefixReuseState(rank=rank, world_size=world_size), overrides
    )
    return fake


def attach_prefill_state(fake):
    """Attach the stateless prefill engine seam to a worker fake.

    ``prefill_engine`` imports no native KV-cache module: the
    ``DualHostKVCoordinator`` isinstance (S5 carve-out #5) and the temporary
    ``GPUPagedKVCacheManager`` construction (carve-out #6) stay on the worker,
    so the engine module is CPU-importable. The import stays function-local so
    only tests that actually attach the engine load it.
    """
    from batchgen.worker.prefill_engine import PrefillEngine

    fake._prefill_engine = PrefillEngine()
    return fake
