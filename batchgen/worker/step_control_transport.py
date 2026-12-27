"""Non-blocking, fixed-width decode control consensus (L3).

Each instance owns one preallocated slot; consume its commit before submitting
again. Setup creates a dedicated process group when none is injected. Group
creation/destruction belong to the phase boundary, never to submit/poll.

Single-rank execution uses local consensus. Multi-rank execution uses only
side-stream NCCL, with an event that covers the collective and host readback.

Responsibility: Exchange step votes and expose committed actions.
Owns: Voting handles and rank agreement checks.
Depends on: Decode contracts and collective completion checks.
Out of scope: Admission policy and model execution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from batchgen.contracts.decode_step import (
    STEP_CONTROL_VOTE_WORDS,
    StepActionFlags,
    StepControlCommit,
    StepControlVote,
)
from batchgen.worker.bounded_collective import check_dist_work_error

MODULE_CONTRACT = {
    "purpose": "Transport and validate exact per-step control votes without host waits during polling.",
    "state_lifetime": "round",
    "owned_mutable_state": (
        "_ConsensusTransport._pending",
        "_ConsensusTransport._last_submitted",
        "_ConsensusTransport._failed",
        "_VoteHandle.votes",
        "_VoteHandle.commit",
        "_VoteHandle.work",
        "_VoteHandle.work_verified",
        "_VoteHandle.event",
        "SideStreamNcclStepControlTransport._send_host",
        "SideStreamNcclStepControlTransport._send_device",
        "SideStreamNcclStepControlTransport._gather_device",
        "SideStreamNcclStepControlTransport._gather_host",
        "AsyncGlooStepControlTransport._send_host",
        "AsyncGlooStepControlTransport._gather_host",
    ),
    "allowed_collaborators": (
        "batchgen.contracts.decode_step", "batchgen.worker.bounded_collective",
    ),
}


@runtime_checkable
class StepControlTransport(Protocol):
    name: str

    @property
    def stream(self) -> Any: ...

    def submit_vote(self, vote: StepControlVote) -> Any: ...

    def poll_commit(
        self, handle: Any, *, step_id: int, previous_step_id: int
    ) -> StepControlCommit | None: ...

    def wait_commit(
        self, handle: Any, *, step_id: int, previous_step_id: int
    ) -> StepControlCommit:
        """Blocking helper for tests; production serving loops MUST use non-blocking poll_commit() under _make_step_wait_deadline and a shutdown_probe."""
        ...


@dataclass(eq=False)
class _VoteHandle:
    owner: Any
    vote: StepControlVote
    work: Any = None
    work_verified: bool = False
    event: Any = None
    votes: tuple[StepControlVote, ...] = ()
    commit: StepControlCommit | None = None


class _ConsensusTransport:
    """Replica groups partition process-group rank indices, not global ranks.

    Proposals and active counts must agree inside each TP group. Counts are
    summed once per group, while flags and holder readiness use exact OR.
    ``load_holder_masks[r]`` assigns disjoint bits to rank r's primary/aux
    holders. Their union must equal ``expected_load_holder_mask``. Admissions
    for this load cohort remain zero until every expected bit is ready; zero
    expected holders means no admissions. The wire votes retain every bit.
    """

    def __init__(
        self,
        *,
        world_size: int = 1,
        tp_group_ranks: tuple[tuple[int, ...], ...] | None = None,
        expected_load_holder_mask: int = 0,
        load_holder_masks: tuple[int, ...] | None = None,
    ) -> None:
        if type(world_size) is not int or world_size < 1:
            raise ValueError("world_size must be positive")
        self.world_size = world_size
        self.tp_group_ranks = (
            (tuple(range(world_size)),)
            if tp_group_ranks is None
            else tp_group_ranks
        )
        ranks = tuple(r for group in self.tp_group_ranks for r in group)
        if (
            any(not group for group in self.tp_group_ranks)
            or any(type(r) is not int for r in ranks)
            or sorted(ranks) != list(range(world_size))
        ):
            raise ValueError(
                "tp_group_ranks must partition all ranks exactly once"
            )
        if (
            type(expected_load_holder_mask) is not int
            or not 0 <= expected_load_holder_mask < 1 << 63
        ):
            raise ValueError(
                "expected_load_holder_mask must fit nonnegative int64"
            )
        self.expected_load_holder_mask = expected_load_holder_mask
        self.load_holder_masks = (
            (0,) * world_size
            if load_holder_masks is None
            else load_holder_masks
        )
        union = 0
        if len(self.load_holder_masks) != world_size:
            raise ValueError("load_holder_masks requires one entry per rank")
        for mask in self.load_holder_masks:
            if type(mask) is not int or mask < 0 or mask & union:
                raise ValueError(
                    "load holder bits must be nonnegative and disjoint"
                )
            union |= mask
        if union != expected_load_holder_mask:
            raise ValueError(
                "load holder masks must cover exactly the expected holders"
            )
        self._pending = None
        self._last_submitted = -1
        self._failed = False

    @property
    def stream(self):
        """Local consensus owns no CUDA stream."""
        return None

    def _begin(self, vote: StepControlVote) -> _VoteHandle:
        if self._failed:
            raise RuntimeError(
                "control transport failed; boundary teardown required"
            )
        if self._pending is not None:
            raise RuntimeError(
                "consume the in-flight commit before reusing staging buffers"
            )
        vote.validate_after(self._last_submitted)
        handle = _VoteHandle(self, vote)
        self._pending = handle
        self._last_submitted = vote.step_id
        return handle

    def _check(
        self, handle: _VoteHandle, step_id: int, previous_step_id: int
    ) -> None:
        if self._failed:
            raise RuntimeError(
                "control transport failed; boundary teardown required"
            )
        if not isinstance(handle, _VoteHandle) or handle.owner is not self:
            raise ValueError("foreign control handle")
        if handle.vote.step_id != step_id:
            raise ValueError("handle step_id does not match requested step_id")
        handle.vote.validate_after(previous_step_id)

    def _assemble(self, handle, words, step_id, previous_step_id):
        try:
            votes = tuple(StepControlVote.from_words(row) for row in words)
            if len(votes) != self.world_size:
                raise ValueError("one vote is required from every rank")
            speculative = bool(votes[0].action_flags & StepActionFlags.SPECULATIVE_DECODE)
            flags = StepActionFlags.NONE
            ready = 0
            for rank, vote in enumerate(votes):
                vote.validate_after(previous_step_id)
                if vote.step_id != step_id:
                    raise ValueError("all ranks must vote for the same step_id")
                if bool(vote.action_flags & StepActionFlags.SPECULATIVE_DECODE) != speculative:
                    raise ValueError("heterogeneous speculative executor state across ranks")
                if vote.load_ready_mask & ~self.load_holder_masks[rank]:
                    raise ValueError(
                        "rank reported readiness for an unowned load holder"
                    )
                flags |= vote.action_flags
                ready |= vote.load_ready_mask
            leaders = []
            for group in self.tp_group_ranks:
                leader = votes[group[0]]
                for rank in group:
                    vote = votes[rank]
                    if vote.tp_checksum != leader.tp_checksum:
                        raise ValueError(
                            "tp_checksum mismatch within replicated group"
                        )
                    if (
                        vote.local_active_count,
                        vote.admit_count,
                        vote.evict_count,
                        vote.compact_flag,
                    ) != (
                        leader.local_active_count,
                        leader.admit_count,
                        leader.evict_count,
                        leader.compact_flag,
                    ):
                        raise ValueError(
                            "replicated group membership proposals disagree"
                        )
                leaders.append(leader)
            abort = bool(flags & StepActionFlags.ANY_OFFLOAD_OR_ALLOC_ERROR)
            all_ready = (
                bool(self.expected_load_holder_mask)
                and ready == self.expected_load_holder_mask
            )
            commit = StepControlCommit(
                step_id,
                flags,
                admit_count=0
                if abort or not all_ready
                else sum(v.admit_count for v in leaders),
                evict_count=0 if abort else sum(v.evict_count for v in leaders),
                compact_flag=False
                if abort
                else any(v.compact_flag for v in leaders),
                agreed_draft_k=min(v.proposed_draft_k for v in votes),
            )
            commit.validate_votes(votes, previous_step_id=previous_step_id)
        except Exception:
            self._failed = True
            raise
        handle.votes, handle.commit = votes, commit
        self._pending = None
        return commit


class LocalSingleRankStepControlTransport(_ConsensusTransport):
    name = "local"

    def __init__(self, *, world_size: int = 1, **kwargs):
        if world_size != 1:
            raise ValueError("local transport requires world_size == 1")
        super().__init__(world_size=world_size, **kwargs)

    def submit_vote(self, vote):
        return self._begin(vote)

    def poll_commit(self, handle, *, step_id, previous_step_id):
        self._check(handle, step_id, previous_step_id)
        return handle.commit or self._assemble(
            handle, (handle.vote.to_words(),), step_id, previous_step_id
        )

    def wait_commit(self, handle, *, step_id, previous_step_id):
        return self.poll_commit(
            handle, step_id=step_id, previous_step_id=previous_step_id
        )


def _process_group(dist, process_group, backend, world_size):
    group = (
        dist.new_group(backend=backend)
        if process_group is None
        else process_group
    )
    if dist.get_backend(group) != backend:
        raise ValueError(
            f"step control requires a dedicated {backend} process group"
        )
    if dist.get_world_size(group) != world_size:
        raise ValueError("process group world_size does not match transport")
    return group


class SideStreamNcclStepControlTransport(_ConsensusTransport):
    name = "side_stream_nccl"

    @property
    def stream(self):
        """Stream owned by this transport's dedicated NCCL process group."""
        return self._stream

    def __init__(
        self,
        *,
        world_size,
        dist=None,
        process_group=None,
        device="cuda",
        side_stream=None,
        stream_context=None,
        event_factory=None,
        tensor_factory=None,
        **kwargs,
    ):
        super().__init__(world_size=world_size, **kwargs)
        import torch

        self._dist = torch.distributed if dist is None else dist
        self.process_group = _process_group(
            self._dist, process_group, "nccl", world_size
        )
        self._stream = (
            torch.cuda.Stream(device=device)
            if side_stream is None
            else side_stream
        )
        self._stream_context = (
            torch.cuda.stream if stream_context is None else stream_context
        )
        self._event = (
            torch.cuda.Event if event_factory is None else event_factory
        )()
        factory = torch.empty if tensor_factory is None else tensor_factory
        self._send_host = factory(
            (STEP_CONTROL_VOTE_WORDS,), dtype=torch.int64, device="cpu", pin_memory=True
        )
        self._gather_host = factory(
            (world_size, STEP_CONTROL_VOTE_WORDS), dtype=torch.int64, device="cpu", pin_memory=True
        )
        with self._stream_context(self._stream):
            self._send_device = factory((STEP_CONTROL_VOTE_WORDS,), dtype=torch.int64, device=device)
            self._gather_device = factory(
                (world_size, STEP_CONTROL_VOTE_WORDS), dtype=torch.int64, device=device
            )
            self._gather_flat = self._gather_device.view(-1)

    def submit_vote(self, vote):
        handle = self._begin(vote)
        try:
            for index, word in enumerate(vote.to_words()):
                self._send_host[index] = word
            with self._stream_context(self._stream):
                self._send_device.copy_(self._send_host, non_blocking=True)
                handle.work = self._dist.all_gather_into_tensor(
                    self._gather_flat,
                    self._send_device,
                    group=self.process_group,
                    async_op=True,
                )
                if handle.work is None:
                    raise RuntimeError("async step control all_gather returned no Work handle")
                # NCCL owns an internal stream. This enqueues a GPU dependency
                # on the current side stream WITHOUT a host wait. Merely recording
                # an event after async all_gather does not order the D2H copy.
                handle.work.block_current_stream()
                self._gather_host.copy_(self._gather_device, non_blocking=True)
                self._event.record(self._stream)
                handle.event = self._event
        except Exception:
            self._latch_failure(handle)
            raise
        return handle

    def _latch_failure(self, handle) -> None:
        self._failed = True
        if self._pending is handle:
            self._pending = None
        if handle is not None:
            handle.work_verified = False

    def _check_work_error(self, handle) -> None:
        if handle.work_verified:
            return
        try:
            # A completed NCCL wait orders the current stream against NCCL.
            with self._stream_context(self._stream):
                verified = check_dist_work_error(handle.work)
            if verified:
                handle.work_verified = True
        except Exception:
            self._latch_failure(handle)
            raise

    def poll_commit(self, handle, *, step_id, previous_step_id):
        self._check(handle, step_id, previous_step_id)
        if handle.commit is not None:
            return handle.commit
        try:
            self._check_work_error(handle)
            if not handle.event.query():
                return None
            self._check_work_error(handle)
            return self._assemble(
                handle, self._gather_host.tolist(), step_id, previous_step_id
            )
        except Exception:
            self._latch_failure(handle)
            raise

    def wait_commit(self, handle, *, step_id, previous_step_id):
        """Blocking helper for tests; synchronizes the side event.

        Production serving loops MUST use non-blocking ``poll_commit()`` under
        ``_make_step_wait_deadline`` and a ``shutdown_probe``.
        """
        self._check(handle, step_id, previous_step_id)
        if handle.commit is None:
            self._check_work_error(handle)
            try:
                handle.event.synchronize()
            except Exception:
                self._latch_failure(handle)
                raise
        return self.poll_commit(
            handle, step_id=step_id, previous_step_id=previous_step_id
        )


class AsyncGlooStepControlTransport(_ConsensusTransport):
    """Non-blocking CPU Gloo step-vote transport with zero GPU stream/SM contention.

    Runs the 72-byte per-step vote all-gather on a dedicated CPU Gloo process
    group so overlapping step-control voting never contends with Stream-0 CUDA
    graphs, NVLS/mixed_comm kernels, or NCCL collectives.
    """

    name = "gloo"

    def __init__(
        self,
        *,
        world_size,
        dist=None,
        process_group=None,
        tensor_factory=None,
        **kwargs,
    ):
        super().__init__(world_size=world_size, **kwargs)
        import torch

        self._dist = torch.distributed if dist is None else dist
        self.process_group = _process_group(
            self._dist, process_group, "gloo", world_size
        )
        factory = torch.empty if tensor_factory is None else tensor_factory
        self._send_host = factory(
            (STEP_CONTROL_VOTE_WORDS,), dtype=torch.int64, device="cpu"
        )
        self._gather_host = factory(
            (world_size, STEP_CONTROL_VOTE_WORDS), dtype=torch.int64, device="cpu"
        )
        self._gather_list = [self._gather_host[i] for i in range(world_size)]

    def _latch_failure(self, handle) -> None:
        self._failed = True
        if self._pending is handle:
            self._pending = None
        if handle is not None:
            handle.work_verified = False

    def submit_vote(self, vote):
        handle = self._begin(vote)
        try:
            for index, word in enumerate(vote.to_words()):
                self._send_host[index] = word
            handle.work = self._dist.all_gather(
                self._gather_list,
                self._send_host,
                group=self.process_group,
                async_op=True,
            )
            if handle.work is None:
                raise RuntimeError("async step control all_gather returned no Work handle")
        except Exception:
            self._latch_failure(handle)
            raise
        return handle

    def poll_commit(self, handle, *, step_id, previous_step_id):
        self._check(handle, step_id, previous_step_id)
        if handle.commit is not None:
            return handle.commit
        try:
            if not handle.work_verified:
                if not check_dist_work_error(handle.work):
                    return None
                handle.work_verified = True
            return self._assemble(
                handle, self._gather_host.tolist(), step_id, previous_step_id
            )
        except Exception:
            self._latch_failure(handle)
            raise

    def wait_commit(self, handle, *, step_id, previous_step_id):
        """Blocking helper for tests; production loops must use poll_commit()."""
        self._check(handle, step_id, previous_step_id)
        if handle.commit is None:
            try:
                if not handle.work_verified:
                    handle.work.wait()
                    handle.work_verified = True
            except Exception:
                self._latch_failure(handle)
                raise
        return self.poll_commit(
            handle, step_id=step_id, previous_step_id=previous_step_id
        )


def create_step_control_transport(
    backend: str, **kwargs
) -> StepControlTransport:
    """Select local, async Gloo, or side-stream NCCL consensus; reject retired backends."""
    backends = {
        "local": LocalSingleRankStepControlTransport,
        "gloo": AsyncGlooStepControlTransport,
        "side_stream_nccl": SideStreamNcclStepControlTransport,
    }
    if backend not in backends:
        raise ValueError(f"unknown step control backend: {backend!r}")
    return backends[backend](**kwargs)
