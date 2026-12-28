# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                         #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
# ---------------------------------------------------------------------------- #

"""How the decode attention group holds its KV, as one object per layout.

The decode attention slot of a server layout either replicates every
sequence's KV on all ranks of its TP group (``ReplicatedKV``) or shards it by
context parallel (``ContextParallelKV``, ``kv_shard = "context_parallel"``):
each KV token lives on exactly one rank (``KVOwnership``), every rank computes
ALL heads' partial attention over its own tokens, and the partials are merged
by log-sum-exp. A decode MLA step calls the same three methods under either
layout, so there is one code path whose layout-specific steps are the
object's:

    step = kv.step(cache_seqlens)          # once per decode step
    query = kv.gather_query(query_local)   # [B, 1, h, D] -> [B, 1, h * G, D]
    out, lse = attention(query, ..., step.local_seqlens, return_lse=kv.needs_lse)
    out_local = kv.combine(out, lse, step) # [B, 1, h * G, Dv] -> [B, 1, h, Dv]

Context parallel per MLA layer (design v2, section 7): replicated queries
already cover every head. For sharded queries an all-gather puts rank ``j``'s
heads at ``[j*h, (j+1)*h)``. After the
attention, head slice ``j`` of every rank's partial is sent to rank ``j`` (one
all-to-all of output and LSE packed together) and rank ``j`` merges its ``G``
received partials (``lse_merge.merge_attention_states``). Which sources hold
a key of each row (``present``) follows from the global lengths and the
ownership alone, so nothing about presence is exchanged.

Every method is free of host synchronization, so the step runs inside a
captured decode graph unchanged (K8).
"""

from __future__ import annotations

import inspect
import logging
from typing import NamedTuple, Optional

import torch

from .context_parallel import ContextParallelError, KVOwnership
from .dcp_select import (
    _warn_nvlink_fallback,
    dcp_select_topk,
    global_positions as global_positions,
    local_positions as local_positions,
    owner_of as owner_of,
)
from .lse_merge import merge_attention_states

logger = logging.getLogger(__name__)


class KVShardStep(NamedTuple):
    """One decode step's view of the KV this rank holds.

    ``local_seqlens`` [B] int32: tokens of each row on this rank, the step's
        new token included when this rank owns it — the lengths the
        attention kernel reads.
    ``present`` [G, B] bool: rank ``g`` holds at least one token of row ``b``;
        None for replicated KV, where nothing is merged (so the default
        layout's step adds no kernel).
    """

    local_seqlens: torch.Tensor
    present: Optional[torch.Tensor]


class KVShardSelection(NamedTuple):
    """A sparse (indexer) layer step's selection, as this rank consumes it.

    ``positions`` [B, k]: logical positions in THIS rank's KV of each top-k
        row's selected keys, ``-1`` beyond the selection (rows that select all
        their keys are not read: the position transform takes them whole).
    ``counts`` [B] int32: selected keys of a top-k row on this rank; None for
        replicated KV, where a top-k row selects all ``k``.
    ``present`` [G, B] bool: rank ``g`` contributes a partial to row ``b``
        (top-k rows: holds a winner; select-all rows: holds a token); None for
        replicated KV.
    """

    positions: torch.Tensor
    counts: Optional[torch.Tensor]
    present: Optional[torch.Tensor]


# --------------------------------------------------------------------------- #
#  Ownership arithmetic on device tensors (KVOwnership's identities)          #
# --------------------------------------------------------------------------- #
# owner_of, local_positions and global_positions are defined in dcp_select and
# re-exported above so kv_shard -> dcp_select stays acyclic.


def local_lengths(own: KVOwnership, lengths: torch.Tensor, ranks: torch.Tensor) -> torch.Tensor:
    """Tokens of each length-``n`` sequence held by each rank in ``ranks``
    (broadcast: ``lengths`` [B] with ``ranks`` [G, 1] gives [G, B])."""
    span = own.interleave * own.group_size
    full = torch.div(lengths, span, rounding_mode="floor")
    rest = lengths - full * span
    in_rest = (rest - ranks * own.interleave).clamp(min=0, max=own.interleave)
    return full * own.interleave + in_rest


# --------------------------------------------------------------------------- #
#  The two layouts                                                            #
# --------------------------------------------------------------------------- #
class ReplicatedKV:
    """Every rank of the attention group holds every token: local is global,
    nothing is gathered or merged."""

    needs_lse = False
    needs_scores = False
    group_size = 1

    def step(self, cache_seqlens: torch.Tensor) -> KVShardStep:
        return KVShardStep(cache_seqlens, None)

    def local_max_length(self, max_seqlen: int) -> int:
        """The longest KV this rank holds for sequences of at most ``max_seqlen``."""
        return int(max_seqlen)

    def select(self, positions: torch.Tensor, scores: Optional[torch.Tensor],
               selects_topk: torch.Tensor, step: KVShardStep, k: int,
               total_seqlen: Optional[torch.Tensor] = None) -> KVShardSelection:
        """The scorer's top-k over every key IS the selection."""
        return KVShardSelection(positions, None, None)

    def gather_query(self, query: torch.Tensor) -> torch.Tensor:
        return query

    def combine(self, out: torch.Tensor, lse: Optional[torch.Tensor],
                step: KVShardStep, present: Optional[torch.Tensor] = None) -> torch.Tensor:
        return out


class ContextParallelKV:
    """Each token on one rank of the attention group (``ownership``); all
    heads' partials over local tokens, merged by log-sum-exp per head slice.

    ``group`` is the attention TP process group; ``rank`` this rank's index in
    it, which is also the index of its head slice.
    """

    needs_lse = True
    needs_scores = True

    def __init__(
        self, ownership: KVOwnership, rank: int, group, *, replicated_query_heads: Optional[int] = None
    ) -> None:
        if not 0 <= int(rank) < ownership.group_size:
            raise ContextParallelError(
                f"rank {rank} is outside the context-parallel group of "
                f"{ownership.group_size}"
            )
        self.ownership = ownership
        self.rank = int(rank)
        self.group = group
        self.group_size = ownership.group_size
        if replicated_query_heads is not None and (
            replicated_query_heads <= 0 or replicated_query_heads % self.group_size
        ):
            raise ContextParallelError("Replicated query heads must be divisible by the context group size")
        self.replicated_query_heads = replicated_query_heads
        self._nvlink_workspaces = {}
        self._combine_shape = None
        self._combine_workspaces = {}
        self._fused_combine = None

    def prepare_combine_workspace(
        self, max_batch_size: int, num_heads: int, head_dim: int, dtype: torch.dtype,
        *, capture: bool = False,
    ) -> None:
        """Reserve symmetric memory before warmup. num_heads includes all CP ranks.

        The graph manager warms on the compute stream and captures on PyTorch's
        separate capture stream. Each ordered stream needs its own rendezvous.
        Their addresses must survive until the graphs are retired.
        """
        if max_batch_size <= 0 or num_heads <= 0 or num_heads % self.group_size:
            raise ValueError("Invalid decode CP workspace geometry")
        shape = (max_batch_size, num_heads, head_dim, dtype)
        if self._combine_shape is not None and self._combine_shape != shape:
            raise ContextParallelError("Cannot resize a prepared decode CP workspace")
        if capture in self._combine_workspaces or capture in self._nvlink_workspaces:
            return
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise ContextParallelError("Prepare decode CP workspace before CUDA graph capture")
        if not capture or self._nvlink_workspaces.get(False) is not None:
            error = None
            try:
                from batchgen_kernels.attention.dcp_nvlink import DcpNvlinkWorkspace, NvlinkUnavailable
                if not torch.cuda.is_available() or dtype != torch.bfloat16:
                    raise ValueError("requires CUDA and BF16 partials")
            except (ImportError, OSError, ValueError) as exc:
                logger.warning("DCP NVLink import/capability check failed: %s", exc)
                error = exc
            if not self._combine_setup_failed(error, "DCP NVLink"):
                try:
                    workspace = DcpNvlinkWorkspace(self.group, max_batch_size, num_heads, head_dim)
                except NvlinkUnavailable as exc:
                    # Construction agrees on capability and setup failures group-wide.
                    logger.warning("DCP NVLink workspace unavailable: %s", exc)
                else:
                    self._nvlink_workspaces[capture] = workspace
                    self._combine_shape = shape
                    return
        if capture and (self._combine_workspaces.get(False) is None
                        and self._nvlink_workspaces.get(False) is None):
            # The eager warmup must initialize the native device communicator
            # before the first captured launch can use it.
            return
        error = None
        try:
            from flashinfer.comm import (
                decode_cp_a2a_lse_reduce,
                decode_cp_a2a_lse_reduce_create_workspace,
            )

            params = inspect.signature(decode_cp_a2a_lse_reduce).parameters
            if "mask" not in params or "layout" not in params:
                raise ValueError("installed DCP kernel lacks masked destination-major reduction")
        except Exception as exc:
            error = exc

        workspace = None
        if not self._combine_setup_failed(error):
            try:
                workspace = decode_cp_a2a_lse_reduce_create_workspace(
                    max_tokens=max_batch_size, local_heads=num_heads // self.group_size,
                    head_dim=head_dim, cp_size=self.group_size, dtype=dtype, group=self.group,
                )
            except Exception as exc:
                error = exc
            if self._combine_setup_failed(error):
                workspace = None
            else:
                self._fused_combine = decode_cp_a2a_lse_reduce
        self._combine_workspaces[capture] = workspace
        self._combine_shape = shape

    def _combine_setup_failed(self, error, backend="decode_cp_a2a_lse_reduce") -> bool:
        """Choose the same combine backend on every member of the CP group."""
        errors = [None] * self.group_size
        torch.distributed.all_gather_object(
            errors, str(error) if error is not None else None, group=self.group,
        )
        for rank, reason in enumerate(errors):
            if reason is not None:
                logger.warning("%s unavailable on rank %d: %s", backend, rank, reason)
                return True
        return False

    def step(self, cache_seqlens: torch.Tensor) -> KVShardStep:
        ranks = torch.arange(
            self.group_size, dtype=cache_seqlens.dtype, device=cache_seqlens.device
        ).unsqueeze(1)
        per_rank = local_lengths(self.ownership, cache_seqlens, ranks)  # [G, B]
        return KVShardStep(per_rank[self.rank].contiguous(), per_rank > 0)

    def local_max_length(self, max_seqlen: int) -> int:
        """The longest KV any rank holds for sequences of at most
        ``max_seqlen`` (rank 0 holds the most: the first run of every cycle),
        the same on every rank, so a static scorer width is uniform."""
        return self.ownership.local_length(int(max_seqlen), 0)

    def select(self, positions: torch.Tensor, scores: torch.Tensor,
               selects_topk: torch.Tensor, step: KVShardStep, k: int,
               total_seqlen: Optional[torch.Tensor] = None) -> KVShardSelection:
        """The global top-``k`` from every rank's local candidates
        (``positions`` [B, w] local, ``scores`` [B, w] float32; dead slots are
        ``-1`` or ``-inf``), kept as this rank's winners. ``selects_topk`` [B]
        bool marks rows that select by top-k (whole sequence longer than the
        indexer's top-k); the others take every local key, so their
        contributors are the ranks holding a token of them."""
        if scores is None:
            raise ContextParallelError(
                "a context-parallel selection needs the scorer's scores"
            )
        workspace = self._nvlink_for(scores)
        chosen = dcp_select_topk(
            scores, positions, ownership=self.ownership, rank=self.rank,
            group=self.group, k=int(k), workspace=workspace, total_seqlen=total_seqlen,
        )
        if (workspace is not None and scores.device == workspace.device
                and scores.size(0) <= workspace.max_batch):
            present = workspace.selection_presence(selects_topk, chosen.holders, step.present)
        else:
            present = torch.where(selects_topk.unsqueeze(0), chosen.holders, step.present)
        return KVShardSelection(chosen.local_positions, chosen.counts, present)

    def _nvlink_for(self, tensor):
        capture = tensor.is_cuda and torch.cuda.is_current_stream_capturing()
        return self._nvlink_workspaces.get(capture)

    def gather_query(self, query: torch.Tensor) -> torch.Tensor:
        """Return all heads in TP rank order, gathering a sharded query if needed."""
        import torch.distributed as dist

        batch, q_len, heads, width = query.shape
        if self.replicated_query_heads is not None:
            if (q_len, heads) != (1, self.replicated_query_heads):
                raise ContextParallelError(
                    f"Replicated query must have shape [B, 1, {self.replicated_query_heads}, D], "
                    f"got {tuple(query.shape)}"
                )
            return query
        # Concatenated along dim 0 (the form every backend takes), then viewed
        # as [G, B, 1, h, D].
        gathered = torch.empty(
            (self.group_size * batch, q_len, heads, width),
            dtype=query.dtype, device=query.device,
        )
        dist.all_gather_into_tensor(gathered, query.contiguous(), group=self.group)
        gathered = gathered.view(self.group_size, batch, q_len, heads, width)
        return gathered.permute(1, 2, 0, 3, 4).reshape(
            batch, q_len, self.group_size * heads, width
        )

    def combine(self, out: torch.Tensor, lse: torch.Tensor,
                step: KVShardStep, present: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``out`` [B, 1, G*h, Dv] and natural-log ``lse`` [B, 1, G*h] over
        this rank's tokens -> this rank's heads ``[B, 1, h, Dv]`` over all
        tokens. Output and LSE travel in one all-to-all: the float32 LSE rides
        as two extra 16-bit lanes of each head's output row. ``present``
        (default ``step.present``) says which ranks contributed to each row; a
        sparse layer passes its selection's. The IPC workspace lends the
        result to the layer until its next combine on that workspace."""
        import torch.distributed as dist

        if present is None:
            present = step.present

        batch, q_len, all_heads, width = out.shape
        if q_len != 1:
            raise ContextParallelError(f"decode takes one query token, got {q_len}")
        if out.element_size() != 2 or lse.dtype != torch.float32:
            raise ContextParallelError(
                f"context-parallel combine packs a 16-bit output with a float32 "
                f"LSE; got {out.dtype} and {lse.dtype}"
            )
        heads = all_heads // self.group_size
        if heads * self.group_size != all_heads:
            raise ContextParallelError(
                f"{all_heads} heads do not split over a group of {self.group_size}"
            )
        if lse.shape != out.shape[:-1] or lse.device != out.device:
            raise ContextParallelError("LSE must match the partial output's rows and heads")
        if (present is None or present.shape != (self.group_size, batch)
                or present.dtype != torch.bool or present.device != out.device):
            raise ContextParallelError("Expected a boolean [group, batch] presence mask")
        workspace = self._nvlink_for(out)
        if workspace is not None:
            if (0 < batch <= workspace.max_batch and out.device == workspace.device
                    and (all_heads, width) == (workspace.num_heads, workspace.head_dim)
                    and out.dtype == torch.bfloat16):
                merged = workspace.dcp_push_combine(out[:, 0], lse[:, 0], present)
                return merged.unsqueeze(1)
            _warn_nvlink_fallback("combine", "partial states outside prepared geometry")
        elif out.is_cuda:
            _warn_nvlink_fallback("combine", "no IPC workspace for this execution mode")
        if self._fused_combine is not None:
            capture = out.is_cuda and torch.cuda.is_current_stream_capturing()
            ws = self._combine_workspaces.get(capture)
            max_batch, nheads, dim, dtype = self._combine_shape
            # The fused kernel reads compact rows; an unmasked head-trimmed MLA
            # partial is a view of its padded launch (a no-op otherwise).
            out, lse = out.contiguous(), lse.contiguous()
            mask = present[self.rank]
            if (
                ws is not None and ws.device == out.device and 0 < batch <= max_batch
                and (all_heads, width, out.dtype) == (nheads, dim, dtype)
                and out.is_contiguous() and out.data_ptr() % 16 == 0
                and lse.is_contiguous() and mask.is_contiguous()
            ):
                # The masked kernel skips absent and nonfinite-LSE partials
                # before loading O, and writes zero when all are excluded.
                merged = self._fused_combine(
                    out.view(batch, self.group_size, heads, width),
                    lse.view(batch, self.group_size, heads),
                    ws, self.rank, self.group_size, lse_mode="basee",
                    layout="dst_major", mask=mask,
                )
                return merged.unsqueeze(1)
        packed = torch.cat(
            [out.view(batch, all_heads, width),
             lse.reshape(batch, all_heads, 1).contiguous().view(out.dtype)],
            dim=-1,
        )  # [B, G*h, Dv + 2]
        send = packed.view(batch, self.group_size, heads, width + 2).transpose(0, 1)
        send = send.contiguous()  # [G (destination), B, h, Dv + 2]
        received = torch.empty_like(send)  # [G (source), B, h, Dv + 2]
        dist.all_to_all_single(received, send, group=self.group)
        partial_out = received[..., :width]
        partial_lse = received[..., width:].contiguous().view(torch.float32).squeeze(-1)
        merged = merge_attention_states(partial_out, partial_lse, present)
        # A padded row can also have a nominal holder and only -inf LSEs.
        empty = (partial_lse.isneginf() | ~present.unsqueeze(-1)).all(dim=0)
        merged.masked_fill_(empty.unsqueeze(-1), 0)
        return merged.view(batch, 1, heads, width)


def kv_shard_for(ownership: Optional[KVOwnership], rank: int, group, *, replicated_query_heads=None):
    """The decode attention group's KV object: context parallel when the
    planned layout shards the KV (``ownership`` given), replicated otherwise."""
    if ownership is None:
        if replicated_query_heads is not None:
            raise ContextParallelError("Replicating query projections requires context-parallel KV")
        return ReplicatedKV()
    return ContextParallelKV(ownership, rank, group, replicated_query_heads=replicated_query_heads)
