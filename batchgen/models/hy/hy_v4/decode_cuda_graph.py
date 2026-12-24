"""Whole-model decode CUDA graph driver for HY4-A49B (DP x TP8 x EP32).

Captures the full 78-layer HY4 transformer body (embedding -> 78x [iHC + MLA
attention + iHC + dense/resident-EP MoE + shared expert] -> hc_head -> norm)
into one CUDA graph per ``(bucket, regime)`` pair:

  - ``dense`` regime (``max_seqlen <= index_topk``): split-KV Triton MLA for
    small local head counts or SM120, otherwise a shared schedule, plus FP32
    learnable sink + pre-``o_proj`` sigmoid gate; writes new FP8 index keys
    on the 21 ``full`` layers without running index scoring.
  - ``sparse`` regime (``max_seqlen > index_topk``): one hoisted
    ``paged_mqa_step_prologue_out`` per step,
    ``paged_mqa_score_and_topk_prepared_out`` + ``transform_selected_positions_out``
    on the 21 ``full`` layers only, reused ``(physical, lengths)`` on all 57
    ``shared`` layers into ``sparse_mla_decode``.

Resident EP uses full DP token groups for small buckets and hierarchical
DP/TP gathers and TP/DP reduce-scatters for larger buckets. Shared-expert
partials join the routed-expert reduction exactly once per TP shard.

Lifecycle:
  - Installed on the kept decode instance by ``HyV4ParallelStrategyManager``.
  - ``prewarm_decode_graphs`` compiles the selected kernels and captures
    every ``(bucket, regime)`` graph once before server readiness (K1: zero
    post-readiness compiles/captures).
  - Subsequent decode configures verify the reserved KV pool data pointers
    have not moved and replay the sealed ladder directly.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed import ReduceOp

logger = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl
except ImportError as _triton_exc:
    logger.warning(
        "Triton unavailable during decode_cuda_graph import (%s); "
        "CUDA BF16 DP reduction requires Triton",
        _triton_exc,
    )
    triton = None
    tl = None

from batchgen.ops.attention.mla.paged_decode import decode_schedule
from batchgen.cuda_graph.graph_manager import (
    BatchSizeBucketing,
    CUDAGraphManager,
    TensorSpec,
)
from batchgen.models.hy.hy_v4.fp8_moe import (
    allocate,
    graph_scratch_layout,
    grouped_moe,
)
from batchgen.models.hy.hy_v4.fused_ops import (
    fused_ihc_post_and_pre_rmsnorm,
    fused_ihc_pre_rmsnorm,
    pack_router_tokens,
    router_metadata_columns,
    unpack_router_tokens,
)
from batchgen.models.hy.hy_v4.model import (
    hc_prepare_input,
    hy4_hc_post,
    project_lm_head,
    validate_capture_layers,
)
from batchgen.models.hy.hy_v4.moe_tp_reshard import balanced_row_split
from .multimodal import decode_positions
from batchgen.models.hy.hy_v4.serving_attn import (
    _is_sm120,
    absorb_q,
    mla_paged_decode,
    sparse_mla_decode,
    bind_absorbed_kv_weights,
    bind_packed_qkv_gate_weight,
    finish_absorbed_with_sink,
    project_mla_2d_with_gate,
    verify_row_metadata,
)
from batchgen.models.hy.hy_v4.serving_indexer import (
    dense_causal_topk,
    ensure_rotary_tables,
    project_index_q_and_gates,
    quantize_index_q_and_fold_gates,
    require_sm120_paged_scorer,
    write_decode_index_keys_fp8,
)
from batchgen.models.wrappers import AttnWrapperBase

# Per-DP-group decode graph buckets. Under DP=4 x TP=8 x EP=32:
# - bucket <= _DP_FULL_MAX_BUCKET runs 2D DP-full EP
#   (DP all_gather -> TP all_reduce -> DP reduce_scatter with symmetric memory) and
#   FA3 auto-split (num_splits=0) to saturate all SMs at low batch size.
# - larger buckets shard rows across TP and use DP AG -> TP AG -> TP RS ->
#   DP RS -> TP AG, with the validity mask gathered in that same token order.
DEFAULT_HY4_TP8_BUCKETS: Tuple[int, ...] = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128)
DEFAULT_HY4_TP1_BUCKETS: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
_DP_FULL_MAX_BUCKET = 8
_FA3_AUTOSPLIT_MAX_BUCKET = 32
_WARMUP_ITERS = 3


def verify_graph_buckets(max_batch: int, max_width: int, tp_size: int) -> tuple[int, ...]:
    """Cover every verification shape, rounding hierarchical EP rows to TP."""
    if min(max_batch, max_width, tp_size) < 1:
        raise ValueError("HY4 verify graph dimensions must be positive")
    batches = [1]
    while batches[-1] < max_batch:
        batches.append(min(2 * batches[-1], max_batch))
    rows = {b for b in batches} | {b * max_width for b in batches}
    return tuple(sorted({n if n <= min(tp_size, _DP_FULL_MAX_BUCKET) else
                         ((n + tp_size - 1) // tp_size) * tp_size for n in rows}))


if triton is not None:

    @triton.jit
    def _sum_dp_slices_bf16(
        recv_ptr, out_ptr, N: tl.constexpr, DP: tl.constexpr, BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for peer in tl.static_range(DP):
            acc += tl.load(recv_ptr + peer * N + offsets, offsets < N, 0).to(tl.float32)
        tl.store(out_ptr + offsets, acc, offsets < N)

    @triton.jit
    def _sum_dp_self_and_peers_bf16(
        self_ptr, peers_ptr, out_ptr, N: tl.constexpr, NUM_PEERS: tl.constexpr, BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < N
        acc = tl.load(self_ptr + offsets, mask, 0).to(tl.float32)
        for peer in tl.static_range(NUM_PEERS):
            acc += tl.load(peers_ptr + peer * N + offsets, mask, 0).to(tl.float32)
        tl.store(out_ptr + offsets, acc, mask)


@dataclass
class _BucketRowMaps:
    """Device-resident balanced TP row maps for one group bucket."""

    padded_indices: torch.Tensor   # [bucket + 1, bucket] int64
    padded_valid: torch.Tensor     # [bucket + 1, bucket] bool
    original_indices: torch.Tensor # [bucket + 1, bucket] int64
    original_valid: torch.Tensor   # [bucket + 1, bucket] bool
    local_bucket: int


@dataclass
class _BucketStatics:
    """Fixed-address GPU buffers refreshed before each graph replay."""

    bucket: int
    input_ids: torch.Tensor            # [bucket, 1] int64
    positions: torch.Tensor            # physical KV offsets
    rope_positions: torch.Tensor       # image-adjusted table rows
    cache_seqlens: torch.Tensor        # [bucket] int32
    num_valid_tokens: torch.Tensor     # [1] int32
    page_table: torch.Tensor           # [bucket, max_pages] int32
    aux_page_table: torch.Tensor       # [bucket, max_aux_pages] int32
    slot_indices: torch.Tensor         # [bucket] int32 (0..bucket-1)
    write_slot_indices: torch.Tensor   # [bucket] int32; -1 suppresses either KV write
    # Sparse indexer static scratch (shared across 21 full layers per step)
    mqa_block_table: torch.Tensor      # [bucket, max_aux_pages] int32
    mqa_context_lens: torch.Tensor     # [bucket, 1] int32
    mqa_dg_context_lens: torch.Tensor  # [bucket, 1] int32
    q_fp8: torch.Tensor                # [bucket, 1, index_n_heads, index_head_dim] e4m3
    top_k: torch.Tensor                # [bucket, index_topk] int32
    physical: torch.Tensor             # [bucket, index_topk] int32
    valid_lengths: torch.Tensor        # [bucket] int32
    capture_outputs: Optional[Dict[str, torch.Tensor]] = None
    topk_outputs: Optional[Dict[int, torch.Tensor]] = None


class _HyV4WholeSegment:
    """CapturableSegment adapter binding one HY4 regime (dense or sparse)."""

    def __init__(self, owner: "HyV4DecodeStepGraph", *, sparse: bool) -> None:
        self._owner = owner
        self._sparse = bool(sparse)

    def get_static_input_specs(self, bucket_size: int) -> Dict[str, TensorSpec]:
        del bucket_size
        return {
            "input_ids": TensorSpec(("batch_size", 1), torch.int64),
            "num_valid_tokens": TensorSpec((1,), torch.int32),
        }

    def get_static_output_specs(self, bucket_size: int) -> Dict[str, TensorSpec]:
        del bucket_size
        outputs = {
            "hidden_states": TensorSpec(
                ("batch_size", self._owner.hidden_size), torch.bfloat16
            )
        }
        shape = ("batch_size", self._owner.hidden_size)
        if not self._owner.capture_collapse_ihc:
            shape = ("batch_size", self._owner.model_config.hc_mult, self._owner.hidden_size)
        for idx in self._owner.capture_layer_indices:
            outputs[f"capture_layer_{idx:03d}_hidden"] = TensorSpec(shape, torch.bfloat16)
        return outputs

    def setup_static_buffers(self, bucket_size: int) -> None:
        st = self._owner._build_bucket_statics(int(bucket_size))
        st.input_ids.zero_()
        st.positions.zero_()
        # Verification exercises empty rows during warmup/capture as well as
        # replay. The sparse scorer guards its own scheduling lengths.
        st.cache_seqlens.fill_(0 if self._owner.verify_enabled else 1)
        st.num_valid_tokens.zero_()
        st.page_table.zero_()
        st.aux_page_table.zero_()
        st.write_slot_indices.fill_(-1)

    def release_static_buffers(self, bucket_size: int) -> None:
        del bucket_size

    def forward(
        self, *, input_ids: torch.Tensor, num_valid_tokens: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        bucket = input_ids.shape[0]
        st = self._owner._statics[bucket]
        out = self._owner._forward_body(
            st,
            input_ids=input_ids,
            num_valid_tokens=num_valid_tokens,
            sparse=self._sparse,
            capture_layer_indices=self._owner.capture_layer_indices,
            capture_collapse_ihc=self._owner.capture_collapse_ihc,
        )
        outputs = {"hidden_states": out}
        if st.capture_outputs is not None:
            outputs.update(st.capture_outputs)
        return outputs


def _build_bucket_row_maps(
    bucket: int, tp_size: int, device: torch.device
) -> _BucketRowMaps:
    if bucket % tp_size != 0:
        raise ValueError(
            f"HyV4 decode graph bucket {bucket} must be divisible by tp_size={tp_size}"
        )
    local_bucket = bucket // tp_size
    padded_indices_cpu = torch.zeros((bucket + 1, bucket), dtype=torch.long)
    padded_valid_cpu = torch.zeros((bucket + 1, bucket), dtype=torch.bool)
    original_indices_cpu = torch.zeros((bucket + 1, bucket), dtype=torch.long)
    original_valid_cpu = torch.zeros((bucket + 1, bucket), dtype=torch.bool)

    for valid_rows in range(bucket + 1):
        splits = balanced_row_split(valid_rows, tp_size)
        for group_rank, (start, end) in enumerate(splits):
            for local_pos, row in enumerate(range(start, end)):
                rank_major_pos = group_rank * local_bucket + local_pos
                padded_indices_cpu[valid_rows, rank_major_pos] = row
                padded_valid_cpu[valid_rows, rank_major_pos] = True
                original_indices_cpu[valid_rows, row] = rank_major_pos
                original_valid_cpu[valid_rows, row] = True

    return _BucketRowMaps(
        padded_indices=padded_indices_cpu.to(device=device, non_blocking=True),
        padded_valid=padded_valid_cpu.to(device=device, non_blocking=True),
        original_indices=original_indices_cpu.to(device=device, non_blocking=True),
        original_valid=original_valid_cpu.to(device=device, non_blocking=True),
        local_bucket=local_bucket,
    )


class HyV4DecodeStepGraph:
    """Whole-model CUDA graph decode driver implementing the worker step API.

    Worker ``decode_engine.py`` calls:
      1. ``begin_decode_step(new_tokens) -> bool``
      2. ``replay_whole_model_step(new_tokens) -> Tensor[bsz, 1, vocab]``
      3. ``end_decode_step()``
    """

    def __init__(
        self,
        model: torch.nn.Module,
        model_config,
        *,
        device: torch.device,
        rank: int,
        world_size: int,
        tp_size: int,
        tp_rank: int,
        tp_group,
        max_context_length: int,
        shared_expert_weights: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        dp_group=None,
        dp_gloo_group=None,
        world_gloo_group=None,
        buckets: Optional[Sequence[int]] = None,
        eplb_shards: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
        eplb_tables: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        capture_layer_indices: tuple[int, ...] = (),
        capture_collapse_ihc: bool = True,
        verify_max_width: int = 1,
        topk_output_layers: Optional[Sequence[int]] = None,
    ) -> None:
        validate_capture_layers(capture_layer_indices, model_config.num_hidden_layers)
        self.capture_layer_indices = capture_layer_indices
        self.capture_collapse_ihc = capture_collapse_ihc
        self.verify_max_width = verify_max_width
        self.verify_enabled = verify_max_width > 1
        self.verify_group_tokens = None
        self.model = model
        self.model_config = model_config
        self.device = device
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.tp_size = int(tp_size)
        self.tp_rank = int(tp_rank)
        self.tp_group = tp_group
        self.dp_size = self.world_size // max(1, self.tp_size)
        self.dp_rank = self.rank // max(1, self.tp_size)
        self.dp_group = dp_group
        self.dp_gloo_group = dp_gloo_group
        self.world_gloo_group = world_gloo_group
        self._synced_max_group_batch: Optional[int] = None
        self._boundary_generation: int = 0
        self._dp_ranks: Optional[Tuple[int, ...]] = None
        if (self.dp_size > 1 and self.dp_group is not None
                and dist.is_available() and dist.is_initialized()):
            # CPU collective emulators are not registered ProcessGroups.
            # Real groups (including Gloo) must resolve or fail at construction.
            if isinstance(self.dp_group, dist.ProcessGroup) or torch.cuda.is_available():
                self._dp_ranks = tuple(dist.get_process_group_ranks(self.dp_group))
                if (len(self._dp_ranks) != self.dp_size
                        or not 0 <= self.dp_rank < self.dp_size
                        or self._dp_ranks[self.dp_rank] != self.rank):
                    raise ValueError(
                        "HyV4DecodeStepGraph: DP group ranks do not match the layout: "
                        f"ranks={self._dp_ranks}, dp_size={self.dp_size}, "
                        f"dp_rank={self.dp_rank}, rank={self.rank}"
                    )
        self._eplb_shards = dict(eplb_shards) if eplb_shards is not None else None
        self._eplb_tables = eplb_tables
        if (self._eplb_shards is None) != (self._eplb_tables is None):
            raise ValueError(
                "HyV4DecodeStepGraph: eplb_shards and eplb_tables must both be set "
                "or both be None"
            )
        if self._eplb_shards is not None:
            from .eplb import validate_rank_eplb_tables

            validate_rank_eplb_tables(
                self._eplb_tables,
                self._eplb_shards,
                first_k_dense_replace=int(model_config.first_k_dense_replace),
                num_hidden_layers=int(model_config.num_hidden_layers),
                num_logical_experts=int(model_config.n_routed_experts),
                device=self.device,
                context="HyV4DecodeStepGraph",
            )
        self._dp_comm = None
        self._tp_comm = None
        if (
            self.device.type == "cuda"
            and dist.is_available()
            and dist.is_initialized()
        ):
            self._init_pynccl_comms()
            torch.cuda.synchronize(self.device)
        self._shared_stream = (
            torch.cuda.Stream(device=self.device)
            if self.device.type == "cuda"
            else None
        )
        self._ev_moe_in = (
            torch.cuda.Event() if self.device.type == "cuda" else None
        )
        self._ev_shared_done = (
            torch.cuda.Event() if self.device.type == "cuda" else None
        )
        self.max_context_length = int(max_context_length)
        self.shared_expert_weights = dict(shared_expert_weights)
        self._shared_expert_packed: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {
            layer_idx: (torch.cat((gw, uw), dim=0).contiguous(), dw)
            for layer_idx, (gw, uw, dw) in shared_expert_weights.items()
        }
        self.hidden_size = int(model_config.hidden_size)
        self._router_meta_cols = (
            router_metadata_columns(int(model_config.num_experts_per_tok))
            if self.hidden_size % 64 == 0 else 0
        )
        self.num_layers = int(model_config.num_hidden_layers)
        self.index_topk = int(model_config.index_topk)
        self.index_n_heads = int(model_config.index_n_heads)
        self.index_head_dim = int(model_config.index_head_dim)
        self.kv_dim = int(model_config.kv_lora_rank + model_config.qk_rope_head_dim)
        self.indexer_types = tuple(model_config.indexer_types)
        self.full_layers = tuple(
            i for i, kind in enumerate(self.indexer_types) if kind == "full"
        )
        self.topk_output_layers = (
            self.full_layers
            if topk_output_layers is None
            else tuple(i for i in self.full_layers if i in set(topk_output_layers))
        )
        self._full_layer_pos = {
            layer_idx: pos for pos, layer_idx in enumerate(self.full_layers)
        }

        if buckets is None:
            default_b = DEFAULT_HY4_TP8_BUCKETS if self.tp_size > 1 else DEFAULT_HY4_TP1_BUCKETS
            bucket_list = list(default_b)
        else:
            bucket_list = sorted(int(b) for b in buckets)
        if self.tp_size > 1:
            bad = [b for b in bucket_list
                   if (b > self.tp_size or (self.dp_size > 1 and b > _DP_FULL_MAX_BUCKET))
                   and b % self.tp_size != 0]
            if bad:
                raise ValueError(
                    f"HyV4DecodeStepGraph: buckets {bad} above tp_size={self.tp_size} "
                    f"must be divisible by tp_size={self.tp_size}"
                )
        self.bucketing = BatchSizeBucketing(bucket_list)
        self.max_bucket = int(self.bucketing.bucket_sizes[-1])

        self._fp8_scratch = None
        if getattr(model_config, "quantization", "bf16") == "fp8" and not _is_sm120():
            # Every graph bucket and layer replays sequentially on the MoE stream.
            # Both gather schedules route dp_size * bucket rows.
            layout = graph_scratch_layout(model_config, self.max_bucket, self.world_size, self.tp_size)
            self._fp8_scratch = allocate(layout, self.device)

        def _tp_all_ok(local_ok: bool) -> bool:
            if not dist.is_initialized() or self.tp_group is None:
                return bool(local_ok)
            flag = torch.tensor(
                [1 if local_ok else 0], dtype=torch.int32, device=self.device,
            )
            dist.all_reduce(flag, op=ReduceOp.MIN, group=self.tp_group)
            return int(flag.item()) == 1

        self._symm_ar_buf = None
        self._symm_ar_handle = None
        symm_mem = None
        # Only SM90 uses the multicast protocol. PCIe ranks use NCCL from
        # the outset, before any peer mapping or symmetric rendezvous.
        if (self.tp_size > 1 and self.tp_group is not None and self.device.type == "cuda"
                and _tp_all_ok(torch.cuda.get_device_capability(self.device) == (9, 0))):
            ar_buf = None
            ar_err: Optional[Exception] = None
            try:
                import torch.distributed._symmetric_memory as symm_mem

                ar_buf = symm_mem.empty(
                    (self.max_bucket, self.hidden_size),
                    dtype=torch.bfloat16, device=self.device,
                )
            except Exception as exc:
                ar_err = exc
            if _tp_all_ok(ar_err is None):
                ar_handle = None
                try:
                    ar_handle = symm_mem.rendezvous(ar_buf, self.tp_group)
                    ar_buf[:1].zero_()
                    torch.ops.symm_mem.multimem_all_reduce_(
                        ar_buf[:1], "sum", self.tp_group.group_name,
                    )
                except Exception as exc:
                    ar_err = exc
                if _tp_all_ok(ar_err is None):
                    self._symm_ar_buf = ar_buf
                    self._symm_ar_handle = ar_handle
                else:
                    logger.warning(
                        "HY4 symmetric-memory TP all-reduce unavailable; using existing TP collective: %s",
                        ar_err or "peer TP rank failed probe",
                    )
            else:
                logger.warning(
                    "HY4 symmetric-memory TP all-reduce unavailable; using existing TP collective: %s",
                    ar_err or "peer TP rank failed allocation",
                )

        self._symm_ag_buf = None
        self._symm_ag_handle = None
        self._symm_rs_buf = None
        self._symm_rs_handle = None
        self._symm_h2d_ready = False
        if self._symm_ar_buf is not None and self.dp_size > 1:
            ag_buf = rs_buf = None
            ag_handle = rs_handle = None
            h2d_err: Optional[Exception] = None
            try:
                ag_buf = symm_mem.empty(
                    (self.dp_size * self.max_bucket, self.hidden_size + self._router_meta_cols),
                    dtype=torch.bfloat16, device=self.device,
                )
                rs_buf = symm_mem.empty(
                    (self.dp_size * self.max_bucket, self.hidden_size),
                    dtype=torch.bfloat16, device=self.device,
                )
            except Exception as exc:
                h2d_err = exc
            if _tp_all_ok(h2d_err is None):
                try:
                    ag_handle = symm_mem.rendezvous(ag_buf, self.tp_group)
                    rs_handle = symm_mem.rendezvous(rs_buf, self.tp_group)
                    probe_ag_in = torch.ones(
                        (1, self.hidden_size + self._router_meta_cols), dtype=torch.bfloat16, device=self.device,
                    )
                    torch.ops.symm_mem.multimem_all_gather_out(
                        probe_ag_in, self.tp_group.group_name, ag_buf[:self.tp_size],
                    )
                    rs_buf[:self.tp_size].fill_(1.0)
                    probe_rs_out = torch.empty(
                        (1, self.hidden_size), dtype=torch.bfloat16, device=self.device,
                    )
                    torch.ops.symm_mem.reduce_scatter_out(
                        rs_buf[:self.tp_size].view(-1),
                        self.tp_group.group_name,
                        False,
                        probe_rs_out.view(-1),
                    )
                    got_rs = float(probe_rs_out[0, 0].item())
                    if got_rs != float(self.tp_size):
                        raise RuntimeError(
                            f"symm_mem.reduce_scatter_out smoke returned {got_rs}, expected {float(self.tp_size)}"
                        )
                except Exception as exc:
                    h2d_err = exc
                if _tp_all_ok(h2d_err is None):
                    self._symm_ag_buf = ag_buf
                    self._symm_ag_handle = ag_handle
                    self._symm_rs_buf = rs_buf
                    self._symm_rs_handle = rs_handle
                    self._symm_h2d_ready = True
                else:
                    logger.warning(
                        "HY4 symmetric-memory H2D TP collectives unavailable; "
                        "using existing TP collectives: %s",
                        h2d_err or "peer TP rank failed probe",
                    )
            else:
                logger.warning(
                    "HY4 symmetric-memory H2D TP collectives unavailable; "
                    "using existing TP collectives: %s",
                    h2d_err or "peer TP rank failed allocation",
                )

        # Payload width, mask gathers and reduction order must agree across
        # nodes, not just within a TP group. Every rank participates here,
        # including ranks that failed the earlier local allocation/probes.
        if self.dp_size > 1 and dist.is_initialized():
            ready = torch.tensor(
                [int(self._symm_h2d_ready)], dtype=torch.int32, device=self.device,
            )
            dist.all_reduce(ready, op=ReduceOp.MIN, group=self.dp_group)
            all_ready = bool(ready.item())
            if self._symm_h2d_ready and not all_ready:
                logger.warning(
                    "HY4 symmetric-memory H2D disabled: a peer DP group failed setup; "
                    "using the common token payload and collective order"
                )
            self._symm_h2d_ready = all_ready

        self._ladder_captured = False
        self._kv_signature: Optional[Tuple[int, ...]] = None
        self._graph_manager: Optional[CUDAGraphManager] = None
        self._seg_dense_name = "hy_v4/whole_dense"
        self._seg_sparse_name = "hy_v4/whole_sparse"
        self._statics: Dict[int, _BucketStatics] = {}
        self._row_maps: Dict[int, _BucketRowMaps] = {}

        # Bound KV caches (fixed VMM addresses verified on every resume/step)
        self._primary_k_caches: List[torch.Tensor] = []
        self._aux_k_caches: Dict[int, torch.Tensor] = {}
        self._page_size = 0
        self._aux_page_size = 0
        self._max_pages = 0
        self._max_aux_pages = 0

        # Static host-KV staging buffers filled inside the captured graph
        self._kv_key_buffer: Optional[torch.Tensor] = None
        self._index_key_buffer: Optional[torch.Tensor] = None
        self._index_scale_buffer: Optional[torch.Tensor] = None

        # Per-step armed state
        self._step_active = False
        self._step_bucket = 0
        self._step_regime = "dense"
        self._step_bsz = 0
        self._fallbacks_logged: Dict[str, int] = {}

    @property
    def ladder_captured(self) -> bool:
        return self._ladder_captured

    def _warn_fallback(self, reason: str) -> None:
        n = self._fallbacks_logged.get(reason, 0) + 1
        self._fallbacks_logged[reason] = n
        if n == 1 or n in (10, 100, 1000) or n % 10000 == 0:
            logger.warning(
                "[HY4_DECODE_GRAPH] rank=%d eager fallback (x%d): %s",
                self.rank,
                n,
                reason,
            )

    def _kv_pool_signature(self, primary_mgr, aux_mgr) -> Tuple[object, ...]:
        sig: List[object] = [int(primary_mgr.config.page_size_tokens)]
        for i in range(self.num_layers):
            k_cache, _ = primary_mgr.get_layer_kv_cache(i)
            sig.append((int(k_cache.data_ptr()), tuple(k_cache.shape)))
        if aux_mgr is not None:
            sig.append(int(aux_mgr.config.page_size_tokens))
            for i in self.full_layers:
                aux_k, _ = aux_mgr.get_layer_kv_cache(i)
                sig.append((int(aux_k.data_ptr()), tuple(aux_k.shape)))
        return tuple(sig)

    def _require_signature(self, primary_mgr, aux_mgr) -> None:
        sig = self._kv_pool_signature(primary_mgr, aux_mgr)
        if sig != self._kv_signature:
            raise RuntimeError(
                f"[HY4_DECODE_GRAPH] rank={self.rank}: GPU KV pool addresses changed "
                "after graph ladder capture; reserved VMM KV pool must remap in place"
            )

    def _collective_barrier(self) -> None:
        torch.cuda.synchronize(self.device)
        if dist.is_available() and dist.is_initialized():
            dist.barrier()

    def _bind_kv_caches(self, primary_mgr, aux_mgr) -> None:
        self._page_size = int(primary_mgr.config.page_size_tokens)
        self._primary_k_caches = []
        for i in range(self.num_layers):
            k_cache, _ = primary_mgr.get_layer_kv_cache(i)
            self._primary_k_caches.append(k_cache)
        self._max_pages = max(
            1,
            (self.max_context_length + self._page_size - 1) // self._page_size,
        )

        if aux_mgr is None:
            raise RuntimeError("HyV4DecodeStepGraph requires auxiliary GPU KV manager")
        self._aux_page_size = int(aux_mgr.config.page_size_tokens)
        self._aux_k_caches = {}
        for i in self.full_layers:
            aux_k, _ = aux_mgr.get_layer_kv_cache(i)
            self._aux_k_caches[i] = aux_k
        self._max_aux_pages = max(
            1,
            (self.max_context_length + self._aux_page_size - 1) // self._aux_page_size,
        )

        # Ensure rotary tables & absorbed KV weights exist on GPU before capture.
        rotary = self.model.model.layers[0].self_attn.module.rotary_emb
        ensure_rotary_tables(
            rotary,
            max(self.max_context_length + max(64, self.verify_max_width), 65536),
            self.device,
        )
        for layer in self.model.model.layers:
            attn_mod = layer.self_attn.module
            if getattr(attn_mod, "_w_uk", None) is None:
                bind_absorbed_kv_weights(attn_mod)
            bind_packed_qkv_gate_weight(attn_mod)

        # Allocate shared post-replay host-KV staging buffers once.
        self._kv_key_buffer = torch.zeros(
            self.num_layers,
            self.max_bucket,
            1,
            1,
            self.kv_dim,
            dtype=torch.bfloat16,
            device=self.device,
        )
        self._index_key_buffer = torch.zeros(
            len(self.full_layers),
            self.max_bucket,
            self.index_head_dim,
            dtype=torch.float8_e4m3fn,
            device=self.device,
        )
        self._index_scale_buffer = torch.zeros(
            len(self.full_layers),
            self.max_bucket,
            dtype=torch.float32,
            device=self.device,
        )

    def _build_bucket_statics(self, bucket: int) -> _BucketStatics:
        if bucket in self._statics:
            return self._statics[bucket]
        st = _BucketStatics(
            bucket=bucket,
            input_ids=torch.zeros((bucket, 1), dtype=torch.int64, device=self.device),
            positions=torch.zeros((bucket,), dtype=torch.int32, device=self.device),
            rope_positions=torch.zeros((bucket,), dtype=torch.int32, device=self.device),
            cache_seqlens=torch.ones((bucket,), dtype=torch.int32, device=self.device),
            num_valid_tokens=torch.zeros((1,), dtype=torch.int32, device=self.device),
            page_table=torch.zeros((bucket, self._max_pages), dtype=torch.int32, device=self.device),
            aux_page_table=torch.zeros((bucket, self._max_aux_pages), dtype=torch.int32, device=self.device),
            slot_indices=torch.arange(bucket, dtype=torch.int32, device=self.device),
            write_slot_indices=torch.full((bucket,), -1, dtype=torch.int32, device=self.device),
            mqa_block_table=torch.zeros((bucket, self._max_aux_pages), dtype=torch.int32, device=self.device),
            mqa_context_lens=torch.zeros((bucket, 1), dtype=torch.int32, device=self.device),
            mqa_dg_context_lens=torch.ones((bucket, 1), dtype=torch.int32, device=self.device),
            q_fp8=torch.zeros((bucket, 1, self.index_n_heads, self.index_head_dim), dtype=torch.float8_e4m3fn, device=self.device),
            top_k=torch.zeros((bucket, self.index_topk), dtype=torch.int32, device=self.device),
            physical=torch.zeros((bucket, self.index_topk), dtype=torch.int32, device=self.device),
            valid_lengths=torch.zeros((bucket,), dtype=torch.int32, device=self.device),
        )
        if self.capture_layer_indices:
            shape = ((bucket, self.hidden_size) if self.capture_collapse_ihc else
                     (bucket, self.model_config.hc_mult, self.hidden_size))
            st.capture_outputs = {
                f"capture_layer_{idx:03d}_hidden": torch.empty(
                    shape, dtype=torch.bfloat16, device=self.device,
                ) for idx in self.capture_layer_indices
            }
        if self.verify_enabled:
            st.topk_outputs = {
                idx: torch.empty((bucket, self.index_topk), dtype=torch.int32, device=self.device)
                for idx in self.topk_output_layers
            }
        self._statics[bucket] = st
        return st

    # ------------------------------------------------------------------ #
    #  Graph-capturable 78-layer transformer body                        #
    # ------------------------------------------------------------------ #

    def _tp_allreduce_symm(self, tensor: torch.Tensor) -> torch.Tensor:
        """Reduce an output written directly into the registered symmetric buffer."""
        if self._symm_ar_buf is None or (
            tensor is not self._symm_ar_buf
            and (tensor._base is not self._symm_ar_buf or tensor.storage_offset() != 0)
        ):
            raise ValueError("Symmetric TP reduction requires the registered output buffer")
        torch.ops.symm_mem.multimem_all_reduce_(tensor, "sum", self.tp_group.group_name)
        return tensor

    def _dp_all_gather(self, dp_gathered: torch.Tensor, local: torch.Tensor) -> None:
        """Gather DP rows directly from each peer for small CUDA groups."""
        local = local.contiguous()
        if (local.is_cuda and self.device.type == "cuda"
                and 2 <= self.dp_size <= 4 and self._dp_comm is not None
                and hasattr(self._dp_comm, "send") and hasattr(self._dp_comm, "recv")
                and hasattr(self._dp_comm, "nccl")):
            m = local.shape[0]
            if (dp_gathered.shape != (self.dp_size * m, *local.shape[1:])
                    or dp_gathered.dtype != local.dtype
                    or dp_gathered.device != local.device
                    or not dp_gathered.is_contiguous()):
                raise ValueError("HyV4DecodeStepGraph: invalid DP all-gather output")
            dp_gathered[self.dp_rank * m:(self.dp_rank + 1) * m].copy_(local)
            with self._dp_comm.change_state(enable=True):
                self._dp_comm.nccl.ncclGroupStart()
                try:
                    for peer_dp in range(self.dp_size):
                        if peer_dp != self.dp_rank:
                            self._dp_comm.send(local, dst=peer_dp)
                            self._dp_comm.recv(
                                dp_gathered[peer_dp * m:(peer_dp + 1) * m], src=peer_dp,
                            )
                finally:
                    self._dp_comm.nccl.ncclGroupEnd()
        elif (local.is_cuda and self.device.type == "cuda"
                and 2 <= self.dp_size <= 4 and self._dp_ranks is not None
                and self.dp_group is not None):
            self._warn_fallback(
                "DP all-gather using non-primary ProcessGroup batch_isend_irecv path"
            )
            m = local.shape[0]
            if (dp_gathered.shape != (self.dp_size * m, *local.shape[1:])
                    or dp_gathered.dtype != local.dtype
                    or dp_gathered.device != local.device
                    or not dp_gathered.is_contiguous()):
                raise ValueError("HyV4DecodeStepGraph: invalid DP all-gather output")
            dp_gathered[self.dp_rank * m:(self.dp_rank + 1) * m].copy_(local)
            ops = []
            for peer_dp, peer_global in enumerate(self._dp_ranks):
                if peer_dp != self.dp_rank:
                    ops.append(dist.P2POp(dist.isend, local, peer_global, group=self.dp_group))
                    ops.append(dist.P2POp(
                        dist.irecv, dp_gathered[peer_dp * m:(peer_dp + 1) * m],
                        peer_global, group=self.dp_group,
                    ))
            for req in dist.batch_isend_irecv(ops):
                req.wait()
        elif self._dp_comm is not None:
            if local.is_cuda and self.device.type == "cuda":
                self._warn_fallback(
                    "DP all-gather using non-primary PyNccl collective path"
                )
            with self._dp_comm.change_state(enable=True):
                self._dp_comm.all_gather(dp_gathered, local)
        else:
            if local.is_cuda and self.device.type == "cuda":
                self._warn_fallback(
                    "DP all-gather using non-primary ProcessGroup all_gather_into_tensor path"
                )
            dist.all_gather_into_tensor(dp_gathered, local, group=self.dp_group)

    def _dp_reduce_scatter(self, my_slice: torch.Tensor, tp_reduced: torch.Tensor) -> None:
        """Exchange one slice per DP peer, then sum in FP32 before the store."""
        if (tp_reduced.is_cuda and self.device.type == "cuda"
                and 2 <= self.dp_size <= 4 and self._dp_comm is not None
                and hasattr(self._dp_comm, "send") and hasattr(self._dp_comm, "recv")
                and hasattr(self._dp_comm, "nccl")):
            m = my_slice.shape[0]
            if (tp_reduced.shape != (self.dp_size * m, *my_slice.shape[1:])
                    or my_slice.dtype != tp_reduced.dtype
                    or my_slice.device != tp_reduced.device
                    or not my_slice.is_contiguous()):
                raise ValueError("HyV4DecodeStepGraph: invalid DP reduce-scatter output")
            use_bf16_kernel = my_slice.dtype == torch.bfloat16 and my_slice.ndim == 2
            if use_bf16_kernel and triton is None:
                raise RuntimeError("HyV4DecodeStepGraph: BF16 DP reduction requires Triton")
            tp_reduced = tp_reduced.contiguous()
            peer_recv = torch.empty(
                ((self.dp_size - 1) * m, *my_slice.shape[1:]),
                dtype=tp_reduced.dtype, device=tp_reduced.device,
            )
            with self._dp_comm.change_state(enable=True):
                self._dp_comm.nccl.ncclGroupStart()
                try:
                    slot = 0
                    for peer_dp in range(self.dp_size):
                        if peer_dp != self.dp_rank:
                            self._dp_comm.send(
                                tp_reduced[peer_dp * m:(peer_dp + 1) * m], dst=peer_dp,
                            )
                            self._dp_comm.recv(
                                peer_recv[slot * m:(slot + 1) * m], src=peer_dp,
                            )
                            slot += 1
                finally:
                    self._dp_comm.nccl.ncclGroupEnd()
            self_slice = tp_reduced[self.dp_rank * m:(self.dp_rank + 1) * m]
            if use_bf16_kernel:
                n = my_slice.numel()
                _sum_dp_self_and_peers_bf16[(triton.cdiv(n, 256),)](
                    self_slice, peer_recv, my_slice, n, self.dp_size - 1, 256,
                )
            else:
                acc = self_slice.to(torch.float32)
                if self.dp_size > 1:
                    acc = acc + torch.sum(
                        peer_recv.view(self.dp_size - 1, *my_slice.shape),
                        dim=0, dtype=torch.float32,
                    )
                my_slice.copy_(acc.to(my_slice.dtype))
        elif (tp_reduced.is_cuda and self.device.type == "cuda"
                and 2 <= self.dp_size <= 4 and self._dp_ranks is not None
                and self.dp_group is not None):
            self._warn_fallback(
                "DP reduce-scatter using non-primary ProcessGroup all_to_all_single path"
            )
            if (tp_reduced.shape != (self.dp_size * my_slice.shape[0], *my_slice.shape[1:])
                    or my_slice.dtype != tp_reduced.dtype
                    or my_slice.device != tp_reduced.device
                    or not my_slice.is_contiguous()):
                raise ValueError("HyV4DecodeStepGraph: invalid DP reduce-scatter output")
            use_bf16_kernel = my_slice.dtype == torch.bfloat16 and my_slice.ndim == 2
            if use_bf16_kernel and triton is None:
                raise RuntimeError("HyV4DecodeStepGraph: BF16 DP reduction requires Triton")
            tp_reduced = tp_reduced.contiguous()
            recv_buf = torch.empty_like(tp_reduced)
            dist.all_to_all_single(recv_buf, tp_reduced, group=self.dp_group)
            if use_bf16_kernel:
                n = my_slice.numel()
                _sum_dp_slices_bf16[(triton.cdiv(n, 256),)](
                    recv_buf, my_slice, n, self.dp_size, 256,
                )
            else:
                my_slice.copy_(torch.sum(
                    recv_buf.view(self.dp_size, *my_slice.shape), dim=0, dtype=torch.float32,
                ).to(my_slice.dtype))
        elif self._dp_comm is not None:
            if tp_reduced.is_cuda and self.device.type == "cuda":
                self._warn_fallback(
                    "DP reduce-scatter using non-primary PyNccl collective path"
                )
            with self._dp_comm.change_state(enable=True):
                self._dp_comm.reduce_scatter(my_slice, tp_reduced, op=ReduceOp.SUM)
        else:
            if tp_reduced.is_cuda and self.device.type == "cuda":
                self._warn_fallback(
                    "DP reduce-scatter using non-primary ProcessGroup reduce_scatter_tensor path"
                )
            dist.reduce_scatter_tensor(my_slice, tp_reduced, op=ReduceOp.SUM, group=self.dp_group)

    def _h2d_gather(self, local: torch.Tensor) -> torch.Tensor:
        """Gather tokens or validity in ``[tp, dp, local_row, ...]`` order."""
        local = local.contiguous()
        dp_gathered = torch.empty(
            (self.dp_size * local.shape[0], *local.shape[1:]),
            dtype=local.dtype, device=local.device,
        )
        self._dp_all_gather(dp_gathered, local)
        if (self._symm_h2d_ready and local.dtype == torch.bfloat16
                and local.ndim == 2 and local.shape[1] == self._symm_ag_buf.shape[1]):
            gathered = self._symm_ag_buf[:self.tp_size * dp_gathered.shape[0]]
            torch.ops.symm_mem.multimem_all_gather_out(
                dp_gathered, self.tp_group.group_name, gathered,
            )
            return gathered
        gathered = torch.empty(
            (self.tp_size * dp_gathered.shape[0], *local.shape[1:]),
            dtype=local.dtype, device=local.device,
        )
        if self._tp_comm is not None:
            with self._tp_comm.change_state(enable=True):
                self._tp_comm.all_gather(gathered, dp_gathered)
        else:
            dist.all_gather_into_tensor(gathered, dp_gathered, group=self.tp_group)
        return gathered

    def _h2d_reduce(self, partial: torch.Tensor, *, bucket: int) -> torch.Tensor:
        """TP RS, DP RS, then rebuild rows; shared shards are already fused in."""
        if bucket % self.tp_size:
            raise ValueError("Hierarchical EP bucket must be divisible by tp_size")
        local_bucket = bucket // self.tp_size
        tp_reduced = torch.empty(
            (self.dp_size * local_bucket, self.hidden_size),
            dtype=partial.dtype, device=partial.device,
        )
        if self._symm_h2d_ready and (
            partial is self._symm_rs_buf
            or (partial._base is self._symm_rs_buf and partial.storage_offset() == 0)
        ):
            torch.ops.symm_mem.reduce_scatter_out(
                partial.view(-1), self.tp_group.group_name, False, tp_reduced.view(-1),
            )
        elif self._tp_comm is not None:
            with self._tp_comm.change_state(enable=True):
                self._tp_comm.reduce_scatter(tp_reduced, partial, op=ReduceOp.SUM)
        else:
            dist.reduce_scatter_tensor(tp_reduced, partial, op=ReduceOp.SUM, group=self.tp_group)
        my_slice = torch.empty(
            (local_bucket, self.hidden_size), dtype=partial.dtype, device=partial.device,
        )
        self._dp_reduce_scatter(my_slice, tp_reduced)
        if (self._symm_h2d_ready and self._symm_ar_buf is not None
                and my_slice.dtype == torch.bfloat16):
            # bucket == tp_size * local_bucket; DP RS restores one TP row shard.
            out = self._symm_ar_buf[:bucket]
            torch.ops.symm_mem.multimem_all_gather_out(
                my_slice, self.tp_group.group_name, out,
            )
            return out
        out = torch.empty((bucket, self.hidden_size), dtype=partial.dtype, device=partial.device)
        if self._tp_comm is not None:
            with self._tp_comm.change_state(enable=True):
                self._tp_comm.all_gather(out, my_slice)
        else:
            dist.all_gather_into_tensor(out, my_slice, group=self.tp_group)
        return out

    def _run_resident_ep_moe_graph(
        self,
        layer_idx: int,
        moe,
        h2d: torch.Tensor,
        *,
        bucket: int,
        all_valid_mask: Optional[torch.Tensor],
        local_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from batchgen.models.hy.hy_v4.fused_ops import fused_silu_mul_packed

        resident = moe._resident_ep_moe
        guw, dw = self._shared_expert_packed[layer_idx]
        eplb_shards = getattr(self, "_eplb_shards", None)
        eplb_tables = getattr(self, "_eplb_tables", None)
        if (eplb_shards is None) != (eplb_tables is None):
            raise RuntimeError(
                "HyV4DecodeStepGraph: inconsistent EPLB state (eplb_shards vs eplb_tables)"
            )
        if eplb_tables is not None:
            if layer_idx not in eplb_shards:
                raise KeyError(
                    f"HyV4DecodeStepGraph: missing EPLB shard for MoE layer {layer_idx}"
                )
            w13, w2 = eplb_shards[layer_idx]
            moe_l = layer_idx - int(self.model_config.first_k_dense_replace)
            layer_eplb: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = (
                eplb_tables[0][moe_l],
                eplb_tables[1][moe_l],
                eplb_tables[2][moe_l],
            )
        else:
            w13, w2 = resident.w13, resident.w2
            layer_eplb = None

        if getattr(resident, "stack", None) is not None:
            def routed_gemm(x, w13, w2, weights, ids, **kwargs):
                return grouped_moe(
                    resident.stack, x, weights, ids,
                    scratch=self._fp8_scratch,
                    total_experts=self.model_config.n_routed_experts,
                    **kwargs,
                )
        else:
            from batchgen_kernels.triton.fused_moe_bf16 import (
                fused_moe_bf16 as routed_gemm,
            )

        route_eplb_kw = {"eplb_tables": layer_eplb} if layer_eplb is not None else {}

        # Case 1: single rank (canary / world_size == 1).
        if self.world_size == 1:
            shared_part = F.linear(fused_silu_mul_packed(F.linear(h2d, guw)), dw)
            masked_weight, local_ids = moe.gate.route_local_ep(
                h2d,
                expert_start=resident.expert_start,
                num_local_experts=resident.num_local_experts,
                valid_mask=all_valid_mask,
                **route_eplb_kw,
            )
            partial = routed_gemm(
                h2d,
                w13,
                w2,
                masked_weight,
                local_ids,
                swiglu_limit=resident.swiglu_limit,
                shared_add=shared_part,
            )
            return partial

        # Case 2: single DP group with intra-node TP=EP (dp_size == 1, tp_size > 1).
        if self.dp_size == 1:
            shared_part = F.linear(fused_silu_mul_packed(F.linear(h2d, guw)), dw)
            masked_weight, local_ids = moe.gate.route_local_ep(
                h2d,
                expert_start=resident.expert_start,
                num_local_experts=resident.num_local_experts,
                valid_mask=all_valid_mask,
                **route_eplb_kw,
            )
            partial = routed_gemm(
                h2d,
                w13,
                w2,
                masked_weight,
                local_ids,
                swiglu_limit=resident.swiglu_limit,
                shared_add=shared_part,
            )
            if self._tp_comm is not None:
                with self._tp_comm.change_state(enable=True):
                    self._tp_comm.all_reduce(partial, op=ReduceOp.SUM)
            else:
                dist.all_reduce(partial, op=ReduceOp.SUM, group=self.tp_group)
            return partial

        # Fork shared-expert GEMMs onto _shared_stream so they overlap with the
        # cross-node RDMA all_gather on the main capture stream.
        main_stream = (
            torch.cuda.current_stream(self.device)
            if self._shared_stream is not None
            else None
        )
        if main_stream is not None:
            self._ev_moe_in.record(main_stream)
            self._shared_stream.wait_event(self._ev_moe_in)
            with torch.cuda.stream(self._shared_stream):
                shared_part = F.linear(fused_silu_mul_packed(F.linear(h2d, guw)), dw)
                self._ev_shared_done.record(self._shared_stream)
        else:
            shared_part = F.linear(fused_silu_mul_packed(F.linear(h2d, guw)), dw)

        # Case 3: [tp_rank, dp_rank, local_row] throughout the collectives.
        if self.tp_size > 1 and bucket > _DP_FULL_MAX_BUCKET:
            if bucket % self.tp_size:
                raise ValueError("Hierarchical EP bucket must be divisible by tp_size")
            local_bucket = bucket // self.tp_size
            x_local = h2d.narrow(0, self.tp_rank * local_bucket, local_bucket)
            if self._symm_h2d_ready and self.hidden_size % 64 == 0:
                if local_valid_mask is None or local_valid_mask.shape != (local_bucket,):
                    raise ValueError("Routing before gather requires the local row validity mask")
                # Select globally first. Filtering before the gather would discard
                # routes needed by the other EP ranks.
                local_w, global_ids = moe.gate.route_local_ep(
                    x_local, expert_start=0,
                    num_local_experts=moe.gate.weight.shape[0],
                    valid_mask=local_valid_mask,
                )
                gathered = self._h2d_gather(pack_router_tokens(x_local, local_w, global_ids))
                all_tokens, masked_weight, local_ids = unpack_router_tokens(
                    gathered, self.hidden_size, moe.gate.num_experts_per_tok,
                    expert_start=resident.expert_start,
                    num_local_experts=resident.num_local_experts,
                    **route_eplb_kw,
                )
            else:
                all_tokens = self._h2d_gather(x_local)
                masked_weight, local_ids = moe.gate.route_local_ep(
                    all_tokens,
                    expert_start=resident.expert_start,
                    num_local_experts=resident.num_local_experts,
                    valid_mask=all_valid_mask,
                    **route_eplb_kw,
                )
            # The fused store consumes shared_part. Join before any such read;
            # routing and both gathers above overlap the shared-expert stream.
            if main_stream is not None:
                main_stream.wait_event(self._ev_shared_done)
            partial = routed_gemm(
                all_tokens, w13, w2, masked_weight, local_ids,
                swiglu_limit=resident.swiglu_limit,
                out=self._symm_rs_buf[:all_tokens.shape[0]] if self._symm_h2d_ready else None,
                shared_add=shared_part,
                shared_add_row_offset=self.dp_rank * local_bucket,
                shared_add_rows_per_group=local_bucket,
                shared_add_group_stride=self.dp_size * local_bucket,
            )
            return self._h2d_reduce(partial, bucket=bucket)

        # Case 4: DP-full rows. A shared TP shard is added only on its own
        # DP row slice, so DP RS then TP AR includes every shared shard once
        # while reducing TP all-reduce volume by dp_size and avoiding an
        # intra-node barrier before inter-node DP reduce-scatter.
        all_tokens = torch.empty(
            (self.dp_size * bucket, self.hidden_size), dtype=h2d.dtype, device=self.device,
        )
        self._dp_all_gather(all_tokens, h2d)
        masked_weight, local_ids = moe.gate.route_local_ep(
            all_tokens,
            expert_start=resident.expert_start,
            num_local_experts=resident.num_local_experts,
            valid_mask=all_valid_mask,
            **route_eplb_kw,
        )
        if main_stream is not None:
            main_stream.wait_event(self._ev_shared_done)
        partial = routed_gemm(
            all_tokens, w13, w2, masked_weight, local_ids,
            swiglu_limit=resident.swiglu_limit,
            shared_add=shared_part, shared_add_row_offset=self.dp_rank * bucket,
        )
        dp_slice = (
            self._symm_ar_buf[:bucket] if self._symm_ar_buf is not None
            else torch.empty((bucket, self.hidden_size), dtype=partial.dtype, device=self.device)
        )
        self._dp_reduce_scatter(dp_slice, partial)
        if self.tp_size > 1:
            if self._symm_ar_buf is not None:
                self._tp_allreduce_symm(dp_slice)
            elif self._tp_comm is not None:
                with self._tp_comm.change_state(enable=True):
                    self._tp_comm.all_reduce(dp_slice, op=ReduceOp.SUM)
            else:
                dist.all_reduce(dp_slice, op=ReduceOp.SUM, group=self.tp_group)
        return dp_slice

    def _forward_body(
        self,
        st: _BucketStatics,
        *,
        input_ids: torch.Tensor,
        num_valid_tokens: torch.Tensor,
        sparse: bool,
        capture_layer_indices: tuple[int, ...] = (),
        capture_collapse_ihc: bool = True,
    ) -> torch.Tensor:
        validate_capture_layers(capture_layer_indices, self.num_layers)
        if capture_layer_indices:
            shape = ((st.bucket, self.hidden_size) if capture_collapse_ihc else
                     (st.bucket, self.model_config.hc_mult, self.hidden_size))
            for idx in capture_layer_indices:
                name = f"capture_layer_{idx:03d}_hidden"
                if (st.capture_outputs is None or name not in st.capture_outputs
                        or st.capture_outputs[name].shape != shape
                        or st.capture_outputs[name].dtype != torch.bfloat16
                        or st.capture_outputs[name].device != self.device):
                    raise ValueError(f"HY4 capture buffer {name} must be allocated before graph capture")
        from batchgen_kernels.attention.dsa.paged_mqa_scorer import (
            paged_mqa_score_and_topk_prepared_out,
            paged_mqa_step_prologue_out,
        )
        from batchgen_kernels.attention.dsa.selected_page_table import (
            transform_selected_positions_out,
        )
        from batchgen_kernels.triton.kv_cache import (
            run_paged_kv_token_update_fused,
        )

        bucket = st.bucket
        inner = self.model.model
        layers = inner.layers
        first_attn = layers[0].self_attn.module
        rotary = first_attn.rotary_emb
        cos_cache, sin_cache = rotary._cos_cache, rotary._sin_cache

        valid_1d = (
            torch.arange(bucket, dtype=torch.int32, device=self.device)
            < num_valid_tokens
        )
        valid_col = valid_1d.unsqueeze(-1)
        zero_2d = torch.zeros((bucket, self.hidden_size), dtype=torch.bfloat16, device=self.device)

        h0 = inner.embed_tokens(input_ids.reshape(-1))
        h0 = torch.where(valid_col, h0, zero_2d)
        x = hc_prepare_input(h0, self.model_config.hc_mult, self.hidden_size)

        pos_long = st.rope_positions.long()
        cos = cos_cache.index_select(0, pos_long)
        sin = sin_cache.index_select(0, pos_long)

        valid_i32 = valid_1d.to(torch.int32).contiguous()
        all_valid_mask: Optional[torch.Tensor] = None
        local_valid_mask: Optional[torch.Tensor] = None
        if self.model_config.first_k_dense_replace < self.num_layers:
            if self.dp_size == 1:
                all_valid_mask = valid_i32
            elif self.tp_size > 1 and bucket > _DP_FULL_MAX_BUCKET:
                local_bucket = bucket // self.tp_size
                v_local = valid_i32.narrow(
                    0, self.tp_rank * local_bucket, local_bucket
                ).contiguous()
                if self._symm_h2d_ready and self.hidden_size % 64 == 0:
                    local_valid_mask = v_local
                else:
                    all_valid_mask = self._h2d_gather(v_local)
            else:
                all_valid_mask = torch.empty(
                    (self.dp_size * bucket,),
                    dtype=torch.int32,
                    device=self.device,
                )
                self._dp_all_gather(all_valid_mask, valid_i32)

        mla_schedule = None
        mqa_schedule_meta = None
        sm120 = _is_sm120()
        use_triton_mla = (
            not sm120
            and first_attn.num_heads <= 16
            and self.model_config.kv_lora_rank == 512
            and self.model_config.qk_rope_head_dim == 64
            and self.device.type == "cuda"
        )
        from batchgen.ops.attention.gqa.flashinfer_gqa import is_blackwell
        blackwell_dense = not sm120 and not sparse and not use_triton_mla and is_blackwell()
        if blackwell_dense:
            # FlashInfer MLA's CPU schedule embeds exact lengths. Graph replay
            # instead uses the BF16 sparse kernel over the complete dense prefix;
            # this regime is bounded by index_topk and keeps KV storage unchanged.
            from batchgen.ops.attention.mla.sparse_dispatch import dense_token_rows
            rows, lengths = dense_token_rows(
                st.page_table, st.cache_seqlens, self._page_size, self.index_topk,
            )
            st.physical.copy_(rows)
            st.valid_lengths.copy_(lengths)
        elif not sm120 and not sparse and not use_triton_mla:
            mla_schedule = decode_schedule(st.cache_seqlens, first_attn.num_heads)
        elif sparse:
            mqa_schedule_meta = paged_mqa_step_prologue_out(
                aux_page_table=st.aux_page_table,
                aux_slot_indices=st.slot_indices,
                cache_seqlens=st.cache_seqlens,
                block_table=st.mqa_block_table,
                context_lens=st.mqa_context_lens,
                deep_gemm_context_lens=st.mqa_dg_context_lens,
                page_size=self._aux_page_size,
                num_valid_tokens=num_valid_tokens,
            )
        cap_i32 = (st.cache_seqlens - 1).clamp(min=0).unsqueeze(-1)
        sparse_max_seqlen = self._max_aux_pages * self._aux_page_size
        write_slots = st.write_slot_indices if self.verify_enabled else st.slot_indices
        dense_topk = (dense_causal_topk(st.cache_seqlens, self.index_topk)
                      if not sparse and st.topk_outputs is not None else None)
        empty_rows = st.cache_seqlens == 0 if self.verify_enabled else None

        prev_mlp_out: Optional[torch.Tensor] = None
        post_gates: Optional[torch.Tensor] = None
        for layer_idx, layer in enumerate(layers):
            # --- Attention sub-block ---
            hc = layer.hc_attn_layer
            norm = layer.input_layernorm
            if prev_mlp_out is None:
                normed, post_gates = fused_ihc_pre_rmsnorm(
                    x, hc.hc_fn.weight, hc.hc_scale, hc.hc_base, norm.weight,
                    magnitude=hc.magnitude, hc_eps=hc.hc_eps,
                    ihc_norm_eps=hc.layernorm_epsilon, rms_eps=norm.variance_epsilon,
                )
            else:
                normed, post_gates = fused_ihc_post_and_pre_rmsnorm(
                    prev_mlp_out, x, post_gates,
                    hc.hc_fn.weight, hc.hc_scale, hc.hc_base, norm.weight,
                    magnitude=hc.magnitude, hc_eps=hc.hc_eps,
                    ihc_norm_eps=hc.layernorm_epsilon, rms_eps=norm.variance_epsilon,
                    num_valid_tokens=num_valid_tokens,
                )

            attn = layer.self_attn.module
            q_a_norm, q_nope, q_rope, new_kv, gate_logits = project_mla_2d_with_gate(
                attn, normed, cos, sin
            )
            blocked_k = self._primary_k_caches[layer_idx]
            run_paged_kv_token_update_fused(
                k_cache=blocked_k,
                k_tokens=new_kv,
                page_table=st.page_table,
                slot_indices=write_slots,
                token_indices=st.positions,
                page_size_tokens=self._page_size,
                num_valid_tokens=num_valid_tokens,
            )
            self._kv_key_buffer[layer_idx, :bucket, 0, 0].copy_(new_kv)

            full = self.indexer_types[layer_idx] == "full"
            if full:
                pos_idx = self._full_layer_pos[layer_idx]
                aux_blocked_k = self._aux_k_caches[layer_idx]
                write_decode_index_keys_fp8(
                    attn.indexer,
                    normed,
                    cos_cache=cos_cache,
                    sin_cache=sin_cache,
                    positions=st.positions,
                    rope_positions=st.rope_positions,
                    aux_blocked_k=aux_blocked_k,
                    aux_page_table=st.aux_page_table,
                    slot_indices=write_slots,
                    page_size=self._aux_page_size,
                    k_fp8_out=self._index_key_buffer[pos_idx, :bucket],
                    scales_out=self._index_scale_buffer[pos_idx, :bucket],
                    num_valid_tokens=num_valid_tokens,
                )
                if sparse:
                    q_idx, gates = project_index_q_and_gates(
                        attn.indexer, q_a_norm, normed, cos, sin
                    )
                    q_fp8, score_weights = quantize_index_q_and_fold_gates(q_idx, gates)
                    st.q_fp8.view(
                        bucket, self.index_n_heads, self.index_head_dim
                    ).copy_(q_fp8)
                    paged_mqa_score_and_topk_prepared_out(
                        q=q_idx,
                        aux_blocked_k=aux_blocked_k,
                        head_gates=score_weights,
                        cache_seqlens=st.cache_seqlens,
                        q_fp8=st.q_fp8,
                        block_table=st.mqa_block_table,
                        context_lens=st.mqa_context_lens,
                        deep_gemm_context_lens=st.mqa_dg_context_lens,
                        schedule_meta=mqa_schedule_meta,
                        top_k_indices=st.top_k,
                        topk=self.index_topk,
                        max_seqlen=sparse_max_seqlen,
                        index_head_dim=self.index_head_dim,
                        page_size=self._aux_page_size,
                        num_valid_tokens=num_valid_tokens,
                        q_prequantized=True,
                    )
                    clamped_topk = torch.minimum(st.top_k, cap_i32)
                    transform_selected_positions_out(
                        st.page_table,
                        st.cache_seqlens,
                        clamped_topk,
                        st.physical,
                        st.valid_lengths,
                        page_size=self._page_size,
                        num_valid_tokens=num_valid_tokens,
                    )
                if st.topk_outputs is not None and layer_idx in st.topk_outputs:
                    if sparse:
                        st.topk_outputs[layer_idx].copy_(st.top_k)
                    else:
                        st.topk_outputs[layer_idx].copy_(dense_topk)

            if sparse and use_triton_mla:
                from batchgen_kernels.triton.mla_h8_decode import (
                    triton_mla_h8_sparse_decode,
                )

                q_abs = torch.bmm(q_nope.transpose(0, 1), attn._w_uk).transpose(0, 1)
                o_latent, lse = triton_mla_h8_sparse_decode(
                    q_abs,
                    q_rope,
                    blocked_k,
                    st.physical,
                    st.valid_lengths,
                    attn.softmax_scale,
                )
            elif sparse or blackwell_dense:
                q_abs = absorb_q(attn, q_nope)
                fa3_splits = 0 if bucket <= _FA3_AUTOSPLIT_MAX_BUCKET else 1
                o_latent, lse = sparse_mla_decode(
                    q_rope.unsqueeze(1).to(blocked_k.dtype).contiguous(),
                    q_abs.unsqueeze(1).to(blocked_k.dtype).contiguous(),
                    blocked_k,
                    st.physical,
                    st.valid_lengths,
                    attn.softmax_scale,
                    return_lse=True,
                    num_splits=fa3_splits,
                )
            elif use_triton_mla:
                from batchgen_kernels.triton.mla_h8_decode import (
                    triton_mla_h8_decode,
                )

                q_abs = torch.bmm(q_nope.transpose(0, 1), attn._w_uk).transpose(0, 1)
                o_latent, lse = triton_mla_h8_decode(
                    q_abs, q_rope, blocked_k, st.page_table, st.cache_seqlens,
                    attn.softmax_scale,
                )
            else:
                q_abs = torch.bmm(q_nope.transpose(0, 1), attn._w_uk).transpose(0, 1)
                query = (
                    torch.cat((q_abs, q_rope), dim=-1)
                    .unsqueeze(1)
                    .to(blocked_k.dtype)
                    .contiguous()
                )
                o_latent, lse = mla_paged_decode(
                    query,
                    blocked_k,
                    st.page_table,
                    st.cache_seqlens,
                    self.model_config.kv_lora_rank,
                    attn.softmax_scale,
                    schedule=mla_schedule,
                    return_lse=True,
                )
            if empty_rows is not None:
                o_latent = o_latent.masked_fill(empty_rows.reshape(-1, *([1] * (o_latent.ndim - 1))), 0)
                lse = lse.masked_fill(empty_rows.reshape(-1, *([1] * (lse.ndim - 1))), 0)
            attn_out = finish_absorbed_with_sink(
                attn, o_latent, lse, normed, gate_logits=gate_logits,
                tp_comm=self._tp_comm,
                tp_allreduce_fn=self._tp_allreduce_symm if self._symm_ar_buf is not None else None,
                out_buf=self._symm_ar_buf[:bucket] if self._symm_ar_buf is not None else None,
            )

            # --- MLP / MoE sub-block (fused post-attn iHC + pre-MLP iHC+RMSNorm) ---
            hc = layer.hc_mlp_layer
            norm = layer.post_attention_layernorm
            normed, post_gates = fused_ihc_post_and_pre_rmsnorm(
                attn_out, x, post_gates,
                hc.hc_fn.weight, hc.hc_scale, hc.hc_base, norm.weight,
                magnitude=hc.magnitude, hc_eps=hc.hc_eps,
                ihc_norm_eps=hc.layernorm_epsilon, rms_eps=norm.variance_epsilon,
                num_valid_tokens=num_valid_tokens,
            )
            if layer_idx < self.model_config.first_k_dense_replace:
                mlp_out = layer.mlp(normed)
            else:
                mlp_out = self._run_resident_ep_moe_graph(
                    layer_idx,
                    layer.mlp,
                    normed,
                    bucket=bucket,
                    all_valid_mask=all_valid_mask,
                    local_valid_mask=local_valid_mask,
                )
            if layer_idx in capture_layer_indices:
                x = hy4_hc_post(
                    mlp_out, x, post_gates, inplace=True, num_valid_tokens=num_valid_tokens
                )
                tapped = inner.hc_head(x) if capture_collapse_ihc else x
                st.capture_outputs[f"capture_layer_{layer_idx:03d}_hidden"].copy_(tapped)
                prev_mlp_out = None
            else:
                prev_mlp_out = mlp_out

        if prev_mlp_out is not None and post_gates is not None:
            x = hy4_hc_post(
                prev_mlp_out, x, post_gates, inplace=True, num_valid_tokens=num_valid_tokens
            )

        out = inner.norm(inner.hc_head(x))
        return torch.where(valid_col, out, zero_2d)

    # ------------------------------------------------------------------ #
    #  Prewarm + capture-once before readiness (K1)                      #
    # ------------------------------------------------------------------ #

    @torch.inference_mode(False)
    @torch.no_grad()
    def prewarm_decode_graphs(self, *, primary_mgr=None, aux_mgr=None) -> bool:
        if primary_mgr is None and aux_mgr is None:
            ps = AttnWrapperBase.current_phase_state()
            if ps.phase != "decode":
                return False
            primary_mgr = ps.gpu_paged_kv_manager
            aux_mgr = ps.gpu_paged_kv_manager_aux
        if primary_mgr is None or aux_mgr is None:
            return False

        if self._ladder_captured:
            self._require_signature(primary_mgr, aux_mgr)
            return True

        # The SM120 scorer warms Triton through the same public entry point.
        # Reject older scorer builds before they can import DeepGEMM.
        if _is_sm120():
            warm_paged_mqa_logits = require_sm120_paged_scorer(self.device).warm_paged_mqa_logits
        else:
            from batchgen_kernels.attention.dsa.paged_mqa_scorer import warm_paged_mqa_logits

        start = time.perf_counter()
        self._bind_kv_caches(primary_mgr, aux_mgr)
        self._kv_signature = self._kv_pool_signature(primary_mgr, aux_mgr)

        first_aux = self._aux_k_caches[self.full_layers[0]]
        sparse_max_seqlen = self._max_aux_pages * self._aux_page_size
        for bucket in self.bucketing.bucket_sizes:
            warm_paged_mqa_logits(
                aux_blocked_k=first_aux,
                batch=int(bucket),
                num_heads=self.index_n_heads,
                index_head_dim=self.index_head_dim,
                max_pages_per_seq=self._max_aux_pages,
                max_seqlen=sparse_max_seqlen,
                page_size=self._aux_page_size,
            )

        mgr = CUDAGraphManager(self.bucketing, device=self.device)
        mgr.WARMUP_ITERATIONS = _WARMUP_ITERS
        mgr.WARMUP_ITERATIONS_SUBSEQUENT = _WARMUP_ITERS
        mgr.register_segment(self._seg_dense_name, _HyV4WholeSegment(self, sparse=False))
        mgr.register_segment(self._seg_sparse_name, _HyV4WholeSegment(self, sparse=True))

        for bucket in reversed(self.bucketing.bucket_sizes):
            b = int(bucket)
            self._collective_barrier()
            # Use no_grad() rather than inference_mode() so static buffers allocated
            # inside setup_static_buffers remain normal tensors updatable under no_grad().
            with torch.no_grad():
                try:
                    mgr.warmup_and_capture_buckets([b])
                except torch.OutOfMemoryError as exc:
                    raise RuntimeError(
                        f"HY4 graph prewarm exhausted memory at bucket={b}, "
                        f"verify_width={self.verify_max_width}; the complete ladder "
                        "must fit before replay"
                    ) from exc
            self._collective_barrier()

        self._graph_manager = mgr
        self._ladder_captured = True
        torch.cuda.empty_cache()
        if self.rank == 0:
            logger.info(
                "[HY4_DECODE_GRAPH] rank=0 captured whole-model decode ladder "
                "(buckets=%s regimes=dense+sparse TP=%d EP=%d) in %.2fs",
                list(self.bucketing.bucket_sizes),
                self.tp_size,
                self.world_size,
                time.perf_counter() - start,
            )
        return True

    # ------------------------------------------------------------------ #
    #  Worker decode_engine step API                                     #
    # ------------------------------------------------------------------ #

    def _stage_verify_rows(self, st, input_ids, prefix_lengths, valid_token_widths, context):
        batch, width = input_ids.shape
        rows = batch * width
        positions, lengths, valid = verify_row_metadata(prefix_lengths, width, valid_token_widths)
        torch._assert_async(((positions >= 0) & ((positions < self.max_context_length) | ~valid)).all(),
                            "HY4 active verify position exceeds the configured context")
        torch._assert_async((prefix_lengths <= self.max_context_length).all(),
                            "HY4 verify prefix exceeds the configured context")
        st.input_ids.zero_()
        st.input_ids[:rows, 0].copy_(input_ids.reshape(-1))
        st.positions.zero_()
        st.positions[:rows].copy_(positions)
        st.rope_positions.copy_(st.positions)
        st.cache_seqlens.zero_()
        st.cache_seqlens[:rows].copy_(lengths)
        st.num_valid_tokens.fill_(rows)
        st.write_slot_indices.fill_(-1)
        st.write_slot_indices[:rows].copy_(st.slot_indices[:rows].masked_fill(~valid, -1))
        for manager, layer, dest in (
            (context.primary, 0, st.page_table),
            (context.auxiliary, self.full_layers[0], st.aux_page_table),
        ):
            _, _, table = manager.get_layer_kv_with_page_table(layer)
            slots = manager.page_table_slot_index_tensor
            if slots is None or slots.shape != (batch,):
                raise ValueError("HY4 verify graph requires one prepared slot per sequence")
            torch._assert_async(((slots >= 0) & (slots < table.shape[0])).all(),
                                "HY4 verify slot is outside its page table")
            cols = min(table.shape[1], dest.shape[1])
            if cols == 0:
                raise ValueError("HY4 verify page table has no columns")
            page_size = manager.config.page_size_tokens
            torch._assert_async((lengths <= cols * page_size).all(),
                                "HY4 verify readable length exceeds its page table")
            ordered = table[:, :cols].index_select(0, slots.long())
            dest.zero_()
            dest[:rows, :cols].copy_(ordered.repeat_interleave(width, 0))
            write_positions = torch.where(valid, positions, 0)
            pages = dest[:rows].gather(1, (write_positions // page_size).long()[:, None])[:, 0]
            cache, _ = manager.get_layer_kv_cache(layer)
            torch._assert_async(((~valid) | ((pages >= 0) & (pages < cache.shape[0]))).all(),
                                "HY4 active verify write page is not resident")

    def _export_verify_outputs(self, graph_out, st, batch, width, context):
        """Snapshot provisional results before another replay can overwrite them."""
        rows = batch * width
        primary = self._kv_key_buffer[:, :rows].clone().view(
            self.num_layers, batch, width, 1, self.kv_dim,
        )
        keys = self._index_key_buffer[:, :rows].clone().view(
            len(self.full_layers), batch, width, 1, self.index_head_dim,
        )
        scales = self._index_scale_buffer[:, :rows].clone().view(len(self.full_layers), batch, width)
        for idx in range(self.num_layers):
            context.capture_kv(idx, primary[idx])
        for pos, idx in enumerate(self.full_layers):
            context.capture_kv(idx, keys[pos], scales=scales[pos], auxiliary=True)
            if st.topk_outputs is not None and idx in st.topk_outputs:
                context.last_topk[idx] = st.topk_outputs[idx][:rows].clone()
        hidden = graph_out["hidden_states"][:rows].clone()
        return dict(
            logits=project_lm_head(self.model.lm_head, hidden,
                                   enable_fp32=self.model.config.enable_lm_head_fp32,
                                   tp_comm=self._tp_comm),
            hidden_states=hidden,
            captured_hidden_states={
                idx: graph_out[f"capture_layer_{idx:03d}_hidden"][:rows].clone()
                for idx in self.capture_layer_indices
            },
        )

    def verify_multi_token(self, input_ids, *, prefix_lengths, valid_token_widths,
                           context, capture_layer_indices, capture_collapse_ihc):
        """Replay the sealed transformer for sequence-major ``T = B * W`` rows."""
        if not self.verify_enabled:
            raise RuntimeError("HY4 decode graph was constructed without verification support")
        if (capture_layer_indices != self.capture_layer_indices
                or capture_collapse_ihc != self.capture_collapse_ihc):
            raise ValueError("HY4 verify capture signature differs from the prewarmed ladder")
        if input_ids.shape[1] > self.verify_max_width:
            raise ValueError("HY4 verify width exceeds the prewarmed width")
        rows = input_ids.numel()
        group_rows = self.verify_group_tokens
        if group_rows is None:
            if self.dp_size > 1:
                raise RuntimeError("HY4 verify requires agreed host token counts on every DP rank")
            group_rows = rows
        if group_rows < rows:
            raise ValueError("HY4 verify local rows exceed the agreed group token count")
        bucket = self.bucketing.get_padded_size(max(1, group_rows))
        if not self._ladder_captured:
            raise RuntimeError("HY4 verify graph was not prewarmed before readiness (K1)")
        if self._graph_manager is None:
            raise RuntimeError("HY4 verify graph prewarm did not capture the complete ladder")
        self._require_signature(context.primary, context.auxiliary)
        st = self._statics[bucket]
        self._stage_verify_rows(st, input_ids, prefix_lengths, valid_token_widths, context)
        segment = self._seg_sparse_name if context.max_seqlen > self.index_topk else self._seg_dense_name
        graph_out = self._graph_manager.replay(
            segment, bucket, input_ids=st.input_ids, num_valid_tokens=st.num_valid_tokens,
        )
        return self._export_verify_outputs(graph_out, st, *input_ids.shape, context)

    def _aligned_page_table_slice(
        self, manager, seq_ids: Sequence[int], max_cols: int
    ) -> torch.Tensor:
        ps = AttnWrapperBase.current_phase_state()
        _, _, raw_table = manager.get_layer_kv_with_page_table(
            0 if manager is ps.gpu_paged_kv_manager else self.full_layers[0]
        )
        ptm = manager._gpu_page_table_manager
        if list(seq_ids) != ptm.slot_to_seq_id:
            slot_map = ptm.seq_id_to_slot
            slots = torch.tensor(
                [int(slot_map[int(s)]) for s in seq_ids],
                device="cpu",
                dtype=torch.long, pin_memory=raw_table.device.type == "cuda",
            )
            raw_table = raw_table.index_select(0, slots.to(raw_table.device, non_blocking=True))
        cols = min(int(raw_table.shape[1]), max_cols)
        rows = raw_table[:, :cols]
        return rows if rows.dtype == torch.int32 else rows.to(dtype=torch.int32)

    def _validate_control_channel(self, need_dp: bool, need_tp: bool) -> bool:
        """Validate the CPU Gloo control channel before any CUDA allocation or NCCL probe."""
        real_pg = (
            (need_dp and isinstance(self.dp_group, dist.ProcessGroup))
            or (need_tp and isinstance(self.tp_group, dist.ProcessGroup))
        )
        expected_world = self.dp_size * self.tp_size
        if self.world_gloo_group is not None:
            if self.world_size != expected_world:
                raise RuntimeError(
                    f"HyV4DecodeStepGraph rank {self.rank}: world-wide PyNccl init "
                    f"requires world_size ({self.world_size}) == dp_size * tp_size ({expected_world})"
                )
            if isinstance(self.world_gloo_group, dist.ProcessGroup):
                backend = dist.get_backend(self.world_gloo_group)
                if backend != "gloo":
                    raise ValueError(
                        f"HyV4DecodeStepGraph rank {self.rank}: world_gloo_group must use "
                        f"the CPU 'gloo' backend, got {backend!r}"
                    )
                ranks = tuple(dist.get_process_group_ranks(self.world_gloo_group))
                if ranks != tuple(range(self.world_size)):
                    raise ValueError(
                        f"HyV4DecodeStepGraph rank {self.rank}: world_gloo_group ranks "
                        f"{ranks} do not match world_size={self.world_size}"
                    )
            return True
        if real_pg:
            if self.world_size != expected_world:
                raise RuntimeError(
                    f"HyV4DecodeStepGraph rank {self.rank}: world-wide PyNccl init "
                    f"requires world_size ({self.world_size}) == dp_size * tp_size ({expected_world})"
                )
            if dist.get_backend() != "gloo":
                raise ValueError(
                    f"HyV4DecodeStepGraph rank {self.rank}: pre-established CPU Gloo "
                    "world_gloo_group is required for zero-CUDA-allocation PyNccl coordination"
                )
            return True
        return False

    def _world_all_ok(self, local_ok: bool, flag: torch.Tensor) -> bool:
        """Unanimous consensus across all participating ranks over CPU Gloo (zero CUDA allocation)."""
        flag.fill_(1 if local_ok else 0)
        need_dp = self.dp_size > 1 and self.dp_group is not None
        need_tp = self.tp_size > 1 and self.tp_group is not None
        if self.world_gloo_group is not None:
            dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=self.world_gloo_group)
        elif (
            (need_dp and isinstance(self.dp_group, dist.ProcessGroup))
            or (need_tp and isinstance(self.tp_group, dist.ProcessGroup))
        ):
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        else:
            if need_dp:
                dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=self.dp_group)
            if need_tp:
                dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=self.tp_group)
        return int(flag.item()) == 1

    def _init_pynccl_comms(self) -> None:
        """Coordinate pre-bootstrap NCCL readiness and DP/TP PyNccl init across all ranks.

        Uses a pre-established CPU Gloo control channel (``world_gloo_group``) and a CPU
        1-element consensus flag so failure coordination requires zero CUDA allocations even
        under immediate first-call CUDA OOM. Phase 1 probes NCCLLibrary(), ncclGetUniqueId(),
        and CUDA unique-id buffer allocation world-wide BEFORE any subgroup bootstrap; Phases
        2a/2b coordinate returned DP and TP PyNcclCommunicator readiness across orthogonal
        groups. Faults raised mid-handshake inside core PyNcclCommunicator.__init__ remain
        governed by core pynccl / NCCL watchdog.
        """
        need_dp = self.dp_size > 1 and self.dp_group is not None
        need_tp = self.tp_size > 1 and self.tp_group is not None
        if not need_dp and not need_tp:
            return
        self._validate_control_channel(need_dp, need_tp)
        import batchgen.distributed.device_communicators.pynccl as pynccl_mod

        # CPU-only consensus buffer: coordination over world_gloo_group never allocates CUDA memory.
        consensus_flag = torch.ones(1, dtype=torch.int32, device="cpu")

        # Phase 1: Global NCCL library, ncclGetUniqueId, and device buffer probe BEFORE subgroup bootstrap.
        load_exc: Optional[Exception] = None
        try:
            nccl_lib = pynccl_mod.NCCLLibrary()
            nccl_lib.ncclGetUniqueId()
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.empty(128, dtype=torch.uint8, device=self.device)
        except Exception as exc:
            load_exc = exc
            logger.error(
                "HyV4DecodeStepGraph rank %d: NCCL pre-bootstrap probe failed: %s",
                self.rank,
                exc,
            )
        if not self._world_all_ok(load_exc is None, consensus_flag):
            raise RuntimeError(
                f"HyV4DecodeStepGraph rank {self.rank}: NCCL pre-bootstrap probe failed "
                "on one or more ranks; refusing uncoordinated DP/TP PyNccl bootstrap "
                "or silent ProcessGroup fallback"
            ) from load_exc

        # Phase 2a: Construct DP PyNccl communicator and verify world-wide readiness
        # BEFORE any rank enters the orthogonal TP communicator bootstrap.
        dp_comm = None
        if need_dp:
            dp_exc: Optional[Exception] = None
            try:
                dp_comm = pynccl_mod.PyNcclCommunicator(self.dp_group, device=self.device)
            except Exception as exc:
                dp_exc = exc
                logger.error(
                    "HyV4DecodeStepGraph rank %d: DP PyNcclCommunicator init failed: %s",
                    self.rank,
                    exc,
                )
            if not self._world_all_ok(
                dp_exc is None and dp_comm is not None and bool(dp_comm.available),
                consensus_flag,
            ):
                if dp_comm is not None and hasattr(dp_comm, "destroy"):
                    try:
                        dp_comm.destroy()
                    except Exception as cleanup_exc:
                        logger.warning(
                            "HyV4DecodeStepGraph rank %d: DP cleanup destroy failed: %s",
                            self.rank,
                            cleanup_exc,
                        )
                raise RuntimeError(
                    f"HyV4DecodeStepGraph rank {self.rank}: DP PyNcclCommunicator "
                    "unavailable on one or more ranks; refusing silent ProcessGroup fallback"
                ) from dp_exc

        # Phase 2b: Construct TP PyNccl communicator and verify world-wide readiness.
        tp_comm = None
        if need_tp:
            tp_exc: Optional[Exception] = None
            try:
                tp_comm = pynccl_mod.PyNcclCommunicator(self.tp_group, device=self.device)
            except Exception as exc:
                tp_exc = exc
                logger.error(
                    "HyV4DecodeStepGraph rank %d: TP PyNcclCommunicator init failed: %s",
                    self.rank,
                    exc,
                )
            if not self._world_all_ok(
                tp_exc is None and tp_comm is not None and bool(tp_comm.available),
                consensus_flag,
            ):
                for comm in (dp_comm, tp_comm):
                    if comm is not None and hasattr(comm, "destroy"):
                        try:
                            comm.destroy()
                        except Exception as cleanup_exc:
                            logger.warning(
                                "HyV4DecodeStepGraph rank %d: cleanup destroy failed: %s",
                                self.rank,
                                cleanup_exc,
                            )
                raise RuntimeError(
                    f"HyV4DecodeStepGraph rank {self.rank}: TP PyNcclCommunicator "
                    "unavailable on one or more ranks; refusing silent ProcessGroup fallback"
                ) from tp_exc
        self._dp_comm = dp_comm
        self._tp_comm = tp_comm

    def set_synced_max_group_batch(
        self,
        max_group_batch: Optional[int],
        *,
        generation: Optional[int] = None,
    ) -> None:
        """Update at scheduling boundaries; None clears an obsolete exact count."""
        if max_group_batch is not None and (
            type(max_group_batch) is not int or max_group_batch < 0
        ):
            raise ValueError("HyV4DecodeStepGraph: max group batch must be a nonnegative int")
        if self.dp_size > 1:
            if generation is None:
                raise ValueError(
                    "HyV4DecodeStepGraph: boundary generation is required when dp_size > 1"
                )
            if type(generation) is not int or generation < 0:
                raise ValueError("HyV4DecodeStepGraph: boundary generation must be a nonnegative int")
            if generation < self._boundary_generation:
                raise ValueError(
                    "HyV4DecodeStepGraph: stale boundary generation "
                    f"{generation} < {self._boundary_generation}"
                )
            if (
                generation == self._boundary_generation
                and max_group_batch != self._synced_max_group_batch
            ):
                raise ValueError(
                    "HyV4DecodeStepGraph: conflicting update at boundary generation "
                    f"{generation} ({self._synced_max_group_batch!r} -> {max_group_batch!r})"
                )
            self._boundary_generation = generation
        elif generation is not None:
            if type(generation) is not int or generation < 0:
                raise ValueError("HyV4DecodeStepGraph: boundary generation must be a nonnegative int")
            if generation < self._boundary_generation:
                raise ValueError(
                    "HyV4DecodeStepGraph: stale boundary generation "
                    f"{generation} < {self._boundary_generation}"
                )
            self._boundary_generation = generation
        self._synced_max_group_batch = max_group_batch

    def _synced_bucket(self, local_bsz: int) -> Optional[int]:
        dp_size = getattr(self, "dp_size", 1)
        if hasattr(self, "_synced_max_group_batch"):
            if dp_size <= 1:
                group_size = int(local_bsz)
            elif self._synced_max_group_batch is not None:
                group_size = self._synced_max_group_batch
            else:
                raise RuntimeError(
                    "HyV4DecodeStepGraph: missing boundary-synced group batch size; "
                    "set_rank_token_counts must run before decode"
                )
            if int(local_bsz) < 0 or int(local_bsz) > group_size:
                raise RuntimeError(
                    f"HyV4DecodeStepGraph: local batch {local_bsz} exceeds boundary-synced "
                    f"group batch {group_size} or is negative; refusing asymmetric fallback"
                )
        else:
            from batchgen.ops.moe.fused_moe_bf16_resident import ResidentEPMoELayer

            ntp = int(getattr(ResidentEPMoELayer, "num_tokens_per_rank", 0) or 0)
            if ntp > 0:
                synced_cap = self.tp_size * ntp
                if int(local_bsz) > synced_cap:
                    raise RuntimeError(
                        f"HY4 decode graph local bsz {local_bsz} exceeds control-plane "
                        f"synced capacity {synced_cap} (tp_size={self.tp_size}, ntp={ntp}); "
                        "refusing per-rank bucket divergence"
                    )
                group_size = synced_cap
            elif getattr(self, "dp_gloo_group", None) is not None:
                raise RuntimeError(
                    "HY4 decode graph requires control-plane synchronized "
                    "ResidentEPMoELayer.num_tokens_per_rank > 0 on multi-DP; "
                    "refusing unbounded per-step Gloo collective"
                )
            else:
                group_size = int(local_bsz)
        if group_size <= 0:
            return None
        try:
            return int(self.bucketing.get_padded_size(group_size))
        except ValueError:
            self._warn_fallback(
                f"group batch {group_size} exceeds top bucket {self.max_bucket}"
            )
            return None

    def begin_decode_step(self, input_ids: torch.Tensor) -> bool:
        self._step_active = False
        ps = AttnWrapperBase.current_phase_state()
        if ps.phase != "decode":
            return False
        if not self._ladder_captured:
            raise RuntimeError(
                f"HyV4DecodeStepGraph rank {getattr(self, 'rank', 0)}: "
                "decode graph ladder not captured; refusing per-rank eager fallback"
            )
        if self._graph_manager is None:
            raise RuntimeError(
                f"HyV4DecodeStepGraph rank {getattr(self, 'rank', 0)}: "
                "graph manager not initialized; refusing per-rank eager fallback"
            )
        primary_mgr = ps.gpu_paged_kv_manager
        aux_mgr = ps.gpu_paged_kv_manager_aux
        if primary_mgr is None or aux_mgr is None:
            raise RuntimeError(
                f"HyV4DecodeStepGraph rank {getattr(self, 'rank', 0)}: "
                "missing KV manager (missing primary or auxiliary KV manager; "
                "refusing per-rank eager fallback)"
            )

        seq_ids = list(ps.cur_batch or [])
        bsz = len(seq_ids)
        self._require_signature(primary_mgr, aux_mgr)

        if bsz > 0:
            positions = ps.position_ids
            seqlens = ps.cache_seqlens
            integer_dtypes = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)
            if (
                not isinstance(input_ids, torch.Tensor)
                or input_ids.ndim != 2
                or input_ids.shape != (bsz, 1)
                or input_ids.dtype not in integer_dtypes
            ):
                raise RuntimeError(
                    f"HY4 decode graph unexpected decode input_ids shape/dtype: "
                    f"{getattr(input_ids, 'shape', type(input_ids))}, "
                    f"{getattr(input_ids, 'dtype', None)}; expected integer tensor with shape ({bsz}, 1)"
                )
            if (
                not isinstance(positions, torch.Tensor)
                or positions.ndim != 2
                or positions.shape != (bsz, 1)
                or positions.dtype not in integer_dtypes
            ):
                reason = "missing decode metadata" if positions is None else "refusing silent broadcast"
                raise RuntimeError(
                    f"HY4 decode graph unexpected decode position_ids shape/dtype ({reason}): "
                    f"{getattr(positions, 'shape', type(positions))}, "
                    f"{getattr(positions, 'dtype', None)}; expected integer tensor with shape ({bsz}, 1)"
                )
            if (
                not isinstance(seqlens, torch.Tensor)
                or seqlens.ndim != 1
                or seqlens.shape[0] != bsz
                or seqlens.dtype not in integer_dtypes
            ):
                reason = "missing decode metadata" if seqlens is None else "refusing silent broadcast"
                raise RuntimeError(
                    f"HY4 decode graph unexpected decode cache_seqlens shape/dtype ({reason}): "
                    f"{getattr(seqlens, 'shape', type(seqlens))}, "
                    f"{getattr(seqlens, 'dtype', None)}; expected integer tensor with shape ({bsz},)"
                )
            if (
                isinstance(ps.max_seqlen, bool)
                or not isinstance(ps.max_seqlen, int)
                or ps.max_seqlen <= 0
            ):
                raise RuntimeError(
                    f"HY4 decode graph requires positive int max_seqlen for bsz={bsz}, "
                    f"got {ps.max_seqlen!r}"
                )

        bucket = self._synced_bucket(bsz)
        if bucket is None:
            return False

        if bsz > bucket:
            raise RuntimeError(
                f"HY4 decode graph local bsz {bsz} > synced bucket {bucket}; "
                "refusing per-rank eager fallback"
            )

        st = self._statics[bucket]
        if bsz > 0:
            pt_rows = self._aligned_page_table_slice(primary_mgr, seq_ids, self._max_pages)
            cols = int(pt_rows.shape[1])
            aux_rows = self._aligned_page_table_slice(aux_mgr, seq_ids, self._max_aux_pages)
            aux_cols = int(aux_rows.shape[1])

        max_seqlen = ps.max_seqlen if bsz > 0 else 0
        regime = "sparse" if (bsz > 0 and max_seqlen > self.index_topk) else "dense"

        if getattr(self, "verify_enabled", False):
            st.write_slot_indices.copy_(st.slot_indices)
            st.write_slot_indices[bsz:].fill_(-1)

        if bsz > 0:
            st.input_ids[:bsz].copy_(input_ids, non_blocking=True)
            if bsz < bucket:
                st.input_ids[bsz:].zero_()
            st.positions[:bsz].copy_(positions[:, 0].to(torch.int32), non_blocking=True)
            if bsz < bucket:
                st.positions[bsz:].zero_()
            st.rope_positions[:bsz].copy_(decode_positions(self.model, st.positions[:bsz], seq_ids))
            if bsz < bucket:
                st.rope_positions[bsz:].zero_()
            st.cache_seqlens[:bsz].copy_(seqlens.to(torch.int32), non_blocking=True)
            if bsz < bucket:
                st.cache_seqlens[bsz:].fill_(1)
            st.num_valid_tokens.fill_(bsz)

            st.page_table[:bsz, :cols].copy_(pt_rows, non_blocking=True)
            if bsz < bucket:
                st.page_table[bsz:, :cols].zero_()

            st.aux_page_table[:bsz, :aux_cols].copy_(aux_rows, non_blocking=True)
            if bsz < bucket:
                st.aux_page_table[bsz:, :aux_cols].zero_()
        else:
            # Empty DP rank: replay dense graph with 0 valid rows to match EP collectives.
            st.input_ids.zero_()
            st.positions.zero_()
            st.rope_positions.zero_()
            st.cache_seqlens.fill_(1)
            st.num_valid_tokens.zero_()
            if getattr(st, "page_table", None) is not None:
                st.page_table.zero_()
            if getattr(st, "aux_page_table", None) is not None:
                st.aux_page_table.zero_()

        self._step_bucket = bucket
        self._step_regime = regime
        self._step_bsz = bsz
        self._step_active = True
        return True

    def replay_whole_model_step(self, input_ids: torch.Tensor) -> torch.Tensor:
        del input_ids
        if not self._step_active:
            raise RuntimeError("HyV4DecodeStepGraph.replay_whole_model_step called unarmed")

        bucket = self._step_bucket
        regime = self._step_regime
        bsz = self._step_bsz
        st = self._statics[bucket]
        seg_name = self._seg_sparse_name if regime == "sparse" else self._seg_dense_name
        graph_out = self._graph_manager.replay(
            seg_name,
            bucket,
            input_ids=st.input_ids,
            num_valid_tokens=st.num_valid_tokens,
        )

        if bsz == 0:
            vocab = int(self.model.config.vocab_size)
            dtype = torch.float32 if self.model.config.enable_lm_head_fp32 else torch.bfloat16
            logits = torch.empty((0, 1, vocab), dtype=dtype, device=self.device)
            if getattr(self, "capture_layer_indices", ()):
                return logits, {idx: graph_out[f"capture_layer_{idx:03d}_hidden"][:0]
                                for idx in self.capture_layer_indices}
            return logits

        ps = AttnWrapperBase.current_phase_state()
        kv_cb = ps.kv_append_callback
        if kv_cb is not None and self._kv_key_buffer is not None:
            # Clone once so deferred D2H host-KV offloads never alias the next
            # step's graph replay writing into the static staging buffers.
            staged_kv = self._kv_key_buffer[:, :bsz].clone()
            for layer_idx in range(self.num_layers):
                kv_cb(layer_idx, staged_kv[layer_idx], None)
        aux_cb = ps.kv_append_callback_aux
        if aux_cb is not None and self._index_key_buffer is not None:
            staged_ik = self._index_key_buffer[:, :bsz].clone()
            staged_is = self._index_scale_buffer[:, :bsz].clone()
            for pos_idx, layer_idx in enumerate(self.full_layers):
                aux_cb(
                    layer_idx,
                    staged_ik[pos_idx].view(bsz, 1, 1, self.index_head_dim),
                    None,
                    staged_is[pos_idx],
                )

        hidden = graph_out["hidden_states"][:bsz]
        logits = project_lm_head(
            self.model.lm_head,
            hidden,
            enable_fp32=bool(self.model.config.enable_lm_head_fp32),
            tp_comm=self._tp_comm,
        )
        logits = logits.unsqueeze(1)
        if getattr(self, "capture_layer_indices", ()):
            return logits, {idx: graph_out[f"capture_layer_{idx:03d}_hidden"][:bsz]
                            for idx in self.capture_layer_indices}
        return logits

    def end_decode_step(self) -> None:
        self._step_active = False

    def release(self) -> None:
        if self._graph_manager is not None:
            for b in list(self.bucketing.bucket_sizes):
                self._graph_manager.drop_bucket(int(b))
            self._graph_manager = None
        self._fp8_scratch = None
        self._statics.clear()
        self._row_maps.clear()
        self._primary_k_caches.clear()
        self._aux_k_caches.clear()
        self._kv_key_buffer = None
        self._index_key_buffer = None
        self._index_scale_buffer = None
        self._symm_ar_buf = None
        self._symm_ar_handle = None
        self._symm_ag_buf = self._symm_ag_handle = None
        self._symm_rs_buf = self._symm_rs_handle = None
        self._symm_h2d_ready = False
        self._ladder_captured = False
        self._kv_signature = None
        self._step_active = False
        import gc

        gc.collect()
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        for comm_attr in ("_dp_comm", "_tp_comm"):
            comm = getattr(self, comm_attr, None)
            if comm is not None:
                try:
                    comm.destroy()
                except Exception as exc:
                    logger.warning(
                        "HyV4DecodeStepGraph.release: %s.destroy() failed: %s",
                        comm_attr,
                        exc,
                    )
                setattr(self, comm_attr, None)
