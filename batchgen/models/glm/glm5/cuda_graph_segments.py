"""CUDA-graph capturable GLM-5 DSA decode segments.

This module contains the first production integration bridge for the GLM-5
BF16 DSA graph path.  The segment starts at the already validated graph-safe
boundary:

    q_a, q_nope/q_rope, auxiliary indexer pages, primary MLA pages
      -> fused indexer score/top-k
      -> selected logical-to-physical token transform
      -> FA3 over a page-size-1 view of the resident KV (no copy)
      -> q/out absorb

``Glm5FullDsaAttnSegment`` additionally specializes an ``all_short`` graph
lifetime: when every admissible row's KV budget fits in ``index_topk`` the
whole indexer scoring chain and the transform are skipped and FA3 reads the
resident page-size-``page_size`` cache directly.

It deliberately does not change the default GLM-5 decode path.  Callers must
explicitly construct and register this segment, and unsupported production
preconditions should fast-fail before replay rather than silently falling back.
"""

from __future__ import annotations

import contextlib
import logging

from dataclasses import dataclass, fields
from typing import Dict, Optional

import torch

try:
    from flash_attn_interface import flash_attn_with_kvcache as _fa3_with_kvcache
except ImportError:  # pragma: no cover - resolved by the node's FA3 install
    _fa3_with_kvcache = None

from batchgen.ops.quantization.act_quant import act_quant
from batchgen.models.glm.glm5.qb_wqb_merge_policy import glm5_qb_wqb_merge_enabled
from batchgen_kernels.triton.fused_rmsnorm_rope import (
    fused_rmsnorm_rope_with_q_native as _fused_rmsnorm_rope,
)
from batchgen.ops.attention.dsa.aux_indexer_k_writer import (
    aux_cache_applies_hadamard,
    aux_cache_data_dim,
    aux_cache_is_page_split,
    write_aux_indexer_k,
    write_aux_indexer_k_norm_rope,
)
from batchgen.ops.attention.dsa.sparse_decode_mla import (
    prepare_sparse_flash_mla_decode_tensor_metadata,
    prepare_sparse_flash_mla_decode_inputs,
    run_prepared_sparse_flash_mla_decode,
)
from batchgen.ops.attention.dsa.unified_selector import select_mla_kv_for_flashmla_bf16_out
from batchgen.cuda_graph.graph_manager import TensorSpec
from batchgen.models.glm.glm5.fp8_backend import is_sm120, sm120_linear, w8a8_deepgemm
from batchgen_kernels.attention.dsa.fp8_absorb import (
    FP8AbsorbWeights,
)
from batchgen_kernels.attention.dsa.bf16_absorb import (
    BF16AbsorbWeights,
    absorb_out_out,
    absorb_q_out,
)
from batchgen_kernels.attention.dsa.indexer_projection import (
    project_out as cuda_wk_proj_gemm_only_out,
    project_out as cuda_wq_b_proj_out,
    make_fp8_activation_scratch,
)
from batchgen.models.glm.glm5.indexer_wk_backend import glm5_indexer_wk_is_deepgemm
from batchgen.models.glm.glm5.norm_quant_fuse_policy import (
    glm5_norm_quant_fuse_site_enabled,
)
from batchgen_kernels.attention.dsa.fused_indexer_score import (
    FP8WqbWeightsCUDA,
    fused_paged_score_and_topk_with_slots_out,
    rope_hadamard_q_out,
)
from batchgen_kernels.attention.dsa.head_gates import head_gates_out
from batchgen_kernels.attention.dsa.paged_mqa_logits import PAGED_MQA_NEXT_N
from batchgen_kernels.attention.dsa.paged_mqa_scorer import (
    paged_mqa_score_and_topk_out,
    paged_mqa_score_and_topk_prepared_out,
    paged_mqa_step_prologue_out,
    warm_paged_mqa_logits,
)
from batchgen_kernels.attention.dsa.query_pack import pack_flashmla_query_out
from batchgen_kernels.attention.dsa.selected_page_table import (
    transform_selected_positions_out,
)
from batchgen_kernels.triton.rmsnorm import fused_rmsnorm
from batchgen_kernels.triton.rmsnorm_fp8_quant_fused import fused_rmsnorm_fp8_quant


@dataclass
class _Glm5DsaSegmentBuffers:
    q_x_fp8: torch.Tensor
    q_x_scale: torch.Tensor
    q_tma_desc: torch.Tensor
    q_flat: torch.Tensor
    q_index: torch.Tensor
    # Scorer buffers. Exactly one of the two groups is allocated per bucket,
    # decided by the aux cache's format: `agg_scores` for the retired bf16
    # Triton scorer, the DeepGEMM trio for a page-split FP8 cache.
    agg_scores: torch.Tensor
    q_index_fp8: torch.Tensor
    aux_block_table: torch.Tensor
    aux_context_lens: torch.Tensor
    top_k_indices: torch.Tensor
    selected_mla_kv: torch.Tensor
    selected_lengths: torch.Tensor
    row_modes: torch.Tensor
    absorbed_q: torch.Tensor
    query_states: torch.Tensor
    attn_heads: torch.Tensor
    prepared_flashmla: object


@dataclass
class _Glm5FullDsaSegmentBuffers:
    valid_mask: torch.Tensor
    aux_valid_mask: torch.Tensor
    row_indices: torch.Tensor
    valid_rows_bf16: torch.Tensor
    valid_rows_ones: torch.Tensor
    valid_rows_zeros: torch.Tensor
    safe_slot_zeros: torch.Tensor
    skip_slot_neg_ones: torch.Tensor
    safe_seqlen_zeros: torch.Tensor
    kv_primary_slot_indices: torch.Tensor
    kv_aux_slot_indices: torch.Tensor
    safe_primary_slot_indices: torch.Tensor
    safe_aux_slot_indices: torch.Tensor
    safe_cache_seqlens: torch.Tensor
    # ``position_ids`` as int32, which is what the two paged cache updates
    # take. Step-level like the validity statics above: ``position_ids`` is a
    # whole-model graph input no layer writes.
    token_indices: torch.Tensor
    qkv_a: torch.Tensor
    q_a: torch.Tensor
    q_a_normed: torch.Tensor
    q_flat: torch.Tensor
    # The NoPE half has no buffer: the absorb GEMV reads it straight out of
    # `q_flat` with a head stride. `q_rope_4d` stays, as the fused rmsnorm+RoPE
    # kernel's contiguous destination and FA3's query.
    q_rope_4d: torch.Tensor
    new_compressed_kv: torch.Tensor
    indexer_k_raw: torch.Tensor
    indexer_k_x_fp8: torch.Tensor
    indexer_k_x_scale: torch.Tensor
    indexer_k_tma_desc: torch.Tensor
    q_x_fp8: torch.Tensor
    q_x_scale: torch.Tensor
    q_tma_desc: torch.Tensor
    q_flat_indexer: torch.Tensor
    q_index: torch.Tensor
    head_gates: torch.Tensor
    positions_expanded: torch.Tensor
    # Scorer buffers, one group per aux cache format (see
    # ``_make_scorer_buffers``): ``agg_scores`` is the retired bf16 Triton
    # scorer's dense aggregate, the other three are what
    # ``deep_gemm.fp8_paged_mqa_logits`` reads.
    agg_scores: torch.Tensor
    q_index_fp8: torch.Tensor
    aux_block_table: torch.Tensor
    aux_context_lens: torch.Tensor
    # The guarded copy of ``aux_context_lens`` DeepGEMM is handed (row 0
    # ``>= 1``). Written by the same preparation launch, so it is as
    # step-level as the two above; it was a per-layer ``torch.empty_like``
    # while the preparation pass itself still ran per layer.
    aux_deep_gemm_context_lens: torch.Tensor
    top_k_indices: torch.Tensor
    # Physical page-size-1 token IDs consumed as the FA3 ``page_table``; the
    # BF16 selected-KV slab (``selected_mla_kv``) and the FlashMLA query pack
    # (``query_states`` / ``prepared_flashmla``) are gone with the gather.
    selected_token_ids: torch.Tensor
    selected_lengths: torch.Tensor
    absorbed_q: torch.Tensor
    attn_heads: torch.Tensor
    # DeepGEMM's paged-MQA work schedule for this bucket's step, allocated by
    # DeepGEMM (no ``out=`` form) in the step prologue and read by every
    # indexer layer's logits call. Not a per-row buffer and not sliceable, so
    # each bucket derives its own; ``None`` until the prologue runs, and it
    # stays ``None`` for a bucket whose segments never score.
    aux_schedule_meta: object = None
    # Merged [q_b | wq_b] GEMM output, [batch, q_b_cols + wq_b_cols] bf16 and
    # contiguous, allocated only for a buffer set built for the merged version
    # (GLM5_QB_WQB_MERGE on, scoring graph). ``q_flat`` and ``q_flat_indexer``
    # are then its two column slices -- row stride = the merged width -- and
    # the private wq_b activation scratch (``q_x_fp8`` / ``q_x_scale`` /
    # ``q_tma_desc``) is a 1-element placeholder nothing reads. ``None`` keeps
    # the separate version's buffer set exactly as it was.
    q_flat_merged: Optional[torch.Tensor] = None


@dataclass
class _Glm5FullDsaSegmentOutputs:
    primary_k_tensor: torch.Tensor
    # The aux tensor the host append must receive: bf16 keys for an AoS aux
    # cache, e4m3 keys for a page-split one.
    indexer_k_tensor: torch.Tensor
    attn_output: torch.Tensor
    # fp32 per-token scales, allocated only for a page-split aux cache (an AoS
    # host region rejects scales, so None is the correct value there).
    indexer_k_scale: torch.Tensor | None = None


# Static-buffer footprint: capture runs largest-first, so the full per-row
# buffer set is allocated once for the largest bucket and every smaller bucket
# is a leading-dim slice view of that base. Views are safe because exactly one
# bucket's graph replays per step and every non-constant field is fully
# rewritten (out=/copy_) for rows [0, bucket) before it is read within that
# replay; constant fields are never written. One field class cannot be
# views and is rebuilt per bucket:
#   - FP8 activation scratch: its TMA descriptor bakes pointer + global rows.
# (The former ``prepared_flashmla`` rebuild is gone with the FlashMLA call:
# FA3 takes its inputs directly, so nothing bakes shapes at setup time.)
# One field is neither: ``aux_schedule_meta`` is not a buffer the segment
# allocates at all, but the step prologue's DeepGEMM-owned schedule for this
# bucket. It starts at its ``None`` default in every set -- carrying the base
# bucket's schedule into a smaller bucket's view would hand DeepGEMM a
# schedule built for the wrong row count.
_GLM5_DSA_PER_STEP_FIELDS = frozenset({"aux_schedule_meta"})
_GLM5_DSA_REBUILT_FIELDS = frozenset({
    "indexer_k_x_fp8",
    "indexer_k_x_scale",
    "indexer_k_tma_desc",
    "q_x_fp8",
    "q_x_scale",
    "q_tma_desc",
})
_GLM5_DSA_VIEW_FIELDS = frozenset({
    "valid_mask",
    "aux_valid_mask",
    "row_indices",
    "valid_rows_bf16",
    "valid_rows_ones",
    "valid_rows_zeros",
    "safe_slot_zeros",
    "skip_slot_neg_ones",
    "safe_seqlen_zeros",
    "kv_primary_slot_indices",
    "kv_aux_slot_indices",
    "safe_primary_slot_indices",
    "safe_aux_slot_indices",
    "safe_cache_seqlens",
    "token_indices",
    "qkv_a",
    "q_a",
    "q_a_normed",
    "q_flat",
    "q_rope_4d",
    "new_compressed_kv",
    "indexer_k_raw",
    "q_flat_indexer",
    "q_index",
    "head_gates",
    "positions_expanded",
    "agg_scores",
    "q_index_fp8",
    "aux_block_table",
    "aux_context_lens",
    "aux_deep_gemm_context_lens",
    "top_k_indices",
    "selected_token_ids",
    "selected_lengths",
    "absorbed_q",
    "attn_heads",
})
# Leading-dim views like the set above, but present only in one version's
# buffer set (``None`` in the other), so a smaller bucket views the base's
# tensor when there is one and keeps ``None`` otherwise.
_GLM5_DSA_OPTIONAL_VIEW_FIELDS = frozenset({"q_flat_merged"})

# Fail loudly at import time if the dataclass gains a field this split does
# not name: an unclassified field would silently become a stale full-size
# allocation or, worse, a wrongly-shaped view.
_split_delta = (
    set(f.name for f in fields(_Glm5FullDsaSegmentBuffers))
    ^ (
        _GLM5_DSA_VIEW_FIELDS
        | _GLM5_DSA_REBUILT_FIELDS
        | _GLM5_DSA_PER_STEP_FIELDS
        | _GLM5_DSA_OPTIONAL_VIEW_FIELDS
    )
)
if _split_delta:
    raise AssertionError(
        f"_Glm5FullDsaSegmentBuffers fields not covered by (or extraneous in) "
        f"the view/rebuild split: {sorted(_split_delta)}"
    )


# One indexer-K side stream per CUDA device for the life of the process. The
# graph pool is torn down and rebuilt around a mid-run prefill wave, and the
# segments with it; a stream minted per segment would leak one handle per
# rebuild. One stream is enough: the full-indexer layers run strictly in order
# and each joins its K path before the next layer forks.
_INDEXER_K_STREAMS: Dict[int, torch.cuda.Stream] = {}


def indexer_wk_proj_deepgemm_out(*args, **kwargs):
    from batchgen_kernels.attention.dsa.indexer_wk_proj_deepgemm import (
        indexer_wk_proj_deepgemm_out as project,
    )
    return project(*args, **kwargs)


def _glm5_indexer_k_stream(device: torch.device) -> torch.cuda.Stream:
    if device.type != "cuda":
        raise RuntimeError(
            "GLM-5 DSA indexer K-path overlap requires a CUDA device, got "
            f"{device!r}")
    index = torch.cuda.current_device() if device.index is None else int(device.index)
    stream = _INDEXER_K_STREAMS.get(index)
    if stream is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "GLM-5 DSA indexer K-path side stream must exist before CUDA "
                "graph capture; it is being created inside a capture, which "
                "means a segment was constructed under torch.cuda.graph")
        stream = torch.cuda.Stream(device=index)
        _INDEXER_K_STREAMS[index] = stream
    return stream


class _IndexerKPathOverlap:
    """One full-indexer layer's fork/join pair for the indexer K path.

    The same capture-safe pattern as the MoE shared-expert fork
    (``moe_cuda_graph_segments._SharedExpertOverlap``): the stream and the
    per-layer event are created at segment construction, before warmup and
    capture; only the two dependency edges are issued per forward, so inside a
    capture they become graph edges and the replay reproduces the topology.
    One event per layer, so within one capture each event carries exactly one
    record/wait pair.

    Deliberately not capture-gated: the warmup forwards the graph manager runs
    before each capture execute the same fork, which is what JIT-compiles and
    first-touches every K-path kernel on the side stream before capture.
    """

    def __init__(self, device: torch.device, layer_idx: int) -> None:
        self.stream = _glm5_indexer_k_stream(device)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"Layer {layer_idx}: GLM-5 DSA indexer K-path overlap event "
                "must be created before CUDA graph capture")
        self.event = torch.cuda.Event()
        self.layer_idx = int(layer_idx)

    @contextlib.contextmanager
    def fork(self):
        main = torch.cuda.current_stream()
        # One ``wait_stream`` orders the side stream after everything already
        # issued on the main stream, which covers both directions it needs:
        #   RAW: this layer's ``hidden_states`` (the input norm), the hoisted
        #        ``token_indices`` cast, the step-level row-validity
        #        prologue (``kv_aux_slot_indices``) and -- on the DeepGEMM wk
        #        version only -- the hoisted blocked-FP8 ``hidden_fp8`` /
        #        ``hidden_scale`` quantize were all produced there;
        #   WAR: the PREVIOUS full-indexer layer's scorer read the shared
        #        ``buffers.head_gates`` there, so this layer's K path cannot
        #        overwrite it early. The shared wk scratch
        #        (``indexer_k_x_fp8`` / ``indexer_k_x_scale`` /
        #        ``indexer_k_raw``) is only ever touched by K paths, i.e. by
        #        this stream, in layer order.
        self.stream.wait_stream(main)
        with torch.cuda.stream(self.stream):
            yield
        self.event.record(self.stream)

    def join(self) -> None:
        torch.cuda.current_stream().wait_event(self.event)


class _InlineIndexerKPath:
    """No-stream stand-in: the K path runs in place, on the one stream.

    Reachable only where there is no CUDA stream to fork onto (a segment built
    on CPU tensors in the contract tests). Same kernels, same buffers, same
    order of writes as the side-stream path; only the topology is absent.
    """

    @contextlib.contextmanager
    def fork(self):
        yield

    def join(self) -> None:
        return


def _warm_paged_mqa_scorer(
    *,
    page_split: bool,
    aux_blocked_k: torch.Tensor,
    bucket_size: int,
    num_index_heads: int,
    index_head_dim: int,
    max_aux_pages_per_seq: int,
    max_seqlen: int,
    aux_page_size: int,
) -> None:
    """JIT-compile the DeepGEMM scorer for this bucket before capture.

    ``get_paged_mqa_logits_metadata`` is templated on ``align(batch, 32)``, so
    every captured bucket is a distinct instantiation and must be warmed
    separately; the logits kernel itself compiles once. Static buffers are
    built before capture on the production path, which makes this the natural
    warm point (first-batch rule).
    """

    if not page_split or not torch.cuda.is_available() or is_sm120(aux_blocked_k.device):
        return
    if torch.cuda.is_current_stream_capturing():
        # Reached only if a capture entered `forward` without pre-built
        # statics. Compiling would then happen inside the capture; warn rather
        # than warm, so the cause is visible in the log instead of showing up
        # as capture-time latency.
        logging.warning(
            "GLM-5.2 DSA scorer: static buffers for bucket %d were created "
            "DURING capture, so the DeepGEMM paged-MQA JIT could not be warmed "
            "first; build statics before capture",
            bucket_size,
        )
        return
    warm_paged_mqa_logits(
        aux_blocked_k=aux_blocked_k,
        batch=bucket_size,
        num_heads=num_index_heads,
        index_head_dim=index_head_dim,
        max_pages_per_seq=max_aux_pages_per_seq,
        max_seqlen=max_seqlen,
        page_size=aux_page_size,
    )


def _make_scorer_buffers(
    *,
    page_split: bool,
    bucket_size: int,
    max_seqlen: int,
    num_index_heads: int,
    index_head_dim: int,
    max_aux_pages_per_seq: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(agg_scores, q_index_fp8, aux_block_table, aux_context_lens)``.

    The two scorers need disjoint statics, and only one of them can ever run
    for a given aux cache, so the other group is a zero-byte placeholder rather
    than a real allocation. The placeholder still carries ``bucket_size`` as
    its leading dim (with a zero-extent trailing dim): every field here is a
    ``_GLM5_DSA_VIEW_FIELDS`` member, which smaller buckets slice as
    ``base[:bucket]``, so a placeholder must obey the same "leading dim is the
    bucket" invariant as the live group -- a 1-element placeholder sliced to
    ``[:2]`` silently stays 1 row and becomes a wrongly-shaped view. That matters
    for footprint too: ``agg_scores`` is a dense
    ``[bucket, max_seqlen]`` fp32 aggregate, which at production bucket and
    context is tens of MB charged against the same memory the KV pages come
    from, and the DeepGEMM scorer never writes it (it hands the top-k the
    logits DeepGEMM allocated).

    * ``q_index_fp8``: ``[bucket, next_n=1, heads, head_dim]`` e4m3, the only
      ``q`` layout ``fp8_paged_mqa_logits`` accepts.
    * ``aux_block_table``: the aux page table's rows gathered into BATCH order.
      DeepGEMM indexes the block table by batch row and has no slot
      indirection, which BatchGen's slot-major table needs resolving first.
    * ``aux_context_lens``: the TRUE 2-D ``[bucket, next_n]`` per-row lengths,
      the top-k's bound. DeepGEMM is handed a guarded copy derived in the
      same preparation launch (``guard_deep_gemm_context_lens``).
    """

    if not page_split:
        return (
            torch.empty(bucket_size, max_seqlen, dtype=torch.float32, device=device),
            torch.empty(bucket_size, 0, 0, 0, dtype=torch.float8_e4m3fn, device=device),
            torch.empty(bucket_size, 0, dtype=torch.int32, device=device),
            torch.empty(bucket_size, 0, dtype=torch.int32, device=device),
        )
    return (
        torch.empty(bucket_size, 0, dtype=torch.float32, device=device),
        torch.empty(
            bucket_size,
            PAGED_MQA_NEXT_N,
            num_index_heads,
            index_head_dim,
            dtype=torch.float8_e4m3fn,
            device=device,
        ),
        torch.empty(
            bucket_size, max_aux_pages_per_seq, dtype=torch.int32, device=device
        ),
        torch.empty(bucket_size, PAGED_MQA_NEXT_N, dtype=torch.int32, device=device),
    )


def _merged_wq_b_scratch_placeholders(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(q_x_fp8, q_x_scale, q_tma_desc)`` for a merged-[q_b | wq_b] buffer set.

    The separate version's private wq_b activation scratch (per-row quantize
    output plus its TMA descriptor) has no reader once wq_b runs inside the
    merged DeepGEMM, so these are 1-element placeholders -- the reuse
    segment's convention -- not static buffers nothing writes. They are
    ``_GLM5_DSA_REBUILT_FIELDS`` members, which are never row-sliced.
    """

    return (
        torch.ones(1, dtype=torch.bfloat16, device=device),
        torch.ones(1, dtype=torch.bfloat16, device=device),
        torch.ones(1, dtype=torch.int32, device=device),
    )


def _check_fused_hidden_fp8(
    segment,
    hidden_fp8: torch.Tensor,
    hidden_scale: torch.Tensor,
    batch_size: int,
    hidden_size: int,
    num_valid_tokens: Optional[torch.Tensor],
) -> None:
    """Pin the FP8 pair the layer's fused input_layernorm handed down.

    Host-side only (warmup/capture, never a replay). The qkv_a GEMM and the
    indexer's dense wk GEMM consume these as the activation operand, so the
    shape, dtype and -- for the TMA-aligned scale -- the exact MN-major stride
    are part of the contract. A mismatch here would otherwise surface as a
    DeepGEMM shape error deep inside a capture, or worse, as a silently
    reinterpreted scale layout.
    """

    want_scale_blocks = hidden_size // 128
    if hidden_fp8.dtype != torch.float8_e4m3fn:
        raise TypeError(
            f"Layer {segment.layer_idx}: the fused input_layernorm must hand "
            f"down float8_e4m3fn activations, got {hidden_fp8.dtype}"
        )
    if tuple(hidden_fp8.shape) != (batch_size, hidden_size):
        raise ValueError(
            f"Layer {segment.layer_idx}: fused hidden_fp8 must be "
            f"({batch_size}, {hidden_size}), got {tuple(hidden_fp8.shape)}"
        )
    if hidden_scale.dtype != torch.float32:
        raise TypeError(
            f"Layer {segment.layer_idx}: fused hidden_scale must be fp32, got "
            f"{hidden_scale.dtype}"
        )
    if tuple(hidden_scale.shape) != (batch_size, want_scale_blocks):
        raise ValueError(
            f"Layer {segment.layer_idx}: fused hidden_scale must be "
            f"({batch_size}, {want_scale_blocks}), got "
            f"{tuple(hidden_scale.shape)}"
        )
    # The standalone quantize this replaces was called with
    # ``scale_tma_aligned=num_valid_tokens is not None``, so the fused producer
    # owes the same layout: MN-major, row stride 1, block stride align4(M).
    if num_valid_tokens is not None:
        aligned_m = ((batch_size + 3) // 4) * 4
        if hidden_scale.stride() != (1, aligned_m):
            raise ValueError(
                f"Layer {segment.layer_idx}: fused hidden_scale must carry the "
                f"TMA-aligned MN-major layout (stride (1, {aligned_m})), got "
                f"{hidden_scale.stride()}"
            )


def _check_q_b_wq_b_layout(segment, buffers) -> None:
    """Fail loud if a buffer set was built for the other q_b/wq_b version.

    Every indexer layer of one capture shares ONE buffer set per bucket, so a
    segment whose version disagrees with the set's layout (``q_flat_merged``
    present iff merged) would GEMM into a buffer of the wrong width -- or, for
    the plain q_b GEMM, into a strided column slice the masked DeepGEMM
    rejects.
    """

    has_merged = buffers.q_flat_merged is not None
    if has_merged != bool(segment._q_b_wq_b_merged):
        raise RuntimeError(
            f"Layer {segment.layer_idx}: this segment runs the "
            f"{'merged' if segment._q_b_wq_b_merged else 'separate'} "
            "[q_b | wq_b] version, but its shared buffer set was built for the "
            f"{'merged' if has_merged else 'separate'} one; every indexer layer "
            "sharing a buffer set must agree on GLM5_QB_WQB_MERGE and all_short"
        )


class Glm5DsaAttnSegment:
    """Graph-capturable GLM-5 DSA attention subsegment.

    The segment uses the unified selected-KV API: every row writes a fixed
    ``index_topk`` selected-token buffer, while ``selected_lengths`` carries the
    runtime valid length into FlashMLA. This keeps short, boundary, mixed, and
    long decode rows on the same graph-safe path.
    """

    def __init__(
        self,
        *,
        primary_blocked_k: torch.Tensor,
        aux_blocked_k: torch.Tensor,
        primary_page_table: torch.Tensor,
        aux_page_table: torch.Tensor,
        wq_b_weights: FP8WqbWeightsCUDA,
        absorb_weights: BF16AbsorbWeights | FP8AbsorbWeights,
        cuda_module,
        cos_table: torch.Tensor,
        sin_table: torch.Tensor,
        max_seqlen: int,
        index_topk: int = 2048,
        page_size: int = 64,
        aux_page_size: int | None = None,
        num_index_heads: int = 32,
        num_attn_heads: int = 64,
        q_lora_rank: int = 2048,
        index_head_dim: int = 128,
        q_nope_head_dim: int = 192,
        kv_lora_rank: int = 512,
        attn_out_dim: int = 256,
        softmax_scale: float | None = None,
        shared_buffers: Optional[Dict[int, _Glm5DsaSegmentBuffers]] = None,
    ) -> None:
        if is_sm120(primary_blocked_k.device):
            raise ValueError("SM120 requires the full DSA graph, not the legacy FlashMLA segment")
        if primary_blocked_k.ndim != 4:
            raise ValueError(
                "primary_blocked_k must have shape [num_pages, page_size, "
                f"num_kv_heads, kv_dim], got {tuple(primary_blocked_k.shape)}"
            )
        if primary_blocked_k.shape[1] != page_size:
            raise ValueError(
                f"primary_blocked_k page size {primary_blocked_k.shape[1]} != {page_size}"
            )
        if primary_blocked_k.shape[2] != 1:
            raise ValueError("GLM-5 DSA BF16 path expects one MLA KV head")
        if aux_blocked_k.ndim != 4:
            raise ValueError(
                "aux_blocked_k must have shape [num_pages, page_size, 1, index_head_dim], "
                f"got {tuple(aux_blocked_k.shape)}"
            )
        if aux_blocked_k.shape[2] != 1:
            raise ValueError("GLM-5 DSA aux cache expects one indexer KV head")
        if primary_page_table.ndim != 2 or aux_page_table.ndim != 2:
            raise ValueError(
                "GLM-5 DSA graph requires 2-D primary/aux page tables, "
                f"got {tuple(primary_page_table.shape)} and {tuple(aux_page_table.shape)}"
            )
        if primary_page_table.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"primary_page_table must be int32/int64, got {primary_page_table.dtype}")
        if aux_page_table.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"aux_page_table must be int32/int64, got {aux_page_table.dtype}")
        if primary_page_table.device != primary_blocked_k.device:
            raise ValueError("primary_page_table and primary_blocked_k must share device")
        if aux_page_table.device != aux_blocked_k.device:
            raise ValueError("aux_page_table and aux_blocked_k must share device")

        self.primary_blocked_k = primary_blocked_k
        self.aux_blocked_k = aux_blocked_k
        self.primary_page_table = primary_page_table
        self.aux_page_table = aux_page_table
        self.wq_b_weights = wq_b_weights
        self.absorb_weights = absorb_weights
        self.cuda_module = cuda_module
        self.cos_table = cos_table
        self.sin_table = sin_table
        self.max_seqlen = max_seqlen
        self.index_topk = index_topk
        self.page_size = page_size
        self.aux_page_size = page_size if aux_page_size is None else aux_page_size
        self.num_index_heads = num_index_heads
        self.num_attn_heads = num_attn_heads
        self.q_lora_rank = q_lora_rank
        self.index_head_dim = index_head_dim
        self.q_nope_head_dim = q_nope_head_dim
        self.kv_lora_rank = kv_lora_rank
        self.attn_out_dim = attn_out_dim
        self.kv_dim = primary_blocked_k.shape[3]
        self.softmax_scale = softmax_scale if softmax_scale is not None else self.kv_dim**-0.5
        self.max_pages_per_seq = primary_page_table.shape[1]
        self.max_aux_pages_per_seq = aux_page_table.shape[1]
        self._uses_shared_buffers = shared_buffers is not None
        self._buffers = shared_buffers if shared_buffers is not None else {}
        self._attn_head_outputs: Dict[int, torch.Tensor] = {}
        self._flashmla_metadata_specs: Dict[
            int,
            tuple[tuple[int, ...], torch.dtype, tuple[int, ...], torch.dtype],
        ] = {}

        if self.kv_dim != self.kv_lora_rank + 64:
            raise ValueError(
                f"GLM-5 DSA selected KV dim must be kv_lora_rank + 64, got {self.kv_dim}"
            )
        if aux_blocked_k.shape[1] != self.aux_page_size:
            raise ValueError(
                f"aux_blocked_k page size {aux_blocked_k.shape[1]} != {self.aux_page_size}"
            )
        # See the full segment: both aux formats are accepted here, and a
        # mis-sized cache is named by the shared discriminator.
        self.aux_is_page_split = aux_cache_is_page_split(
            aux_blocked_k, self.index_head_dim
        )
        # One predicate for the whole segment: the Hadamard rotation must come
        # off BOTH the Q index vector and every producer of the index-K cache
        # together, or the indexer logit is not preserved.
        self.aux_applies_hadamard = aux_cache_applies_hadamard(
            aux_blocked_k, self.index_head_dim
        )
        if cos_table.dtype != torch.float32 or sin_table.dtype != torch.float32:
            raise TypeError("cos_table and sin_table must be float32 for graph capture")
        if not cos_table.is_contiguous() or not sin_table.is_contiguous():
            raise ValueError("cos_table and sin_table must be contiguous")

    def _padding_selected_length(self) -> int:
        return min(int(self.max_seqlen), int(self.index_topk))

    def _flashmla_tensor_metadata_specs(
        self,
        bucket_size: int,
    ) -> tuple[tuple[int, ...], torch.dtype, tuple[int, ...], torch.dtype]:
        cached = self._flashmla_metadata_specs.get(bucket_size)
        if cached is not None:
            return cached
        lengths = torch.full(
            (bucket_size,),
            self._padding_selected_length(),
            dtype=torch.int32,
            device=self.primary_blocked_k.device,
        )
        tile_scheduler_metadata, num_splits = prepare_sparse_flash_mla_decode_tensor_metadata(
            lengths,
            self.num_attn_heads,
        )
        spec = (
            tuple(tile_scheduler_metadata.shape),
            tile_scheduler_metadata.dtype,
            tuple(num_splits.shape),
            num_splits.dtype,
        )
        self._flashmla_metadata_specs[bucket_size] = spec
        return spec

    def get_static_input_specs(self, bucket_size: int) -> Dict[str, TensorSpec]:
        tile_shape, tile_dtype, num_splits_shape, num_splits_dtype = (
            self._flashmla_tensor_metadata_specs(bucket_size)
        )
        return {
            "q_a": TensorSpec(("batch_size", self.q_lora_rank), torch.bfloat16),
            "q_nope": TensorSpec(
                ("batch_size", self.num_attn_heads, self.q_nope_head_dim),
                torch.bfloat16,
            ),
            "q_rope": TensorSpec(("batch_size", self.num_attn_heads, 64), torch.bfloat16),
            "head_gates": TensorSpec(("batch_size", self.num_index_heads), torch.float32),
            "cache_seqlens": TensorSpec(
                ("batch_size",), torch.int32, fill_value=float(self.max_seqlen)
            ),
            "positions_expanded": TensorSpec(
                ("batch_size", self.num_index_heads),
                torch.int64,
                fill_value=float(self.max_seqlen - 1),
            ),
            "primary_slot_indices": TensorSpec(("batch_size",), torch.int32, fill_value=0),
            "aux_slot_indices": TensorSpec(("batch_size",), torch.int32, fill_value=0),
            "num_valid_tokens": TensorSpec((1,), torch.int32, fill_value=float(bucket_size)),
            "flashmla_tile_scheduler_metadata": TensorSpec(tile_shape, tile_dtype),
            "flashmla_num_splits": TensorSpec(num_splits_shape, num_splits_dtype),
        }

    def get_static_output_specs(self, bucket_size: int) -> Dict[str, TensorSpec]:
        return {
            "attn_heads": TensorSpec(
                ("batch_size", 1, self.num_attn_heads, self.attn_out_dim),
                torch.bfloat16,
            ),
            "top_k_indices": TensorSpec(("batch_size", self.index_topk), torch.int32),
            "selected_lengths": TensorSpec(("batch_size",), torch.int32),
            "selected_mla_kv": TensorSpec(
                ("batch_size", self.index_topk, 1, self.kv_dim), torch.bfloat16
            ),
            "absorbed_q": TensorSpec(
                ("batch_size", self.num_attn_heads, self.kv_lora_rank),
                torch.bfloat16,
            ),
            "query_states": TensorSpec(
                ("batch_size", 1, self.num_attn_heads, self.kv_dim),
                torch.bfloat16,
            ),
            "raw_attn_out": TensorSpec(
                ("batch_size", 1, self.num_attn_heads, self.kv_lora_rank),
                torch.bfloat16,
            ),
        }

    def setup_static_buffers(self, bucket_size: int) -> None:
        # Warm first and for EVERY bucket, including the ones that end up as
        # views of a larger base: the DeepGEMM metadata kernel is templated on
        # align(bucket, 32), so each bucket is its own JIT instantiation and a
        # view-built bucket would otherwise compile during capture.
        self._warm_scorer_jit(bucket_size)
        if bucket_size in self._buffers:
            self._setup_static_output_buffers(bucket_size)
            return
        device = self.primary_blocked_k.device
        q_x_fp8, q_x_scale, q_tma_desc = make_fp8_activation_scratch(
            bucket_size,
            self.q_lora_rank,
            self.cuda_module,
            device=device,
        )
        q_flat = torch.empty(
            bucket_size,
            self.num_index_heads * self.index_head_dim,
            dtype=torch.bfloat16,
            device=device,
        )
        q_index = torch.empty(
            bucket_size,
            self.num_index_heads,
            self.index_head_dim,
            dtype=torch.bfloat16,
            device=device,
        )
        agg_scores, q_index_fp8, aux_block_table, aux_context_lens = (
            _make_scorer_buffers(
                page_split=self.aux_is_page_split,
                bucket_size=bucket_size,
                max_seqlen=self.max_seqlen,
                num_index_heads=self.num_index_heads,
                index_head_dim=self.index_head_dim,
                max_aux_pages_per_seq=self.max_aux_pages_per_seq,
                device=device,
            )
        )
        top_k_indices = torch.empty(
            bucket_size,
            self.index_topk,
            dtype=torch.int32,
            device=device,
        )
        selected_mla_kv = torch.empty(
            bucket_size,
            self.index_topk,
            1,
            self.kv_dim,
            dtype=torch.bfloat16,
            device=device,
        )
        selected_lengths = torch.empty(bucket_size, dtype=torch.int32, device=device)
        selected_lengths.fill_(self.index_topk)
        row_modes = torch.empty(bucket_size, dtype=torch.int32, device=device)
        absorbed_q = torch.empty(
            bucket_size,
            self.num_attn_heads,
            self.kv_lora_rank,
            dtype=torch.bfloat16,
            device=device,
        )
        query_states = torch.empty(
            bucket_size,
            1,
            self.num_attn_heads,
            self.kv_dim,
            dtype=torch.bfloat16,
            device=device,
        )
        attn_heads = torch.empty(
            bucket_size,
            1,
            self.num_attn_heads,
            self.attn_out_dim,
            dtype=torch.bfloat16,
            device=device,
        )
        prepared_flashmla = prepare_sparse_flash_mla_decode_inputs(
            query_states,
            selected_mla_kv,
            selected_lengths,
            self.num_attn_heads,
            self.softmax_scale,
            head_dim_v=self.kv_lora_rank,
            page_size=self.page_size,
        )
        self._buffers[bucket_size] = _Glm5DsaSegmentBuffers(
            q_x_fp8=q_x_fp8,
            q_x_scale=q_x_scale,
            q_tma_desc=q_tma_desc,
            q_flat=q_flat,
            q_index=q_index,
            agg_scores=agg_scores,
            q_index_fp8=q_index_fp8,
            aux_block_table=aux_block_table,
            aux_context_lens=aux_context_lens,
            top_k_indices=top_k_indices,
            selected_mla_kv=selected_mla_kv,
            selected_lengths=selected_lengths,
            row_modes=row_modes,
            absorbed_q=absorbed_q,
            query_states=query_states,
            attn_heads=attn_heads,
            prepared_flashmla=prepared_flashmla,
        )
        self._setup_static_output_buffers(bucket_size)

    def _warm_scorer_jit(self, bucket_size: int) -> None:
        _warm_paged_mqa_scorer(
            page_split=self.aux_is_page_split,
            aux_blocked_k=self.aux_blocked_k,
            bucket_size=bucket_size,
            num_index_heads=self.num_index_heads,
            index_head_dim=self.index_head_dim,
            max_aux_pages_per_seq=self.max_aux_pages_per_seq,
            max_seqlen=self.max_seqlen,
            aux_page_size=self.aux_page_size,
        )

    def _score_and_topk(
        self,
        buffers: _Glm5DsaSegmentBuffers,
        *,
        aux_slot_indices: torch.Tensor,
        head_gates: torch.Tensor,
        cache_seqlens: torch.Tensor,
        num_valid_tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Score the aux cache and select top-k, dispatching on CACHE FORMAT.

        Page-split FP8 (GLM-5.2, 5.3) goes to ``deep_gemm.fp8_paged_mqa_logits``,
        which computes the ReLU-gated GLM-5 aggregation directly from the paged
        cache. A bf16 AoS cache (GLM-5, 5.1) keeps the retired no-ReLU Triton
        scorer. There is no fallback between them: the FP8 cache is
        unreadable by the Triton kernel and the bf16 cache is unreadable by
        DeepGEMM, so a mis-detected format fails loud inside the callee.
        """

        if self.aux_is_page_split:
            return paged_mqa_score_and_topk_out(
                q=buffers.q_index,
                aux_blocked_k=self.aux_blocked_k,
                aux_page_table=self.aux_page_table,
                aux_slot_indices=aux_slot_indices,
                head_gates=head_gates,
                cache_seqlens=cache_seqlens,
                q_fp8=buffers.q_index_fp8,
                block_table=buffers.aux_block_table,
                context_lens=buffers.aux_context_lens,
                top_k_indices=buffers.top_k_indices,
                topk=self.index_topk,
                max_seqlen=self.max_seqlen,
                index_head_dim=self.index_head_dim,
                page_size=self.aux_page_size,
                num_valid_tokens=num_valid_tokens,
                q_prequantized=True,
            )
        return fused_paged_score_and_topk_with_slots_out(
            buffers.q_index,
            self.aux_blocked_k,
            self.aux_page_table,
            aux_slot_indices,
            head_gates,
            cache_seqlens,
            buffers.agg_scores,
            buffers.top_k_indices,
            topk=self.index_topk,
            page_size=self.aux_page_size,
            max_seqlen=self.max_seqlen,
            num_valid_tokens=num_valid_tokens,
        )

    def initialize_static_inputs(
        self,
        static_inputs: Dict[str, torch.Tensor],
        bucket_size: int,
    ) -> None:
        selected_lengths = torch.full(
            (bucket_size,),
            self._padding_selected_length(),
            dtype=torch.int32,
            device=self.primary_blocked_k.device,
        )
        tile_scheduler_metadata, num_splits = prepare_sparse_flash_mla_decode_tensor_metadata(
            selected_lengths,
            self.num_attn_heads,
        )
        static_inputs["flashmla_tile_scheduler_metadata"].copy_(
            tile_scheduler_metadata,
            non_blocking=True,
        )
        static_inputs["flashmla_num_splits"].copy_(num_splits, non_blocking=True)

    def _setup_static_output_buffers(self, bucket_size: int) -> None:
        if not self._uses_shared_buffers or bucket_size in self._attn_head_outputs:
            return
        self._attn_head_outputs[bucket_size] = torch.empty(
            bucket_size,
            1,
            self.num_attn_heads,
            self.attn_out_dim,
            dtype=torch.bfloat16,
            device=self.primary_blocked_k.device,
        )

    def release_static_buffers(self, bucket_size: int) -> None:
        self._buffers.pop(bucket_size, None)
        self._attn_head_outputs.pop(bucket_size, None)

    def forward(
        self,
        *,
        q_a: torch.Tensor,
        q_nope: torch.Tensor,
        q_rope: torch.Tensor,
        head_gates: torch.Tensor,
        cache_seqlens: torch.Tensor,
        positions_expanded: torch.Tensor,
        primary_slot_indices: torch.Tensor,
        aux_slot_indices: torch.Tensor,
        num_valid_tokens: torch.Tensor,
        flashmla_tile_scheduler_metadata: torch.Tensor,
        flashmla_num_splits: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        batch_size = q_a.shape[0]
        buffers = self._buffers.get(batch_size)
        if buffers is None:
            self.setup_static_buffers(batch_size)
            buffers = self._buffers[batch_size]

        cuda_wq_b_proj_out(
            q_a,
            self.wq_b_weights,
            self.cuda_module,
            buffers.q_x_fp8,
            buffers.q_x_scale,
            buffers.q_tma_desc,
            buffers.q_flat,
        )
        rope_hadamard_q_out(
            buffers.q_flat.view(batch_size, self.num_index_heads, self.index_head_dim),
            self.cos_table,
            self.sin_table,
            positions_expanded.view(-1),
            buffers.q_index,
            out_fp8=buffers.q_index_fp8 if self.aux_is_page_split else None,
            apply_hadamard=self.aux_applies_hadamard,
        )
        self._score_and_topk(
            buffers,
            aux_slot_indices=aux_slot_indices,
            head_gates=head_gates,
            cache_seqlens=cache_seqlens,
            num_valid_tokens=num_valid_tokens,
        )
        select_mla_kv_for_flashmla_bf16_out(
            self.primary_blocked_k,
            self.primary_page_table,
            cache_seqlens,
            buffers.top_k_indices,
            self.page_size,
            buffers.selected_mla_kv,
            buffers.selected_lengths,
            None,
            buffers.row_modes,
            index_topk=self.index_topk,
            return_indices=False,
            primary_slot_indices=primary_slot_indices,
        )
        absorb_q_out(q_nope, self.absorb_weights, buffers.absorbed_q)
        pack_flashmla_query_out(buffers.absorbed_q, q_rope, buffers.query_states)
        attn_out = run_prepared_sparse_flash_mla_decode(
            buffers.prepared_flashmla,
            tile_scheduler_metadata=flashmla_tile_scheduler_metadata,
            num_splits=flashmla_num_splits,
        )
        attn_heads = self._attn_head_outputs.get(batch_size, buffers.attn_heads)
        absorb_out_out(attn_out, self.absorb_weights, attn_heads)

        return {
            "attn_heads": attn_heads,
            "top_k_indices": buffers.top_k_indices,
            "selected_lengths": buffers.selected_lengths,
            "selected_mla_kv": buffers.selected_mla_kv,
            "absorbed_q": buffers.absorbed_q,
            "query_states": buffers.query_states,
            "raw_attn_out": attn_out,
        }


class Glm5FullDsaAttnSegment:
    """Graph-capturable GLM-5 DSA attention from hidden states through o_proj."""

    # Which row-validity mask this segment's shared buffer set carries. An
    # indexer layer writes and scores the AUX cache, so its mask also requires
    # a valid aux slot; a skip layer never touches aux and deliberately does
    # not (reuse_topk_segment.py). The two masks are therefore NOT
    # interchangeable, and the step-level prologue is computed once per
    # variant, not once per model.
    ROW_VALIDITY_VARIANT = "full"

    # This segment RUNS the indexer, so it overwrites the shared
    # ``top_k_indices`` buffer every skip layer after it reads. A driver that
    # hoists the selected-page-table transform out of a run of skip layers
    # uses this to find the run boundaries: the transform's inputs change
    # exactly where a selecting layer sits.
    SELECTS_TOP_K = True

    # This segment produces the aux (indexer K) host-append sources, so a
    # composing segment may hand it aux staging slices to write into. A skip
    # layer never touches the aux cache and takes only the primary slice.
    WRITES_AUX_HOST_KV = True

    # Decode criticality probe (criticality_probe.py), installed through the
    # layer segment before capture. None, the default, launches nothing. A
    # class attribute so the reuse-topk subclass, which skips this __init__,
    # starts uninstalled too.
    criticality_probe = None

    def __init__(
        self,
        *,
        wrapper,
        primary_blocked_k: torch.Tensor,
        aux_blocked_k: torch.Tensor,
        primary_page_table: torch.Tensor,
        aux_page_table: torch.Tensor,
        wq_b_weights: FP8WqbWeightsCUDA,
        absorb_weights: BF16AbsorbWeights | FP8AbsorbWeights,
        cuda_module,
        cos_table: torch.Tensor,
        sin_table: torch.Tensor,
        max_seqlen: int,
        index_topk: int = 2048,
        page_size: int = 64,
        aux_page_size: int | None = None,
        all_short: bool = False,
        shared_buffers: Optional[Dict[int, _Glm5FullDsaSegmentBuffers]] = None,
    ) -> None:
        self.wrapper = wrapper
        self.attn = wrapper.module
        self.layer_idx = int(wrapper.layer_idx)
        self.primary_blocked_k = primary_blocked_k
        self.aux_blocked_k = aux_blocked_k
        self.primary_page_table = primary_page_table
        self.aux_page_table = aux_page_table
        self.wq_b_weights = wq_b_weights
        self.absorb_weights = absorb_weights
        self.cuda_module = cuda_module
        self.cos_table = cos_table.contiguous()
        self.sin_table = sin_table.contiguous()
        self.max_seqlen = int(max_seqlen)
        self.index_topk = int(index_topk)
        self.page_size = int(page_size)
        self.aux_page_size = int(aux_page_size if aux_page_size is not None else page_size)
        # Graph-lifetime specialization: True only when every admissible row's
        # page-aligned KV budget is <= index_topk for the whole lifetime of
        # this capture, so no row can ever need top-k selection. Decided by
        # the caller (worker) per bucket; default False keeps the general
        # transform + page-size-1 FA3 path, which covers every row.
        self.all_short = bool(all_short)
        self._uses_shared_buffers = shared_buffers is not None
        self._buffers = shared_buffers if shared_buffers is not None else {}
        self._outputs: Dict[int, _Glm5FullDsaSegmentOutputs] = {}
        # Whole-model host-KV staging slices for THIS layer, installed by the
        # composing segment before capture (``set_host_kv_staging``). When set,
        # the producing kernels write their host-append sources straight into
        # those slices instead of this segment's private buffers, so the
        # whole-model driver needs no per-layer staging copy at all. None =
        # private buffers (the staging switch is off, or no composing segment).
        self._host_kv_staging: Optional[Dict[str, Optional[torch.Tensor]]] = None

        if self.primary_blocked_k.ndim != 4 or self.primary_blocked_k.shape[2] != 1:
            raise ValueError(
                "primary_blocked_k must have shape [num_pages, page_size, 1, kv_dim], "
                f"got {tuple(primary_blocked_k.shape)}"
            )
        if self.aux_blocked_k.ndim != 4 or self.aux_blocked_k.shape[2] != 1:
            raise ValueError(
                "aux_blocked_k must have shape [num_pages, page_size, 1, index_dim], "
                f"got {tuple(aux_blocked_k.shape)}"
            )
        if self.primary_page_table.ndim != 2 or self.aux_page_table.ndim != 2:
            raise ValueError("primary and aux page tables must be rank-2 tensors")
        if self.primary_blocked_k.shape[1] != self.page_size:
            raise ValueError("primary_blocked_k page size does not match page_size")
        if self.aux_blocked_k.shape[1] != self.aux_page_size:
            raise ValueError("aux_blocked_k page size does not match aux_page_size")
        if self.primary_blocked_k.shape[3] != self.attn.kv_lora_rank + self.attn.qk_rope_head_dim:
            raise ValueError("primary_blocked_k last dimension does not match GLM-5 compressed KV")
        if getattr(self.attn, "indexer", None) is None:
            raise RuntimeError(
                f"Layer {self.layer_idx}: Glm5FullDsaAttnSegment is the "
                "indexer-layer segment and needs attn.indexer; a layer without "
                "one (GLM-5.2 skip_topk) takes Glm5ReuseTopkAttnSegment"
            )
        # Accepts both aux formats and names a mis-sized cache: bf16 AoS keeps
        # `index_head_dim` elements per token, page-split FP8 keeps
        # `index_head_dim + 4` BYTES (the fp32 per-token scale included).
        self.aux_is_page_split = aux_cache_is_page_split(
            self.aux_blocked_k, self.attn.indexer.index_head_dim
        )
        # One predicate for the whole segment: the Hadamard rotation must come
        # off BOTH the Q index vector and every producer of the index-K cache
        # together, or the indexer logit is not preserved.
        self.aux_applies_hadamard = aux_cache_applies_hadamard(
            self.aux_blocked_k, self.attn.indexer.index_head_dim
        )
        # Shape/dtype of the aux tensor this segment hands to the host append;
        # the composing layer segment declares its own spec from these.
        self.aux_host_kv_dim = aux_cache_data_dim(self.aux_blocked_k)
        self.aux_host_kv_dtype = (
            torch.float8_e4m3fn if self.aux_is_page_split else torch.bfloat16
        )
        capability = torch.cuda.get_device_capability()
        self._sm120 = capability == (12, 0)
        if self._sm120 and not self.aux_is_page_split:
            raise ValueError("SM120 requires the page-split FP8 index cache")
        if not self._sm120 and capability[0] != 10 and _fa3_with_kvcache is None:
            raise RuntimeError(
                "GLM-5 DSA graph requires flash_attn_interface "
                "(FlashAttention-3): flash_attn_with_kvcache is unavailable"
            )
        # The indexer K path (wk quant + GEMM, k LayerNorm, K RoPE+Hadamard,
        # aux K write, head gates) depends only on this layer's hidden states,
        # so it runs on a side stream concurrently with the Q path. Built here,
        # before warmup and capture, like the MoE shared-expert fork.
        device = self.primary_blocked_k.device
        self._indexer_k_overlap = (
            _IndexerKPathOverlap(device, self.layer_idx)
            if device.type == "cuda"
            else _InlineIndexerKPath()
        )
        # Which version computes this layer's q_b and indexer wq_b projections,
        # decided ONCE here -- before warmup and capture -- and then fixed for
        # the life of this capture: the graph records whichever kernels this
        # forward issues, so the choice cannot be a per-step decision. See
        # qb_wqb_merge_policy.py.
        #
        # Per-layer choice: this class IS the indexer-layer segment (the
        # worker builds it only for layers whose attention has an indexer;
        # skip_topk layers get Glm5ReuseTopkAttnSegment, which never calls
        # this __init__ and keeps the plain q_b GEMM), so the merge applies to
        # exactly the layers that have a wq_b.
        #
        # ``_q_b_wq_b_merged`` is what ``forward`` and the buffer layout read.
        # An ``all_short`` graph never runs wq_b at all, so it keeps the plain
        # q_b GEMM (over the merged operand's q_b slice, which is the same
        # bytes) rather than computing wq_b rows nothing reads.
        self._q_b_wq_b_merge_selected = glm5_qb_wqb_merge_enabled()
        self._q_b_wq_b_merged = self._q_b_wq_b_merge_selected and not self.all_short
        self._q_b_wq_b_weight = None
        self._q_b_wq_b_scale = None
        if self._q_b_wq_b_merge_selected:
            weight = getattr(self.wrapper, "_fp8_q_b_wq_b_proj", None)
            scale = getattr(self.wrapper, "_fp8_q_b_wq_b_scale", None)
            if weight is None or scale is None:
                raise RuntimeError(
                    f"Layer {self.layer_idx}: GLM5_QB_WQB_MERGE selects the "
                    "merged [q_b | wq_b] GEMM, but the wrapper has no "
                    "_fp8_q_b_wq_b_proj/_fp8_q_b_wq_b_scale "
                    "(initialize_fused_kernels did not run on a registered "
                    "persistent wrapper, or ran with the switch off)"
                )
            indexer = self.attn.indexer
            q_b_cols = self.attn.num_heads * self.attn.q_head_dim
            wq_b_cols = indexer.index_n_heads * indexer.index_head_dim
            if int(weight.shape[0]) != q_b_cols + wq_b_cols:
                raise RuntimeError(
                    f"Layer {self.layer_idx}: merged [q_b | wq_b] operand has "
                    f"{int(weight.shape[0])} rows, expected q_b {q_b_cols} + "
                    f"wq_b {wq_b_cols} = {q_b_cols + wq_b_cols}"
                )
            self._q_b_wq_b_weight = weight
            self._q_b_wq_b_scale = scale

        # Which version computes the indexer wk projection, decided ONCE here
        # -- before warmup and capture -- and then fixed for the life of this
        # capture: the graph records whichever kernels this forward issues, so
        # the choice cannot be a per-step decision. See
        # indexer_wk_backend.py; `forward` reads only this attribute.
        self._indexer_wk_deepgemm = glm5_indexer_wk_is_deepgemm() and not self._sm120
        if self._indexer_wk_deepgemm:
            self._indexer_wk_dg_weights = getattr(
                self.wrapper, "_indexer_wk_deepgemm_weights", None
            )
            if self._indexer_wk_dg_weights is None:
                raise RuntimeError(
                    f"Layer {self.layer_idx}: GLM5_INDEXER_WK_BACKEND selects "
                    "the DeepGEMM indexer wk projection, but the wrapper has no "
                    "_indexer_wk_deepgemm_weights (initialize_fused_kernels did "
                    "not run, or ran under a different backend)"
                )
        else:
            self._indexer_wk_dg_weights = None

        # Which of this segment's blocked-FP8 casts are emitted by the norm
        # kernel that produced their input, decided ONCE here for the same
        # reason as the two switches above: the capture records whichever
        # kernels this forward issues. See norm_quant_fuse_policy.py.
        #
        # ``q_a``: fully local to this forward -- the q_a norm and its quantize
        # are adjacent launches on the main stream, so the fused kernel sits
        # exactly where the norm sat.
        self._fuse_q_a_norm_quant = not self._sm120 and glm5_norm_quant_fuse_site_enabled("q_a")
        # ``qkv_a``: the producing norm is the LAYER's input_layernorm, one
        # level up, so the layer segment runs the fused kernel and hands the
        # FP8 pair down (``hidden_fp8``/``hidden_scale`` in ``forward``).
        #
        # Only defined on the DeepGEMM wk backend. There, this quantize is
        # already HOISTED above the indexer fork (the side stream reads its
        # value), so emitting it from the norm keeps it on the main stream
        # before the fork -- same stream, same ordering, one launch fewer. On
        # the ``fused_cuda`` backend the quantize deliberately sits AFTER the
        # fork to preserve that version's original stream ordering, and there
        # is no norm-adjacent position for it; that backend keeps its
        # standalone quantize and the layer segment is told not to fuse.
        self._fuse_qkv_a_norm_quant = (
            glm5_norm_quant_fuse_site_enabled("qkv_a") and self._indexer_wk_deepgemm
        )

    @property
    def consumes_fused_hidden_fp8(self) -> bool:
        """Whether ``forward`` requires ``hidden_fp8``/``hidden_scale``.

        The layer segment reads this to decide whether its ``input_layernorm``
        runs the fused add+RMSNorm+FP8 kernel. One source of truth: a layer that
        fused while the segment did not would launch both, and the reverse would
        hand the qkv_a GEMM nothing.
        """
        return self._fuse_qkv_a_norm_quant

    def set_criticality_probe(self, probe) -> None:
        """Install (or clear, with ``None``) the decode criticality probe."""
        self.criticality_probe = probe

    def _padding_selected_length(self) -> int:
        return min(int(self.max_seqlen), int(self.index_topk))

    def _warm_scorer_jit(self, bucket_size: int) -> None:
        indexer = self.attn.indexer
        _warm_paged_mqa_scorer(
            page_split=self.aux_is_page_split,
            aux_blocked_k=self.aux_blocked_k,
            bucket_size=bucket_size,
            num_index_heads=indexer.index_n_heads,
            index_head_dim=indexer.index_head_dim,
            max_aux_pages_per_seq=int(self.aux_page_table.shape[1]),
            max_seqlen=self.max_seqlen,
            aux_page_size=self.aux_page_size,
        )

    def _score_and_topk(
        self,
        buffers: _Glm5FullDsaSegmentBuffers,
        *,
        aux_slot_indices: torch.Tensor,
        head_gates: torch.Tensor,
        cache_seqlens: torch.Tensor,
        num_valid_tokens: Optional[torch.Tensor] = None,
        paged_mqa_prep_ready: bool = False,
    ) -> torch.Tensor:
        """Score the aux cache and select top-k, dispatching on CACHE FORMAT.

        Page-split FP8 (GLM-5.2, 5.3) goes to ``deep_gemm.fp8_paged_mqa_logits``,
        which computes the ReLU-gated GLM-5 aggregation -- the training-time
        formulation -- directly from the paged cache. A bf16 AoS cache (GLM-5,
        5.1) keeps the retired no-ReLU Triton scorer, because that is the
        formulation those profiles were qualified with. Neither kernel can read
        the other's cache, so there is no fallback edge: a mis-sized cache is
        named by the format discriminator at construction.

        ``paged_mqa_prep_ready`` says the driver already ran this step's
        shared paged-MQA preparation (``run_paged_mqa_prep``), so this layer
        runs only its own half.
        """

        if getattr(self, "_sm120", False):
            from .fp8_backend import sm120_paged_score_and_topk

            if not paged_mqa_prep_ready:
                torch.index_select(self.aux_page_table, 0, aux_slot_indices, out=buffers.aux_block_table)
            return sm120_paged_score_and_topk(
                q=buffers.q_index_fp8.squeeze(1), aux_blocked_k=self.aux_blocked_k,
                block_table=buffers.aux_block_table, head_gates=head_gates,
                cache_seqlens=cache_seqlens, topk=self.index_topk, max_seqlen=self.max_seqlen,
                index_head_dim=self.attn.indexer.index_head_dim, page_size=self.aux_page_size,
                top_k_indices=buffers.top_k_indices, num_valid_tokens=num_valid_tokens,
            )
        if self.aux_is_page_split:
            if paged_mqa_prep_ready:
                if buffers.aux_schedule_meta is None:
                    raise RuntimeError(
                        f"Layer {self.layer_idx}: paged_mqa_prep_ready is set "
                        "but this bucket's shared buffer set carries no "
                        "paged-MQA schedule; the driver must call "
                        "run_paged_mqa_prep for this step before the layer "
                        "loop"
                    )
                return paged_mqa_score_and_topk_prepared_out(
                    q=buffers.q_index,
                    aux_blocked_k=self.aux_blocked_k,
                    head_gates=head_gates,
                    cache_seqlens=cache_seqlens,
                    q_fp8=buffers.q_index_fp8,
                    block_table=buffers.aux_block_table,
                    context_lens=buffers.aux_context_lens,
                    deep_gemm_context_lens=buffers.aux_deep_gemm_context_lens,
                    schedule_meta=buffers.aux_schedule_meta,
                    top_k_indices=buffers.top_k_indices,
                    topk=self.index_topk,
                    max_seqlen=self.max_seqlen,
                    index_head_dim=self.attn.indexer.index_head_dim,
                    page_size=self.aux_page_size,
                    num_valid_tokens=num_valid_tokens,
                    # The RoPE epilogue on this branch already wrote q_fp8's
                    # saturating e4m3 bytes (the R4 fold), same as the
                    # one-shot path below.
                    q_prequantized=True,
                )
            return paged_mqa_score_and_topk_out(
                q=buffers.q_index,
                aux_blocked_k=self.aux_blocked_k,
                aux_page_table=self.aux_page_table,
                aux_slot_indices=aux_slot_indices,
                head_gates=head_gates,
                cache_seqlens=cache_seqlens,
                q_fp8=buffers.q_index_fp8,
                block_table=buffers.aux_block_table,
                context_lens=buffers.aux_context_lens,
                top_k_indices=buffers.top_k_indices,
                topk=self.index_topk,
                max_seqlen=self.max_seqlen,
                index_head_dim=self.attn.indexer.index_head_dim,
                page_size=self.aux_page_size,
                num_valid_tokens=num_valid_tokens,
                q_prequantized=True,
            )
        return fused_paged_score_and_topk_with_slots_out(
            buffers.q_index,
            self.aux_blocked_k,
            self.aux_page_table,
            aux_slot_indices,
            head_gates,
            cache_seqlens,
            buffers.agg_scores,
            buffers.top_k_indices,
            topk=self.index_topk,
            page_size=self.aux_page_size,
            max_seqlen=self.max_seqlen,
            num_valid_tokens=num_valid_tokens,
        )

    def _run_all_short_fa3(
        self,
        buffers: _Glm5FullDsaSegmentBuffers,
    ) -> torch.Tensor:
        """Dense MLA decode straight over the resident page-size-N KV.

        Valid only for an ``all_short`` graph: every row attends to its whole
        context, so no selection is needed. The shared dispatch resolves slot
        indirection on device for backends requiring a batch-ordered table.

        The dispatch exists ONCE (``glm5_decode_selector._run_all_short_fa3``,
        shared with the eager step); this binding passes the segment's static
        tables and buffers.
        """
        from batchgen.models.glm.glm5.glm5_decode_selector import (
            _run_all_short_fa3,
        )

        return _run_all_short_fa3(
            self.attn,
            buffers.q_rope_4d,
            buffers.absorbed_q,
            self.primary_blocked_k,
            page_table=self.primary_page_table,
            cache_batch_idx=buffers.safe_primary_slot_indices,
            cache_seqlens=buffers.safe_cache_seqlens,
        )

    def _run_selected_fa3(
        self,
        buffers: _Glm5FullDsaSegmentBuffers,
    ) -> torch.Tensor:
        """Sparse MLA decode over the selected PHYSICAL token IDs.

        The KV cache is re-viewed at page size 1 so the per-row selected
        token IDs act directly as the FA3 page table: the selected KV is
        never materialized. ``cache_batch_idx`` is intentionally absent —
        the token IDs are already absolute, so there is no slot indirection.

        The dispatch exists ONCE (``glm5_decode_selector._run_selected_fa3``,
        shared with the eager step); this binding passes the segment's static
        cache view and selection buffers.
        """
        from batchgen.models.glm.glm5.glm5_decode_selector import (
            _run_selected_fa3,
        )

        return _run_selected_fa3(
            self.attn,
            buffers.q_rope_4d,
            buffers.absorbed_q,
            self.primary_blocked_k,
            buffers.selected_token_ids,
            buffers.selected_lengths,
        )

    def get_static_input_specs(self, bucket_size: int) -> Dict[str, TensorSpec]:
        return {
            "hidden_states": TensorSpec(
                ("batch_size", 1, self.attn.hidden_size),
                torch.bfloat16,
            ),
            "position_ids": TensorSpec(
                ("batch_size", 1),
                torch.int64,
                fill_value=float(self.max_seqlen - 1),
            ),
            "cache_seqlens": TensorSpec(
                ("batch_size",),
                torch.int32,
                fill_value=float(self.max_seqlen),
            ),
            "primary_slot_indices": TensorSpec(("batch_size",), torch.int32, fill_value=-1),
            "aux_slot_indices": TensorSpec(("batch_size",), torch.int32, fill_value=-1),
            "num_valid_tokens": TensorSpec((1,), torch.int32, fill_value=float(bucket_size)),
        }

    def get_static_output_specs(self, bucket_size: int) -> Dict[str, TensorSpec]:
        specs = {
            "attn_output": TensorSpec(
                ("batch_size", 1, self.attn.hidden_size),
                torch.bfloat16,
            ),
            "primary_k_tensor": TensorSpec(
                ("batch_size", 1, 1, self.primary_blocked_k.shape[3]),
                torch.bfloat16,
            ),
            "indexer_k_tensor": TensorSpec(
                ("batch_size", 1, 1, self.aux_host_kv_dim),
                self.aux_host_kv_dtype,
            ),
        }
        if self.aux_is_page_split:
            specs["indexer_k_scale"] = TensorSpec(
                ("batch_size",), torch.float32,
            )
        return specs

    def setup_static_buffers(self, bucket_size: int) -> None:
        # Warm first and for EVERY bucket, including the ones that end up as
        # views of a larger base: the DeepGEMM metadata kernel is templated on
        # align(bucket, 32), so each bucket is its own JIT instantiation and a
        # view-built bucket would otherwise compile during capture.
        self._warm_scorer_jit(bucket_size)
        if bucket_size in self._buffers:
            self._setup_static_output_buffers(bucket_size)
            return
        if self._buffers and bucket_size < max(self._buffers):
            # A larger base set already exists (capture runs largest-first, so
            # the first captured bucket allocated the full set): build this
            # bucket as leading-dim slice views plus the per-bucket rebuilt
            # fields.
            self._buffers[bucket_size] = self._make_bucket_view_buffers(bucket_size)
            self._setup_static_output_buffers(bucket_size)
            return
        if self._buffers:
            # A bucket larger than the current base: allocate a fresh full set
            # (already-captured graphs keep their baked pointers). Correct but
            # forfeits the max-bucket-view footprint for the existing sets —
            # the production capture path is largest-first, so reaching this
            # means the capture order regressed.
            logging.warning(
                "GLM-5 DSA statics: bucket %d requested after smaller base %d; "
                "allocating a full set (largest-first capture restores the "
                "max-bucket-view footprint)",
                bucket_size,
                max(self._buffers),
            )
        device = self.primary_blocked_k.device
        attn = self.attn
        indexer = attn.indexer
        index_dim = indexer.index_head_dim
        kv_dim = attn.kv_lora_rank + attn.qk_rope_head_dim

        indexer_k_x_fp8, indexer_k_x_scale, indexer_k_tma_desc = make_fp8_activation_scratch(
            bucket_size,
            attn.hidden_size,
            self.cuda_module,
            device=device,
        )
        q_b_cols = attn.num_heads * attn.q_head_dim
        if self._q_b_wq_b_merged:
            # ONE output for the merged GEMM; both consumers read a column
            # slice of it (row stride = the merged width), taken below where
            # the separate version allocates its two buffers. The private wq_b
            # activation scratch has no reader on this version, so it is a
            # 1-element placeholder rather than a static buffer nothing
            # writes.
            q_flat_merged = torch.empty(
                bucket_size,
                q_b_cols + indexer.index_n_heads * index_dim,
                dtype=torch.bfloat16,
                device=device,
            )
            q_x_fp8, q_x_scale, q_tma_desc = _merged_wq_b_scratch_placeholders(device)
        else:
            q_flat_merged = None
            q_x_fp8, q_x_scale, q_tma_desc = make_fp8_activation_scratch(
                bucket_size,
                attn.q_lora_rank,
                self.cuda_module,
                device=device,
            )

        selected_token_ids = torch.empty(
            bucket_size,
            self.index_topk,
            dtype=torch.int32,
            device=device,
        )
        selected_lengths = torch.empty(bucket_size, dtype=torch.int32, device=device)
        selected_lengths.fill_(self._padding_selected_length())
        agg_scores, q_index_fp8, aux_block_table, aux_context_lens = (
            _make_scorer_buffers(
                page_split=self.aux_is_page_split,
                bucket_size=bucket_size,
                max_seqlen=self.max_seqlen,
                num_index_heads=indexer.index_n_heads,
                index_head_dim=index_dim,
                max_aux_pages_per_seq=int(self.aux_page_table.shape[1]),
                device=device,
            )
        )
        # Same shape/dtype/device as the TRUE lengths by construction (and the
        # same zero-extent placeholder for a bf16 AoS cache), which is the
        # contract the preparation launch checks.
        aux_deep_gemm_context_lens = torch.empty_like(aux_context_lens)
        qkv_a = torch.empty(
            bucket_size,
            attn.q_lora_rank + kv_dim,
            dtype=torch.bfloat16,
            device=device,
        )
        self._buffers[bucket_size] = _Glm5FullDsaSegmentBuffers(
            valid_mask=torch.empty(bucket_size, dtype=torch.bool, device=device),
            aux_valid_mask=torch.empty(bucket_size, dtype=torch.bool, device=device),
            row_indices=torch.arange(bucket_size, dtype=torch.int32, device=device),
            valid_rows_bf16=torch.empty(bucket_size, dtype=torch.bfloat16, device=device),
            valid_rows_ones=torch.ones(bucket_size, dtype=torch.bfloat16, device=device),
            valid_rows_zeros=torch.zeros(bucket_size, dtype=torch.bfloat16, device=device),
            safe_slot_zeros=torch.zeros(bucket_size, dtype=torch.int32, device=device),
            skip_slot_neg_ones=torch.full((bucket_size,), -1, dtype=torch.int32, device=device),
            safe_seqlen_zeros=torch.zeros(bucket_size, dtype=torch.int32, device=device),
            kv_primary_slot_indices=torch.empty(bucket_size, dtype=torch.int32, device=device),
            kv_aux_slot_indices=torch.empty(bucket_size, dtype=torch.int32, device=device),
            safe_primary_slot_indices=torch.empty(bucket_size, dtype=torch.int32, device=device),
            safe_aux_slot_indices=torch.empty(bucket_size, dtype=torch.int32, device=device),
            safe_cache_seqlens=torch.empty(bucket_size, dtype=torch.int32, device=device),
            token_indices=torch.empty(bucket_size, dtype=torch.int32, device=device),
            qkv_a=qkv_a,
            q_a=qkv_a[:, : attn.q_lora_rank],
            q_a_normed=torch.empty(
                bucket_size,
                attn.q_lora_rank,
                dtype=torch.bfloat16,
                device=device,
            ),
            q_flat=(
                torch.empty(
                    bucket_size,
                    attn.num_heads * attn.q_head_dim,
                    dtype=torch.bfloat16,
                    device=device,
                )
                if q_flat_merged is None
                else q_flat_merged[:, :q_b_cols]
            ),
            q_rope_4d=torch.empty(
                bucket_size,
                attn.num_heads,
                1,
                attn.qk_rope_head_dim,
                dtype=torch.bfloat16,
                device=device,
            ),
            new_compressed_kv=qkv_a[:, attn.q_lora_rank :].view(
                bucket_size, 1, kv_dim
            ),
            indexer_k_raw=torch.empty(bucket_size, index_dim, dtype=torch.bfloat16, device=device),
            indexer_k_x_fp8=indexer_k_x_fp8,
            indexer_k_x_scale=indexer_k_x_scale,
            indexer_k_tma_desc=indexer_k_tma_desc,
            q_x_fp8=q_x_fp8,
            q_x_scale=q_x_scale,
            q_tma_desc=q_tma_desc,
            q_flat_indexer=(
                torch.empty(
                    bucket_size,
                    indexer.index_n_heads * index_dim,
                    dtype=torch.bfloat16,
                    device=device,
                )
                if q_flat_merged is None
                else q_flat_merged[:, q_b_cols:]
            ),
            q_index=torch.empty(
                bucket_size,
                indexer.index_n_heads,
                index_dim,
                dtype=torch.bfloat16,
                device=device,
            ),
            head_gates=torch.empty(bucket_size, indexer.index_n_heads, dtype=torch.float32, device=device),
            positions_expanded=torch.empty(bucket_size, indexer.index_n_heads, dtype=torch.int64, device=device),
            agg_scores=agg_scores,
            q_index_fp8=q_index_fp8,
            aux_block_table=aux_block_table,
            aux_context_lens=aux_context_lens,
            aux_deep_gemm_context_lens=aux_deep_gemm_context_lens,
            top_k_indices=torch.empty(bucket_size, self.index_topk, dtype=torch.int32, device=device),
            selected_token_ids=selected_token_ids,
            selected_lengths=selected_lengths,
            absorbed_q=torch.empty(
                bucket_size,
                attn.num_heads,
                attn.kv_lora_rank,
                dtype=torch.bfloat16,
                device=device,
            ),
            attn_heads=torch.empty(
                bucket_size,
                1,
                attn.num_heads,
                attn.v_head_dim,
                dtype=torch.bfloat16,
                device=device,
            ),
            q_flat_merged=q_flat_merged,
        )
        self._setup_static_output_buffers(bucket_size)

    def _base_bucket(self) -> int:
        return max(self._buffers)

    def _make_bucket_view_buffers(self, bucket_size: int) -> _Glm5FullDsaSegmentBuffers:
        base_bucket = self._base_bucket()
        base = self._buffers[base_bucket]
        attn = self.attn
        _check_q_b_wq_b_layout(self, base)
        view_kwargs = {
            name: getattr(base, name)[:bucket_size] for name in _GLM5_DSA_VIEW_FIELDS
        }
        view_kwargs.update(
            {
                name: (
                    None
                    if getattr(base, name) is None
                    else getattr(base, name)[:bucket_size]
                )
                for name in _GLM5_DSA_OPTIONAL_VIEW_FIELDS
            }
        )
        # FP8 activation scratch TMA descriptors bake pointer + global rows:
        # re-encode per bucket (the scratch itself is tiny).
        indexer_k_x_fp8, indexer_k_x_scale, indexer_k_tma_desc = make_fp8_activation_scratch(
            bucket_size,
            attn.hidden_size,
            self.cuda_module,
            device=self.primary_blocked_k.device,
        )
        if base.q_flat_merged is not None:
            # Merged version: the wq_b scratch is the base's placeholder, which
            # nothing reads, so there is nothing to re-encode.
            q_x_fp8, q_x_scale, q_tma_desc = base.q_x_fp8, base.q_x_scale, base.q_tma_desc
        else:
            q_x_fp8, q_x_scale, q_tma_desc = make_fp8_activation_scratch(
                bucket_size,
                attn.q_lora_rank,
                self.cuda_module,
                device=self.primary_blocked_k.device,
            )
        return _Glm5FullDsaSegmentBuffers(
            indexer_k_x_fp8=indexer_k_x_fp8,
            indexer_k_x_scale=indexer_k_x_scale,
            indexer_k_tma_desc=indexer_k_tma_desc,
            q_x_fp8=q_x_fp8,
            q_x_scale=q_x_scale,
            q_tma_desc=q_tma_desc,
            **view_kwargs,
        )

    def set_host_kv_staging(
        self,
        *,
        key: Optional[torch.Tensor],
        aux_key: Optional[torch.Tensor] = None,
        aux_scale: Optional[torch.Tensor] = None,
    ) -> None:
        """Point this layer's host-append sources at a composing segment's slices.

        ``key`` / ``aux_key`` / ``aux_scale`` are this layer's rows of the
        whole-model staging buffers, each ``[alloc_size, ...]``; the per-bucket
        output buffers become their leading-dim prefixes, so the producing
        kernels write the staged bytes directly and no staging copy survives.
        Passing ``key=None`` restores this segment's private buffers, which is
        what the host-KV staging switch being off must look like.

        Validated here rather than at first use: a shape or format disagreement
        between the pool that allocated the cache and the pool that sized the
        staging buffer would otherwise surface as a wrong page days later.
        """

        if key is None:
            if aux_key is not None or aux_scale is not None:
                raise ValueError(
                    "GLM-5 DSA segment host-KV staging: aux slices were passed "
                    "without a primary slice; staging is installed as a whole "
                    "or not at all"
                )
            if self._host_kv_staging is None:
                return
            self._host_kv_staging = None
            self._outputs.clear()
            return

        kv_dim = self.attn.kv_lora_rank + self.attn.qk_rope_head_dim
        if key.dtype is not torch.bfloat16 or int(key.shape[-1]) != kv_dim:
            raise ValueError(
                "GLM-5 DSA segment primary host-KV staging slice must be "
                f"bfloat16 with {kv_dim} trailing elements, got {key.dtype} "
                f"{tuple(key.shape)}"
            )
        if not self.WRITES_AUX_HOST_KV:
            if aux_key is not None or aux_scale is not None:
                raise ValueError(
                    "GLM-5 DSA segment host-KV staging: this layer does not "
                    "write the aux cache, so it must not be given aux slices"
                )
        else:
            if aux_key is None:
                raise ValueError(
                    "GLM-5 DSA segment host-KV staging: an indexer layer needs "
                    "an aux key slice to write its host-append source into"
                )
            if (
                aux_key.dtype is not self.aux_host_kv_dtype
                or int(aux_key.shape[-1]) != self.aux_host_kv_dim
            ):
                raise ValueError(
                    "GLM-5 DSA segment aux host-KV staging slice must be "
                    f"{self.aux_host_kv_dtype} with {self.aux_host_kv_dim} "
                    f"trailing elements, got {aux_key.dtype} "
                    f"{tuple(aux_key.shape)}"
                )
            # The host region takes a page-split stream's keys and its fp32
            # per-token scales together or neither, so the staging buffer set
            # must agree with the format this segment's cache was allocated in.
            if (aux_scale is None) == self.aux_is_page_split:
                raise ValueError(
                    "GLM-5 DSA segment aux host-KV staging expects per-token "
                    "scale slices exactly when the aux cache is page-split FP8 "
                    f"(got scales={aux_scale is not None}, "
                    f"page_split={self.aux_is_page_split})"
                )
            if aux_scale is not None and aux_scale.dtype is not torch.float32:
                raise ValueError(
                    "GLM-5 DSA segment aux host-KV staging scale slice must be "
                    f"float32, got {aux_scale.dtype}"
                )
        if self._host_kv_staging_is(key, aux_key, aux_scale):
            return
        self._host_kv_staging = {
            "key": key,
            "aux_key": aux_key,
            "aux_scale": aux_scale,
        }
        # Any buffer set built before the install still points at the private
        # buffers, so it must be rebuilt against the staging slices.
        self._outputs.clear()

    @staticmethod
    def _same_staging_region(
        a: Optional[torch.Tensor], b: Optional[torch.Tensor]
    ) -> bool:
        """Do these two tensors name the same bytes?

        Compared by region, not by object identity: a caller that re-derives
        its slices (``buffer[layer_idx]`` builds a fresh view each time) hands
        over equal-but-not-identical tensors, and treating those as a change
        would defeat the no-op guard below.
        """

        if a is b:
            return True
        if a is None or b is None:
            return False
        return (
            a.data_ptr() == b.data_ptr()
            and a.shape == b.shape
            and a.stride() == b.stride()
            and a.dtype == b.dtype
        )

    def _host_kv_staging_is(
        self,
        key: Optional[torch.Tensor],
        aux_key: Optional[torch.Tensor],
        aux_scale: Optional[torch.Tensor],
    ) -> bool:
        """Is the installed staging already these same regions?

        Re-installing would clear ``_outputs``, which drops the largest-bucket
        base every smaller bucket's ``attn_output`` is a view of, so a repeated
        install must be a no-op rather than a quiet footprint regression.
        """

        current = self._host_kv_staging
        if current is None:
            return key is None
        return (
            self._same_staging_region(current["key"], key)
            and self._same_staging_region(current["aux_key"], aux_key)
            and self._same_staging_region(current["aux_scale"], aux_scale)
        )

    def _setup_static_output_buffers(self, bucket_size: int) -> None:
        if bucket_size in self._outputs:
            return
        device = self.primary_blocked_k.device
        attn = self.attn
        kv_dim = attn.kv_lora_rank + attn.qk_rope_head_dim
        staging = self._host_kv_staging
        # Capture runs largest-first, so a smaller bucket is a leading-dim view
        # of the largest bucket's base rather than its own allocation.
        base = (
            self._outputs[max(self._outputs)]
            if self._outputs and bucket_size < max(self._outputs)
            else None
        )
        # `attn_output` is this segment's own value, never a host-append
        # source, so it keeps that base + view footprint either way.
        attn_output = (
            base.attn_output[:bucket_size]
            if base is not None
            else torch.empty(
                bucket_size, attn.hidden_size, dtype=torch.bfloat16, device=device
            )
        )
        if staging is None and base is not None:
            primary_k_tensor = base.primary_k_tensor[:bucket_size]
            indexer_k_tensor = base.indexer_k_tensor[:bucket_size]
            indexer_k_scale = (
                None
                if base.indexer_k_scale is None
                else base.indexer_k_scale[:bucket_size]
            )
        elif staging is None:
            primary_k_tensor = torch.empty(
                bucket_size, 1, 1, kv_dim, dtype=torch.bfloat16, device=device
            )
            indexer_k_tensor = torch.empty(
                bucket_size,
                1,
                1,
                self.aux_host_kv_dim,
                dtype=self.aux_host_kv_dtype,
                device=device,
            )
            indexer_k_scale = (
                torch.empty(bucket_size, dtype=torch.float32, device=device)
                if self.aux_is_page_split
                else None
            )
        else:
            # Leading-dim prefixes of the composing segment's staging rows: a
            # contiguous slice of a contiguous buffer, which is what the fused
            # page-split writer's `[N, data_dim]` view and its native
            # numel/contiguity checks require.
            primary_k_tensor = staging["key"][:bucket_size]
            indexer_k_tensor = staging["aux_key"][:bucket_size]
            indexer_k_scale = (
                None
                if staging["aux_scale"] is None
                else staging["aux_scale"][:bucket_size]
            )
        self._outputs[bucket_size] = _Glm5FullDsaSegmentOutputs(
            primary_k_tensor=primary_k_tensor,
            indexer_k_tensor=indexer_k_tensor,
            attn_output=attn_output,
            indexer_k_scale=indexer_k_scale,
        )

    def initialize_static_inputs(
        self,
        static_inputs: Dict[str, torch.Tensor],
        bucket_size: int,
    ) -> None:
        static_inputs["hidden_states"].zero_()
        static_inputs["position_ids"].zero_()
        static_inputs["cache_seqlens"].zero_()
        static_inputs["primary_slot_indices"].fill_(-1)
        static_inputs["aux_slot_indices"].fill_(-1)
        # FA3 can illegal-access during graph capture with an all-zero
        # selected-length schedule. Capture one safe dummy row; replay overwrites
        # this scalar with the real local batch size before graph launch.
        static_inputs["num_valid_tokens"].fill_(1)
        static_inputs["cache_seqlens"][:1].fill_(1)
        static_inputs["primary_slot_indices"][:1].fill_(0)
        static_inputs["aux_slot_indices"][:1].fill_(0)

    def release_static_buffers(self, bucket_size: int) -> None:
        self._buffers.pop(bucket_size, None)
        self._outputs.pop(bucket_size, None)

    def _row_validity_buffers(self, bucket_size: int) -> _Glm5FullDsaSegmentBuffers:
        buffers = self._buffers.get(bucket_size)
        if buffers is None:
            self.setup_static_buffers(bucket_size)
            buffers = self._buffers[bucket_size]
        return buffers

    def row_validity_prologue_key(self, bucket_size: int) -> tuple:
        """Identity of the buffer set this segment's row-validity prologue writes.

        Every indexer layer shares ONE ``_Glm5FullDsaSegmentBuffers`` per
        bucket (the worker's ``shared_dsa_buffers``) and every skip layer
        shares its own, so ``compute_row_validity`` writes the same tensors for
        every layer of a variant. The key lets the whole-model driver run the
        prologue once per distinct buffer set instead of once per layer.
        """

        return (
            self.ROW_VALIDITY_VARIANT,
            id(self._row_validity_buffers(bucket_size)),
        )

    def run_row_validity_prologue(
        self,
        bucket_size: int,
        *,
        cache_seqlens: torch.Tensor,
        primary_slot_indices: torch.Tensor,
        aux_slot_indices: torch.Tensor,
        position_ids: torch.Tensor,
        num_valid_tokens: Optional[torch.Tensor] = None,
    ) -> None:
        """Step-level entry point for the hoisted prologue.

        Two blocks, both layer-invariant and both writing the shared buffer
        set this key dedupes on: the row-validity statics
        (``compute_row_validity``) and the step's derived position tensors
        (``compute_step_statics``).
        """

        buffers = self._row_validity_buffers(bucket_size)
        self.compute_row_validity(
            buffers,
            cache_seqlens=cache_seqlens,
            primary_slot_indices=primary_slot_indices,
            aux_slot_indices=aux_slot_indices,
            num_valid_tokens=num_valid_tokens,
        )
        self.compute_step_statics(buffers, position_ids=position_ids)

    def paged_mqa_prep_key(self, bucket_size: int) -> Optional[tuple]:
        """Identity of the paged-MQA inputs this segment's step prologue writes.

        ``None`` when this segment never runs the DeepGEMM scorer -- a bf16
        AoS aux cache goes to the Triton scorer, which needs no preparation
        pass, and an ``all_short`` graph never scores at all. Otherwise the
        key is the identity of the three shared output buffers, so a driver
        runs the preparation once per distinct buffer set instead of once per
        indexer layer.
        """

        if not self.aux_is_page_split or self.all_short:
            return None
        buffers = self._row_validity_buffers(bucket_size)
        return (
            id(buffers.aux_block_table),
            id(buffers.aux_context_lens),
            id(buffers.aux_deep_gemm_context_lens),
        )

    def run_paged_mqa_prep(
        self,
        bucket_size: int,
        *,
        num_valid_tokens: Optional[torch.Tensor] = None,
    ) -> None:
        """Run the step-level paged-MQA preparation and keep its schedule.

        Reads the row-validity prologue's ``safe_aux_slot_indices`` /
        ``safe_cache_seqlens``, so it must run AFTER
        ``run_row_validity_prologue`` for this buffer set.

        The schedule DeepGEMM allocates lands on the shared buffer set, which
        is how all 21 indexer layers see the one schedule and how the
        reference stays alive for the whole layer loop: dropping it would let
        the graph-private pool hand the block to the next allocation while the
        captured logits kernels still read that address.
        """

        buffers = self._row_validity_buffers(bucket_size)
        if getattr(self, "_sm120", False):
            # The validity prologue already zeroed inactive slots and lengths.
            # Share one batch-ordered page table across all full DSA layers.
            torch.index_select(
                self.aux_page_table, 0, buffers.safe_aux_slot_indices, out=buffers.aux_block_table,
            )
            return
        buffers.aux_schedule_meta = paged_mqa_step_prologue_out(
            aux_page_table=self.aux_page_table,
            aux_slot_indices=buffers.safe_aux_slot_indices,
            cache_seqlens=buffers.safe_cache_seqlens,
            block_table=buffers.aux_block_table,
            context_lens=buffers.aux_context_lens,
            deep_gemm_context_lens=buffers.aux_deep_gemm_context_lens,
            page_size=self.aux_page_size,
            num_valid_tokens=num_valid_tokens,
        )

    def compute_step_statics(
        self,
        buffers: _Glm5FullDsaSegmentBuffers,
        *,
        position_ids: torch.Tensor,
    ) -> None:
        """Derive the step's position tensors: int32 token indices, and the
        per-index-head position broadcast the indexer's RoPE reads.

        STEP-LEVEL for the same reason as ``compute_row_validity``:
        ``position_ids`` is a static whole-model graph input handed unchanged
        to all 78 layers, no layer writes it, and no layer writes these
        derived buffers after this block -- the consumers (the two paged cache
        updates, the indexer Q RoPE/Hadamard) only read them. The whole-model
        driver therefore runs it once per step per buffer set and the layers
        run with ``row_validity_ready=True``.

        ``positions_expanded`` is skipped for an ``all_short`` graph, which
        has no indexer Q path to read it.
        """

        batch_size = int(buffers.token_indices.shape[0])
        # ONE launch: a cross-dtype ``copy_`` casts inside the copy kernel, so
        # this is the same int64 -> int32 narrowing the per-layer
        # ``position_ids.view(batch).to(torch.int32)`` did, without its
        # per-layer allocation.
        buffers.token_indices.copy_(position_ids.view(batch_size))
        if not self.all_short:
            buffers.positions_expanded.copy_(
                position_ids.view(batch_size, 1).expand(
                    batch_size, buffers.positions_expanded.shape[1]
                )
            )

    def compute_row_validity(
        self,
        buffers: _Glm5FullDsaSegmentBuffers,
        *,
        cache_seqlens: torch.Tensor,
        primary_slot_indices: torch.Tensor,
        aux_slot_indices: torch.Tensor,
        num_valid_tokens: Optional[torch.Tensor] = None,
    ) -> None:
        """Derive the row-validity mask and its five safe index/seqlen buffers.

        STEP-LEVEL, not layer-level: every input is a static whole-model graph
        input handed unchanged to all 78 layers
        (whole_model_cuda_graph_segments.py), no layer writes any of them, and
        no layer writes the derived buffers after this block -- the consumers
        (the paged KV update, the scorer, the selected-page-table transform,
        FA3, the ``attn_output`` mask) only read them. Combined with the shared
        buffer set, that makes this block layer-invariant, so the whole-model
        driver computes it ONCE per step ahead of the layer loop and every
        layer's ``forward`` then runs with ``row_validity_ready=True``.

        Kept here, rather than inlined in the driver, so the per-layer graph
        path and any direct caller still get the same values from the same
        ops in the same order -- the hoist is a launch-count change only.
        """

        if num_valid_tokens is None:
            torch.ge(primary_slot_indices, 0, out=buffers.valid_mask)
        else:
            torch.lt(buffers.row_indices, num_valid_tokens, out=buffers.valid_mask)
            torch.ge(primary_slot_indices, 0, out=buffers.aux_valid_mask)
            torch.logical_and(buffers.valid_mask, buffers.aux_valid_mask, out=buffers.valid_mask)
        torch.ge(aux_slot_indices, 0, out=buffers.aux_valid_mask)
        torch.logical_and(buffers.valid_mask, buffers.aux_valid_mask, out=buffers.valid_mask)
        torch.where(
            buffers.valid_mask,
            primary_slot_indices,
            buffers.skip_slot_neg_ones,
            out=buffers.kv_primary_slot_indices,
        )
        torch.where(
            buffers.valid_mask,
            aux_slot_indices,
            buffers.skip_slot_neg_ones,
            out=buffers.kv_aux_slot_indices,
        )
        torch.where(
            buffers.valid_mask,
            primary_slot_indices,
            buffers.safe_slot_zeros,
            out=buffers.safe_primary_slot_indices,
        )
        torch.where(
            buffers.valid_mask,
            aux_slot_indices,
            buffers.safe_slot_zeros,
            out=buffers.safe_aux_slot_indices,
        )
        torch.where(
            buffers.valid_mask,
            cache_seqlens,
            buffers.safe_seqlen_zeros,
            out=buffers.safe_cache_seqlens,
        )
        torch.where(
            buffers.valid_mask,
            buffers.valid_rows_ones,
            buffers.valid_rows_zeros,
            out=buffers.valid_rows_bf16,
        )

    def attn_output_row_mask(self, bucket_size: int) -> torch.Tensor:
        """The row-validity mask a caller must apply if it defers the mask.

        bf16, one entry per row, exactly 1.0 for a valid row and 0.0 otherwise.
        A consumer must treat it as a PREDICATE, not a factor -- see the
        invariant note at the ``attn_output`` mask in ``forward``.
        """

        return self._row_validity_buffers(bucket_size).valid_rows_bf16

    def forward(
        self,
        *,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        cache_seqlens: torch.Tensor,
        primary_slot_indices: torch.Tensor,
        aux_slot_indices: torch.Tensor,
        num_valid_tokens: Optional[torch.Tensor] = None,
        row_validity_ready: bool = False,
        paged_mqa_prep_ready: bool = False,
        selected_positions_ready: bool = False,
        attn_output_mask_deferred: bool = False,
        hidden_fp8: Optional[torch.Tensor] = None,
        hidden_scale: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if selected_positions_ready:
            # This layer SELECTS the top-k, so the selected-page-table
            # transform's input changes here by definition and its output
            # cannot have been produced by an earlier layer.
            raise ValueError(
                f"Layer {self.layer_idx}: selected_positions_ready is only "
                "for layers that reuse another layer's top-k; an indexer "
                "layer must always run its own transform"
            )
        attn = self.attn
        indexer = attn.indexer
        batch_size = hidden_states.shape[0]
        buffers = self._buffers.get(batch_size)
        if buffers is None:
            self.setup_static_buffers(batch_size)
            buffers = self._buffers[batch_size]
        outputs = self._outputs.get(batch_size)
        if outputs is None:
            self._setup_static_output_buffers(batch_size)
            outputs = self._outputs[batch_size]
        # Host-side only (runs during warmup/capture, never in a replay).
        _check_q_b_wq_b_layout(self, buffers)

        # Layer-invariant, so the whole-model driver already ran them once for
        # this step and for this shared buffer set (see compute_row_validity
        # and compute_step_statics).
        if not row_validity_ready:
            self.compute_row_validity(
                buffers,
                cache_seqlens=cache_seqlens,
                primary_slot_indices=primary_slot_indices,
                aux_slot_indices=aux_slot_indices,
                num_valid_tokens=num_valid_tokens,
            )
            self.compute_step_statics(buffers, position_ids=position_ids)

        fused_qkv_a_weight = getattr(self.wrapper, "_fp8_qkv_a_proj", None)
        fused_qkv_a_scale = getattr(self.wrapper, "_fp8_qkv_a_scale", None)
        if fused_qkv_a_weight is None or fused_qkv_a_scale is None:
            raise RuntimeError(
                f"Layer {self.layer_idx}: GLM-5 graph requires fused Q-A/KV-A weights"
            )
        hidden_flat = hidden_states.view(batch_size, attn.hidden_size).contiguous()
        # Read by both streams: the primary KV update below and the aux K
        # write on the side stream. Step-level (see compute_step_statics), and
        # written before the fork, so the side stream's ``wait_stream`` covers
        # it.
        token_indices = buffers.token_indices

        # The qkv_a activation's blocked-FP8 cast, in one of its two versions
        # (selected once in __init__; see norm_quant_fuse_policy.py):
        #   fused:  the layer's input_layernorm already wrote these bytes, from
        #           the registers that held the normalized row -- so there is
        #           NO quantize launch in this segment at all. The pair arrives
        #           as arguments and is bit-for-bit what `act_quant` below
        #           would have produced (see the kernel's byte-identity note).
        #   standalone: the original `act_quant` call, byte for byte.
        if self._fuse_qkv_a_norm_quant:
            if hidden_fp8 is None or hidden_scale is None:
                raise RuntimeError(
                    f"Layer {self.layer_idx}: GLM5_NORM_QUANT_FUSE selects the "
                    "norm-emitted qkv_a activation, but the caller passed no "
                    "hidden_fp8/hidden_scale; the layer segment must run the "
                    "fused add+RMSNorm+FP8 input_layernorm (it reads "
                    "consumes_fused_hidden_fp8 to decide)"
                )
            _check_fused_hidden_fp8(
                self, hidden_fp8, hidden_scale, batch_size, attn.hidden_size,
                num_valid_tokens,
            )
        else:
            if hidden_fp8 is not None or hidden_scale is not None:
                raise ValueError(
                    f"Layer {self.layer_idx}: hidden_fp8/hidden_scale were "
                    "passed in, but this segment quantizes the qkv_a "
                    "activation itself; one of the two would be a dead launch"
                )
            hidden_fp8 = hidden_scale = None
        if self._indexer_wk_deepgemm and not self._fuse_qkv_a_norm_quant:
            # HOISTED PRODUCER. This is the layer's ONE blocked-FP8 cast of
            # ``hidden_flat``; the qkv_a GEMM below consumes it on the main
            # stream exactly as before, and the indexer's wk GEMM now consumes
            # the SAME fp8 bytes and scales on the side stream instead of
            # re-quantizing the same hidden per-row for itself.
            #
            # It is issued BEFORE the fork for the same reason
            # ``token_indices`` is: the side stream reads its VALUE, so the
            # write has to be on the main stream's timeline when the fork's
            # ``wait_stream`` runs. The two tensors stay referenced by these
            # locals until this method returns -- after the join -- so the
            # allocator cannot recycle their memory under the side stream.
            #
            # On the ``fused_cuda`` backend this does not run here at all: the
            # custom kernel quantizes inside the fork, and the main-stream
            # quantize stays where it was, after the fork, so that version's
            # stream ordering is untouched.
            hidden_fp8, hidden_scale = act_quant(
                hidden_flat,
                num_valid_tokens=num_valid_tokens,
                scale_tma_aligned=num_valid_tokens is not None,
            )

        # ---- Indexer K path, on the side stream --------------------------
        # Same kernels in the same order as the serial path; only the stream
        # changes. Reads: ``hidden_flat``, ``position_ids``, ``token_indices``,
        # ``buffers.kv_aux_slot_indices`` (step-level prologue), the aux page
        # table and weights -- plus, on the DeepGEMM wk version, the hoisted
        # ``hidden_fp8`` / ``hidden_scale`` written just above. Nothing the main
        # stream writes AFTER the fork and before the join below
        # (``hidden_flat``, ``token_indices`` and the hoisted FP8 pair stay
        # referenced until this method returns, after the join, so their memory
        # cannot be recycled under the side stream). Writes, and their first
        # readers:
        #   buffers.indexer_k_x_fp8 / indexer_k_x_scale / indexer_k_raw -- the
        #       next stage of this same K path only;
        #   self.aux_blocked_k (this token's K)  -> ``_score_and_topk`` (main,
        #       after the join);
        #   buffers.head_gates                   -> ``_score_and_topk`` (main,
        #       after the join);
        #   outputs.indexer_k_tensor / indexer_k_scale -> the whole-model host
        #       KV staging, after this method returns (after the join).
        k_path = self._indexer_k_overlap
        with k_path.fork():
            # The wk projection, in one of its two versions (selected once in
            # __init__). Both write the SAME static ``indexer_k_raw`` buffer,
            # bf16 [batch, index_head_dim], which the K tail below reads.
            #
            # ``deepgemm``: one dense FP8 GEMM over the hoisted shared
            #   activation. It computes every row of the bucket, including the
            #   rows at or past ``num_valid_tokens``; those rows are exact
            #   zeros because ``act_quant`` stored exact zeros into their FP8
            #   bytes, which is also what the custom kernel's ``valid_m``
            #   epilogue wrote there, and the K tail and head gates below are
            #   gated on ``num_valid_tokens`` regardless.
            # ``fused_cuda``: the original call, byte for byte -- its own
            #   per-row quantize into ``indexer_k_x_fp8`` / ``indexer_k_x_scale``
            #   and its own TMA descriptor, then the custom WGMMA GEMM.
            if self._indexer_wk_deepgemm:
                indexer_wk_proj_deepgemm_out(
                    hidden_fp8,
                    hidden_scale,
                    self._indexer_wk_dg_weights,
                    buffers.indexer_k_raw,
                )
            else:
                cuda_wk_proj_gemm_only_out(
                    hidden_flat,
                    self.wrapper._indexer_cuda_weights,
                    self.cuda_module,
                    buffers.indexer_k_x_fp8,
                    buffers.indexer_k_x_scale,
                    buffers.indexer_k_tma_desc,
                    buffers.indexer_k_raw,
                    num_valid_tokens=num_valid_tokens,
                )
            # Page-split aux cache: ONE launch owns the whole K tail -- the
            # ``k_norm`` LayerNorm, the interleaved RoPE, the Hadamard
            # rotation, the e4m3 quantization, the page's K and fp32 scale
            # regions and both static host staging buffers (no intermediate
            # bf16 tensor, no extra copy, no second quantization). A bf16 AoS
            # cache keeps the LayerNorm + RoPE/Hadamard + copy + paged update
            # chain, because its records are not quantized.
            if self.aux_is_page_split:
                write_aux_indexer_k_norm_rope(
                    aux_blocked_k=self.aux_blocked_k,
                    k_raw=buffers.indexer_k_raw,
                    ln_weight=indexer.k_norm.weight,
                    ln_bias=indexer.k_norm.bias,
                    ln_eps=indexer.k_norm.eps,
                    cos_cache=self.cos_table,
                    sin_cache=self.sin_table,
                    positions=position_ids.view(batch_size),
                    page_table=self.aux_page_table,
                    slot_indices=buffers.kv_aux_slot_indices,
                    token_indices=token_indices,
                    page_size_tokens=self.aux_page_size,
                    # The same predicate the Q path above rotates (or does not
                    # rotate) by. False on this page-split FP8 route: upstream
                    # v3.2 drops the rotation on BOTH q and k, which preserves
                    # the indexer logit and only moves fp8 quantization error.
                    apply_hadamard=self.aux_applies_hadamard,
                    k_fp8_out=outputs.indexer_k_tensor,
                    scales_out=outputs.indexer_k_scale,
                    num_valid_tokens=num_valid_tokens,
                )
            else:
                k_normed = indexer.k_norm(buffers.indexer_k_raw)
                indexer_k_tensor = indexer._fused_rope_hadamard_or_fallback(
                    k_normed.unsqueeze(1),
                    position_ids.view(batch_size),
                    max_seqlen=self.max_seqlen,
                    apply_hadamard=self.aux_applies_hadamard,
                ).unsqueeze(2)
                outputs.indexer_k_tensor.copy_(indexer_k_tensor)
                write_aux_indexer_k(
                    aux_blocked_k=self.aux_blocked_k,
                    indexer_k=outputs.indexer_k_tensor,
                    page_table=self.aux_page_table,
                    slot_indices=buffers.kv_aux_slot_indices,
                    token_indices=token_indices,
                    page_size_tokens=self.aux_page_size,
                    num_valid_tokens=num_valid_tokens,
                )
            if not self.all_short:
                head_gates_out(
                    hidden_flat,
                    indexer.weights_proj.weight.data,
                    buffers.head_gates,
                    scale=(indexer.index_n_heads ** -0.5) * (indexer.index_head_dim ** -0.5),
                    num_valid_tokens=num_valid_tokens,
                )
            # Inside the fork: this spin node runs on the indexer-K side
            # stream, after the K path's last launch and before the event the
            # join waits on.
            if self.criticality_probe is not None:
                self.criticality_probe.mark("after_indexer_k_path", self.layer_idx)

        # ---- Q path / MLA spine, on the main stream ----------------------
        if not self._indexer_wk_deepgemm:
            # Unhoisted position: exactly where this quantize sat before the
            # DeepGEMM wk version existed, so the ``fused_cuda`` backend issues
            # the same kernels in the same order on the same streams as before.
            if not self._sm120:
                hidden_fp8, hidden_scale = act_quant(
                    hidden_flat,
                    num_valid_tokens=num_valid_tokens,
                    scale_tma_aligned=num_valid_tokens is not None,
                )
        if self._sm120:
            sm120_linear(
                hidden_flat, fused_qkv_a_weight, fused_qkv_a_scale,
                out=buffers.qkv_a,
            )
        else:
            w8a8_deepgemm(
                hidden_fp8,
                hidden_scale,
                fused_qkv_a_weight,
                fused_qkv_a_scale,
                out=buffers.qkv_a,
                num_valid_tokens=num_valid_tokens,
                expected_m=batch_size,
            )
        # Masked DeepGEMM leaves rows >= num_valid_tokens unwritten, so this
        # buffer carries stale rows. They are not masked here: every consumer
        # of a masked-GEMM output is row-local (fused_rmsnorm, act_quant, RoPE,
        # the absorb GEMVs, FA3) and every write to state shared across rows is
        # already gated on the same row validity -- see the invariant note on
        # `attn_output`'s mask below, which is the one mask that must stay.
        # The q_a norm and its blocked-FP8 cast, in one of their two versions
        # (selected once in __init__; see norm_quant_fuse_policy.py). The fused
        # kernel runs exactly where `fused_rmsnorm` ran -- same stream, same
        # position, same `buffers.q_a_normed` output -- and the standalone
        # `act_quant` launch disappears. Its FP8 bytes and scales are
        # bit-for-bit the standalone pair's (byte-identity note in
        # batchgen_kernels/triton/rmsnorm_fp8_quant_fused.py).
        if self._fuse_q_a_norm_quant:
            q_a_normed, q_a_fp8, q_a_scale = fused_rmsnorm_fp8_quant(
                buffers.q_a,
                attn.q_a_layernorm.weight,
                attn.q_a_layernorm.eps,
                out=buffers.q_a_normed,
                num_valid_tokens=num_valid_tokens,
                scale_tma_aligned=num_valid_tokens is not None,
            )
        else:
            q_a_normed = fused_rmsnorm(
                buffers.q_a,
                attn.q_a_layernorm.weight,
                attn.q_a_layernorm.eps,
                out=buffers.q_a_normed,
            )
            if not self._sm120:
                q_a_fp8, q_a_scale = act_quant(
                    q_a_normed,
                    num_valid_tokens=num_valid_tokens,
                    scale_tma_aligned=num_valid_tokens is not None,
                )
        if self.criticality_probe is not None:
            self.criticality_probe.mark("after_q_a_norm_quant", self.layer_idx)
        # The q_b projection, in one of its two versions (selected once in
        # __init__), over the layer's ONE blocked quantize of ``q_a_normed``:
        #   merged:   one DeepGEMM over the load-time concatenated
        #             [q_b | wq_b] operand into ``q_flat_merged``, whose two
        #             column slices are ``q_flat`` and ``q_flat_indexer``. Both
        #             members start on a 128-row boundary, so each slice is
        #             bitwise what that member's own DeepGEMM would write; the
        #             indexer's private per-row quantize and its custom WGMMA
        #             GEMM below are not issued at all.
        #   separate: the original call, byte for byte, into ``q_flat``.
        if self._q_b_wq_b_merged:
            q_b_weight = self._q_b_wq_b_weight
            q_b_scale = self._q_b_wq_b_scale
            q_b_out = buffers.q_flat_merged
        else:
            q_b_weight = attn.q_b_proj.weight
            q_b_scale = self.wrapper.weight_dequant_scale["q_b_proj.weight_scale_inv"]
            q_b_out = buffers.q_flat
        if self._sm120:
            sm120_linear(
                q_a_normed, q_b_weight, q_b_scale,
                out=q_b_out,
            )
        else:
            w8a8_deepgemm(
                q_a_fp8,
                q_a_scale,
                q_b_weight,
                q_b_scale,
                out=q_b_out,
                num_valid_tokens=num_valid_tokens,
                expected_m=batch_size,
            )
        # The NoPE/RoPE split is FOLDED INTO THE CONSUMERS. `q_flat` is the
        # q_b_proj output, [batch, num_heads * q_head_dim] with a unit-stride
        # last axis (contiguous on the separate version, a column slice of
        # `q_flat_merged` on the merged one), so
        # each head's NoPE and RoPE slice is already addressable with a plain
        # (row, head) stride pair and a unit-stride innermost axis. Both
        # consumers now read it that way, so the two strided gathers that used
        # to materialize `q_nope` / `q_rope_4d` -- and the device copies that
        # followed them into the static buffers -- are gone from the captured
        # graph:
        #   NoPE -> the absorb GEMV, which is already handed x's batch and
        #           head strides and only requires its K axis contiguous.
        #   RoPE -> the fused rmsnorm+RoPE kernel below, as `q_pe_src`. It
        #           reads the strided source and stores the rotated pair into
        #           the SAME contiguous `q_rope_4d` as before, which is what
        #           FA3 consumes; the rotation arithmetic and the bytes landing
        #           in that buffer are unchanged, only the gather is gone.
        # `q_nope` is no longer a buffer at all: a static tensor nothing writes
        # is exactly how a removed copy creeps back in.
        # `.unflatten` states the one legal operation on the merged version's
        # `q_flat` -- a column slice of a wider buffer -- splitting ONLY the
        # unit-stride last axis, which yields strides (row_stride,
        # q_head_dim, 1) and the identical view on the contiguous separate
        # version. (`.view(batch, H, D)` happens to produce the same tensor,
        # since it leaves the batch axis alone; what a slice can NOT do is
        # flatten batch and heads together -- that `reshape` copies.) Both
        # consumers below already take the row stride from the tensor.
        q_heads = buffers.q_flat.unflatten(-1, (attn.num_heads, attn.q_head_dim))
        q_nope_strided = q_heads[..., : attn.qk_nope_head_dim]
        q_rope_strided = q_heads[..., attn.qk_nope_head_dim :].unsqueeze(2)

        # The processed KV leaves the segment (the whole-model graph stages it
        # for host KV offload), so it is the one place an invalid row's bytes
        # would escape. The gate is FOLDED INTO the producing kernel: it writes
        # straight into the static output buffer and selects exact zeros for
        # invalid rows, so the separate `torch.where` launch this used to need
        # is gone. It remains a SELECT, not a multiply -- bf16 NaN * 0 is NaN,
        # so a multiply could carry a non-finite stale row through.
        # The paged-cache store is FOLDED INTO the producing kernel (the
        # separate `run_paged_kv_token_update_fused` launch is gone): lane 0
        # stores the row it just computed straight to the page-table
        # destination, gated on the already-gated slot sentinel (the -1 rows
        # of `kv_primary_slot_indices` carry both the num_valid_tokens cutoff
        # and the row mask) and on `row_valid_mask`.
        _fused_rmsnorm_rope(
            buffers.new_compressed_kv,
            buffers.q_rope_4d,
            self.cos_table,
            self.sin_table,
            position_ids,
            attn.kv_a_layernorm.weight,
            attn.kv_lora_rank,
            attn.qk_rope_head_dim,
            eps=attn.kv_a_layernorm.eps,
            out=outputs.primary_k_tensor.view(batch_size, 1, -1),
            row_valid_mask=buffers.valid_mask,
            q_pe_src=q_rope_strided,
            cache_tensor=self.primary_blocked_k,
            page_table=self.primary_page_table,
            slot_indices=buffers.kv_primary_slot_indices,
            token_indices=token_indices,
            page_size_tokens=self.page_size,
        )

        if not self.all_short:
            # ``positions_expanded`` is step-level and already written (see
            # compute_step_statics); the broadcast used to be re-launched here
            # by every indexer layer from the same ``position_ids``.
            if self._q_b_wq_b_merged:
                # wq_b already ran inside the merged q_b GEMM above. Its output
                # is the trailing column slice of ``q_flat_merged``; the RoPE
                # epilogue reads it in place with the merged row stride, so no
                # gather (and no hidden ``reshape`` copy) is issued here.
                q_index_src = buffers.q_flat_indexer.unflatten(
                    -1, (indexer.index_n_heads, indexer.index_head_dim)
                )
                q_index_row_stride = q_index_src.stride(0)
            else:
                cuda_wq_b_proj_out(
                    q_a_normed,
                    self.wq_b_weights,
                    self.cuda_module,
                    buffers.q_x_fp8,
                    buffers.q_x_scale,
                    buffers.q_tma_desc,
                    buffers.q_flat_indexer,
                    num_valid_tokens=num_valid_tokens,
                )
                q_index_src = buffers.q_flat_indexer.view(
                    batch_size, indexer.index_n_heads, indexer.index_head_dim
                )
                # None = the original contiguous entry point, unchanged.
                q_index_row_stride = None
            rope_hadamard_q_out(
                q_index_src,
                self.cos_table,
                self.sin_table,
                buffers.positions_expanded.view(-1),
                buffers.q_index,
                out_fp8=buffers.q_index_fp8 if self.aux_is_page_split else None,
                apply_hadamard=self.aux_applies_hadamard,
                q_row_stride=q_index_row_stride,
            )
            # JOIN (scoring graphs). The scorer is the first main-stream
            # reader of the K path's writes: it scores the aux cache, whose
            # slot for this token the side stream just wrote, with the
            # side-stream ``head_gates``.
            k_path.join()
            self._score_and_topk(
                buffers,
                aux_slot_indices=buffers.safe_aux_slot_indices,
                head_gates=buffers.head_gates,
                cache_seqlens=buffers.safe_cache_seqlens,
                num_valid_tokens=num_valid_tokens,
                paged_mqa_prep_ready=paged_mqa_prep_ready,
            )
            if self.criticality_probe is not None:
                self.criticality_probe.mark("after_indexer", self.layer_idx)

        absorb_q_out(
            q_nope_strided,
            self.absorb_weights,
            buffers.absorbed_q,
            num_valid_tokens=num_valid_tokens,
        )
        if self.all_short:
            attn_out = self._run_all_short_fa3(buffers)
        else:
            transform_selected_positions_out(
                self.primary_page_table,
                buffers.safe_cache_seqlens,
                buffers.top_k_indices,
                buffers.selected_token_ids,
                buffers.selected_lengths,
                page_size=self.page_size,
                primary_slot_indices=buffers.safe_primary_slot_indices,
                num_valid_tokens=num_valid_tokens,
            )
            attn_out = self._run_selected_fa3(buffers)
        absorb_out_out(
            attn_out,
            self.absorb_weights,
            buffers.attn_heads,
            num_valid_tokens=num_valid_tokens,
        )
        attn_heads_flat = buffers.attn_heads.reshape(batch_size, attn.num_heads * attn.v_head_dim)
        if not self._sm120:
            attn_output_fp8, attn_output_scale = act_quant(
                attn_heads_flat,
                num_valid_tokens=num_valid_tokens,
                scale_tma_aligned=num_valid_tokens is not None,
            )
        if self._sm120:
            sm120_linear(
                attn_heads_flat, attn.o_proj.weight, self.wrapper.weight_dequant_scale['o_proj.weight_scale_inv'],
                out=outputs.attn_output,
            )
        else:
            w8a8_deepgemm(
                attn_output_fp8,
                attn_output_scale,
                attn.o_proj.weight,
                self.wrapper.weight_dequant_scale["o_proj.weight_scale_inv"],
                out=outputs.attn_output,
                num_valid_tokens=num_valid_tokens,
                expected_m=batch_size,
            )
        # The one load-bearing row mask in this segment. Everything above is
        # row-local or already row-gated, but `attn_output` leaves the segment
        # into the decoder layer's residual add and from there into the MoE
        # router, whose gate top-k and ragged dispatch DO mix rows: an invalid
        # row's stale activations would produce stale expert choices and inflate
        # the per-expert counts. It also covers the rows that are inside
        # num_valid_tokens but have no cache slot -- the masked GEMMs compute
        # those rows, so no num_valid_tokens gate zeroes them, and `valid_mask`
        # is what makes them inert.
        #
        # A layer-composed caller absorbs this mask into the residual add that
        # immediately consumes `attn_output` (one fused launch instead of two),
        # and then it is that caller's obligation to apply
        # `attn_output_row_mask`. The standalone per-layer DSA graph has no such
        # consumer inside the segment, so it masks here.
        if not attn_output_mask_deferred:
            outputs.attn_output.mul_(buffers.valid_rows_bf16.view(batch_size, 1))

        if self.all_short:
            # JOIN (all_short graphs). Nothing in this segment reads the K
            # path's writes -- there is no scorer -- so the side stream is
            # collected as late as possible: before the K outputs leave the
            # segment for the host KV staging, and before the caller may
            # recycle ``hidden_states``. Exactly one join per forward.
            k_path.join()

        graph_outputs = {
            "attn_output": outputs.attn_output.view(batch_size, 1, attn.hidden_size),
            "primary_k_tensor": outputs.primary_k_tensor,
            "indexer_k_tensor": outputs.indexer_k_tensor,
        }
        if outputs.indexer_k_scale is not None:
            graph_outputs["indexer_k_scale"] = outputs.indexer_k_scale
        return graph_outputs


def make_glm5_dsa_graph_segment_name(layer_idx: int) -> str:
    return f"glm5_layer_{layer_idx}_dsa_attn"


def make_glm5_full_dsa_graph_segment_name(layer_idx: int) -> str:
    return f"glm5_layer_{layer_idx}_full_dsa_attn"
