# ---------------------------------------------------------------------------- #
#  BatchGen                                                                     #
#  Copyright (c) 2025-2026 BatchGen Team                                        #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
# ---------------------------------------------------------------------------- #

"""Kimi-K3 Triton prewarm, run before the worker reports ready.

Triton compiles one binary per specialisation key of a ``@triton.jit``
function: the constexpr values, every argument's dtype, and per-argument
attributes (an int equal to 1 becomes a constant, an int or a pointer address
divisible by 16 carries the divisibility attribute, unless the kernel lists
the argument in ``do_not_specialize``). A served request that reaches a key no
earlier launch produced compiles inside the request, and fla's KDA kernels
alone have hundreds of reachable keys.

The prewarm drives the serving path's own Python entry points
(``kda_prefill_serving``, ``kda_decode_serving``, the module norms and
activations, the attention-residual mixer) over a table of shape classes, so
every key is produced by the same wrappers, views and kwargs that serving
uses. Replaying recorded ``triton.compile`` calls was rejected: the attribute
format is Triton-version specific and the replay would break on every Triton
or fla upgrade.

Parts:
  * ``KDA_PREFILL_SHAPES`` and the pure class model (``kda_call_classes``)
    that the CPU tests check the table against;
  * the compile recorder, the late-compile guard and the two-phase runner
    from ``batchgen_kernels.triton_prewarm``, bound here to the
    ``[K3_TRITON_WARMUP]`` log tag and ``debug_state.k3_triton_strict``;
  * ``prewarm_k3_triton_kernels``: phase 1 partitions the entries over the
    node-local attention-TP ranks, which share one Triton cache directory;
    after a barrier, phase 2 runs every entry on every rank, loading from
    that cache into each process's in-memory kernel cache;
  * on Kimi-K3.1 the DSA indexer's Triton and DeepGEMM entries
    (``dsa_prewarm``) join the same list, and ``arm_at_readiness`` arms the
    Triton guard for good and snapshots the DeepGEMM cache when the worker
    reports ready, so a later compile of either backend is reported.

Importable without Triton or fla: every GPU dependency is imported lazily.
"""

import logging
import math
import os
import time
from collections import Counter
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import torch

from batchgen_kernels import post_readiness, triton_prewarm as _core
from batchgen_kernels.triton_prewarm import (  # noqa: F401 - re-exported
    COMPILE_SECONDS,
    DISARMED,
    LOG,
    STRICT,
    CompileEvent,
    LateTritonCompileError,
    PhaseReport,
    PrewarmEntry,
    class_representatives,
    int_class,
    parse_hook_payload,
    partition,
)

logger = logging.getLogger(__name__)

LOG_TAG = "[K3_TRITON_WARMUP]"

# Server debug-state key that turns a late compile into an error.
STRICT_DEBUG_KEY = "k3_triton_strict"

# Row counts for kernels whose row count only sizes the launch grid. Two
# values guard against a row argument being added to one of them later.
ROW_COUNTS = (1, 17)

# ``num_bank_rows`` is a runtime int of the attention-residual kernels and is
# always below 16, so its classes are "== 1" and "other".
ATTN_RESIDUAL_BANK_ROWS = (1, 2)

# Width classes of the decode graph's static page table (max pages per
# sequence), which the paged KV write takes as a runtime int.
PAGE_TABLE_COLS = (16, 17)

# Page size when no paged-KV manager exists yet at prewarm time; the serving
# page sizes are powers of two from 16 up, so all share this int class.
DEFAULT_PAGE_SIZE_TOKENS = 64

# Tag of the DeepGEMM late-compile guard's lines.
DEEPGEMM_LOG_TAG = "[K3_DEEPGEMM_WARMUP]"


class K3PrewarmGeometryError(RuntimeError):
    """The live model disagrees with the config-derived prewarm shapes."""


# ============================================================================
#  Shape classes (pure)
# ============================================================================


@dataclass(frozen=True)
class KDAPrefillShape:
    """One packed prefill micro-batch through a single KDA layer.

    ``lengths`` holds one ``(a, b)`` pair per sequence, meaning
    ``a * segment_tokens + b`` tokens, so an entry that must cross the segment
    cap does so whichever cap the prefill mode selects. The fixed lengths
    assume a cap of at least 1,024 tokens. A smaller cap would segment
    them and change the class they witness.

    ``slot_offset`` > 0 hands the conv kernel a slot-id view that starts
    ``slot_offset`` int32 elements into its storage. That is the pointer
    alignment of a prefix-pool level's ``slots[row_start:row_end]`` slice;
    the plain packed path always passes a fresh, aligned tensor.
    """

    name: str
    lengths: Tuple[Tuple[int, int], ...]
    slot_offset: int = 0

    def resolve(self, segment_tokens: int) -> List[int]:
        lengths = [a * int(segment_tokens) + b for a, b in self.lengths]
        if not lengths or any(n <= 0 for n in lengths):
            raise ValueError(
                f"KDA prewarm shape {self.name} resolves to {lengths} at "
                f"segment_tokens={segment_tokens}"
            )
        return lengths


def _tokens(*counts: int) -> Tuple[Tuple[int, int], ...]:
    return tuple((0, int(count)) for count in counts)


def _over_cap(extra: int) -> Tuple[Tuple[int, int], ...]:
    return ((1, int(extra)),)


# These two witnesses also cover the persistent kernel's distinct single
# (cu_seqlens=None) and packed (int32 offsets) CuTe DSL specializations.
_KDA_SINGLE = KDAPrefillShape("t17", _tokens(17))
_KDA_PACKED = KDAPrefillShape("n2_t3", _tokens(1, 2))

# Every reachable (T, N, NT, varlen) integer class of a ``chunk_kda`` call, one
# witness each. T is the call's token count, N its sequence count, NT its total
# chunk count (sum of ceil(len / 64)); each is classed "1", "d16" (divisible by
# 16) or "any". A call is varlen whenever cu_seqlens is passed: always on the
# single-call path, and on a segment that overlaps more than one sequence. A
# segment inside one sequence is a batch-1 call whose N is not an argument
# ("-"). Extend the table, not the code, when the recorder reports a miss.
KDA_PREFILL_SHAPES = (
    # Single varlen call (total <= segment cap).        (T, N, NT)
    KDAPrefillShape("t1", _tokens(1)),                    # (1, 1, 1)
    _KDA_SINGLE,                                          # (any, 1, 1)
    KDAPrefillShape("t1000", _tokens(1000)),              # (any, 1, d16)
    KDAPrefillShape("t65", _tokens(65)),                  # (any, 1, any)
    KDAPrefillShape("t64", _tokens(64)),                  # (d16, 1, 1)
    KDAPrefillShape("t1024", _tokens(1024)),              # (d16, 1, d16)
    KDAPrefillShape("t128", _tokens(128)),                # (d16, 1, any)
    _KDA_PACKED,                                          # (any, any, any)
    KDAPrefillShape("n2_t961", _tokens(960, 1)),          # (any, any, d16)
    KDAPrefillShape("n2_t16", _tokens(8, 8)),             # (d16, any, any)
    KDAPrefillShape("n2_t1024", _tokens(960, 64)),        # (d16, any, d16)
    KDAPrefillShape("n16_t16", _tokens(*([1] * 16))),     # (d16, d16, d16)
    KDAPrefillShape("n16_t17", _tokens(*([1] * 15), 2)),  # (any, d16, d16)
    KDAPrefillShape("n16_t80", _tokens(*([1] * 15), 65)),  # (d16, d16, any)
    KDAPrefillShape("n16_t81", _tokens(*([1] * 15), 66)),  # (any, d16, any)
    # Segmented sweep: a cap-sized batch-1 call, then a batch-1 tail.
    KDAPrefillShape("cap_tail1", _over_cap(1)),           # tail (1, -, 1)
    KDAPrefillShape("cap_tail17", _over_cap(17)),         # tail (any, -, 1)
    KDAPrefillShape("cap_tail1000", _over_cap(1000)),     # tail (any, -, d16)
    KDAPrefillShape("cap_tail65", _over_cap(65)),         # tail (any, -, any)
    KDAPrefillShape("cap_tail64", _over_cap(64)),         # tail (d16, -, 1)
    KDAPrefillShape("cap_tail1024", _over_cap(1024)),     # tail (d16, -, d16)
    KDAPrefillShape("cap_tail128", _over_cap(128)),       # tail (d16, -, any)
    # Conv slot ids at a 4-byte offset (prefix-pool level slice).
    KDAPrefillShape("n2_slot_offset", _tokens(17, 65), slot_offset=1),
)


def kda_call_classes(lengths: Sequence[int], segment_tokens: int, plan_fn,
                     chunk_size: int = 64) -> List[Tuple[str, str, str, bool]]:
    """``(T, N, NT, varlen)`` classes of every ``chunk_kda`` call for one
    packed micro-batch, mirroring ``serving_modules._kda_chunk_segments``.

    ``plan_fn`` is ``serving_modules._kda_segment_plan``, passed in so the
    model is testable without the serving module's imports.
    """
    cu = [0]
    for n in lengths:
        cu.append(cu[-1] + int(n))
    total = cu[-1]
    if total <= segment_tokens:
        calls = [(total, list(lengths), True)]
    else:
        calls = []
        for start, end, lo, hi, bounds in plan_fn(cu, segment_tokens):
            seqs = [b - a for a, b in zip(bounds, bounds[1:])]
            calls.append((end - start, seqs, hi - lo > 1))
    classes = []
    for tokens, seqs, varlen in calls:
        chunks = sum(-(-int(n) // chunk_size) for n in seqs)
        classes.append((
            int_class(tokens),
            int_class(len(seqs)) if varlen else "-",
            int_class(chunks),
            varlen,
        ))
    return classes


def planned_kda_call_classes(shapes, segment_tokens: int, plan_fn,
                             chunk_size: int = 64) -> set:
    """Union of the call classes the shape table produces at this cap."""
    planned = set()
    for shape in shapes:
        planned.update(kda_call_classes(
            shape.resolve(segment_tokens), segment_tokens, plan_fn, chunk_size
        ))
    return planned


# ============================================================================
#  Compile recorder and late-compile guard, bound to K3
# ============================================================================


def strict_requested(debug) -> bool:
    """Whether a ``batchgen_debug`` dict sets ``k3_triton_strict``."""
    return _core.strict_requested(debug, (STRICT_DEBUG_KEY,))


def _batch_debug() -> dict:
    """The served batch's ``batchgen_debug``, through the class attribute
    that ``debug_state.kimi_decode_graph_mode`` is read from."""
    try:
        from .cuda_graph_segments import _debug_dict
    except ImportError:
        return {}
    return _debug_dict()


class LateCompileGuard(_core.LateCompileGuard):
    """``batchgen_kernels.triton_prewarm.LateCompileGuard`` whose defaults
    read the served batch's ``batchgen_debug`` and its ``k3_triton_strict``
    key."""

    def __init__(self, debug_source: Optional[Callable[[], dict]] = None,
                 strict_keys=(STRICT_DEBUG_KEY,)):
        super().__init__(debug_source=debug_source or _batch_debug,
                         strict_keys=strict_keys)


class TritonCompileRecorder(_core.TritonCompileRecorder):
    """``batchgen_kernels.triton_prewarm.TritonCompileRecorder`` whose
    defaults are the K3 guard, this module's logger and ``LOG_TAG``."""

    def __init__(self, guard: Optional[_core.LateCompileGuard] = None,
                 compile_seconds: float = COMPILE_SECONDS,
                 clock: Callable[[], float] = time.perf_counter,
                 log: Optional[logging.Logger] = None,
                 log_tag: str = LOG_TAG):
        super().__init__(guard=guard or LateCompileGuard(),
                         compile_seconds=compile_seconds, clock=clock,
                         log=log or logger, log_tag=log_tag)


def get_recorder() -> _core.TritonCompileRecorder:
    """The process-wide recorder (Triton's hooks are process-wide)."""
    return _core.get_recorder(
        log_tag=LOG_TAG, debug_source=_batch_debug,
        strict_keys=(STRICT_DEBUG_KEY,),
    )


def run_prewarm(entries, *, log_tag: str = LOG_TAG, **kwargs):
    """``batchgen_kernels.triton_prewarm.run_prewarm`` under ``LOG_TAG``."""
    return _core.run_prewarm(entries, log_tag=log_tag, **kwargs)


# ============================================================================
#  Prewarm entries
# ============================================================================


def _scratch_kda_state(template, num_slots: int):
    """Use the live slot strides and null-row convention on private storage."""
    channels, history = template.conv_q.shape[1:]
    layout = getattr(template, "recurrent_layout", "kv")
    if layout == "vk":
        conv = template.conv_q.new_zeros((num_slots + 1, history, 3 * channels)).transpose(1, 2)
    else:
        conv = template.conv_q.new_zeros((num_slots + 1, 3 * channels, history))
    recurrent = template.recurrent_pool.new_zeros(
        (num_slots + 1, *template.recurrent_pool.shape[1:])
    )
    q, k, v = conv[1:].split(channels, dim=1)
    from .wrappers import KDALayerState

    return KDALayerState(
        None, q, k, v, recurrent[1:], conv, recurrent,
        recurrent_layout=layout,
    )


def _run_kda_prefill(module, template, shape: KDAPrefillShape,
                     segment_tokens: int) -> None:
    weight = module.q_proj.weight
    device, dtype = weight.device, weight.dtype
    lengths = shape.resolve(segment_tokens)
    num_slots = shape.slot_offset + len(lengths)
    state = _scratch_kda_state(template, num_slots)
    cu = [0]
    for n in lengths:
        cu.append(cu[-1] + n)
    # int32 cu_seqlens and bool has_initial_state, as the worker builds them.
    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=device)
    slot_ids = torch.arange(
        num_slots, dtype=torch.int32, device=device
    )[shape.slot_offset:]
    has_initial_state = torch.zeros(num_slots, dtype=torch.bool, device=device)[shape.slot_offset:]
    hidden = torch.zeros(cu[-1], weight.shape[1], dtype=dtype, device=device)
    module.kda_prefill_serving(
        hidden, cu_seqlens, slot_ids, has_initial_state, state,
        segment_tokens=segment_tokens, reduce_output=False,
    )


def _run_kda_decode(module, template, rows: int) -> None:
    weight = module.q_proj.weight
    state = _scratch_kda_state(template, rows)
    state.cur_decode_slots = torch.arange(
        rows, dtype=torch.int32, device=weight.device
    )
    state.cur_decode_slots_plus1 = state.cur_decode_slots + 1
    hidden = torch.zeros(rows, 1, weight.shape[1], dtype=weight.dtype,
                         device=weight.device)
    module.kda_decode_serving(hidden, state, reduce_output=False)


# FLA's L2 norm and gated norm both size NB as ceil(tokens * heads / this).
# Prefill uses the former for Q and K. Decode can still reach the latter.
O_NORM_ROWS_PER_BLOCK = 2048 * 32


@dataclass(frozen=True)
class GatedNormSite:
    """A gated norm's per-head width and local heads per token."""

    name: str
    width: int
    rows_per_token: int


def gated_norm_sites(config, attn_tp_size: int) -> List[GatedNormSite]:
    """The KDA output norm is shared across the local attention heads."""
    if not getattr(config, "linear_attn_config", None):
        return []
    heads = int(config.kda_num_heads)
    tp = int(attn_tp_size)
    if tp < 1 or heads % tp:
        raise K3PrewarmGeometryError(
            f"{heads} KDA heads do not shard over attention TP {tp}"
        )
    return [GatedNormSite("kda_o_norm", int(config.kda_head_dim), heads // tp)]


def o_norm_minimal_token_counts(heads: int) -> List[int]:
    """Cover a single token and both reachable flattened row alignments."""
    heads = int(heads)
    aligned = 16 // math.gcd(heads, 16)
    return sorted({1, aligned, aligned + 1})


def o_norm_token_counts(heads: int, max_tokens: int) -> List[int]:
    """Token counts that reach every o_norm block count up to
    ``max_tokens``, each with a row count divisible by 16 and one that is not."""
    max_blocks = -(-int(max_tokens) * int(heads) // O_NORM_ROWS_PER_BLOCK)
    counts = []
    for blocks in range(1, max_blocks + 1):
        tokens = min(blocks * O_NORM_ROWS_PER_BLOCK // heads, int(max_tokens))
        wanted = {True, False}
        while wanted and tokens >= 1 and (
                (blocks - 1) * O_NORM_ROWS_PER_BLOCK < tokens * heads):
            aligned = (tokens * heads) % 16 == 0
            if aligned in wanted:
                wanted.discard(aligned)
                counts.append(tokens)
            tokens -= 1
    return sorted(counts)


def _other_kda_modules(model, config, first_index):
    # Capture the live phase's modules now. By the time the entries run,
    # the wrappers may already have been rebound to the decode shards.
    modules = []
    for i in range(first_index + 1, int(config.num_hidden_layers)):
        if config.is_kda_layer(i):
            wrapper = model.model.layers[i].self_attn
            modules.append(getattr(wrapper, "module", wrapper))
    return tuple(modules)


def _run_kda_qkv_conv(module, template, other_modules):
    from .serving_modules import _conv_weights, _kda_prefill_qkv, _kda_project

    # One layer exercises all launch keys, but each layer owns distinct
    # FP32 checkpoint filters. Populate every cast before the first wave.
    for layer in other_modules:
        for conv in (layer.q_conv1d, layer.k_conv1d, layer.v_conv1d):
            _conv_weights(conv, layer.q_proj.weight.dtype)
    weight = module.q_proj.weight
    hidden = weight.new_zeros((17, weight.shape[1]))
    q, k, v, *_ = _kda_project(module, hidden)
    filters = tuple(_conv_weights(conv, q.dtype) for conv in (
        module.q_conv1d, module.k_conv1d, module.v_conv1d
    ))
    state = _scratch_kda_state(template, 2)
    cu = torch.tensor([0, 1, 17], dtype=torch.int32, device=q.device)
    slots = torch.arange(2, dtype=torch.int32, device=q.device)
    # The bool and int32 pointers have different alignment classes when
    # sliced by a prefix-pool level. Offset four aligns only the slot ids.
    _kda_prefill_qkv(q, k, v, filters, state, cu, slots, None)
    for offset in (0, 1, 4):
        ids = slots.new_zeros(2 + offset)[offset:]
        ids.copy_(slots)
        init = torch.ones(2 + offset, device=q.device, dtype=torch.bool)[offset:]
        _kda_prefill_qkv(q, k, v, filters, state, cu, ids, init)


def _run_strided_o_norm(module):
    from .serving_modules import _kda_project, _strided_gated_rmsnorm

    weight = module.q_proj.weight
    # Use the real projection for the padded slab stride and gate offset.
    *_, z = _kda_project(module, weight.new_zeros((17, weight.shape[1])))
    o = z.new_zeros(z.shape)
    _strided_gated_rmsnorm(module, o, z, out=o)


def _run_kda_l2norm(module, counts):
    from fla.modules.l2norm import l2norm_fwd

    # FLA flattens token and head axes and specializes on NB even when
    # the chunk kernel only specializes on the integer class of T.
    x = module.q_proj.weight.new_zeros((1, max(counts), module.num_heads, module.head_dim))
    for tokens in counts:
        l2norm_fwd(x[:, :tokens])


def kda_prefill_entries(module, template, segment_tokens: int,
                        shapes=KDA_PREFILL_SHAPES, *, other_modules=()) -> List[PrewarmEntry]:
    from .serving_modules import _KDA_CHUNK_SIZE, _flashinfer_kda_prefill_backend

    heads = int(module.num_heads)
    weight = module.q_proj.weight
    entries = [
        PrewarmEntry(f"kda_qkv_conv/h{heads}",
                     partial(_run_kda_qkv_conv, module, template, other_modules), required=True),
        PrewarmEntry(f"kda_o_norm/strided/h{heads}", partial(_run_strided_o_norm, module),
                     required=True),
    ]
    flashinfer = _flashinfer_kda_prefill_backend(weight.device) is not None
    if flashinfer:
        # Exercise the real projection, state layout and dispatch on each
        # rank, even with a reduced Triton shape inventory. Keep the other
        # shapes for the surrounding convolution and norm kernels.
        # FlashInfer 0.7.3 specializes on full 32-token chunks and on
        # inter-CTA state handoff. Equal long chains just over one per SM
        # trigger splitting. Keep each witness in one call even at TP8.
        sms = torch.cuda.get_device_properties(weight.device).multi_processor_count
        kernel_heads = (heads + 7) // 8 * 8
        chains = sms // kernel_heads + 1
        witnesses = (
            _KDA_SINGLE, _KDA_PACKED,
            KDAPrefillShape("flashinfer_single_full", _tokens(32)),
            KDAPrefillShape("flashinfer_packed_full", _tokens(32, 32)),
            KDAPrefillShape("flashinfer_split_full", _tokens(*([1024] * chains))),
            KDAPrefillShape("flashinfer_split_tail", _tokens(*([1023] * chains))),
        )
        for shape in witnesses:
            cap = sum(shape.resolve(segment_tokens))
            entries.append(PrewarmEntry(
                f"kda_prefill/{shape.name}",
                partial(_run_kda_prefill, module, template, shape, cap), required=True,
            ))
        shapes = [shape for shape in shapes if shape not in witnesses]
    else:
        counts = sorted(set(o_norm_minimal_token_counts(heads))
                        | set(o_norm_token_counts(heads, segment_tokens)))
        # Emit one entry per L2-norm token count so multi-rank prewarm shards
        # the NB autotune sweep evenly across all ranks instead of stranding one
        # rank at the collective barrier for >600s on a cold Triton cache.
        entries.extend(
            PrewarmEntry(
                f"kda_l2norm/h{heads}/t{int(tokens)}",
                partial(_run_kda_l2norm, module, (int(tokens),)),
                required=True,
            )
            for tokens in counts
        )
    # A 16-chunk segment witnesses the same T, NT and tail classes as any
    # serving cap aligned to 16 chunks. Avoid seven full-width 64K sweeps
    # and their stitched outputs at startup. L2 norm's NB keys are above.
    witness_cap = min(int(segment_tokens), 16 * _KDA_CHUNK_SIZE)
    entries.extend(
        PrewarmEntry(
            f"kda_prefill/{shape.name}",
            partial(_run_kda_prefill, module, template, shape, witness_cap),
            required=True,
        )
        for shape in shapes
    )
    if not flashinfer:
        entries.extend(beta_sigmoid_entries(heads, weight.dtype, weight.device))
    return entries


def kda_decode_entries(module, template, buckets) -> List[PrewarmEntry]:
    return [
        PrewarmEntry(f"kda_decode/b{int(rows)}",
                     partial(_run_kda_decode, module, template, int(rows)),
                     required=getattr(template, "recurrent_layout", "kv") == "vk")
        for rows in sorted({int(b) for b in buckets if int(b) > 0})
    ]


def _run_attn_residual(proj, norm, bank_rows: int, ln_module=None) -> None:
    from .attn_residual_triton import (
        mix_attn_residual_rmsnorm_add_triton,
        mix_attn_residual_rmsnorm_gathered_add_triton,
        mix_attn_residual_rmsnorm_triton,
        mix_attn_residual_triton,
    )

    weight = proj.weight
    hidden = weight.shape[1]
    device = weight.device
    dtype = weight.dtype
    prefix = torch.zeros((1, hidden), dtype=dtype, device=device)
    full_bank = torch.zeros((1, bank_rows + 1, hidden), dtype=dtype, device=device)
    bank = full_bank[:, :bank_rows]
    mix_attn_residual_triton(prefix, bank, proj, norm)
    if ln_module is not None:
        ln_w = getattr(ln_module, "weight", None)
        ln_eps = getattr(ln_module, "variance_epsilon", getattr(ln_module, "eps", 1e-6))
        if isinstance(ln_w, torch.Tensor):
            eps_f = float(ln_eps)
            mix_attn_residual_rmsnorm_triton(
                prefix, bank, proj, norm, ln_w, eps_f
            )
            add_src = torch.zeros((1, hidden), dtype=dtype, device=device)
            idx = torch.zeros((1,), dtype=torch.int64, device=device)
            valid = torch.ones((1,), dtype=torch.int32, device=device)
            mix_attn_residual_rmsnorm_add_triton(
                prefix, add_src, bank, proj, norm, ln_w, eps_f,
                write_prefix_out=True,
            )
            mix_attn_residual_rmsnorm_add_triton(
                prefix, add_src, bank, proj, norm, ln_w, eps_f,
                prefix_out=full_bank[:, bank_rows],
                write_prefix_out=True,
            )
            mix_attn_residual_rmsnorm_add_triton(
                prefix, add_src, bank, proj, norm, ln_w, eps_f,
                write_prefix_out=False,
            )
            mix_attn_residual_rmsnorm_gathered_add_triton(
                prefix, add_src, idx, valid, bank, proj, norm, ln_w, eps_f,
                write_prefix_out=True,
            )
            mix_attn_residual_rmsnorm_gathered_add_triton(
                prefix, add_src, idx, valid, bank, proj, norm, ln_w, eps_f,
                prefix_out=full_bank[:, bank_rows],
                write_prefix_out=True,
            )
            mix_attn_residual_rmsnorm_gathered_add_triton(
                prefix, add_src, idx, valid, bank, proj, norm, ln_w, eps_f,
                write_prefix_out=False,
            )


def attn_residual_entries(model) -> List[PrewarmEntry]:
    layers = getattr(getattr(model, "model", None), "layers", None)
    if not layers:
        return []
    proj = getattr(layers[0], "self_attention_res_proj", None)
    norm = getattr(layers[0], "self_attention_res_norm", None)
    if proj is None or norm is None:
        return []
    ln_module = getattr(layers[0], "input_layernorm", None)
    block_size = getattr(layers[0], "attn_res_block_size", None)
    if block_size:
        from .block_residual import num_block_residual_columns
        max_cols = num_block_residual_columns(len(layers), int(block_size))
        bank_rows_list = tuple(range(1, max_cols + 1))
    else:
        bank_rows_list = ATTN_RESIDUAL_BANK_ROWS
    return [
        PrewarmEntry(f"attn_residual/rows{rows}",
                     partial(_run_attn_residual, proj, norm, rows, ln_module))
        for rows in bank_rows_list
    ]


def _run_rows(fn, width: int, dtype, device) -> None:
    for rows in ROW_COUNTS:
        fn(torch.zeros(rows, width, dtype=dtype, device=device))


def _run_situ_strided_fp32_to_bf16(
    width: int, beta: float, linear_beta, total_cols: int, offset: int,
    out_dtype, device,
) -> None:
    from .situ_triton import situ_and_mul_triton, situ_triton_available

    if not situ_triton_available():
        return
    for rows in ROW_COUNTS:
        slab = torch.zeros((rows, total_cols), dtype=torch.float32, device=device)
        out = torch.empty((rows, width), dtype=out_dtype, device=device)
        situ_and_mul_triton(slab[:, offset : offset + 2 * width], beta, linear_beta, out=out)


def _run_situ_gated(situ_gated, n: int, dtype, device) -> None:
    for rows in ROW_COUNTS:
        gate_up = torch.zeros(rows, 2 * n, dtype=dtype, device=device)
        out = torch.empty(rows, n, dtype=dtype, device=device)
        situ_gated(gate_up, out)


def _run_moe_dispatch_pack(
    latent_size: int, top_k: int, num_experts: int, device
) -> None:
    from .moe_dispatch_pack_triton import (
        pack_moe_dispatch_triton,
        supports_moe_dispatch_pack,
        unpack_moe_dispatch_triton,
    )

    tp_size = 8
    world_size = 8
    if not supports_moe_dispatch_pack(latent_size, top_k, tp_size, world_size):
        return
    lt = 2
    gt = world_size * lt
    latent_cols = latent_size // tp_size
    packed_cols = latent_size // 2 + 2 * top_k
    fused_f32 = torch.zeros(
        (gt, num_experts + latent_cols), dtype=torch.float32, device=device
    )[:, num_experts:]
    x_bf16 = torch.zeros((lt, latent_size), dtype=torch.bfloat16, device=device)
    idx = torch.zeros((lt, top_k), dtype=torch.int32, device=device)
    w = torch.zeros((lt, top_k), dtype=torch.float32, device=device)
    packed_in = torch.empty((lt, packed_cols), dtype=torch.float32, device=device)
    packed_out = torch.zeros((gt, packed_cols), dtype=torch.float32, device=device)
    all_lat = torch.empty((gt, latent_size), dtype=torch.bfloat16, device=device)
    all_idx = torch.empty((gt, top_k), dtype=torch.int32, device=device)
    all_w = torch.empty((gt, top_k), dtype=torch.float32, device=device)
    pack_moe_dispatch_triton(
        fused_f32, idx, w, packed_in,
        latent_size=latent_size, top_k=top_k, tp_size=tp_size,
        from_fused_sharded=True,
    )
    pack_moe_dispatch_triton(
        x_bf16, idx, w, packed_in,
        latent_size=latent_size, top_k=top_k, tp_size=tp_size,
        from_fused_sharded=False,
    )
    for sharded in (True, False):
        unpack_moe_dispatch_triton(
            packed_out, all_lat, all_idx, all_w,
            local_tokens=lt, world_size=world_size, tp_size=tp_size,
            latent_size=latent_size, top_k=top_k, latent_sharded=sharded,
        )


def _run_row_gathers(hidden: int, dtype, device) -> None:
    from .row_gather_triton import add_gathered_rows_masked, gather_rows_masked

    for rows in ROW_COUNTS:
        src = torch.zeros(rows, hidden, dtype=dtype, device=device)
        idx = torch.arange(rows, dtype=torch.long, device=device)
        valid = torch.ones(rows, dtype=torch.int32, device=device)
        gather_rows_masked(src, idx, valid)
        add_gathered_rows_masked(src, src, idx, valid)


def _run_beta_sigmoid(heads: int, dtype, device) -> None:
    from fla.ops.common.gate import fused_beta_sigmoid_fwd

    # KDA prefill applies the beta sigmoid to ``beta[lo:hi]`` of a contiguous
    # (tokens, heads) tensor, so the input address is 16-byte aligned only for
    # some level offsets ``lo``; the element count is tokens * heads.
    for element_offset in (0, 1):
        for tokens in (1, 16):
            count = tokens * heads
            storage = torch.zeros(count + element_offset, dtype=dtype,
                                  device=device)
            fused_beta_sigmoid_fwd(storage[element_offset:])


def beta_sigmoid_entries(heads: int, dtype, device) -> List[PrewarmEntry]:
    return [PrewarmEntry(
        f"beta_sigmoid/h{int(heads)}",
        partial(_run_beta_sigmoid, int(heads), dtype, device),
        required=True,
    )]


def _run_marlin_dequant(dequant_marlin_bf16, device) -> None:
    # Marlin packs K in 16-row blocks and N in 64-column tiles, so every
    # routed weight has N and K divisible by 16: a single key.
    n, k = 64, 32
    qw = torch.zeros(k // 16, n * 2, dtype=torch.int32, device=device)
    scales = torch.full((k // 32, n), 127, dtype=torch.uint8, device=device)
    out = torch.empty(n, k, dtype=torch.bfloat16, device=device)
    dequant_marlin_bf16(qw, scales, out)


def _run_mla_kv_write(update, elements: int, page_size: int, rows_list,
                      dtype, device) -> None:
    """The decode graph's paged write of each new MLA latent, captured with
    ``num_valid_tokens``; the eager fused write passes none."""
    for rows in rows_list:
        tokens = torch.zeros(rows, elements, dtype=dtype, device=device)
        index = torch.zeros(rows, dtype=torch.int32, device=device)
        valid = torch.full((1,), rows, dtype=torch.int32, device=device)
        for cols in PAGE_TABLE_COLS:
            cache = torch.zeros(1, page_size, elements, dtype=dtype,
                                device=device)
            page_table = torch.zeros(rows, cols, dtype=torch.int32,
                                     device=device)
            for num_valid in (valid, None):
                update(
                    k_cache=cache, k_tokens=tokens, page_table=page_table,
                    slot_indices=index, token_indices=index,
                    page_size_tokens=page_size, num_valid_tokens=num_valid,
                )


def _page_size_tokens() -> int:
    from batchgen.models.wrappers import AttnWrapperBase

    manager = AttnWrapperBase.current_phase_state().gpu_paged_kv_manager
    size = getattr(getattr(manager, "config", None), "page_size_tokens", None)
    return int(size) if size else DEFAULT_PAGE_SIZE_TOKENS


def mla_kv_write_entries(model, config, decode_buckets,
                         device) -> List[PrewarmEntry]:
    mla_index = next(
        (i for i in range(int(config.num_hidden_layers))
         if not config.is_kda_layer(i)),
        None,
    )
    if mla_index is None:
        return []
    wrapper = model.model.layers[mla_index].self_attn
    attn = getattr(wrapper, "module", wrapper)
    weight = getattr(getattr(attn, "kv_a_proj_with_mqa", None), "weight",
                     None)
    rank = getattr(attn, "kv_lora_rank", None)
    rope = getattr(attn, "qk_rope_head_dim", None)
    if not _resident(weight) or rank is None or rope is None:
        return []
    try:
        from batchgen_kernels.triton.kv_cache import (
            run_paged_kv_token_update_fused,
        )
    except ImportError as exc:
        logger.debug("%s MLA KV write not prewarmed: %s", LOG_TAG, exc)
        return []
    rows_list = class_representatives(decode_buckets)
    elements = int(rank) + int(rope)
    return [PrewarmEntry(
        f"mla_kv_write/e{elements}",
        partial(_run_mla_kv_write, run_paged_kv_token_update_fused, elements,
                _page_size_tokens(), rows_list, weight.dtype, device),
    )]


def _resident(weight) -> bool:
    return weight is not None and not weight.is_meta and weight.numel() > 0


def row_kernel_entries(model, config, act_dtype, device) -> List[PrewarmEntry]:
    """Norms, SiTU activations and decode row gathers: one launch-grid-only
    row axis each, so one entry per distinct width suffices."""
    from .model import KimiMLP, KimiRMSNorm, SituAndMul

    norms = {}
    situs = {}
    for module in model.modules():
        if isinstance(module, KimiRMSNorm):
            weight = module.weight
            # The Triton norm runs only when the activation dtype matches.
            if _resident(weight) and weight.dtype == act_dtype:
                norms.setdefault(int(weight.shape[0]), module)
        elif isinstance(module, KimiMLP) and isinstance(
            module.act_fn, SituAndMul
        ):
            weight = module.gate_proj.weight
            if _resident(weight):
                key = (int(weight.shape[0]),
                       module.act_fn.linear_beta is not None)
                situs.setdefault(key, module.act_fn)

    entries = [
        PrewarmEntry(f"rmsnorm/h{hidden}",
                     partial(_run_rows, norm, hidden, act_dtype, device))
        for hidden, norm in sorted(norms.items())
    ]
    entries.extend(
        PrewarmEntry(
            f"situ/d{width}" + ("_lb" if linear_beta else ""),
            partial(_run_rows, act, 2 * width, act_dtype, device),
        )
        for (width, linear_beta), act in sorted(situs.items())
    )
    latent_size_cfg = int(getattr(config, "routed_expert_hidden_size", 0) or 0)
    if latent_size_cfg in norms and act_dtype == torch.bfloat16:
        cast_norm = norms[latent_size_cfg].cast_rmsnorm_bf16
        entries.append(PrewarmEntry(
            f"cast_rmsnorm/h{latent_size_cfg}",
            partial(_run_rows, cast_norm, latent_size_cfg, torch.float32, device),
            required=True,
        ))
    num_experts_cfg = int(getattr(config, "num_routed_experts", 0) or 0)
    if latent_size_cfg > 0 and num_experts_cfg > 0:
        for (width, linear_beta), act in sorted(situs.items()):
            offset = num_experts_cfg + latent_size_cfg
            total_cols = offset + 2 * width
            entries.append(PrewarmEntry(
                f"situ_fp32_bf16/d{width}" + ("_lb" if linear_beta else ""),
                partial(
                    _run_situ_strided_fp32_to_bf16,
                    width,
                    float(act.beta),
                    act.linear_beta,
                    total_cols,
                    offset,
                    act_dtype,
                    device,
                ),
            ))

    routed = getattr(config, "moe_intermediate_size", None)
    if routed and getattr(config, "routed_expert_hidden_size", None):
        try:
            from batchgen.models.moonshotai.kimi_linear.k3.k3_prefill_dequant_once import (
                dequant_marlin_bf16,
                situ_gated,
            )
        except ImportError as exc:
            logger.debug("%s dequant-once prefill not prewarmed: %s",
                         LOG_TAG, exc)
        else:
            entries.append(PrewarmEntry(
                f"situ_gated/n{int(routed)}",
                partial(_run_situ_gated, situ_gated, int(routed), act_dtype,
                        device),
            ))
            entries.append(PrewarmEntry(
                "marlin_dequant",
                partial(_run_marlin_dequant, dequant_marlin_bf16, device),
            ))

    from .row_gather_triton import row_gather_triton_available

    hidden_size = int(getattr(config, "hidden_size", 0) or 0)
    if hidden_size > 0 and row_gather_triton_available():
        entries.append(PrewarmEntry(
            f"row_gather/h{hidden_size}",
            partial(_run_row_gathers, hidden_size, act_dtype, device),
        ))
    latent_size = int(getattr(config, "routed_expert_hidden_size", 0) or 0)
    top_k = int(getattr(config, "num_experts_per_tok", 0) or 0)
    num_experts = int(getattr(config, "num_routed_experts", 0) or 0)
    if latent_size > 0 and top_k > 0 and num_experts > 0:
        from .moe_dispatch_pack_triton import moe_dispatch_pack_triton_available

        if moe_dispatch_pack_triton_available():
            entries.append(PrewarmEntry(
                f"moe_dispatch_pack/l{latent_size}_k{top_k}",
                partial(
                    _run_moe_dispatch_pack,
                    latent_size, top_k, num_experts, device,
                ),
            ))
    return entries


def _check_o_norm_site(module, sites) -> None:
    """The live KDA module must normalise the config-derived width over the
    config-derived heads, or the o_norm entries would warm another key."""
    site = next((s for s in sites if s.name == "kda_o_norm"), None)
    if site is None:
        return
    live = (int(module.head_dim), int(module.num_heads))
    if live != (site.width, site.rows_per_token):
        raise K3PrewarmGeometryError(
            f"KDA o_norm: the live module normalises width {live[0]} over "
            f"{live[1]} heads, the config gives width {site.width} over "
            f"{site.rows_per_token} heads per attention-TP rank"
        )


def _run_dsa_prefill_gate(config, device):
    from .dsa_sparse_prefill import _gate_output

    width = config.num_attention_heads * config.v_head_dim
    x = torch.zeros(17, width, dtype=torch.bfloat16, device=device)
    _gate_output(x, torch.zeros_like(x))


def dsa_prewarm_entries(config, dsa_deployment, device) -> List[PrewarmEntry]:
    """Kimi-K3.1's DSA indexer entries (``dsa_prewarm``); none for K3."""
    dsa = getattr(config, "dsa", None)
    if dsa is None or dsa() is None:
        return []
    from batchgen.models.moonshotai.kimi_linear import dsa_prewarm

    if dsa_deployment is None:
        raise dsa_prewarm.KimiDsaPrewarmError(
            "Kimi-K3.1 prewarm needs the decode deployment (page size, "
            "context bound, decode row cap) to plan the DSA kernel keys"
        )
    shapes = dsa_prewarm.KimiDsaPrewarmShapes.from_config(
        config,
        page_size=dsa_deployment.page_size,
        max_model_len=dsa_deployment.max_model_len,
        max_decode_rows=dsa_deployment.max_decode_rows,
        selected_counts=dsa_deployment.selected_counts,
    )
    entries = dsa_prewarm.dsa_entries(shapes, device)

    def _run_dsa_fused_triton():
        from batchgen_kernels.attention.dsa.selected_page_table import (
            transform_selected_positions_out,
        )

        from .kv_layout import (
            MLA_KV_FP8_TOKEN_BYTES,
            MLA_LATENT_DIM,
            fuse_q_fp8_and_head_gates_triton,
            fused_sigmoid_mul_triton,
            rmsnorm_pack_fp8_kv_and_write_paged_triton,
            use_flat_fp8_primary_kv,
        )
        from .rmsnorm_triton import triton_rmsnorm, triton_rmsnorm_available

        q_lora = int(getattr(config, "q_lora_rank", 1536) or 1536)
        n_heads = int(shapes.index_n_heads)
        h_dim = int(shapes.index_head_dim)
        q_idx_dim = n_heads * h_dim
        ln_w = torch.ones(512, dtype=torch.bfloat16, device=device)
        qa_ln_w = torch.ones(q_lora, dtype=torch.bfloat16, device=device)
        flat = use_flat_fp8_primary_kv(sm_major=torch.cuda.get_device_capability(device)[0])
        kv_width = MLA_LATENT_DIM if flat else MLA_KV_FP8_TOKEN_BYTES
        kv_dtype = torch.float8_e4m3fn if flat else torch.uint8
        k_cache = torch.zeros(
            2, int(dsa_deployment.page_size), 1, kv_width,
            dtype=kv_dtype, device=device,
        )
        slab_cols = q_lora + MLA_LATENT_DIM + 1536 + h_dim + n_heads
        slab_cols = ((slab_cols + 15) // 16) * 16
        for rows in ROW_COUNTS:
            slab = torch.zeros(rows, slab_cols, dtype=torch.bfloat16, device=device)
            if triton_rmsnorm_available():
                triton_rmsnorm(slab[:, :q_lora], qa_ln_w, 1e-6)
            raw_kv = slab[:, q_lora : q_lora + MLA_LATENT_DIM]
            k_out = torch.empty(
                rows, 1, 1, kv_width, dtype=kv_dtype, device=device
            )
            pt = torch.zeros(rows, 16, dtype=torch.int32, device=device)
            slots = torch.arange(rows, dtype=torch.int32, device=device)
            toks = torch.zeros(rows, dtype=torch.int32, device=device)
            nv = torch.tensor([rows], dtype=torch.int32, device=device)
            # Eager writes omit the graph's valid-row count. Table strides
            # specialize at 1, at multiples of 16, and at other integers.
            for table_width in (1, 2, 16):
                write_table = torch.zeros(rows, table_width, dtype=torch.int32, device=device)
                for valid_tokens in (nv, None):
                    rmsnorm_pack_fp8_kv_and_write_paged_triton(
                        raw_kv, ln_w, 1e-6,
                        k_cache=k_cache, page_table=write_table, slot_indices=slots,
                        token_indices=toks, page_size_tokens=int(dsa_deployment.page_size),
                        num_valid_tokens=valid_tokens, k_out=k_out,
                    )
            q_slab = torch.zeros(rows, 2304 + q_idx_dim, dtype=torch.bfloat16, device=device)
            q_idx_raw = q_slab[:, 2304 : 2304 + q_idx_dim]
            wp_off = q_lora + MLA_LATENT_DIM + 1536 + h_dim
            wp_raw = slab[:, wp_off : wp_off + n_heads]
            q_fp8 = torch.empty(
                rows, 1, n_heads, h_dim,
                dtype=torch.float8_e4m3fn, device=device,
            )
            gates = torch.empty(
                rows, n_heads, dtype=torch.float32, device=device
            )
            fuse_q_fp8_and_head_gates_triton(
                q_idx_raw, wp_raw,
                num_heads=n_heads,
                head_dim=h_dim,
                gate_scale=1.0 / 64.0,
                q_fp8_out=q_fp8, head_gates_out=gates,
            )
            g_off = q_lora + MLA_LATENT_DIM
            g_raw = slab[:, g_off : g_off + 1536]
            attn_o = torch.zeros(rows, 1536, dtype=torch.bfloat16, device=device)
            fused_sigmoid_mul_triton(attn_o, g_raw)
            seqlens = torch.ones(rows, dtype=torch.int32, device=device)
            topk_idx = torch.zeros(
                rows, int(shapes.index_topk), dtype=torch.int32, device=device
            )
            phys = torch.empty_like(topk_idx)
            lens = torch.empty(rows, dtype=torch.int32, device=device)
            transform_selected_positions_out(
                pt, seqlens, topk_idx, phys, lens,
                page_size=int(dsa_deployment.page_size),
                num_valid_tokens=nv, selection_seqlens=seqlens,
                clamp_long_indices=True,
            )

    entries.append(PrewarmEntry(
        "dsa_prefill_sigmoid_mul",
        partial(_run_dsa_prefill_gate, config, device),
        required=True,
    ))
    entries.append(PrewarmEntry("dsa_fused_decode_triton", _run_dsa_fused_triton))
    return entries


def dp8_prefill_entries(model, config, buckets):
    """Capture full-width prefill sites before restoring TP8 for decode warmup.

    MLA writes use the same latent width and DSA uses the same replicated
    indexer for both phases. The common inventory covers the indexer once.
    """
    from .serving_modules import _kda_chunk_segment_tokens
    from .wrappers import KimiLinearKDAWrapper

    idx = next(i for i in range(config.num_hidden_layers) if config.is_kda_layer(i))
    module = model.model.layers[idx].self_attn.module
    template = KimiLinearKDAWrapper.layer_pools[idx]
    _check_o_norm_site(module, gated_norm_sites(config, 1))
    cap = _kda_chunk_segment_tokens(module.num_heads, module.head_dim)
    weight = module.q_proj.weight
    entries = kda_prefill_entries(
        module, template, cap, other_modules=_other_kda_modules(model, config, idx),
    )
    entries.extend(row_kernel_entries(model, config, weight.dtype, weight.device))
    entries.extend(mla_kv_write_entries(model, config, buckets, weight.device))
    return [PrewarmEntry(f"dp8/{e.name}", e.run, required=True) for e in entries]


def build_prewarm_entries(model, config, decode_buckets,
                          attn_tp_size: Optional[int] = None,
                          dsa_deployment=None) -> List[PrewarmEntry]:
    """The deterministic entry list; identical on every rank of a node.

    ``attn_tp_size`` checks the live KDA module against ``gated_norm_sites``.
    ``dsa_deployment`` (``dsa_prewarm.KimiDsaDeployment``) is required on
    Kimi-K3.1. The strided output norm uses T only in its launch grid.
    """
    from .serving_modules import _kda_chunk_segment_tokens
    from .wrappers import KimiLinearKDAWrapper

    entries: List[PrewarmEntry] = []
    act_dtype = torch.bfloat16
    device = None
    kda_index = next(
        (i for i in range(int(config.num_hidden_layers))
         if config.is_kda_layer(i)),
        None,
    )
    if kda_index is not None:
        wrapper = model.model.layers[kda_index].self_attn
        module = getattr(wrapper, "module", wrapper)
        weight = getattr(getattr(module, "q_proj", None), "weight", None)
        template = KimiLinearKDAWrapper.layer_pools.get(kda_index)
        if template is None or not _resident(weight):
            if getattr(template, "recurrent_layout", "kv") == "vk":
                raise RuntimeError("vk KDA prewarm requires resident projection weights")
            logger.warning(
                "%s KDA layer %d has no resident weights or state pools; "
                "KDA kernels are not prewarmed", LOG_TAG, kda_index,
            )
        else:
            act_dtype, device = weight.dtype, weight.device
            if attn_tp_size is not None:
                _check_o_norm_site(module,
                                   gated_norm_sites(config, attn_tp_size))
            # The prefill mode's cap (_set_prefill_memory_tiling), else the
            # serving default the wrapper falls back to.
            segment_tokens = (
                getattr(wrapper, "_resident_prefill_segment_tokens", None)
                or _kda_chunk_segment_tokens(module.num_heads, module.head_dim)
            )
            entries.extend(kda_prefill_entries(
                module, template, segment_tokens,
                other_modules=_other_kda_modules(model, config, kda_index),
            ))
            entries.extend(kda_decode_entries(module, template,
                                              decode_buckets))
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    entries.extend(attn_residual_entries(model))
    entries.extend(row_kernel_entries(model, config, act_dtype, device))
    entries.extend(mla_kv_write_entries(model, config, decode_buckets,
                                        device))
    entries.extend(dsa_prewarm_entries(config, dsa_deployment, device))
    return entries


# ============================================================================
#  Prewarm
# ============================================================================


def _clear_plan_caches() -> None:
    """Release the last warmup batch's segmentation metadata."""
    from . import serving_modules

    serving_modules._KDA_SEGMENT_PLAN_CACHE.clear()
    serving_modules._kda_long_bounds.cache_clear()


_PREWARM_DONE = False


def latent_up_projection_shapes(model):
    """Use the live projection layout, including resident output-column shards."""
    shapes = set()
    for layer in getattr(getattr(model, "model", None), "layers", ()):
        wrapper = getattr(layer, "block_sparse_moe", None)
        moe = getattr(wrapper, "module", wrapper)
        resident = getattr(moe, "_resident_ep_moe", None)
        up = (resident.up_proj if resident is not None
              else getattr(moe, "routed_expert_up_proj", None))
        weight = getattr(up, "weight", None)
        if not isinstance(weight, torch.Tensor):
            continue
        if resident is not None and int(resident.latent_tp_size) > 1:
            expected = (int(moe.hidden_dim) // int(resident.latent_tp_size), int(resident.shard.K_latent))
            if tuple(weight.shape) != expected:
                raise RuntimeError("latent up-projection prewarm requires output-column shards")
        shapes.add((int(weight.shape[0]), int(weight.shape[1])))
    return shapes


def prewarm_k3_triton_kernels(model, config, *, decode_buckets,
                              part_index=0,
                              part_count=1, barrier=None, rank=0,
                              attn_tp_size=None, dsa_deployment=None, prefill_entries=()) -> bool:
    """Compile every planned K3 Triton key (and, on K3.1, the DSA indexer's
    Triton and DeepGEMM keys), then arm the late-compile guard.

    Once per process: the in-memory kernel caches outlive model rebuilds,
    and a worker restart is a new process that runs it again. Returns
    whether it ran.
    """
    global _PREWARM_DONE
    if _PREWARM_DONE:
        return False
    recorder = get_recorder()
    active = recorder if recorder.install() else None
    with torch.inference_mode():
        entries = build_prewarm_entries(
            model, config, decode_buckets,
            attn_tp_size=attn_tp_size, dsa_deployment=dsa_deployment,
        )
        entries.extend(prefill_entries)
        run_prewarm(
            entries, recorder=active, part_index=part_index,
            part_count=part_count, barrier=barrier, rank=rank,
        )
    _clear_plan_caches()
    # The kda_decode entries above ran kda_decode_serving with the live
    # module and state pools, so the fused-KDA-decode coverage outcome is
    # now recorded; log it so a startup coverage miss is never silent.
    from .serving_modules import log_kda_fused_decode_startup_coverage

    log_kda_fused_decode_startup_coverage(rank=rank)
    try:
        from batchgen_kernels.attention.attn_res_rmsnorm import (
            attn_res_rmsnorm_cuda_available,
        )

        if rank == 0:
            logger.info(
                "%s rank=%s attn_res_rmsnorm_cuda available=%s",
                LOG_TAG, rank, attn_res_rmsnorm_cuda_available(),
            )
    except Exception:
        pass
    # Validate the live layout outside the optional backend availability probe.
    latent_up_shapes = latent_up_projection_shapes(model)
    # Pre-compile small-M BF16 GEMM backends in-process for
    # every small decode bucket (<= 256) before CUDA graph capture / readiness.
    try:
        from batchgen.ops.gemm.small_m_bf16 import (
            prewarm_small_m_bf16,
            small_m_bf16_available,
        )

        _dev = torch.device("cuda", torch.cuda.current_device())
        if small_m_bf16_available(_dev):
            small_ms = sorted({int(b) for b in decode_buckets if 0 < int(b) <= 256})
            if small_ms:
                from .serving_modules import _use_kda_decode_overlap

                layers = getattr(getattr(model, "model", None), "layers", ())
                nk_shapes = set(latent_up_shapes)
                mnk_shapes = set()
                _lm_head = getattr(model, "lm_head", None)
                _lw = getattr(_lm_head, "weight", None)
                if isinstance(_lw, torch.Tensor) and _lw.ndim == 2:
                    nk_shapes.add((int(_lw.shape[0]), int(_lw.shape[1])))
                for _layer in layers:
                    _attn_w = getattr(_layer, "self_attn", None)
                    _attn = getattr(_attn_w, "module", _attn_w)
                    if _attn is not None:
                        for _fused_attr in (
                            "_dsa_decode_front_weight",
                            "_dsa_decode_qa_weight",
                        ):
                            _fused = getattr(_attn, _fused_attr, None)
                            if isinstance(_fused, torch.Tensor) and _fused.ndim == 2:
                                nk_shapes.add(tuple(map(int, _fused.shape)))
                        # Overlap uses three small GEMMs. The serial path
                        # uses the whole slab followed by a strided f_b GEMM
                        # exercised by the kda_decode entry for this bucket.
                        _kda_fused = getattr(
                            _attn, "_kda_decode_fused_weight", None
                        )
                        if (
                            isinstance(_kda_fused, torch.Tensor)
                            and _kda_fused.ndim == 2
                        ):
                            _rows, _k = map(int, _kda_fused.shape)
                            _main = int(_attn._kda_decode_main_rows)
                            _fa_w = getattr(
                                getattr(_attn, "f_a_proj", None), "weight", None)
                            _fb_w = getattr(
                                getattr(_attn, "f_b_proj", None), "weight", None)
                            for _m in small_ms:
                                if _use_kda_decode_overlap(_m):
                                    mnk_shapes.add((_m, _main, _k))
                                    for _w in (_fa_w, _fb_w):
                                        if isinstance(_w, torch.Tensor) and _w.ndim == 2:
                                            mnk_shapes.add(
                                                (_m, int(_w.shape[0]), int(_w.shape[1]))
                                            )
                                else:
                                    mnk_shapes.add((_m, _rows, _k))
                        for _attr in (
                            "o_proj", "q_a_proj", "q_b_proj",
                            "kv_a_proj_with_mqa", "g_proj", "q_proj",
                        ):
                            _m = getattr(_attn, _attr, None)
                            _w = getattr(_m, "weight", None)
                            if isinstance(_w, torch.Tensor) and _w.ndim == 2:
                                nk_shapes.add((int(_w.shape[0]), int(_w.shape[1])))
                    _moe_w = getattr(_layer, "block_sparse_moe", None)
                    _moe = getattr(_moe_w, "module", _moe_w)
                    if _moe is not None:
                        _sh_w = getattr(_moe, "shared_experts", None)
                        _sh = getattr(_sh_w, "module", _sh_w)
                        _sd = getattr(_sh, "down_proj", None) if _sh is not None else None
                        _w = getattr(_sd, "weight", None)
                        if isinstance(_w, torch.Tensor) and _w.ndim == 2:
                            nk_shapes.add((int(_w.shape[0]), int(_w.shape[1])))
                        _gate_w = getattr(getattr(_moe, "gate", None), "weight", None)
                        _down_w = getattr(getattr(_moe, "routed_expert_down_proj", None), "weight", None)
                        _sg_w = getattr(getattr(_sh, "gate_proj", None), "weight", None) if _sh is not None else None
                        if (
                            isinstance(_gate_w, torch.Tensor)
                            and isinstance(_down_w, torch.Tensor)
                            and isinstance(_sg_w, torch.Tensor)
                        ):
                            nk_shapes.add((
                                int(_gate_w.shape[0]) + int(_down_w.shape[0]) + 2 * int(_sg_w.shape[0]),
                                int(_gate_w.shape[1]),
                            ))
                        for _up_attr in ("routed_expert_up_proj", "up_proj"):
                            _up = getattr(_moe, _up_attr, None)
                            _uw = getattr(_up, "weight", None)
                            if isinstance(_uw, torch.Tensor) and _uw.ndim == 2:
                                nk_shapes.add((int(_uw.shape[0]), int(_uw.shape[1])))
                    _mlp_w = getattr(_layer, "mlp", None)
                    _mlp = getattr(_mlp_w, "module", _mlp_w)
                    if _mlp is not None:
                        _gw = getattr(getattr(_mlp, "gate_proj", None), "weight", None)
                        _dw = getattr(getattr(_mlp, "down_proj", None), "weight", None)
                        if isinstance(_gw, torch.Tensor) and _gw.ndim == 2:
                            nk_shapes.add((2 * int(_gw.shape[0]), int(_gw.shape[1])))
                        if isinstance(_dw, torch.Tensor) and _dw.ndim == 2:
                            nk_shapes.add((int(_dw.shape[0]), int(_dw.shape[1])))
                _pg = (
                    torch.distributed.group.WORLD
                    if torch.distributed.is_available()
                    and torch.distributed.is_initialized()
                    and torch.distributed.get_world_size() > 1
                    else None
                )
                _warmed = prewarm_small_m_bf16(
                    [(m, n, k) for m in small_ms for (n, k) in sorted(nk_shapes)]
                    + sorted(mnk_shapes),
                    _dev,
                    process_group=_pg,
                )
                if rank == 0:
                    logger.info(
                        "%s rank=%s small_m_bf16 prewarmed %d (M,N,K) shapes",
                        LOG_TAG, rank, _warmed,
                    )
    except Exception as _exc:
        logger.warning(
            "%s rank=%s small_m_bf16 prewarm skipped: %s", LOG_TAG, rank, _exc
        )
    torch.cuda.empty_cache()
    if active is not None:
        for kernel, (compiled, loaded) in sorted(active.per_kernel().items()):
            logger.debug(
                "%s rank=%s variants kernel=%s compiled=%d loaded=%d",
                LOG_TAG, rank, kernel, compiled, loaded,
            )
        active.guard.arm()
        logger.info(
            "%s rank=%s late-compile guard armed: later compiles log at "
            "WARNING; debug_state.%s makes them raise",
            LOG_TAG, rank, STRICT_DEBUG_KEY,
        )
    _PREWARM_DONE = True
    return True


# ============================================================================
#  Readiness
# ============================================================================


class LateDeepGemmCompileError(RuntimeError):
    """A new DeepGEMM kernel appeared after readiness under strict mode."""


_deepgemm_baseline: Optional[frozenset] = None
_unarmed_reported: set = set()
_warned_missing_deepgemm_cache = False


def _deepgemm_kernel_names() -> frozenset:
    """Snapshot the node-wide cache by name so an eviction cannot hide a compile."""
    global _warned_missing_deepgemm_cache
    root = os.environ.get("DG_JIT_CACHE_DIR") or Path.home() / ".deep_gemm"
    cache_dir = Path(root) / "cache"
    try:
        with os.scandir(cache_dir) as entries:
            return frozenset(e.name for e in entries if e.name.startswith("kernel.") and e.is_dir())
    except FileNotFoundError:
        if not _warned_missing_deepgemm_cache:
            _warned_missing_deepgemm_cache = True
            logger.warning(
                "%s DeepGEMM cache directory %s does not exist; starting with empty baseline",
                DEEPGEMM_LOG_TAG,
                cache_dir,
            )
        return frozenset()


def arm_at_readiness(rank, strict: bool = False) -> None:
    """Arm both late-compile guards for good when the worker reports ready:
    the Triton guard refuses every later ``disarm`` and the DeepGEMM guard
    snapshots the cache's kernel names, so every later compile of either
    backend is reported as late."""
    global _deepgemm_baseline
    get_recorder()  # bind K3's log tag and batch-debug source first
    _core.arm_at_readiness(strict=strict, rank=rank)
    _deepgemm_baseline = _deepgemm_kernel_names()
    logger.info("%s rank=%s DeepGEMM guard armed on %d kernel names",
                DEEPGEMM_LOG_TAG, rank, len(_deepgemm_baseline))


def check_late_deepgemm_compiles(rank, where: str):
    """Report the DeepGEMM kernels compiled since readiness (WARNING; raises
    under ``debug_state.k3_triton_strict``). None before readiness."""
    global _deepgemm_baseline
    if _deepgemm_baseline is None:
        if where not in _unarmed_reported:
            _unarmed_reported.add(where)
            logger.info("%s rank=%s DeepGEMM late-compile guard not armed at %s",
                        DEEPGEMM_LOG_TAG, rank, where)
        return None
    late = tuple(sorted(_deepgemm_kernel_names() - _deepgemm_baseline))
    if not late:
        return ()
    _deepgemm_baseline = _deepgemm_baseline.union(late)
    families = Counter(name.split(".")[1] for name in late)
    message = (
        f"DeepGEMM compiled {len(late)} kernels after the prewarm (seen at {where}): families "
        + ", ".join(f"{family} x{count}" for family, count in sorted(families.items()))
        + "; names " + ", ".join(late)
    )
    logger.warning("%s rank=%s %s", DEEPGEMM_LOG_TAG, rank, message)
    post_readiness.record(post_readiness.DEEPGEMM_COMPILE, where, count=len(late))
    if strict_requested(_batch_debug()):
        raise LateDeepGemmCompileError(message)
    return late
