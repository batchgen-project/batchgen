"""
CUDA routing kernels for GPT-OSS-120B MoE.

Pre-compiled via pip install -e batchgen_kernels/. Loaded lazily on first use.

Usage:
    from batchgen.ops.moe.routing import (
        gate_topk_softmax_cuda,
        dispatch_count_gather_cuda,
        reduce_weighted_scatter_cuda,
    )
"""

import logging

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Pre-compiled at pip install time, loaded lazily on first kernel call
# ──────────────────────────────────────────────────────────────────────────────

_cuda_ext = None
_fused_gate_ext = None


def _get_ext():
    global _cuda_ext
    if _cuda_ext is None:
        import batchgen_kernels
        _cuda_ext = batchgen_kernels.load_extension("batchgen_kernels.moe._C_routing")
    return _cuda_ext


def _get_fused_gate_ext():
    global _fused_gate_ext
    if _fused_gate_ext is None:
        import batchgen_kernels
        _fused_gate_ext = batchgen_kernels.load_extension(
            "batchgen_kernels.moe._C_routing_wgmma", allow_dev_jit=False
        )
    return _fused_gate_ext


def is_fused_gate_available() -> bool:
    """Return whether the compute capability 9.x WGMMA fused gate is available."""
    if not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability()[0] != 9:
        return False
    try:
        return all(hasattr(_get_fused_gate_ext(), name) for name in (
            "create_fused_gate_context",
            "fused_gate_forward",
            "fused_router_forward",
        ))
    except (ImportError, RuntimeError) as exc:
        logger.warning("fused gate extension unavailable: %s", exc)
        return False


# ──────────────────────────────────────────────────────────────────────────────
# Python wrappers (matching Triton kernel signatures)
# ──────────────────────────────────────────────────────────────────────────────

def gate_topk_softmax_cuda(router_logits, topk_indices=None, topk_weights=None, k=4,
                           num_valid_tokens=-1):
    """
    CUDA gate kernel: fused top-k selection + softmax.

    Args:
        router_logits: [N, E] FP32
        topk_indices: [N, K] int32 pre-allocated output (optional)
        topk_weights: [N, K] FP32 pre-allocated output (optional)
        k: top-k (default 4)
        num_valid_tokens: only process first num_valid_tokens tokens (-1 = all)

    Returns:
        topk_indices: [N, K] int32
        topk_weights: [N, K] FP32
    """
    ext = _get_ext()
    N = router_logits.shape[0]
    device = router_logits.device

    # Kernel requires FP32 for numerical stability in softmax
    if router_logits.dtype != torch.float32:
        router_logits = router_logits.float()

    if topk_indices is None:
        topk_indices = torch.empty(N, k, dtype=torch.int32, device=device)
    if topk_weights is None:
        topk_weights = torch.empty(N, k, dtype=torch.float32, device=device)

    result = ext.gate_topk_softmax(router_logits, k, topk_indices, topk_weights,
                                   num_valid_tokens)
    return result[0], result[1]


def _check_gate_padding_args(num_valid_tokens, rank_token_counts, rows_per_rank):
    """Padding-shape argument policy shared by both sigmoid top-k gates."""
    if rank_token_counts is not None:
        if num_valid_tokens is not None:
            raise ValueError(
                "rank_token_counts and num_valid_tokens are mutually exclusive "
                "padding descriptions; pass exactly one"
            )
        if rows_per_rank is None:
            raise ValueError(
                "rows_per_rank is required when rank_token_counts is given"
            )
        if int(rows_per_rank) <= 0:
            raise ValueError(
                f"rows_per_rank must be positive, got {rows_per_rank}"
            )
    elif rows_per_rank is not None:
        raise ValueError(
            "rows_per_rank is only meaningful together with rank_token_counts"
        )


def gate_sigmoid_topk_cuda(
    router_logits, e_score_correction,
    k=8, routed_scaling_factor=2.5,
    topk_indices=None, topk_weights=None,
    num_valid_tokens=None,
    latent_out=None, latent_offset=None,
    rank_token_counts=None, rows_per_rank=None,
):
    """
    CUDA gate kernel: fused sigmoid + top-k + normalize + scale (K2.5, K3).

    Algorithm:
        1. sigmoid(logits) → scores
        2. scores + e_score_correction → biased (for selection only)
        3. topk(biased, k) → indices
        4. gather raw sigmoid scores at indices → weights
        5. normalize weights, multiply by routed_scaling_factor

    ``router_logits`` rows may be strided (e.g. the leading expert columns of a
    fused router/down-projection GEMM output); only each row itself has to be
    contiguous.

    Args:
        router_logits: [N, E] FP32 (row stride may exceed E)
        e_score_correction: [E] FP32
        k: top-k (default 8; supported 2, 4, 8, 16)
        routed_scaling_factor: scaling factor (default 2.5)
        topk_indices: [N, K] int32 pre-allocated output (optional)
        topk_weights: [N, K] FP32 pre-allocated output (optional)
        num_valid_tokens: device int32 scalar (optional). Rows at or beyond it
            are written as index -1 / weight 0 without a host read, so a
            captured CUDA graph can vary the live row count across replays.
        latent_out: [N, L] BF16 pre-allocated output (optional, K3). When given,
            the kernel also casts columns ``[latent_offset, latent_offset + L)``
            of the same ``router_logits`` rows to BF16, which removes the
            separate strided FP32->BF16 contiguous copy. Rows at or beyond
            ``num_valid_tokens`` are written as zero.
        latent_offset: first latent column within the ``router_logits`` row
            stride. Required whenever ``latent_out`` is given.
        rank_token_counts: device int64 [R] (optional). The EP all-gathered
            padding shape: the ``N`` rows are ``R`` contiguous blocks of
            ``rows_per_rank`` rows and block ``r`` is live only up to
            ``rank_token_counts[r]``, so the live rows are NOT a prefix of
            ``N``. Padding rows get index -1 / weight 0, same as the
            ``num_valid_tokens`` prefix shape. Mutually exclusive with
            ``num_valid_tokens`` — the two describe different geometries and
            combining them would silently drop one.
        rows_per_rank: rows per rank block. Required whenever
            ``rank_token_counts`` is given, and meaningless without it.

    Returns:
        topk_indices: [N, K] int32
        topk_weights: [N, K] FP32
    """
    # Argument-shape policy is enforced before the extension loads so a caller
    # mistake is a named Python error, not a CUDA-side abort mid-capture.
    _check_gate_padding_args(num_valid_tokens, rank_token_counts, rows_per_rank)
    if latent_out is not None and latent_offset is None:
        raise ValueError("latent_offset is required when latent_out is given")

    ext = _get_ext()
    N = router_logits.shape[0]
    device = router_logits.device

    if router_logits.dtype != torch.float32:
        if latent_out is not None:
            # The cast would repack the router columns into their own buffer,
            # detaching them from the fused row the latent suffix lives in.
            raise ValueError("latent_out requires FP32 router_logits")
        router_logits = router_logits.float()
    if e_score_correction.dtype != torch.float32:
        e_score_correction = e_score_correction.float()

    if topk_indices is None:
        topk_indices = torch.empty(N, k, dtype=torch.int32, device=device)
    if topk_weights is None:
        topk_weights = torch.empty(N, k, dtype=torch.float32, device=device)
    args = (
        router_logits, e_score_correction, k, routed_scaling_factor,
        topk_indices, topk_weights,
    )
    # Preserve the legacy K2.5/GLM call exactly: the extension's trailing
    # arguments are Python optionals, so callers without a live-row scalar or a
    # latent epilogue should not create even a zero-sized CUDA tensor inside
    # graph capture. Only the options the caller actually asked for are sent.
    opts = {}
    if num_valid_tokens is not None:
        opts["num_valid_tokens"] = num_valid_tokens
    if latent_out is not None:
        opts["latent_out"] = latent_out
        opts["latent_offset"] = int(latent_offset)
    if rank_token_counts is not None:
        opts["rank_token_counts"] = rank_token_counts
        opts["rows_per_rank"] = int(rows_per_rank)
    result = ext.gate_sigmoid_topk(*args, **opts)
    return result[0], result[1]


# Largest expert count the one-warp-per-row gate holds in registers.
GATE_SIGMOID_TOPK_WARP_MAX_EXPERTS = 1024


def gate_sigmoid_topk_warp_cuda(
    router_logits, e_score_correction,
    k=8, routed_scaling_factor=2.5,
    topk_indices=None, topk_weights=None,
    num_valid_tokens=None,
    rank_token_counts=None, rows_per_rank=None,
):
    """One-warp-per-row sigmoid top-k gate (E <= 256), byte-identical to
    :func:`gate_sigmoid_topk_cuda`.

    Same selection (biased sigmoid scores, larger value first, equal values to
    the lower expert id), same raw-score weights normalized in route order and
    scaled, and the same padding-row output (id -1, weight 0) for both padding
    descriptions. What differs is the launch, built for latency: one 32-thread
    CTA per row (at most 64 registers per thread, no shared memory) instead
    of eight warps per row, all of a row's inputs fetched in one memory round
    trip, and a programmatic dependent launch -- the grid may become resident
    while the preceding kernel drains and waits for it in-kernel before
    touching memory, so the result is the same as a plain launch's, and the
    attribute survives CUDA-graph capture as a programmatic edge.

    ``topk_indices`` may be int32 or int64; the int64 form is the layout the
    DeepEP exchange reads, so a caller feeding the exchange writes it directly
    instead of copying an int32 result.

    Args:
        router_logits: [N, E] FP32, E <= 256 (row stride may exceed E)
        e_score_correction: [E] FP32
        k: top-k (supported 2, 4, 8, 16)
        routed_scaling_factor: scaling factor
        topk_indices: [N, k] int32 or int64, contiguous (optional; int32 if
            omitted)
        topk_weights: [N, k] FP32, contiguous (optional)
        num_valid_tokens / rank_token_counts / rows_per_rank: the padding
            descriptions of :func:`gate_sigmoid_topk_cuda`, same rules.

    Returns:
        topk_indices, topk_weights
    """
    _check_gate_padding_args(num_valid_tokens, rank_token_counts, rows_per_rank)
    if router_logits.dtype != torch.float32:
        raise TypeError(
            f"gate_sigmoid_topk_warp_cuda takes FP32 router_logits, got "
            f"{router_logits.dtype}")
    if e_score_correction.dtype != torch.float32:
        raise TypeError(
            f"gate_sigmoid_topk_warp_cuda takes an FP32 e_score_correction, got "
            f"{e_score_correction.dtype}")
    if router_logits.dim() != 2 or router_logits.shape[1] > GATE_SIGMOID_TOPK_WARP_MAX_EXPERTS:
        raise ValueError(
            f"gate_sigmoid_topk_warp_cuda handles [N, E <= "
            f"{GATE_SIGMOID_TOPK_WARP_MAX_EXPERTS}] logits, got "
            f"{tuple(router_logits.shape)}; use gate_sigmoid_topk_cuda")
    if topk_indices is not None and topk_indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(
            f"topk_indices must be int32 or int64, got {topk_indices.dtype}")

    ext = _get_ext()
    if not hasattr(ext, "gate_sigmoid_topk_warp"):
        raise RuntimeError(
            "the loaded batchgen_kernels.moe._C_routing has no gate_sigmoid_topk_warp; "
            "it was built from older sources, rebuild batchgen_kernels")
    N = router_logits.shape[0]
    device = router_logits.device
    if topk_indices is None:
        topk_indices = torch.empty(N, k, dtype=torch.int32, device=device)
    if topk_weights is None:
        topk_weights = torch.empty(N, k, dtype=torch.float32, device=device)
    opts = {}
    if num_valid_tokens is not None:
        opts["num_valid_tokens"] = num_valid_tokens
    if rank_token_counts is not None:
        opts["rank_token_counts"] = rank_token_counts
        opts["rows_per_rank"] = int(rows_per_rank)
    result = ext.gate_sigmoid_topk_warp(
        router_logits, e_score_correction, k, routed_scaling_factor,
        topk_indices, topk_weights, **opts,
    )
    return result[0], result[1]


def has_gate_sigmoid_topk_mxfp8_bf16() -> bool:
    """Return True if the compiled routing extension provides BF16+MXFP8 fused routing."""
    if not torch.cuda.is_available():
        return False
    try:
        return hasattr(_get_ext(), "gate_sigmoid_topk_mxfp8_bf16")
    except (ImportError, RuntimeError) as exc:
        logger.warning("fused gate extension unavailable: %s", exc)
        return False


def gate_sigmoid_topk_mxfp8_bf16_cuda(
    router_logits_bf16,
    e_score_correction,
    *,
    k=16,
    routed_scaling_factor=1.0,
    topk_indices=None,
    topk_weights=None,
    num_valid_tokens=None,
    latent_q_out,
    latent_sf_out,
    latent_offset,
    latent_gathered_bf16=None,
):
    """Fused BF16 sigmoid top-k routing + vectorized MXFP8 latent quantization (PDL).

    Reads ``router_logits_bf16`` [N, E] BF16, writes exact top-k routing into
    ``topk_indices`` / ``topk_weights``, and quantizes either the inline suffix
    columns ``[latent_offset, latent_offset + L)`` or rank-major TP-gathered
    ``latent_gathered_bf16`` ``[tp, N, cols]`` into non-swizzled MXFP8
    (``latent_q_out`` float8_e4m3fn, ``latent_sf_out`` uint8 UE8M0).
    """
    ext = _get_ext()
    if not hasattr(ext, "gate_sigmoid_topk_mxfp8_bf16"):
        raise RuntimeError(
            "the loaded batchgen_kernels.moe._C_routing has no gate_sigmoid_topk_mxfp8_bf16; "
            "rebuild batchgen_kernels"
        )
    N = router_logits_bf16.shape[0]
    device = router_logits_bf16.device
    if e_score_correction.dtype != torch.float32:
        e_score_correction = e_score_correction.float()
    if topk_indices is None:
        topk_indices = torch.empty(N, k, dtype=torch.int32, device=device)
    if topk_weights is None:
        topk_weights = torch.empty(N, k, dtype=torch.float32, device=device)
    result = ext.gate_sigmoid_topk_mxfp8_bf16(
        router_logits_bf16,
        e_score_correction,
        int(k),
        float(routed_scaling_factor),
        topk_indices,
        topk_weights,
        num_valid_tokens,
        latent_q_out,
        latent_sf_out,
        int(latent_offset),
        latent_gathered_bf16,
    )
    return result[0], result[1]


def has_fast_moe_decode_ops() -> bool:
    """Return True if the compiled routing extension exposes the decoupled bitonic router,
    multi-CTA gathered MXFP8 quantizer, PDL RMSNorm-slice, and PDL SiTU kernels."""
    if not torch.cuda.is_available():
        return False
    try:
        ext = _get_ext()
        return (
            hasattr(ext, "gate_sigmoid_topk_bf16_bitonic")
            and hasattr(ext, "mxfp8_quant_gathered_bf16")
            and hasattr(ext, "rmsnorm_slice_pdl")
            and hasattr(ext, "situ_and_mul_pdl")
        )
    except (ImportError, RuntimeError) as exc:
        logger.warning("fused gate extension unavailable: %s", exc)
        return False


def gate_sigmoid_topk_bf16_bitonic_cuda(
    router_logits_bf16,
    e_score_correction,
    *,
    k=16,
    routed_scaling_factor=1.0,
    topk_indices=None,
    topk_weights=None,
    num_valid_tokens=None,
):
    ext = _get_ext()
    N = router_logits_bf16.shape[0]
    device = router_logits_bf16.device
    if e_score_correction.dtype != torch.float32:
        e_score_correction = e_score_correction.float()
    if topk_indices is None:
        topk_indices = torch.empty(N, k, dtype=torch.int32, device=device)
    if topk_weights is None:
        topk_weights = torch.empty(N, k, dtype=torch.float32, device=device)
    result = ext.gate_sigmoid_topk_bf16_bitonic(
        router_logits_bf16,
        e_score_correction,
        int(k),
        float(routed_scaling_factor),
        topk_indices,
        topk_weights,
        num_valid_tokens,
    )
    return result[0], result[1]


def mxfp8_quant_gathered_bf16_cuda(
    latent_gathered_bf16,
    *,
    num_valid_tokens=None,
    latent_q_out,
    latent_sf_out,
):
    _get_ext().mxfp8_quant_gathered_bf16(
        latent_gathered_bf16,
        num_valid_tokens,
        latent_q_out,
        latent_sf_out,
    )


def fused_rmsnorm_up_proj_add_cuda(
    routed_full,
    norm_weight,
    up_weight,
    shared_out,
    out,
    *,
    eps: float,
    lo: int,
):
    _get_ext().fused_rmsnorm_up_proj_add(
        routed_full,
        norm_weight,
        up_weight,
        shared_out,
        out,
        float(eps),
        int(lo),
    )


def rmsnorm_slice_pdl_cuda(
    x,
    weight,
    out,
    *,
    eps: float,
    lo: int,
):
    _get_ext().rmsnorm_slice_pdl(
        x,
        weight,
        out,
        float(eps),
        int(lo),
    )


def situ_and_mul_pdl_cuda(
    x,
    beta: float,
    linear_beta,
    *,
    out,
):
    has_lb = linear_beta is not None
    _get_ext().situ_and_mul_pdl(
        x,
        out,
        float(beta),
        bool(has_lb),
        float(linear_beta) if has_lb else 1.0,
    )
    return out


def fused_sigmoid_mul_pdl_cuda(x, gate, out=None):
    if out is None:
        out = torch.empty_like(x)
    _get_ext().fused_sigmoid_mul_pdl(x, gate, out)
    return out


def has_fused_sigmoid_mul_pdl() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return hasattr(_get_ext(), "fused_sigmoid_mul_pdl")
    except (ImportError, RuntimeError) as exc:
        logger.warning("fused gate extension unavailable: %s", exc)
        return False


def has_extract_strided_bf16_pdl() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return hasattr(_get_ext(), "extract_strided_bf16_pdl")
    except (ImportError, RuntimeError) as exc:
        logger.warning("fused gate extension unavailable: %s", exc)
        return False


def extract_strided_bf16_pdl_cuda(src, dst, col_offset: int):
    _get_ext().extract_strided_bf16_pdl(src, dst, int(col_offset))


_sampling_div_argmax_warned = False


def sampling_div_argmax_cuda(probs, q):
    """Return the exact FP32 quotient argmax, preserving the first NaN or tie."""
    return _get_ext().sampling_div_argmax_cuda(probs, q)


def has_sampling_div_argmax() -> bool:
    global _sampling_div_argmax_warned
    if not torch.cuda.is_available():
        return False
    # Extension load failures are errors; an older loaded extension may lack the op.
    available = hasattr(_get_ext(), "sampling_div_argmax_cuda")
    if not available and not _sampling_div_argmax_warned:
        logger.warning("Routing extension lacks sampling_div_argmax_cuda; using PyTorch division and argmax")
        _sampling_div_argmax_warned = True
    return available


def sampling_validate_and_mask_cuda(probs):
    return _get_ext().sampling_validate_and_mask(probs)


def has_sampling_validate_and_mask() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return hasattr(_get_ext(), "sampling_validate_and_mask")
    except (ImportError, RuntimeError) as exc:
        logger.warning("fused gate extension unavailable: %s", exc)
        return False


def sampling_splitv_softmax_validate_cuda(logits, temps):
    return _get_ext().sampling_splitv_softmax_validate(logits, temps)


def has_sampling_splitv_softmax_validate() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return hasattr(_get_ext(), "sampling_splitv_softmax_validate")
    except (ImportError, RuntimeError) as exc:
        logger.warning("fused gate extension unavailable: %s", exc)
        return False


def sampling_splitv_softmax_draw_cuda(logits, temps, q):
    return _get_ext().sampling_splitv_softmax_draw(logits, temps, q)


def has_sampling_splitv_softmax_draw() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return hasattr(_get_ext(), "sampling_splitv_softmax_draw")
    except (ImportError, RuntimeError) as exc:
        logger.warning("fused gate extension unavailable: %s", exc)
        return False


def assemble_gathered_logits_bf16_cuda(gathered):
    return _get_ext().assemble_gathered_logits_bf16(gathered)


def has_assemble_gathered_logits_bf16() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return hasattr(_get_ext(), "assemble_gathered_logits_bf16")
    except (ImportError, RuntimeError) as exc:
        logger.warning("fused gate extension unavailable: %s", exc)
        return False


def router_bias_cast_cuda(logits, bias, output):
    """Fused router epilogue: BF16 bias add + BF16→FP32 cast.

    Args:
        logits: [N, E] BF16 (router matmul output)
        bias: [E] BF16 (router bias, or empty tensor if no bias)
        output: [N, E] FP32 (pre-allocated output for gate kernel)
    """
    _get_ext().router_bias_cast(logits, bias, output)


def glm5_router_gemm_cuda(
    hidden_states,
    router_weight,
    router_logits=None,
    rank_token_counts=None,
    bucket_size=0,
    world_size=1,
):
    """GLM-5 graph-safe router GEMM.

    Computes ``hidden_states @ router_weight.T`` into FP32 logits from BF16
    inputs. If ``rank_token_counts`` is provided, rows are interpreted as
    rank-major ``[world_size, bucket_size]`` and invalid padding rows are
    zeroed inside the CUDA kernel using device-side counts.
    """
    ext = _get_ext()
    if hidden_states.dtype != torch.bfloat16:
        hidden_states = hidden_states.to(torch.bfloat16)
    if router_weight.dtype != torch.bfloat16:
        router_weight = router_weight.to(torch.bfloat16)
    if not hidden_states.is_contiguous():
        hidden_states = hidden_states.contiguous()
    if not router_weight.is_contiguous():
        router_weight = router_weight.contiguous()

    N = hidden_states.shape[0]
    E = router_weight.shape[0]
    device = hidden_states.device
    if router_logits is None:
        router_logits = torch.empty(N, E, dtype=torch.float32, device=device)
    elif not router_logits.is_contiguous():
        raise ValueError("router_logits must be contiguous")

    if rank_token_counts is None:
        rank_token_counts = torch.empty(0, dtype=torch.int64, device=device)
    else:
        if rank_token_counts.dtype != torch.int64:
            rank_token_counts = rank_token_counts.to(torch.int64)
        if not rank_token_counts.is_contiguous():
            rank_token_counts = rank_token_counts.contiguous()

    return ext.glm5_router_gemm(
        hidden_states,
        router_weight,
        rank_token_counts,
        router_logits,
        int(bucket_size),
        int(world_size),
    )


def dispatch_count_gather_cuda(
    x, topk_indices,
    expert_start, num_local_experts,
    expert_counts=None, expert_offsets=None,
    expert_counters=None, dispatched_x=None, topk_pos=None,
    num_valid_tokens=-1,
):
    """
    CUDA dispatch kernel: count+prefix_sum + gather (2 fused kernels).

    Args:
        x: [N, H] BF16 token activations
        topk_indices: [N, K] int32 expert assignments
        expert_start: first local expert index
        num_local_experts: number of local experts
        expert_counts/offsets/counters/dispatched_x/topk_pos: pre-allocated (optional)
        num_valid_tokens: only process first num_valid_tokens tokens (-1 = all)

    Returns:
        dispatched_x: [max_dispatched, H] BF16
        expert_counts: [E_local] int32
        expert_offsets: [E_local+1] int32
        topk_pos: [N*K] int32
    """
    ext = _get_ext()

    # Kernel requires int32 indices
    if topk_indices.dtype != torch.int32:
        topk_indices = topk_indices.to(torch.int32)

    N, K = topk_indices.shape
    H = x.shape[1]
    NK = N * K
    device = x.device
    E_local = num_local_experts

    # Allocate outputs if not pre-allocated
    if expert_counts is None:
        expert_counts = torch.zeros(E_local, dtype=torch.int32, device=device)
    else:
        expert_counts.zero_()

    if expert_offsets is None:
        expert_offsets = torch.empty(E_local + 1, dtype=torch.int32, device=device)

    if expert_counters is None:
        expert_counters = torch.zeros(E_local, dtype=torch.int32, device=device)
    else:
        expert_counters.zero_()

    if topk_pos is None:
        topk_pos = torch.full((NK,), -1, dtype=torch.int32, device=device)

    if dispatched_x is None:
        dispatched_x = torch.empty(NK, H, dtype=x.dtype, device=device)

    result = ext.dispatch_count_gather(
        x, topk_indices,
        expert_start, num_local_experts,
        expert_counts, expert_offsets,
        expert_counters, dispatched_x, topk_pos,
        num_valid_tokens,
    )
    return result[0], result[1], result[2], result[3]


class FusedGateContext:
    """Cached context for fused WGMMA GEMM + bias + TopK + Softmax (SM90a).

    Caches weight transpose, TMA descriptor for B, encode_func, and
    cudaFuncSetAttribute at init time. Per-call only creates TMA desc
    for A (input changes) and launches 2 kernels.

    Must be created at model init (once per MoE layer) and kept alive
    for the lifetime of the model. The weight tensor must not be
    reallocated after context creation (TMA descriptor points to it).

    Usage:
        ctx = FusedGateContext(router_weight, router_bias, topk=4)
        topk_idx, topk_wt = ctx.forward(hidden_states)
        # or with pre-allocated outputs and num_valid_tokens:
        topk_idx, topk_wt = ctx.forward(
            hidden_states, logits=buf_logits,
            topk_indices=buf_idx, topk_weights=buf_wt,
            num_valid_tokens=actual_B)
    """

    def __init__(self, router_weight, router_bias, topk=4):
        """Create fused gate context.

        Args:
            router_weight: [E, K_dim] BF16 (nn.Linear weight, kept as-is)
            router_bias: [E] BF16 (or empty tensor if no bias)
            topk: number of top experts (2, 4, or 8)
        """
        major = torch.cuda.get_device_capability(router_weight.device)[0]
        if major not in (8,9,10,12):
            raise RuntimeError(f"no routing backend for compute capability {major}.x")
        self._generic = major != 9
        self._topk = int(topk)
        self._router_weight = router_weight.float() if self._generic else router_weight
        self._router_bias = (None if router_bias is None else
                             router_bias.float() if self._generic else router_bias)
        if self._generic:
            # Explicit cuBLAS + native routing backend on architectures without WGMMA.
            _get_ext()
            self._ctx = None
            self._ext = None
            return
        ext = _get_fused_gate_ext()
        bias = router_bias if router_bias is not None else torch.empty(
            0, dtype=torch.bfloat16, device=router_weight.device)
        self._ctx = ext.create_fused_gate_context(router_weight, bias, topk)
        self._ext = ext

    def warmup(self, base_buffer):
        """Create TMA descriptor for input against the full base buffer.

        Call once with the base buffer (not per-bucket views) before CUDA
        graph capture. All per-bucket views share the same data_ptr, so
        one TMA desc covers all bucket sizes. The kernel grid controls
        which rows are actually processed per bucket.

        Args:
            base_buffer: [WB_max, H] BF16 — the full allocated buffer
        """
        if self._generic:
            return
        self._ext.fused_gate_warmup(self._ctx, base_buffer)

    def forward(self, hidden_states, logits=None, topk_indices=None,
                topk_weights=None, num_valid_tokens=-1):
        """Run fused gate: WGMMA GEMM + bias + TopK + Softmax.

        Args:
            hidden_states: [N, K_dim] BF16
            logits: [N, E] FP32 pre-allocated (optional)
            topk_indices: [N, K] int32 pre-allocated (optional)
            topk_weights: [N, K] FP32 pre-allocated (optional)
            num_valid_tokens: only process first N tokens (-1 = all)

        Returns:
            topk_indices: [N, K] int32
            topk_weights: [N, K] FP32
        """
        if self._generic:
            logits = F.linear(
                hidden_states.float(), self._router_weight, self._router_bias
            )
            return gate_topk_softmax_cuda(
                logits,
                topk_indices=topk_indices,
                topk_weights=topk_weights,
                k=self._topk,
                num_valid_tokens=num_valid_tokens,
            )
        _empty = torch.empty(0)
        result = self._ext.fused_gate_forward(
            self._ctx,
            hidden_states,
            logits if logits is not None else _empty,
            topk_indices if topk_indices is not None else _empty,
            topk_weights if topk_weights is not None else _empty,
            num_valid_tokens,
        )
        return result[0], result[1]

    def router_forward(self, hidden_states, logits=None, num_valid_tokens=-1):
        """Run only the BF16 tensor-core router GEMM and return FP32 logits."""
        if self._generic:
            result = F.linear(
                hidden_states.float(), self._router_weight, self._router_bias
            ).float()
            if logits is not None:
                logits.copy_(result)
                return logits
            return result
        result = self._ext.fused_router_forward(
            self._ctx,
            hidden_states,
            logits if logits is not None else torch.empty(0),
            num_valid_tokens,
        )
        return result

    def __del__(self):
        if (hasattr(self, '_ctx') and self._ctx is not None
                and hasattr(self, '_ext')):
            self._ext.destroy_fused_gate_context(self._ctx)


def reduce_weighted_scatter_cuda(
    expert_output, topk_pos, topk_weights, N, H=None, K=4,
    output=None, num_valid_tokens=-1,
):
    """
    CUDA reduce kernel: weighted scatter-add.

    Args:
        expert_output: [total_dispatched, H] BF16
        topk_pos: [N*K] int32 (-1 for non-local)
        topk_weights: [N, K] FP32
        N: number of original tokens
        H: hidden size (auto-detected if None)
        K: top-k (default 4)
        output: [N, H] BF16 pre-allocated output (optional)
        num_valid_tokens: only process first num_valid_tokens tokens (-1 = all)

    Returns:
        output: [N, H] BF16
    """
    ext = _get_ext()

    # Kernel requires FP32 weights for accumulation precision
    if topk_weights.dtype != torch.float32:
        topk_weights = topk_weights.float()

    if H is None:
        H = expert_output.shape[1]
    device = expert_output.device

    if output is None:
        output = torch.empty(N, H, dtype=torch.bfloat16, device=device)

    return ext.reduce_weighted_scatter(
        expert_output, topk_pos, topk_weights,
        N, H, K, output, num_valid_tokens,
    )
