# ---------------------------------------------------------------------------- #
#  BatchGen                                                                     #
#  Copyright (c) 2025-2026 BatchGen Team                                        #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
# ---------------------------------------------------------------------------- #

"""Block Attention Residuals (K3) — serving-path wiring.

K3 REPLACES the classic pre-norm residual body with depth-attention over block
boundaries, so getting this wrong does not fail loudly: it silently changes
every layer's input.  The semantics below are transcribed from the M2 eager
model ``batchgen/models/moonshotai/kimi_k3/model.py``, which is bit-exact to
the HF oracle and is the ground truth for this file:

  * ``prefix_sum`` and ``hidden_states`` DIVERGE — the depth-mix output feeds
    the norms and NEVER the accumulator;
  * at a block boundary (``layer_idx % attn_res_block_size == 0``) the PRE-mix
    ``prefix_sum`` is appended to ``block_residual`` and the accumulator RESETS
    by assignment, not by add;
  * ``block_residual`` is intra-forward scratch, re-zeroed every forward;
  * the mixer is ONE query over ``nb+1`` keys, fp32 interior, with a rank-1 key
    projection (``norm.weight * proj.weight``);
  * the output stage is mixer-THEN-norm, in that order.

The layer body itself already lives in ``model.py``
(``KimiDecoderLayer._forward_attn_residual``); this module supplies the two
pieces the SERVING path was missing — the between-layer carry and the
output-stage mix — plus the mixer both paths share.

Why a carrier exists
--------------------
``KimiLinearModel.forward`` threads ``block_residual`` explicitly and is what
the decode step runs, so decode needs nothing from here.  PREFILL does not go
through it: the worker drives ``model.model.layers`` itself and keeps only
``layer_outputs[0]``, then calls ``model.model.norm`` directly.  Under that
caller nothing seeds ``block_residual``, nothing carries it between layers
(``torch.cat([None, ...])`` dies on layer 0), and the output depth mix is
skipped.  ``batchgen_worker.py`` is core-scope, so the model side closes the
gap itself: :func:`decoder_layer_forward_block_residual` parks the tensor on
:class:`BlockResidualCarrier` between layers, and the pre-hook returned by
:func:`make_output_block_residual_pre_hook` consumes it just before the final
norm.  Every hand-off is checked — a stale, missing or out-of-order carrier
raises rather than quietly producing a different model.

Import-light on purpose (torch only, no relative imports): a test can
file-path load this module without importing ``batchgen`` or ``fla``.
"""

import logging
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# ============================================================================
#  Depth mixer (memory-lean)
# ============================================================================


def fold_attn_res_weight(proj: nn.Linear, norm) -> torch.Tensor:
    """Fold the current rank-1 key projection in FP32.

    Serving folds at phase entry, after the parameter server's final weights
    are installed. Binding the skeleton can precede installation and would
    leave a stale fold. Refresh on every entry, including after weight reloads.
    """
    return (norm.weight.float() * proj.weight.squeeze(0).float()).contiguous()


def refresh_attn_res_score_weight(proj: nn.Linear, norm) -> None:
    folded = fold_attn_res_weight(proj, norm)
    cached = getattr(norm, "_attn_res_score_weight_fp32", None)
    if cached is None:
        norm._attn_res_score_weight_fp32 = folded
    else:
        # Retained decode graphs still read the original buffer address.
        cached.copy_(folded)


def attn_res_score_weight(proj: nn.Linear, norm) -> torch.Tensor:
    cached = getattr(norm, "_attn_res_score_weight_fp32", None)
    if cached is None:
        # Standalone mixers and synthetic Triton prewarm have no phase owner.
        return fold_attn_res_weight(proj, norm)
    return cached


def _apply_attn_res_eager(prefix_sum: torch.Tensor,
                          block_residual: torch.Tensor,
                          proj: nn.Linear,
                          norm,
                          chunk_size: int = 1024) -> torch.Tensor:
    """Memory-lean Block-Attention-Residual depth mixer.

    Port of ``kimi_k3/model.py::_apply_attn_res_lean`` (M2), gated against the
    unchunked reference at max_abs < 1e-6 in fp32
    (tests/test_kimi_k3_model.py::test_attn_res_lean_equiv).  That is a
    tolerance, NOT bit equality — see the note on the reference for the
    ragged-final-chunk measurement.

    Per token: 1 query over ``nb+1`` keys, fp32 throughout;
    ``scores[:, j] = (v_j * rsqrt(mean(v_j^2) + eps)) . w`` with
    ``w = norm.weight * proj.weight``; the value matmul uses the UNNORMALIZED
    fp32 ``v``.  Every op is token-parallel — which is also why packing needs
    no per-sequence awareness here — so the mixer runs in token CHUNKS with the
    verbatim reference op order inside each chunk.

    MEMORY, MEASURED (H20, real K3 scale H=7168, nb=8, bf16 in/out, chunk 1024,
    under ``torch.inference_mode``; peak EXTRA device allocation over the call):

        T =  1024   770 MiB        T =  8192    994 MiB
        T =  2048   910 MiB        T = 32768   1330 MiB

    Nothing of shape ``(T, nb+1, hidden)`` is materialized in fp32, and that is
    the win: the fp32 part is ``O(chunk_size * (nb+1) * hidden)`` per live
    tensor.  But do NOT read that as "one 252 MiB buffer, independent of T" —
    several fp32 chunk tensors are live at once (``v``, ``v.pow(2)``, ``k``,
    ``k*w``, plus the bf16 ``cat``), giving a ~0.75 GiB floor, and ``out`` is
    ``torch.empty_like(prefix_sum)``, i.e. ``O(T * hidden)`` on top.

    ``torch.inference_mode`` is load-bearing, not incidental: with grad enabled
    the same call reaches 16.8 GiB at T=32768, because ``proj.weight`` is a leaf
    Parameter and autograd pins every chunk's ``v``/``k``.  The worker's
    prepack-prefill loop is inside ``with torch.inference_mode()``
    (batchgen_worker.py:6939) — any new caller must be too.

    Args:
        prefix_sum: ``(num_tokens, hidden)``.
        block_residual: ``(num_tokens, num_blocks, hidden)``; num_blocks may
            be 0, in which case this is a 1-key softmax (identity on ``v``).
        proj: the stage's ``*_res_proj`` (``nn.Linear(hidden, 1, bias=False)``).
        norm: the stage's ``*_res_norm`` (RMSNorm with ``variance_epsilon``).

    Returns:
        ``(num_tokens, hidden)`` in ``prefix_sum``'s dtype.
    """
    num_tokens, hidden = prefix_sum.shape
    eps = norm.variance_epsilon
    w = attn_res_score_weight(proj, norm)
    resident_tile = getattr(norm, "_resident_prefill_token_tile", None)
    if resident_tile is not None:
        chunk_size = min(int(chunk_size), int(resident_tile))
    out = torch.empty_like(prefix_sum)
    for start in range(0, num_tokens, chunk_size):
        end = min(start + chunk_size, num_tokens)
        v = torch.cat(
            (block_residual[start:end], prefix_sum[start:end].unsqueeze(1)),
            dim=1).float()                                   # (c, nb+1, H) fp32
        k = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps)
        # k is dead after scoring. Multiplying it in place preserves the same
        # elementwise FP32 product and hidden-axis reduction while avoiding a
        # second (c, nb+1, H) temporary (140 MiB at W2, nb+1=5).
        k.mul_(w)
        scores = k.sum(-1)                                   # (c, nb+1)
        del k
        probs = scores.softmax(-1).unsqueeze(1)              # (c, 1, nb+1)
        out[start:end] = torch.matmul(probs, v).squeeze(1).to(out.dtype)
    return out


def _apply_attn_res_local(prefix_sum: torch.Tensor,
                          block_residual: torch.Tensor,
                          proj: nn.Linear,
                          norm,
                          chunk_size: int = 1024) -> torch.Tensor:
    """Use the fused K3 CUDA mixer when supported, else the eager fallback."""
    if prefix_sum.is_cuda and not torch.is_grad_enabled():
        # Lazy import keeps this module torch-only for CPU model and source
        # tests on machines where Triton is intentionally not installed.
        from .attn_residual_triton import (
            mix_attn_residual_triton,
            supports_attn_residual_triton,
        )

        if supports_attn_residual_triton(prefix_sum, block_residual):
            return mix_attn_residual_triton(
                prefix_sum, block_residual, proj, norm
            )
    return _apply_attn_res_eager(
        prefix_sum, block_residual, proj, norm, chunk_size
    )


def gather_attn_residual_rows(prefix_sum: torch.Tensor,
                              block_residual: torch.Tensor,
                              norm) -> torch.Tensor:
    """Restore a sharded prefix before a block-boundary bank snapshot."""
    row_group = getattr(norm, "_streamed_sp8_row_group", None)
    if row_group is None or prefix_sum.shape[0] == block_residual.shape[0]:
        return prefix_sum

    group_size, group_rank, group = row_group
    from .moe_tp_reshard import (
        all_gather_rows,
        balanced_row_split,
    )

    global_rows = block_residual.shape[0]
    start, end = balanced_row_split(global_rows, group_size)[group_rank]
    if prefix_sum.shape[0] != end - start:
        raise ValueError(
            "sharded attention-residual prefix has the wrong local row count"
        )
    return all_gather_rows(
        prefix_sum,
        global_rows,
        group_size,
        group_rank,
        group,
    )


def apply_attn_res(prefix_sum: torch.Tensor,
                   block_residual: torch.Tensor,
                   proj: nn.Linear,
                   norm,
                   chunk_size: int = 1024) -> torch.Tensor:
    """Apply the depth mixer, row-sharded during streamed-SP8 TP8 prefill.

    The mixer is independent in the token axis. The prefill strategy therefore
    gives each TP rank a disjoint contiguous row slice, runs the unchanged
    local implementation, and all-gathers the rows needed by the next
    head-parallel attention/MLP. Decode and every non-streamed path leave the
    strategy attribute absent and execute the original full-row body.
    """
    row_group = getattr(norm, "_streamed_sp8_row_group", None)
    profiler = getattr(norm, "_streamed_sp8_profiler", None)
    if (
        profiler is not None
        and not profiler._prefill_profile_enabled
    ):
        profiler = None
    span = profiler.begin_profile_span() if profiler is not None else None

    if row_group is None:
        output = _apply_attn_res_local(
            prefix_sum, block_residual, proj, norm, chunk_size
        )
    else:
        group_size, group_rank, group = row_group
        from .moe_tp_reshard import (
            all_gather_rows,
            balanced_row_split,
            scatter_rows,
        )

        global_rows = block_residual.shape[0]
        start, end = balanced_row_split(global_rows, group_size)[group_rank]
        local_rows = end - start
        if prefix_sum.shape[0] == global_rows:
            local_prefix = scatter_rows(prefix_sum, group_size, group_rank)
        elif prefix_sum.shape[0] == local_rows:
            local_prefix = prefix_sum
        else:
            raise ValueError(
                "attention-residual prefix is neither full nor this rank's "
                "balanced row shard"
            )
        local_residual = scatter_rows(
            block_residual, group_size, group_rank
        )
        local_output = _apply_attn_res_local(
            local_prefix, local_residual, proj, norm, chunk_size
        )
        if getattr(norm, "_streamed_sp8_keep_sharded", False):
            output = local_output
        else:
            order_wait = getattr(norm, "_streamed_sp8_order_wait", None)
            if order_wait is not None:
                # The previous layer opened the cross-node weight gate after
                # its MoE. This gather is now the next TP8 collective, so it
                # must observe the same cross-then-TP host issue order.
                order_wait()
            output = all_gather_rows(
                local_output,
                global_rows,
                group_size,
                group_rank,
                group,
            )

    if profiler is not None:
        profiler.end_profile_span(
            getattr(norm, "_streamed_sp8_profile_name", "depth_mix"),
            span,
        )
    return output


def _rmsnorm_weight_and_eps(ln_module):
    """Extract (weight, eps) from a plain RMSNorm module, or None if custom/hooked."""
    if getattr(ln_module, "_forward_hooks", None):
        return None
    pre_hooks = getattr(ln_module, "_forward_pre_hooks", None)
    if pre_hooks:
        # The output block-residual pre-hook is a no-op whenever the explicit
        # threading / CUDA-graph path is active (carrier is empty).
        if BlockResidualCarrier.peek() is not None or not all(
            getattr(hook, "_is_output_block_residual_pre_hook", False)
            for hook in pre_hooks.values()
        ):
            return None
    weight = getattr(ln_module, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 1:
        return None
    eps = getattr(ln_module, "variance_epsilon", None)
    if eps is None:
        eps = getattr(ln_module, "eps", None)
    if eps is None:
        return None
    return weight, float(eps)


def apply_attn_res_rmsnorm_nvls(
    collective, inputs, prefix, block_residual, proj, res_norm, ln_module,
    *, prefix_out=None, write_prefix_out=True,
):
    """Bind phase-owned score weights to an NVLS residual collective.

    ``inputs`` contains either the AR partial or the AG slice and addend.
    The caller selects this only for the replicated whole-model graph.
    """
    ln_params = _rmsnorm_weight_and_eps(ln_module)
    if ln_params is None:
        raise ValueError("NVLS attention residual requires RMSNorm weights and epsilon")
    ln_weight, ln_eps = ln_params
    cw = attn_res_score_weight(proj, res_norm)
    if cw.dtype != torch.float32:
        raise ValueError("NVLS attention residual score weight must be FP32")
    norm_out = torch.empty(
        (block_residual.shape[0], block_residual.shape[2]),
        dtype=block_residual.dtype, device=block_residual.device,
    )
    return collective(
        *inputs, prefix, block_residual, cw, ln_weight,
        float(res_norm.variance_epsilon), float(ln_eps), norm_out,
        prefix_out=prefix_out, write_prefix_out=write_prefix_out,
    )


def apply_attn_res_rmsnorm(
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    proj: nn.Linear,
    res_norm,
    ln_module,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Apply K3 depth mixer followed by RMSNorm, fused into one Triton kernel on CUDA."""
    row_group = getattr(res_norm, "_streamed_sp8_row_group", None)
    profiler = getattr(res_norm, "_streamed_sp8_profiler", None)
    profiler_active = profiler is not None and bool(
        getattr(profiler, "_prefill_profile_enabled", False)
    )
    if (
        row_group is None
        and prefix_sum.is_cuda
        and not torch.is_grad_enabled()
    ):
        ln_params = _rmsnorm_weight_and_eps(ln_module)
        if ln_params is not None:
            ln_weight, ln_eps = ln_params
            try:
                from batchgen_kernels.attention.attn_res_rmsnorm import (
                    attn_res_rmsnorm_cuda,
                    supports_attn_res_rmsnorm_cuda,
                )
            except ImportError as exc:
                logger.warning("CUDA attn_res_rmsnorm kernel unavailable: %s", exc)
                supports_attn_res_rmsnorm_cuda = None
                attn_res_rmsnorm_cuda = None
            if supports_attn_res_rmsnorm_cuda is not None:
                cw = attn_res_score_weight(proj, res_norm)
                if supports_attn_res_rmsnorm_cuda(prefix_sum, block_residual, cw, ln_weight):
                    span = profiler.begin_profile_span() if profiler_active else None
                    out = attn_res_rmsnorm_cuda(
                        prefix_sum,
                        block_residual,
                        cw,
                        ln_weight,
                        float(res_norm.variance_epsilon),
                        float(ln_eps),
                        add_mode=0,
                    )
                    if profiler_active:
                        profiler.end_profile_span(
                            getattr(res_norm, "_streamed_sp8_profile_name", "depth_mix"),
                            span,
                        )
                    return out
            from .attn_residual_triton import (
                mix_attn_residual_rmsnorm_triton,
                supports_attn_residual_triton,
            )

            if (
                supports_attn_residual_triton(prefix_sum, block_residual)
                and ln_weight.device == prefix_sum.device
                and ln_weight.shape[0] == prefix_sum.shape[1]
            ):
                span = profiler.begin_profile_span() if profiler_active else None
                out = mix_attn_residual_rmsnorm_triton(
                    prefix_sum, block_residual, proj, res_norm, ln_weight, ln_eps
                )
                if profiler_active:
                    profiler.end_profile_span(
                        getattr(res_norm, "_streamed_sp8_profile_name", "depth_mix"),
                        span,
                    )
                return out
    mixed = apply_attn_res(prefix_sum, block_residual, proj, res_norm, chunk_size)
    return ln_module(mixed)


def apply_attn_res_rmsnorm_add(
    prefix_sum: torch.Tensor,
    add_src: torch.Tensor,
    block_residual: torch.Tensor,
    proj: nn.Linear,
    res_norm,
    ln_module,
    *,
    add_src2: Optional[torch.Tensor] = None,
    in_place: bool = False,
    prefix_out: Optional[torch.Tensor] = None,
    write_prefix_out: bool = True,
    chunk_size: int = 1024,
):
    """Apply ``(prefix_sum + add_src [+ add_src2])`` followed by K3 depth mixer + RMSNorm.

    Returns ``(normed_output, updated_prefix_sum_or_none)``. On CUDA with
    supported K3 shapes, fuses the residual add (or 2-term add), depth mix,
    and RMSNorm into one single-pass multi-warp CUDA kernel (with Triton
    fallback for shapes outside the CUDA kernel's contract) while optionally
    writing ``updated_prefix_sum`` in the same memory pass.
    """
    row_group = getattr(res_norm, "_streamed_sp8_row_group", None)
    profiler = getattr(res_norm, "_streamed_sp8_profiler", None)
    profiler_active = profiler is not None and bool(
        getattr(profiler, "_prefill_profile_enabled", False)
    )
    if (
        row_group is None
        and prefix_sum.is_cuda
        and add_src.is_cuda
        and (add_src2 is None or add_src2.is_cuda)
        and not torch.is_grad_enabled()
    ):
        ln_params = _rmsnorm_weight_and_eps(ln_module)
        if ln_params is not None:
            ln_weight, ln_eps = ln_params
            target_out = prefix_out if prefix_out is not None else (
                prefix_sum if in_place else None
            )
            try:
                from batchgen_kernels.attention.attn_res_rmsnorm import (
                    attn_res_rmsnorm_cuda,
                    supports_attn_res_rmsnorm_cuda,
                )
            except ImportError as exc:
                logger.warning("CUDA attn_res_rmsnorm kernel unavailable: %s", exc)
                supports_attn_res_rmsnorm_cuda = None
                attn_res_rmsnorm_cuda = None
            if supports_attn_res_rmsnorm_cuda is not None:
                cw = attn_res_score_weight(proj, res_norm)
                out_prefix = (
                    (target_out if target_out is not None else torch.empty_like(prefix_sum))
                    if write_prefix_out
                    else None
                )
                if (
                    add_src.shape == prefix_sum.shape
                    and (add_src2 is None or add_src2.shape == prefix_sum.shape)
                    and supports_attn_res_rmsnorm_cuda(
                        prefix_sum,
                        block_residual,
                        cw,
                        ln_weight,
                        add_src=add_src,
                        add_src2=add_src2,
                        prefix_out=out_prefix,
                    )
                ):
                    span = profiler.begin_profile_span() if profiler_active else None
                    normed = attn_res_rmsnorm_cuda(
                        prefix_sum,
                        block_residual,
                        cw,
                        ln_weight,
                        float(res_norm.variance_epsilon),
                        float(ln_eps),
                        add_mode=3 if add_src2 is not None else 1,
                        add_src=add_src,
                        add_src2=add_src2,
                        prefix_out=out_prefix,
                        write_prefix_out=bool(write_prefix_out),
                    )
                    if profiler_active:
                        profiler.end_profile_span(
                            getattr(res_norm, "_streamed_sp8_profile_name", "depth_mix"),
                            span,
                        )
                    return normed, out_prefix
            eff_add = (add_src + add_src2) if add_src2 is not None else add_src
            from .attn_residual_triton import (
                mix_attn_residual_rmsnorm_add_triton,
                supports_attn_residual_triton,
            )

            if (
                supports_attn_residual_triton(prefix_sum, block_residual)
                and eff_add.shape == prefix_sum.shape
                and eff_add.dtype == prefix_sum.dtype
                and eff_add.device == prefix_sum.device
                and eff_add.stride(1) == 1
                and ln_weight.device == prefix_sum.device
                and ln_weight.shape[0] == prefix_sum.shape[1]
            ):
                span = profiler.begin_profile_span() if profiler_active else None
                res = mix_attn_residual_rmsnorm_add_triton(
                    prefix_sum,
                    eff_add,
                    block_residual,
                    proj,
                    res_norm,
                    ln_weight,
                    ln_eps,
                    prefix_out=target_out,
                    write_prefix_out=write_prefix_out,
                )
                if profiler_active:
                    profiler.end_profile_span(
                        getattr(res_norm, "_streamed_sp8_profile_name", "depth_mix"),
                        span,
                    )
                return res
    eff_add = (add_src + add_src2) if add_src2 is not None else add_src
    if in_place and prefix_out is None and write_prefix_out:
        prefix_sum.add_(eff_add)
        updated_prefix = prefix_sum
    else:
        updated_prefix = prefix_sum + eff_add
    if write_prefix_out and prefix_out is not None:
        prefix_out.copy_(updated_prefix)
        updated_out = prefix_out
    else:
        updated_out = updated_prefix if write_prefix_out else None
    normed = apply_attn_res_rmsnorm(
        updated_prefix, block_residual, proj, res_norm, ln_module, chunk_size
    )
    return normed, updated_out


def apply_attn_res_rmsnorm_gathered_add(
    prefix_sum: torch.Tensor,
    add_src: torch.Tensor,
    idx: torch.Tensor,
    valid: torch.Tensor,
    block_residual: torch.Tensor,
    proj: nn.Linear,
    res_norm,
    ln_module,
    *,
    prefix_out: Optional[torch.Tensor] = None,
    write_prefix_out: bool = True,
    chunk_size: int = 1024,
):
    """Apply ``add_gathered_rows_masked`` followed by K3 depth mixer + RMSNorm.

    Returns ``(normed_output, updated_prefix_or_none)``. When ``prefix_out`` is
    supplied (e.g. a boundary column of ``block_residual``), writes the updated
    prefix directly into that buffer in the same kernel launch.
    """
    row_group = getattr(res_norm, "_streamed_sp8_row_group", None)
    profiler = getattr(res_norm, "_streamed_sp8_profiler", None)
    profiler_active = profiler is not None and bool(
        getattr(profiler, "_prefill_profile_enabled", False)
    )
    if (
        row_group is None
        and prefix_sum.is_cuda
        and add_src.is_cuda
        and not torch.is_grad_enabled()
    ):
        ln_params = _rmsnorm_weight_and_eps(ln_module)
        if ln_params is not None:
            ln_weight, ln_eps = ln_params
            try:
                from batchgen_kernels.attention.attn_res_rmsnorm import (
                    attn_res_rmsnorm_cuda,
                    supports_attn_res_rmsnorm_cuda,
                )
            except ImportError as exc:
                logger.warning("CUDA attn_res_rmsnorm kernel unavailable: %s", exc)
                supports_attn_res_rmsnorm_cuda = None
                attn_res_rmsnorm_cuda = None
            if supports_attn_res_rmsnorm_cuda is not None:
                cw = attn_res_score_weight(proj, res_norm)
                out_prefix = (
                    (prefix_out if prefix_out is not None else torch.empty_like(prefix_sum))
                    if write_prefix_out
                    else None
                )
                if (
                    idx.is_cuda
                    and idx.dtype == torch.int64
                    and idx.is_contiguous()
                    and idx.shape == (prefix_sum.shape[0],)
                    and valid.is_cuda
                    and valid.dtype == torch.int32
                    and valid.is_contiguous()
                    and valid.shape == (prefix_sum.shape[0],)
                    and supports_attn_res_rmsnorm_cuda(
                        prefix_sum,
                        block_residual,
                        cw,
                        ln_weight,
                        add_src=add_src,
                        prefix_out=out_prefix,
                    )
                ):
                    span = profiler.begin_profile_span() if profiler_active else None
                    normed = attn_res_rmsnorm_cuda(
                        prefix_sum,
                        block_residual,
                        cw,
                        ln_weight,
                        float(res_norm.variance_epsilon),
                        float(ln_eps),
                        add_mode=2,
                        add_src=add_src,
                        idx=idx,
                        valid=valid,
                        prefix_out=out_prefix,
                        write_prefix_out=bool(write_prefix_out),
                    )
                    if profiler_active:
                        profiler.end_profile_span(
                            getattr(res_norm, "_streamed_sp8_profile_name", "depth_mix"),
                            span,
                        )
                    return normed, out_prefix
            from .attn_residual_triton import (
                mix_attn_residual_rmsnorm_gathered_add_triton,
                supports_attn_residual_triton,
            )

            if (
                supports_attn_residual_triton(prefix_sum, block_residual)
                and add_src.ndim == 2
                and add_src.shape[1] == prefix_sum.shape[1]
                and add_src.dtype == prefix_sum.dtype
                and add_src.device == prefix_sum.device
                and add_src.stride(1) == 1
                and ln_weight.device == prefix_sum.device
                and ln_weight.shape[0] == prefix_sum.shape[1]
            ):
                span = profiler.begin_profile_span() if profiler_active else None
                res = mix_attn_residual_rmsnorm_gathered_add_triton(
                    prefix_sum,
                    add_src,
                    idx,
                    valid,
                    block_residual,
                    proj,
                    res_norm,
                    ln_weight,
                    ln_eps,
                    prefix_out=prefix_out,
                    write_prefix_out=write_prefix_out,
                )
                if profiler_active:
                    profiler.end_profile_span(
                        getattr(res_norm, "_streamed_sp8_profile_name", "depth_mix"),
                        span,
                    )
                return res
    gathered = add_src.index_select(0, idx)
    gathered = gathered * (valid != 0).to(prefix_sum.dtype).unsqueeze(-1)
    updated_prefix = prefix_sum + gathered
    if write_prefix_out and prefix_out is not None:
        prefix_out.copy_(updated_prefix)
        updated_out = prefix_out
    else:
        updated_out = updated_prefix if write_prefix_out else None
    normed = apply_attn_res_rmsnorm(
        updated_prefix, block_residual, proj, res_norm, ln_module, chunk_size
    )
    return normed, updated_out


# ============================================================================
#  Preallocated block_residual scratch
# ============================================================================


def num_block_residual_columns(num_hidden_layers: int,
                               attn_res_block_size: int) -> int:
    """How many block boundaries one whole-stack pass crosses.

    A boundary is a layer with ``layer_idx % attn_res_block_size == 0``, so over
    ``range(num_hidden_layers)`` there are ``ceil(L / block_size)`` of them:
    K3's 93 layers at block size 12 give **8** (layers 0, 12, 24, ..., 84), and
    the SYN-25 test config's 25 layers at block size 3 give 9 (0, 3, ..., 24).
    """
    num_hidden_layers = int(num_hidden_layers)
    attn_res_block_size = int(attn_res_block_size)
    return -(-num_hidden_layers // attn_res_block_size)


class BlockResidualBuffer:
    """One preallocated ``(num_tokens, num_columns, hidden)`` scratch tensor.

    WHY.  The boundary append used to be
    ``torch.cat([block_residual, snapshot], dim=1)``, which allocates the
    ``(S, nb+1, H)`` result while the ``(S, nb, H)`` input is still live.  At
    S=131,072 / H=7168 / bf16 the last boundary (layer 84) therefore held
    12.25 + 14.00 GiB simultaneously, and seven earlier boundaries each churned
    a full reallocation — ``PREFILL_MEMORY_AUDIT.md`` §4/§7 fix 3.  Writing
    column ``nb`` of a buffer that already exists removes the transient and the
    seven intermediate allocations both.

    WHAT IS THREADED IS STILL A PLAIN TENSOR, and still exactly the tensor the
    ``cat`` produced.  :meth:`append` hands back the NARROWED view
    ``buf[:, :nb+1]`` — never the whole buffer.  That is the trap in this
    optimisation and the reason the narrowing is not optional: every consumer
    reads ``block_residual.shape[1]`` as "boundaries seen so far" (the
    ``shape[1] > 0`` gate in ``KimiDecoderLayer._forward_attn_residual``, the
    ``block_residual[start:end]`` read in :func:`apply_attn_res`, the worker's
    ``bres=`` memory log), and a caller handed the full ``(S, 8, H)`` buffer
    would mix eight all-zero keys into layer 0's depth-attention and silently
    compute a different model.

    BIT-EXACTNESS.  The in-place path is a same-dtype ``copy_`` of exactly the
    bytes ``cat`` would have copied into exactly the same logical column, so the
    view's *values* are identical.  Consumers immediately re-``cat`` a token
    slice of it into a fresh contiguous fp32 tensor, so the differing strides
    never reach a reduction: ``apply_attn_res``'s ``v`` is byte-identical and
    identically laid out either way.  Nothing is reassociated and no op order
    changes.  Gated by ``torch.equal`` over a full 93-layer / 8-boundary drive
    in ``tests/test_kimi_k3_block_residual_prealloc.py``.

    Process-wide class state, like :class:`BlockResidualCarrier`: one decoder
    stack is driven at a time and this scratch never outlives one pass.
    :meth:`append` writes in place ONLY when handed back the exact view it last
    produced; a caller-built ``block_residual`` (a test, or any caller that did
    not go through :meth:`seed`) falls through to the original ``torch.cat`` and
    is unaffected.  Everything that *is* on the buffer path is hard-checked.
    """

    _buf: Optional[torch.Tensor] = None
    _view: Optional[torch.Tensor] = None
    _pending_add: Optional[torch.Tensor] = None
    _pending_layer: Optional[int] = None
    _defer_ffn_add_active: bool = False

    @classmethod
    def reset(cls) -> None:
        """Drop the buffer.

        MUST run at the end of every pass, not only on phase switches.  The
        buffer is class state, so unlike the plain local it replaced it does
        NOT die when the prefill frame returns: at S=131,072 / H=7168 / bf16 it
        would otherwise keep 14.00 GiB pinned across ``configure_decoding()``
        and the resident-EP build that follows it, until the first decode step
        reseeded it.  That is a regression the ``cat`` form could not have —
        which is why :meth:`BlockResidualCarrier.reset` calls this, and why
        ``take()`` (end of a carried pass) and ``KimiLinearModel.forward`` (end
        of an explicitly-threaded pass) both go through it.  The narrowed view
        the consumer is holding keeps the storage alive for exactly as long as
        the output depth mix needs it, and no longer.
        """
        cls._buf = None
        cls._view = None
        cls._pending_add = None
        cls._pending_layer = None
        cls._defer_ffn_add_active = False

    @classmethod
    def stash_pending_add(cls, layer_idx: int, tensor: torch.Tensor) -> None:
        """Park ``ffn_out`` from ``layer_idx`` for layer ``layer_idx + 1``."""
        if cls._pending_add is not None:
            raise RuntimeError(
                "block_residual pending_add already occupied by layer {} when "
                "layer {} tried to stash".format(cls._pending_layer, layer_idx)
            )
        cls._pending_add = tensor
        cls._pending_layer = int(layer_idx)

    @classmethod
    def take_pending_add(cls, layer_idx: int) -> Optional[torch.Tensor]:
        """Consume ``ffn_out`` deferred from ``layer_idx - 1``, if any."""
        pending = cls._pending_add
        if pending is None:
            return None
        if cls._pending_layer != int(layer_idx) - 1:
            stale = cls._pending_layer
            cls._pending_add = None
            cls._pending_layer = None
            raise RuntimeError(
                "block_residual pending_add out of order: layer {} expected "
                "layer {} but found layer {}".format(
                    layer_idx, int(layer_idx) - 1, stale
                )
            )
        cls._pending_add = None
        cls._pending_layer = None
        return pending

    @classmethod
    def reserve_boundary_column(cls, block_residual: torch.Tensor):
        """Return ``(target_col, next_view)`` for fused boundary writes, or None."""
        if cls._view is None or block_residual is not cls._view:
            return None
        buf = cls._buf
        num_blocks = block_residual.shape[1]
        if num_blocks >= buf.shape[1]:
            raise RuntimeError(
                "block_residual overflow: boundary {} of a buffer sized for {} "
                "boundaries. num_block_residual_columns() disagrees with the "
                "layer stack actually being driven — the depth-attention would "
                "silently drop this block.".format(num_blocks + 1, buf.shape[1])
            )
        return buf[:, num_blocks], buf[:, :num_blocks + 1]

    @classmethod
    def commit_boundary_column(cls, next_view: torch.Tensor) -> torch.Tensor:
        """Advance the active narrowed view after a fused boundary write."""
        cls._view = next_view
        return next_view

    @classmethod
    def seed(cls, num_tokens: int, hidden: int, num_columns: int, *,
             dtype: torch.dtype, device) -> torch.Tensor:
        """Allocate this pass's buffer; return its ZERO-column view.

        ``torch.zeros``, not ``torch.empty``, and a fresh allocation every pass:
        ``block_residual`` is intra-forward scratch that must be re-zeroed each
        forward (M2 pins this as ``test_forward_twice_identical``), and in a
        server the untouched columns of a recycled buffer would otherwise hold
        another request's activations.  The memset is ~14 GiB once per prefill
        micro-batch against a multi-second prefill.

        :meth:`reset` runs FIRST so our reference to the previous pass's buffer
        is gone before the next one is allocated — otherwise the two are briefly
        co-live, which is the very doubling this class exists to remove.
        """
        cls.reset()
        buf = torch.zeros(int(num_tokens), int(num_columns), int(hidden),
                          dtype=dtype, device=device)
        cls._buf = buf
        cls._view = buf[:, :0]
        return cls._view

    @classmethod
    def append(cls, block_residual: torch.Tensor,
               column: torch.Tensor) -> torch.Tensor:
        """Append ``column`` ``(num_tokens, hidden)`` as the next boundary.

        Equivalent, value for value, to
        ``torch.cat([block_residual, column.unsqueeze(1)], dim=1)``.
        """
        if cls._view is None or block_residual is not cls._view:
            # Not our buffer: a caller that built its own block_residual and
            # never went through seed(). Same result, no preallocation win.
            return torch.cat([block_residual, column.unsqueeze(1)], dim=1)

        buf = cls._buf
        num_blocks = block_residual.shape[1]
        if num_blocks >= buf.shape[1]:
            raise RuntimeError(
                "block_residual overflow: boundary {} of a buffer sized for {} "
                "boundaries. num_block_residual_columns() disagrees with the "
                "layer stack actually being driven — the depth-attention would "
                "silently drop this block.".format(num_blocks + 1, buf.shape[1]))
        if column.shape != (buf.shape[0], buf.shape[2]):
            raise RuntimeError(
                "block_residual column shape {} does not fit the buffer's "
                "(num_tokens, hidden) = {}.".format(
                    tuple(column.shape), (buf.shape[0], buf.shape[2])))
        if column.dtype != buf.dtype:
            raise RuntimeError(
                "block_residual column dtype {} != buffer dtype {}; the cat "
                "this replaces would have refused too.".format(
                    column.dtype, buf.dtype))

        buf[:, num_blocks].copy_(column)
        cls._view = buf[:, :num_blocks + 1]
        return cls._view


# ============================================================================
#  Between-layer carry for callers that drive the decoder stack directly
# ============================================================================


class BlockResidualCarrier:
    """Intra-forward scratch parking spot for ``block_residual``.

    Process-wide class state, like the ``AttnWrapperBase`` per-step contract:
    one decoder stack is driven at a time, in ascending layer order, and
    ``block_residual`` never outlives a single pass.  Used ONLY by callers that
    do not thread ``block_residual`` themselves (the worker's prepack-prefill
    loop); ``KimiLinearModel.forward`` passes it explicitly and never touches
    the carrier.
    """

    #: Number of decoder layers in one pass; set by the PSM. The output hook
    #: refuses to mix unless the last layer to fill the carrier was the last
    #: layer of the stack.
    num_layers: Optional[int] = None

    #: Number of block boundaries one pass crosses = the preallocated
    #: block_residual buffer's column count; set by the PSM alongside
    #: ``num_layers``.
    num_columns: Optional[int] = None

    _block_residual: Optional[torch.Tensor] = None
    _last_layer: Optional[int] = None

    @classmethod
    def configure(cls, num_layers: int, attn_res_block_size: int) -> None:
        cls.num_layers = int(num_layers)
        cls.num_columns = num_block_residual_columns(
            num_layers, attn_res_block_size)
        cls.reset()

    @classmethod
    def reset(cls) -> None:
        """Drop any parked scratch — the view AND the buffer behind it.

        "The pass is over" is one fact, so it has one switch.  Freeing only the
        carrier's view would leave :class:`BlockResidualBuffer` holding the
        whole ``(S, 8, H)`` allocation (14.00 GiB at S=131,072) as class state
        long after the prefill frame returned; see
        :meth:`BlockResidualBuffer.reset`.
        """
        cls._block_residual = None
        cls._last_layer = None
        BlockResidualBuffer.reset()

    @classmethod
    def peek(cls) -> Optional[torch.Tensor]:
        """Read the parked scratch without consuming it (tests/diagnostics)."""
        return cls._block_residual

    @classmethod
    def borrow(cls, layer_idx: int, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return the ``block_residual`` layer ``layer_idx`` must consume.

        Layer 0 RE-ZEROES it — ``block_residual`` is per-forward scratch, and
        carrying it across forwards is exactly the mutation the M2 suite pins
        (``test_forward_twice_identical``).  It also allocates the whole pass's
        :class:`BlockResidualBuffer` and returns its zero-column view, so the
        boundary appends never reallocate.
        """
        if layer_idx == 0:
            if cls.num_columns is None:
                raise RuntimeError(
                    "BlockResidualCarrier.configure(num_layers, "
                    "attn_res_block_size) was never called; the block_residual "
                    "buffer cannot be sized.")
            batch, seq_len, hidden = hidden_states.shape
            # Drop last pass's view AND buffer BEFORE seeding, so the old
            # allocation is not still live while the new one is made.
            cls.reset()
            cls._block_residual = BlockResidualBuffer.seed(
                batch * seq_len, hidden, cls.num_columns,
                dtype=hidden_states.dtype, device=hidden_states.device)
            return cls._block_residual
        if cls._last_layer != layer_idx - 1 or cls._block_residual is None:
            raise RuntimeError(
                "Block-residual carrier out of order: layer {} asked for the "
                "carrier but the last layer to fill it was {}. The K3 decoder "
                "stack must be driven whole, in ascending layer order, one "
                "pass at a time — block_residual is intra-forward scratch and "
                "cannot be resumed or shared between passes.".format(
                    layer_idx, cls._last_layer))
        return cls._block_residual

    @classmethod
    def stash(cls, layer_idx: int, block_residual: torch.Tensor) -> None:
        cls._block_residual = block_residual
        cls._last_layer = int(layer_idx)

    @classmethod
    def take(cls) -> Optional[torch.Tensor]:
        """Consume the parked scratch at the end of a pass.

        Returns None when nothing is parked — that is the explicit-threading
        caller (``KimiLinearModel.forward``), which has already applied the
        output mix itself; the hook must then do nothing rather than mix twice.
        """
        block_residual = cls._block_residual
        if block_residual is None:
            return None
        if cls.num_layers is None:
            raise RuntimeError(
                "BlockResidualCarrier.configure(num_layers, "
                "attn_res_block_size) was never called; the output depth mix "
                "cannot verify the stack ran to the end.")
        if cls._last_layer != cls.num_layers - 1:
            raise RuntimeError(
                "Block-residual carrier is stale: the output depth mix was "
                "reached with block_residual last written by layer {}, not by "
                "the final layer {}. A partial or aborted decoder pass left "
                "scratch behind.".format(cls._last_layer, cls.num_layers - 1))
        cls.reset()
        return block_residual


def decoder_layer_forward_block_residual(
    self,
    hidden_states: torch.Tensor,
    attention_mask=None,
    position_ids=None,
    past_key_values=None,
    cu_seqlens=None,
    block_residual: Optional[torch.Tensor] = None,
    **kwargs,
):
    """Serving replacement for ``KimiDecoderLayer.forward`` (K3 only).

    Installed by the PSM via ``types.MethodType``. Supports both calling
    conventions and returns ``(prefix_sum, block_residual)`` for both, so
    ``layer_outputs[0]`` is the prefix_sum either way:

      * EXPLICIT — ``block_residual`` is passed in (``KimiLinearModel.forward``,
        i.e. the decode step). The carrier is not touched.
      * CARRIED — ``block_residual`` is None (the worker's prepack-prefill
        loop). It is taken from and parked back on
        :class:`BlockResidualCarrier`.
    """
    # A trailing empty prepack chunk has no depth history to carry and
    # launches no local kernels. EP ranks still serve their peers' tokens.
    if block_residual is None and hidden_states.numel() == 0:
        moe = getattr(self, "block_sparse_moe", None)
        if moe is not None:
            hidden_states = moe(hidden_states)
        return hidden_states, None
    carried = block_residual is None
    if carried:
        block_residual = BlockResidualCarrier.borrow(self.layer_idx, hidden_states)

    # On explicit serving prefill passes backed by BlockResidualBuffer (all
    # layers before the final layer), allow the layer body to defer
    # ``prefix_sum.add_(ffn_out)`` into the next layer's fused
    # ``apply_attn_res_rmsnorm_add`` pass. The final layer always materializes
    # ``prefix_sum + ffn_out`` before the output depth mix.
    prev_defer = BlockResidualBuffer._defer_ffn_add_active
    BlockResidualBuffer._defer_ffn_add_active = (
        not carried
        and BlockResidualCarrier.num_layers is not None
        and self.layer_idx < BlockResidualCarrier.num_layers - 1
        and BlockResidualBuffer._view is not None
        and block_residual is BlockResidualBuffer._view
    )
    try:
        prefix_sum, block_residual = self._forward_attn_residual(
            hidden_states, attention_mask, position_ids, past_key_values,
            cu_seqlens, block_residual, **kwargs,
        )
    finally:
        BlockResidualBuffer._defer_ffn_add_active = prev_defer

    if carried:
        BlockResidualCarrier.stash(self.layer_idx, block_residual)
    return prefix_sum, block_residual


def make_output_block_residual_pre_hook(model):
    """Pre-hook for ``model.norm`` that applies the OUTPUT depth mix first.

    The K3 output stage is mixer-then-norm. The worker calls
    ``self.model.model.norm(hidden_states)`` directly, with no way to apply the
    mixer in between, so the mixer rides in on the norm's own pre-hook (the
    same mechanism the PSM already uses for the lm_head last-token slice).

    Args:
        model: the ``KimiLinearModel`` owning ``output_attn_res_{proj,norm}``.
    """

    def _pre_hook(module, args):
        block_residual = BlockResidualCarrier.take()
        if block_residual is None:
            return None  # explicit-threading caller already mixed
        hidden_states = args[0]
        shape = hidden_states.shape
        mixed = apply_attn_res(
            hidden_states.reshape(-1, shape[-1]),
            block_residual,
            model.output_attn_res_proj,
            model.output_attn_res_norm,
        ).view(shape)
        return (mixed,) + tuple(args[1:])

    _pre_hook._is_output_block_residual_pre_hook = True
    return _pre_hook
