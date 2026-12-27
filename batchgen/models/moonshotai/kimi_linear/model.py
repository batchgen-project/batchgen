# ---------------------------------------------------------------------------- #
#  BatchGen                                                                     #
#  Copyright (c) 2025-2026 BatchGen Team                                        #
#                                                                               #
#  Licensed under the Apache License, Version 2.0 (the "License");              #
#  you may not use this file except in compliance with the License.            #
# ---------------------------------------------------------------------------- #
"""Kimi-Linear / Kimi-K3 (K3 family) model definition for BatchGen.

Clean, BatchGen-resident nn.Module port of the verified oracle
(k3dev/kref/modeling_kimi_linear.py + configuration_kimi_k3.py). The math is a
faithful, correctness-first reimplementation:

  * KDA (Kimi Delta Attention) linear/recurrent layers use the git-main `fla`
    kernels (`chunk_kda` for prefill, `fused_recurrent_kda` for single-token
    decode), exactly as the oracle does.
  * NoPE-MLA attention is eager (fp32 softmax), handling q_head_dim(192) vs
    v_head_dim(128) and an optional sigmoid output gate.
  * MoE routing is torch (sigmoid gate + e_score_correction_bias / noaux_tc
    top-k, renormalize, routed_scaling_factor, shared expert, optional LatentMoE
    down/up projection with optional norm).

Parameter (and submodule) names are IDENTICAL to the checkpoint so the real
Kimi-Linear-48B / Kimi-K3 weights load directly.

Covers both members of the family via a single `KimiLinearConfig`:
  * Kimi-Linear-48B-A3B (testbed): low-rank KDA gate, NoPE-MLA (no output gate),
    hidden-space MoE, SiLU, no attention residuals, q_lora_rank=None.
  * Kimi-K3: full-rank KDA gate, gated NoPE-MLA, LatentMoE + SiTU + AttnRes,
    q_lora_rank set, 2 shared experts.
"""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from fla.modules import FusedRMSNormGated, ShortConvolution
from fla.ops.kda import chunk_kda, fused_recurrent_kda

from .block_residual import (
    BlockResidualBuffer,
    gather_attn_residual_rows,
    num_block_residual_columns,
    refresh_attn_res_score_weight,
)
from .block_residual import apply_attn_res as _block_residual_apply_attn_res
from .config import KimiLinearConfig
from .layer_body import (
    KimiLayerBodyOps,
    bind_kimi_layer_ffn,
    capture_kimi_hidden,
    validate_capture_buffers,
    validate_hidden_capture,
    run_kimi_block_residual_layer_body,
    run_kimi_layer_body,
)
from .layer_body import view_rows_as_bsh as _view_rows_as_bsh


# ============================================================================
#  Activations
# ============================================================================
class SituAndMul(nn.Module):
    """SiTU-and-multiply activation (Moonshot).

        situ_a = beta * tanh(gate / beta) * sigmoid(gate)
        out    = situ_a * up
    When ``linear_beta`` is set, ``up`` is first passed through
    ``linear_beta * tanh(up / linear_beta)``. Input is a concatenated
    ``[gate, up]`` on the last axis (like SwiGLU's gate/up split).
    """

    def __init__(self, beta: float = 1.0, linear_beta: Optional[float] = None):
        super().__init__()
        self.beta = beta
        self.linear_beta = linear_beta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16, torch.float32):
            # One Triton launch instead of ~10 elementwise kernels (the K3
            # decode graph runs this once per MoE layer for the shared expert).
            from .situ_triton import (
                situ_and_mul_triton,
                situ_triton_available,
                warn_situ_eager_fallback_once,
            )
            if situ_triton_available():
                return situ_and_mul_triton(x, self.beta, self.linear_beta)
            # The startup Triton prewarm runs this module, so the one-time
            # fallback warning also surfaces at server startup.
            warn_situ_eager_fallback_once()
        return self._forward_eager(x)

    def _forward_eager(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1] // 2
        gate = x[..., :d].to(torch.float32)
        up = x[..., d:].to(torch.float32)
        situ_a = self.beta * torch.tanh(gate / self.beta) * torch.sigmoid(gate)
        if self.linear_beta is not None:
            up = self.linear_beta * torch.tanh(up / self.linear_beta)
        return (situ_a * up).to(x.dtype)


def _get_situ_activation_params(config: KimiLinearConfig) -> Tuple[float, Optional[float]]:
    beta = getattr(config, "activation_situ_beta", None)
    linear_beta = getattr(config, "activation_situ_linear_beta", None)
    return beta or 1.0, linear_beta


def build_activation(config: KimiLinearConfig) -> nn.Module | Callable:
    """Activation factory keyed on ``config.hidden_act`` ('silu' | 'situ').

    Returns a module/callable applied to a concatenated ``[gate, up]`` tensor
    for 'situ', or a plain elementwise activation for 'silu' (the SwiGLU
    ``act(gate) * up`` composition is done by the caller).
    """
    act = config.hidden_act
    if act == "situ":
        beta, linear_beta = _get_situ_activation_params(config)
        return SituAndMul(beta=beta, linear_beta=linear_beta)
    if act == "silu":
        return F.silu
    raise NotImplementedError(f"Unsupported hidden_act: {act}")


# ============================================================================
#  Norm
# ============================================================================
_FUSED_RMSNORM = None   # None = untried, False = unavailable, else the op


def _fused_rmsnorm_op():
    """``batchgen_kernels.attention._C_fused_ops.rmsnorm_forward`` or None.

    One kernel per norm call. The eager form below is 7 launches (cast, pow,
    mean, add, rsqrt, mul, cast, mul); Kimi-K3 decode runs ~5 norms per
    layer x 93 layers, ~3,000 tiny kernels (~10 ms) per whole-model graph
    replay at every batch size. The extension is JIT-built once in dev mode;
    a missing/unbuildable extension keeps the eager form (logged once).
    """
    global _FUSED_RMSNORM
    if _FUSED_RMSNORM is None:
        try:
            # Triton row kernel first (~2-3 us per decode-shaped call); the
            # CUDA extension (one launch, scalar loads, ~12 us) second.
            from .rmsnorm_triton import (
                triton_import_error,
                triton_rmsnorm,
                triton_rmsnorm_available,
            )
            if triton_rmsnorm_available():
                _FUSED_RMSNORM = triton_rmsnorm
            else:
                import logging
                logging.warning(
                    "[K3] Triton fused RMSNorm unavailable, trying the CUDA "
                    "extension (one launch, ~12 us vs ~2-3 us): %s",
                    triton_import_error(),
                )
        except Exception as exc:  # pragma: no cover - environment dependent
            import logging
            logging.warning(
                "[K3] Triton fused RMSNorm unavailable, trying the CUDA "
                "extension (one launch, ~12 us vs ~2-3 us): %s", exc,
            )
    if _FUSED_RMSNORM is None:
        try:
            from batchgen.ops.attention.fused_kernels.ops import cuda_rmsnorm
            _FUSED_RMSNORM = cuda_rmsnorm
        except Exception as exc:  # pragma: no cover - environment dependent
            import logging
            logging.warning(
                "[K3] fused RMSNorm extension unavailable, using the eager "
                "7-kernel norm: %s", exc,
            )
            _FUSED_RMSNORM = False
    return _FUSED_RMSNORM or None


class KimiRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self._resident_prefill_token_tile = None

    def cast_rmsnorm_bf16(self, rows):
        """Normalize FP32 reduce-scatter output with a BF16 input boundary."""
        from .rmsnorm_triton import triton_cast_rmsnorm_bf16

        return triton_cast_rmsnorm_bf16(rows, self.weight, self.variance_epsilon)

    def _norm(self, hidden_states: torch.Tensor) -> torch.Tensor:
        dtype = hidden_states.dtype
        x = hidden_states.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * x.to(dtype)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            hidden_states.is_cuda
            and hidden_states.dtype == self.weight.dtype
            and hidden_states.dtype in (torch.bfloat16, torch.float16, torch.float32)
        ):
            fused = _fused_rmsnorm_op()
            if fused is not None:
                # fp32 math, one rounding (the eager form rounds x to bf16
                # before the bf16 weight multiply). No fp32 temporaries, so
                # the resident-prefill token tiling below is unnecessary.
                return fused(
                    hidden_states, self.weight, float(self.variance_epsilon)
                )
        token_tile = self._resident_prefill_token_tile
        num_tokens = hidden_states.numel() // hidden_states.shape[-1]
        if token_tile is None or num_tokens <= int(token_tile):
            return self._norm(hidden_states)

        flat = hidden_states.reshape(num_tokens, hidden_states.shape[-1])
        output = None
        for start in range(0, num_tokens, int(token_tile)):
            end = min(start + int(token_tile), num_tokens)
            y = self._norm(flat[start:end])
            if output is None:
                output = y.new_empty((num_tokens, y.shape[-1]))
            output[start:end].copy_(y)
            del y
        return output.view_as(hidden_states)


# ============================================================================
#  Dense MLP / expert MLP
# ============================================================================
# Token-tile width for KimiMLP's chunked body.
#
# The FFN is elementwise in the token axis but very wide in the feature axis:
# at its peak SituAndMul holds FIVE full (tokens, intermediate) fp32 tensors at
# once — `gate`, `up`, `beta*tanh(gate/beta)`, `sigmoid(gate)` and their
# product — while KimiMLP's bf16 `[gate, up]` cat is still bound by the caller
# frame. That is 5*4 + 2*2 = 24 bytes per (token, intermediate) element.
# Unchunked at S=131,072 (batchgen_design/model_support/kimi_k3/
# PREFILL_MEMORY_AUDIT.md section 4):
#
#   layer 0 dense MLP, intermediate 33,792 : 24*S*I = 98.998 GiB
#   MoE shared expert, intermediate  6,144 : 24*S*I = 18.000 GiB
#
# Tiled, the same term is 24*TILE*I and no longer scales with S: 6.19 GiB and
# 1.13 GiB respectively at TILE=8192. 8192 rows is far past the knee of these
# GEMMs (K=7168 with N=2*intermediate already saturates the GPU on the N axis
# alone), so the tiling costs no throughput; doubling it would only double the
# term that is being removed.
_FFN_TOKEN_TILE = 8192


class KimiMLP(nn.Module):
    """Dense SwiGLU/SiTU MLP (gate_proj / up_proj / down_proj naming)."""

    def __init__(self, config: KimiLinearConfig, hidden_size: Optional[int] = None,
                 intermediate_size: Optional[int] = None):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size if hidden_size is None else hidden_size
        self.intermediate_size = (
            config.intermediate_size if intermediate_size is None else intermediate_size
        )
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = build_activation(config)
        self._resident_prefill_token_tile = None

    def _ffn(self, x: torch.Tensor) -> torch.Tensor:
        """The FFN body, verbatim. Applied to the whole input or to one token
        tile — same ops, same order, either way."""
        if self.config.hidden_act == "situ":
            if x.is_cuda and (
                getattr(self, "_gate_up_fused", None) is not None
                or not torch.cuda.is_current_stream_capturing()
            ):
                # One [2I, H] GEMM writes [gate | up] directly (no cat, one
                # launch instead of two); gate_proj/up_proj keep their weights
                # as views of the fused slab, so nothing else changes. The slab
                # is built eagerly (never inside a graph capture).
                from batchgen.ops.gemm.small_m_bf16 import small_m_bf16_linear

                orig_shape = x.shape
                x_2d = x.reshape(-1, orig_shape[-1])
                gate_up = small_m_bf16_linear(x_2d, self._fused_gate_up_weight())
                act = self.act_fn(gate_up)
                out = small_m_bf16_linear(act, self.down_proj.weight)
                return out.view(*orig_shape[:-1], out.shape[-1])
            gate_up = torch.cat([self.gate_proj(x), self.up_proj(x)], dim=-1)
            return self.down_proj(self.act_fn(gate_up))
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    def _fused_gate_up_weight(self) -> torch.Tensor:
        fused = getattr(self, "_gate_up_fused", None)
        gw, uw = self.gate_proj.weight, self.up_proj.weight
        if (
            fused is None
            or fused.shape[0] != gw.shape[0] + uw.shape[0]
            or fused.device != gw.device
            or fused.dtype != gw.dtype
            or gw.data_ptr() != fused.data_ptr()
        ):
            fused = torch.cat([gw.detach(), uw.detach()], dim=0).contiguous()
            n = gw.shape[0]
            # re-point the projections at views of the slab: same values,
            # no second copy of the weights
            self.gate_proj.weight = nn.Parameter(fused[:n], requires_grad=False)
            self.up_proj.weight = nn.Parameter(fused[n:], requires_grad=False)
            self._gate_up_fused = fused
        return fused

    def _reduce_tp_output(self, output: torch.Tensor) -> torch.Tensor:
        """Sum row-parallel shared-expert partials across its TP group."""
        if getattr(self, "_tp_size", 1) > 1:
            import torch.distributed as dist

            profiler = getattr(self, "_streamed_sp8_profiler", None)
            if (
                profiler is not None
                and not profiler._prefill_profile_enabled
            ):
                profiler = None
            span = (
                profiler.begin_profile_span() if profiler is not None else None
            )
            reduce = getattr(self, "_decode_tp_all_reduce", None)
            if reduce is None:
                dist.all_reduce(output, group=self._tp_group)
            else:
                output = reduce(output)
            if profiler is not None:
                profiler.end_profile_span("shared_expert_reduce", span)
        return output

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Token-tiled FFN — BIT-EXACT against the unchunked body.

        Every output row depends only on its own input row (the projections are
        bias-free row-wise GEMMs, everything between them is elementwise), and
        `_ffn` is the untouched body, so no sum is reassociated and no op order
        changes. Only the peak allocation changes.

        Tiles are EVEN, not `fixed width + ragged remainder`: a remainder of a
        handful of rows is a degenerate GEMM shape, and a degenerate M can move
        the BLAS onto a different (GEMV-like) reduction order. MEASURED on CPU
        fp32: a 1-row `F.linear` does NOT reproduce the corresponding row of the
        full GEMM, while every tile >= 7 rows does. Even tiles keep every tile
        at `_FFN_TOKEN_TILE / 2` rows or wider, so no such shape is ever
        emitted. Pinned by tests/test_kimi_linear_ffn_chunk.py.
        """
        num_tokens = x.numel() // x.shape[-1]
        token_tile = _FFN_TOKEN_TILE
        resident_tile = self._resident_prefill_token_tile
        if (
            resident_tile is not None
            and num_tokens > token_tile
            and num_tokens % int(resident_tile) == 0
        ):
            # The registered W2 shape is 16,384 rows, exactly 32 x 512.
            # Ragged 512-ish GEMMs can select a different cuBLAS reduction
            # order, so non-divisible shapes keep the validated 8,192-row
            # even tiler instead of forcing a 512-row remainder.
            token_tile = min(token_tile, int(resident_tile))
        if token_tile <= 0:
            raise ValueError("KimiMLP token tile must be positive")
        if num_tokens <= token_tile:
            # Decode and short prefill: the pre-chunking call, unchanged.
            return self._reduce_tp_output(self._ffn(x))

        flat = x.reshape(num_tokens, x.shape[-1])
        n_tiles = math.ceil(num_tokens / token_tile)
        out = None
        for i in range(n_tiles):
            start = (i * num_tokens) // n_tiles
            end = ((i + 1) * num_tokens) // n_tiles
            y = self._ffn(flat[start:end])
            if out is None:
                # Allocated from the first tile so the output dtype is the one
                # the body produces, never a guess off `x`.
                out = y.new_empty((num_tokens, y.shape[-1]))
            out[start:end] = y
            # `y` is rebound only on the NEXT iteration's assignment, i.e. after
            # `self._ffn(...)` for that tile has already peaked. Without this
            # `del`, one whole (tile, hidden) output tile is co-live with the
            # peak — MEASURED at +T*H*2 bytes = +0.109 GiB at K3 scale, which is
            # small but is carried into the prefill budget and is free to drop.
            del y
        return self._reduce_tp_output(
            out.view(*x.shape[:-1], out.shape[-1])
        )

    def _ffn_tile_bounds(self, num_tokens):
        """Keep GEMM shapes independent of the routed collective stripes."""
        token_tile = _FFN_TOKEN_TILE
        resident_tile = self._resident_prefill_token_tile
        if (
            resident_tile is not None
            and num_tokens > token_tile
            and num_tokens % int(resident_tile) == 0
        ):
            token_tile = min(token_tile, int(resident_tile))
        if token_tile <= 0:
            raise ValueError("KimiMLP token tile must be positive")

        n_tiles = max(1, math.ceil(num_tokens / token_tile))
        for i in range(n_tiles):
            start = (i * num_tokens) // n_tiles
            end = ((i + 1) * num_tokens) // n_tiles
            yield start, end

    def _prepare_shared_tile(self, tile):
        if self.config.hidden_act == "situ":
            if tile.is_cuda and (
                getattr(self, "_gate_up_fused", None) is not None
                or not torch.cuda.is_current_stream_capturing()
            ):
                from batchgen.ops.gemm.small_m_bf16 import small_m_bf16_linear

                gate_up = small_m_bf16_linear(tile, self._fused_gate_up_weight())
            else:
                gate_up = torch.cat([self.gate_proj(tile), self.up_proj(tile)], dim=-1)
            act = self.act_fn(gate_up)
            del gate_up
        else:
            act = self.act_fn(self.gate_proj(tile)) * self.up_proj(tile)
        return act

    def _accumulate_shared_tile(self, act, dest):
        torch.addmm(dest, act, self.down_proj.weight.t(), out=dest)

    def _ffn_into(
        self, x: torch.Tensor, out: torch.Tensor, *, accumulate: bool = False
    ) -> torch.Tensor:
        """Run this rank's token-tiled FFN shard into caller-owned storage.

        ``out`` may alias ``x``. Each output row depends only on the matching
        input row, so overwriting a completed tile cannot affect a later tile.
        This deliberately does not reduce TP partials; callers choose an
        all-reduce or row reduce-scatter after the local body.
        With accumulate=True the down projection adds directly to each
        initialized output tile, rounding once at the end of the GEMM.
        """
        if (
            out.shape != x.shape
            or out.dtype != x.dtype
            or out.device != x.device
        ):
            raise ValueError("KimiMLP _ffn_into requires matching tensors")

        num_tokens = x.numel() // x.shape[-1]
        flat_x = x.reshape(num_tokens, x.shape[-1])
        # A reshape that allocates a copy would lose writes to the caller.
        flat_out = out.view(num_tokens, out.shape[-1])
        for start, end in self._ffn_tile_bounds(num_tokens):
            tile = flat_x[start:end]
            dest = flat_out[start:end]
            if not accumulate:
                dest.copy_(self._ffn(tile))
                continue
            act = self._prepare_shared_tile(tile)
            self._accumulate_shared_tile(act, dest)
            del act
        return out

    def forward_into(
        self, x: torch.Tensor, out: torch.Tensor, *, accumulate: bool = False
    ) -> torch.Tensor:
        """Accumulate into routed output only for a full-width shared expert."""
        if accumulate:
            if getattr(self, "_tp_size", 1) != 1:
                raise ValueError("Cannot accumulate routed output before TP all-reduce")
            return self._ffn_into(x, out, accumulate=True)
        return self._reduce_tp_output(self._ffn_into(x, out))


class KimiBlockSparseMLP(nn.Module):
    """Routed-expert MLP (w1=gate, w2=down, w3=up naming, per checkpoint)."""

    def __init__(self, config: KimiLinearConfig, hidden_size: Optional[int] = None,
                 intermediate_size: Optional[int] = None):
        super().__init__()
        self.config = config
        self.ffn_dim = config.intermediate_size if intermediate_size is None else intermediate_size
        self.hidden_dim = config.hidden_size if hidden_size is None else hidden_size

        self.w1 = nn.Linear(self.hidden_dim, self.ffn_dim, bias=False)   # gate
        self.w2 = nn.Linear(self.ffn_dim, self.hidden_dim, bias=False)   # down
        self.w3 = nn.Linear(self.hidden_dim, self.ffn_dim, bias=False)   # up
        self.act_fn = build_activation(config)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.config.hidden_act == "situ":
            gate_up = torch.cat([self.w1(hidden_states), self.w3(hidden_states)], dim=-1)
            current = self.act_fn(gate_up)
        else:
            current = self.act_fn(self.w1(hidden_states)) * self.w3(hidden_states)
        return self.w2(current)


# ============================================================================
#  MoE gate + sparse block
# ============================================================================
class KimiMoEGate(nn.Module):
    """Sigmoid/softmax gate with e_score_correction_bias (noaux_tc top-k)."""

    def __init__(self, config: KimiLinearConfig):
        super().__init__()
        self.config = config
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.n_routed_experts
        self.routed_scaling_factor = config.routed_scaling_factor
        self.moe_router_activation_func = config.scoring_func
        self.num_expert_group = getattr(config, "n_group", 1) or 1
        self.topk_group = getattr(config, "topk_group", 1) or 1

        self.moe_renormalize = config.norm_topk_prob
        self.gating_dim = config.hidden_size
        self.weight = nn.Parameter(torch.empty((self.num_experts, self.gating_dim)))
        self.e_score_correction_bias = nn.Parameter(torch.empty(self.num_experts))
        self._router_weight_fp32 = None

    def refresh_router_weight(self) -> None:
        weight = self.weight.type(torch.float32)
        if self._router_weight_fp32 is None:
            # A dtype no-op can alias the source Parameter.
            if weight is self.weight:
                weight = weight.clone()
            self._router_weight_fp32 = weight
        else:
            # Retained decode graphs still read the original buffer address.
            self._router_weight_fp32.copy_(weight)

    def router_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """FP32 router logits for a flat ``[tokens, hidden]`` activation."""
        x_fp32 = hidden_states.type(torch.float32)
        weight = self._router_weight_fp32
        if weight is None:
            # The standalone model can run without a serving phase.
            weight = self.weight.type(torch.float32)
        return F.linear(x_fp32, weight, None)

    def select_experts(self, logits: torch.Tensor):
        """Top-k selection from FP32 router logits ``[tokens, num_experts]``."""
        num_tokens = logits.shape[0]
        if self.moe_router_activation_func == "sigmoid":
            scores = logits.sigmoid()
        elif self.moe_router_activation_func == "softmax":
            scores = logits.softmax(dim=1)
        else:
            raise NotImplementedError(
                f"insupportable scoring function for MoE gating: {self.moe_router_activation_func}"
            )

        scores_for_choice = scores + self.e_score_correction_bias.unsqueeze(0)
        if self.num_expert_group > 1 and self.num_expert_group > self.topk_group:
            group_scores = (
                scores_for_choice.view(num_tokens, self.num_expert_group, -1)
                .topk(2, dim=-1)[0]
                .sum(dim=-1)
            )
            group_idx = torch.topk(
                group_scores, k=self.topk_group, dim=-1, sorted=False
            )[1]
            group_mask = torch.zeros_like(group_scores)
            group_mask.scatter_(1, group_idx, 1)
            score_mask = (
                group_mask.unsqueeze(-1)
                .expand(num_tokens, self.num_expert_group,
                        self.num_experts // self.num_expert_group)
                .reshape(num_tokens, -1)
            )
            tmp_scores = scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))
        else:
            tmp_scores = scores_for_choice

        _, topk_idx = torch.topk(tmp_scores, k=self.top_k, dim=-1, sorted=False)
        topk_weight = scores.gather(1, topk_idx)

        if self.top_k > 1 and self.moe_renormalize:
            denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
            topk_weight = topk_weight / denominator
        topk_weight = topk_weight * self.routed_scaling_factor

        return topk_idx, topk_weight

    def forward(self, hidden_states: torch.Tensor):
        _, _, h = hidden_states.shape
        return self.select_experts(self.router_logits(hidden_states.view(-1, h)))


class KimiSparseMoeBlock(nn.Module):
    """Routed experts + shared expert, with optional LatentMoE down/up projection."""

    def __init__(self, config: KimiLinearConfig):
        super().__init__()
        self.config = config
        self.hidden_dim = config.hidden_size
        self.num_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.moe_renormalize = config.norm_topk_prob

        self.use_latent_moe = getattr(config, "routed_expert_hidden_size", None) is not None
        self.moe_hidden_size = (
            config.routed_expert_hidden_size if self.use_latent_moe else config.hidden_size
        )
        self.latent_moe_use_norm = getattr(config, "latent_moe_use_norm", False)

        self.ep_size = 1
        self.experts_per_rank = config.n_routed_experts
        self.ep_rank = 0
        # K3 ships routed experts MXFP4-packed and NO `.weight` for any of
        # them, so a BF16 KimiBlockSparseMLP here is not "unquantized" — it is
        # silently empty (k3/mxfp4_expert.py banner). Evaluated once, not per
        # expert: is_mxfp4_quantized() runs the full contract validation.
        from .k3.mxfp4_expert import is_mxfp4_quantized

        if is_mxfp4_quantized(config):
            from .k3.mxfp4_expert import K3MXFP4Expert

            def _build_expert():
                return K3MXFP4Expert(
                    config,
                    hidden_size=self.moe_hidden_size,
                    intermediate_size=config.moe_intermediate_size,
                )
        else:
            def _build_expert():
                return KimiBlockSparseMLP(
                    config,
                    hidden_size=self.moe_hidden_size,
                    intermediate_size=config.moe_intermediate_size,
                )

        self.experts = nn.ModuleList(
            [_build_expert() for _ in range(config.n_routed_experts)]
        )
        self.gate = KimiMoEGate(config)

        self.n_shared_experts = getattr(config, "n_shared_experts", None)
        if self.n_shared_experts is not None:
            intermediate_size = config.moe_intermediate_size * self.n_shared_experts
            self.shared_experts = KimiMLP(config=config, intermediate_size=intermediate_size)

        if self.use_latent_moe:
            self.routed_expert_down_proj = nn.Linear(
                config.hidden_size, self.moe_hidden_size, bias=False
            )
            self.routed_expert_up_proj = nn.Linear(
                self.moe_hidden_size, config.hidden_size, bias=False
            )
            if self.latent_moe_use_norm:
                self.routed_expert_norm = KimiRMSNorm(
                    self.moe_hidden_size, eps=config.rms_norm_eps
                )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        identity = hidden_states
        orig_shape = hidden_states.shape
        topk_idx, topk_weight = self.gate(hidden_states)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])

        if self.use_latent_moe:
            hidden_states = self.routed_expert_down_proj(hidden_states)

        y = self.moe_infer(hidden_states, topk_idx, topk_weight)

        if self.use_latent_moe:
            if self.latent_moe_use_norm:
                y = self.routed_expert_norm(y)
            y = self.routed_expert_up_proj(y)

        y = y.view(*orig_shape)

        if self.n_shared_experts is not None:
            y = y + self.shared_experts(identity)
        return y

    @torch.no_grad()
    def moe_infer(self, x, topk_ids, topk_weight):
        cnts = topk_ids.new_zeros((topk_ids.shape[0], len(self.experts)))
        cnts.scatter_(1, topk_ids, 1)
        tokens_per_expert = cnts.sum(dim=0)
        idxs = topk_ids.view(-1).argsort()
        sorted_tokens = x[idxs // topk_ids.shape[1]]

        tokens_per_expert = tokens_per_expert.cpu().numpy()

        outputs = []
        start_idx = 0
        for i, num_tokens in enumerate(tokens_per_expert):
            end_idx = start_idx + num_tokens
            if num_tokens == 0:
                continue
            expert = self.experts[i + self.ep_rank * self.experts_per_rank]
            tokens_for_this_expert = sorted_tokens[start_idx:end_idx]
            expert_out = expert(tokens_for_this_expert)
            outputs.append(expert_out)
            start_idx = end_idx

        outs = torch.cat(outputs, dim=0) if len(outputs) else sorted_tokens.new_empty(0)

        new_x = torch.empty_like(outs)
        new_x[idxs] = outs
        final_out = (
            new_x.view(*topk_ids.shape, -1)
            .type(topk_weight.dtype)
            .mul_(topk_weight.unsqueeze(dim=-1))
            .sum(dim=1)
            .type(new_x.dtype)
        )
        return final_out


# Alias requested by the task spec.
KimiMoE = KimiSparseMoeBlock


# ============================================================================
#  MLA (NoPE) attention
# ============================================================================
def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    return torch.repeat_interleave(hidden_states, dim=1, repeats=n_rep)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
):
    key = repeat_kv(key, module.num_key_value_groups)
    value = repeat_kv(value, module.num_key_value_groups)

    scores = torch.einsum("bhqd,bhkd->bhqk", query, key) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask[:, :, :, : key.shape[-2]]

    probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    probs = F.dropout(probs, p=dropout, training=module.training)
    out = torch.einsum("bhqk,bhkd->bhqd", probs, value).transpose(1, 2).contiguous()
    return out, probs


class KimiMLAAttention(nn.Module):
    """NoPE Multi-Latent Attention (adapted from DeepSeek-V3)."""

    def __init__(self, config: KimiLinearConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.attention_dropout = getattr(config, "attention_dropout", 0.0)

        self.q_lora_rank = config.q_lora_rank
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.v_head_dim = config.v_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.q_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.use_nope = config.mla_use_nope
        self.scaling = self.q_head_dim ** (-0.5)

        assert self.use_nope, "KimiMLAAttention only supports NoPE (mla_use_nope=True)"

        if self.q_lora_rank is not None:
            self.q_a_proj = nn.Linear(self.hidden_size, self.q_lora_rank, bias=False)
            self.q_a_layernorm = KimiRMSNorm(self.q_lora_rank)
            self.q_b_proj = nn.Linear(
                self.q_lora_rank, self.num_heads * self.q_head_dim, bias=False
            )
        else:
            self.q_proj = nn.Linear(
                self.hidden_size, self.num_heads * self.q_head_dim, bias=False
            )
        self.kv_a_proj_with_mqa = nn.Linear(
            self.hidden_size, self.kv_lora_rank + self.qk_rope_head_dim, bias=False
        )
        self.kv_a_layernorm = KimiRMSNorm(self.kv_lora_rank)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.num_heads * (self.q_head_dim - self.qk_rope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, self.hidden_size, bias=False)
        self.is_causal = True

        self.use_output_gate = getattr(config, "mla_use_output_gate", False)
        if self.use_output_gate:
            self.g_proj = nn.Linear(self.hidden_size, self.num_heads * self.v_head_dim, bias=False)

        # Kimi-K3.1 DSA indexer. The SAME class the eager reference
        # (kimi_k3/model.py) builds, so the parity oracle exercises these
        # parameters and this math rather than a second transcription. The
        # attribute name is the checkpoint contract: apply_weights matches
        # named_parameters() ("indexer.wk.weight", ...) against the ring's
        # tensor keys (k3/tensor_map.py:K3_MLA_INDEXER_TENSOR_NAMES). Absent
        # on every Kimi-Linear / Kimi-K3 layer.
        if config.is_dsa_layer(layer_idx):
            from batchgen.models.moonshotai.kimi_k3.dsa_indexer import KimiK3Indexer

            from .dsa_index_rotation import check_index_head_dim

            dsa = config.dsa()
            check_index_head_dim(dsa.index_head_dim)
            self.indexer = KimiK3Indexer.from_dims(
                dsa,
                hidden_size=self.hidden_size,
                q_lora_rank=self.q_lora_rank,
                layer_idx=layer_idx,
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        **kwargs,
    ) -> torch.Tensor:
        if getattr(self, "indexer", None) is not None:
            # This eager forward is dense. On a DSA layer that would attend over
            # the whole context and never read the indexer: a different model
            # that produces plausible output. The eager DSA reference is
            # kimi_k3/model.py; serving goes through KimiLinearAttnWrapper.
            raise NotImplementedError(
                f"KimiMLAAttention.forward is dense and layer {self.layer_idx} "
                "is a Kimi-K3.1 DSA layer; use the kimi_k3 eager reference or "
                "the serving wrapper"
            )
        batch_size, seq_length = hidden_states.shape[:-1]
        query_shape = (batch_size, seq_length, -1, self.q_head_dim)
        key_shape = (batch_size, seq_length, -1, self.qk_nope_head_dim + self.v_head_dim)

        if self.q_lora_rank is not None:
            q_states = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        else:
            q_states = self.q_proj(hidden_states)
        q_states = q_states.view(query_shape).transpose(1, 2)
        q_pass, q_rot = torch.split(
            q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        )

        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        k_pass, k_rot = torch.split(
            compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )

        k_pass = self.kv_b_proj(self.kv_a_layernorm(k_pass)).view(key_shape).transpose(1, 2)
        k_pass, value_states = torch.split(
            k_pass, [self.qk_nope_head_dim, self.v_head_dim], dim=-1
        )

        k_rot = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)
        k_rot = k_rot.expand(*k_pass.shape[:-1], -1)

        # NoPE: the "rope" sub-dim is carried through unrotated.
        query_states = torch.cat((q_pass, q_rot), dim=-1)
        key_states = torch.cat((k_pass, k_rot), dim=-1)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(
                key_states, value_states, self.layer_idx
            )

        attn_output, _ = eager_attention_forward(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
        )

        attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
        if self.use_output_gate:
            g = self.g_proj(hidden_states).sigmoid()
            attn_output = attn_output * g
        return self.o_proj(attn_output)


# ============================================================================
#  KDA (Kimi Delta Attention) linear attention
# ============================================================================
class KimiLinearCache:
    """Minimal per-layer state container for KDA prefill -> decode carry-over.

    Holds three short-conv states (q, k, v) and the recurrent (delta) state per
    layer. For pure prefill parity, pass ``cache_params=None`` (no cache).
    """

    def __init__(self, num_layers: int):
        self.conv_states: List[Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = [
            None for _ in range(num_layers)
        ]
        self.recurrent_states: List[Optional[torch.Tensor]] = [None for _ in range(num_layers)]


class KimiKDAAttention(nn.Module):
    """Kimi Delta Attention (linear/recurrent) using fla kernels.

    prefill (q_len > 1 or no cache) -> chunk_kda
    decode  (cached and q_len == 1) -> fused_recurrent_kda
    """

    def __init__(self, config: KimiLinearConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.mode = "chunk"
        self.layer_idx = layer_idx

        self.hidden_size = config.hidden_size
        self.conv_size = config.kda_conv_size
        self.head_dim = config.kda_head_dim
        self.num_heads = config.kda_num_heads
        self.head_k_dim = self.head_dim
        self.num_k_heads = self.num_heads

        projection_k_size = self.head_k_dim * self.num_k_heads
        projection_size = self.head_dim * self.num_heads

        self.q_proj = nn.Linear(self.hidden_size, projection_k_size, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, projection_k_size, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, projection_size, bias=False)

        self.q_conv1d = ShortConvolution(
            hidden_size=projection_k_size, kernel_size=self.conv_size, activation="silu"
        )
        self.k_conv1d = ShortConvolution(
            hidden_size=projection_k_size, kernel_size=self.conv_size, activation="silu"
        )
        self.v_conv1d = ShortConvolution(
            hidden_size=projection_size, kernel_size=self.conv_size, activation="silu"
        )

        self.A_log = nn.Parameter(
            torch.log(torch.empty(self.num_heads, dtype=torch.float32).uniform_(1, 16))
        )

        self.f_a_proj = nn.Linear(self.hidden_size, self.head_dim, bias=False)
        self.f_b_proj = nn.Linear(self.head_dim, projection_size, bias=False)

        self.dt_bias = nn.Parameter(torch.empty(projection_size, dtype=torch.float32))

        self.b_proj = nn.Linear(self.hidden_size, self.num_heads, bias=False)

        self.use_full_rank_gate = config.kda_use_full_rank_gate
        self.gate_lower_bound = config.kda_gate_lower_bound
        if self.use_full_rank_gate:
            self.g_proj = nn.Linear(self.hidden_size, projection_size, bias=False)
        else:
            self.g_a_proj = nn.Linear(self.hidden_size, self.head_dim, bias=False)
            self.g_b_proj = nn.Linear(self.head_dim, projection_size, bias=False)

        self.o_norm = FusedRMSNormGated(
            self.head_dim, eps=config.rms_norm_eps, activation="sigmoid"
        )
        self.o_proj = nn.Linear(projection_size, self.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        cache_params: Optional[KimiLinearCache] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        # This standalone module only supports the unpadded (no 2D mask) path,
        # which is what BatchGen prefill/decode uses (packed sequences via
        # cu_seqlens). Padding-mask unpad is handled by the surrounding runtime.
        if attention_mask is not None:
            raise NotImplementedError(
                "KimiKDAAttention expects a packed layout; pass cu_seqlens, not a 2D mask."
            )

        use_cache = cache_params is not None
        batch_size, q_len, _ = hidden_states.shape
        mode = "fused_recurrent" if use_cache and q_len == 1 else self.mode

        conv_state_q = conv_state_k = conv_state_v = None
        recurrent_state = None
        if cache_params is not None:
            if cache_params.conv_states[self.layer_idx] is not None:
                conv_state_q, conv_state_k, conv_state_v = cache_params.conv_states[self.layer_idx]
            recurrent_state = cache_params.recurrent_states[self.layer_idx]

        q_proj_states = self.q_proj(hidden_states)
        k_proj_states = self.k_proj(hidden_states)
        v_proj_states = self.v_proj(hidden_states)
        q, conv_state_q = self.q_conv1d(
            x=q_proj_states, cache=conv_state_q, output_final_state=use_cache, cu_seqlens=cu_seqlens
        )
        k, conv_state_k = self.k_conv1d(
            x=k_proj_states, cache=conv_state_k, output_final_state=use_cache, cu_seqlens=cu_seqlens
        )
        v, conv_state_v = self.v_conv1d(
            x=v_proj_states, cache=conv_state_v, output_final_state=use_cache, cu_seqlens=cu_seqlens
        )

        g = self.f_b_proj(self.f_a_proj(hidden_states))
        g = rearrange(g, "... (h d) -> ... h d", d=self.head_dim)
        beta = self.b_proj(hidden_states).float()

        q, k = map(lambda t: rearrange(t, "... (h d) -> ... h d", d=self.head_k_dim), (q, k))
        v = rearrange(v, "... (h d) -> ... h d", d=self.head_dim)

        if mode == "chunk":
            o, recurrent_state = chunk_kda(
                q=q, k=k, v=v, g=g, beta=beta,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                initial_state=recurrent_state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                safe_gate=self.gate_lower_bound is not None,
                lower_bound=self.gate_lower_bound,
                transpose_state_layout=True,
                cu_seqlens=cu_seqlens,
            )
        else:
            o, recurrent_state = fused_recurrent_kda(
                q=q, k=k, v=v, g=g, beta=beta,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                initial_state=recurrent_state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                lower_bound=self.gate_lower_bound,
                transpose_state_layout=True,
                cu_seqlens=cu_seqlens,
            )

        if cache_params is not None:
            cache_params.recurrent_states[self.layer_idx] = recurrent_state
            cache_params.conv_states[self.layer_idx] = (conv_state_q, conv_state_k, conv_state_v)

        if self.use_full_rank_gate:
            g = self.g_proj(hidden_states)
        else:
            g = self.g_b_proj(self.g_a_proj(hidden_states))
        g = rearrange(g, "... (h d) -> ... h d", d=self.head_dim)
        o = self.o_norm(o, g)

        o = rearrange(o, "b t h d -> b t (h d)")
        return self.o_proj(o)


# ============================================================================
#  Attention-residual helper (K3 only)
# ============================================================================
# One mixer for both paths. The chunked (memory-lean) form agrees with the
# unchunked reference to < 1e-6 max_abs, NOT bitwise: every op is token-parallel
# so no reduction crosses a chunk, but a ragged final chunk (T not a multiple of
# chunk_size) is a differently-shaped tensor and ATen/cuBLAS pick a different
# batched-GEMM/reduction strategy for it. MEASURED on H20, H=512, fp32:
# torch.equal True at T in {13,1024,2048,8192}, False at T in {1025,4097} with
# max_abs 2.4e-7 (nb=3) / 2.6e-6 (nb=9). The gate is the 1e-6 tolerance in
# tests/test_kimi_k3_model.py::test_attn_res_lean_equiv, not bit equality.
# What the chunking buys is the fp32 transient: O(chunk * (nb+1) * H) instead of
# O(T * (nb+1) * H), which is what makes a packed serving prefill (T = the whole
# micro-batch) affordable. See block_residual.apply_attn_res.
_apply_attn_res = _block_residual_apply_attn_res


# ============================================================================
#  Decoder layer
# ============================================================================
class KimiDecoderLayer(nn.Module):
    def __init__(self, config: KimiLinearConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.config = config
        self.layer_idx = layer_idx

        if config.is_kda_layer(layer_idx):
            self.is_linear_attn = True
            self.self_attn = KimiKDAAttention(config=config, layer_idx=layer_idx)
        else:
            self.is_linear_attn = False
            self.self_attn = KimiMLAAttention(config=config, layer_idx=layer_idx)

        if (
            config.n_routed_experts is not None
            and layer_idx >= config.first_k_dense_replace
            and layer_idx % getattr(config, "moe_layer_freq", 1) == 0
        ):
            self.block_sparse_moe = KimiSparseMoeBlock(config)
        else:
            self.mlp = KimiMLP(config)

        self.input_layernorm = KimiRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = KimiRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.use_attn_residuals = getattr(config, "attn_res_block_size", None) is not None
        if self.use_attn_residuals:
            self.attn_res_block_size = config.attn_res_block_size
            self.self_attention_res_norm = KimiRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.mlp_res_norm = KimiRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.self_attention_res_proj = nn.Linear(config.hidden_size, 1, bias=False)
            self.mlp_res_proj = nn.Linear(config.hidden_size, 1, bias=False)

    def _run_attn(self, hidden_states, attention_mask, position_ids, past_key_values,
                  cu_seqlens, **kwargs):
        spec_verify_context = kwargs.pop("spec_verify_context", None)
        if spec_verify_context is not None:
            return spec_verify_context.attention(self, hidden_states)
        if self.is_linear_attn:
            return self.self_attn(
                hidden_states=hidden_states,
                attention_mask=None,
                cache_params=past_key_values,
                cu_seqlens=cu_seqlens,
                **kwargs,
            )
        return self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            **kwargs,
        )

    def _run_ffn(self, hidden_states):
        if hasattr(self, "block_sparse_moe"):
            return self.block_sparse_moe(hidden_states)
        profiler = getattr(self.mlp, "_streamed_sp8_profiler", None)
        profile = bool(
            profiler is not None and profiler._prefill_profile_enabled
        )
        span = profiler.begin_profile_span() if profile else None
        row_group = getattr(self.mlp, "_streamed_sp8_row_group", None)
        if row_group is None or getattr(self.mlp, "_tp_size", 1) > 1:
            output = self.mlp(hidden_states)
        else:
            group_size, group_rank, group = row_group
            from .moe_tp_reshard import (
                all_gather_rows_into,
                scatter_rows,
            )

            original_shape = hidden_states.shape
            flat = hidden_states.reshape(-1, original_shape[-1])
            local_input = scatter_rows(flat, group_size, group_rank)
            local_output = self.mlp(local_input)
            output = flat.new_empty(flat.shape)
            all_gather_rows_into(
                output,
                local_output,
                flat.shape[0],
                group_size,
                group_rank,
                group,
            )
            output = output.view(original_shape)
        if profile:
            profiler.end_profile_span("dense_mlp", span)
        return output

    def _record_prefill_finite(self, stage, tensor):
        """Queue a streamed-SP8 finite check without synchronizing the host."""
        profiler = getattr(
            getattr(self, "mlp_res_norm", None),
            "_streamed_sp8_profiler",
            None,
        )
        if profiler is not None:
            profiler.record_prefill_finite_check(
                self.layer_idx, stage, tensor
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        cu_seqlens: Optional[torch.Tensor] = None,
        block_residual: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if self.use_attn_residuals:
            return self._forward_attn_residual(
                hidden_states, attention_mask, position_ids, past_key_values,
                cu_seqlens, block_residual, **kwargs
            )

        # The eager operator set for the ONE shared plain body
        # (run_kimi_layer_body): attention and FFN are the production eager
        # modules, no extras ride along, and the merges are the body's own
        # out-of-place adds, so the body reduces to exactly the historical
        # eager sequence.
        def _eager_attn(normed):
            return self._run_attn(
                normed, attention_mask, position_ids, past_key_values,
                cu_seqlens, **kwargs
            ), {}

        out = run_kimi_layer_body(
            layer=self,
            ops=KimiLayerBodyOps(
                attn=_eager_attn,
                ffn=bind_kimi_layer_ffn(self, kwargs.get("spec_verify_context")),
            ),
            hidden_states=hidden_states,
        )
        # Return a 1-tuple so the BatchGen worker's prepack loop can index
        # layer_outputs[0]; the model's own forward unpacks [0] too.
        return (out["hidden"],)

    def _forward_attn_residual(
        self, hidden_states, attention_mask, position_ids, past_key_values,
        cu_seqlens, block_residual, **kwargs
    ):
        batch_size, seq_len, hidden_size = hidden_states.shape

        # The eager operator set for the ONE shared Block-Attention-Residual
        # body (run_kimi_block_residual_layer_body). The bindings reproduce
        # the historical eager sequence exactly: production attention/FFN, the
        # streamed-SP8 finite probes, in-place prefix merges (896 MiB per
        # avoided full hidden tensor at exact-64K K3), the growing
        # BlockResidualBuffer boundary append, and the streamed-SP8 carry
        # hooks, all of which the graph operator sets leave unbound.
        def _eager_attn(normed):
            return self._run_attn(
                normed, attention_mask, position_ids, past_key_values,
                cu_seqlens, **kwargs
            ), {}

        def _append_boundary(flat_prefix, active):
            # Boundary: snapshot the PRE-mix prefix_sum. Value-for-value the
            # old torch.cat([block_residual, prefix.unsqueeze(1)], dim=1) but
            # written into a column of the pass's preallocated buffer, so the
            # (S,nb,H) and (S,nb+1,H) tensors are never co-live — 12.25 GiB
            # of transient at the last K3 boundary. What comes back is the
            # NARROWED (S,nb+1,H) view, so shape[1] still counts boundaries.
            snapshot = gather_attn_residual_rows(
                flat_prefix, active, self.self_attention_res_norm
            )
            return BlockResidualBuffer.append(active, snapshot)

        def _reshard_prefix(prefix_sum):
            # Attention returned this rank's streamed-SP8 row shard; scatter
            # the carried full-row prefix to the same rows before the merge.
            row_group = getattr(
                self.mlp_res_norm, "_streamed_sp8_row_group", None
            )
            if row_group is None:
                raise ValueError(
                    "attention returned a row shard without streamed-SP8"
                )
            from .moe_tp_reshard import scatter_rows

            group_size, group_rank, _ = row_group
            return _view_rows_as_bsh(
                scatter_rows(
                    prefix_sum.view(-1, hidden_size),
                    group_size,
                    group_rank,
                ),
                batch_size,
                seq_len,
                hidden_size,
            )

        def _pre_ffn(active):
            moe = getattr(self, "block_sparse_moe", None)
            if (
                moe is not None
                and getattr(moe, "_streamed_sp8_sharded_carry", False)
            ):
                moe._streamed_sp8_global_rows = active.shape[0]

        out = run_kimi_block_residual_layer_body(
            layer=self,
            ops=KimiLayerBodyOps(
                attn=_eager_attn,
                ffn=bind_kimi_layer_ffn(self, kwargs.get("spec_verify_context")),
                append_boundary=_append_boundary,
                residual_add_in_place=True,
                reshard_prefix=_reshard_prefix,
                record_finite=self._record_prefill_finite,
                pre_ffn=_pre_ffn,
            ),
            hidden_states=hidden_states,
            block_residual=block_residual,
        )
        return out["hidden"], out["block_residual"]


# ============================================================================
#  Full model
# ============================================================================
def _build_causal_mask(seq_len: int, device, dtype) -> torch.Tensor:
    mask = torch.full((1, 1, seq_len, seq_len), float("-inf"), device=device, dtype=dtype)
    return mask.triu(1)


class KimiLinearModel(nn.Module):
    def __init__(self, config: KimiLinearConfig):
        super().__init__()
        self.config = config
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [KimiDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = KimiRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.use_attn_residuals = getattr(config, "attn_res_block_size", None) is not None
        if self.use_attn_residuals:
            self.output_attn_res_norm = KimiRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.output_attn_res_proj = nn.Linear(config.hidden_size, 1, bias=False)
        self._phase_weights_dirty = True
        self._phase_weights_signature = None

    def mark_phase_weights_dirty(self) -> None:
        """Mark derived FP32 phase weights stale so the next refresh recasts them."""
        self._phase_weights_dirty = True
        self._phase_weights_signature = None

    def _phase_weights_signature_snapshot(self):
        """Return an O(layers) fingerprint of every source weight read by
        ``refresh_phase_weights``, or ``None`` if any derived FP32 cache is absent
        or any source weight is an inference tensor (which does not track ``_version``)."""
        sig = []
        for layer in self.layers:
            if layer.use_attn_residuals:
                for proj, norm in (
                    (layer.self_attention_res_proj, layer.self_attention_res_norm),
                    (layer.mlp_res_proj, layer.mlp_res_norm),
                ):
                    if getattr(norm, "_attn_res_score_weight_fp32", None) is None:
                        return None
                    pw, nw = proj.weight, norm.weight
                    if pw.is_inference() or nw.is_inference():
                        return None
                    sig.append((id(pw), pw.data_ptr(), pw._version, id(nw), nw.data_ptr(), nw._version))
            moe = getattr(layer, "block_sparse_moe", None)
            if moe is not None:
                gate = moe.gate
                if getattr(gate, "_router_weight_fp32", None) is None:
                    return None
                gw = gate.weight
                if gw.is_inference():
                    return None
                sig.append((id(gw), gw.data_ptr(), gw._version))
        if self.use_attn_residuals:
            if getattr(self.output_attn_res_norm, "_attn_res_score_weight_fp32", None) is None:
                return None
            pw = self.output_attn_res_proj.weight
            nw = self.output_attn_res_norm.weight
            if pw.is_inference() or nw.is_inference():
                return None
            sig.append((id(pw), pw.data_ptr(), pw._version, id(nw), nw.data_ptr(), nw._version))
        return tuple(sig)

    @torch.inference_mode()
    def refresh_phase_weights(self) -> None:
        """Refresh derived FP32 weights after the serving weights are installed.

        Skips recasting and copying immutable resident weights on kept-instance
        phase switches when ``_phase_weights_dirty`` is False and every source
        parameter keeps the same ``(id, data_ptr, _version)`` fingerprint.
        """
        dirty = getattr(self, "_phase_weights_dirty", True)
        if not dirty:
            current_sig = self._phase_weights_signature_snapshot()
            if (
                current_sig is not None
                and current_sig == getattr(self, "_phase_weights_signature", None)
            ):
                return
        for layer in self.layers:
            if layer.use_attn_residuals:
                refresh_attn_res_score_weight(
                    layer.self_attention_res_proj, layer.self_attention_res_norm
                )
                refresh_attn_res_score_weight(layer.mlp_res_proj, layer.mlp_res_norm)
            moe = getattr(layer, "block_sparse_moe", None)
            if moe is not None:
                moe.gate.refresh_router_weight()
        if self.use_attn_residuals:
            refresh_attn_res_score_weight(
                self.output_attn_res_proj, self.output_attn_res_norm
            )
        self._phase_weights_dirty = False
        self._phase_weights_signature = self._phase_weights_signature_snapshot()

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        cu_seqlens: Optional[torch.Tensor] = None,
        capture_layer_indices: tuple[int, ...] = (),
        capture_mode: str = "post_layer_partial_sum",
        capture_buffers: Optional[dict[int, torch.Tensor]] = None,
        capture_spec=None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Return the historical tensor, or (tensor, taps) when taps are requested.

        Taps snapshot either the post-layer partial sum or the next layer's
        attention depth mix, as declared by the capture spec. Both streams
        leave the carried block-residual bank unchanged.
        """
        from batchgen.contracts.spec_algorithm import CapturedHiddenStates

        capture_spec = validate_hidden_capture(
            len(self.layers), capture_layer_indices, capture_mode,
            capture_spec=capture_spec,
        )
        capture_layer_indices = capture_spec.target_layer_ids
        if (
            capture_spec.hidden_width is not None
            and capture_spec.hidden_width != self.config.hidden_size
        ):
            raise ValueError("capture hidden width differs from target")
        if capture_spec.stream_kind == "attn_res" and not self.use_attn_residuals:
            raise ValueError("attn_res capture requires Block AttnRes")
        if capture_buffers is not None and set(capture_buffers) != set(capture_layer_indices):
            raise ValueError("capture_buffers must cover exactly capture_layer_indices")
        captures = (
            CapturedHiddenStates(capture_spec=capture_spec)
            if capture_layer_indices
            else None
        )
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        hidden_states = inputs_embeds
        batch_size, seq_len = hidden_states.shape[:2]

        # Eager causal mask for the MLA (full-attention) layers.
        causal_mask = None
        if seq_len > 1:
            causal_mask = _build_causal_mask(seq_len, hidden_states.device, hidden_states.dtype)

        if position_ids is None:
            position_ids = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0)

        block_residual = None
        if self.use_attn_residuals:
            block_residual = self._new_block_residual(hidden_states)
        validate_capture_buffers(capture_buffers, hidden_states, block_residual)

        for layer_idx, decoder_layer in enumerate(self.layers):
            layer_mask = None if decoder_layer.is_linear_attn else causal_mask
            if self.use_attn_residuals:
                hidden_states, block_residual = decoder_layer(
                    hidden_states,
                    attention_mask=layer_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    cu_seqlens=cu_seqlens,
                    block_residual=block_residual,
                    **kwargs,
                )
            else:
                hidden_states = decoder_layer(
                    hidden_states,
                    attention_mask=layer_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    cu_seqlens=cu_seqlens,
                    **kwargs,
                )[0]

            if layer_idx in capture_layer_indices:
                captures[layer_idx] = capture_kimi_hidden(
                    hidden_states,
                    block_residual,
                    next_layer=(
                        self.layers[layer_idx + 1]
                        if capture_spec.stream_kind == "attn_res"
                        else None
                    ),
                    stream_kind=capture_spec.stream_kind,
                    buffer=None if capture_buffers is None else capture_buffers[layer_idx],
                )

        if self.use_attn_residuals:
            hidden_states = self._apply_output_attn_res(
                hidden_states.view(-1, self.config.hidden_size), block_residual
            ).view(batch_size, seq_len, self.config.hidden_size)
            # The pass is over. `block_residual` is a view of class-state
            # scratch, so unlike the local it replaced it does not die with
            # this frame — drop both, or the (S, 8, H) buffer stays pinned.
            # The carried path does the same through BlockResidualCarrier.take().
            block_residual = None
            self._release_block_residual()

        hidden_states = self.norm(hidden_states)
        if capture_layer_indices:
            return hidden_states, captures
        return hidden_states

    def _new_block_residual(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Seed one pass's ``block_residual`` scratch — a ZERO-column view of a
        preallocated ``(num_tokens, num_boundaries, hidden)`` buffer.

        Same contract as the ``new_zeros(num_tokens, 0, hidden)`` it replaces:
        intra-forward scratch, re-zeroed every forward, ``shape[1]`` counts the
        boundaries seen so far. What it adds is that the eight boundary appends
        no longer reallocate — see :class:`BlockResidualBuffer`.

        A method (like ``_apply_output_attn_res``) so the serving prefill loop
        in ``batchgen_worker.py`` can seed the buffer the same way without
        importing this module or knowing K3's boundary arithmetic.
        """
        hidden = self.config.hidden_size
        return BlockResidualBuffer.seed(
            hidden_states.numel() // hidden,
            hidden,
            num_block_residual_columns(self.config.num_hidden_layers,
                                       self.config.attn_res_block_size),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )

    def _release_block_residual(self) -> None:
        """End one pass's ``block_residual`` scratch.

        The buffer behind the views ``_new_block_residual`` hands out is class
        state (:class:`BlockResidualBuffer`), so dropping the caller's local
        view does not free it: the whole ``(num_tokens, num_boundaries,
        hidden)`` allocation stays pinned until the next pass reseeds it.
        ``forward`` ends its own pass this way; a serving loop that seeds
        through ``_new_block_residual`` must end each pass here, after the
        output mix, or the last pass's buffer is charged to everything that
        runs before the next seed and to the next wave's headroom.
        """
        BlockResidualBuffer.reset()

    def _apply_output_attn_res(self, flat_hidden: torch.Tensor,
                               block_residual: torch.Tensor) -> torch.Tensor:
        """Final depth-mix over the block residuals, on a FLAT (N, hidden) view.

        Exists as a method so the serving prefill loop
        (``batchgen_worker.py``) can perform the same mix without importing
        this module's internals — the worker stays model-agnostic and there is
        exactly one implementation of the mix, so the two paths cannot drift.
        Callers apply ``self.norm`` AFTER this: mix-then-norm is the reference
        order and swapping it changes every output.
        """
        return _apply_attn_res(
            flat_hidden,
            block_residual,
            self.output_attn_res_proj,
            self.output_attn_res_norm,
        )


class KimiLinearForCausalLM(nn.Module):
    def __init__(self, config: KimiLinearConfig):
        super().__init__()
        self.config = config
        self.model = KimiLinearModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.vision_tower = None
        self.gather_prefill_last_token_hidden = None

    def _embed_prefill(self, input_ids, multimodal_inputs, token_types):
        """Replace media pads after the (possibly vocab-sharded) embedding lookup."""
        if multimodal_inputs is None and token_types is None:
            if self.vision_tower is not None:
                from .k3.vision import MEDIA_PAD_ID

                torch._assert_async(
                    (input_ids != MEDIA_PAD_ID).all(), "Kimi-K3 media_pad requires an image payload"
                )
            return self.model.embed_tokens(input_ids)
        if multimodal_inputs is None or token_types is None:
            raise ValueError("Image prefill needs both multimodal_inputs and token_types")
        if self.vision_tower is None:
            raise ValueError("Image inputs require a loaded prefill vision tower")
        from .k3.vision import scatter_vision_embeddings

        if input_ids.ndim == 1:
            from batchgen.models.wrappers import AttnWrapperBase

            # The worker binds host row lengths for both prepack and pooled
            # chunks. GPU tail_rows can omit entire rows and cannot delimit them.
            lengths = AttnWrapperBase.current_phase_state().prepack_seq_lengths
            if lengths is None:
                if len(multimodal_inputs) != 1:
                    raise ValueError("Packed multimodal prefill needs per-sequence lengths")
                lengths = [input_ids.numel()]
        elif input_ids.ndim == 2:
            lengths = [input_ids.shape[1]] * input_ids.shape[0]
        else:
            raise ValueError("Expected packed or padded prefill input_ids")
        return scatter_vision_embeddings(
            self.vision_tower, self.model.embed_tokens(input_ids), input_ids,
            token_types, lengths, multimodal_inputs,
        )

    def run_prefill_model_pass(
        self, input_ids, tail_rows, *, layer_probe=None, multimodal_inputs=None, token_types=None
    ):
        """Run packed prefill with the worker's attention metadata and tail rows."""
        if input_ids.ndim != 1:
            raise ValueError("Packed prefill expects flat input_ids")
        hidden = self._embed_prefill(input_ids, multimodal_inputs, token_types).unsqueeze(0)
        model = self.model
        use_residuals = model.use_attn_residuals
        residual = model._new_block_residual(hidden) if use_residuals else None
        try:
            for index, layer in enumerate(model.layers):
                if use_residuals:
                    hidden, residual = layer(hidden, block_residual=residual, use_cache=False)
                else:
                    hidden = layer(hidden, use_cache=False)[0]
                if layer_probe is not None:
                    layer_probe(index, layer, residual)
            if tail_rows is None:
                return None
            if use_residuals:
                # The final hidden rows can be sharded even though the input
                # and block residuals cover the entire packed batch.
                hidden = model._apply_output_attn_res(hidden.flatten(0, 1), residual).view_as(hidden)
        finally:
            if use_residuals:
                residual = None
                model._release_block_residual()

        if self.gather_prefill_last_token_hidden is None:
            last = model.norm(hidden[:, tail_rows, :])[0]
        else:
            last = self.gather_prefill_last_token_hidden(model.norm(hidden), tail_rows, input_ids.numel())
        # The serving hook slices the last token of padded batches. These
        # rows are already selected, including for VocabParallelLMHead.
        return self.lm_head.forward(last).float()

    def get_spec_target_interface(self, *, kda_state_manager=None):
        """Resolve callable TP vocabulary modules and the KDA verify/commit seam.

        A standalone caller may bind a manager explicitly. Serving resolves
        the manager from the installed KDA wrappers, not a new private pool.
        """
        from .spec_target import KimiSpecTargetInterface

        return KimiSpecTargetInterface(self, kda_state_manager=kda_state_manager)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        cu_seqlens: Optional[torch.Tensor] = None,
        multimodal_inputs=None,
        token_types: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if (multimodal_inputs is not None or token_types is not None
                or (self.vision_tower is not None and input_ids is not None)):
            if input_ids is None or inputs_embeds is not None:
                raise ValueError("Image prefill requires input_ids and cannot accept inputs_embeds")
            inputs_embeds = self._embed_prefill(input_ids, multimodal_inputs, token_types)
            if inputs_embeds.ndim == 2:
                inputs_embeds = inputs_embeds.unsqueeze(0)
            input_ids = None
        hidden_states = self.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            past_key_values=past_key_values,
            cu_seqlens=cu_seqlens,
            **kwargs,
        )
        if isinstance(hidden_states, tuple):
            hidden, captures = hidden_states
            return self.lm_head(hidden), captures
        return self.lm_head(hidden_states)
