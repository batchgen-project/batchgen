"""Tensor-only KDA speculative verification and accepted-prefix advancement.

The serving pool uses [head, key, value] FP32 recurrence (NOT the transposed
state returned by the standalone model's FLA call). Short-conv pools retain
W-1 raw projections. Conv accumulates taps oldest first in FP32, applies
x / (1 + exp(-x)), then rounds to the projection dtype, as causal_conv1d does.
Weights/biases are consumed in their supplied precision; the serving caller
prepares them with the same _conv_weights helper as kda_decode_serving.

The recurrence matches serving's use_qk_l2norm_in_kernel, gate-in-kernel and
beta-sigmoid flags: SUM-of-squares + 1e-6 normalization, query scale D**-0.5,
key-wise decay, then the delta correction. Both gate forms are explicit.
There is no CPU/GPU implementation switch and no host readback. These tensor
operators are a correctness seam; hardware kernel parity/performance is a
separate validation, not implied by CPU numerical parity.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from batchgen.kv_cache.kda_state_gpu_manager import (
    commit_speculative_state_rows,
    validate_speculative_rows,
)

MODULE_CONTRACT = {
    "purpose": "KDA speculative math with read-only verification and explicit accept commit.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": ("batchgen.kv_cache.kda_state_gpu_manager",),
}


@dataclass(frozen=True)
class KDAVerifyInputs:
    """Projected inputs retained until commit/abort, without projecting again.

    q/k/v/g: [B,S,H,D], beta: [B,S,H] (RAW logits), A_log: [H],
    dt_bias: [H*D] or [H,D]. Conv weights: three [H*D,W] or [H*D,1,W]
    tensors; optional biases: [H*D]. q/k/v are PRE-conv projections.
    The owner must not overwrite these tensors before commit/abort.
    """

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    g: torch.Tensor
    beta: torch.Tensor
    A_log: torch.Tensor
    dt_bias: torch.Tensor | None
    conv_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    conv_biases: tuple[torch.Tensor | None, ...] = (None, None, None)
    lower_bound: float | None = -5.0
    scale: float | None = None

    @property
    def verify_width(self) -> int:
        return self.q.shape[1]


def _weight_matrix(weight):
    return weight[:, 0, :] if weight.ndim == 3 and weight.shape[1] == 1 else weight


def _validate_inputs(recurrent_state, convs, slots, inputs):
    if inputs.q.ndim != 4 or inputs.verify_width < 1:
        raise ValueError("q/k/v must be [batch, positive verify width, heads, dim]")
    batch, _, heads, dim = inputs.q.shape
    if (recurrent_state.ndim != 4 or recurrent_state.shape[1:] != (heads, dim, dim)
            or recurrent_state.dtype != torch.float32):
        raise ValueError("recurrent state must be FP32 [slots, heads, key, value]")
    if (slots.ndim != 1 or slots.shape[0] != batch
            or slots.dtype not in (torch.int32, torch.int64)
            or slots.device != recurrent_state.device):
        raise ValueError("slot_indices must be [batch] integers on the state device")
    if inputs.q.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("speculative KDA requires BF16 or FP32 projections")
    for tensor in (inputs.q, inputs.k, inputs.v):
        if (tensor.shape != inputs.q.shape or tensor.dtype != inputs.q.dtype
                or tensor.device != recurrent_state.device):
            raise ValueError("q/k/v geometry, dtype and device must match")
    if inputs.g.shape != inputs.q.shape or inputs.beta.shape != inputs.q.shape[:-1]:
        raise ValueError("raw gate and beta geometry does not match q")
    if inputs.A_log.shape != (heads,):
        raise ValueError("A_log must contain exactly the local heads")
    if inputs.dt_bias is not None and inputs.dt_bias.shape not in ((heads * dim,), (heads, dim)):
        raise ValueError("dt_bias must contain exactly the local head channels")
    if len(inputs.conv_weights) != 3 or len(inputs.conv_biases) != 3:
        raise ValueError("three conv weights and optional biases are required")
    for state, weight, bias in zip(convs, inputs.conv_weights, inputs.conv_biases):
        if (state.ndim != 3 or state.shape[:2] != (recurrent_state.shape[0], heads * dim)
                or state.shape[2] < 1 or state.dtype != inputs.q.dtype
                or state.device != recurrent_state.device):
            raise ValueError("short-conv state must match the raw projection dtype and channels")
        if _weight_matrix(weight).shape != (heads * dim, state.shape[2] + 1):
            raise ValueError("conv kernel must have exactly one more tap than its state")
        if bias is not None and bias.shape != (heads * dim,):
            raise ValueError("conv bias must have one entry per channel")
    tensors = (inputs.g, inputs.beta, inputs.A_log, *inputs.conv_weights,
               *inputs.conv_biases, inputs.dt_bias)
    if any(t is not None and t.device != recurrent_state.device for t in tensors):
        raise ValueError("all verify inputs must be on the state device")
    torch._assert_async(
        ((slots >= -1) & (slots < recurrent_state.shape[0])).all(),
        "verify state slot out of range (-1 is padding)",
    )


def _short_conv_step(raw, state, weight, bias):
    weight = _weight_matrix(weight).float()
    x = raw.flatten(1)
    acc = torch.zeros_like(x, dtype=torch.float32)
    if bias is not None:
        acc = acc + bias.float()
    for tap in range(state.shape[-1]):
        acc = torch.addcmul(acc, state[:, :, tap].float(), weight[:, tap])
    acc = torch.addcmul(acc, x.float(), weight[:, -1])
    output = (acc / (1.0 + torch.exp(-acc))).to(raw.dtype).view_as(raw)
    shifted = torch.cat((state[:, :, 1:], x.unsqueeze(-1)), dim=-1)
    return output, shifted


def kda_single_token_step(recurrent, conv_q, conv_k, conv_v, inputs, step_idx):
    """Functional one-token serving recurrence, never mutating its arguments.

    Callers validate geometry once before the fixed-width token loop. Returned
    recurrent state stays FP32; output and conv history keep projection dtype.
    """
    convolved = tuple(
        _short_conv_step(raw[:, step_idx], state, weight, bias)
        for raw, state, weight, bias in zip(
            (inputs.q, inputs.k, inputs.v), (conv_q, conv_k, conv_v),
            inputs.conv_weights, inputs.conv_biases,
        )
    )
    q, k, v = (pair[0].float() for pair in convolved)
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    q = q * (q.shape[-1] ** -0.5 if inputs.scale is None else inputs.scale)
    gate = inputs.g[:, step_idx].float()
    if inputs.dt_bias is not None:
        gate = gate + inputs.dt_bias.float().reshape(gate.shape[-2:])
    rate = inputs.A_log.float().exp().view(-1, 1)
    if inputs.lower_bound is None:
        log_decay = -rate * F.softplus(gate)
    else:
        log_decay = inputs.lower_bound * torch.sigmoid(rate * gate)
    beta = inputs.beta[:, step_idx].float().sigmoid()
    decayed = recurrent * log_decay.exp().unsqueeze(-1)
    delta = v - (k.unsqueeze(-1) * decayed).sum(-2)
    updated = decayed + (beta.unsqueeze(-1) * k).unsqueeze(-1) * delta.unsqueeze(-2)
    output = torch.einsum("bhk,bhkv->bhv", q, updated).to(inputs.v.dtype)
    return output, (updated, *(pair[1] for pair in convolved))


def _verify(recurrent_state, conv_q, conv_k, conv_v, slot_indices, inputs, checkpoints):
    pools = (recurrent_state, conv_q, conv_k, conv_v)
    _validate_inputs(recurrent_state, pools[1:], slot_indices, inputs)
    batch, width, heads, dim = inputs.q.shape
    if checkpoints is not None:
        # _overlaps inspects storage metadata only, including on CUDA. Refuse
        # any shared storage conservatively, even disjoint slices of a slab.
        # A caller's correctly shaped view must never turn scratch into live
        # state or overwrite a later input/checkpoint.
        sources = (*pools, inputs.q, inputs.k, inputs.v, inputs.g, inputs.beta)
        for i, checkpoint in enumerate(checkpoints):
            if any(torch._C._overlaps(checkpoint, t) for t in (*sources, *checkpoints[:i])):
                raise ValueError("checkpoint buffers must have independent storage")
        for pool, checkpoint in zip(pools, checkpoints):
            if (checkpoint.ndim != pool.ndim + 1 or checkpoint.shape[0] < batch
                    or checkpoint.shape[1] < width or checkpoint.shape[2:] != pool.shape[1:]
                    or checkpoint.dtype != pool.dtype or checkpoint.device != pool.device):
                raise ValueError("checkpoint workspace does not match the verify geometry")
    slots = slot_indices.to(torch.long).clamp(min=0)
    # index_select copies only this batch, never the full live pool. Working
    # states belong to verify; there is deliberately no write to a live view.
    states = tuple(pool.index_select(0, slots) for pool in pools)
    output = torch.empty((batch, width, heads, dim), dtype=inputs.v.dtype, device=inputs.v.device)
    valid = (slot_indices >= 0).view(batch, 1, 1)
    for step in range(width):
        value, states = kda_single_token_step(*states, inputs, step)
        output[:, step].copy_(torch.where(valid, value, 0))
        if checkpoints is not None:
            for checkpoint, state in zip(checkpoints, states):
                checkpoint[:batch, step].copy_(state)
    return output


@torch.no_grad()
def kda_verify_step_with_checkpoints(
    recurrent_state, conv_q, conv_k, conv_v, slot_indices, inputs,
    rec_ckpts, conv_q_ckpts, conv_k_ckpts, conv_v_ckpts,
):
    """Read-only causal verify into setup-allocated per-position checkpoints."""
    return _verify(
        recurrent_state, conv_q, conv_k, conv_v, slot_indices, inputs,
        (rec_ckpts, conv_q_ckpts, conv_k_ckpts, conv_v_ckpts),
    )


@torch.no_grad()
def kda_verify_step_readonly(recurrent_state, conv_q, conv_k, conv_v, slot_indices, inputs):
    """Return causal outputs and the retained projections, with live state unchanged."""
    return _verify(recurrent_state, conv_q, conv_k, conv_v, slot_indices, inputs, None), inputs


@torch.no_grad()
def kda_advance_accepted_only(
    recurrent_state, conv_q, conv_k, conv_v, slot_indices, accepted_counts, saved_verify_inputs,
):
    """Advance a live layer only by each row's accepted prefix, including zero.

    Work has static shape: the tensor mask step < count selects each row's
    state after every step. No rejected suffix can reach the committed state.
    """
    inputs = saved_verify_inputs
    pools = (recurrent_state, conv_q, conv_k, conv_v)
    _validate_inputs(recurrent_state, pools[1:], slot_indices, inputs)
    validate_speculative_rows(slot_indices, accepted_counts, recurrent_state, inputs.verify_width)
    slots = slot_indices.to(torch.long).clamp(min=0)
    states = tuple(pool.index_select(0, slots) for pool in pools)
    for step in range(inputs.verify_width):
        _, advanced = kda_single_token_step(*states, inputs, step)
        states = tuple(
            torch.where((step < accepted_counts).reshape((-1,) + (1,) * (old.ndim - 1)), new, old)
            for old, new in zip(states, advanced)
        )
    for pool, state in zip(pools, states):
        commit_speculative_state_rows(pool, slot_indices, accepted_counts > 0, state)
