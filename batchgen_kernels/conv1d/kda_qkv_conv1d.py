"""AOT vectorized CUDA C++ token-major depthwise Q/K/V causal conv1d (W=4).

Replaces the Triton _kda_qkv_conv_kernel on CUDA with 256-bit SM100+ streaming
loads (ld.global.nc.L1::no_allocate.L2::evict_first.v4.b64) / 128-bit fallback
and streaming stores across BLOCK_T=128 (long prefill) / 64 tiles.
AOT-only in production (allow_dev_jit=False) so no per-worker JIT runs at serve
time.
"""

from __future__ import annotations

import logging

import torch

from batchgen_kernels import load_extension

logger = logging.getLogger(__name__)

_ext = None
_ext_tried = False
_WIDTH = 4


def _get_ext():
    global _ext, _ext_tried
    if not _ext_tried:
        _ext_tried = True
        try:
            _ext = load_extension(
                "batchgen_kernels.conv1d._C_kda_qkv_conv1d",
                allow_dev_jit=False,
            )
        except ImportError as exc:
            logger.warning("batchgen_kernels.conv1d._C_kda_qkv_conv1d unavailable: %s", exc)
            _ext = None
    return _ext


def kda_qkv_conv1d_cuda_available() -> bool:
    return _get_ext() is not None


def _weight_2d(weight: torch.Tensor) -> torch.Tensor:
    if weight.ndim == 3 and weight.shape[1] == 1:
        return weight.squeeze(1)
    return weight


def supports_kda_qkv_conv1d_cuda(inputs, weights, states) -> bool:
    if _get_ext() is None:
        return False
    if len(inputs) not in (1, 3):
        return False
    x0 = inputs[0]
    if (
        not x0.is_cuda
        or x0.ndim != 2
        or x0.dtype != torch.bfloat16
        or x0.stride(1) != 1
    ):
        return False
    channels = x0.shape[1]
    s0 = states[0]
    for src, weight, pool in zip(inputs, weights, states):
        w2 = _weight_2d(weight)
        if (
            not src.is_cuda
            or src.shape != x0.shape
            or src.stride() != x0.stride()
            or src.dtype != torch.bfloat16
            or src.device != x0.device
            or w2.shape != (channels, _WIDTH)
            or w2.dtype != torch.bfloat16
            or w2.device != x0.device
            or pool is None
            or pool.ndim != 3
            or pool.shape != s0.shape
            or pool.stride() != s0.stride()
            or pool.shape[1:] != (channels, _WIDTH - 1)
            or pool.dtype != torch.bfloat16
            or pool.device != x0.device
        ):
            return False
    return True


def kda_qkv_conv1d_cuda(
    inputs,
    outputs,
    weights,
    biases,
    states,
    cu_seqlens: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    pad_slot_id: int = -1,
):
    ext = _get_ext()
    if ext is None:
        raise RuntimeError(
            "batchgen_kernels.conv1d._C_kda_qkv_conv1d is not built; "
            "rebuild batchgen_kernels"
        )
    branches = len(inputs)
    if branches not in (1, 3):
        raise ValueError(f"kda_qkv_conv1d_cuda expects 1 or 3 branches, got {branches}")
    if branches == 1:
        inputs = inputs * 3
        outputs = outputs * 3
        weights = weights * 3
        biases = biases * 3
        states = states * 3
    ext.kda_qkv_conv1d_forward(
        inputs[0], inputs[1], inputs[2],
        outputs[0], outputs[1], outputs[2],
        weights[0], weights[1], weights[2],
        biases[0], biases[1], biases[2],
        states[0], states[1], states[2],
        cu_seqlens,
        cache_indices,
        has_initial_state,
        int(branches),
        int(pad_slot_id),
    )
    return outputs[:branches]


def kda_qkv_conv1d_v2_cuda(
    inputs,
    outputs,
    weights,
    biases,
    states,
    cu_seqlens: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    pad_slot_id: int = -1,
):
    """Explicit v2 entry point (256-bit streaming SM103a path)."""
    ext = _get_ext()
    if ext is None:
        raise RuntimeError(
            "batchgen_kernels.conv1d._C_kda_qkv_conv1d is not built; "
            "rebuild batchgen_kernels"
        )
    branches = len(inputs)
    if branches not in (1, 3):
        raise ValueError(f"kda_qkv_conv1d_v2_cuda expects 1 or 3 branches, got {branches}")
    if branches == 1:
        inputs = inputs * 3
        outputs = outputs * 3
        weights = weights * 3
        biases = biases * 3
        states = states * 3
    fn = getattr(ext, "kda_qkv_conv1d_forward_v2", ext.kda_qkv_conv1d_forward)
    fn(
        inputs[0], inputs[1], inputs[2],
        outputs[0], outputs[1], outputs[2],
        weights[0], weights[1], weights[2],
        biases[0], biases[1], biases[2],
        states[0], states[1], states[2],
        cu_seqlens,
        cache_indices,
        has_initial_state,
        int(branches),
        int(pad_slot_id),
    )
    return outputs[:branches]
