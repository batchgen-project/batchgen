"""AOT vectorized CUDA C++ strided gated RMSNorm for KDA output.

Replaces the Triton _strided_gated_rmsnorm_kernel with a half-warp 128-bit
vectorized CUDA kernel (zero shared memory, zero barriers for D=128) plus a
warp-per-row generic path for arbitrary D. AOT-only in production.
"""

from __future__ import annotations

import logging

import torch

from batchgen_kernels import load_extension

logger = logging.getLogger(__name__)

_ext = None
_ext_tried = False


def _get_ext():
    global _ext, _ext_tried
    if not _ext_tried:
        _ext_tried = True
        try:
            _ext = load_extension(
                "batchgen_kernels.attention._C_strided_gated_rmsnorm",
                allow_dev_jit=False,
            )
        except ImportError as exc:
            logger.warning("batchgen_kernels.attention._C_strided_gated_rmsnorm unavailable: %s", exc)
            _ext = None
    return _ext


def strided_gated_rmsnorm_cuda_available() -> bool:
    return _get_ext() is not None


def supports_strided_gated_rmsnorm_cuda(
    o: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
) -> bool:
    if _get_ext() is None:
        return False
    if (
        not o.is_cuda
        or o.ndim != 3
        or o.dtype != torch.bfloat16
        or z.dtype != torch.bfloat16
        or out.dtype != torch.bfloat16
        or z.shape != o.shape
        or out.shape != o.shape
        or not o.is_contiguous()
        or not out.is_contiguous()
        or z.device != o.device
        or weight.device != o.device
        or out.device != o.device
    ):
        return False
    _, heads, dim = o.shape
    if z.stride(1) != dim or z.stride(2) != 1:
        return False
    if weight.dtype not in (torch.float32, torch.bfloat16) or not weight.is_contiguous():
        return False
    if weight.shape not in ((dim,), (heads, dim)):
        return False
    return True


def strided_gated_rmsnorm_cuda(
    o: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    ext = _get_ext()
    if ext is None:
        raise RuntimeError(
            "batchgen_kernels.attention._C_strided_gated_rmsnorm is not built; "
            "rebuild batchgen_kernels"
        )
    ext.strided_gated_rmsnorm_forward(o, z, weight, out, float(eps))
    return out
