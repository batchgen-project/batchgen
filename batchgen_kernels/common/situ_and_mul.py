"""AOT vectorized CUDA C++ SiTU-and-multiply activation.

Replaces the Triton _situ_mul_kernel on CUDA with a 128-bit coalesced uint4
kernel for BF16 plus a general BF16/FP16/FP32 path. AOT-only in production.
"""

from __future__ import annotations

import logging

import torch

from batchgen_kernels import load_extension

logger = logging.getLogger(__name__)

_ext = None
_ext_tried = False
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _get_ext():
    global _ext, _ext_tried
    if not _ext_tried:
        _ext_tried = True
        try:
            _ext = load_extension(
                "batchgen_kernels.common._C_situ_and_mul",
                allow_dev_jit=False,
            )
        except ImportError as exc:
            logger.warning("batchgen_kernels.common._C_situ_and_mul unavailable: %s", exc)
            _ext = None
    return _ext


def situ_and_mul_cuda_available() -> bool:
    return _get_ext() is not None


def supports_situ_and_mul_cuda(
    x: torch.Tensor,
    out: torch.Tensor | None = None,
) -> bool:
    if _get_ext() is None:
        return False
    if not x.is_cuda or x.dtype not in _SUPPORTED_DTYPES or x.shape[-1] % 2 != 0:
        return False
    if out is not None:
        if not out.is_cuda or out.device != x.device or out.dtype not in _SUPPORTED_DTYPES:
            return False
    return True


def situ_and_mul_cuda(
    x: torch.Tensor,
    beta: float,
    linear_beta,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    ext = _get_ext()
    if ext is None:
        raise RuntimeError(
            "batchgen_kernels.common._C_situ_and_mul is not built; "
            "rebuild batchgen_kernels"
        )
    d = x.shape[-1] // 2
    if x.ndim == 2 and x.stride(1) == 1:
        x2 = x
    else:
        x2 = x.reshape(-1, 2 * d)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
    rows = x2.shape[0]
    if out is None:
        y = torch.empty((rows, d), dtype=x.dtype, device=x.device)
        ret_shape = (*x.shape[:-1], d)
    else:
        y = out.reshape(-1, d)
        if y.shape != (rows, d) or y.device != x.device or y.stride(1) != 1:
            raise ValueError(
                f"situ_and_mul_cuda out shape/device/stride mismatch: "
                f"got {tuple(y.shape)} on {y.device} stride={y.stride()}, "
                f"expected ({rows}, {d}) on {x.device}"
            )
        ret_shape = out.shape
    if rows == 0 or d == 0:
        return y.reshape(ret_shape)
    has_lb = linear_beta is not None
    lb = float(linear_beta) if has_lb else 1.0
    ext.situ_and_mul_forward(x2, y, float(beta), has_lb, lb)
    return y.reshape(ret_shape)
