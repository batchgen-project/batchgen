"""Triton SiTU-and-multiply for Kimi-K3 (shared expert / dense MLP).

``SituAndMul.forward`` is ~10 elementwise launches (two fp32 casts, tanh,
divides, sigmoid, products, the cast back); in the decode graph that is
~12 us per MoE layer of tiny kernels. This kernel reads ``[gate, up]`` once
and writes the product: the same fp32 math and one rounding to the output
dtype. ``tanh`` is evaluated as ``1 - 2 / (exp(2x) + 1)``, which agrees with
libdevice to fp32 rounding; the row layout ([rows, 2d] -> [rows, d]) is the
module's contract.
"""
import logging

import torch

_TRITON_IMPORT_ERROR = None
_FALLBACK_WARNED = False
_CUDA_FALLBACK_WARNED = False


def _warn_situ_cuda_fallback_once() -> None:
    global _CUDA_FALLBACK_WARNED
    if _CUDA_FALLBACK_WARNED:
        return
    _CUDA_FALLBACK_WARNED = True
    logging.getLogger(__name__).warning(
        "[K3] AOT batchgen_kernels.common._C_situ_and_mul unavailable on CUDA; "
        "using Triton _situ_mul_kernel"
    )

try:  # pragma: no cover - environment dependent
    import triton
    import triton.language as tl
    _TRITON_OK = True
except Exception as _exc:  # noqa: BLE001
    _TRITON_OK = False
    _TRITON_IMPORT_ERROR = _exc


def _reset_fallback_warned() -> None:
    global _FALLBACK_WARNED
    _FALLBACK_WARNED = False


def warn_situ_eager_fallback_once() -> None:
    """One WARNING when a CUDA SiTU-and-mul runs the eager ~10-kernel form."""
    global _FALLBACK_WARNED
    if _FALLBACK_WARNED:
        return
    from batchgen.eventlog import process as eventlog_process

    reason = (str(_TRITON_IMPORT_ERROR) if _TRITON_IMPORT_ERROR is not None
              else "triton imported but the kernel is disabled")
    _FALLBACK_WARNED = True
    eventlog_process.emit_or_defer_startup_log(
        lambda reason=reason: logging.getLogger(__name__).warning(
            "[K3] Triton situ_and_mul unavailable on CUDA; using the eager "
            "~10-kernel form: %s", reason,
        ),
        on_discard=_reset_fallback_warned,
    )


if _TRITON_OK:

    @triton.jit
    def _tanh(x):
        # numerically safe: exp(2x) overflows to inf -> 1 - 0 = 1; exp(-large) -> 1 - 2/1 = -1
        return 1.0 - 2.0 / (tl.exp(2.0 * x) + 1.0)

    @triton.jit
    def _situ_mul_kernel(
        x_ptr, y_ptr, d, stride_x, stride_y,
        beta, inv_beta, linear_beta, inv_linear_beta,
        HAS_LINEAR_BETA: tl.constexpr, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cb = tl.program_id(1)
        cols = cb * BLOCK + tl.arange(0, BLOCK)
        mask = cols < d
        base = x_ptr + row * stride_x
        gate = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(base + d + cols, mask=mask, other=0.0).to(tl.float32)
        situ_a = beta * _tanh(gate * inv_beta) * tl.sigmoid(gate)
        if HAS_LINEAR_BETA:
            up = linear_beta * _tanh(up * inv_linear_beta)
        out = situ_a * up
        tl.store(y_ptr + row * stride_y + cols, out.to(y_ptr.dtype.element_ty), mask=mask)


def situ_triton_available() -> bool:
    return _TRITON_OK


def situ_and_mul_triton(
    x: torch.Tensor,
    beta: float,
    linear_beta,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``x[..., :d]`` = gate, ``x[..., d:]`` = up -> ``[..., d]``.

    Accepts strided 2-D slices (``stride(1) == 1``) without copying and writes
    into ``out`` (which may have a narrower dtype such as BF16 when ``x`` is
    FP32) in a single pass.
    """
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
                f"situ_and_mul_triton out shape/device/stride mismatch: "
                f"got {tuple(y.shape)} on {y.device} stride={y.stride()}, "
                f"expected ({rows}, {d}) on {x.device}"
            )
        ret_shape = out.shape
    if rows == 0:
        return y.reshape(ret_shape)

    # Prefer the AOT vectorized CUDA C++ kernel on CUDA (no silent fallback).
    try:
        from batchgen_kernels.common.situ_and_mul import (
            situ_and_mul_cuda,
            supports_situ_and_mul_cuda,
        )
    except ImportError as exc:
        logging.warning("CUDA situ_and_mul kernel unavailable: %s", exc)
        supports_situ_and_mul_cuda = None
        situ_and_mul_cuda = None
    if supports_situ_and_mul_cuda is not None and supports_situ_and_mul_cuda(x2, out=y):
        situ_and_mul_cuda(x2, beta, linear_beta, out=y)
        return y.reshape(ret_shape)
    if torch.cuda.is_available() and x2.is_cuda:
        _warn_situ_cuda_fallback_once()

    block = 1024
    grid = (rows, triton.cdiv(d, block))
    has_lb = linear_beta is not None
    lb = float(linear_beta) if has_lb else 1.0
    _situ_mul_kernel[grid](
        x2, y, d, x2.stride(0), y.stride(0),
        float(beta), 1.0 / float(beta), lb, 1.0 / lb,
        HAS_LINEAR_BETA=has_lb, BLOCK=block, num_warps=4,
    )
    return y.reshape(ret_shape)
