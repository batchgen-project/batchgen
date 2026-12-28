"""Triton RMSNorm for Kimi-K3 decode: one program per row, one pass.

``batchgen_kernels.attention._C_fused_ops.rmsnorm_forward`` is one launch but
walks each row with 256 scalar-load threads over two passes; at the K3 decode
shapes ([bucket, 7168] / [ntp, 3584] rows) it is latency-bound at ~12 us per
call, and the whole-model graph replays ~327 norms per step. This kernel
loads the row once with vectorized accesses (BLOCK = next pow2 of the hidden
size), does the fp32 math and writes the bf16 result: ~2-3 us per call.
Numerics match the CUDA kernel (fp32 sum of squares, fp32 scale, one rounding).
"""
import torch

_TRITON_IMPORT_ERROR = None

try:  # pragma: no cover - environment dependent
    import triton
    import triton.language as tl
    _TRITON_OK = True
except Exception as _exc:  # noqa: BLE001
    _TRITON_OK = False
    _TRITON_IMPORT_ERROR = _exc


def triton_import_error():
    """The exception that disabled the Triton kernels here, or None."""
    return _TRITON_IMPORT_ERROR


if _TRITON_OK:

    @triton.jit
    def _rmsnorm_row_kernel(
        x_ptr, w_ptr, y_ptr,
        hidden: tl.constexpr, eps,
        stride_x_row,
        stride_y_row,
        BLOCK: tl.constexpr,
        ROUND_INPUT: tl.constexpr = False,
    ):
        # int64 row offset prevents int32 overflow on large prefill token rows.
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < hidden
        x = tl.load(x_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
        if ROUND_INPUT:
            # Match the BF16 tensor boundary after the FP32 reduce-scatter.
            x = x.to(tl.bfloat16).to(tl.float32)
        ss = tl.sum(x * x, axis=0)
        inv = 1.0 / tl.sqrt(ss / hidden + eps)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = x * inv * w
        tl.store(y_ptr + row * stride_y_row + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


def triton_rmsnorm_available() -> bool:
    return _TRITON_OK


def triton_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm over the last dim of a CUDA tensor; same dtype in and out."""
    hidden = x.shape[-1]
    if x.ndim == 2 and x.stride(1) == 1:
        x2 = x
    else:
        x2 = x.reshape(-1, hidden)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
    rows = x2.shape[0]
    y = torch.empty((rows, hidden), dtype=x2.dtype, device=x2.device)
    if rows == 0:
        return y.view(*x.shape)
    block = triton.next_power_of_2(hidden)
    num_warps = 4 if block <= 2048 else (8 if block <= 8192 else 16)
    _rmsnorm_row_kernel[(rows,)](
        x2, weight, y, hidden, float(eps), x2.stride(0), y.stride(0),
        BLOCK=block, num_warps=num_warps,
    )
    return y.view(*x.shape)


def triton_cast_rmsnorm_bf16(
    x_fp32: torch.Tensor, weight: torch.Tensor, eps: float, *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Round FP32 reduce-scatter rows to BF16 before the FP32 RMSNorm math."""
    if x_fp32.ndim != 2 or x_fp32.dtype != torch.float32 or x_fp32.stride(1) != 1:
        raise ValueError("expected FP32 rows with contiguous hidden dimension")
    rows, hidden = x_fp32.shape
    if weight.shape != (hidden,) or not weight.is_contiguous() or weight.device != x_fp32.device:
        raise ValueError("expected a contiguous RMSNorm weight vector on the input device")
    if out is None:
        out = x_fp32.new_empty((rows, hidden), dtype=torch.bfloat16)
    elif (out.shape != x_fp32.shape or out.dtype != torch.bfloat16
          or out.stride(1) != 1 or out.device != x_fp32.device):
        raise ValueError("expected matching BF16 output rows on the input device")
    if rows:
        _rmsnorm_row_kernel[(rows,)](
            x_fp32, weight, out, hidden, float(eps), x_fp32.stride(0), out.stride(0),
            BLOCK=triton.next_power_of_2(hidden), ROUND_INPUT=True, num_warps=8,
        )
    return out
