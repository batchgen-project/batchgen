"""AOT single-pass multi-warp CUDA Block-Attention-Residual + RMSNorm (PDL).

Replaces the 1-CTA two-pass Triton kernel for BF16 hidden sizes H in
[512, 8192] (multiple of 512) and num_bank_rows NB in [1, 8]. AOT-only in
production so no per-worker JIT build ever triggers during decode.
"""

from __future__ import annotations

import logging
from typing import Optional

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
                "batchgen_kernels.attention._C_attn_res_rmsnorm",
                allow_dev_jit=False,
            )
        except ImportError as exc:
            logger.warning("batchgen_kernels.attention._C_attn_res_rmsnorm unavailable: %s", exc)
            _ext = None
    return _ext


def attn_res_rmsnorm_cuda_available() -> bool:
    return _get_ext() is not None


def supports_attn_res_rmsnorm_cuda(
    prefix_sum: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    ln_w: torch.Tensor,
    *,
    add_src: Optional[torch.Tensor] = None,
    add_src2: Optional[torch.Tensor] = None,
    prefix_out: Optional[torch.Tensor] = None,
) -> bool:
    if _get_ext() is None:
        return False
    if (
        not prefix_sum.is_cuda
        or prefix_sum.dtype != torch.bfloat16
        or prefix_sum.ndim != 2
        or prefix_sum.stride(1) != 1
        or (prefix_sum.stride(0) % 8) != 0
        or (prefix_sum.data_ptr() & 15) != 0
    ):
        return False
    h = int(prefix_sum.shape[1])
    if h < 512 or h > 8192 or (h % 512) != 0:
        return False
    if (
        not bank.is_cuda
        or bank.dtype != torch.bfloat16
        or bank.ndim != 3
        or bank.shape[0] != prefix_sum.shape[0]
        or bank.shape[2] != h
        or not (1 <= int(bank.shape[1]) <= 8)
        or bank.stride(2) != 1
        or (bank.stride(0) % 8) != 0
        or (bank.stride(1) % 8) != 0
        or (bank.data_ptr() & 15) != 0
    ):
        return False
    if (
        not cw.is_cuda
        or cw.dtype != torch.float32
        or cw.ndim != 1
        or cw.shape[0] != h
        or not cw.is_contiguous()
        or (cw.data_ptr() & 15) != 0
    ):
        return False
    if (
        not ln_w.is_cuda
        or ln_w.dtype != torch.bfloat16
        or ln_w.ndim != 1
        or ln_w.shape[0] != h
        or not ln_w.is_contiguous()
        or (ln_w.data_ptr() & 15) != 0
    ):
        return False
    for extra in (add_src, add_src2, prefix_out):
        if extra is None:
            continue
        if (
            not extra.is_cuda
            or extra.dtype != torch.bfloat16
            or extra.ndim != 2
            or extra.shape[1] != h
            or extra.stride(1) != 1
            or (extra.stride(0) % 8) != 0
            or (extra.data_ptr() & 15) != 0
        ):
            return False
    return True


def attn_res_rmsnorm_cuda(
    prefix_sum: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    ln_w: torch.Tensor,
    res_eps: float,
    ln_eps: float,
    *,
    out: Optional[torch.Tensor] = None,
    add_mode: int = 0,
    add_src: Optional[torch.Tensor] = None,
    add_src2: Optional[torch.Tensor] = None,
    idx: Optional[torch.Tensor] = None,
    valid: Optional[torch.Tensor] = None,
    prefix_out: Optional[torch.Tensor] = None,
    write_prefix_out: bool = False,
) -> torch.Tensor:
    ext = _get_ext()
    if ext is None:
        raise RuntimeError(
            "batchgen_kernels.attention._C_attn_res_rmsnorm is not built; "
            "rebuild batchgen_kernels"
        )
    if out is None:
        out = torch.empty_like(prefix_sum)
    ext.attn_res_rmsnorm(
        prefix_sum,
        bank,
        cw,
        ln_w,
        out,
        float(res_eps),
        float(ln_eps),
        int(add_mode),
        add_src,
        add_src2,
        idx,
        valid,
        prefix_out,
        bool(write_prefix_out),
    )
    return out
