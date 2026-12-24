"""V4.1 dense FP8 projections. CUDA callers never enter the eager oracles."""

import logging
from math import prod

import torch
import torch.nn.functional as F

from batchgen_kernels.ue8m0 import ceil_to_ue8m0, decode_ue8m0

logger = logging.getLogger(__name__)

MODULE_CONTRACT = {
    "purpose": "Dispatch V4.1 block-32 FP8 projections by CUDA architecture.",
    "state_lifetime": "process",
    "owned_mutable_state": ("weight_scale._dsv41_fp32", "_DEEPGEMM_BLOCK32_CACHE"),
    "allowed_collaborators": (
        "batchgen.ops.moe.marlin_grouped_moe",
        "batchgen_kernels.triton.dsv41_mxfp8",
        "batchgen_kernels.ue8m0",
        "deep_gemm",
    ),
}


def _check_fp8(
    a, a_scale, weight, weight_scale, *, allow_packed=False, allow_mn_fp32=False
):
    if a.ndim < 2 or weight.ndim != 2:
        raise ValueError("expected activations [..., K] and weight [N, K]")
    n, k = weight.shape
    m = prod(a.shape[:-1])
    mn = allow_mn_fp32 and a_scale.dtype == torch.float32
    if mn and (
        a_scale.ndim != 2
        or a_scale.shape != (m, k // 32)
        or a_scale.device != a.device
        or a_scale.stride(0) != 1
        or a_scale.stride(1) % 4
        or a_scale.stride(1) < m
    ):
        raise ValueError("expected aligned MN-major FP32 activation scales")
    packed_a = (
        allow_packed
        and a_scale.dtype == torch.uint8
        and a_scale.shape == (((m + 127) // 128) * ((k + 127) // 128) * 512,)
    )
    packed = (
        allow_packed
        and weight_scale.dtype == torch.uint8
        and weight_scale.shape == (((n + 127) // 128) * ((k + 127) // 128) * 512,)
    )
    if (
        not n
        or not k
        or n % 32
        or k % 32
        or a.size(-1) != k
        or (not mn and not packed_a and a_scale.shape != (*a.shape[:-1], k // 32))
        or (not packed and weight_scale.shape != (n // 32, k // 32))
    ):
        raise ValueError(
            "expected activation groups of 32 and 32x32 weight blocks"
        )
    if a.dtype != torch.float8_e4m3fn or weight.dtype != torch.float8_e4m3fn:
        raise TypeError("FP8 inputs must be E4M3FN")
    byte_scales = (weight_scale,) if mn else (a_scale, weight_scale)
    for scale in byte_scales:
        if scale.dtype not in (torch.float8_e8m0fnu, torch.uint8):
            raise TypeError("expected UE8M0 scales")
    if any(
        t.device != a.device or not t.is_contiguous()
        for t in (a, weight, *byte_scales)
    ):
        raise ValueError("expected contiguous FP8 operands on one device")


def reference_act_quant_fp8_ue8m0(x):
    """Eager reference for per-token quantization, including all-zero groups."""
    if x.ndim < 2 or not x.size(-1) or x.size(-1) % 32:
        raise ValueError("expected [..., K] with K divisible by 32")
    groups = x.float().unflatten(-1, (-1, 32))
    scale = ceil_to_ue8m0(groups.abs().amax(-1).clamp_min(1e-4) / 448.0)
    q = (groups / scale.unsqueeze(-1)).clamp(-448, 448)
    return q.flatten(-2).to(torch.float8_e4m3fn), scale.to(torch.float8_e8m0fnu)


def reference_block32_dot(a, sa, weight, sw):
    """FP32 partial dots for unpacked values and decoded per-row scales."""
    out = a.new_zeros((*a.shape[:-1], weight.size(0)), dtype=torch.float32)
    for i, (x, w) in enumerate(
        zip(a.split(32, -1), weight.split(32, -1), strict=True)
    ):
        out += F.linear(x.float(), w.float()) * sa[..., i, None] * sw[:, i]
    return out.bfloat16()


def reference_fp8_block32_gemm(a, a_scale, weight, weight_scale):
    """Eager oracle with an independent FP32 partial dot per K block."""
    _check_fp8(a, a_scale, weight, weight_scale)
    sa = decode_ue8m0(a_scale)
    sw = decode_ue8m0(weight_scale).repeat_interleave(32, 0)
    return reference_block32_dot(a, sa, weight, sw)


def reference_mxfp8_linear(x, weight, weight_scale):
    """Reference projection from unquantized activations."""
    return reference_fp8_block32_gemm(
        *reference_act_quant_fp8_ue8m0(x), weight, weight_scale
    )


def interleave_mx_scales(scale, *, block_rows=1):
    """Pack UE8M0 bytes into FlashInfer's flat 128x4 scale-factor tiles.

    A dense weight shares a scale across 32 rows. Broadcast those rows into
    the swizzled layout directly, without materializing a repeated matrix.
    """
    raw = scale.view(torch.uint8)
    rows, groups = raw.shape[-2:]
    tile_rows = 128 // block_rows
    if rows % tile_rows or groups % 4:
        raw = F.pad(raw, (0, -groups % 4, 0, -rows % tile_rows))
    tiles = raw.reshape(-1, 4, 32 // block_rows, raw.size(-1) // 4, 4)
    return (
        tiles.expand(-1, -1, 32, -1, -1)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(-1)
    )


def _flashinfer_gemm(a, a_scale, weight, weight_scale):
    try:
        from flashinfer.gemm import mm_mxfp8
    except (ImportError, OSError) as exc:
        raise RuntimeError("Blackwell requires FlashInfer mm_mxfp8") from exc
    if not callable(mm_mxfp8):
        raise RuntimeError("Blackwell requires FlashInfer mm_mxfp8")
    if not len(a):
        return a.new_empty((0, len(weight)), dtype=torch.bfloat16)
    return mm_mxfp8(
        a,
        weight.t(),
        a_scale if a_scale.ndim == 1 else interleave_mx_scales(a_scale),
        weight_scale if weight_scale.ndim == 1
        else interleave_mx_scales(weight_scale, block_rows=32),
        out_dtype=torch.bfloat16,
        use_8x4_sf_layout=False,
        backend="auto",
    )


_GEMV_MAX_M = 2


def _use_sm90_gemv(major, m, n):
    # SM90 scalar small-M GEMV beats DeepGEMM at M<=2; DeepGEMM Tensor Cores win at M>=4.
    return major == 9 and 0 < m <= _GEMV_MAX_M


def _sm90_bf16_gemv(x, weight, weight_scale, *, out=None, limit=None):
    from batchgen.ops.moe.marlin_grouped_moe import _sm90_module

    if x.ndim < 2 or weight.ndim != 2:
        raise ValueError("expected activations [..., K] and weight [N, K]")
    shape = (*x.shape[:-1], weight.size(0))
    if out is None:
        out = x.new_empty(shape, dtype=torch.bfloat16)
    elif (
        out.shape != shape or out.device != x.device
        or out.dtype != torch.bfloat16 or not out.is_contiguous()
    ):
        raise ValueError(f"expected contiguous BF16 out of shape {shape} on {x.device}")
    # Loading the Marlin extension registers the fused BF16 operator.
    _sm90_module(x, weight, weight_scale, out)
    torch.ops.batchgen.dsv41_sm90_mxfp8_smallm(
        x.flatten(0, -2), weight, weight_scale, out.flatten(0, -2), limit
    )
    return out


_DEEPGEMM_BLOCK32_CACHE: dict[int, tuple[object, bool]] = {}


def _probe_deepgemm_block32(fp8_gemm_nt, device: torch.device | None) -> bool:
    """Verify the installed deep_gemm supports SM90 block-32 recipe=(1, 32, 32)."""
    if device is None or device.type != "cuda" or not torch.cuda.is_available():
        return True
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _DEEPGEMM_BLOCK32_CACHE.get(dev_idx)
    if cached is not None and cached[0] is fp8_gemm_nt:
        return cached[1]
    if torch.cuda.is_current_stream_capturing():
        return True
    with torch.cuda.device(dev_idx):
        a = torch.zeros((4, 128), device=device, dtype=torch.float8_e4m3fn)
        a_sf = torch.ones((4, 4), device=device, dtype=torch.float32).t()
        w = torch.zeros((128, 128), device=device, dtype=torch.float8_e4m3fn)
        w_sf = torch.ones((4, 4), device=device, dtype=torch.float32)
        out = torch.empty((4, 128), device=device, dtype=torch.bfloat16)
        try:
            fp8_gemm_nt((a, a_sf), (w, w_sf), out, recipe=(1, 32, 32))
            supported = True
        except RuntimeError as exc:
            logger.warning(
                "deep_gemm fp8_gemm_nt does not support recipe=(1, 32, 32) on SM90; "
                "routing dense block-32 FP8 projections to Triton dsv41_fp8_block32_gemm: %s",
                exc,
            )
            supported = False
    _DEEPGEMM_BLOCK32_CACHE[dev_idx] = (fp8_gemm_nt, supported)
    return supported


def _deepgemm_nt(device: torch.device | None = None):
    try:
        from deep_gemm import fp8_gemm_nt
    except (ImportError, OSError) as exc:
        logger.warning("deep_gemm fp8_gemm_nt unavailable on SM90: %s", exc)
        return None
    if not _probe_deepgemm_block32(fp8_gemm_nt, device):
        return None
    return fp8_gemm_nt


def _sm90_gemm(a, a_scale, weight, weight_scale, out=None):
    if not len(a):
        return out if out is not None else a.new_empty((0, len(weight)), dtype=torch.bfloat16)
    fp8_gemm_nt = _deepgemm_nt(a.device)
    if fp8_gemm_nt is None:
        if a_scale.dtype == torch.float32:
            raise RuntimeError("MN-major FP32 activation scales require DeepGEMM")
        from batchgen_kernels.triton.dsv41_mxfp8 import dsv41_fp8_block32_gemm

        result = dsv41_fp8_block32_gemm(a, a_scale, weight, weight_scale)
        return result if out is None else out.copy_(result)

    # Keep the decoded blocks with their owner, never keyed by a recycled
    # allocator address. Bound inference weights are immutable and have no
    # version counter. Ordinary tensors may be updated between calls.
    version = None if weight_scale.is_inference() else weight_scale._version
    cached = getattr(weight_scale, "_dsv41_fp32", None)
    if cached is None or cached[0] != version:
        cached = version, decode_ue8m0(weight_scale)
        weight_scale._dsv41_fp32 = cached
    # MN-major FP32 with a 16-byte aligned leading dimension for Hopper TMA.
    if a_scale.dtype != torch.float32:
        sa = decode_ue8m0(a_scale)
        aligned_m = (len(a) + 3) // 4 * 4
        a_scale = sa.new_empty((sa.size(1), aligned_m)).t()[:len(a)]
        a_scale.copy_(sa)
    if out is None:
        out = a.new_empty((len(a), len(weight)), dtype=torch.bfloat16)
    fp8_gemm_nt((a, a_scale), (weight, cached[1]), out, recipe=(1, 32, 32))
    return out


def _fp8_backend(major):
    if major == 9:
        return _sm90_gemm
    if major >= 10:
        return _flashinfer_gemm
    raise RuntimeError(f"unsupported CUDA major {major} for V4.1 FP8")


def _cuda_major(x):
    if not x.is_cuda:
        raise RuntimeError("V4.1 FP8 serving requires CUDA")
    return torch.cuda.get_device_capability(x.device)[0]


def act_quant_fp8_ue8m0(x):
    """Quantize a BF16 activation to E4M3FN with one UE8M0 byte per 32 values."""
    if _cuda_major(x) < 9:
        raise RuntimeError(
            "V4.1 FP8 activation quantization requires SM90 or newer"
        )
    from batchgen_kernels.triton.dsv41_mxfp8 import dsv41_act_quant_fp8_ue8m0

    return dsv41_act_quant_fp8_ue8m0(x)


def fp8_block32_gemm(a, a_scale, weight, weight_scale, *, out=None):
    """Multiply quantized A by W.T, preserving all token dimensions."""
    major = _cuda_major(a)
    m = prod(a.shape[:-1])
    if a_scale is None and a.dtype == torch.bfloat16:
        if _use_sm90_gemv(major, m, weight.size(0)):
            return _sm90_bf16_gemv(a, weight, weight_scale, out=out)
        a, a_scale = act_quant_for_linear(a, n=weight.size(0))
    if _use_sm90_gemv(major, m, weight.size(0)) and a_scale.dtype != torch.float32:
        from batchgen.ops.moe.marlin_grouped_moe import dsv41_sm90_mxfp8_gemv

        backend = dsv41_sm90_mxfp8_gemv
    else:
        backend = _fp8_backend(major)
    _check_fp8(
        a, a_scale, weight, weight_scale,
        allow_packed=backend is _flashinfer_gemm,
        allow_mn_fp32=backend is _sm90_gemm,
    )
    if a_scale.ndim > 2:
        a_scale = a_scale.flatten(0, -2)
    shape = (*a.shape[:-1], weight.size(0))
    if out is not None and (
        out.shape != shape or out.device != a.device
        or out.dtype != torch.bfloat16 or not out.is_contiguous()
    ):
        raise ValueError(f"expected contiguous BF16 out of shape {shape} on {a.device}")
    with torch.cuda.device(a.device):
        args = (a.flatten(0, -2), a_scale, weight, weight_scale)
        if out is None:
            return backend(*args).view(shape)
        if backend is _flashinfer_gemm:
            return out.copy_(backend(*args).view(shape))
        backend(*args, out=out.view(m, weight.size(0)))
        return out


def _use_mn_fp32(x, major, n=0):
    m = prod(x.shape[:-1])
    return (
        major == 9 and m > 0 and not _use_sm90_gemv(major, m, n)
        and _deepgemm_nt(x.device) is not None
    )


def act_quant_for_linear(x, *, n=0):
    """Quantize activations for the SM90/SM120 block-32 FP8 projection backend."""
    major = _cuda_major(x)
    if _use_mn_fp32(x, major, n):
        from batchgen_kernels.triton.dsv41_mxfp8 import (
            dsv41_act_quant_fp8_mn_fp32,
        )

        return dsv41_act_quant_fp8_mn_fp32(x)
    if major == 12:
        from batchgen_kernels.triton.dsv41_mxfp8 import (
            dsv41_act_quant_fp8_ue8m0_swizzled,
        )

        return dsv41_act_quant_fp8_ue8m0_swizzled(x)
    return act_quant_fp8_ue8m0(x)


def mxfp8_linear(x, weight, weight_scale, *, out=None):
    """BF16 to BF16 projection using V4.1's dynamic block-32 activations."""
    if (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and prod(x.shape[:-1]) == 1
        and weight.size(1) <= 1536
        and _cuda_major(x) == 9
    ):
        return _sm90_bf16_gemv(x, weight, weight_scale, out=out)
    return fp8_block32_gemm(
        *act_quant_for_linear(x, n=weight.size(0)), weight, weight_scale, out=out
    )


def swiglu_clamp_mxfp8_linear(gate_up, limit, weight, weight_scale, *, out=None):
    """Quantize the BF16-rounded shared activation in the SwiGLU kernel."""
    major = _cuda_major(gate_up)
    if _use_sm90_gemv(major, prod(gate_up.shape[:-1]), weight.size(0)):
        return _sm90_bf16_gemv(gate_up, weight, weight_scale, out=out, limit=limit)
    if _use_mn_fp32(gate_up, major, weight.size(0)):
        from batchgen_kernels.triton.dsv41_mxfp8 import (
            dsv41_swiglu_clamp_quant_fp8_mn_fp32,
        )

        a, sa = dsv41_swiglu_clamp_quant_fp8_mn_fp32(gate_up, limit)
    else:
        from batchgen_kernels.triton.dsv41_mxfp8 import (
            dsv41_swiglu_clamp_quant_fp8_ue8m0,
        )

        a, sa = dsv41_swiglu_clamp_quant_fp8_ue8m0(gate_up, limit, swizzle=major == 12)
    shape = (*gate_up.shape[:-1], weight.size(0))
    if out is None:
        return fp8_block32_gemm(a, sa, weight, weight_scale).view(shape)
    if out.shape != shape:
        raise ValueError(f"expected out of shape {shape}")
    fp8_block32_gemm(a, sa, weight, weight_scale, out=out.view(*a.shape[:-1], weight.size(0)))
    return out
