"""UE8M0 scale helpers for Blackwell FP8 block quantization.

Blackwell (SM100/SM103/SM120) FP8 GEMM paths consume per-block scales in UE8M0:
an unsigned power of two whose FP32 encoding has a clear sign bit and a zero
mantissa. Hopper/Ada/Ampere keep the legacy arbitrary-FP32 scale layout.
This module decides which layout a device needs and rounds/validates scale
tensors accordingly.

Dependencies: torch only — importable without triton or deep_gemm, so CPU
unit tests and host-side tooling can use it. Runtime functions perform no
host/device synchronization (no ``.item()``/``.cpu()``/``.numpy()``); value
checks go through ``torch._assert_async``.
"""

import torch

_FP32_MANTISSA_MASK = 0x007FFFFF
_FP32_EXPONENT_MASK = 0x7F800000
_FP32_MIN_NORMAL_BITS = 0x00800000  # bit pattern of 2**-126
# Sign bit | mantissa bits (0x807FFFFF), expressed as a signed int32 so torch
# can apply it to an int32 tensor. A UE8M0 value masks to zero.
_SIGN_OR_MANTISSA_MASK = 0x807FFFFF - (1 << 32)
_UE8M0_MAX = 2.0 ** 127


def uses_ue8m0(device):
    """Return whether ``device`` requires UE8M0 FP8 scales.

    CPU returns False without initializing CUDA. CUDA majors 10 and 12
    return True; majors 8 and 9 keep the legacy scale layout and return
    False. Any other architecture raises: the scale layout is part of the
    kernel ABI and must be decided explicitly, never guessed.
    """
    device = torch.device(device)
    if device.type == "cpu":
        return False
    if device.type != "cuda":
        raise RuntimeError(
            f"UE8M0 scale policy is undefined for device type {device.type!r}"
        )
    major, minor = torch.cuda.get_device_capability(device)
    if major in (10, 12):
        return True
    if major in (8, 9):
        return False
    raise RuntimeError(
        f"unknown CUDA architecture sm_{major}{minor}: "
        "UE8M0 scale policy must be registered explicitly for new architectures"
    )


def _require_float32(scales, name):
    if not isinstance(scales, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(scales).__name__}")
    if scales.dtype != torch.float32:
        raise TypeError(f"{name} must be float32, got {scales.dtype}")


def ceil_to_ue8m0(scales):
    """Round float32 scales up to the nearest UE8M0 power of two.

    Exact for every finite normal power of two (a bit-level ceiling, not
    ``log2``: ``nextafter`` neighbors of a power round to the correct side).
    Zeros (including -0.0) and positive subnormals clamp to 2**-126, the
    smallest normal FP32 power accepted by the FP32 packing invariant.
    Negative nonzero, NaN, infinite, or
    >2**127 values fail the async asserts. The input is not modified; the
    result is a new contiguous tensor of the same shape.
    """
    _require_float32(scales, "scales")
    torch._assert_async(torch.isfinite(scales).all(), "ue8m0 scales must be finite")
    torch._assert_async((scales >= 0).all(), "ue8m0 scales must be non-negative")
    torch._assert_async(
        (scales <= _UE8M0_MAX).all(), "ue8m0 scales must not exceed 2**127"
    )
    bits = scales.contiguous().view(torch.int32)
    bits = bits.clamp_min(_FP32_MIN_NORMAL_BITS)
    bits = (bits + _FP32_MANTISSA_MASK) & _FP32_EXPONENT_MASK
    return bits.view(torch.float32)


def validate_ue8m0_scales(scales, name):
    """Assert ``scales`` already holds strictly positive UE8M0 powers of two.

    Pure check: never coerces or rounds, returns None. Non-float32 input
    raises TypeError; non-finite, non-positive, or non-power-of-two values
    fail the async asserts.
    """
    _require_float32(scales, name)
    torch._assert_async(torch.isfinite(scales).all(), f"{name} must be finite")
    torch._assert_async((scales > 0).all(), f"{name} must be strictly positive")
    bits = scales.contiguous().view(torch.int32)
    torch._assert_async(
        ((bits & _SIGN_OR_MANTISSA_MASK) == 0).all(),
        f"{name} must contain only UE8M0 powers of two",
    )
    return None
