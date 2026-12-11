"""Exact exponent-only scale selection for Blackwell GEMM quantizers."""
import triton
import triton.language as tl


@triton.jit
def ue8m0_scale(values, axis: tl.constexpr):
    # Triton's max/maximum use maxnum semantics by default: a NaN can be
    # discarded in favor of a finite neighbor. Map every nonfinite element
    # to infinity BEFORE reducing so the guard below cannot miss it.
    absolute = tl.abs(values.to(tl.float32))
    amax = tl.max(tl.where(absolute < float("inf"), absolute, float("inf")), axis)
    # A power-of-two floor also makes an all-zero block legal for the packer.
    scale = tl.maximum(tl.div_rn(amax.to(tl.float32), 448.0), 2.0 ** -24)
    # Enforced even without TRITON_DEBUG: non-finite input is a model error,
    # never a reason to manufacture a valid scale and zero the payload.
    scale = tl.inline_asm_elementwise(
        "{ .reg .pred valid; setp.le.f32 valid, $1, 0f7F000000; "
        "@!valid trap; mov.b32 $0, $1; }",
        constraints="=f,f", args=[scale], dtype=tl.float32,
        is_pure=False, pack=1,
    )
    bits = scale.to(tl.uint32, bitcast=True)
    return ((bits + 0x007fffff) & 0x7f800000).to(tl.float32, bitcast=True)
