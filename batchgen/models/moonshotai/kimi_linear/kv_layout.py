"""Primary MLA latent storage shared by Kimi-Linear and Kimi-K3."""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)

from batchgen.config.config import HostPagedKVConfig

MLA_KV_LORA_RANK = 512
MLA_KV_ROPE_HEAD_DIM = 64
MLA_LATENT_DIM = MLA_KV_LORA_RANK + MLA_KV_ROPE_HEAD_DIM
MLA_KV_FP8_TILE_SIZE = 128
MLA_KV_FP8_NUM_SCALES = MLA_KV_LORA_RANK // MLA_KV_FP8_TILE_SIZE
MLA_KV_FP8_NOPE_BYTES = MLA_KV_LORA_RANK * torch.float8_e4m3fn.itemsize
MLA_KV_FP8_SCALE_BYTES = MLA_KV_FP8_NUM_SCALES * torch.float32.itemsize
MLA_KV_FP8_ROPE_OFFSET = MLA_KV_FP8_NOPE_BYTES + MLA_KV_FP8_SCALE_BYTES
MLA_KV_FP8_TOKEN_BYTES = (
    MLA_KV_FP8_ROPE_OFFSET + MLA_KV_ROPE_HEAD_DIM * torch.bfloat16.itemsize
)
FP8_PRIMARY_KV_DTYPE = "float8_e4m3fn"
_FP8_DECODE_HEADS = (64, 128)
_FP8_DECODE_MAX_HEADS_SM100 = 128

DEFAULT_PRIMARY_KV_DTYPE = "bfloat16"
_PRIMARY_KV_DTYPE_ALIASES = {
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "fp8_e4m3": "float8_e4m3fn",
    "float8_e4m3fn": "float8_e4m3fn",
}

_TRITON_PACK_KERNEL = None


def _get_triton_pack_kernel():
    """Lazily construct the fused Triton FP8 packed primary-KV kernel."""
    global _TRITON_PACK_KERNEL
    if _TRITON_PACK_KERNEL is not None:
        return _TRITON_PACK_KERNEL
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=("n_rows",))
    def _pack_fp8_kv_kernel(src_ptr, dst_ptr, stride_src, stride_dst, n_rows):
        pid = tl.program_id(0)
        if pid >= n_rows:
            return
        src_row = src_ptr + pid * stride_src
        dst_row = dst_ptr + pid * stride_dst
        # 4 tiles of 128 NoPE elements -> 512 B fp8_e4m3fn + 4 fp32 scales (offset 512)
        for t in tl.static_range(4):
            offs = t * 128 + tl.arange(0, 128)
            vals = tl.load(src_row + offs).to(tl.float32)
            amax = tl.max(tl.abs(vals), axis=0)
            scale = amax / 448.0
            inv = tl.where(scale == 0.0, 1.0, 1.0 / scale)
            q = tl.clamp(vals * inv, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(dst_row.to(tl.pointer_type(tl.float8e4nv)) + offs, q)
            tl.store((dst_row + 512).to(tl.pointer_type(tl.float32)) + t, scale)
        # 64 bf16 RoPE elements -> 128 B at byte offset 528
        r_offs = tl.arange(0, 64)
        rope = tl.load(src_row + 512 + r_offs).to(tl.bfloat16)
        tl.store((dst_row + 528).to(tl.pointer_type(tl.bfloat16)) + r_offs, rope)

    _TRITON_PACK_KERNEL = _pack_fp8_kv_kernel
    return _TRITON_PACK_KERNEL


_TRITON_FUSED_RMSNORM_PACK_WRITE_KERNEL = None
_TRITON_FUSE_Q_FP8_GATES_KERNEL = None
_TRITON_SIGMOID_MUL_KERNEL = None
_TRITON_CONCAT_Q_FP8_KERNEL = None


def _get_triton_rmsnorm_pack_write_kernel():
    """Fused RMSNorm + architecture-specific FP8 + staging and paged writes."""
    global _TRITON_FUSED_RMSNORM_PACK_WRITE_KERNEL
    if _TRITON_FUSED_RMSNORM_PACK_WRITE_KERNEL is not None:
        return _TRITON_FUSED_RMSNORM_PACK_WRITE_KERNEL
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=("n_rows", "max_pages_per_seq"))
    def _rmsnorm_pack_fp8_kv_write_kernel(
        raw_kv_ptr,
        ln_w_ptr,
        k_out_ptr,
        k_cache_ptr,
        page_table_ptr,
        slot_indices_ptr,
        token_indices_ptr,
        num_valid_tokens_ptr,
        stride_raw_row,
        stride_out_row,
        stride_cache_page,
        stride_cache_tok,
        stride_pt_row,
        n_rows,
        max_pages_per_seq,
        ln_eps,
        PAGE_SIZE: tl.constexpr,
        HAS_VALID_TOKENS: tl.constexpr,
        FLAT_FP8: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        if pid >= n_rows:
            return
        raw_row = raw_kv_ptr + pid * stride_raw_row
        out_row = k_out_ptr + pid * stride_out_row

        # 1. RMSNorm over 512 NoPE elements (matches KimiRMSNorm / _rmsnorm_row_kernel)
        cols512 = tl.arange(0, 512)
        x = tl.load(raw_row + cols512).to(tl.float32)
        ss = tl.sum(x * x, axis=0)
        inv = 1.0 / tl.sqrt(ss / 512.0 + ln_eps)
        w = tl.load(ln_w_ptr + cols512).to(tl.float32)
        normed_bf16 = (x * inv * w).to(tl.bfloat16)

        # Resolve paged cache write destination (if this row is live & owned)
        write_cache = pid >= 0
        if HAS_VALID_TOKENS:
            write_cache = pid < tl.load(num_valid_tokens_ptr).to(tl.int64)
        slot = tl.load(slot_indices_ptr + pid).to(tl.int64)
        tok_pos = tl.load(token_indices_ptr + pid).to(tl.int64)
        write_cache = write_cache & (slot >= 0) & (tok_pos >= 0)
        page_idx = tl.where(write_cache, tok_pos // PAGE_SIZE, 0)
        page_off = tl.where(write_cache, tok_pos - page_idx * PAGE_SIZE, 0)
        in_table = write_cache & (page_idx < max_pages_per_seq)
        safe_slot = tl.maximum(slot, 0)
        safe_page_idx = tl.minimum(page_idx, max_pages_per_seq - 1)
        phys_page = tl.load(
            page_table_ptr + safe_slot * stride_pt_row + safe_page_idx,
            mask=in_table,
            other=-1,
        ).to(tl.int64)
        do_cache = in_table & (phys_page >= 0)
        safe_phys = tl.maximum(phys_page, 0)
        cache_row = (
            k_cache_ptr + safe_phys * stride_cache_page + page_off * stride_cache_tok
        )

        if FLAT_FP8:
            # Unit-scale FP8 covers both the normalized NoPE and RoPE suffix.
            nope = tl.clamp(normed_bf16.to(tl.float32), -448.0, 448.0).to(tl.float8e4nv)
            r64 = tl.arange(0, 64)
            rope = tl.clamp(
                tl.load(raw_row + 512 + r64).to(tl.float32), -448.0, 448.0
            ).to(tl.float8e4nv)
            tl.store(out_row + cols512, nope)
            tl.store(out_row + 512 + r64, rope)
            if do_cache:
                tl.store(cache_row + cols512, nope)
                tl.store(cache_row + 512 + r64, rope)
            return

        # 2. Pack 4 x 128 FP8 tiles + 4 FP32 scales -> staging AND paged cache
        normed_4x128 = tl.reshape(normed_bf16.to(tl.float32), (4, 128))
        amax4 = tl.max(tl.abs(normed_4x128), axis=1)  # [4]
        scales4 = amax4 / 448.0
        inv4 = tl.where(scales4 == 0.0, 1.0, 1.0 / scales4)
        q4 = tl.clamp(normed_4x128 * inv4[:, None], -448.0, 448.0).to(tl.float8e4nv)
        q512 = tl.reshape(q4, (512,))

        tl.store(out_row.to(tl.pointer_type(tl.float8e4nv)) + cols512, q512)
        t4 = tl.arange(0, 4)
        tl.store((out_row + 512).to(tl.pointer_type(tl.float32)) + t4, scales4)
        r64 = tl.arange(0, 64)
        rope = tl.load(raw_row + 512 + r64).to(tl.bfloat16)
        tl.store((out_row + 528).to(tl.pointer_type(tl.bfloat16)) + r64, rope)

        if do_cache:
            tl.store(cache_row.to(tl.pointer_type(tl.float8e4nv)) + cols512, q512)
            tl.store((cache_row + 512).to(tl.pointer_type(tl.float32)) + t4, scales4)
            tl.store((cache_row + 528).to(tl.pointer_type(tl.bfloat16)) + r64, rope)

    _TRITON_FUSED_RMSNORM_PACK_WRITE_KERNEL = _rmsnorm_pack_fp8_kv_write_kernel
    return _TRITON_FUSED_RMSNORM_PACK_WRITE_KERNEL


def rmsnorm_pack_fp8_kv_and_write_paged_triton(
    raw_kv: torch.Tensor,
    ln_weight: torch.Tensor,
    ln_eps: float,
    *,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    slot_indices: torch.Tensor,
    token_indices: torch.Tensor,
    page_size_tokens: int,
    num_valid_tokens: torch.Tensor | None = None,
    k_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-launch RMSNorm + FP8 encoding + staging and paged cache writes.

    The cache dtype selects flat unit-scale FP8 or packed FP8 with tile scales.
    """
    n_rows = int(raw_kv.shape[0])
    if raw_kv.ndim != 2 or int(raw_kv.shape[1]) != MLA_LATENT_DIM:
        raise ValueError(f"raw_kv must be [B, {MLA_LATENT_DIM}], got {tuple(raw_kv.shape)}")
    if raw_kv.stride(1) != 1:
        raw_kv = raw_kv.contiguous()
    if k_cache.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise ValueError("FP8 KV write requires uint8 or float8_e4m3fn storage")
    flat = k_cache.dtype == torch.float8_e4m3fn
    width = MLA_LATENT_DIM if flat else MLA_KV_FP8_TOKEN_BYTES
    if k_cache.ndim != 4 or k_cache.shape[1:] != (page_size_tokens, 1, width):
        raise ValueError(f"k_cache must be [P, {page_size_tokens}, 1, {width}]")
    if raw_kv.dtype != torch.bfloat16 or ln_weight.shape != (MLA_KV_LORA_RANK,):
        raise ValueError("FP8 KV write requires BF16 latent rows and 512 norm weights")
    if k_out is None:
        k_out = torch.empty(
            (n_rows, 1, 1, width),
            dtype=k_cache.dtype,
            device=raw_kv.device,
        )
    if k_out.dtype != k_cache.dtype or k_out.shape != (n_rows, 1, 1, width):
        raise ValueError(f"k_out must match the cache dtype and [B, 1, 1, {width}]")
    k_out_2d = k_out.view(n_rows, width)
    if not k_out_2d.is_contiguous():
        raise ValueError("k_out must be contiguous")
    if n_rows == 0:
        return k_out
    cache_3d = k_cache.view(k_cache.shape[0], k_cache.shape[1], width)
    kernel = _get_triton_rmsnorm_pack_write_kernel()
    kernel[(n_rows,)](
        raw_kv,
        ln_weight,
        k_out_2d,
        cache_3d,
        page_table,
        slot_indices,
        token_indices,
        num_valid_tokens if num_valid_tokens is not None else slot_indices,
        raw_kv.stride(0),
        k_out_2d.stride(0),
        cache_3d.stride(0),
        cache_3d.stride(1),
        page_table.stride(0),
        n_rows,
        int(page_table.shape[1]),
        float(ln_eps),
        PAGE_SIZE=int(page_size_tokens),
        HAS_VALID_TOKENS=num_valid_tokens is not None,
        FLAT_FP8=flat,
        num_warps=4,
    )
    return k_out


def _get_triton_fuse_q_fp8_gates_kernel():
    """Fused strided BF16 q_idx -> FP8 E4M3 + strided BF16 weights_proj -> scaled FP32."""
    global _TRITON_FUSE_Q_FP8_GATES_KERNEL
    if _TRITON_FUSE_Q_FP8_GATES_KERNEL is not None:
        return _TRITON_FUSE_Q_FP8_GATES_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _fuse_q_fp8_and_head_gates_kernel(
        q_ptr,
        wp_ptr,
        q_fp8_ptr,
        gates_ptr,
        stride_q_row,
        stride_wp_row,
        stride_qfp8_row,
        stride_gates_row,
        gate_scale,
        NUM_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        d = tl.arange(0, HEAD_DIM)
        q_val = tl.load(q_ptr + b * stride_q_row + h * HEAD_DIM + d).to(tl.float32)
        q_sat = tl.clamp(q_val, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(q_fp8_ptr + b * stride_qfp8_row + h * HEAD_DIM + d, q_sat)
        if h < NUM_HEADS:
            w = tl.load(wp_ptr + b * stride_wp_row + h).to(tl.float32)
            tl.store(gates_ptr + b * stride_gates_row + h, w * gate_scale)

    _TRITON_FUSE_Q_FP8_GATES_KERNEL = _fuse_q_fp8_and_head_gates_kernel
    return _TRITON_FUSE_Q_FP8_GATES_KERNEL


def fuse_q_fp8_and_head_gates_triton(
    q_bf16_2d: torch.Tensor,
    wp_bf16_2d: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
    gate_scale: float,
    q_fp8_out: torch.Tensor,
    head_gates_out: torch.Tensor,
) -> None:
    """Quantize strided [B, H*D] BF16 index Q -> FP8 and scale [B, H] BF16 -> FP32 gates."""
    bsz = int(q_bf16_2d.shape[0])
    if bsz == 0:
        return
    q_fp8_2d = q_fp8_out.view(bsz, num_heads * head_dim)
    kernel = _get_triton_fuse_q_fp8_gates_kernel()
    kernel[(bsz, int(num_heads))](
        q_bf16_2d,
        wp_bf16_2d,
        q_fp8_2d,
        head_gates_out,
        q_bf16_2d.stride(0),
        wp_bf16_2d.stride(0),
        q_fp8_2d.stride(0),
        head_gates_out.stride(0),
        float(gate_scale),
        NUM_HEADS=int(num_heads),
        HEAD_DIM=int(head_dim),
        num_warps=4,
    )


def _get_triton_concat_q_fp8_kernel():
    """Fused ``cat([q_nope, q_pe], -1)`` + BF16 -> FP8 E4M3 cast (one row, one head per program)."""
    global _TRITON_CONCAT_Q_FP8_KERNEL
    if _TRITON_CONCAT_Q_FP8_KERNEL is not None:
        return _TRITON_CONCAT_Q_FP8_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _concat_and_cast_q_fp8_kernel(
        nope_ptr,
        pe_ptr,
        out_ptr,
        stride_nope_b,
        stride_nope_h,
        stride_pe_b,
        stride_pe_h,
        stride_out_b,
        stride_out_h,
        NOPE_DIM: tl.constexpr,
        PE_DIM: tl.constexpr,
        NOPE_BLOCK: tl.constexpr,
        PE_BLOCK: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        out_row = out_ptr + b * stride_out_b + h * stride_out_h
        d = tl.arange(0, NOPE_BLOCK)
        d_mask = d < NOPE_DIM
        nope = tl.load(
            nope_ptr + b * stride_nope_b + h * stride_nope_h + d, mask=d_mask, other=0.0,
        ).to(tl.float32)
        # Saturate like fuse_q_fp8_and_head_gates_triton: an out-of-range query
        # element clamps to +-448 instead of becoming NaN.
        tl.store(
            out_row + d, tl.clamp(nope, -448.0, 448.0).to(tl.float8e4nv), mask=d_mask,
        )
        p = tl.arange(0, PE_BLOCK)
        p_mask = p < PE_DIM
        pe = tl.load(
            pe_ptr + b * stride_pe_b + h * stride_pe_h + p, mask=p_mask, other=0.0,
        ).to(tl.float32)
        tl.store(
            out_row + NOPE_DIM + p, tl.clamp(pe, -448.0, 448.0).to(tl.float8e4nv),
            mask=p_mask,
        )

    _TRITON_CONCAT_Q_FP8_KERNEL = _concat_and_cast_q_fp8_kernel
    return _TRITON_CONCAT_Q_FP8_KERNEL


def concat_and_cast_q_fp8_triton(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Concatenate BF16 ``[B, H, nope]`` and ``[B, H, pe]`` along the hidden
    dim and cast to FP8 E4M3 in one Triton kernel (strided inputs supported).

    Returns ``[B, H, nope + pe]`` ``torch.float8_e4m3fn``; with ``out`` given
    (same shape, inner stride one) the result is written there.
    """
    if q_nope.ndim != 3 or q_pe.ndim != 3 or q_nope.shape[:2] != q_pe.shape[:2]:
        raise ValueError(
            "q concat+cast needs q_nope [B, H, nope] and q_pe [B, H, pe], got "
            f"{tuple(q_nope.shape)} and {tuple(q_pe.shape)}"
        )
    if q_nope.dtype != torch.bfloat16 or q_pe.dtype != torch.bfloat16:
        raise ValueError(
            f"q concat+cast takes BF16 inputs, got {q_nope.dtype} and {q_pe.dtype}"
        )
    if q_nope.stride(-1) != 1 or q_pe.stride(-1) != 1:
        raise ValueError("q concat+cast requires inner stride one on both inputs")
    bsz, heads, nope_dim = (int(s) for s in q_nope.shape)
    pe_dim = int(q_pe.shape[-1])
    expected = (bsz, heads, nope_dim + pe_dim)
    if out is None:
        out = torch.empty(expected, dtype=torch.float8_e4m3fn, device=q_nope.device)
    elif (
        tuple(out.shape) != expected or out.dtype != torch.float8_e4m3fn
        or out.stride(-1) != 1 or out.device != q_nope.device
    ):
        raise ValueError(
            f"q concat+cast output must be float8_e4m3fn {expected} with inner "
            f"stride one on {q_nope.device}"
        )
    if bsz == 0 or heads == 0:
        return out
    kernel = _get_triton_concat_q_fp8_kernel()
    kernel[(bsz, heads)](
        q_nope,
        q_pe,
        out,
        q_nope.stride(0),
        q_nope.stride(1),
        q_pe.stride(0),
        q_pe.stride(1),
        out.stride(0),
        out.stride(1),
        NOPE_DIM=nope_dim,
        PE_DIM=pe_dim,
        NOPE_BLOCK=1 << (nope_dim - 1).bit_length(),
        PE_BLOCK=1 << (pe_dim - 1).bit_length(),
        num_warps=4,
    )
    return out


def _get_triton_sigmoid_mul_kernel():
    """Fused out = x * sigmoid(gate), accepting strided 2-D gate rows."""
    global _TRITON_SIGMOID_MUL_KERNEL
    if _TRITON_SIGMOID_MUL_KERNEL is not None:
        return _TRITON_SIGMOID_MUL_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _fused_sigmoid_mul_kernel(
        x_ptr, g_ptr, y_ptr, d, stride_x, stride_g, stride_y, BLOCK: tl.constexpr
    ):
        row = tl.program_id(0).to(tl.int64)
        cb = tl.program_id(1)
        cols = cb * BLOCK + tl.arange(0, BLOCK)
        mask = cols < d
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + row * stride_g + cols, mask=mask, other=0.0).to(tl.float32)
        out = x * tl.sigmoid(g)
        tl.store(y_ptr + row * stride_y + cols, out.to(y_ptr.dtype.element_ty), mask=mask)

    _TRITON_SIGMOID_MUL_KERNEL = _fused_sigmoid_mul_kernel
    return _TRITON_SIGMOID_MUL_KERNEL


def fused_sigmoid_mul_triton(
    x: torch.Tensor,
    gate_raw: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``x * sigmoid(gate_raw)`` via AOT 256-bit CUDA (Triton fallback)."""
    rows, d = int(x.shape[0]), int(x.shape[1])
    if x.stride(1) != 1:
        x = x.contiguous()
    if gate_raw.stride(1) != 1:
        gate_raw = gate_raw.contiguous()
    if out is None:
        out = torch.empty((rows, d), dtype=x.dtype, device=x.device)
    if rows == 0:
        return out
    if (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and gate_raw.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and out.stride(1) == 1
    ):
        try:
            from batchgen_kernels.attention.dsa.fast_topk_cuda import (
                fused_sigmoid_mul_bf16_cuda,
                has_fused_sigmoid_mul_bf16,
            )
        except ImportError as exc:
            logger.warning("CUDA fused_sigmoid_mul_bf16 kernel unavailable: %s", exc)
            has_fused_sigmoid_mul_bf16 = None
        if has_fused_sigmoid_mul_bf16 is not None and has_fused_sigmoid_mul_bf16():
            return fused_sigmoid_mul_bf16_cuda(x, gate_raw, out)
        import logging
        logging.getLogger(__name__).warning(
            "[K3] AOT batchgen_kernels.attention._C_dsa_fast_topk::fused_sigmoid_mul_bf16 "
            "unavailable on CUDA; falling back to Triton fused_sigmoid_mul"
        )
    import triton

    block = 1024
    kernel = _get_triton_sigmoid_mul_kernel()
    kernel[(rows, triton.cdiv(d, block))](
        x, gate_raw, out, d, x.stride(0), gate_raw.stride(0), out.stride(0),
        BLOCK=block, num_warps=4,
    )
    return out


def _device_sm_major(device: torch.device | None) -> int | None:
    if device is None or device.type != "cuda":
        return None
    if not torch.cuda.is_available():
        return None
    return int(torch.cuda.get_device_capability(device)[0])


def use_flat_fp8_primary_kv(*, sm_major: int | None = None) -> bool:
    """Select unit-scale latent FP8 on SM100+; CPU defaults to packed FP8."""
    if sm_major is None:
        sm_major = _device_sm_major(torch.device("cuda"))
    return sm_major is not None and sm_major >= 10


def resolve_primary_kv_dtype(requested: str | None) -> str:
    """Resolve a storage format to the dtype spelling used by the engine."""
    if requested is None:
        return DEFAULT_PRIMARY_KV_DTYPE
    try:
        return _PRIMARY_KV_DTYPE_ALIASES[requested.strip().lower()]
    except KeyError:
        raise ValueError(
            f"kimi_linear: kv_dtype '{requested}' is not supported for "
            "primary MLA latent KV; supported storage formats: bf16, fp8_e4m3"
        ) from None


def require_primary_kv_decode(
    requested: str | None,
    padded_heads: int,
    *,
    sm_major: int | None = None,
) -> str:
    """Validate the head count presented to the selected decode kernel (K5).

    TRTLLM-Gen splits unpadded heads on SM100+; packed FlashMLA on SM90
    requires {64, 128}.
    """
    dtype = resolve_primary_kv_dtype(requested)
    if dtype == FP8_PRIMARY_KV_DTYPE:
        if sm_major is not None and sm_major >= 10:
            if not (1 <= padded_heads <= _FP8_DECODE_MAX_HEADS_SM100):
                raise ValueError(
                    f"kimi_linear: kv_dtype '{requested}' received {padded_heads} "
                    "query heads for SM100 TRTLLM-Gen sparse decode; allowed range: [1, 128]"
                )
        elif padded_heads not in _FP8_DECODE_HEADS:
            raise ValueError(
                f"kimi_linear: kv_dtype '{requested}' received {padded_heads} padded "
                "query heads for FlashMLA sparse decode; allowed set: {64, 128}"
            )
    return dtype


def fp8_decode_padded_heads(
    heads: int,
    *,
    device: torch.device | None = None,
    sm_major: int | None = None,
) -> int:
    major = sm_major if sm_major is not None else _device_sm_major(device)
    if major is not None and major >= 10:
        require_primary_kv_decode(FP8_PRIMARY_KV_DTYPE, heads, sm_major=major)
        return heads
    padded = next((size for size in _FP8_DECODE_HEADS if 0 < heads <= size), heads)
    require_primary_kv_decode(FP8_PRIMARY_KV_DTYPE, padded, sm_major=major)
    return padded


def primary_kv_token_bytes(dtype: str, *, sm_major: int | None = None) -> int:
    """Bytes per MLA token and layer (K3).

    SM100+ FP8 stores the whole latent at unit scale. Packed FP8 stores
    512 B NoPE, 16 B fp32 tile scales, and 128 B bf16 RoPE, in that order.
    BF16 stores the whole latent in bf16.
    """
    if resolve_primary_kv_dtype(dtype) == FP8_PRIMARY_KV_DTYPE:
        return MLA_LATENT_DIM if use_flat_fp8_primary_kv(sm_major=sm_major) else MLA_KV_FP8_TOKEN_BYTES
    return MLA_LATENT_DIM * torch.bfloat16.itemsize


def _pack_primary_kv_fp8_torch(latent: torch.Tensor) -> torch.Tensor:
    nope, rope = latent.split((MLA_KV_LORA_RANK, MLA_KV_ROPE_HEAD_DIM), dim=-1)
    tiles = nope.float().unflatten(-1, (MLA_KV_FP8_NUM_SCALES, MLA_KV_FP8_TILE_SIZE))
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    scales = tiles.abs().amax(dim=-1) / fp8_max
    divisors = torch.where(scales == 0, 1.0, scales)
    quantized = (tiles / divisors.unsqueeze(-1)).clamp(-fp8_max, fp8_max)
    nope_bytes = quantized.flatten(-2).to(torch.float8_e4m3fn).contiguous().view(torch.uint8)
    scale_bytes = scales.contiguous().view(torch.uint8)
    rope_bytes = rope.to(torch.bfloat16).contiguous().view(torch.uint8)
    return torch.cat((nope_bytes, scale_bytes, rope_bytes), dim=-1)


def pack_primary_kv_fp8_packed(latent: torch.Tensor) -> torch.Tensor:
    """Encode [512 e4m3 NoPE][4 fp32 tile scales][64 bf16 RoPE] as bytes.

    Scale i is amax/448 for NoPE tile i. An all-zero tile has zero scale and
    zero FP8 values. The 128-byte RoPE suffix is copied in bf16.

    On CUDA, runs as a single fused Triton kernel (1 launch per layer instead
    of ~14 eager PyTorch ops); on CPU, runs the exact Torch reference.
    """
    if latent.is_cuda:
        flat = latent.reshape(-1, MLA_LATENT_DIM)
        if flat.stride(-1) != 1:
            flat = flat.contiguous()
        n_rows = flat.shape[0]
        out = torch.empty(
            (n_rows, MLA_KV_FP8_TOKEN_BYTES), dtype=torch.uint8, device=latent.device
        )
        if n_rows > 0:
            kernel = _get_triton_pack_kernel()
            kernel[(n_rows,)](
                flat, out, flat.stride(0), out.stride(0), n_rows, num_warps=4
            )
        return out.view(*latent.shape[:-1], MLA_KV_FP8_TOKEN_BYTES)
    return _pack_primary_kv_fp8_torch(latent)


def encode_primary_kv(latent: torch.Tensor, storage_dtype: torch.dtype) -> torch.Tensor:
    """Encode a primary latent at the boundary where it enters the KV store."""
    if storage_dtype == torch.uint8:
        return pack_primary_kv_fp8_packed(latent)
    if storage_dtype == torch.float8_e4m3fn:
        if latent.shape[-1] != MLA_LATENT_DIM:
            raise ValueError(f"flat FP8 primary KV requires {MLA_LATENT_DIM} channels")
        return latent.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return latent


def primary_kv_layout(
    dtype: str, *, is_k3: bool, sm_major: int | None = None,
) -> HostPagedKVConfig:
    """Describe the primary latent pages independently of the cache budget."""
    dtype = resolve_primary_kv_dtype(dtype)
    fp8 = dtype == FP8_PRIMARY_KV_DTYPE
    flat = fp8 and use_flat_fp8_primary_kv(sm_major=sm_major)
    packed = fp8 and not flat
    layer_map = None
    num_layers = 27
    if is_k3:
        # 93 logical layers share a pool with one physical row per MLA layer.
        mla_layers = (*range(3, 92, 4), 92)
        physical = {logical: row for row, logical in enumerate(mla_layers)}
        layer_map = tuple(physical.get(layer, -1) for layer in range(93))
        num_layers = len(mla_layers)
    return HostPagedKVConfig(
        num_layers=num_layers,
        num_k_heads=1,
        k_head_dim=MLA_KV_FP8_TOKEN_BYTES if packed else MLA_LATENT_DIM,
        kv_dtype=dtype,
        storage_dtype="uint8" if packed else (FP8_PRIMARY_KV_DTYPE if flat else None),
        k_format=f"fp8-packed-{MLA_KV_FP8_TOKEN_BYTES}" if packed else None,
        prefill_pool_dtype="bfloat16" if fp8 else None,
        bytes_per_token=primary_kv_token_bytes(dtype, sm_major=sm_major),
        logical_to_physical_layer=layer_map,
    )
