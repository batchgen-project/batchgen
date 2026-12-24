"""SM120 E4M3 projections and the shared grouped NT kernel. Scales are K-major."""
import torch
import triton
import triton.language as tl


@triton.jit
def _quant_kernel(X, Q, S, N_GROUPS, BLOCK_G: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    g = pid * BLOCK_G + tl.arange(0, BLOCK_G)
    live = g < N_GROUPS
    c = tl.arange(0, 128)
    offs = g[:, None] * 128 + c[None, :]
    x = tl.load(X + offs, live[:, None], 0.0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-10) / 448.0
    tl.store(S + g, scale, live)
    tl.store(
        Q + offs,
        tl.clamp(x / scale[:, None], -448.0, 448.0).to(Q.dtype.element_ty),
        live[:, None],
    )


def per_token_group128_fp8_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize each contiguous group independently, preserving leading dimensions."""
    if x.dtype != torch.bfloat16 or not x.ndim or not x.size(-1) or x.size(-1) % 128:
        raise ValueError("Expected BF16 activations with positive K divisible by 128")
    x = x.contiguous()
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = x.new_empty((*x.shape[:-1], x.size(-1) // 128), dtype=torch.float32)
    n_groups = scales.numel()
    if n_groups:
        block_g = 8
        _quant_kernel[(triton.cdiv(n_groups, block_g),)](
            x, q, scales, n_groups, BLOCK_G=block_g, num_warps=4,
        )
    return q, scales


@triton.jit
def _block_nt_kernel(
    X, XS, W, WS, Y, Layout, M,
    N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
    MASKED: tl.constexpr,
    SPLIT_K: tl.constexpr = 1,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    start = pid_m * BM
    rows = start + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    live = rows < M
    if Layout is not None:
        # Each expert starts on a tile boundary. Padding is a suffix of -1s.
        expert = tl.load(Layout + start).to(tl.int64)
        if expert < 0:
            return
        if MASKED:
            live = live & (tl.load(Layout + rows) >= 0)
        W = W + expert * (N * K)
        WS = WS + expert * (tl.cdiv(N, 128) * (K // 128))

    r = rows.to(tl.int64)
    c = cols.to(tl.int64)
    k_blocks: tl.constexpr = K // 128
    # BN is 64 or 128 and aligned to 128-column weight-scale blocks, so all
    # columns in this N tile share a single scalar scale per K-block.
    ws_row = (pid_n * BN) // 128
    if SPLIT_K > 1:
        split = tl.program_id(2)
        b_start = k_blocks * split // SPLIT_K
        b_end = k_blocks * (split + 1) // SPLIT_K
    else:
        b_start = 0
        b_end = k_blocks

    acc = tl.zeros((BM, BN), tl.float32)
    k_offs = tl.arange(0, 128)
    col_mask = cols < N
    for block in range(b_start, b_end):
        k = block * 128 + k_offs
        a = tl.load(X + r[:, None] * K + k[None, :], live[:, None], 0.0)
        # Load W directly as [128, BN] so tl.dot requires no transpose.
        b = tl.load(W + c[None, :] * K + k[:, None], col_mask[None, :], 0.0)
        xs = tl.load(XS + r * k_blocks + block, live, 0.0)
        ws = tl.load(WS + ws_row * k_blocks + block)
        partial = tl.dot(a, b, out_dtype=tl.float32)
        acc += partial * (xs[:, None] * ws)

    if SPLIT_K > 1:
        split64 = split.to(tl.int64)
        tl.store(
            Y + (split64 * M + r)[:, None] * N + c[None, :],
            acc,
            live[:, None] & col_mask[None, :],
        )
    else:
        tl.store(
            Y + r[:, None] * N + c[None, :],
            acc.to(tl.bfloat16),
            live[:, None] & col_mask[None, :],
        )


def _check_weight(w, scales, k):
    if (w.dtype != torch.float8_e4m3fn or scales.dtype != torch.float32
            or w.size(-1) != k or not w.size(-2) or k % 128 or not k
            or scales.shape != (*w.shape[:-2], (w.size(-2) + 127) // 128, k // 128)
            or not w.is_contiguous() or not scales.is_contiguous() or w.device != scales.device):
        raise ValueError("Expected contiguous E4M3 [..., N, K] and FP32 128x128 block scales")


def _select_single_cfg(m: int, n: int, k: int) -> tuple[int, int, int, int, int]:
    """Return tuned SM120 (bm, bn, split_k, num_warps, num_stages) for the Triton path."""
    if m <= 16:
        bm, bn = 16, 64
        sk = 4 if k >= 8192 else 1
        return bm, bn, sk, 4, 2 if sk > 1 else 3
    if m <= 160 and k >= 16384 and n % 128 == 0:
        return 64, 128, 4, 4, 2
    if m <= 32 and k >= 8192:
        return 32, 64, 4, 4, 2
    return 64, 64, 1, 4, 3


def _block_nt(
    x, xs, w, ws, layout=None, *,
    bm=16, bn=64, masked=False, split_k=1, num_warps=4, num_stages=3,
):
    m, k = x.shape
    if w.ndim != (2 if layout is None else 3):
        raise ValueError("Expected [N, K] or grouped [E, N, K] weights")
    _check_weight(w, ws, k)
    if (x.dtype != torch.float8_e4m3fn or xs.dtype != torch.float32 or xs.shape != (m, k // 128)
            or not x.is_contiguous() or not xs.is_contiguous() or x.device != xs.device
            or x.device != w.device):
        raise ValueError("Expected contiguous E4M3 [M, K] and FP32 [M, K/128] on the weight device")
    if layout is not None and (m % bm or layout.shape != (m,) or layout.device != x.device
                               or not layout.is_contiguous() or layout.dtype != torch.int32):
        raise ValueError("Expected tile-aligned rows with a contiguous int32 expert layout")
    n = w.size(-2)
    if not m:
        return x.new_empty((m, n), dtype=torch.bfloat16)
    if split_k > 1:
        partial = x.new_empty((split_k, m, n), dtype=torch.float32)
        grid = (triton.cdiv(m, bm), triton.cdiv(n, bn), split_k)
        _block_nt_kernel[grid](
            x, xs, w, ws, partial, layout, m, n, k, bm, bn, masked,
            SPLIT_K=split_k, num_warps=num_warps, num_stages=num_stages,
        )
        return partial.sum(dim=0).to(torch.bfloat16)
    y = x.new_empty((m, n), dtype=torch.bfloat16)
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
    _block_nt_kernel[grid](
        x, xs, w, ws, y, layout, m, n, k, bm, bn, masked,
        SPLIT_K=1, num_warps=num_warps, num_stages=num_stages,
    )
    return y


def sm120_block_fp8_gemm_small_m(x_fp8, x_scale, w_fp8, w_scale_inv) -> torch.Tensor:
    m, k = x_fp8.shape
    n = w_fp8.size(0)
    bm, bn, sk, nw, ns = _select_single_cfg(m, n, k)
    return _block_nt(
        x_fp8, x_scale, w_fp8, w_scale_inv,
        bm=bm, bn=bn, split_k=sk, num_warps=nw, num_stages=ns,
    )


def sm120_block_fp8_linear(x, w_fp8, w_scale_inv, *, flashinfer_min_m=512) -> torch.Tensor:
    """Project BF16 inputs, padding only the FlashInfer row dimension."""
    k = x.size(-1)
    if w_fp8.ndim != 2 or x.device != w_fp8.device or x.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 input and a weight matrix on the same device")
    _check_weight(w_fp8, w_scale_inv, k)
    shape = (*x.shape[:-1], w_fp8.size(0))
    flat = x.reshape(-1, k)
    m = len(flat)
    if not m:
        return x.new_empty(shape)
    # FlashInfer can silently corrupt partial 128-column scale blocks on SM120.
    # Keep those projections on the masked Triton kernel without row padding.
    use_flashinfer = m >= flashinfer_min_m and w_fp8.size(0) % 128 == 0
    if use_flashinfer and m % 4:
        flat = torch.nn.functional.pad(flat, (0, 0, 0, -m % 4))
    q, scales = per_token_group128_fp8_quant(flat)
    if use_flashinfer:
        from flashinfer.gemm import gemm_fp8_nt_groupwise

        out = gemm_fp8_nt_groupwise(q, w_fp8, scales, w_scale_inv,
                                    scale_major_mode="K", out_dtype=torch.bfloat16)
    else:
        out = sm120_block_fp8_gemm_small_m(q, scales, w_fp8, w_scale_inv)
    return out[:m].view(shape)
