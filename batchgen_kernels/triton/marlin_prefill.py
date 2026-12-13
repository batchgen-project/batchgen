"""Marlin MXFP4 unpacking to BF16 and SiTU for prefill."""

import triton
import triton.language as tl


@triton.jit
def _dequant_marlin_kernel(qw_ptr, s_ptr, invp_ptr, invs_ptr, out_ptr, N, K,
                           BN: tl.constexpr, BK: tl.constexpr):
    """out[n, k] (bf16, [N, K] row-major) from marlin_qw [K//16, N*2] int32 and
    marlin_s [K//32, N] uint8 E8M0. One program: BN n-rows x BK k-cols."""
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.program_id(1) * BK + tl.arange(0, BK)
    n2 = n[:, None]
    k2 = k[None, :]
    mask = (n2 < N) & (k2 < K)
    kb = k2 >> 4
    k_in = k2 & 15
    g = n2 >> 6
    tb = (n2 & 63) >> 4
    n_in = n2 & 15
    tiled = tb * 256 + k_in * 16 + n_in                      # position inside the 16x64 tile
    m = tl.load(invp_ptr + tiled)                             # marlin nibble inside the tile
    nib = g * 1024 + m                                        # nibble index inside the K-block row
    word = tl.load(qw_ptr + kb * (N * 2) + (nib >> 3), mask=mask, other=0)
    code = (word >> ((nib & 7) * 4)) & 0xF
    sign = tl.where(((code >> 3) & 1) == 1, -1.0, 1.0)
    e = (code >> 1) & 3
    man = (code & 1).to(tl.float32)
    mag = tl.where(e == 0, man * 0.5, (1.0 + 0.5 * man) * tl.exp2((e - 1).to(tl.float32)))
    kg = k2 >> 5
    sc_col = g * 64 + tl.load(invs_ptr + (n2 & 63))
    s = tl.load(s_ptr + kg * N + sc_col, mask=mask, other=127).to(tl.int32)
    val = sign * mag * tl.exp2((s - 127).to(tl.float32))
    tl.store(out_ptr + n2 * K + k2, val.to(tl.bfloat16), mask=mask)


@triton.jit
def _situ_kernel(x_ptr, out_ptr, N, stride_x, stride_o, beta, lbeta, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    g = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(x_ptr + row * stride_x + N + offs, mask=mask, other=0.0).to(tl.float32)
    tg = 2.0 * tl.sigmoid(2.0 * g / beta) - 1.0
    tu = 2.0 * tl.sigmoid(2.0 * u / lbeta) - 1.0
    tl.store(out_ptr + row * stride_o + offs, (beta * tg * tl.sigmoid(g) * (lbeta * tu)).to(tl.bfloat16), mask=mask)
