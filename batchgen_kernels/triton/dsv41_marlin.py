"""Pack checkpoint E2M1 pairs into Marlin v1 tiles on the copy destination."""

import torch
import triton
import triton.language as tl

MODULE_CONTRACT = {
    "purpose": "Reorder V4.1 packed codes without materializing decoded weights.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (),
}


@triton.jit
def _pack(src, dst, N: tl.constexpr, K: tl.constexpr):
    # Each 16x64 tile contains 32 lanes x 4 words. The four source
    # bytes for a word hold adjacent K pairs, low nibble first.
    tile = tl.program_id(0)
    e = tl.program_id(1)
    word = tl.arange(0, 128)
    lane = word // 4
    n = tile % (N // 64) * 64 + word % 4 * 16 + lane // 4
    k = tile // (N // 64) * 8 + lane % 4
    base = e.to(tl.int64) * (N * K // 2)
    addr = src + base + n * (K // 2) + k
    packed = tl.full((128,), 0, tl.int32)
    for j in tl.static_range(4):
        byte = tl.load(addr + (j // 2) * 8 * (K // 2) + (j % 2) * 4).to(tl.int32)
        packed |= ((byte & 15) << (4 * j)) | ((byte >> 4) << (16 + 4 * j))
    tl.store(dst + base // 4 + tile * 128 + word, packed)


def pack_marlin(weight, scale):
    e, n, half_k = weight.shape
    packed = torch.empty_like(weight)
    _pack[(n * half_k // 512, e)](weight, packed.view(torch.int32), n, half_k * 2)
    # Transpose each run of 64 output channels as an 8x8 matrix.
    scales = scale.view(e, n // 64, 8, 8, -1).permute(0, 4, 1, 3, 2)
    return packed, scales.contiguous().view_as(scale)
