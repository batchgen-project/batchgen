"""GPU correctness for unit-scale primary KV, fused writes and sparse decode.

Run with pytest on SM100+; FlashInfer must provide natural-log MLA LSE.
All comparisons use the same quantized inputs, not the original BF16 latent.
"""

import pytest
import torch

from batchgen.ops.attention.mla.sparse_dispatch import sparse_mla_decode
from batchgen.models.moonshotai.kimi_linear.kv_layout import (
    encode_primary_kv,
    rmsnorm_pack_fp8_kv_and_write_paged_triton,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="flat FP8 sparse MLA requires SM100+",
)

BATCHES = (1, 8, 16, 32, 64, 128, 256, 360, 512)


def _similarity(actual, expected):
    actual, expected = actual.double(), expected.double()
    denominator = (actual.square() + expected.square()).sum()
    if denominator == 0:
        assert torch.equal(actual, expected)
    else:
        assert (1 - 2 * (actual * expected).sum() / denominator).item() < 1e-3


@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("storage_dtype", [torch.uint8, torch.float8_e4m3fn])
def test_cuda_fused_primary_write(batch, storage_dtype):
    generator = torch.Generator(device="cuda").manual_seed(31)
    slab = torch.randn(batch, 640, device="cuda", generator=generator, dtype=torch.bfloat16)
    raw = slab[:, 32:608]
    raw[:, 512:] *= 1024  # Exercise saturation of the flat RoPE suffix.
    weight = torch.randn(512, device="cuda", generator=generator, dtype=torch.bfloat16)
    weight[:16] *= 1024  # Exercise flat NoPE saturation after normalization.
    width = 576 if storage_dtype == torch.float8_e4m3fn else 656
    cache = torch.zeros(batch + 1, 64, 1, width, device="cuda", dtype=storage_dtype)
    table = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32).view(batch, 1)
    slots = torch.arange(batch, device="cuda", dtype=torch.int32)
    slots[1::4] = -1  # A non-owner rank must still produce the host staging row.
    positions = torch.arange(batch, device="cuda", dtype=torch.int32) % 64
    if batch >= 8:
        positions[2] = -1
        table[3, 0] = -1
        positions[4] = 64  # Outside this sequence's page table.
    valid = torch.tensor([max(batch - 1, 1)], device="cuda", dtype=torch.int32)
    out = torch.empty(batch, 1, 1, width, device="cuda", dtype=storage_dtype)

    def write():
        return rmsnorm_pack_fp8_kv_and_write_paged_triton(
            raw, weight, 1e-6, k_cache=cache, page_table=table,
            slot_indices=slots, token_indices=positions, page_size_tokens=64,
            num_valid_tokens=valid, k_out=out,
        )

    write()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        write()
    raw.mul_(0.5)
    cache.zero_()
    graph.replay()
    torch.cuda.synchronize()

    x = raw[:, :512].float()
    normalized = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * weight.float()).bfloat16()
    reference = encode_primary_kv(torch.cat((normalized, raw[:, 512:]), -1), storage_dtype)
    if storage_dtype == torch.float8_e4m3fn:
        _similarity(out.view(batch, width).float(), reference.float())
    else:
        # Packed RoPE bytes are untouched; scaled NoPE rounding can differ at ties.
        assert torch.equal(out.view(batch, width)[:, 528:], reference[:, 528:])
        actual_values = out.view(batch, width)[:, :512].contiguous().view(torch.float8_e4m3fn).float()
        reference_values = reference[:, :512].contiguous().view(torch.float8_e4m3fn).float()
        _similarity(actual_values, reference_values)
        torch.testing.assert_close(out.view(batch, width)[:, 512:528].contiguous().view(torch.float32),
                                   reference[:, 512:528].contiguous().view(torch.float32))
    expected_cache = torch.zeros_like(cache)
    for row in range(batch):
        if (row < int(valid[0]) and int(slots[row]) >= 0 and int(table[row, 0]) >= 0
                and 0 <= int(positions[row]) < 64):
            expected_cache[row + 1, int(positions[row])].view(torch.uint8).copy_(out[row, 0].view(torch.uint8))
    assert torch.equal(cache.view(torch.uint8), expected_cache.view(torch.uint8))


def _reference(query, cache, rows, lengths, scale):
    q = query.to(torch.float8_e4m3fn).float()
    flat = cache.reshape(-1, 576).float()
    output = torch.zeros(*q.shape[:-1], 512, device=q.device, dtype=torch.float32)
    lse = torch.full(q.shape[:-1], -torch.inf, device=q.device, dtype=torch.float32)
    for row, length in enumerate(lengths.tolist()):
        if length:
            kv = flat[rows[row, :length].long()]
            score = q[row, 0] @ kv.T * scale
            output[row, 0] = score.softmax(-1) @ kv[:, :512]
            lse[row, 0] = score.logsumexp(-1)
    return output, lse


@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("heads, topk", [(12, 2048), (96, 256)])
@pytest.mark.parametrize("seed", [0, 31])
@pytest.mark.parametrize("return_lse", [False, True])
def test_cuda_flat_sparse_decode_parity_and_graph_replay(batch, heads, topk, seed, return_lse):
    torch.backends.cuda.matmul.allow_tf32 = False
    generator = torch.Generator(device="cuda").manual_seed(seed)
    query = (torch.randn(batch, 1, heads, 576, device="cuda", generator=generator) * 0.5).bfloat16()
    cache = encode_primary_kv(
        (torch.randn(64, 64, 1, 576, device="cuda", generator=generator) * 0.5).bfloat16(),
        torch.float8_e4m3fn,
    )
    offsets = torch.arange(topk, device="cuda")
    rows = ((offsets[None, :] * 17 + torch.arange(batch, device="cuda")[:, None] * 67) % 4096).int()
    lengths = torch.full((batch,), topk, device="cuda", dtype=torch.int32)
    lengths[1::4] = 1
    lengths[2::4] = topk - 1
    lengths[3::4] = 0
    rows.masked_fill_(offsets[None, :] >= lengths[:, None], -1)
    scale = 192 ** -0.5

    def decode():
        return sparse_mla_decode(query[..., 512:], query[..., :512], cache, rows, lengths,
                                 scale, return_lse=return_lse)

    decode()  # Compile and initialize the workspace outside capture.
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = decode()
    query.mul_(0.5)
    graph.replay()
    eager = decode()
    torch.cuda.synchronize()
    out, lse = captured if return_lse else (captured, None)
    eager_out, eager_lse = eager if return_lse else (eager, None)
    assert out.shape == (batch, 1, heads, 512) and out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, eager_out, atol=0, rtol=0)
    reference, reference_lse = _reference(query, cache, rows, lengths, scale)
    live = lengths > 0
    _similarity(out[live], reference[live])
    if return_lse:
        assert lse.dtype == torch.float32 and lse.shape == (batch, 1, heads)
        torch.testing.assert_close(lse, eager_lse, atol=0, rtol=0)
        torch.testing.assert_close(lse[live], reference_lse[live], atol=2e-3, rtol=1e-4)
        assert torch.isneginf(lse[~live]).all() and (out[~live] == 0).all()

    # Reuse the captured addresses with every row empty, including B=1.
    lengths.zero_()
    rows.fill_(-1)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    if return_lse:
        assert (out == 0).all() and torch.isneginf(lse).all()
