"""Wave 7A fused rotary and eight-head paged attention parity."""

import pytest
import torch

MODULE_CONTRACT = {
    "purpose": "Check fused rotary and paged attention against separate operations.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.models.deepseek.deepseekv41_flash.serving_csa2",
        "batchgen_kernels.triton.dsv41_microops",
        "batchgen_kernels.triton.dsv41_csa2",
    ),
}

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("compressed", [False, True])
def test_inverse_rotary_fp8(compressed):
    pytest.importorskip("triton")
    from batchgen_kernels.triton import dsv41_microops as ops

    x = torch.randn(2, 3, 8, 512, dtype=torch.bfloat16, device="cuda")
    pos = torch.tensor([[0, 1, 127], [65535, 65536, 100000]], device="cuda")
    rotated = ops.dsv41_rotary(x, pos, compressed=compressed, inverse=True)
    actual = ops.dsv41_rotary_inv_round_fp8(x, pos, compressed=compressed)
    assert torch.equal(actual, ops.dsv41_round_fp8_groups(rotated))


def test_index_rotary_fp4():
    pytest.importorskip("triton")
    from batchgen_kernels.triton import dsv41_microops as ops

    x = torch.randn(2, 3, 32, 128, dtype=torch.bfloat16, device="cuda")
    pos = torch.tensor([[0, 1, 127], [65535, 65536, 100000]], device="cuda")
    rotated = ops.dsv41_rotary(x, pos, compressed=True)
    actual = ops.dsv41_rotary_round_fp4(x, pos)
    assert torch.equal(actual, ops.dsv41_round_fp4_uncompressed(rotated))


@pytest.mark.parametrize("b", [1, 16, 64, 128])
def test_paged_eight_head_attention(b):
    pytest.importorskip("triton")
    from batchgen.models.deepseek.deepseekv41_flash.serving_csa2 import (
        QuantizedKV,
        pack,
    )
    from batchgen_kernels.triton.dsv41_csa2 import dsv41_paged_csa2_attend

    def rand(*shape):
        return torch.randn(*shape, 512, device="cuda", dtype=torch.bfloat16)

    # Share committed pages, with private window and compressed rows at 1023.
    q = rand(b, 1, 8)
    window = QuantizedKV.window(rand(1024))
    current = QuantizedKV.window(rand(b, 1))
    pool = QuantizedKV.fp4(rand(512), compressed=True)
    delta = QuantizedKV.fp4(rand(b, 1), compressed=True)
    sink = torch.linspace(-2, 7, 8, device="cuda")
    starts = torch.full((b,), 1023, device="cuda", dtype=torch.long)
    ids = torch.arange(512, device="cuda").repeat(b, 1, 1)
    table = torch.arange(16, device="cuda").repeat(b, 1)
    actual = dsv41_paged_csa2_attend(
        q, pack(window), pack(current), pack(pool), pack(delta), ids, table,
        starts, torch.ones_like(starts), starts[:, None], sink, 2,
    )
    kv = torch.cat(
        [
            window.dequantize()[896:1023].expand(b, -1, -1),
            current.dequantize(),
            pool.dequantize()[:511].expand(b, -1, -1),
            delta.dequantize(),
        ],
        dim=1,
    ).float()
    score = q[:, 0].float() @ kv.transpose(1, 2) * 512**-0.5
    logits = torch.cat([score, sink[None, :, None].expand(b, -1, -1)], dim=-1)
    expected = logits.softmax(-1)[..., :-1] @ kv
    torch.testing.assert_close(actual[:, 0], expected.bfloat16(), atol=1e-2, rtol=1e-2)
