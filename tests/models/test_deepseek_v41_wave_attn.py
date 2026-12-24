"""Wave 7 fused rotary and paged attention and live selection parity."""

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.unit.test_ue8m0_quantization import (
    Kernel,
    Language,
    Value,
    functions,
)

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

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("compressed", [False, True])
@_CUDA
def test_inverse_rotary_fp8(compressed):
    pytest.importorskip("triton")
    from batchgen_kernels.triton import dsv41_microops as ops

    x = torch.randn(2, 3, 8, 512, dtype=torch.bfloat16, device="cuda")
    pos = torch.tensor([[0, 1, 127], [65535, 65536, 100000]], device="cuda")
    rotated = ops.dsv41_rotary(x, pos, compressed=compressed, inverse=True)
    actual = ops.dsv41_rotary_inv_round_fp8(x, pos, compressed=compressed)
    assert torch.equal(actual, ops.dsv41_round_fp8_groups(rotated))


@_CUDA
def test_index_rotary_fp4():
    pytest.importorskip("triton")
    from batchgen_kernels.triton import dsv41_microops as ops

    x = torch.randn(2, 3, 32, 128, dtype=torch.bfloat16, device="cuda")
    pos = torch.tensor([[0, 1, 127], [65535, 65536, 100000]], device="cuda")
    rotated = ops.dsv41_rotary(x, pos, compressed=True)
    actual = ops.dsv41_rotary_round_fp4(x, pos)
    assert torch.equal(actual, ops.dsv41_round_fp4_uncompressed(rotated))


@_CUDA
@pytest.mark.parametrize("heads", [8, 64])
def test_rotary_pad_heads(heads):
    pytest.importorskip("triton")
    from batchgen_kernels.triton import dsv41_microops as ops

    x = torch.randn(2, 1, heads, 512, dtype=torch.bfloat16, device="cuda")
    pos = torch.tensor([[5], [70000]], device="cuda")
    # Poison the output so the padded heads must be written, not inherited.
    out = torch.full((2, 1, 64, 512), torch.nan, dtype=torch.bfloat16, device="cuda")
    padded = ops.dsv41_rotary(x, pos, compressed=True, pad_heads=64, out=out)
    assert padded is out
    assert torch.equal(padded[:, :, :heads], ops.dsv41_rotary(x, pos, compressed=True))
    assert not padded[:, :, heads:].any()
    with pytest.raises(ValueError):
        ops.dsv41_rotary(x, pos, compressed=True, pad_heads=heads - 1)


@pytest.mark.parametrize("b", [1, 8, 16, 32, 64, 128])
@_CUDA
@pytest.mark.parametrize("heads,ratio", [(8, 2), (16, 1)])
@pytest.mark.parametrize("block_n", [16, 32, None])
def test_paged_attention(b, heads, ratio, block_n, monkeypatch):
    pytest.importorskip("triton")
    from batchgen.models.deepseek.deepseekv41_flash.serving_csa2 import (
        QuantizedKV,
        pack,
    )
    from batchgen_kernels.triton import dsv41_csa2 as ops

    launch = ops.dsv41_paged_csa2_attend_kernel.run
    compiled = []

    def checked(*args, **kwargs):
        compiled.append(args[-2])
        binary = launch(*args, **kwargs)
        assert binary.n_spills == 0, (b, heads, args[-2], args[-1], binary.n_regs, binary.n_spills)
        return binary

    monkeypatch.setattr(ops.dsv41_paged_csa2_attend_kernel, "run", checked)

    def rand(*shape):
        return torch.randn(*shape, 512, device="cuda", dtype=torch.bfloat16)

    # Share committed pages, with private window and compressed rows at the last position.
    q = rand(b, 1, heads)
    end = 512 * ratio - 1
    window = QuantizedKV.window(rand(1024))
    current = QuantizedKV.window(rand(b, 1))
    pool = QuantizedKV.fp4(rand(512), compressed=True)
    delta = QuantizedKV.fp4(rand(b, 1), compressed=True)
    sink = torch.linspace(-2, 7, heads, device="cuda")
    starts = torch.full((b,), end, device="cuda", dtype=torch.long)
    ids = torch.arange(512, device="cuda").repeat(b, 1, 1)
    table = torch.arange(16, device="cuda").repeat(b, 1)
    actual = ops.dsv41_paged_csa2_attend(
        q, pack(window), pack(current), pack(pool), pack(delta), ids, table,
        starts, torch.ones_like(starts), starts[:, None], sink, ratio,
        block_n=block_n,
    )
    # One query and one head block per batch element.
    production_n = 32 if torch.cuda.get_device_capability(q.device)[0] == 9 and b >= 32 else 16
    assert compiled == [production_n if block_n is None else block_n]
    kv = torch.cat(
        [
            window.dequantize()[end - 127:end].expand(b, -1, -1),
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


_ROOT = Path(__file__).resolve().parents[2]
_KERNEL = _ROOT / "batchgen_kernels/triton/dsv41_csa2.py"


def test_fp4_bits_and_splits():
    tl = Language()
    tl.int32 = np.int32
    ops = functions(_KERNEL, ["_fp4", "_attention_splits"], {"tl": tl})
    codes = Value(np.arange(16, dtype=np.uint8))
    mag = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
    expected = np.concatenate([mag, -mag])
    actual = np.asarray(ops._fp4(codes))
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
    assert [ops._attention_splits(b, 512, 128) for b in (1, 8, 16, 32, 64, 128)] == [
        16, 16, 8, 4, 2, 1,
    ]
    assert ops._attention_splits(1, 0, 128) == 1
    assert ops._attention_splits(1, 64, 64) == 1
    assert ops._attention_splits(1, 65, 64) == 16


def test_wave_attention_contract():
    tree = ast.parse(_KERNEL.read_text())
    fns = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}
    kv = fns["_kv"]
    compressed = next(
        n for n in kv.body
        if isinstance(n, ast.If) and ast.unparse(n.test) == "COMPRESSED"
    )
    assert "d = OFFSET + tl.arange(0, 256)" in ast.unparse(kv)
    assert not any(isinstance(n, ast.Attribute) and n.attr in {"join", "interleave"}
                   for n in ast.walk(compressed))
    assert ast.unparse(fns["_update"]).count("tl.dot(") == 4
    attend = fns["dsv41_paged_csa2_attend_kernel"]
    assert "tl.join" not in ast.unparse(attend)
    last_loop = max(n.end_lineno for n in ast.walk(attend) if isinstance(n, ast.For))
    for stmt in attend.body:
        if isinstance(stmt, ast.If) and ast.unparse(stmt.test) == "width == 0":
            assert isinstance(stmt.body[-1], ast.Return)
            continue
        if stmt.lineno <= last_loop:
            assert not any(isinstance(n, ast.Name) and n.id in {"base", "out_offsets", "q_offsets"}
                           for n in ast.walk(stmt))
    assert "range(0, live, TILE)" in ast.unparse(fns["_live_topk"])
    serving = _ROOT / "batchgen/models/deepseek/deepseekv41_flash/serving_csa2.py"
    index = next(n for n in ast.parse(serving.read_text()).body
                 if isinstance(n, ast.FunctionDef) and n.name == "_index")
    calls = {ast.unparse(n.func) for n in ast.walk(index) if isinstance(n, ast.Call)}
    assert {"dsv41_live_topk", "rank_keys", "_candidate_blocks"} <= calls


@_CUDA
def test_cuda_fp4_bits():
    triton = pytest.importorskip("triton")
    import triton.language as tl

    from batchgen_kernels.triton.dsv41_csa2 import _fp4

    @triton.jit
    def decode(out):
        tl.store(out + tl.arange(0, 16), _fp4(tl.arange(0, 16).to(tl.uint8)))

    actual = torch.empty(16, device="cuda")
    decode[(1,)](actual)
    mag = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device="cuda")
    assert torch.equal(actual.view(torch.int32), torch.cat([mag, -mag]).view(torch.int32))


@_CUDA
@pytest.mark.parametrize("chronological", [False, True])
@pytest.mark.parametrize("ratio", [1, 2])
def test_live_topk_graph(ratio, chronological):
    pytest.importorskip("triton")
    from batchgen_kernels.triton.dsv41_csa2 import dsv41_live_topk

    lengths = [0, 13, 512, 1541, 8192, 1025, 1541]
    scores = torch.randn(len(lengths), 2, 16384, device="cuda")
    scores[3].abs_().neg_()
    scores[4, :, :3] = torch.tensor([torch.inf, -torch.inf, torch.nan], device="cuda")
    scores[5].fill_(-torch.inf)
    scores[6].round_()
    starts = torch.tensor(lengths, device="cuda") * ratio - 1
    widths = torch.ones_like(starts)
    widths[0] = 0
    positions = torch.stack([starts, starts + 32], 1)
    args = scores, starts, widths, positions, ratio
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        dsv41_live_topk(*args, chronological=chronological)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        indices = dsv41_live_topk(*args, chronological=chronological)
    graph.replay()
    for row, live in enumerate(lengths):
        for q in range(2):
            idx = indices[row, q]
            if live <= 512:
                assert torch.equal(idx[:live], torch.arange(live, device="cuda"))
                assert (idx[live:] == -1).all()
            else:
                assert idx.unique().numel() == 512 and ((idx >= 0) & (idx < live)).all()
                if chronological:
                    assert (idx[1:] > idx[:-1]).all()
                ref = scores[row, q, :live].topk(512).values
                got = scores[row, q, idx].sort(descending=True).values
                torch.testing.assert_close(got, ref, atol=0, rtol=0, equal_nan=True)
    positions.fill_(0)
    graph.replay()
    assert (indices[..., 1:] == -1).all()


@pytest.mark.parametrize("chronological", [False, True])
def test_live_topk_cpu(chronological):
    # Run the actual radix loop with the same CPU simulator as the quantizer.
    tl = Language()
    tl.int32 = np.int32
    tl.static_range = range
    tl.full = lambda shape, value, dtype: Value(np.full(shape, value, dtype=dtype))
    tl.cumsum = lambda x, axis: Value(np.cumsum(x, axis=axis, dtype=np.int32))
    tl.histogram = lambda x, n: Value(np.bincount(x, minlength=n).astype(np.int32))
    ops = functions(_KERNEL, ["_score_key", "_live_topk"], {"tl": tl})
    live = torch.tensor([0, 13, 512, 1541, 8192, 1025, 1025])
    scores = torch.randn(len(live), 1, 8192, generator=torch.Generator().manual_seed(17))
    scores[3].abs_().neg_()
    scores[4, 0, :3] = torch.tensor([torch.nan, torch.inf, -torch.inf])
    scores[5].fill_(-torch.inf)
    scores[6].round_()
    scores[1, 0, 1:10] = -torch.inf
    scores[3, 0, :1300] = -torch.inf
    ids = torch.full((len(live), 512), -2, dtype=torch.long)
    Kernel(ops._live_topk, tl)[(len(live),)](
        scores, live - 1, (live > 0).long(), live - 1, ids, 1, 1, 8192, 512, 512, chronological
    )
    for row, length in enumerate(map(int, live)):
        count = min(length, 512)
        idx = ids[row, :count]
        assert (ids[row, count:] == -1).all()
        assert idx.unique().numel() == count and ((idx >= 0) & (idx < length)).all()
        if chronological:
            assert (idx[1:] > idx[:-1]).all()
        got = scores[row, 0, idx].sort(descending=True).values
        ref = scores[row, 0, :length].topk(count).values
        torch.testing.assert_close(got, ref, atol=0, rtol=0, equal_nan=True)
    assert torch.equal(ids[5], torch.arange(512))
    if chronological:
        from types import SimpleNamespace

        from batchgen.models.deepseek.deepseekv41_flash import (
            serving_csa2 as serving,
        )

        rows = [0, 1, 2, 3, 5]
        config = SimpleNamespace(index_topk=512, candidate_block_size=8,
                                 candidate_source_layer_id=20)
        expected, _ = serving.rank_keys(
            scores[rows], live[rows, None, None], config, 24, None, premasked=True
        )
        actual = serving._filtered_selection(scores[rows], ids[rows, None])
        assert torch.equal(actual, expected)


@_CUDA
@pytest.mark.parametrize("width,ratio", [(512, 1), (509, 1), (509, 2)])
def test_indexer_tile_resources(monkeypatch, width, ratio):
    pytest.importorskip("triton")
    from batchgen_kernels.triton import dsv41_csa2 as ops

    q = torch.randn(1, 1, 32, 128, device="cuda", dtype=torch.bfloat16)
    coeff = torch.randn(1, 1, 32, device="cuda")
    pool = torch.randint(256, (512, 68), device="cuda", dtype=torch.uint8)
    pool[:, 64:] = 127
    delta = pool[-1:].view(1, 1, 68)
    table = torch.arange(8 * ratio, device="cuda")[None]
    starts = torch.tensor([width * ratio - 1], device="cuda")
    widths = torch.ones_like(starts)
    args = (q, coeff, pool, delta, table, starts, widths, starts[:, None], width, ratio, 64)
    # Put the last block and invalid IDs in a partially filled CTA.
    blocks = torch.tensor([[[5, 1, 32, 7, 0, 20, 13, 8, 63, -1, 64]]], device="cuda")
    keys = (blocks[..., None] * 8 + torch.arange(8, device="cuda")).flatten(-2)
    valid = (keys >= 0) & (keys < width)
    launch = ops.dsv41_paged_fp4_indexer_scores_kernel.run
    compiled = []

    def checked(*args, **kwargs):
        binary = launch(*args, **kwargs)
        compiled.append(args[-2])
        assert binary.n_spills == 0, (args[-2], binary.n_regs, binary.n_spills)
        return binary

    monkeypatch.setattr(ops.dsv41_paged_fp4_indexer_scores_kernel, "run", checked)
    reference = ops._scores(*args, None, 8, block_k=32)
    torch.testing.assert_close(ops._scores(*args, None, 8), reference, atol=1e-4, rtol=1e-4)
    expected = torch.full_like(reference, -torch.inf)
    expected[..., keys[valid]] = reference[..., keys[valid]]
    compact_ref = reference.gather(-1, keys.clamp(0, width - 1)).masked_fill(~valid, -torch.inf)
    for tile in ({"block_k": 32}, {}):
        routed = ops._scores(*args, blocks, 8, **tile)
        compact, ids = ops._scores(*args, blocks, 8, compact=True, **tile)
        torch.testing.assert_close(routed, expected, atol=1e-4, rtol=1e-4)
        assert torch.equal(ids, keys.masked_fill(~valid, width))
        torch.testing.assert_close(compact, compact_ref, atol=1e-4, rtol=1e-4)
    assert compiled == [32, 64, 32, 32, 64, 64]
