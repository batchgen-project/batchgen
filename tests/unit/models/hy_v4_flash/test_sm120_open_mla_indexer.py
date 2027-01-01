"""CPU specifications and CUDA parity for sparse MLA and compressed scoring."""

import ast
import inspect
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from batchgen_kernels.triton import sm120_compressed_indexer as indexer
from batchgen_kernels.triton import sm120_sparse_mla as mla
from tests.triton_cpu_stub import importorskip_real_triton


@pytest.mark.parametrize("module", [mla, indexer])
def test_standalone_and_async(module):
    source = inspect.getsource(module)
    # Allow only the dependencies used by the standalone kernels.
    private = "hp" + "c"
    assert private + "." not in source
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom):
            assert not node.level and node.module.split(".")[0] in {"torch", "triton", *sys.stdlib_module_names}
        elif isinstance(node, ast.Import):
            for name in node.names:
                assert name.name.split(".")[0] in {"torch", "triton", *sys.stdlib_module_names}
        elif isinstance(node, ast.Call):
            name = getattr(node.func, "attr", getattr(node.func, "id", None))
            assert name not in {"item", "tolist", "cpu", "nonzero", "synchronize"}


def test_fresh_import():
    program = """
import sys
sys.modules["batchgen"] = None
from tests.triton_cpu_stub import install_triton_cpu_stub
install_triton_cpu_stub()
import batchgen_kernels.triton.sm120_sparse_mla
import batchgen_kernels.triton.sm120_compressed_indexer
"""
    subprocess.run([sys.executable, "-c", program], cwd=Path(__file__).resolve().parents[4], check=True)


def ref_pack_fp8_ds_mla(new_kv_bf16):
    groups = new_kv_bf16[:, :512].float().reshape(-1, 4, 128)
    scales = groups.abs().amax(-1).clamp_min(1e-6) / 448
    codes = (groups / scales[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return torch.cat([
        codes.flatten(1).view(torch.uint8),
        scales.view(torch.uint8),
        new_kv_bf16[:, 512:].view(torch.uint8),
    ], dim=1)


def ref_unpack_fp8_ds_mla(kv_u8):
    rows = kv_u8.reshape(-1, 656)
    codes = rows[:, :512].view(torch.float8_e4m3fn).float().reshape(-1, 4, 128)
    scales = rows[:, 512:528].view(torch.float32)
    return (codes * scales[..., None]).flatten(1), rows[:, 528:].view(torch.bfloat16)


def ref_sparse_mla(q_rope, q_abs, kv_cache, physical_indices, valid_lengths, softmax_scale, kv_format):
    if kv_format == "fp8_ds_mla":
        latent, rope = ref_unpack_fp8_ds_mla(kv_cache)
    else:
        latent, rope = kv_cache.reshape(-1, 576).float().split([512, 64], dim=-1)
    keys = torch.cat([latent, rope.float()], dim=-1)
    queries = torch.cat([q_abs, q_rope], dim=-1).float()
    out = torch.zeros_like(q_abs)
    lse = torch.full((len(out), out.size(2)), -torch.inf)
    for row, indices in enumerate(physical_indices):
        valid = (indices >= 0) & (torch.arange(len(indices)) < valid_lengths[row])
        slots = indices[valid].long()
        if len(slots):
            logits = (queries[row, 0] @ keys[slots].T) * softmax_scale
            out[row, 0] = logits.softmax(-1) @ latent[slots]
            lse[row] = logits.logsumexp(-1)
    return out, lse


def _kv():
    kv = torch.randn(96, 576, generator=torch.Generator().manual_seed(71)).bfloat16()
    kv[0, :128] = 0
    kv[0, 128:512:128] = torch.tensor([7, -14, 28], dtype=torch.bfloat16)
    return kv


def test_cache_bytes():
    kv = _kv()
    packed = ref_pack_fp8_ds_mla(kv)
    assert packed.shape == (96, 656) and packed.dtype == torch.uint8
    assert packed[0, :512:128].tolist() == [0, 0x7E, 0xFE, 0x7E]
    assert packed[0, 512:528].view(torch.float32).equal(torch.tensor([1e-6, 7, 14, 28]) / 448)
    latent, rope = ref_unpack_fp8_ds_mla(packed)
    assert F.cosine_similarity(latent, kv[:, :512].float()).min() >= 0.999
    assert torch.equal(rope.view(torch.uint8), kv[:, 512:].view(torch.uint8))


def _attention(heads, topk, fmt):
    rng = torch.Generator().manual_seed(42)
    qr = torch.randn(4, 1, heads, 64, generator=rng).bfloat16()
    qa = torch.randn(4, 1, heads, 512, generator=rng).bfloat16()
    kv = _kv()
    if fmt == "fp8_ds_mla":
        kv = ref_pack_fp8_ds_mla(kv)
    slots = torch.randint(96, (4, topk), generator=rng, dtype=torch.int32)
    slots[0, 1::3] = -1
    slots[1, :-1] = -1  # Entire empty tiles preceding a single valid key.
    slots[2] = -1
    lengths = torch.tensor([min(73, topk), topk, topk, 0], dtype=torch.int32)
    return qr, qa, kv.reshape(3, 32, -1), slots, lengths


@pytest.mark.parametrize("heads,topk", [(32, 2048), (64, 512)])
def test_sparse_reference(heads, topk):
    outputs = []
    for fmt in ("bf16", "fp8_ds_mla"):
        args = _attention(heads, topk, fmt)
        out, lse = ref_sparse_mla(*args, 1 / 48, fmt)
        assert out[2:].eq(0).all() and lse[2:].isneginf().all()
        assert lse[:2].isfinite().all()
        # Removing holes and the suffix beyond valid_lengths must not change row zero.
        qr, qa, cache, slots, lengths = args
        prefix = slots[0, :lengths[0]]
        compact = prefix[prefix >= 0][None]
        expected = ref_sparse_mla(qr[:1], qa[:1], cache, compact, torch.tensor([compact.size(1)]), 1 / 48, fmt)
        torch.testing.assert_close((out[:1], lse[:1]), expected)
        outputs.append((out[:2].float(), lse[:2]))
    (a, lse_a), (b, lse_b) = outputs
    assert F.cosine_similarity(a.flatten(), b.flatten(), dim=0) >= 0.999
    torch.testing.assert_close(lse_a, lse_b, atol=0.06, rtol=0)


def ref_compressed_indexer_coarse_logits(q8, weights, cu_q, row_num_groups, block_table, pool_cache, max_pools):
    pages = pool_cache.flatten(1)
    keys = pages[:, :8192].view(torch.float8_e4m3fn).float().reshape(-1, 64, 128)
    scales = pages[:, 8192:].view(torch.float32)
    logits = torch.full((len(q8), max_pools), -torch.inf)
    for seq, table in enumerate(block_table):
        for q in range(cu_q[seq], cu_q[seq+1]):
            for page_idx, page in enumerate(table):
                start = page_idx * 64
                count = min(64, min(max_pools, int(row_num_groups[q])) - start)
                if page < 0 or count <= 0:
                    continue
                dots = q8[q].float() @ keys[page, :count].T
                logits[q, start:start+count] = (dots.relu() * weights[q, :, None]).sum(0) * scales[page, :count]
    return logits


def _index_inputs(prefill):
    rng = torch.Generator().manual_seed(10)
    rows = 19
    q8 = torch.randn(rows, 16, 128, generator=rng).to(torch.float8_e4m3fn)
    weights = torch.randn(rows, 16, generator=rng)
    keys = torch.randn(3, 64, 128, generator=rng).to(torch.float8_e4m3fn)
    scales = torch.rand(3, 64, generator=rng)
    pool = torch.cat([keys.view(torch.uint8).flatten(1), scales.view(torch.uint8)], dim=1)
    cu = torch.tensor([0, rows], dtype=torch.int32) if prefill else torch.arange(rows + 1, dtype=torch.int32)
    table = torch.tensor([[2, -1, 0]], dtype=torch.int32).repeat(len(cu) - 1, 1)
    table[1::2] = torch.tensor([0, 1, 2])
    lengths = torch.arange(rows, dtype=torch.int32) * 13
    return q8, weights, cu, lengths, table, pool.reshape(3, 64, 132)


@pytest.mark.parametrize("prefill", [True, False])
def test_index_reference(prefill):
    args = _index_inputs(prefill)
    logits = ref_compressed_indexer_coarse_logits(*args, 137)
    q8, weights, _, lengths, table, pool = args
    positions = torch.arange(137)
    pages = table[:, positions // 64].expand(len(q8), -1)
    valid = (positions < lengths[:, None]) & (pages >= 0)
    assert torch.equal(logits.isneginf(), ~valid)
    assert (logits[valid] < 0).any()
    # Independent scalar head contributions across both page boundaries.
    for row in (17, 18):
        for g in (0, 63, 64, 127, 128, 136):
            if valid[row, g]:
                page = pool[pages[row, g]].flatten()
                k = page[:8192].view(torch.float8_e4m3fn).reshape(64, 128)[g % 64].float()
                scale = page[8192:].view(torch.float32)[g % 64]
                value = sum(w * torch.dot(q.float(), k).relu() for w, q in zip(weights[row], q8[row]))
                torch.testing.assert_close(logits[row, g], value * scale, atol=1e-4, rtol=1e-5)


@pytest.mark.parametrize("fmt", ["bf16", "fp8_ds_mla"])
def test_attention_contract(fmt):
    qr, qa, cache, slots, lengths = _attention(32, 64, fmt)
    forward = mla.sm120_sparse_mla_forward
    with pytest.raises(ValueError):
        forward(qr, qa, cache, slots, lengths, 0.5, kv_format=fmt)
    args = [qr[:0], qa[:0], cache, slots[:0], lengths[:0]]
    out, lse = forward(*args, 0.5, kv_format=fmt)
    assert out.shape == (0, 1, 32, 512) and out.dtype == torch.bfloat16
    assert lse.shape == (0, 32) and lse.dtype == torch.float32
    with pytest.raises(ValueError):
        forward(*args, 0.5, kv_format="invalid")
    for index, bad in [
        (0, qr[:0].float()), (0, qr[:0, :, :16]), (0, qr[:0, ..., :63]),
        (1, qa[:0, ..., :511]), (1, qa[:0].float()),
        (2, cache.float()), (2, cache[..., :-1].contiguous()), (2, cache.transpose(0, 1)),
        (3, slots[:0].long()), (4, lengths[:0].long()),
    ]:
        with pytest.raises(ValueError):
            forward(*args[:index], bad, *args[index+1:], 0.5, kv_format=fmt)


def test_pack_contract():
    empty = _kv()[:0]
    packed = mla.pack_fp8_ds_mla(empty)
    assert packed.dtype == torch.uint8 and packed.shape == (0, 656)
    slots = torch.empty(0, dtype=torch.int32)
    mla.append_mla_fp8_ds_mla(packed, empty, slots)
    mla.append_and_stage_mla_fp8_ds_mla(packed, empty, slots, packed.clone(), slots.long())
    for bad in (empty.float(), empty[:, :512], _kv(), _kv()[::2]):
        with pytest.raises(ValueError):
            mla.pack_fp8_ds_mla(bad)
    with pytest.raises(ValueError):
        mla.append_mla_fp8_ds_mla(packed, empty, slots.float())
    with pytest.raises(ValueError):
        mla.append_and_stage_mla_fp8_ds_mla(packed, empty, slots, packed[:, :512], slots)


def test_gather_unpack_contract():
    packed = ref_pack_fp8_ds_mla(_kv()).reshape(3, 32, 1, 656)
    empty_slots = torch.empty((0, 4), dtype=torch.int64)
    out = mla.gather_unpack_fp8_ds_mla(packed, empty_slots)
    assert out.shape == (0, 4, 576) and out.dtype == torch.bfloat16
    pre = torch.empty((0, 4, 576), dtype=torch.bfloat16)
    assert mla.gather_unpack_fp8_ds_mla(packed, empty_slots, out=pre) is pre
    with pytest.raises(ValueError, match="CUDA"):
        mla.gather_unpack_fp8_ds_mla(packed, torch.tensor([[0, -1]], dtype=torch.int64))
    for bad_slots in (torch.tensor(0, dtype=torch.int64), torch.empty((0,), dtype=torch.float32),
                      torch.arange(4, dtype=torch.int64)[::2]):
        with pytest.raises(ValueError):
            mla.gather_unpack_fp8_ds_mla(packed, bad_slots)
    for bad_out in (torch.empty((0, 4, 576), dtype=torch.float32),
                    torch.empty((0, 4, 512), dtype=torch.bfloat16),
                    torch.empty((0, 5, 576), dtype=torch.bfloat16)):
        with pytest.raises(ValueError):
            mla.gather_unpack_fp8_ds_mla(packed, empty_slots, out=bad_out)
    with pytest.raises(ValueError):
        mla.gather_unpack_fp8_ds_mla(packed.float(), empty_slots)


def test_index_contract():
    score = indexer.sm120_compressed_indexer_coarse_logits
    args = _index_inputs(False)
    q, w, cu, groups, table, pool = args
    with pytest.raises(ValueError):
        score(*args, max_pools=64)
    out = score(*args, max_pools=0)
    assert out.shape == (len(q), 0) and out.dtype == torch.float32
    out = score(q[:0], w[:0], cu[:1], groups[:0], table[:0], pool, max_pools=17)
    assert out.shape == (0, 17) and out.dtype == torch.float32
    with pytest.raises(ValueError):
        score(q, w, cu[:3], groups, table[:2], pool, max_pools=0)
    for index, bad in [
        (0, q.float()), (0, q[:, :8].contiguous()), (1, w.half()), (2, cu.long()),
        (3, groups.long()), (4, table[:-1]), (5, pool[:, :, :128].contiguous()),
        (5, pool.transpose(1, 2).contiguous()),
    ]:
        with pytest.raises(ValueError):
            score(*args[:index], bad, *args[index+1:], max_pools=0)
    with pytest.raises(ValueError):
        score(*args, max_pools=-1)


@pytest.fixture
def cuda():
    importorskip_real_triton()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("requires CUDA with native E4M3 support")
    return torch.device("cuda")


@pytest.mark.parametrize("paged", [True, False])
def test_cuda_pack_and_stage(cuda, paged):
    kv = _kv()
    packed = ref_pack_fp8_ds_mla(kv)
    src = kv[:4].to(cuda)
    assert torch.equal(mla.pack_fp8_ds_mla(src).cpu(), packed[:4])
    cache = packed.to(cuda)
    if paged:
        cache = cache.view(3, 32, 656)
    slots = torch.tensor([65, -1, -1, 31], dtype=torch.int32, device=cuda)
    stage_slots = torch.tensor([-1, 41, -1, 18], dtype=torch.int64, device=cuda)
    stage = torch.empty_like(packed[:4], device=cuda)
    expected = packed.clone()
    expected[[65, 31]] = packed[[0, 3]]
    mla.append_mla_fp8_ds_mla(cache, src, slots.long())
    assert torch.equal(cache.flatten(0, -2).cpu(), expected)
    cache.copy_(packed.view_as(cache))
    mirror = packed[[0, 41, 1, 3]]
    mirror[2].zero_()
    for _ in range(2):
        stage.fill_(255)
        mla.append_and_stage_mla_fp8_ds_mla(cache, src, slots, stage, stage_slots)
        assert torch.equal(cache.flatten(0, -2).cpu(), expected)
        assert torch.equal(stage.cpu(), mirror)


@pytest.mark.parametrize("fmt", ["bf16", "fp8_ds_mla"])
@pytest.mark.parametrize("heads,topk", [(32, 2048), (64, 512), (16, 31)])
def test_cuda_attention(cuda, fmt, heads, topk):
    args = _attention(heads, topk, fmt)
    expected, expected_lse = ref_sparse_mla(*args, 1 / 24, fmt)
    qr, qa, cache, slots, lengths = (x.to(cuda) for x in args)
    if topk == 31:
        cache = cache.flatten(0, 1)
    out, lse = mla.sm120_sparse_mla_forward(qr, qa, cache, slots, lengths, 1 / 24, kv_format=fmt)
    assert out.dtype == torch.bfloat16 and out.shape == expected.shape
    torch.testing.assert_close(lse.cpu(), expected_lse, atol=1e-4, rtol=1e-4)
    assert out[2:].eq(0).all()
    similarity = F.cosine_similarity(out[:2].cpu().float(), expected[:2].float(), dim=-1)
    assert similarity.min() >= 0.9999


@pytest.mark.parametrize("prefill", [True, False])
def test_cuda_index(cuda, prefill):
    args = _index_inputs(prefill)
    expected = ref_compressed_indexer_coarse_logits(*args, 137)
    actual = indexer.sm120_compressed_indexer_coarse_logits(*(x.to(cuda) for x in args), max_pools=137)
    # Hopper (sm90) lowers M>=64 FP8 tl.dot to WGMMA (13-bit mantissa
    # accumulator); SM120 uses full-FP32 mma.sync accumulation.
    is_hopper_wgmma = prefill and torch.cuda.get_device_capability(cuda) == (9, 0)
    atol, rtol = (3e-2, 5e-2) if is_hopper_wgmma else (2e-4, 1e-4)
    torch.testing.assert_close(actual.cpu(), expected, atol=atol, rtol=rtol)


@pytest.mark.parametrize("heads,topk", [(32, 2048), (64, 512)])
def test_split_schedule(heads, topk):
    threshold = 220 // (heads // 16)
    assert mla._num_splits(threshold, heads, topk, 32) == 1
    assert mla._num_splits(1, heads, topk, 32) == 16
    for n in range(1, threshold):
        splits = mla._num_splits(n, heads, topk, 32)
        assert splits in (2, 4, 8, 16)
    assert mla._num_splits(1, heads, 31, 32) == 1


def test_cuda_graph_replay(cuda):
    # Replay with changed device metadata, keeping every tensor address fixed.
    qr, qa, cache, slots, lengths = (x.to(cuda) for x in _attention(32, 128, "fp8_ds_mla"))
    source = _kv()[:1].to(cuda)
    dest = torch.tensor([5], dtype=torch.int32, device=cuda)
    stage = torch.empty((1, 656), dtype=torch.uint8, device=cuda)
    frozen = torch.tensor([12], dtype=torch.int32, device=cuda)
    inputs = tuple(x.to(cuda) for x in _index_inputs(False))

    def run():
        mla.append_and_stage_mla_fp8_ds_mla(cache, source, dest, stage, frozen)
        out, lse = mla.sm120_sparse_mla_forward(qr, qa, cache, slots, lengths, 1 / 24)
        logits = indexer.sm120_compressed_indexer_coarse_logits(*inputs, max_pools=137)
        return out, lse, logits

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out, lse, logits = run()
    lengths.zero_()
    dest.fill_(-1)
    inputs[4].fill_(-1)
    stage.zero_()
    graph.replay()
    assert torch.equal(stage[0], cache[0, 12])
    assert out.eq(0).all() and lse.isneginf().all()
    assert logits.isneginf().all()


@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
def test_cuda_gather_unpack(cuda, slot_dtype):
    kv = _kv()
    packed = ref_pack_fp8_ds_mla(kv)
    ref_latent, ref_rope = ref_unpack_fp8_ds_mla(packed)
    cache = packed.reshape(3, 32, 1, 656).to(cuda)
    slots = torch.tensor([[0, 65, -1, 95, 96], [31, -5, 1, 0, 100]], dtype=slot_dtype, device=cuda)
    out = torch.full((2, 5, 576), float("nan"), dtype=torch.bfloat16, device=cuda)
    result = mla.gather_unpack_fp8_ds_mla(cache, slots, out=out)
    assert result is out
    actual = out.cpu()
    for b in range(2):
        for c in range(5):
            s = int(slots[b, c].item())
            if 0 <= s < 96:
                torch.testing.assert_close(actual[b, c, :512], ref_latent[s].bfloat16(), rtol=0, atol=0)
                assert torch.equal(actual[b, c, 512:].view(torch.uint8), ref_rope[s].view(torch.uint8))
            else:
                assert torch.equal(actual[b, c], torch.zeros(576, dtype=torch.bfloat16))
