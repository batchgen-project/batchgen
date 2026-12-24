"""CPU source contracts and CUDA parity for standalone paged CSA2."""

import ast
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

MODULE_CONTRACT = {
    "purpose": "Verify paged CSA2 kernel contracts, global key selection and CUDA parity.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.models.deepseek.deepseekv41_flash.serving_csa2",
        "batchgen.models.deepseek.deepseekv41_flash.serving_moe",
        "batchgen.models.deepseek.deepseekv41_flash.serving_fp4_moe",
        "batchgen.models.deepseek.deepseekv41_flash.wrappers",
        "batchgen_kernels.triton.dsv41_csa2",
        "batchgen_kernels.triton.dsv41_microops",
        "batchgen.models.deepseek.deepseekv41_flash.serving_kv",
    ),
}

_MODULE = Path(__file__).resolve().parents[2] / "batchgen_kernels/triton/dsv41_csa2.py"
_NAMES = (
    "dsv41_paged_fp4_indexer_scores",
    "dsv41_paged_fp4_indexer_candidate_scores",
    "dsv41_paged_csa2_attend",
)
_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_contract_and_imports():
    tree = ast.parse(_MODULE.read_text())
    contract, = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 and ast.unparse(n.targets[0]) == "MODULE_CONTRACT"]
    assert contract["purpose"]
    assert contract == {
        "purpose": contract["purpose"],
        "state_lifetime": "stateless",
        "owned_mutable_state": (),
        "allowed_collaborators": ("batchgen_kernels.triton.dsv41_mxfp8",),
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(a.name in {"torch", "triton", "triton.language"} for a in node.names)
        if isinstance(node, ast.ImportFrom):
            assert (node.level, node.module) == (1, "dsv41_mxfp8")
        if isinstance(node, ast.Call):
            assert ast.unparse(node.func).split(".")[-1] not in {
                "item", "cpu", "tolist", "numpy", "nonzero", "synchronize",
            }
    for path in (_MODULE, Path(__file__)):
        assert ("hp" + "c") not in path.read_text().lower()


def test_sm90_mqa_probe(monkeypatch):
    from batchgen.models.deepseek.deepseekv41_flash import serving_csa2 as ref

    gemm = SimpleNamespace(fp8_mqa_logits=MagicMock())
    monkeypatch.setitem(sys.modules, "deep_gemm", gemm)
    assert ref._sm90_deepgemm_mqa_logits(torch.device("cpu")) is None
    device = torch.device("cuda")
    with patch.object(torch.cuda, "get_device_capability", return_value=(10, 0)):
        assert ref._sm90_deepgemm_mqa_logits(device) is None
    with patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)):
        assert ref._sm90_deepgemm_mqa_logits(device) is gemm.fp8_mqa_logits
        del gemm.fp8_mqa_logits
        assert ref._sm90_deepgemm_mqa_logits(device) is None


def test_packed_index_prewarm():
    from batchgen.models.deepseek.deepseekv41_flash import serving_csa2 as ref

    kernels, mqa = MagicMock(), MagicMock()
    kernels.dsv41_quantize_indexer_q_fp8.side_effect = lambda q, w: (q.to(torch.float8_e4m3fn), w.float())
    kernels.dsv41_unpack_indexer_68b_to_fp8.side_effect = lambda p, t, n, r: (
        torch.empty(n, 128, dtype=torch.float8_e4m3fn), torch.ones(n),
    )
    with patch.object(ref, "_index_tile") as tile:
        ref._prewarm_packed_index(torch.device("cpu"), SimpleNamespace(index_topk=512), mqa, kernels)
    assert {call.args[3] for call in tile.call_args_list} == {1, 2}
    assert {call.args[3] for call in kernels.dsv41_unpack_indexer_68b_to_fp8.call_args_list} == {1, 2}
    assert mqa.call_count == 2
    for call in mqa.call_args_list:
        q, (k, sf), weights, ks, ke = call.args
        assert q.shape == (32, 32, 128) and k.shape == (256, 128)
        assert sf.shape == (256,) and weights.shape == (32, 32)
        assert ks.shape == ke.shape == (32,) and ks.eq(0).all() and ke.eq(256).all()
        assert call.kwargs == {"clean_logits": False, "max_seqlen_k": 256}


def test_packed_wo_a_chunks():
    from batchgen.models.deepseek.deepseekv41_flash import serving_csa2 as ref

    rounded = torch.randn(1, 16387, 2, 8, dtype=torch.bfloat16)
    wo = torch.randn(2, 4, 8, dtype=rounded.dtype)
    expected = torch.einsum("bsgd,grd->bsgr", rounded, wo).flatten(2)
    with patch.object(torch, "bmm", wraps=torch.bmm) as bmm:
        actual = ref._packed_wo_a(rounded, wo)
    assert [call.args[0].size(1) for call in bmm.call_args_list] == [16384, 3]
    torch.testing.assert_close(actual, expected)


def _index_batch(counts, starts, table, pool, source):
    device = table.device
    config = SimpleNamespace(index_topk=512, candidate_block_size=8,
                             candidate_source_layer_id=20, candidate_topk_blocks=2048)
    positions = torch.cat([torch.arange(s, s + n, dtype=torch.int32, device=device)
                           for n, s in zip(counts, starts, strict=True)])
    rows = torch.cat([positions.new_full((n,), i) for i, n in enumerate(counts)])
    return SimpleNamespace(config=config, source=source, pages=SimpleNamespace(indexer={source: pool}),
                           counts_list=counts, starts_list=starts, table=table, positions=positions,
                           row_of_tok=rows, context=max(s + n for s, n in zip(starts, counts, strict=True)),
                           candidates=None, _packed_idx_fp8=None)


def test_packed_index_mixed_rows_and_candidates(monkeypatch):
    from batchgen.models.deepseek.deepseekv41_flash import serving_csa2 as ref

    table = torch.zeros(2, 33, dtype=torch.int32)
    batch = _index_batch([2, 256], [0, 1795], table, torch.empty(1, 64, 68), 20)
    q = torch.zeros(258, 32, 128, dtype=torch.bfloat16)
    coeff = torch.ones(258, 32)
    ops, micro = MagicMock(), MagicMock()
    micro.dsv41_unpack_indexer_68b_to_fp8.return_value = (torch.empty(2051, 128), torch.ones(2051))
    micro.dsv41_quantize_indexer_q_fp8.side_effect = lambda q, w: (q, w)

    def short(q, w, rows, positions, *args, **kwargs):
        assert len(q) == len(w) == 2
        assert rows.eq(0).all() and positions.tolist() == [0, 1]
        ids = rows.new_full((2, 512), -1)
        ids[:, 0] = 0
        if kwargs["return_candidate_blocks"]:
            return ids, rows.new_full((2, 2048), -1)
        return ids

    def score(q, kv, weights, ks, ke, *, clean_logits, max_seqlen_k):
        assert not clean_logits and max_seqlen_k == 2051 and not ks.any()
        assert len(q) == len(weights) == 256
        torch.testing.assert_close(ke, batch.positions[2:] + 1)
        # Future slots and alignment padding contain large positive garbage.
        return torch.arange(2064, dtype=torch.float32).repeat(len(q), 1)

    def live(scores, starts, widths, pos, ids, n, ratio, stride, *args, **kwargs):
        assert stride == scores.size(1) and ratio == 1
        ids.copy_(pos[:, None] - torch.arange(512))

    def select(scores, out):
        newest = batch.positions[2:] // 8
        blocks = torch.arange(257)[None, :]
        assert scores.shape == (256, 257)
        assert torch.equal(scores.isposinf(), blocks == newest[:, None])
        assert torch.equal(scores.isneginf(), blocks > newest[:, None])
        out[:, :257] = torch.where(blocks <= newest[:, None], blocks, -1)

    ops.dsv41_varlen_fp4_indexer_topk.side_effect = short
    ops.dsv41_live_topk_kernel.__getitem__.return_value.side_effect = live
    ops._select_varlen.side_effect = select
    monkeypatch.setitem(sys.modules, "batchgen_kernels.triton.dsv41_microops", micro)
    monkeypatch.setitem(sys.modules, "batchgen_kernels.triton.dsv41_csa2", ops)
    monkeypatch.setattr(ref, "_sm90_deepgemm_mqa_logits", lambda device: score)
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.cuda, "device", MagicMock())
    ref._packed_index(q, coeff, batch, 20, 1)
    assert batch.indices[:2, 0].eq(0).all()
    assert batch.indices[2].tolist() == list(range(1284, 1796))
    assert batch.candidates[2, 224:226].tolist() == [224, -1]
    assert batch.candidates[-1, 256:258].tolist() == [256, -1]
    assert set(batch._packed_idx_fp8) == {(20, 1, 1)}

    batch.candidates[2:].fill_(-1)
    batch.candidates[2:, :5] = torch.tensor([224, 3, 224, 257, 3])
    ref._packed_index(q, coeff, batch, 24, 1)
    assert batch.indices[2, :12].tolist() == [*range(24, 32), *range(1792, 1796)]
    assert batch.indices[2, 12:].eq(-1).all()
    assert batch.indices[-1, :16].tolist() == [*range(24, 32), *range(1792, 1800)]
    assert batch.indices[-1, 16:].eq(-1).all()
    micro.dsv41_unpack_indexer_68b_to_fp8.assert_called_once()
    batch.source = 28
    batch.pages.indexer[28] = batch.pages.indexer[20].clone()
    ref._packed_index(q, coeff, batch, 28, 1)
    assert set(batch._packed_idx_fp8) == {(28, 1, 1)}
    assert micro.dsv41_unpack_indexer_68b_to_fp8.call_count == 2
    assert ops.dsv41_varlen_fp4_indexer_topk.call_count == 3


def test_varlen_compact_gate():
    fn = next(n for n in ast.parse(_MODULE.read_text()).body
              if isinstance(n, ast.FunctionDef) and n.name == "_varlen_index")
    gate = next(n.value for n in fn.body if isinstance(n, ast.Assign)
                and ast.unparse(n.targets[0]) == "compact")
    expected = ast.parse("topk is not None and 0 < c <= 128 and c * 8 < width", mode="eval")
    assert ast.dump(gate) == ast.dump(expected.body)


def test_jit_signatures_and_bodies():
    functions = {n.name: n for n in ast.parse(_MODULE.read_text()).body
                 if isinstance(n, ast.FunctionDef)}
    assert set(_NAMES) <= functions.keys()
    constants = {
        "_rows": "Q PAGES PAGE R SIZE ROWS",
        "_fp4": "",
        "_load_fp4_indexer_68b": "BLOCK_K",
        "_kv": "OFFSET COMPRESSED VECTOR",
        "_update": "COMPRESSED",
        _NAMES[0] + "_kernel": "Q PAGES PAGE R ROWS MAX_K C BLOCK_K BLOCK_SIZE",
        _NAMES[2] + "_kernel": "Q PAGES PAGE R WROWS CROWS WIN K H BLOCK_H BLOCK_N SPLIT_N",
        "dsv41_csa2_reduce_kernel": "H SPLIT_N",
        "_varlen_rows": "N PAGES R SIZE COUNT",
        "dsv41_varlen_fp4_indexer_scores_kernel": "N PAGES R COUNT WIDTH C COMPACT",
        "_varlen_step": "",
        "_varlen_update": "COMPRESSED VECTOR",
        "dsv41_varlen_csa2_attend_kernel": "N PAGES R WCOUNT CCOUNT WIN K H BLOCK_H BLOCK_N VECTOR",
    }
    assert {f.name for f in functions.values() if f.decorator_list} == constants.keys()
    for name, suffix in constants.items():
        fn = functions[name]
        assert [ast.unparse(d) for d in fn.decorator_list] == ["triton.jit"]
        args = fn.args
        assert not (args.vararg or args.kwarg or args.kwonlyargs or args.defaults or args.posonlyargs)
        cut = len(args.args) - len(suffix.split())
        assert all(a.annotation is None for a in args.args[:cut])
        assert [a.arg for a in args.args[cut:]] == suffix.split()
        assert all(ast.unparse(a.annotation) == "tl.constexpr" for a in args.args[cut:])
        for node in ast.walk(fn):
            assert not isinstance(node, (ast.Try, ast.With, ast.Lambda, ast.comprehension,
                                         ast.Import, ast.ImportFrom, ast.Yield, ast.YieldFrom, ast.Await))
            if isinstance(node, ast.Slice):
                assert node.step is None
            if isinstance(node, ast.Call):
                assert not ast.unparse(node.func).startswith(("torch.", "math."))


@pytest.fixture
def kernels():
    pytest.importorskip("triton")
    from batchgen_kernels.triton import dsv41_csa2
    return dsv41_csa2


def test_exports_and_errors(kernels):
    full, candidate, attend = [getattr(kernels, name) for name in _NAMES]
    meta = (torch.zeros(1, 1, dtype=torch.int32), torch.zeros(1, dtype=torch.long),
            torch.ones(1, dtype=torch.long), torch.zeros(1, 1, dtype=torch.long))
    args = (torch.empty(1, 1, 32, 128, dtype=torch.bfloat16), torch.ones(1, 1, 32),
            None, torch.zeros(1, 1, 68, dtype=torch.uint8), *meta, 1)
    with pytest.raises(ValueError, match="CUDA"):
        full(*args, 1)
    with pytest.raises(ValueError, match="ratio"):
        full(*args, 0)
    with pytest.raises(ValueError, match="candidate_blocks"):
        candidate(*args, 1)
    with pytest.raises(ValueError, match="candidate_blocks"):
        full(*args, 1, candidate_blocks=torch.zeros(1, 1, 1))
    with pytest.raises(ValueError, match="indexer_pool"):
        full(*args[:2], torch.zeros(64, 67, dtype=torch.uint8), *args[3:], 1)
    q = torch.empty(1, 1, 64, 512, dtype=torch.bfloat16)
    win = torch.zeros(1, 1, 528, dtype=torch.uint8)
    with pytest.raises(ValueError, match="primary_window"):
        attend(q, win, win, None, None, None, *meta, torch.zeros(64), 0)
    with pytest.raises(ValueError, match="current_compressed"):
        attend(q, None, win, None, None, meta[-1][..., None], *meta, torch.zeros(64), 1)


def _rand(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


def _packed(kind, *shape):
    from batchgen.models.deepseek.deepseekv41_flash import serving_csa2 as ref

    x = _rand(*shape, 128 if kind == "index" else 512)
    kv = (ref.QuantizedKV.window(x) if kind == "window"
          else ref.QuantizedKV.fp4(x, compressed=kind == "compressed"))
    return ref.pack(kv)


@_CUDA
@pytest.mark.parametrize("ratio", [1, 2])
def test_unpack_indexer_fp8(ratio):
    from batchgen.models.deepseek.deepseekv41_flash import serving_csa2 as ref
    from batchgen_kernels.triton.dsv41_microops import (
        dsv41_unpack_indexer_68b_to_fp8,
    )

    slots = 64 // ratio
    pool = _packed("index", 3, slots)
    pool[0, 0].zero_()
    pool[2, 0].fill_(255)
    table = torch.tensor([1, 0, -1, 3, 2], device="cuda", dtype=torch.int32)
    k_len = 5 * slots - 3
    keys, scales = dsv41_unpack_indexer_68b_to_fp8(pool, table, k_len, ratio)
    assert keys.dtype == torch.float8_e4m3fn and keys.shape == (k_len, 128)
    assert scales.dtype == torch.float32 and scales.shape == (k_len,)
    assert keys.float().isfinite().all() and scales.isfinite().all()
    logical = ref.unpack(pool.flip(0)[1:].flatten(0, 1), 128, "index").float()
    sf = logical.abs().amax(1).clamp_min(1e-6) / 448
    expected = (logical / sf[:, None]).clamp(-448, 448).to(keys.dtype)
    torch.testing.assert_close(scales[:2 * slots], sf, atol=0, rtol=1e-6)
    torch.testing.assert_close(keys[:2 * slots].float(), expected.float())
    assert keys[2 * slots:4 * slots].float().eq(0).all()
    assert scales[2 * slots:4 * slots].eq(1e-6).all()


@_CUDA
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_quantize_indexer_q_fp8(dtype):
    from batchgen_kernels.triton.dsv41_microops import (
        dsv41_quantize_indexer_q_fp8,
    )

    torch.manual_seed(41)
    q, coeff = _rand(35, 32, 128), _rand(35, 32).to(dtype)
    q[0, 0].zero_()
    fp8, weights = dsv41_quantize_indexer_q_fp8(q, coeff)
    assert fp8.dtype == torch.float8_e4m3fn
    sf = q.float().abs().amax(-1).clamp_min(1e-6) / 448
    expected = (q.float() / sf[..., None]).clamp(-448, 448).to(fp8.dtype)
    torch.testing.assert_close(fp8.float(), expected.float())
    torch.testing.assert_close(weights, coeff.float() * sf, atol=0, rtol=1e-6)


@_CUDA
@pytest.mark.parametrize("ratio", [1, 2])
def test_packed_index_deepgemm_parity(kernels, ratio, monkeypatch):
    from batchgen.models.deepseek.deepseekv41_flash import serving_csa2 as ref

    mqa = ref._sm90_deepgemm_mqa_logits(torch.device("cuda"))
    if mqa is None:
        pytest.skip("requires SM90 DeepGEMM MQA")
    torch.manual_seed(41)
    context = 2048 * ratio
    table = torch.randperm(context // 64, device="cuda").int()[None]
    pool = _packed("index", table.numel(), 64 // ratio)
    batch = _index_batch([256], [context - 256], table, pool, 2)
    q, coeff = _rand(256, 32, 128), _rand(256, 32).float()
    expected = kernels.dsv41_varlen_fp4_indexer_topk(
        q, coeff, batch.row_of_tok, batch.positions, table, pool, ratio, context,
    )
    spy = MagicMock(wraps=mqa)
    monkeypatch.setattr(ref, "_sm90_deepgemm_mqa_logits", lambda device: spy)
    ref._packed_index(q, coeff, batch, 2, ratio)
    spy.assert_called_once()
    ids = batch.indices
    assert (ids >= 0).all() and (ids[:, 1:] > ids[:, :-1]).all()
    assert (ids[:, -1] < (batch.positions + 1) // ratio).all()
    # Quantization can move keys near the top-k boundary. Compare membership.
    membership = q.new_zeros((256, context // ratio), dtype=torch.bool)
    membership.scatter_(1, expected.long(), True)
    assert membership.gather(1, ids.long()).float().mean() > 0.95


def _case(b, n, ctx, ratio, *, index=True, attention=True):
    torch.manual_seed(41 + b + n + ctx + ratio)
    pages = (ctx + n + 63) // 64
    table = torch.randperm(b * pages, device="cuda").view(b, pages).int()
    starts = torch.full((b,), ctx, device="cuda", dtype=torch.long)
    widths = torch.full_like(starts, n)
    if b > 1:
        widths[-1] = 0
        table[-1] = -1
    positions = starts[:, None] + torch.arange(n, device="cuda")
    case = SimpleNamespace(table=table, starts=starts, widths=widths, positions=positions,
                           ratio=ratio, meta=(table, starts, widths, positions))
    rows = b * pages * 64
    if index:
        case.qi = _rand(b, n, 32, 128)
        case.coeff = _rand(b, n, 32) / 64
        case.ipool = _packed("index", rows // ratio)
        case.delta = _packed("index", b, n)
        case.max_k = (ctx + n) // ratio
        newest = ((positions + 1) // ratio - 1) // 8
        case.blocks = torch.stack((newest, newest * 0, newest * 0 - 1,
                                   newest + 2, newest + 1), -1)
    if attention:
        case.q = _rand(b, n, 64, 512)
        case.sink = torch.linspace(-3., 7., 64, device="cuda")
        case.window = _packed("window", rows)
        case.current = _packed("window", b, n)
        case.pool = case.extra = case.ids = None
        if ratio:
            case.pool = _packed("compressed", rows // ratio)
            case.extra = _packed("compressed", b, n)
            count = 512 if ctx >= 512 else 69
            lane = torch.arange(count, device="cuda")
            ids = (positions[..., None] + 1) // ratio - 1 - lane
            case.ids = ids.clamp_min(-1).masked_fill((lane // 32 == 1) | (lane % 13 == 5), -1)
    return case


def test_compact_global_order():
    from batchgen.models.deepseek.deepseekv41_flash import serving_csa2 as ref

    ids = torch.tensor([[[12, 3, 9, 16, 2]]])
    scores = torch.tensor([[[5., 3., 2., -torch.inf, -torch.inf]]])
    config = SimpleNamespace(index_topk=4)
    idx, _ = ref.rank_keys(scores, torch.tensor([[[13]]]), config, 4, None,
                           key_ids=ids, width=16)
    assert idx.tolist() == [[[3, 9, 12, -1]]]


@_CUDA
@pytest.mark.parametrize("ratio", [1, 2])
def test_compact_candidate_scores(kernels, ratio):
    from batchgen.models.deepseek.deepseekv41_flash import serving_csa2 as ref

    c = _case(2, 3, 16380, ratio, attention=False)
    args = (c.qi, c.coeff, c.ipool, c.delta, *c.meta, c.max_k, ratio)
    blocks = torch.arange(128, device="cuda").flip(0).expand(2, 3, -1).contiguous()
    blocks[..., :3] = c.blocks[..., 2:]
    dense = kernels.dsv41_paged_fp4_indexer_candidate_scores(*args, candidate_blocks=blocks)

    def compact():
        return kernels.dsv41_paged_fp4_indexer_candidate_scores_compact(
            *args, candidate_blocks=blocks
        )

    compact()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        scores, ids = compact()
    graph.replay()
    assert scores.shape == ids.shape == (2, 3, 1024)
    assert torch.equal(ids == c.max_k, scores == -torch.inf)
    expected = torch.nn.functional.pad(dense, (0, 1), value=-torch.inf)
    assert torch.equal(scores, expected.gather(-1, ids))
    config = SimpleNamespace(index_topk=512)
    idx, _ = ref.rank_keys(scores, (c.positions[..., None] + 1) // ratio, config, 4, blocks,
                           key_ids=ids, width=c.max_k)
    assert torch.equal(idx[0], dense[0].topk(512).indices.sort(-1).values)
    assert (idx[1] == -1).all()


def _scores(kernels, c):
    args = (c.qi, c.coeff, c.ipool, c.delta, *c.meta, c.max_k, c.ratio)
    return (kernels.dsv41_paged_fp4_indexer_scores(*args),
            kernels.dsv41_paged_fp4_indexer_scores(*args, candidate_blocks=c.blocks),
            kernels.dsv41_paged_fp4_indexer_candidate_scores(*args, candidate_blocks=c.blocks))


def _check_scores(c, actual):
    from batchgen.models.deepseek.deepseekv41_flash import serving_csa2 as ref

    k = torch.arange(c.max_k, device="cuda")
    pos = ((k + 1) * c.ratio - 1).expand(len(c.starts), -1)
    rows = ref._physical(c.table.long(), pos, 64, c.ratio)
    rel = pos - c.starts[:, None]
    batch = torch.arange(len(c.starts), device="cuda")[:, None]
    raw = torch.where((rel >= 0)[..., None],
                      c.delta[batch, rel.clamp(0, c.delta.size(1) - 1)],
                      c.ipool[rows.clamp_min(0)])
    keys = ref.unpack(raw, 128, "index")
    dots = torch.einsum("bshd,btd->bsht", c.qi.float(), keys.float())
    expected = (dots.relu() * c.coeff.float().unsqueeze(-1)).sum(2)
    live = (k < (c.positions[..., None] + 1) // c.ratio) & (c.widths[:, None, None] > 0)
    keep = (k // 8 == c.blocks[..., None]).any(-2)
    for i, scores in enumerate(actual):
        mask = live if i == 0 else live & keep
        assert scores.dtype == torch.float32 and scores.shape == expected.shape
        assert torch.isneginf(scores[~mask]).all()
        torch.testing.assert_close(scores[mask], expected[mask], atol=2e-4, rtol=2e-4)


def _attend(kernels, c):
    window = c.window
    if window is not None and c.q.size(1) > 1:
        window = window.view(-1, 64, 1, 528)
    return kernels.dsv41_paged_csa2_attend(
        c.q, window, c.current, c.pool, c.extra, c.ids, *c.meta, c.sink, c.ratio,
    )


def _check_attention(c, actual):
    from batchgen.models.deepseek.deepseekv41_flash import serving_csa2 as ref

    # Run the real gather, unpack and sparse_attention, without allocating a server.
    batch = object.__new__(ref.CSA2Batch)
    batch.config = SimpleNamespace(sliding_window=128, head_dim=512)
    batch.starts, batch.widths, batch.positions = c.starts, c.widths, c.positions
    batch.width = c.q.size(1)
    batch.table = c.table.long()
    batch.primary = None if c.window is None else [c.window]
    batch.pages = SimpleNamespace(page_size=64, compressed=[None if c.pool is None
                                                           else c.pool.view(-1, 64 // c.ratio, 288)])
    batch.compressed, batch.source, batch.indices = [c.extra], 0, c.ids
    batch.prefill = False
    with patch.object(ref, "_paged_supported", return_value=False):
        expected = ref._attend(c.q, c.current, batch, 0, c.ratio, c.sink)
    active = c.widths > 0
    assert actual.shape == c.q.shape and actual.dtype == torch.bfloat16
    assert (actual[~active] == 0).all()
    torch.testing.assert_close(actual[active], expected[active], atol=2e-2, rtol=2e-2)


@_CUDA
@pytest.mark.parametrize("b", (1, 8, 32))
@pytest.mark.parametrize("n", (1, 4))
@pytest.mark.parametrize("ctx", (37, 1024))
@pytest.mark.parametrize("ratio", (1, 2))
def test_indexer(kernels, b, n, ctx, ratio):
    c = _case(b, n, ctx, ratio, attention=False)
    _check_scores(c, _scores(kernels, c))


@_CUDA
@pytest.mark.parametrize("b", (1, 8, 32))
@pytest.mark.parametrize("n", (1, 4))
@pytest.mark.parametrize("ctx", (37, 1024))
@pytest.mark.parametrize("ratio", (0, 1, 2))
def test_attention(kernels, b, n, ctx, ratio):
    c = _case(b, n, ctx, ratio, index=False)
    _check_attention(c, _attend(kernels, c))


@_CUDA
def test_private_rows_only(kernels):
    c = _case(1, 6, 0, 2, index=False)
    c.window = c.pool = None
    _check_attention(c, _attend(kernels, c))


@_CUDA
def test_compiled_resources(kernels, monkeypatch):
    """Check actual CUDA allocations, including compiler-generated layout conversions."""
    compiled = []

    def observe(kernel):
        run = kernel.run

        def launch(*args, **kwargs):
            binary = run(*args, **kwargs)
            compiled.append(binary)
            return binary

        monkeypatch.setattr(kernel, "run", launch)

    observe(kernels.dsv41_paged_fp4_indexer_scores_kernel)
    observe(kernels.dsv41_paged_csa2_attend_kernel)
    observe(kernels.dsv41_csa2_reduce_kernel)
    c = _case(1, 1, 1024, 2)
    _scores(kernels, c)
    _attend(kernels, c)
    assert len(compiled) == 5
    for binary in compiled:
        resources = (torch.cuda.get_device_capability(), binary.name,
                     binary.metadata.shared, binary.n_regs, binary.n_spills)
        assert binary.metadata.shared <= 64 * 1024, resources
        assert binary.n_spills == 0, resources


@_CUDA
def test_missing_pages_and_empty_selection(kernels):
    c = _case(1, 1, 128, 1)
    c.table.fill_(-1)
    c.blocks = c.blocks[..., :0]
    full, routed, direct = _scores(kernels, c)
    assert torch.isneginf(full[..., :-1]).all()
    assert torch.isfinite(full[..., -1]).all()
    assert torch.isneginf(routed).all() and torch.isneginf(direct).all()
    c.ids = c.ids[..., :0]
    actual = _attend(kernels, c)
    # Only the private token has a valid address.
    c.starts.zero_()
    c.positions.zero_()
    _check_attention(c, actual)


@_CUDA
@pytest.mark.parametrize("b", (4, 8))
def test_graph_replay(kernels, b):
    c = _case(b, 4, 1024, 2)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _scores(kernels, c)
        _attend(kernels, c)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        scores = _scores(kernels, c)
        out = _attend(kernels, c)
    for step, start in enumerate((37, 1023, 64)):
        c.q.normal_()
        c.qi.normal_()
        c.delta.copy_(_packed("index", b, 4))
        c.current.copy_(_packed("window", b, 4))
        c.extra.copy_(_packed("compressed", b, 4))
        c.starts.fill_(start)
        c.widths.fill_(4)
        c.widths[-1] = 0
        c.widths[step] = 0
        c.positions.copy_(c.starts[:, None] + torch.arange(4, device="cuda"))
        newest = (c.positions + 1) // 2 - 1
        c.blocks.fill_(-1)
        c.blocks[..., 0] = newest // 8
        c.blocks[..., 2] = 0
        c.ids.fill_(-1)
        c.ids[..., 0] = newest
        c.ids[..., 65] = 0
        graph.replay()
        _check_scores(c, scores)
        _check_attention(c, out)


@_CUDA
@pytest.mark.parametrize("ratio", (1, 2))
def test_varlen_index_and_candidates(kernels, ratio):
    from batchgen.models.deepseek.deepseekv41_flash import serving_csa2 as ref

    torch.manual_seed(41)
    context = 65536
    rows = torch.tensor([1, 0, 1, 0, 1], device="cuda", dtype=torch.int32)
    positions = torch.tensor([0, 63, 64, 128, context - 1], device="cuda", dtype=torch.int32)
    table = torch.randperm(2 * context // 64, device="cuda").int().view(2, -1)
    keys = _packed("index", table.numel(), 64 // ratio)
    q, coeff = _rand(len(rows), 32, 128), _rand(len(rows), 32) / 64
    args = (q, coeff.float() if ratio == 1 else coeff, rows, positions, table, keys, ratio, context)
    scores = kernels.dsv41_varlen_fp4_indexer_scores(*args, q_tile_size=2)
    k = torch.arange(context // ratio, device="cuda")
    live = (positions[:, None] + 1) // ratio
    # Translate in logical sequence order independently of the kernel's address arithmetic.
    logical = ref.unpack(keys[table.long()].flatten(1, 2), 128, "index")
    expected = torch.einsum("thd,tkd->thk", q.float(), logical[rows.long()].float())
    expected = (expected.relu() * coeff.float()[..., None]).sum(1).masked_fill(k >= live, -torch.inf)
    torch.testing.assert_close(scores, expected, atol=2e-4, rtol=2e-4)
    ids, blocks = kernels.dsv41_varlen_fp4_indexer_topk(
        *args, q_tile_size=2, return_candidate_blocks=True,
    )
    config = SimpleNamespace(index_topk=512, candidate_block_size=8,
                             candidate_source_layer_id=2, candidate_topk_blocks=2048)
    selected, candidates = ref.rank_keys(scores, live, config, 2, None)
    torch.testing.assert_close(ids, selected.int())
    assert blocks.dtype == torch.int32 and blocks.shape == (len(rows), 2048)
    torch.testing.assert_close(blocks[-1].sort().values, candidates[-1].sort().values.int())
    assert ((blocks == (live - 1) // 8).any(-1) | (live.squeeze(-1) == 0)).all()

    subset = torch.tensor([[3, 0, 1, -1, 3]], device="cuda", dtype=torch.int32).repeat(len(rows), 1)
    masked = scores.masked_fill(~(k // 8 == subset[..., None]).any(1), -torch.inf)
    restricted = kernels.dsv41_varlen_fp4_indexer_scores(*args, candidate_blocks=subset, q_tile_size=2)
    torch.testing.assert_close(restricted, masked)
    result = kernels.dsv41_varlen_fp4_indexer_topk(*args, candidate_blocks=subset, q_tile_size=2)
    selected, _ = ref.rank_keys(masked, live, config, 3, subset, premasked=True)
    torch.testing.assert_close(result, selected.int())

    # Compare compact and dense selection on equal scores, duplicate blocks,
    # missing pages, partial tiles, and the maximum compact candidate count.
    table[:, 1] = -1
    q.zero_()
    blocks = torch.arange(127, -1, -1, device="cuda").repeat(len(rows), 1)
    blocks[:, 0] = 0
    dense = torch.nn.functional.pad(blocks, (0, 1), value=-1)
    for size in (1, 17, 512):
        def select(candidates, k=size):
            return kernels.dsv41_varlen_fp4_indexer_topk(
                *args, topk=k, candidate_blocks=candidates, q_tile_size=2,
                return_candidate_blocks=True,
            )
        torch.testing.assert_close(select(blocks), select(dense))


@pytest.mark.parametrize("ratio", (1, 2))
def test_packed_v4_dispatch(monkeypatch, ratio):
    from batchgen.models.deepseek.deepseekv41_flash import serving_csa2 as ref

    class Query(torch.Tensor):
        is_cuda = True

    table = torch.tensor([[4, 1, -1], [1, 3, 5]], dtype=torch.int32)
    pages, compact = ref._compact_pages(table, 5)
    assert pages.tolist() == [1, 3, 4]
    assert compact.tolist() == [[2, 0, -1], [0, 1, -1]]
    batch = SimpleNamespace(
        table=table, source=2, config=SimpleNamespace(head_dim=512, sliding_window=128),
        row_of_tok=torch.tensor([1, 0, 1]), positions=torch.tensor([0, 63, 65]),
        token_pages=torch.tensor([1, 4, 3]), indices=torch.zeros(3, 8, dtype=torch.int32),
        primary=[torch.zeros(5, 64, 528, dtype=torch.uint8)],
        pages=SimpleNamespace(page_size=64, compressed={2: torch.empty(5, 64 // ratio, 288)}),
    )
    q = torch.zeros(3, 64, 512, dtype=torch.bfloat16).as_subclass(Query)
    current = torch.ones(3, 528, dtype=torch.uint8)
    sink = torch.zeros(64)
    micro, fallback = MagicMock(), MagicMock()
    monkeypatch.setitem(sys.modules, "batchgen_kernels.triton", SimpleNamespace(dsv41_microops=micro))
    monkeypatch.setitem(sys.modules, "batchgen_kernels.triton.dsv41_csa2", fallback)
    micro.dsv41_varlen_v4_window_indices.return_value = torch.zeros(3, 128, dtype=torch.int32)
    micro.dsv41_varlen_v4_extra_indices.return_value = batch.indices
    flash = MagicMock(return_value=(q[None], None))
    meta = MagicMock()
    with patch.object(ref, "_sm90_flash_mla_ops", return_value=(flash, meta)) as probe:
        for _ in range(2):
            assert ref._packed_attend(q, current, batch, 0, ratio, sink).shape == q.shape
        assert meta.call_count == micro.dsv41_convert_288_to_v4.call_count == 1
        assert micro.dsv41_convert_528_to_v4.call_count == 2
        assert batch.primary[0][batch.token_pages, batch.positions % 64].eq(1).all()
        args, kw = flash.call_args
        assert args[0].shape == (1, 3, 64, 512) and args[1].shape == (3, 64, 1, 584)
        assert kw["extra_k_cache"].shape == ((3 + ratio - 1) // ratio, 64, 1, 584)
        assert kw["indices"].shape == (1, 3, 128)
        assert kw["extra_indices_in_kvcache"].shape == (1, 3, 8)
        ref._packed_attend(q, current, batch, 0, 0, sink)
        assert flash.call_args.kwargs["extra_k_cache"] is None
        assert flash.call_args.kwargs["extra_indices_in_kvcache"] is None
        probe.return_value = None
        ref._packed_attend(q, current, batch, 0, ratio, sink)
        probe.reset_mock()
        ref._packed_attend(q[:, :8], current, batch, 0, ratio, sink[:8])
        probe.assert_not_called()
        assert fallback.dsv41_varlen_csa2_attend.call_count == 2

        probe.return_value = (flash, meta)
        batch.table = torch.full_like(table, -1)
        batch._packed_v4 = None
        fallback.dsv41_varlen_csa2_attend.reset_mock()
        with patch.object(ref, "_compact_pages", wraps=ref._compact_pages) as compact_pages:
            for _ in range(2):
                ref._packed_attend(q, current, batch, 0, ratio, sink)
                assert batch._packed_v4 is False
            compact_pages.assert_called_once()
        assert fallback.dsv41_varlen_csa2_attend.call_count == 2


@pytest.mark.parametrize("ratio", (1, 2))
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
def test_packed_v4_indices(ratio, device):
    table = torch.tensor([[2, 0, -1], [0, 1, -1]], dtype=torch.int32, device=device)
    rows = table.new_tensor([1, 0, 1, 0])
    pos = table.new_tensor([0, 63, 65, 130])
    ids = table.new_tensor([[-1, 0, 63 // ratio, 64 // ratio, 128 // ratio]]).repeat(4, 1)

    def lookup(last, step):
        page = table[rows[:, None].long(), last.clamp_min(0) // 64]
        flat = (page * 64 + last % 64) // step
        return flat.masked_fill((last < 0) | (last > pos[:, None]) | (page < 0), -1)

    win = lookup(pos[:, None] + torch.arange(-3, 1, device=device), 1)
    ext = lookup((ids + 1) * ratio - 1, ratio)
    assert win.tolist() == [[-1, -1, -1, 0], [188, 189, 190, 191],
                            [62, 63, 64, 65], [63, -1, -1, -1]]
    assert ext.tolist() == [
        [-1, 0 if ratio == 1 else -1, -1, -1, -1],
        [-1, 128 // ratio, 191 // ratio, -1, -1],
        [-1, 0, 63 // ratio, 64 // ratio, -1],
        [-1, 128 // ratio, 191 // ratio, 0, -1],
    ]
    if device == "cuda":
        from batchgen_kernels.triton import dsv41_microops as ops

        assert torch.equal(ops.dsv41_varlen_v4_window_indices(rows, pos, table, 4), win)
        assert torch.equal(ops.dsv41_varlen_v4_extra_indices(rows, pos, table, ids, ratio), ext)


def test_packed_v4_layout_contract():
    source = _MODULE.with_name("dsv41_microops.py").read_text()
    fn = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)
              and n.name == "_convert_pages_v4")
    body = ast.unparse(fn)
    assert "_v4_load(Src, page * ROWS + row % ROWS, KIND)" in body
    assert "_v4_store(Dst, row," in body


@_CUDA
@pytest.mark.parametrize("kind,rows", [("window", 64), ("compressed", 32), ("compressed", 64)])
def test_packed_v4_bytes(kind, rows):
    from batchgen.models.deepseek.deepseekv41_flash import serving_kv as ref
    from batchgen_kernels.triton import dsv41_microops as ops

    src = _packed(kind, 5, rows)
    pages = torch.tensor([1, 3, 4], device="cuda", dtype=torch.int32)
    dst = src.new_zeros(((3 * rows + 63) // 64, 64, 1, 584))
    expected = torch.zeros_like(dst)
    flat = torch.arange(3 * rows, device="cuda")
    if kind == "window":
        ref.convert_window_528_pages_to_v4(src[pages], expected, flat)
        ops.dsv41_convert_528_to_v4(src, pages, dst)
    else:
        ref.convert_compressed_288_pages_to_v4(src[pages], expected, flat)
        ops.dsv41_convert_288_to_v4(src, pages, dst)
    assert torch.equal(dst, expected)
    # Trailing unwritten slots on partially filled physical pages can carry 0xff
    # (NaN payload/scale bytes); conversion must not trap and must preserve live rows.
    dirty = src.clone()
    dirty[4, rows // 2:] = 0xFF
    dst_dirty = torch.zeros_like(dst)
    if kind == "window":
        ops.dsv41_convert_528_to_v4(dirty, pages, dst_dirty)
    else:
        ops.dsv41_convert_288_to_v4(dirty, pages, dst_dirty)
    live_rows = 2 * rows + rows // 2
    full_pages, rem = divmod(live_rows, 64)
    assert torch.equal(dst_dirty[:full_pages], expected[:full_pages])
    if rem:
        got_p = dst_dirty[full_pages].reshape(-1)
        exp_p = expected[full_pages].reshape(-1)
        assert torch.equal(got_p[: rem * 576], exp_p[: rem * 576])
        assert torch.equal(got_p[64 * 576 : 64 * 576 + rem * 8], exp_p[64 * 576 : 64 * 576 + rem * 8])


@_CUDA
def test_varlen_large_token_tile_tail(kernels):
    count = 16385
    rows = torch.arange(count, device="cuda", dtype=torch.int32)
    positions = torch.full_like(rows, 1)
    positions[-1] = 3
    args = (_rand(count, 32, 128), _rand(count, 32), rows, positions,
            torch.zeros_like(rows[:, None]), _packed("index", 1, 32), 2, 64)
    out = kernels.dsv41_varlen_fp4_indexer_topk(*args, topk=4)
    expected = torch.full((count, 4), -1, device="cuda", dtype=torch.int32)
    expected[:, 0] = 0
    expected[-1, 1] = 1
    torch.testing.assert_close(out, expected)


@_CUDA
@pytest.mark.parametrize("ratio", (1, 2))
@pytest.mark.parametrize("heads,win,k", [
    (8, 1, 0), (16, 15, 1), (32, 17, 31), (64, 33, 33),
    (32, 127, 511), (64, 128, 0), (64, 128, 512),
])
def test_varlen_attention(kernels, ratio, heads, win, k):
    from batchgen.models.deepseek.deepseekv41_flash import serving_csa2 as ref

    torch.manual_seed(41)
    rows = torch.tensor([1, 0, 1, 0, 1], device="cuda", dtype=torch.int32)
    pos = torch.tensor([0, 63, 64, 128, 255], device="cuda", dtype=torch.int32)
    table = torch.randperm(8, device="cuda").int().view(2, 4)
    window = _packed("window", 8, 64)
    q = _rand(len(rows), heads, 512)
    sink = torch.linspace(-3, 7, heads, device="cuda")
    logical = ref.unpack(window[table.long()].flatten(1, 2), 512, "window")
    keys = pos[:, None] - torch.arange(win - 1, -1, -1, device="cuda")
    pool = ids = None
    if k:
        pool = _packed("compressed", 8, 64 // ratio)
        extra = ref.unpack(pool[table.long()].flatten(1, 2), 512, "compressed")
        logical = torch.cat((logical, extra), 1)
        lane = torch.arange(k, device="cuda", dtype=torch.int32).expand(len(rows), -1)
        ids = lane.masked_fill((lane >= (pos[:, None] + 1) // ratio) | (lane % 5 == 1), -1)
        keys = torch.cat((keys, torch.where(ids >= 0, ids + 256, -1)), 1)
    expected = ref.sparse_attention(
        q[:, None].cpu(), logical[rows.long()].cpu(), sink.cpu(), keys[:, None].cpu(),
    )
    actual = kernels.dsv41_varlen_csa2_attend(
        q, rows, pos, table, window, pool, ids, sink, window=win, ratio=ratio,
    )
    torch.testing.assert_close(actual.cpu(), expected[:, 0], atol=2e-2, rtol=0)
    # Reproduce the original scalar-load 16x16 launch on the same device.
    baseline = torch.empty_like(q)
    kernels.dsv41_varlen_csa2_attend_kernel[(len(rows), (heads + 15) // 16)](
        q, rows, pos, table, window, pool, ids, sink, 512 ** -0.5, baseline,
        *table.shape, ratio, window.size(0), 8 if k else 0, win, k, heads,
        16, 16, False, num_warps=8, num_stages=1,
    )
    assert (actual.float() - baseline.float()).abs().max() < 1e-3


@pytest.mark.parametrize("prepared", (False, True))
def test_streamed_moe_chunking(prepared):
    from batchgen.models.deepseek.deepseekv41_flash import serving_moe as moe

    assert moe.PREFILL_MOE_CHUNK_ROWS == 16384
    config = SimpleNamespace(num_experts_per_tok=6, routed_scaling_factor=1., swiglu_limit=10.)
    module = moe.ServingMoE(config, None)
    x = torch.arange(16386).remainder(17).bfloat16().view(2, -1, 1)
    mask = x.flatten() == 3
    sizes = []

    def route(tokens, weights, top_k, scale, image_mask):
        assert torch.equal(image_mask, tokens.flatten() == 3)
        return torch.arange(top_k).expand(len(tokens), -1), torch.ones(len(tokens), top_k)

    def reduce(tokens, ids, scales, *, return_lanes, shared):
        assert return_lanes is False
        assert ids.shape == scales.shape == (len(tokens), 6)
        sizes.append(len(tokens))
        return tokens + shared

    backend = MagicMock(experts=384, side_effect=reduce)
    weights = {"gate.weight": torch.empty(384, 1), "packed": ()}
    if prepared:
        weights["backend"] = backend
    with (
        patch.object(moe, "route", route),
        patch.object(moe, "shared_expert", lambda rows, *_: torch.ones_like(rows)),
        patch.object(moe.DeepSeekV41FP4MoEBackend, "from_packed", return_value=backend) as bind,
    ):
        actual = module(x, mask, weights=weights)
    assert bind.call_count == (0 if prepared else 1)
    assert sizes == [16384, 2]
    torch.testing.assert_close(actual, x + 1)


@pytest.mark.parametrize("major", (8, 9, 10))
def test_marlin_prefetch_order(major):
    from batchgen.models.deepseek.deepseekv41_flash import wrappers

    copies = object.__new__(wrappers._LayerCopies)
    events = []
    stream = MagicMock(device=torch.device("cuda"))
    stream.wait_event.side_effect = lambda event: events.append("wait")
    copies.stream = stream
    copies.layers = [{"experts.w": object()}]
    slot = MagicMock()
    slot.copy_.side_effect = lambda src, non_blocking: events.append(("dma", non_blocking))
    copies.buffers = [{"experts.w": slot}]
    copies.packed, copies.backends = [(slot,)], [None]
    copies.ready, copies.consumed = [MagicMock()], [MagicMock()]
    copies.ready[0].record.side_effect = lambda s: events.append(("ready", s))
    copies.next_layer = 0
    backend = MagicMock()
    backend.restore_layout.side_effect = lambda: events.append("refresh")

    def prepare(tensor, *, prepare_humming):
        assert tensor is slot and not prepare_humming
        events.append("prepare")
        return backend

    with (
        patch.object(torch.cuda, "stream") as scope,
        patch.object(torch.cuda, "current_stream"),
        patch.object(torch.cuda, "get_device_capability", return_value=(major, 0)),
        patch.object(wrappers.DeepSeekV41FP4MoEBackend, "from_packed", prepare),
    ):
        scope.return_value.__enter__.side_effect = lambda: events.append("enter")
        scope.return_value.__exit__.side_effect = lambda *_: events.append("exit")
        weights = copies.run(0, lambda weights: weights, (), {})
        copies._prefetch(0)
        scope.assert_called_with(stream)
    assert weights.get("backend") is (backend if major == 9 else None)
    expected = []
    for op in ("prepare", "refresh"):
        expected.extend(["enter", "wait", ("dma", True)])
        if major == 9:
            expected.append(op)
        expected.extend([("ready", stream), "exit"])
    assert events == expected


@_CUDA
def test_streamed_moe_shared_before_rounding():
    from batchgen.models.deepseek.deepseekv41_flash.serving_fp4_moe import (
        _reduce_prefill,
    )

    # BF16(256 + 1) would drop the unit contribution before cancellation.
    down = torch.zeros(14, 5120, device="cuda", dtype=torch.bfloat16)
    down[0].fill_(256)
    down[2].fill_(1)
    down[1].fill_(512)
    down[3].fill_(2)
    rows = torch.arange(12, device="cuda", dtype=torch.int32).view(6, 2).T.contiguous()
    shared = -down[:2]
    out = torch.empty_like(shared)
    actual = _reduce_prefill(down, rows, shared, out)
    torch.testing.assert_close(actual, down[2:4])


@_CUDA
def test_paged_indexer_73k_and_candidate_blocks_aligned():
    """Verify paged decode indexer supports >16K context and aligned candidate-block loads."""
    from batchgen_kernels.triton.dsv41_csa2 import (
        dsv41_live_topk,
        dsv41_paged_fp4_indexer_scores,
    )

    device = torch.device("cuda")
    b, n, max_k = 2, 1, 73728
    pages = max_k // 64
    num_pool_pages = 32
    q = torch.randn(b, n, 32, 128, device=device, dtype=torch.bfloat16)
    coeff = torch.ones(b, n, 32, device=device, dtype=torch.float32)
    pool = torch.randint(0, 256, (num_pool_pages * 64, 68), device=device, dtype=torch.uint8)
    pool[:, 64:] = 127
    delta = torch.zeros(b, n, 68, device=device, dtype=torch.uint8)
    delta[..., 64:] = 127
    table = torch.arange(pages, device=device, dtype=torch.int32).remainder(num_pool_pages)
    table = table.unsqueeze(0).expand(b, -1).contiguous()
    starts = torch.tensor([65536, 1024], device=device, dtype=torch.int64)
    widths = torch.tensor([1, 1], device=device, dtype=torch.int64)
    positions = starts[:, None]

    # Full 73K scoring + live topk.
    scores = dsv41_paged_fp4_indexer_scores(
        q, coeff, pool, delta, table, starts, widths, positions, max_k, ratio=1
    )
    assert scores.shape == (b, n, max_k)
    topk = dsv41_live_topk(scores, starts, widths, positions, ratio=1, k=512, chronological=True)
    assert topk.shape == (b, n, 512)
    assert int(topk[0, 0, -1]) >= 0

    # Filtered 2048 candidate blocks (exercises k = block * 8 + lane % 8 on 68B rows).
    cands = torch.arange(2048, device=device, dtype=torch.int64).view(1, 1, 2048).expand(b, n, -1).contiguous()
    filtered = dsv41_paged_fp4_indexer_scores(
        q, coeff, pool, delta, table, starts, widths, positions, max_k, ratio=1,
        candidate_blocks=cands,
    )
    assert filtered.shape == (b, n, max_k)
    torch.cuda.synchronize()
    assert torch.isfinite(filtered[0, 0, :16384]).all()
    assert (filtered[0, 0, 16384:] == -torch.inf).all()
