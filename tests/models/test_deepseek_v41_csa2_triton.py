"""CPU source contracts and CUDA parity for standalone paged CSA2."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

MODULE_CONTRACT = {
    "purpose": "Verify paged CSA2 kernel contracts, global key selection and CUDA parity.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.models.deepseek.deepseekv41_flash.serving_csa2",
        "batchgen_kernels.triton.dsv41_csa2",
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


def test_jit_signatures_and_bodies():
    functions = {n.name: n for n in ast.parse(_MODULE.read_text()).body
                 if isinstance(n, ast.FunctionDef)}
    assert set(_NAMES) <= functions.keys()
    constants = {
        "_rows": "Q PAGES PAGE R SIZE ROWS",
        "_fp4": "",
        "_kv": "OFFSET COMPRESSED",
        "_update": "COMPRESSED",
        _NAMES[0] + "_kernel": "Q PAGES PAGE R ROWS MAX_K C BLOCK_K BLOCK_SIZE",
        _NAMES[2] + "_kernel": "Q PAGES PAGE R WROWS CROWS WIN K H BLOCK_H BLOCK_N SPLIT_N",
        "dsv41_csa2_reduce_kernel": "H SPLIT_N",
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
