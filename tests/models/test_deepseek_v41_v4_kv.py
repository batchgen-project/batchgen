"""SM90 CSA2 cache layout, publication and dispatch. CUDA cases check fused kernels."""

import ast
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from batchgen.models.deepseek.deepseekv41_flash import serving_csa2 as attn
from batchgen.models.deepseek.deepseekv41_flash import serving_kv as kv

MODULE_CONTRACT = {
    "purpose": "Check SM90 V4 cache reconstruction and sparse decode against eager references.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.models.deepseek.deepseekv41_flash.serving_csa2",
        "batchgen.models.deepseek.deepseekv41_flash.serving_kv",
        "batchgen_kernels.triton.dsv41_microops",
    ),
}

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def pool(n):
    return torch.full((n, 64, 1, 584), 213, dtype=torch.uint8)


def parts(cache, row):
    page, off = divmod(row, 64)
    flat = cache[page].flatten()
    return (flat[off * 576:off * 576 + 576],
            flat[36864 + off * 8:36872 + off * 8])


def check(cache, row, x):
    for actual, expected in zip(parts(cache, row), kv.quantize_bf16_to_v4_parts(x)):
        assert torch.equal(actual, expected)


def test_v4_bytes():
    x = torch.zeros(4, 512, dtype=torch.bfloat16)
    # Exactly representable groups exercise the ceiling at and above a power of two.
    x[:, :448] = torch.tensor([0, 224, 448, 450, -896, 112, 56]).repeat_interleave(64)
    x[:, 448:] = torch.arange(256).view(4, 64)
    data, scales = kv.quantize_bf16_to_v4_parts(x)
    assert scales[0].tolist() == [105, 126, 127, 128, 128, 125, 124, 0]
    cache = pool(3)
    rows = [128, 63, 64, 17]
    kv.scatter_v4_rows(cache, torch.tensor(rows), data, scales)
    for i, row in enumerate(rows):
        d, s = parts(cache, row)
        assert torch.equal(d[448:], x[i, 448:].view(torch.uint8))
        assert torch.equal(s, scales[i])
        scale = torch.exp2(s[:7].float() - 127).repeat_interleave(64)
        decoded = d[:448].view(torch.float8_e4m3fn).float() * scale
        torch.testing.assert_close(decoded[192:256], torch.full((64,), 448.))
        y = torch.cat((decoded, d[448:].view(torch.bfloat16).float()))
        assert torch.cosine_similarity(y, x[i].float(), dim=0) > 0.9999
    assert (parts(cache, 65)[0] == 213).all()


@pytest.mark.parametrize("kind", ["window", "compressed"])
def test_convert(kind):
    x = torch.randn(2, 32, 512, dtype=torch.bfloat16)
    cache = pool(2)
    if kind == "window":
        raw = attn.pack(attn.QuantizedKV.window(x))
        convert = kv.convert_window_528_pages_to_v4
    else:
        raw = attn.pack(attn.QuantizedKV.fp4(x, compressed=True))
        convert = kv.convert_compressed_288_pages_to_v4
    convert(raw, cache, torch.arange(32, 96))
    expected = kv.quantize_bf16_to_v4_parts(attn.unpack(raw, 512, kind))
    for observed, reference in zip(zip(*(parts(cache, i) for i in range(32, 96))), expected):
        assert torch.equal(torch.stack(observed), reference.flatten(0, 1))


def fixture(ratio=2, *, sm90=False):
    c = NS(head_dim=512, index_head_dim=128, engram_max_ngram_size=3,
           kv_source_layer_ids=(0,), compress_ratios=(ratio,), num_hidden_layers=1,
           sliding_window=128, num_attention_heads=64, o_groups=8, o_lora_rank=2,
           rms_norm_eps=1e-6, index_source_layer_ids=())
    host = NS(page_size=64, count=6, scratch=6, mapped=kv.SidePages.empty(c, 64, 7, "cpu"))
    raw = torch.zeros(6, 64, 1, 528, dtype=torch.uint8)
    primary = NS(config=NS(page_size_tokens=64),
                 get_layer_kv_cache=lambda i: (raw.view(torch.float8_e4m3fn), None),
                 get_cuda_graph_page_table_storage=lambda: torch.empty(4, 6))
    local = kv.PagedKV(c, primary, host, 3, 384, torch.device("cpu"))
    if sm90:
        return c, local
    assert local.pages.v4_window is local.pages.v4_meta_cache is None
    assert local.v4_q_buf is local.pages.v4_q_buf is None
    local.pages.v4_window = local.v4_window = [pool((local.capacity + 1) * 3)]
    local.pages.v4_compressed = local.v4_compressed = {0: pool((7 + ratio - 1) // ratio)}
    local.pages.v4_meta_cache = {}
    return c, local


def test_v4_scratch_and_contract(monkeypatch):
    monkeypatch.setattr(kv, "_sm90_flash_mla_ops", lambda device: (Mock(), object))
    c, local = fixture(sm90=True)
    buf = local.v4_q_buf
    assert buf is local.pages.v4_q_buf
    assert buf.shape == (local.capacity, 1, 64, c.head_dim)
    assert buf.dtype == torch.bfloat16 and not buf.any()
    assert "PagedKV.v4_q_buf" in kv.MODULE_CONTRACT["owned_mutable_state"]
    assert {"CSA2Batch._v4_win_idx", "CSA2Batch._v4_ext_idx",
            "CSA2Batch._v4_win_write_rows", "sink._dsv41_v4_sink"} <= set(
        attn.MODULE_CONTRACT["owned_mutable_state"]
    )


@pytest.mark.parametrize("ratio", [1, 2])
def test_restore(ratio):
    c, local = fixture(ratio)
    local.table[1] = torch.tensor([4, 1, 3, 0, 2, 5])
    local.host_table[1] = torch.arange(6)
    src = local.host.mapped
    src.lengths[:5] = torch.tensor([64, 128, 192, 256, 259])
    x = torch.randn(6, 64, 512, dtype=torch.bfloat16)
    local.window[0].copy_(attn.pack(attn.QuantizedKV.window(x)).flatten(0, 1))
    raw = attn.pack(attn.QuantizedKV.fp4(x[:, ::ratio], compressed=True))
    src.compressed[0][:6].copy_(raw)
    local.restore(torch.tensor([1]), torch.tensor([259]), columns=5)
    for col, page in enumerate([4, 1, 3, 0, 2, 5]):
        row = page * 64
        if 2 <= col < 5:
            ring_row = (1 * 3 + (col % 3)) * 64
            check(local.v4_window[0], ring_row, attn.unpack(local.window[0][row], 512, "window"))
        if col < 5:
            check(local.v4_compressed[0], row // ratio, attn.unpack(raw[col, 0], 512, "compressed"))
        else:
            assert (parts(local.v4_compressed[0], row // ratio)[0] == 213).all()
    assert (parts(local.v4_window[0], 0)[0] != 213).any() or (parts(local.v4_window[0], 6 * 64)[0] == 213).all()


def test_shared_prefix_side_pages():
    _, local = fixture(sm90=True)
    host = object.__new__(kv.HostPages)
    vars(host).update(vars(local.host))
    local.host = host
    # Use the released three-ID Engram history in this fixture.
    config = NS(head_dim=512, index_head_dim=128, engram_max_ngram_size=4,
                kv_source_layer_ids=(2, 8, 14, 20),
                compress_ratios=tuple(1 if i == 20 else 2 for i in range(21)))
    assert kv.page_bytes(config, 64) == 69_280
    host.mapped = src = kv.SidePages.empty(config, 64, 7, "cpu")
    local.pages = kv.SidePages.empty(config, 64, 7, "cpu")
    table = torch.tensor([[4, 0, 5], [4, 0, 2]])

    def publish(mapping, starts, ends, tokens):
        previous, _ = host.restore_prefix_side_pages(mapping, starts)
        history = torch.cat((previous, tokens), 1)
        tails = {i: (tokens.float() + i)[:, :, None, None].expand(-1, -1, 2, 512)
                 for i in src.tails}

        def payload(pools):
            return {i: tokens.byte()[..., None].expand(-1, -1, pool.size(-1))
                    for i, pool in pools.items()}

        host.store_prefill_side_pages(mapping, starts, ends, history, tails,
                                      payload(src.compressed), payload(src.indexer))

    publish(table[:1], torch.tensor([0]), torch.tensor([128]), torch.arange(128)[None])
    assert src.lengths[[4, 0]].tolist() == [64, 128]
    assert src.history[[4, 0]].tolist() == [[61, 62, 63], [125, 126, 127]]
    fields = [src.lengths, src.history, *src.tails.values(),
              *src.compressed.values(), *src.indexer.values()]
    before = [field[[4, 0]].contiguous().view(torch.uint8) for field in fields]
    starts = torch.tensor([128, 128])
    ends = torch.tensor([129, 131])
    previous, tails = host.restore_prefix_side_pages(table, starts)
    assert previous.tolist() == [[125, 126, 127]] * 2
    assert all(not tail.any() for tail in tails.values())
    publish(table, starts, ends, torch.tensor([[17, 88, 88], [21, 22, 23]]))
    assert kv.tail_page_for_length(table, ends).tolist() == [5, 2]
    assert src.lengths[[5, 2]].tolist() == ends.tolist()
    assert src.history[[5, 2]].tolist() == [[126, 127, 17], [21, 22, 23]]
    assert (src.compressed[2][2, 0] == 22).all()
    assert (src.indexer[20][5, 0] == 17).all()
    assert not src.compressed[2][5].any()

    local.host_table[1:3, :3] = table
    local.table[1:3, :3] = torch.tensor([[1, 3, 0], [4, 2, 5]])
    local.restore(torch.tensor([1, 2]), ends, columns=3)
    dst = local.pages
    mapping = local.table[1:3]
    assert dst.lengths[mapping[:, :3]].tolist() == [[64, 128, 129], [64, 128, 131]]
    history, tails = dst.read_state(mapping, ends)
    assert torch.equal(history, src.history[[5, 2]])
    for i, tail in tails.items():
        assert (tail[0] == 17 + i).all() and (tail[1] == 23 + i).all()
        assert torch.equal(tail, src.tails[i][[5, 2]])
    assert torch.equal(dst.indexer[20][[3, 2]], src.indexer[20][[0, 0]])
    assert torch.equal(dst.compressed[2][[0, 5]], src.compressed[2][[5, 2]])

    # One sibling continues an odd tail, the other accepts no tokens.
    next_ids = torch.tensor([[18], [24]])
    counts = torch.tensor([1, 0])
    dst.commit_metadata(mapping, ends, counts, torch.cat((history, next_ids), 1),
                        {i: tail[:, None] for i, tail in tails.items()}, scratch=6)
    publish(table, ends, ends + counts, next_ids)
    assert src.history[[5, 2]].tolist() == [[127, 17, 18], [21, 22, 23]]
    assert src.lengths[[5, 2]].tolist() == [130, 131]
    assert torch.equal(dst.history[[0, 5]], src.history[[5, 2]])
    for i in tails:
        assert not src.tails[i][5].any() and (src.tails[i][2] == 23 + i).all()
        assert torch.equal(dst.tails[i][[0, 5]], src.tails[i][[5, 2]])
    with pytest.raises(RuntimeError, match="shared writable"):
        publish(table[:1].expand(2, -1), starts, ends, torch.ones(2, 3, dtype=torch.long))
    for field, snapshot in zip(fields, before, strict=True):
        assert torch.equal(field[[4, 0]].contiguous().view(torch.uint8), snapshot)


def test_empty_and_cross_page_commit():
    _, local = fixture(sm90=True)
    pages = local.pages
    table = torch.tensor([[4, 2], [-1, -1]])
    empty = torch.zeros(2, dtype=torch.long)
    assert kv.tail_page_for_length(table, empty).tolist() == [-1, -1]
    history, tails = pages.read_state(table, empty)
    assert (history == -1).all() and not tails[0].any()
    pages.commit_metadata(
        table, torch.tensor([63, 0]), torch.tensor([2, 0]),
        torch.tensor([[61, 62, 63, 64], [-1, -1, 0, 0]]),
        {0: torch.ones(2, 2, 2, 512)}, scratch=6,
    )
    assert pages.lengths[[4, 2]].tolist() == [64, 65]
    assert pages.history[[4, 2]].tolist() == [[62, 63], [63, 64]]
    assert not pages.tails[0][4].any() and pages.tails[0][2].all()
    with pytest.raises(RuntimeError, match="stale"):
        pages.read_state(table, torch.tensor([66, 0]))


def batch_for(width):
    c, local = fixture()
    starts = torch.tensor([63, 130, 0])
    table = torch.tensor([[4, 5, -1], [3, 0, 1], [-1, -1, -1]])
    return attn.CSA2Batch(c, starts, torch.tensor([width, width, 0]), width, 192,
                          table, local.pages, local.window, table, local.host, publish_host=False)


def test_verify_commit():
    b = batch_for(4)
    x = torch.randn(3, 4, 512, dtype=torch.bfloat16)
    b.window[0] = attn.pack(attn.QuantizedKV.window(x))
    b.compressed[0] = attn.pack(attn.QuantizedKV.fp4(x, compressed=True))
    b.keys[0] = attn.pack(attn.QuantizedKV.fp4(x[..., :128], compressed=False))
    b.commit(torch.tensor([2, 1, 0]))
    for i, lane, row in [(0, 0, 319), (0, 1, 320), (1, 0, 66)]:
        check(b.v4_window[0], row, attn.unpack(b.window[0][i, lane], 512, "window"))
    check(b.v4_compressed[0], 159, attn.unpack(b.compressed[0][0, 0], 512, "compressed"))
    assert (parts(b.v4_window[0], 321)[0] == 213).all()
    for row in (160, 33):
        assert (parts(b.v4_compressed[0], row)[0] == 213).all()


def test_filtered_live_selection():
    inf = -torch.inf
    scores = torch.tensor([[[inf, 2., inf, 3., inf, inf]], [[inf] * 6]])
    c = NS(index_topk=4, candidate_source_layer_id=20, candidate_block_size=8)
    expected, _ = attn.rank_keys(scores, torch.tensor([[[6]], [[3]]]), c, 24, None, premasked=True)
    selected = torch.tensor([[[0, 1, 2, 3]], [[0, 1, 2, -1]]])
    assert torch.equal(attn._filtered_selection(scores, selected), expected)
    assert expected.tolist() == [[[1, 3, -1, -1]], [[-1] * 4]]


def test_dense_filtered_dispatch(monkeypatch):
    import sys

    b = batch_for(1)
    b.config.index_n_heads = 32
    b.config.candidate_source_layer_id = 20
    b.config.candidate_block_size = 8
    b.config.index_topk = 512
    b.context = 16384
    b.source = 0
    b.keys[0] = torch.zeros(3, 1, 68, dtype=torch.uint8)
    b.candidates = torch.arange(2048).expand(3, 1, -1).contiguous()
    scores = torch.full((3, 1, 16384), -torch.inf)
    scores[:2, 0, 9] = 1.
    selected = torch.full((3, 1, 512), -1, dtype=torch.long)
    selected[0, 0, :64] = torch.arange(64)
    selected[1, 0, :131] = torch.arange(131)
    kernels = NS(dsv41_paged_fp4_indexer_scores=Mock(return_value=scores),
                 dsv41_paged_fp4_indexer_candidate_scores_compact=Mock(side_effect=AssertionError),
                 dsv41_live_topk=Mock(return_value=selected))
    monkeypatch.setitem(sys.modules, "batchgen_kernels.triton.dsv41_csa2", kernels)
    monkeypatch.setattr(attn, "linear", lambda *args: torch.zeros(3, 1, 4096))
    monkeypatch.setattr(attn, "rotary", lambda q, *args, **kw: q)
    monkeypatch.setattr(attn.QuantizedKV, "fp4", lambda q, **kw: NS(dequantize=lambda: q))
    monkeypatch.setattr(attn, "_paged_supported", lambda *args: True)
    monkeypatch.setattr(attn, "rank_keys", Mock(side_effect=AssertionError))
    x = torch.zeros(3, 1, 1)
    b._v4_ext_idx = object()
    with monkeypatch.context() as guard:
        guard.setattr(torch.Tensor, "is_cuda", property(lambda t: t is scores))
        attn._index(x, x, b, {"indexer.weights_proj.weight": torch.zeros(32, 1)}, 24, 1)
    kernels.dsv41_live_topk.assert_called_once()
    assert b._v4_ext_idx is None
    assert kernels.dsv41_live_topk.call_args.kwargs["chronological"]
    assert b.indices[:, 0, 0].tolist() == [9, 9, -1]
    assert (b.indices[..., 1:] == -1).all()


@pytest.mark.parametrize("inference", [False, True])
def test_v4_decode_reuse(monkeypatch, inference):
    b = batch_for(1)
    b.source = 0
    b.indices = torch.tensor([[[0, 31, -1]], [[1, 32, 64]], [[0, -1, -1]]])
    flash = Mock(side_effect=lambda q, *args, **kw: (q, None))
    b.pages.v4_ops = flash, object
    padded = torch.zeros(3, 1, 64, 512, dtype=torch.bfloat16)
    query = padded[:, :, :8]
    with torch.inference_mode(inference):
        sink = torch.arange(8, dtype=torch.bfloat16)
    pad = Mock(wraps=attn.F.pad)
    monkeypatch.setattr(attn.F, "pad", pad)

    def attend(ratio=2):
        attn._attend(query, None, b, 0, ratio, sink, q_padded=padded)
        assert flash.call_args.args[0] is padded
        return flash.call_args.kwargs

    first = attend()
    assert b._v4_win_idx is not None and b._v4_ext_idx is not None
    cached = sink._dsv41_v4_sink
    second = attend()
    assert sink._dsv41_v4_sink is cached
    assert pad.call_count == 1 and pad.call_args.args[0].ndim == 1
    for key in ("indices", "extra_indices_in_kvcache", "attn_sink"):
        assert first[key] is second[key]
    assert first["topk_length"] is second["topk_length"] is None
    assert first["extra_topk_length"] is second["extra_topk_length"] is None
    assert attend(1)["extra_indices_in_kvcache"] is not first["extra_indices_in_kvcache"]
    if not inference:
        sink.add_(2)
        changed = attend()["attn_sink"]
        assert torch.equal(changed[:8], sink.float()) and not changed[8:].any()
        assert pad.call_count == 2


def test_decode_wiring(monkeypatch):
    b = batch_for(1)
    flash = Mock(side_effect=lambda q, *args, **kw: (q, None))
    metadata = Mock(side_effect=object)
    b.pages.v4_ops = flash, metadata
    x = torch.randn(3, 1, 512, dtype=torch.bfloat16)
    q = x.repeat(1, 1, 8)
    sink = torch.arange(8, dtype=torch.bfloat16)
    weights = {"q_norm.weight": torch.ones(512), "kv_norm.weight": torch.ones(512),
               "indexer.wk.weight": torch.eye(128, 512, dtype=x.dtype),
               "indexer.k_norm.weight": torch.ones(128), "attn_sink": sink,
               "wo_a.weight": torch.zeros(2, 4096, dtype=x.dtype)}
    monkeypatch.setattr(attn, "_project_q_kv", lambda *args: (x, x))
    monkeypatch.setattr(attn, "linear", lambda x, w, name: q if name == "wq_b" else x)
    monkeypatch.setattr(attn, "rotary", lambda x, *args, **kw: x)
    monkeypatch.setattr(attn, "_compress", lambda *args: x)
    monkeypatch.setattr(attn, "all_reduce_tp", lambda x, *args, **kw: x)
    b.indices = torch.tensor([[[0, 31, -1]], [[1, 32, 64]], [[0, -1, -1]]])
    module = attn.ServingCSA2Attention(b.config, 0, tp_size=8)

    def forbidden(*args, **kwargs):
        raise AssertionError("host sync during decode")

    with monkeypatch.context() as guard:
        for method in ("item", "cpu", "tolist", "numpy", "__bool__"):
            guard.setattr(torch.Tensor, method, forbidden)
        guard.setattr(torch.cuda, "synchronize", forbidden)
        module._row_group(x, b, weights)
        query = q.view(3, 1, 8, 512)
        out = attn._attend(query, None, b, 0, 2, sink)
        attn._attend(query, None, b, 0, 0, sink)
        b.indices = query.new_empty((3, 1, 0), dtype=torch.long)
        attn._attend(query, None, b, 0, 2, sink)
    assert torch.equal(out, query)
    # Every layer of one interval shares the window rows.
    assert len({id(call.kwargs["indices"]) for call in flash.call_args_list}) == 1
    check(b.v4_window[0], 319, attn.rms(x, weights["kv_norm.weight"], 1e-6)[0, 0])
    check(b.v4_compressed[0], 159, x[0, 0])
    assert (parts(b.v4_compressed[0], 33)[0] == 213).all()
    assert metadata.call_count == 2
    assert set(b.v4_meta_cache) == {(3, True, 3), (3, False, 0)}
    for i, call in enumerate(flash.call_args_list):
        padded, window, table, lengths = call.args
        assert window is b.v4_window[0] and table is lengths is None
        assert padded.shape == (3, 1, 64, 512) and padded.dtype == torch.bfloat16
        assert torch.equal(padded[:, :, :8], query) and not padded[:, :, 8:].any()
        kw = call.kwargs
        assert kw["use_legacy"] and kw["is_fp8_kvcache"]
        assert kw["head_dim_v"] == 512 and kw["softmax_scale"] == 512**-0.5
        assert kw["attn_sink"].dtype == torch.float32
        assert torch.equal(kw["attn_sink"], torch.nn.functional.pad(sink.float(), (0, 56)))
        idx = kw["indices"]
        assert idx.shape == (3, 1, 128) and idx.is_contiguous() and idx.dtype == torch.int32
        assert idx[0, 0].tolist() == list(range(256, 320)) + [-1] * 64
        assert idx[1, 0].tolist() == list(range(195, 256)) + list(range(67))
        assert (idx[2] == -1).all()
        assert kw["topk_length"] is None
        assert kw["tile_scheduler_metadata"] is b.v4_meta_cache[3, i < 2, 3 if i < 2 else 0]
        if i < 2:
            assert kw["extra_k_cache"] is b.v4_compressed[0]
            ext = kw["extra_indices_in_kvcache"]
            assert ext.dtype == torch.int32
            assert ext.tolist() == [[[128, 159, -1]], [[97, 0, 32]], [[-1] * 3]]
            assert kw["extra_topk_length"] is None
        else:
            assert kw["extra_k_cache"] is kw["extra_indices_in_kvcache"] is None
            assert kw["extra_topk_length"] is None


@pytest.mark.parametrize("major", [9, 10, 12])
def test_detection(monkeypatch, major):
    import sys

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (major, 0))
    flash = NS(has_legacy=lambda: True, flash_mla_with_kvcache=Mock())
    monkeypatch.setitem(sys.modules, "flash_mla", flash)
    monkeypatch.setitem(sys.modules, "flash_mla.flash_mla_interface", NS(FlashMLASchedMeta=object))
    assert kv._sm90_flash_mla_ops(torch.device("cpu")) is None
    device = torch.device("cuda")
    expected = (flash.flash_mla_with_kvcache, object) if major == 9 else None
    assert kv._sm90_flash_mla_ops(device) == expected
    flash.has_legacy = lambda: False
    assert kv._sm90_flash_mla_ops(device) is None


def _encode(x, kind):
    if kind == "window":
        return attn.pack(attn.QuantizedKV.window(x))
    if kind == "compressed":
        return attn.pack(attn.QuantizedKV.fp4(x, compressed=True))
    return x


def _decoded(src, kind):
    return src if kind == "bf16" else attn.unpack(src, 512, kind)


def _cuda_rows():
    torch.manual_seed(0)
    x = torch.randn(5, 4, 512, device="cuda", dtype=torch.bfloat16) * 4
    x[0, 0, :64] = 0  # The 1e-4 floor.
    x[1, 0, 64:128] *= 2 ** -20
    x[2, 1, :448] = 448  # Exact power-of-two ceiling.
    starts = torch.tensor([0, 63, 130, 7, 300], device="cuda")
    table = torch.arange(30, device="cuda").view(5, 6).flip(1).contiguous()
    return x, starts, table, torch.arange(1, 6, device="cuda")


@_CUDA
@pytest.mark.parametrize("kind", ["bf16", "window", "compressed"])
@pytest.mark.parametrize("ring,ratio", [(True, 1), (False, 1), (False, 2)])
def test_cuda_publish(kind, ring, ratio):
    pytest.importorskip("triton")
    from batchgen_kernels.triton.dsv41_microops import dsv41_v4_publish

    x, starts, table, slots = _cuda_rows()
    src = _encode(x, kind)
    counts = torch.tensor([4, 3, 0, 2, 1], device="cuda")
    positions = starts[:, None] + torch.arange(4, device="cuda")
    live = (torch.arange(4, device="cuda") < counts[:, None]) & (positions % ratio == ratio - 1)
    if ring:
        rows, pages = (slots[:, None] * 3 + positions // 64 % 3) * 64 + positions % 64, 18
    else:
        rows, pages = attn._physical(table, positions, 64, ratio), 30 // ratio
    expected = pool(pages).cuda()
    data, scales = kv.quantize_bf16_to_v4_parts(_decoded(src, kind))
    kv.scatter_v4_rows(expected, rows[live], data[live], scales[live])
    actual = pool(pages).cuda()
    dsv41_v4_publish(src, actual, starts, counts, kind=kind, ratio=ratio,
                     table=None if ring else table, slots=slots if ring else None)
    assert torch.equal(actual, expected)


@_CUDA
def test_cuda_publish_graph():
    pytest.importorskip("triton")
    from batchgen_kernels.triton.dsv41_microops import dsv41_v4_publish

    x, starts, _, slots = _cuda_rows()
    src = x[:, :1].contiguous()
    counts = torch.zeros(5, dtype=torch.long, device="cuda")
    actual = pool(18).cuda()
    dsv41_v4_publish(src, actual, starts, counts, kind="bf16", slots=slots)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dsv41_v4_publish(src, actual, starts, counts, kind="bf16", slots=slots)
    assert (actual == 213).all()
    counts.copy_(torch.tensor([1, 0, 1, 0, 1]))
    graph.replay()
    expected = pool(18).cuda()
    rows = (slots * 3 + starts // 64 % 3) * 64 + starts % 64
    live = counts > 0
    data, scales = kv.quantize_bf16_to_v4_parts(src[:, 0])
    kv.scatter_v4_rows(expected, rows[live], data[live], scales[live])
    assert torch.equal(actual, expected)


def test_restore_columns_are_runtime():
    source = Path(__file__).resolve().parents[2] / "batchgen_kernels/triton/dsv41_microops.py"
    kernel = next(fn for fn in ast.parse(source.read_text()).body
                  if isinstance(fn, ast.FunctionDef) and fn.name == "dsv41_v4_restore_kernel")
    cols, kind = kernel.args.args[-2:]
    assert cols.arg == "cols" and cols.annotation is None
    assert kind.arg == "KIND" and ast.unparse(kind.annotation) == "tl.constexpr"


@_CUDA
@pytest.mark.parametrize("cols", [1, 3, 6])
def test_cuda_restore(cols):
    pytest.importorskip("triton")
    from batchgen_kernels.triton import dsv41_microops as ops

    torch.manual_seed(1)
    num_pages, ratios = 20, (1, 2)
    positions = [min(pos, cols * 64) for pos in (259, 1, 64, 0, 200, 383)]
    table = torch.full((8, cols), -1, dtype=torch.long)
    lease = iter(torch.randperm(num_pages).tolist())
    for slot, pos in enumerate(positions, 1):
        for col in range((pos + 63) // 64):
            table[slot, col] = next(lease)
    windows = [attn.pack(attn.QuantizedKV.window(torch.randn(num_pages * 64, 512))) for _ in ratios]
    sides = {i: attn.pack(attn.QuantizedKV.fp4(
        torch.randn(num_pages + 1, 64 // r, 512), compressed=True)) for i, r in enumerate(ratios)}
    # Rows past the committed prefix hold NaN scales. Both paths must skip them.
    for slot, pos in enumerate(positions, 1):
        if pos:
            col = (pos - 1) // 64
            page = int(table[slot, col])
            for w in windows:
                w[page * 64 + pos - col * 64:(page + 1) * 64] = 255
            for i, r in enumerate(ratios):
                sides[i][page, pos // r - col * (64 // r):] = 255
    table, slots = table.cuda(), torch.arange(1, 7, device="cuda")
    positions = torch.tensor(positions, device="cuda")
    windows = [w.cuda() for w in windows]
    sides = {i: s.cuda() for i, s in sides.items()}
    rings = [pool(24).cuda() for _ in ratios]
    v4 = {i: pool(num_pages * (64 // r) // 64 + 1).cuda() for i, r in enumerate(ratios)}
    ring_ref = [p.clone() for p in rings]
    v4_ref = {i: p.clone() for i, p in v4.items()}

    local = table.index_select(0, slots)
    live = torch.arange(cols, device="cuda") * 64 < positions[:, None]
    kv.restore_v4_window_reference(windows, ring_ref, local, slots, positions)
    kv.restore_v4_compressed_reference(sides, v4_ref, local, live, positions, num_pages)
    ptrs = ops.dsv41_window_pool_ptrs
    ops.dsv41_v4_restore(ptrs(windows), ptrs(rings), table, slots, positions,
                         kind="window", columns=cols)
    ops.dsv41_v4_restore(
        ptrs(list(sides.values())), ptrs(list(v4.values())), table, slots, positions,
        kind="compressed", columns=cols,
        ratios=torch.tensor(ratios, dtype=torch.int32, device="cuda"),
    )
    for actual, expected in zip(rings, ring_ref):
        # The eager path parks dead lanes in unleased slot zero. The kernel skips them.
        assert torch.equal(actual[3:], expected[3:]) and (actual[:3] == 213).all()
    for i, actual in v4.items():
        live_pages = num_pages * (64 // ratios[i]) // 64
        assert torch.equal(actual[:live_pages], v4_ref[i][:live_pages])
        assert (actual[live_pages:] == 213).all()


@_CUDA
@pytest.mark.parametrize("ring", [True, False])
def test_cuda_sparse_indices(ring):
    pytest.importorskip("triton")
    from batchgen_kernels.triton import dsv41_microops as ops

    _, starts, table, slots = _cuda_rows()
    widths = torch.tensor([1, 1, 0, 1, 1], device="cuda")
    batch = NS(table=table, slots=slots if ring else None)
    positions = starts[:, None] + torch.arange(2, device="cuda")
    end = positions[..., None]
    pos = (end + 1 - 128).clamp_min(0) + torch.arange(128, device="cuda")
    active = widths[:, None, None] > 0
    expected = attn._v4_win_indices(batch, pos, active & (pos <= end))
    actual = ops.dsv41_v4_window_indices(
        positions, widths, 128, table=None if ring else table, slots=batch.slots
    )
    for a, e in zip(actual, expected):
        assert a.dtype == e.dtype and torch.equal(a, e)
    ids = torch.randint(0, 150, (5, 2, 7), device="cuda").sort(-1).values
    ids[..., 5:] = -1
    ids[0, 1] = -1
    for ratio in (1, 2):
        expected = attn._v4_indices(batch, (ids + 1) * ratio - 1, active & (ids >= 0), ratio)
        actual = ops.dsv41_v4_extra_indices(ids, widths, table, ratio)
        for a, e in zip(actual, expected):
            assert a.dtype == e.dtype and torch.equal(a, e)


@_CUDA
@pytest.mark.parametrize("q", [1, 3])
@pytest.mark.parametrize("head_axis", [False, True])
def test_strided_kv_publish(q, head_axis):
    from batchgen_kernels.triton import dsv41_microops as ops

    _, starts, table, _ = _cuda_rows()
    qkv = torch.randn(5, 1792, device="cuda", dtype=torch.bfloat16)
    kv = qkv[:, 1280:][:, None, :]
    if q > 1:
        kv = qkv.new_empty((5, q + 1, 1792)).normal_()[:, :q, 1280:]
    if head_axis:
        kv = kv.unsqueeze(2)
    weight = torch.randn(512, device="cuda")
    positions = starts[:, None] + torch.arange(q, device="cuda")
    counts = torch.full_like(starts, q)
    expected = pool(30).cuda()
    actual = expected.clone()
    reference = kv.new_empty((5, q, 528), dtype=torch.uint8)
    window = torch.empty_like(reference)
    for src, dst, out in ((kv.contiguous(), expected, reference), (kv, actual, window)):
        ops.dsv41_kv_rms_rotary_v4_publish(
            src, weight, 1e-20, positions, dst, starts, counts, table=table, window_out=out,
            compressed=True, base=None, original_seq_len=65536, rope_factor=16.,
            beta_fast=32., beta_slow=1., rotary_dim=64,
        )
    assert torch.equal(actual, expected)
    assert torch.equal(window, reference)


@_CUDA
@pytest.mark.parametrize("ring", [True, False])
@pytest.mark.parametrize("stage", [True, False])
@pytest.mark.parametrize("compressed", [True, False])
def test_cuda_kv_rms_rotary_publish(ring, stage, compressed):
    pytest.importorskip("triton")
    from batchgen_kernels.triton import dsv41_microops as ops

    x, starts, table, slots = _cuda_rows()
    positions = starts[:, None] + torch.arange(4, device="cuda")
    counts = starts.new_tensor([1, 4, 3, 0, 2])
    weight = torch.randn(512, device="cuda", dtype=torch.float32 if ring else torch.bfloat16)
    mapping = dict(slots=slots) if ring else dict(table=table)
    rope = dict(compressed=compressed, base=160000. if compressed else 10000.,
                original_seq_len=65536, rope_factor=16., beta_fast=32., beta_slow=1., rotary_dim=64)
    actual = pool(18 if ring else 30).cuda()
    expected = actual.clone()
    window = x.new_empty((5, 4, 528), dtype=torch.uint8) if stage else None
    reference = torch.empty_like(window) if stage else None
    norm = ops.dsv41_rms_norm(x, weight, 1e-20)
    rotated = ops.dsv41_rotary(norm, positions, **rope)
    ops.dsv41_v4_publish(rotated, expected, starts, counts, kind="bf16",
                         window_out=reference, **mapping)
    result = ops.dsv41_kv_rms_rotary_v4_publish(
        x.unsqueeze(2) if ring else x, weight, 1e-20, positions, actual, starts, counts,
        window_out=window, **mapping, **rope,
    )
    assert result is window
    assert torch.equal(actual, expected)
    if stage:
        assert torch.equal(window, reference)


@_CUDA
@pytest.mark.parametrize("tails,history", [(0, False), (0, True), (2, False), (2, True)])
@pytest.mark.parametrize(
    "comp_bytes,idx_bytes,head_dim", [(288, 68, 512), (288, 132, 512), (144, 36, 192)]
)
def test_cuda_side_commit_all(tails, history, comp_bytes, idx_bytes, head_dim):
    pytest.importorskip("triton")
    from batchgen_kernels.triton import dsv41_microops as ops

    page_size, pages, q, h = 64, 6, 4, 3
    ratios = (1, 2)
    table = torch.tensor([[4, 2], [-1, -1], [1, 5]], device="cuda")
    starts = table.new_tensor([63, 128, 2])
    counts = torch.zeros_like(starts)
    ratio_tensor = table.new_tensor(ratios, dtype=torch.int32)
    ptrs = ops.dsv41_window_pool_ptrs

    def side(width):
        pools = [table.new_full((pages, page_size // r, width), 213, dtype=torch.uint8)
                 for r in ratios]
        src = torch.randint(256, (2, 3, q, width), device="cuda", dtype=torch.uint8)
        return pools, ptrs(pools), src

    comp, comp_ptrs, comp_src = side(comp_bytes)
    idx, idx_ptrs, idx_src = side(idx_bytes)
    tail = [table.new_full((pages, 2, head_dim), -1., dtype=torch.float32) for _ in range(tails)]
    tail_ptrs = ptrs(tail) if tails else table.new_empty(0)
    tail_src = torch.randn(tails, 3, q, 2, head_dim, device="cuda") if tails else None
    hist = table.new_full((pages, h), -1, dtype=torch.int32 if tails else torch.int64)
    # The last history index is count + h - 1, so full acceptance needs q + h columns.
    accepted = q if tails else q - 1
    hist_src = torch.arange(3 * (accepted + h), device="cuda").view(3, -1) if history else None
    lengths = table.new_full((pages,), -1)

    def commit():
        ops.dsv41_side_kv_commit_all(
            comp_ptrs, comp_src, idx_ptrs, idx_src, ratio_tensor, table, starts, counts, page_size
        )
        ops.dsv41_side_meta_commit_all(
            tail_ptrs, tail_src, hist, hist_src, lengths, table, starts, counts, page_size
        )

    commit()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        commit()
    assert all((p == 213).all() for p in comp + idx)
    assert all((p == -1).all() for p in [*tail, hist, lengths])
    counts.copy_(table.new_tensor([accepted, 0, 1]))
    graph.replay()
    for layer, ratio in enumerate(ratios):
        for dst, src in ((comp[layer], comp_src[layer]), (idx[layer], idx_src[layer])):
            expected = torch.full_like(dst, 213)
            locations = [(0, 0, 4, 63), (0, 1, 2, 0), (0, 2, 2, 1), (0, 3, 2, 2), (2, 0, 1, 2)]
            for b, lane, page, offset in locations:
                if lane < accepted and offset % ratio == ratio - 1:
                    expected[page, offset // ratio] = src[b, lane]
            assert torch.equal(dst, expected)
    # Row 0 finishes physical page 4 after one token, then continues on page 2.
    for layer, dst in enumerate(tail):
        expected = torch.full_like(dst, -1)
        expected[4] = 0
        expected[2] = tail_src[layer, 0, accepted - 1]
        expected[1] = tail_src[layer, 2, 0]
        assert torch.equal(dst, expected)
    expected_hist = torch.full_like(hist, -1)
    if history:
        expected_hist[4] = hist_src[0, 1:1 + h]
        expected_hist[2] = hist_src[0, accepted:accepted + h]
        expected_hist[1] = hist_src[2, 1:1 + h]
    assert torch.equal(hist, expected_hist)
    assert torch.equal(lengths, lengths.new_tensor([-1, 3, 63 + accepted, -1, page_size, -1]))


@_CUDA
def test_cuda_v4_attend_graph_variable_seqlen():
    """Captured _attend_v4 must attend beyond block 0 when replayed past pos=64."""
    device = torch.device("cuda")
    ops = kv._sm90_flash_mla_ops(device)
    if ops is None:
        pytest.skip("SM90 FlashMLA legacy ops required")
    from batchgen_kernels.triton import dsv41_microops as microops

    torch.manual_seed(0)
    q_buf = torch.zeros(1, 1, 64, 512, device=device, dtype=torch.bfloat16)
    v4_win = torch.zeros(12, 64, 1, 584, device=device, dtype=torch.uint8)
    v4_comp = torch.zeros(32, 64, 1, 584, device=device, dtype=torch.uint8)
    sink = torch.randn(8, device=device, dtype=torch.float32) * 0.1
    table = torch.zeros(1, 16, device=device, dtype=torch.int64)
    starts = torch.zeros(1, device=device, dtype=torch.int64)
    widths = torch.zeros(1, device=device, dtype=torch.int64)
    slots = torch.zeros(1, device=device, dtype=torch.int64)
    ids = torch.full((1, 1, 512), -1, device=device, dtype=torch.int64)
    pages = NS(
        page_size=64,
        count=32,
        v4_ops=ops,
        v4_window=[v4_win],
        v4_compressed={0: v4_comp},
        v4_meta_cache={},
        v4_q_buf=q_buf,
    )
    host = NS(page_size=64, count=32, scratch=32, mapped=pages)
    cfg = NS(sliding_window=128, head_dim=512, compress_ratios=(1,), index_topk=512)

    def run_once():
        batch = attn.CSA2Batch(
            cfg, starts, widths, 1, 1024, table, pages, [v4_win], table, host,
            publish_host=False, slots=slots,
        )
        batch.source = 0
        batch.indices = ids
        return attn._attend(q_buf[:, :, :8, :], None, batch, 0, 1, sink, q_padded=q_buf)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            out_cap = run_once()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_cap = run_once()

    table[0, :8].copy_(torch.tensor([5, 2, 9, 1, 7, 3, 11, 4], device=device))
    slots.fill_(1)
    widths.fill_(1)
    for seq_len in (32, 64, 65, 128, 300):
        q = torch.randn(1, 1, 8, 512, device=device, dtype=torch.bfloat16) * 0.5
        q_buf.zero_()
        q_buf[:, :, :8, :] = q
        kv_win = torch.randn(1, seq_len, 512, device=device, dtype=torch.bfloat16) * 0.5
        kv_comp = torch.randn(1, seq_len, 512, device=device, dtype=torch.bfloat16) * 0.5
        ws = max(0, seq_len - 128)
        microops.dsv41_v4_publish(
            kv_win[:, ws:], v4_win, torch.tensor([ws], device=device),
            torch.tensor([seq_len - ws], device=device), kind="bf16", ratio=1, slots=slots,
        )
        microops.dsv41_v4_publish(
            kv_comp, v4_comp, torch.tensor([0], device=device),
            torch.tensor([seq_len], device=device), kind="bf16", ratio=1, table=table,
        )
        starts.fill_(seq_len - 1)
        ids.fill_(-1)
        ids[0, 0, :seq_len] = torch.arange(seq_len, device=device)
        graph.replay()
        torch.cuda.synchronize()
        all_kv = torch.cat((kv_win[:, ws:], kv_comp), dim=1)
        ref_idx = torch.arange(all_kv.size(1), device=device)[None, None, :]
        out_ref = attn.sparse_attention(q, all_kv, sink, ref_idx)
        cos = torch.nn.functional.cosine_similarity(
            out_cap.float().flatten(), out_ref.float().flatten(), dim=0
        ).item()
        assert cos > 0.998, f"seq_len={seq_len} graph replay cos={cos:.6f}"
