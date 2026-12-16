"""CPU checks for SM90 CSA2 cache layout, publication and dispatch."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from batchgen.models.deepseek.deepseekv41_flash import serving_csa2 as attn
from batchgen.models.deepseek.deepseekv41_flash import serving_kv as kv

MODULE_CONTRACT = {
    "purpose": "Check SM90 V4 cache reconstruction and sparse decode on CPU.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.models.deepseek.deepseekv41_flash.serving_csa2",
        "batchgen.models.deepseek.deepseekv41_flash.serving_kv",
    ),
}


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


def fixture(ratio=2):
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
    assert local.pages.v4_window is local.pages.v4_meta_cache is None
    local.pages.v4_window = local.v4_window = [pool((local.capacity + 1) * 3)]
    local.pages.v4_compressed = local.v4_compressed = {0: pool((7 + ratio - 1) // ratio)}
    local.pages.v4_meta_cache = {}
    return c, local


@pytest.mark.parametrize("ratio", [1, 2])
def test_restore(ratio):
    c, local = fixture(ratio)
    local.table[1] = torch.tensor([4, 1, 3, 0, 2, 5])
    local.host_table[1] = torch.arange(6)
    src = local.host.mapped
    src.lengths[0] = 259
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
    with monkeypatch.context() as guard:
        guard.setattr(torch.Tensor, "is_cuda", property(lambda t: t is scores))
        attn._index(x, x, b, {"indexer.weights_proj.weight": torch.zeros(32, 1)}, 24, 1)
    kernels.dsv41_live_topk.assert_called_once()
    assert kernels.dsv41_live_topk.call_args.kwargs["chronological"]
    assert b.indices[:, 0, 0].tolist() == [9, 9, -1]
    assert (b.indices[..., 1:] == -1).all()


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
        assert kw["topk_length"].dtype == torch.int32
        assert kw["topk_length"].tolist() == [64, 128, 0]
        assert kw["tile_scheduler_metadata"] is b.v4_meta_cache[3, i < 2, 3 if i < 2 else 0]
        if i < 2:
            assert kw["extra_k_cache"] is b.v4_compressed[0]
            ext = kw["extra_indices_in_kvcache"]
            assert ext.dtype == kw["extra_topk_length"].dtype == torch.int32
            assert ext.tolist() == [[[128, 159, -1]], [[97, 0, 32]], [[-1] * 3]]
            assert kw["extra_topk_length"].tolist() == [2, 3, 0]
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
