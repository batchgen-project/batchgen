"""Dispatch contract of batchgen.ops.attention.mla.sparse_dispatch (CPU-only).

The kernels themselves are validated on GPU against an fp32 reference (node
probe); this covers capability selection, the unchanged Hopper FA3 call, and
the argument adaptation of each Blackwell kernel, with mocked capability and
mocked kernel modules.
"""

from __future__ import annotations

import sys
import types

import pytest
import torch

from batchgen.ops.attention.mla import sparse_dispatch as sd
from batchgen.ops.attention.mla import trtllm_gen_mla

H, LORA, ROPE, PAGE = 12, 512, 64, 64


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setattr(sd, "_BACKEND", None)
    monkeypatch.setattr(trtllm_gen_mla, "_FI_WORKSPACES", {})
    monkeypatch.setattr(trtllm_gen_mla, "_DECODE_QUERY_TILES", {})
    monkeypatch.setattr(trtllm_gen_mla, "_CAPTURED_QUERY_TILES", set())
    monkeypatch.setattr(sd, "_ANNOUNCED", set())


def _capability(monkeypatch, capability):
    monkeypatch.setattr(sd.torch.cuda, "get_device_capability", lambda *a: capability)


@pytest.mark.parametrize(
    "capability, expected",
    [((9, 0), "fa3"), ((10, 0), "blackwell"), ((10, 3), "blackwell"), ((12, 0), "sm120")],
)
def test_backend_by_capability(monkeypatch, capability, expected):
    _capability(monkeypatch, capability)
    assert sd._backend() == expected
    assert sd.site_symbols() == sd.SITE_SYMBOLS[expected]
    assert sd.graph_capturable()


@pytest.mark.parametrize("capability", [(7, 0), (8, 0)])
def test_unknown_capability_fails_loud(monkeypatch, capability):
    _capability(monkeypatch, capability)
    with pytest.raises(RuntimeError, match="no sparse MLA attention backend"):
        sd._backend()


def _inputs(n=3, topk=256, pages=8):
    torch.manual_seed(0)
    q_pe = torch.randn(n, 1, H, ROPE).bfloat16()
    q_latent = torch.randn(n, 1, H, LORA).bfloat16()
    blocked_k = torch.randn(pages, PAGE, 1, LORA + ROPE).bfloat16()
    rows = torch.full((n, topk), -1, dtype=torch.int32)
    rows[:, :5] = torch.arange(5, dtype=torch.int32)
    lengths = torch.tensor([5, 0, 3][:n], dtype=torch.int32)
    return q_pe, q_latent, blocked_k, rows, lengths


def _fa3_recorder(calls):
    def fa3(**kwargs):
        calls.append(kwargs)
        q = kwargs["q"]
        return torch.zeros(q.shape[0], 1, q.shape[2], kwargs["v_cache"].shape[-1])
    return fa3


@pytest.mark.parametrize("phase", ["decode", "prefill"])
def test_hopper_calls_fa3_exactly_as_before_the_seam(monkeypatch, phase):
    """The pre-seam call: FA3 qv over a page-size-1 view, ckv as V, k_pe as K,
    causal, the sparse split policy, no LSE."""
    _capability(monkeypatch, (9, 0))
    calls = []
    monkeypatch.setattr(sd, "_fa3_with_kvcache", lambda: _fa3_recorder(calls))
    monkeypatch.setattr(sd, "_fa3_num_splits", lambda: 1)
    q_pe, q_latent, blocked_k, rows, lengths = _inputs()
    if phase == "decode":
        sd.sparse_mla_decode(q_pe, q_latent, blocked_k, rows, lengths, 0.07)
    else:
        sd.sparse_mla_prefill(q_pe, q_latent, blocked_k.view(-1, LORA + ROPE), rows,
                              lengths, 0.07)
    (kw,) = calls
    flat = blocked_k.view(-1, 1, 1, LORA + ROPE)
    assert kw["q"] is q_pe and kw["qv"] is q_latent
    assert kw["page_table"] is rows and kw["cache_seqlens"] is lengths
    assert torch.equal(kw["k_cache"], flat[..., LORA:])
    assert torch.equal(kw["v_cache"], flat[..., :LORA])
    assert kw["k_cache"].data_ptr() == blocked_k.data_ptr() + LORA * 2  # a view, no copy
    assert kw["softmax_scale"] == 0.07 and kw["causal"] is True
    assert kw["num_splits"] == 1 and kw["return_softmax_lse"] is False


def _install_flashinfer(monkeypatch, calls):
    mla = types.ModuleType("flashinfer.mla")

    def trtllm(**kwargs):
        q = kwargs["query"]
        # Both prefill chunks and repeated decode steps overwrite their tile.
        calls.append({**kwargs, "query": q.clone(), "query_ptr": q.data_ptr()})
        # head h of the launch carries its global head id via the query's
        # first value, so assembly order is checkable.
        out = q[..., :1].float().expand(*q.shape[:3], kwargs["kv_lora_rank"]).clone()
        if kwargs.get("return_lse"):
            return out, q[..., 0].float().reshape(q.shape[0] * q.shape[1], q.shape[2])
        return out

    mla.trtllm_batch_decode_with_kv_cache_mla = trtllm
    pkg = types.ModuleType("flashinfer")
    pkg.mla = mla
    monkeypatch.setitem(sys.modules, "flashinfer", pkg)
    monkeypatch.setitem(sys.modules, "flashinfer.mla", mla)


def test_blackwell_decode_adapts_to_trtllm_gen_sparse(monkeypatch):
    _capability(monkeypatch, (10, 3))
    calls = []
    _install_flashinfer(monkeypatch, calls)
    monkeypatch.setattr(trtllm_gen_mla, "_FI_WORKSPACE_BYTES", 64)
    q_pe, q_latent, blocked_k, rows, lengths = _inputs()
    out = sd.sparse_mla_decode(q_pe, q_latent, blocked_k, rows, lengths, 0.07)
    assert out.shape == (3, 1, H, LORA)
    (kw,) = calls
    # query = [latent | pe], the KV row order [ckv | k_pe]
    assert torch.equal(kw["query"][..., :LORA], q_latent)
    assert torch.equal(kw["query"][..., LORA:], q_pe)
    assert kw["kv_cache"].shape == (8, PAGE, LORA + ROPE)
    assert kw["kv_cache"].data_ptr() == blocked_k.data_ptr()
    assert kw["block_tables"].shape == (3, 1, 256)
    assert torch.equal(kw["block_tables"][:, 0], rows.masked_fill((lengths == 0)[:, None], 0))
    # Length-0 rows run as length 1 over resident token 0, never address -1.
    assert kw["seq_lens"].tolist() == [5, 1, 3]
    assert kw["max_seq_len"] == 256 and kw["sparse_mla_top_k"] == 256
    assert kw["bmm1_scale"] == 0.07 and kw["bmm2_scale"] == 1.0
    assert kw["kv_lora_rank"] == LORA and kw["qk_rope_head_dim"] == ROPE
    assert kw["backend"] == "trtllm-gen"
    # the shared process-lifetime workspace of this device
    assert kw["workspace_buffer"] is trtllm_gen_mla._FI_WORKSPACES[("cpu", None)]


def test_blackwell_decode_rejects_a_foreign_cache_row(monkeypatch):
    _capability(monkeypatch, (10, 3))
    _install_flashinfer(monkeypatch, [])
    q_pe, q_latent, _, rows, lengths = _inputs()
    with pytest.raises(sd.SparseMlaShapeError, match="blocked_k must be"):
        sd.sparse_mla_decode(q_pe, q_latent, torch.zeros(8, PAGE, 1, 656).bfloat16(),
                             rows, lengths, 0.07)


@pytest.mark.parametrize("kv_rows_count, padded_pages", [(40, 1), (64, 1), (130, 3)])
def test_blackwell_prefill_runs_trtllm_gen_sparse_over_paged_rows(
    monkeypatch, kv_rows_count, padded_pages
):
    """Blackwell sparse prefill is the trtllm-gen sparse launch, one query
    row per prefill token, over the flat latent rows viewed as 64-token
    pages (zero-padded); row ids index the paged view unchanged."""
    _capability(monkeypatch, (10, 3))
    calls = []
    _install_flashinfer(monkeypatch, calls)
    monkeypatch.setattr(trtllm_gen_mla, "_FI_WORKSPACE_BYTES", 64)
    monkeypatch.setattr(sd, "_TRTLLM_PREFILL_ROW_CHUNK", 2)
    n, topk = 5, 256
    q_pe = torch.randn(n, 1, H, ROPE).bfloat16()
    q_latent = torch.randn(n, 1, H, LORA).bfloat16()
    kv_rows = torch.randn(kv_rows_count, LORA + ROPE).bfloat16()
    rows = torch.arange(n * topk, dtype=torch.int64).view(n, topk) % kv_rows_count
    # A causal prefill query always sees at least its own token.
    lengths = torch.tensor([1, 2, 1, 2, 3], dtype=torch.int32)
    out = sd.sparse_mla_prefill(q_pe, q_latent, kv_rows, rows, lengths, 0.07)
    assert out.shape == (n, 1, H, LORA)
    assert [kw["query"].shape[0] for kw in calls] == [2, 2, 1]  # row chunks
    starts = [0, 2, 4]
    for start, kw in zip(starts, calls):
        count = kw["query"].shape[0]
        cache = kw["kv_cache"]
        assert cache.shape == (padded_pages, 64, LORA + ROPE)
        flat = cache.reshape(-1, LORA + ROPE)
        assert torch.equal(flat[:kv_rows_count], kv_rows)
        assert not flat[kv_rows_count:].any()  # zero page padding
        assert kw["block_tables"].dtype == torch.int32
        assert torch.equal(kw["block_tables"][:, 0].long(), rows[start:start + count])
        assert torch.equal(kw["seq_lens"], lengths[start:start + count])
        assert kw["sparse_mla_top_k"] == topk and kw["max_seq_len"] == topk
        assert torch.equal(kw["query"][..., :LORA], q_latent[start:start + count])
        assert torch.equal(kw["query"][..., LORA:], q_pe[start:start + count])


def test_blackwell_prefill_refuses_a_foreign_row_width(monkeypatch):
    _capability(monkeypatch, (10, 3))
    _install_flashinfer(monkeypatch, [])
    q_pe = torch.zeros(2, 1, H, ROPE).bfloat16()
    q_latent = torch.zeros(2, 1, H, LORA).bfloat16()
    with pytest.raises(sd.SparseMlaShapeError, match="kv_rows must be"):
        sd.sparse_mla_prefill(q_pe, q_latent, torch.zeros(40, 1, LORA + ROPE).bfloat16(),
                              torch.zeros(2, 256, dtype=torch.int32),
                              torch.ones(2, dtype=torch.int32), 0.1)


def test_blackwell_needs_no_flash_mla():
    """``flash_mla`` is optional on Blackwell (preferred on SM100/SM103a with a
    once-per-process WARNING fallback to trtllm-gen), so preload contracts keep
    only ``flashinfer.mla`` as required."""
    assert "flash_mla" not in sd.SITE_SYMBOLS["blackwell"]
    assert sd.SITE_CALL_SHAPES["blackwell"] == {}


def test_the_dsa_modules_have_no_capability_branch():
    """Golden rule 7: the model code calls the seam; the seam alone picks the
    kernel by capability."""
    from pathlib import Path

    kimi = Path(sd.__file__).resolve().parents[3] / "models" / "moonshotai" / "kimi_linear"
    for name in ("dsa_decode.py", "dsa_sparse_prefill.py"):
        source = (kimi / name).read_text()
        assert "get_device_capability" not in source, name
        assert "from batchgen.ops.attention.mla.sparse_dispatch import" in source, name


def test_each_phase_is_announced_once(monkeypatch, caplog):
    _capability(monkeypatch, (9, 0))
    monkeypatch.setattr(sd, "_fa3_with_kvcache", lambda: _fa3_recorder([]))
    monkeypatch.setattr(sd, "_fa3_num_splits", lambda: 1)
    q_pe, q_latent, blocked_k, rows, lengths = _inputs()
    with caplog.at_level("INFO"):
        for _ in range(3):
            sd.sparse_mla_decode(q_pe, q_latent, blocked_k, rows, lengths, 0.07)
            sd.sparse_mla_prefill(q_pe, q_latent, blocked_k.view(-1, LORA + ROPE), rows,
                                  lengths, 0.07)
    lines = [r.getMessage() for r in caplog.records if "[sparse-mla]" in r.getMessage()]
    assert lines == [
        "[sparse-mla] first sparse decode on backend fa3: rows=3 heads=12 topk=256",
        "[sparse-mla] first sparse prefill on backend fa3: rows=3 heads=12 topk=256",
    ]


@pytest.mark.parametrize("heads, chunks", [
    (12, [(0, 12)]), (64, [(0, 64)]), (96, [(0, 48), (48, 96)]),
    (100, [(0, 50), (50, 100)]), (128, [(0, 128)]),
])
def test_head_chunks_fit_the_kernel(heads, chunks):
    assert trtllm_gen_mla.head_chunks(heads) == chunks


@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize("heads", [65, 96, 127])
def test_decode_pads_one_reusable_tile_and_returns_only_live_heads(monkeypatch, heads, return_lse):
    calls = []
    _install_flashinfer(monkeypatch, calls)
    monkeypatch.setattr(trtllm_gen_mla, "_FI_WORKSPACE_BYTES", 64)
    blocked_k = torch.zeros(4, PAGE, 1, LORA + ROPE, dtype=torch.bfloat16)
    ids = torch.arange(heads, dtype=torch.bfloat16).view(1, 1, heads, 1)
    for step, live_lengths in enumerate(([1, 0, 3], [0, 2], [0, 0, 0], [3, 2, 1])):
        batch = len(live_lengths)
        query = (ids + step).expand(batch, 1, heads, LORA + ROPE).contiguous()
        lengths = torch.tensor(live_lengths, dtype=torch.int32)
        result = trtllm_gen_mla.trtllm_gen_mla_decode(
            query, blocked_k, torch.zeros(batch, 4, dtype=torch.int32),
            lengths, kv_lora_rank=LORA, max_seq_len=PAGE * 4,
            softmax_scale=0.1, sparse_top_k=0, return_lse=return_lse,
        )
        assert len(calls) == step + 1
        launch = calls[-1]
        assert launch["query_ptr"] == calls[0]["query_ptr"]
        assert launch["query"].shape == (batch, 1, 128, LORA + ROPE)
        assert torch.equal(launch["query"][:, :, :heads], query)
        assert not launch["query"][:, :, heads:].count_nonzero()
        assert torch.equal(launch["seq_lens"], lengths.clamp(min=1))
        assert lengths.tolist() == live_lengths
        out = result[0] if return_lse else result
        assert out.shape == (batch, 1, heads, LORA)
        expected = query[..., 0].float()
        if return_lse:
            assert launch["return_lse_base"] == "basee"
            assert out.is_contiguous() and result[1].is_contiguous()
            empty = (lengths == 0)[:, None, None]
            assert torch.equal(result[1], expected.masked_fill(empty, -torch.inf))
            expected = expected.masked_fill(empty, 0)
        assert torch.equal(out, expected.unsqueeze(-1).expand_as(out))


def test_padded_query_capture_uses_warmed_storage_and_preserves_its_address(monkeypatch):
    import weakref

    query = torch.ones(4, 1, 96, LORA + ROPE, dtype=torch.bfloat16)
    capturing = False
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    with torch.inference_mode():
        address = trtllm_gen_mla._decode_query(query[:3]).data_ptr()
    warmed = weakref.ref(next(iter(trtllm_gen_mla._DECODE_QUERY_TILES.values())))
    capturing = True
    assert trtllm_gen_mla._decode_query(query[:2]).data_ptr() == address
    with pytest.raises(trtllm_gen_mla.MlaShapeError, match="before capture"):
        trtllm_gen_mla._decode_query(query)
    capturing = False
    assert trtllm_gen_mla._decode_query(query).data_ptr() != address
    assert warmed() is not None and warmed().data_ptr() == address


@pytest.mark.parametrize("return_lse", [False, True])
def test_safe_lengths_skip_preparation_only_without_lse(monkeypatch, return_lse):
    calls = []
    _install_flashinfer(monkeypatch, calls)
    monkeypatch.setattr(trtllm_gen_mla, "_FI_WORKSPACE_BYTES", 64)
    q_pe, q_latent, cache, rows, lengths = _inputs()
    query = torch.cat([q_latent, q_pe], dim=-1)
    if not return_lse:
        rows[1, 0], lengths[1] = 0, 1
    table = rows.unsqueeze(1)
    operations = []

    from torch.utils._python_dispatch import TorchDispatchMode

    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            operations.append(str(func))
            return func(*args, **(kwargs or {}))

    with Observe():
        result = trtllm_gen_mla.trtllm_gen_mla_decode(
            query, cache, table, lengths, kv_lora_rank=LORA,
            max_seq_len=rows.shape[1], softmax_scale=0.07,
            sparse_top_k=rows.shape[1], return_lse=return_lse,
            lengths_are_safe=True,
        )
    (call,) = calls
    for operation in ("aten.eq.Scalar", "aten.masked_fill.Scalar", "aten.clamp.default"):
        assert (operation in operations) is return_lse
    if return_lse:
        out, lse = result
        assert (out[1] == 0).all() and torch.isneginf(lse[1]).all()
        assert call["seq_lens"].tolist() == [5, 1, 3]
        assert (call["block_tables"][1] == 0).all()
    else:
        assert call["block_tables"] is table and call["seq_lens"] is lengths


@pytest.mark.parametrize("invalid", [None, "shape", "dtype", "stride", "device"])
def test_precomputed_fp8_query_is_validated_and_used_directly(monkeypatch, invalid):
    _capability(monkeypatch, (10, 0))
    q_pe, q_latent, cache, rows, lengths = _inputs()
    cache = cache.to(torch.float8_e4m3fn)
    query = torch.cat([q_latent, q_pe], dim=-1).to(cache.dtype)
    if invalid == "shape":
        query = query[:, :, :-1].contiguous()
    elif invalid == "dtype":
        query = query.bfloat16()
    elif invalid == "stride":
        query = torch.empty(3, 1, H, 2 * (LORA + ROPE), dtype=cache.dtype)[..., ::2]
    elif invalid == "device":
        query = torch.empty(query.shape, dtype=cache.dtype, device="meta")
    calls = []

    def launch(*args, **kwargs):
        calls.append((args, kwargs))
        return q_latent

    def forbidden(*args, **kwargs):
        raise AssertionError("precomputed query must not be concatenated or cast")

    monkeypatch.setattr(trtllm_gen_mla, "trtllm_gen_mla_decode", launch)
    monkeypatch.setattr(torch, "cat", forbidden)
    monkeypatch.setattr(torch.Tensor, "to", forbidden)
    if invalid is not None:
        error = TypeError if invalid == "dtype" else ValueError
        with pytest.raises(error, match="precomputed_query"):
            sd.sparse_mla_decode(
                q_pe, q_latent, cache, rows, lengths, 0.07,
                precomputed_query=query, lengths_are_safe=True,
            )
        assert calls == []
    else:
        result = sd.sparse_mla_decode(
            q_pe, q_latent, cache, rows, lengths, 0.07,
            precomputed_query=query, lengths_are_safe=True,
        )
        assert result is q_latent
        (args, kwargs), = calls
        assert args[0] is query and args[3] is lengths
        assert args[2].data_ptr() == rows.data_ptr()
        assert kwargs["lengths_are_safe"] is True


def test_fa3_rejects_unsupported_precomputed_inputs(monkeypatch):
    _capability(monkeypatch, (9, 0))
    q_pe, q_latent, cache, rows, lengths = _inputs()
    for kwargs in ({"lengths_are_safe": True}, {"precomputed_query": cache}):
        with pytest.raises(sd.SparseMlaShapeError, match="require trtllm-gen"):
            sd.sparse_mla_decode(q_pe, q_latent, cache, rows, lengths, 0.07, **kwargs)
