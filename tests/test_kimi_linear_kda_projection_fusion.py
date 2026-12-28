import contextlib
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from batchgen.models.moonshotai.kimi_linear.serving_modules import (
    KDA_DECODE_SMALL_BATCH_ROWS,
    _kda_o_norm_eps,
    _kda_project,
    fuse_kda_decode_projections,
)


class _AttentionStub(nn.Module):
    def __init__(self, *, full_rank=True, dtype=torch.float32):
        super().__init__()
        self.use_full_rank_gate = full_rank
        self.num_heads = 3
        self.head_dim = 2
        hidden = 5
        projection = self.num_heads * self.head_dim
        self.q_proj = nn.Linear(hidden, projection, bias=False, dtype=dtype)
        self.k_proj = nn.Linear(hidden, projection, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(hidden, projection, bias=False, dtype=dtype)
        self.g_proj = nn.Linear(hidden, projection, bias=False, dtype=dtype)
        self.b_proj = nn.Linear(hidden, self.num_heads, bias=False, dtype=dtype)
        self.f_a_proj = nn.Linear(hidden, self.head_dim, bias=False, dtype=dtype)
        self.f_b_proj = nn.Linear(self.head_dim, projection, bias=False, dtype=dtype)


def test_fused_decode_projection_matches_native_projection_values():
    attn = _AttentionStub()
    x = torch.randn(7, 5)
    expected = (
        F.linear(x, attn.q_proj.weight),
        F.linear(x, attn.k_proj.weight),
        F.linear(x, attn.v_proj.weight),
        F.linear(F.linear(x, attn.f_a_proj.weight), attn.f_b_proj.weight).view(
            7, 3, 2
        ),
        F.linear(x, attn.b_proj.weight),
        F.linear(x, attn.g_proj.weight).view(7, 3, 2),
    )

    assert fuse_kda_decode_projections(attn)
    got = _kda_project(attn, x, decode=True)
    for actual, reference in zip(got, expected):
        torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-6)
    # The stub's main GEMM N is 4*6 + 3 = 27, padded with zero rows to 32 so
    # cuBLAS keeps the aligned sm90 kernel (K3 TP8: 6156 -> 6160).  The f_a rows
    # (2) trail the padding and feed the dependent forget-gate projection.
    fused = attn._kda_decode_fused_weight
    assert attn._kda_decode_main_rows == 32
    assert fused.shape[0] == 34
    assert torch.count_nonzero(fused[27:32]) == 0
    assert torch.equal(fused[32:], attn.f_a_proj.weight)

    # Each source projection remains usable by prefill, but all six weights
    # share one storage allocation with no duplicate HBM copy.
    base = attn._kda_decode_fused_weight.data_ptr()
    assert all(
        projection.weight.untyped_storage().data_ptr() == base
        for projection in (
            attn.q_proj,
            attn.k_proj,
            attn.v_proj,
            attn.g_proj,
            attn.b_proj,
            attn.f_a_proj,
        )
    )


def test_fused_decode_projection_is_idempotent():
    attn = _AttentionStub()
    assert fuse_kda_decode_projections(attn)
    first = attn._kda_decode_fused_weight
    assert fuse_kda_decode_projections(attn)
    assert attn._kda_decode_fused_weight is first


def test_low_rank_gate_is_not_fused():
    attn = _AttentionStub(full_rank=False)
    assert not fuse_kda_decode_projections(attn)
    assert not hasattr(attn, "_kda_decode_fused_weight")


def test_fused_kda_accepts_fla_output_norm_eps_alias():
    """FLA names FusedRMSNormGated's epsilon ``eps``, not ``variance_epsilon``."""
    attention = SimpleNamespace(
        o_norm=SimpleNamespace(eps=2.5e-6),
        config=SimpleNamespace(rms_norm_eps=1e-5),
    )

    assert _kda_o_norm_eps(attention) == 2.5e-6


@pytest.mark.parametrize(
    "rows", [1, 2, 8, 16, 32, 33, 64, 65, 128, 256, 257, 360, 512]
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bias", [False, True])
def test_kda_projection_regime_split_numerics_and_views(
    monkeypatch, rows, dtype, bias
):
    from unittest.mock import Mock

    from batchgen.ops.gemm import small_m_bf16 as sm
    from batchgen.models.moonshotai.kimi_linear import (
        serving_modules as serving,
    )

    torch.manual_seed(17)
    attn = _AttentionStub(dtype=dtype)
    if bias:
        attn.f_b_proj.bias = nn.Parameter(torch.randn(6, dtype=dtype))
    x = torch.randn(rows, 5, dtype=dtype)
    expected = _kda_project(attn, x)
    assert fuse_kda_decode_projections(attn)
    small = rows in (1, 2, 8, 16, 32, 33, 64)
    # CPU: the auxiliary stream resolves to None and the small regime runs
    # sequentially on the caller's stream.
    aux_lookup = Mock(return_value=None)
    monkeypatch.setattr(serving, "_kda_aux_stream", aux_lookup)
    calls = []
    native_linear = F.linear

    def linear(a, weight):
        calls.append((a, weight))
        return native_linear(a, weight)

    monkeypatch.setattr(sm, "small_m_bf16_linear", linear)
    mm = Mock(wraps=torch.mm)
    forget_inputs = []

    def checked_linear(a, weight, bias=None):
        if weight is attn.f_b_proj.weight:
            forget_inputs.append(a)
        return native_linear(a, weight, bias)

    monkeypatch.setattr(torch, "mm", mm)
    monkeypatch.setattr(F, "linear", checked_linear)
    got = _kda_project(attn, x, decode=True, return_mixed_qkv=True)
    for actual, ref in zip(got[:6], expected):
        torch.testing.assert_close(actual, ref)
    q, k, v, _, _, _, mixed = got
    assert mixed.shape == (rows, 18)
    assert mixed.untyped_storage().data_ptr() == q.untyped_storage().data_ptr()
    assert torch.equal(mixed, torch.cat((q, k, v), -1))
    fused = attn._kda_decode_fused_weight
    main_rows = attn._kda_decode_main_rows
    if small:
        aux_lookup.assert_called_once_with(x)
        mm.assert_not_called()
        assert len(calls) == (2 if bias else 3)
        main_x, main_w = calls[0]
        assert main_x is x
        assert main_w.shape == (main_rows, 5)
        assert main_w.data_ptr() == fused.data_ptr()
        assert main_w.is_contiguous()
        assert calls[1][0] is x and calls[1][1] is attn.f_a_proj.weight
        if bias:
            assert len(forget_inputs) == 1
            f_a = forget_inputs[0]
        else:
            assert not forget_inputs
            f_a, f_b_weight = calls[2]
            assert f_b_weight is attn.f_b_proj.weight
        torch.testing.assert_close(
            f_a, native_linear(x, attn.f_a_proj.weight)
        )
    else:
        aux_lookup.assert_not_called()
        assert len(calls) == 1
        assert calls[0][0] is x and calls[0][1] is fused
        if bias:
            mm.assert_not_called()
            assert len(forget_inputs) == 1
            f_a = forget_inputs[0]
        else:
            mm.assert_called_once()
            f_a, weight_t = mm.call_args.args
            assert weight_t.stride() == attn.f_b_proj.weight.t().stride()
            assert weight_t.data_ptr() == attn.f_b_proj.weight.data_ptr()
        assert f_a.ndim == 2 and f_a.stride(1) == 1
        assert f_a.stride(0) == fused.shape[0]
        assert (
            f_a.untyped_storage().data_ptr()
            == mixed.untyped_storage().data_ptr()
        )
        assert f_a.storage_offset() == main_rows


@pytest.mark.parametrize("capturing", [False, True])
def test_kda_small_batch_decode_stream_fork_join_order(monkeypatch, capturing):
    from batchgen.ops.gemm import small_m_bf16 as sm
    from batchgen.models.moonshotai.kimi_linear import (
        serving_modules as serving,
    )

    torch.manual_seed(3)
    attn = _AttentionStub()
    x = torch.randn(4, 5)
    expected = _kda_project(attn, x)
    assert fuse_kda_decode_projections(attn)

    events = []
    main = SimpleNamespace(
        wait_stream=lambda s: events.append(("main_waits", s))
    )
    aux = SimpleNamespace(
        wait_stream=lambda s: events.append(("aux_waits", s))
    )
    monkeypatch.setattr(serving, "_kda_aux_stream", lambda ref: aux)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: main)
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: capturing
    )

    @contextlib.contextmanager
    def stream_ctx(stream):
        events.append(("enter", stream))
        try:
            yield
        finally:
            events.append(("exit", stream))

    monkeypatch.setattr(torch.cuda, "stream", stream_ctx)
    recorded = []

    def record_stream(self, stream):
        recorded.append(self)
        events.append(("record", stream))

    monkeypatch.setattr(torch.Tensor, "record_stream", record_stream)
    native_linear = F.linear

    def linear(a, weight):
        events.append(("gemm", tuple(weight.shape)))
        return native_linear(a, weight)

    monkeypatch.setattr(sm, "small_m_bf16_linear", linear)

    got = _kda_project(attn, x, decode=True)
    for actual, ref in zip(got, expected):
        torch.testing.assert_close(actual, ref)

    # Fork: aux waits for the shared input on main, runs the forget-gate
    # chain, main runs its own GEMM concurrently, then joins on aux; the
    # cross-stream tensor records its consuming stream only outside capture.
    want = [
        ("aux_waits", main),
        ("enter", aux),
        ("gemm", (2, 5)),   # f_a from the shared input, on aux
        ("gemm", (6, 2)),   # dependent f_b, on aux
        ("exit", aux),
        ("gemm", (32, 5)),  # main GEMM without the slab's f_a tail
        ("main_waits", aux),
    ]
    if not capturing:
        want.append(("record", main))
    assert events == want
    if capturing:
        assert not recorded
    else:
        assert len(recorded) == 1
        assert (
            recorded[0].untyped_storage().data_ptr()
            == got[3].untyped_storage().data_ptr()
        )


def test_kda_aux_stream_uses_default_priority_and_is_cached(monkeypatch):
    from unittest.mock import Mock

    from batchgen.models.moonshotai.kimi_linear import (
        serving_modules as serving,
    )

    reference = SimpleNamespace(is_cuda=True, device=torch.device("cuda", 0))
    stream = Mock()
    create = Mock(return_value=stream)
    monkeypatch.setattr(serving, "_KDA_AUX_STREAMS", {})
    monkeypatch.setattr(torch.cuda, "Stream", create)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert serving._kda_aux_stream(reference) is stream
    assert serving._kda_aux_stream(reference) is stream
    create.assert_called_once_with(device=reference.device)


def test_kda_regime_split_shapes_are_prewarmed(monkeypatch):
    from unittest.mock import Mock

    from batchgen.ops.gemm import small_m_bf16 as sm
    from batchgen.models.moonshotai.kimi_linear import (
        serving_modules as serving,
    )
    from batchgen.models.moonshotai.kimi_linear import triton_prewarm as prewarm

    attn = SimpleNamespace(
        _kda_decode_fused_weight=torch.empty(6288, 7168, device="meta"),
        _kda_decode_main_rows=6160,
        f_a_proj=SimpleNamespace(weight=torch.empty(128, 7168, device="meta")),
        f_b_proj=SimpleNamespace(weight=torch.empty(1536, 128, device="meta")),
    )
    model = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)]))
    monkeypatch.setattr(prewarm, "_PREWARM_DONE", False)
    monkeypatch.setattr(prewarm, "get_recorder", lambda: SimpleNamespace(install=lambda: False))
    monkeypatch.setattr(prewarm, "build_prewarm_entries", lambda *args, **kwargs: [])
    monkeypatch.setattr(prewarm, "run_prewarm", Mock())
    monkeypatch.setattr(prewarm, "_clear_plan_caches", lambda: None)
    monkeypatch.setattr(serving, "log_kda_fused_decode_startup_coverage", Mock())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(sm, "small_m_bf16_available", lambda device=None: True)
    warmed = Mock(return_value=1)
    monkeypatch.setattr(sm, "prewarm_small_m_bf16", warmed)
    assert prewarm.prewarm_k3_triton_kernels(
        model, SimpleNamespace(), decode_buckets=[1, 2, 8, 16, 32, 33, 64, 65, 256, 512]
    )
    shapes = set(warmed.call_args.args[0])
    # Split buckets warm the main slab, f_a and f_b. Serial buckets only
    # dispatch the whole slab through the small-M backend.
    assert KDA_DECODE_SMALL_BATCH_ROWS == 64
    small_buckets = (1, 2, 8, 16, 32, 33, 64)
    expected = {(m, 6160, 7168) for m in small_buckets}
    expected |= {(m, 128, 7168) for m in small_buckets}
    expected |= {(m, 1536, 128) for m in small_buckets}
    expected |= {(m, 6288, 7168) for m in (65, 256)}
    assert shapes == expected
