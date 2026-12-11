"""CPU contract tests for the Blackwell FlashInfer attention adapters."""

import pytest
import torch

from batchgen.attention.gqa import flashinfer_gqa as fi


@pytest.mark.parametrize("capability, expected", [((10, 3), True), ((10, 0), True), ((9, 0), False)])
def test_capability_dispatch(monkeypatch, capability, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: capability)
    assert fi.is_blackwell() is expected


def test_cpu_does_not_query_cuda_capability(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def unexpected():
        pytest.fail("CPU import must not initialize CUDA")

    monkeypatch.setattr(torch.cuda, "get_device_capability", unexpected)
    assert not fi.is_blackwell()


def test_workspace_is_owned_by_each_wrapper(monkeypatch):
    allocations = []

    def allocate(size, *, dtype, device):
        allocations.append((size, dtype, device))
        return object()

    monkeypatch.setattr(torch, "empty", allocate)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    first = fi.workspace(torch.device("cuda:0"))
    assert fi.workspace(torch.device("cuda:0")) is not first
    second = fi.workspace(torch.device("cuda"))
    assert second is not first
    assert fi.workspace(torch.device("cuda:1")) is not second
    assert allocations == [
        (128 * 1024 * 1024, torch.uint8, torch.device("cuda:0")),
        (128 * 1024 * 1024, torch.uint8, torch.device("cuda:0")),
        (128 * 1024 * 1024, torch.uint8, torch.device("cuda:1")),
        (128 * 1024 * 1024, torch.uint8, torch.device("cuda:1")),
    ]


def test_paged_metadata_handles_partial_full_and_empty_rows_without_host_reads(monkeypatch):
    table = torch.tensor([[4, 2, -1], [-1, -1, -1], [3, 6, 5]], dtype=torch.int32)
    lengths = torch.tensor([5, 0, 12], dtype=torch.int32)

    def forbidden(*args, **kwargs):
        pytest.fail("attention metadata must not read a device scalar or use dynamic compaction")

    with monkeypatch.context() as m:
        for name in ("item", "tolist", "cpu", "numpy", "__int__", "__bool__", "nonzero"):
            m.setattr(torch.Tensor, name, forbidden)
        m.setattr(torch.cuda, "synchronize", forbidden)
        m.setattr(torch, "nonzero", forbidden)
        indptr, indices, last_len = fi._paged_kv_metadata(table, lengths, 4)
    torch.testing.assert_close(indptr, torch.tensor([0, 2, 3, 6], dtype=torch.int32))
    torch.testing.assert_close(indices, torch.tensor([4, 2, 0, 3, 6, 5, 0, 0, 0], dtype=torch.int32))
    torch.testing.assert_close(last_len, torch.tensor([1, 1, 4], dtype=torch.int32))


def test_paged_metadata_accepts_strided_page_table():
    table = torch.tensor([[2, 99, 1, 99], [3, 99, -1, 99]], dtype=torch.int32)[:, ::2]
    lengths = torch.tensor([8, 1], dtype=torch.int32)
    indptr, indices, last_len = fi._paged_kv_metadata(table, lengths, 4)
    torch.testing.assert_close(indptr, torch.tensor([0, 2, 3], dtype=torch.int32))
    torch.testing.assert_close(indices, torch.tensor([2, 1, 3, 0], dtype=torch.int32))
    torch.testing.assert_close(last_len, torch.tensor([4, 1], dtype=torch.int32))


@pytest.mark.parametrize("window, expected", [(None, -1), (-1, -1), (0, -1), (1, 0), (128, 127)])
def test_window_left(window, expected):
    assert fi._window_left(window) == expected


@pytest.fixture
def flashinfer_mock(monkeypatch):
    import sys
    from types import SimpleNamespace

    wrappers = []

    class Wrapper:
        def __init__(self, ws, **kwargs):
            self.workspace = ws
            # FlashInfer owns these per wrapper; emulate planning writes so
            # later plans cannot silently clobber an earlier window/bucket.
            self._int_workspace_buffer = torch.empty(1, dtype=torch.int32)
            self._pin_memory_int_workspace_buffer = torch.empty(1, dtype=torch.int32)
            self.options = kwargs
            self.plans = []
            self.runs = []
            wrappers.append(self)

        def plan(self, *args, **kwargs):
            assert all(x.device.type == 'cpu' for x in args if isinstance(x, torch.Tensor))
            self.plans.append((args, kwargs))
            self.marker = len(wrappers) % 255
            self.workspace[0] = self.marker
            self._int_workspace_buffer[0] = self.marker
            self._pin_memory_int_workspace_buffer[0] = self.marker
            self.value_dim = kwargs.get('head_dim_vo', args[-2] if len(args) == 8 else args[-1])

        def run(self, q, k, v=None, *, return_lse):
            self.runs.append((q, k, v, return_lse))
            out = q.new_full((*q.shape[:-1], self.value_dim), 2.0)
            lse = torch.arange(q.shape[0] * q.shape[1], dtype=torch.float32).reshape(q.shape[:2]) / 4
            return (out, lse) if return_lse else out

    monkeypatch.setitem(sys.modules, 'flashinfer', SimpleNamespace(
        __version__='0.7.1',
        BatchPrefillWithRaggedKVCacheWrapper=Wrapper,
        BatchPrefillWithPagedKVCacheWrapper=Wrapper,
    ))
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda: (10, 3))
    return wrappers


def _forbid_host_reads(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('host read or planning in attention hot path')
    for name in ('item', 'tolist', 'cpu', 'numpy', '__int__', '__bool__', 'nonzero'):
        monkeypatch.setattr(torch.Tensor, name, forbidden)
    monkeypatch.setattr(torch.cuda, 'synchronize', forbidden)
    return forbidden


@pytest.mark.parametrize('phase', ['prefill', 'decode', 'extend'])
@pytest.mark.parametrize('window', [None, 128])
@pytest.mark.parametrize('use_sinks', [False, True])
def test_prepared_dispatch_lse_sinks_and_empty_rows(monkeypatch, flashinfer_mock, phase, window, use_sinks):
    import math
    from batchgen.attention.gqa import gqa_prefill_fa, gqa_decode_fa, gqa_extend_fa

    cu = torch.tensor([0, 2, 4], dtype=torch.int32)
    lengths = torch.tensor([5, 0], dtype=torch.int32)
    table = torch.tensor([[1, 2], [-1, -1]], dtype=torch.int32)
    common = dict(num_q_heads=4, num_kv_heads=2, dtype=torch.float32, device='cpu',
                  softmax_scale=0.25, sliding_window=window)
    if phase == 'prefill':
        plan = fi.prepare_ragged(cu, torch.tensor([0, 5, 5], dtype=torch.int32), head_dim_qk=8, **common)
        k = torch.zeros(5, 2, 8)
    else:
        plan = fi.prepare_paged(cu, table, lengths, page_size=4, head_dim=8, **common)
        k = torch.zeros(3, 4, 2, 8)
    # Last dimension contiguous, other strides deliberately non-contiguous.
    q = torch.zeros(4, 8, 8)[:, ::2]
    v = torch.zeros_like(k)
    sinks = torch.tensor([-1., 0., 1., 2.]) if use_sinks else None
    kwargs = dict(sinks=sinks, softmax_scale=0.25, sliding_window=window, flashinfer_plan=plan)
    with monkeypatch.context() as m:
        forbidden = _forbid_host_reads(m)
        m.setattr(plan.wrapper, 'plan', forbidden)
        if phase == 'prefill':
            out, lse = gqa_prefill_fa(q, k, v, cu, cu, 2, 5, **kwargs)
        elif phase == 'decode':
            out, lse = gqa_decode_fa(q.reshape(2, 2, 4, 8), k, v, lengths, table, **kwargs)
        else:
            out, lse = gqa_extend_fa(q=q, k_cache=k, v_cache=v, cache_seqlens=lengths,
                page_table=table, cu_seqlens_q=cu, max_seqlen_q=2, **kwargs)
    expected = torch.full((4, 4, 8), 2.)
    lse_rows = torch.arange(16).reshape(4, 4) / 4 * math.log(2.)
    if use_sinks:
        expected *= torch.sigmoid(lse_rows - sinks)[..., None]
        lse_rows[2:] = -torch.inf
        expected_lse = lse_rows.reshape(2, 2, 4).transpose(1, 2) if phase == 'decode' else lse_rows.T
        torch.testing.assert_close(lse, expected_lse)
        assert lse.is_contiguous()
    else:
        assert lse is None
    expected[2:] = 0
    torch.testing.assert_close(out.reshape(4, 4, 8), expected)
    args, planned = plan.wrapper.plans[0]
    assert planned['causal'] is True
    assert planned['window_left'] == (-1 if window is None else 127)
    assert planned['q_data_type'] == planned['kv_data_type'] == q.dtype
    assert plan.wrapper.options['kv_layout'] == 'NHD'
    assert len(plan.wrapper.plans) == len(plan.wrapper.runs) == 1


def test_replanning_reuses_workspace_and_refreshes_query_rows(flashinfer_mock):
    args = dict(num_q_heads=4, num_kv_heads=2, head_dim=8, page_size=4, dtype=torch.float32, device='cpu')
    table = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    plan = fi.prepare_paged(torch.tensor([0, 1, 4]), table, torch.tensor([8, 4]), **args)
    pointers = [x.data_ptr() for x in plan.metadata]
    reused = fi.prepare_paged(torch.tensor([0, 3, 4]), table, torch.tensor([4, 8]), previous=plan, **args)
    assert reused is plan
    torch.testing.assert_close(plan.query_rows, torch.tensor([0, 0, 0, 1]))
    plan.refresh_paged(table, torch.tensor([0, 5]))
    assert pointers == [x.data_ptr() for x in plan.metadata]
    torch.testing.assert_close(plan.valid_queries, torch.tensor([False, False, False, True]))
    other = fi.prepare_paged(torch.tensor([0, 1, 4]), table, torch.tensor([8, 4]), sliding_window=128, **args)
    assert plan.wrapper.workspace is not other.wrapper.workspace
    assert plan.wrapper.workspace.numel() == 128 * 1024 * 1024
    assert plan.wrapper.options['use_cuda_graph']
    assert plan.wrapper.plans[-1][1]['disable_split_kv']


def test_missing_or_incompatible_plan_fails_before_run(flashinfer_mock):
    q = torch.zeros(2, 4, 8)
    k = torch.zeros(2, 2, 8)
    with pytest.raises(ValueError, match='requires flashinfer_plan'):
        fi.prefill(q, k, k, flashinfer_plan=None)
    plan = fi.prepare_ragged(torch.tensor([0, 2]), torch.tensor([0, 2]),
        num_q_heads=4, num_kv_heads=2, head_dim_qk=8, dtype=q.dtype, device=q.device)
    with pytest.raises(ValueError, match='does not match'):
        fi.prefill(q, k, k, flashinfer_plan=plan, sliding_window=128)
    assert not plan.wrapper.runs


def test_planning_rejects_device_metadata_and_graph_capture(monkeypatch, flashinfer_mock):
    args = dict(num_q_heads=4, num_kv_heads=2, head_dim_qk=8, dtype=torch.float32, device='cpu')
    with pytest.raises(ValueError, match='CPU metadata'):
        fi.prepare_ragged(torch.empty(2, dtype=torch.int32, device='meta'), torch.tensor([0, 2]), **args)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: True)
    args['device'] = 'cuda:0'
    with pytest.raises(RuntimeError, match='precede CUDA graph capture'):
        fi.prepare_ragged(torch.tensor([0, 2]), torch.tensor([0, 2]), **args)


@pytest.mark.parametrize('phase', ['prefill', 'decode', 'extend'])
def test_hopper_retains_fa_dispatch(monkeypatch, phase):
    import importlib
    module = importlib.import_module('batchgen.attention.gqa.fa_' + phase)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda: (9, 0))
    q = torch.zeros(2, 4, 8)
    k = torch.zeros(2, 2, 8)
    calls = []
    def fa(*args, **kwargs):
        calls.append(kwargs)
        return q
    monkeypatch.setattr(module, '_USE_FA3', True)
    if phase == 'prefill':
        monkeypatch.setattr(module, '_flash_varlen_func', fa)
        monkeypatch.setattr(module, '_flash_attn_forward', lambda *args, **kwargs: (fa(*args, **kwargs), None))
        out, _ = module.gqa_prefill_fa(q, k, k, torch.tensor([0, 2]), torch.tensor([0, 2]), 2, 2)
    else:
        monkeypatch.setattr(module, '_flash_with_kvcache', fa)
        kwargs = dict(q=q, k_cache=k, v_cache=k, cache_seqlens=torch.tensor([2]), sliding_window=128)
        if phase == 'decode':
            out, _ = module.gqa_decode_fa(block_table=torch.tensor([[0]]), **kwargs)
        else:
            out, _ = module.gqa_extend_fa(page_table=torch.tensor([[0]]), cu_seqlens_q=torch.tensor([0, 2]), max_seqlen_q=2, **kwargs)
    assert out is q
    assert calls[0]['causal'] is True


def test_hy4_dense_prefill_asymmetric_heads_and_natural_lse(monkeypatch, flashinfer_mock):
    import math
    from types import SimpleNamespace
    from batchgen.models.hy.hy_v4 import serving_attn

    module = SimpleNamespace(num_heads=2, config=SimpleNamespace(kv_lora_rank=8),
        qk_rope_head_dim=64, qk_nope_head_dim=128, v_head_dim=128,
        softmax_scale=0.125, kv_b_proj=torch.nn.Linear(8, 2 * 256, bias=False))
    cu = torch.tensor([0, 2, 3], dtype=torch.int32)
    plan = fi.prepare_ragged(cu, cu, num_q_heads=2, num_kv_heads=2,
        head_dim_qk=192, head_dim_vo=128, dtype=torch.float32, device='cpu', softmax_scale=0.125)
    seen = []
    def finish(module, out, lse, hidden):
        seen.append((out, lse))
        return out
    monkeypatch.setattr(serving_attn, 'finish_dense_with_sink', finish)
    with monkeypatch.context() as m:
        _forbid_host_reads(m)
        out = serving_attn.prefill_dense_varlen_mla(module, torch.zeros(3, 8),
            torch.zeros(3, 2, 128), torch.zeros(3, 2, 64), torch.zeros(3, 72), cu, 2,
            flashinfer_plan=plan)
    assert out.shape == (3, 2, 128)
    q, k, v, want_lse = plan.wrapper.runs[0]
    assert q.shape[-1] == k.shape[-1] == 192 and v.shape[-1] == 128
    assert want_lse
    torch.testing.assert_close(seen[0][1], (torch.arange(6).reshape(3, 2) / 4 * math.log(2)).T.contiguous())


@pytest.fixture
def model_planning(monkeypatch, flashinfer_mock):
    from types import SimpleNamespace
    from batchgen.models import attention_plans as ap
    from batchgen.models.wrappers import phase_state

    class Attention:
        def __init__(self, window):
            self.sliding_window = window
            self.num_heads, self.num_kv_heads, self.head_dim, self.scale = 4, 2, 8, 0.25
        @classmethod
        def current_phase_state(cls):
            return phase_state.get_phase_state(cls)
        @classmethod
        def bind_step_state(cls, **fields):
            phase_state.bind_step(cls, **fields)
    model = SimpleNamespace(layers=[SimpleNamespace(self_attn=Attention(128 if i % 2 == 0 else None)) for i in range(36)])
    ps = Attention.current_phase_state()
    table = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32)
    manager = SimpleNamespace(config=SimpleNamespace(page_size_tokens=4),
                              export_cpu_page_table=lambda ids: table,
                              get_active_page_table=lambda ids: table)
    ps.gpu_paged_kv_manager = manager
    ps.cur_batch = [8, 9]
    return ap, model, ps, manager


def test_model_prepares_two_plans_before_decode_and_verify_layers(model_planning, flashinfer_mock):
    from types import SimpleNamespace
    ap, model, ps, manager = model_planning
    ps.phase = 'decode'
    ps.cache_seqlens_cpu = (5, 0)
    ps.cache_seqlens = torch.tensor([5, 0], dtype=torch.int32)
    ap.prepare_gqa(model, device='cpu', dtype=torch.float32, batch=2, query_length=1)
    assert len(flashinfer_mock) == 2
    assert set(ps.flashinfer_plans) == {None, 128}
    assert sum(len(w.plans) for w in flashinfer_mock) == 2
    previous = ps.flashinfer_plans.copy()
    ps.cache_seqlens_cpu = (6, 0)
    ps.cache_seqlens = torch.tensor([6, 0], dtype=torch.int32)
    ap.prepare_gqa(model, device='cpu', dtype=torch.float32, batch=2, query_length=1)
    assert all(ps.flashinfer_plans[k] is previous[k] for k in previous)
    assert sum(len(w.plans) for w in flashinfer_mock) == 2
    context = SimpleNamespace(primary=manager, view=SimpleNamespace(
        plan=SimpleNamespace(batch_key=(8, 9), ctx_upper=(5, 6), kv_token_budgets=(8, 8)),
        state=SimpleNamespace(cache_seqlens=torch.tensor([4, 5], dtype=torch.int32)),
        write_widths=torch.tensor([2, 0], dtype=torch.int32)))
    ap.prepare_gqa(model, device='cpu', dtype=torch.float32, batch=2, query_length=3, verify_context=context)
    assert sum(len(w.plans) for w in flashinfer_mock) == 4
    for plan in ps.flashinfer_plans.values():
        torch.testing.assert_close(plan.valid_queries, torch.tensor([True, True, True, False, False, False]))
        torch.testing.assert_close(plan.metadata[2], torch.tensor([1, 2, 2, 1, 1, 1], dtype=torch.int32))


@pytest.mark.parametrize('pooled', [False, True])
def test_model_prefill_prepares_once_per_window(model_planning, flashinfer_mock, pooled):
    from types import SimpleNamespace
    ap, model, ps, _ = model_planning
    ps.phase = 'prefill'
    ps.prepack_mode = True
    ps.prepack_seq_lengths = [2, 3]
    if pooled:
        ps.prefill_pool = SimpleNamespace(page_tokens=4)
        ps.prefill_pool_batch = SimpleNamespace(row_bounds=(0, 2, 5),
            page_table_cpu=torch.tensor([[1, 2], [3, 4]], dtype=torch.int32),
            cache_seqlens_cpu=torch.tensor([5, 7], dtype=torch.int32))
    ap.prepare_gqa(model, device='cpu', dtype=torch.float32, batch=1, query_length=5)
    assert len(flashinfer_mock) == 2
    assert all(len(w.plans) == 1 for w in flashinfer_mock)
    assert all(p.kind == ('paged' if pooled else 'ragged') for p in ps.flashinfer_plans.values())


def test_graph_capacity_plans_retained_per_bucket_and_refreshed_without_planning(monkeypatch, model_planning, flashinfer_mock):
    ap, model, _, _ = model_planning
    cache = {}
    args = dict(attentions=[layer.self_attn for layer in model.layers], max_pages=3, page_size=4, device='cpu', cache=cache)
    plans = ap.prepare_decode_graph_plans(batch=2, **args)
    ap.prepare_decode_graph_plans(batch=4, **args)
    assert len(flashinfer_mock) == 4
    assert ap.prepare_decode_graph_plans(batch=2, **args) is plans
    for field in ('workspace', '_int_workspace_buffer', '_pin_memory_int_workspace_buffer'):
        buffers = [getattr(w, field) for w in flashinfer_mock]
        assert len({buffer.data_ptr() for buffer in buffers}) == 4
        for w, buffer in zip(flashinfer_mock, buffers):
            assert buffer.flatten()[0] == w.marker
    addresses = {window: tuple(t.data_ptr() for t in p.metadata) for window, p in plans.items()}
    table = torch.tensor([[2, 3, -1], [-1, -1, -1]], dtype=torch.int32)
    with monkeypatch.context() as m:
        forbidden = _forbid_host_reads(m)
        for plan in plans.values():
            m.setattr(plan.wrapper, 'plan', forbidden)
            plan.refresh_paged(table, torch.tensor([5, 0], dtype=torch.int32))
    for plan in plans.values():
        torch.testing.assert_close(plan.metadata[0], torch.tensor([0, 2, 3], dtype=torch.int32))
        torch.testing.assert_close(plan.valid_queries, torch.tensor([True, False]))
    assert addresses == {window: tuple(t.data_ptr() for t in p.metadata) for window, p in plans.items()}


def test_decode_plan_survives_local_retirement_and_page_crossing(model_planning, flashinfer_mock, monkeypatch):
    ap, model, ps, manager = model_planning
    ps.phase = 'decode'
    manager.export_cpu_page_table = lambda ids: torch.arange(len(ids) * 3, dtype=torch.int32).reshape(len(ids), 3)
    manager.get_active_page_table = manager.export_cpu_page_table
    for rows, length in ((4, 3), (4, 5), (3, 7), (3, 9), (0, 9)):
        ps.cur_batch = tuple(range(rows))
        ps.cache_seqlens_cpu = (length,) * rows
        ps.cache_seqlens = torch.full((rows,), length, dtype=torch.int32)
        before = ps.flashinfer_plans or {}
        ap.prepare_gqa(model, device='cpu', dtype=torch.float32, batch=rows, query_length=1)
        if rows == 0:
            assert ps.flashinfer_plans is before
            continue
        plans = ps.flashinfer_plans
        assert plans[None].wrapper.workspace is not plans[128].wrapper.workspace
        with monkeypatch.context() as m:
            forbidden = _forbid_host_reads(m)
            for window, plan in plans.items():
                m.setattr(plan.wrapper, 'plan', forbidden)
                fi.paged(torch.zeros(rows, 1, 4, 8), torch.zeros(12, 4, 2, 8),
                         torch.zeros(12, 4, 2, 8), flashinfer_plan=plan,
                         softmax_scale=0.25, sliding_window=window)
        for window, plan in plans.items():
            assert len(plan.wrapper.plans) == 1
            if window in before and before[window].signature == plan.signature:
                assert plan is before[window]
    assert len(flashinfer_mock) == 4


def test_cpu_page_table_uses_allocator_order_without_device_reads(monkeypatch):
    from types import SimpleNamespace
    from tests.test_gpu_page_table_stability import GPUPagedKVCacheManager

    states = {9: SimpleNamespace(pages=torch.tensor([4, 1])),
              3: SimpleNamespace(pages=torch.tensor([7]))}
    manager = SimpleNamespace(_ensure_initialized=lambda: None,
        _gpu_page_table_manager=SimpleNamespace(gpu_table=torch.empty(2, 3, device='meta')),
        _get_sequence_state=states.__getitem__)
    with monkeypatch.context() as m:
        _forbid_host_reads(m)
        table = GPUPagedKVCacheManager.export_cpu_page_table(manager, [3, 9])
    assert table.device.type == 'cpu'
    torch.testing.assert_close(table, torch.tensor([[7, -1, -1], [4, 1, -1]], dtype=torch.int32))


@pytest.fixture
def mla_flashinfer_mock(monkeypatch, flashinfer_mock):
    import sys
    from types import SimpleNamespace
    plans = []
    class Wrapper:
        def __init__(self, ws, *, backend):
            assert backend == 'fa2'  # CUTLASS does not expose LSE.
            self.workspace = ws
        def plan(self, *args, **kwargs):
            assert all(x.device.type == 'cpu' for x in args if isinstance(x, torch.Tensor))
            plans.append((args, kwargs))
        def run(self, q, pe, ckv, kpe, *, return_lse):
            assert return_lse and ckv.shape[-1] == 512 and kpe.shape[-1] == 64
            return torch.ones_like(q), torch.ones(q.shape[:2])
    monkeypatch.setitem(sys.modules, 'flashinfer.mla', SimpleNamespace(BatchMLAPagedAttentionWrapper=Wrapper))
    return plans


def test_mla_cpu_plan_reuse_run_only_and_lse(monkeypatch, mla_flashinfer_mock):
    import math
    from batchgen.attention.mla.flashinfer_decode import prepare_mla_decode
    from batchgen.attention.mla.paged_decode import mla_paged_decode
    from batchgen.attention.mla import paged_decode
    monkeypatch.setattr(paged_decode, '_BACKEND', None)
    table = torch.tensor([[1, 2], [-1, -1]], dtype=torch.int32)
    lengths = torch.tensor([65, 0], dtype=torch.int32)
    args = dict(page_size=64, num_heads=8, head_dim_ckv=512, head_dim_kpe=64,
                dtype=torch.bfloat16, device='cpu', softmax_scale=0.125)
    plan = prepare_mla_decode(table, lengths, **args)
    reused = prepare_mla_decode(table, lengths, previous=plan, **args)
    assert reused is plan and len(mla_flashinfer_mock) == 2
    assert plan.wrapper.workspace is reused.wrapper.workspace
    assert plan.wrapper.workspace.numel() == 128 * 1024 * 1024
    q = torch.zeros(2, 1, 8, 576, dtype=torch.bfloat16)
    kv = torch.zeros(3, 64, 1, 576, dtype=torch.bfloat16)
    with monkeypatch.context() as m:
        forbidden = _forbid_host_reads(m)
        m.setattr(plan.wrapper, 'plan', forbidden)
        out, lse = mla_paged_decode(q, kv, table, lengths, 512, 0.125, return_lse=True, flashinfer_plan=plan)
    assert out.shape == (2, 1, 8, 512) and lse.shape == (2, 8, 1)
    torch.testing.assert_close(lse[0], torch.full((8, 1), math.log(2.0)))
    assert not out[1].count_nonzero()
    assert torch.isneginf(lse[1]).all()
    planned, options = mla_flashinfer_mock[0]
    torch.testing.assert_close(planned[3], torch.tensor([65, 1], dtype=torch.int32))
    assert options['causal'] is True


def test_mla_model_plans_before_layer_loop(model_planning, mla_flashinfer_mock):
    from types import SimpleNamespace
    ap, model, ps, _ = model_planning
    ps.phase, ps.max_seqlen = 'decode', 8
    ps.cache_seqlens_cpu = (5, 8)
    attn = model.layers[0].self_attn
    attn.phase_state = ps
    attn.module = SimpleNamespace(num_heads=8, qk_rope_head_dim=64, softmax_scale=0.125,
                                 config=SimpleNamespace(kv_lora_rank=512))
    model.config = SimpleNamespace(index_topk=128)
    ap.prepare_mla_decode(model, device='cpu', dtype=torch.bfloat16)
    assert len(mla_flashinfer_mock) == 1
    assert set(ps.flashinfer_plans) == {'dense_mla_decode'}


def test_graph_dense_prefix_selection_is_device_only(monkeypatch):
    from batchgen.attention.mla.sparse_dispatch import dense_token_rows
    table = torch.tensor([[3, 7], [-1, -1]], dtype=torch.int32)
    lengths = torch.tensor([5, 0], dtype=torch.int32)
    with monkeypatch.context() as m:
        _forbid_host_reads(m)
        rows, valid = dense_token_rows(table, lengths, 4, 128)
    torch.testing.assert_close(rows[0, :5], torch.tensor([12, 13, 14, 15, 28], dtype=torch.int32))
    assert (rows[0, 5:] == -1).all() and (rows[1] == -1).all()
    torch.testing.assert_close(valid, lengths)
