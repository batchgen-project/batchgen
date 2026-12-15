"""CPU contract tests for the Blackwell FlashInfer attention adapters."""

import pytest
import torch

from batchgen.ops.attention.gqa import flashinfer_gqa as fi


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
    from batchgen.ops.attention.gqa import gqa_prefill_fa, gqa_decode_fa, gqa_extend_fa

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
    module = importlib.import_module('batchgen.ops.attention.gqa.fa_' + phase)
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
    from batchgen.ops.attention.mla.flashinfer_decode import prepare_mla_decode
    from batchgen.ops.attention.mla.paged_decode import mla_paged_decode
    from batchgen.ops.attention.mla import paged_decode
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


def test_graph_dense_prefix_selection_is_device_only(monkeypatch):
    from batchgen.ops.attention.mla.sparse_dispatch import dense_token_rows
    table = torch.tensor([[3, 7], [-1, -1]], dtype=torch.int32)
    lengths = torch.tensor([5, 0], dtype=torch.int32)
    with monkeypatch.context() as m:
        _forbid_host_reads(m)
        rows, valid = dense_token_rows(table, lengths, 4, 128)
    torch.testing.assert_close(rows[0, :5], torch.tensor([12, 13, 14, 15, 28], dtype=torch.int32))
    assert (rows[0, 5:] == -1).all() and (rows[1] == -1).all()
    torch.testing.assert_close(valid, lengths)
