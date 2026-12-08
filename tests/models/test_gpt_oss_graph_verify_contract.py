"""CPU execution of EP sizing and Blackwell grouped graph contracts.

Only CUDA collectives and grouped GEMM are substituted. No GPU is initialized.
"""
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from tests.triton_cpu_stub import install_triton_cpu_stub
install_triton_cpu_stub()
from batchgen.models.openai.gpt_oss_120b import model as modeling
from batchgen.models.openai.gpt_oss_120b.Parallel_Strategy_Manager import GptOssParallelStrategyManager
from batchgen.models.openai.gpt_oss_120b.planner import gpt_oss_verify_token_capacity
from batchgen.models.openai.gpt_oss_120b.cuda_graph_segments import (
    GroupedBF16MoESegment, SharedMoEBufferPool,
)
from batchgen.models.spec_verify_contexts import bind_serving_spec_counts


@contextmanager
def no_host_reads(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("device-dependent output shape or host synchronization")
    with monkeypatch.context() as m:
        for name in ('item', 'tolist', 'cpu', 'numpy', '__int__', '__bool__', 'nonzero'):
            m.setattr(torch.Tensor, name, forbidden)
        m.setattr(torch, 'bincount', forbidden)
        m.setattr(torch.cuda, 'synchronize', forbidden)
        yield


class CPUCollectives:
    def __init__(self, world):
        self.world, self.calls = world, []

    def change_state(self, **kwargs):
        return nullcontext()

    def all_gather(self, output, inputs, *, stream):
        self.calls.append(('gather', inputs.shape, stream))
        output.copy_(inputs.repeat(self.world, 1))

    def all_reduce(self, inputs, *, op, stream):
        self.calls.append(('reduce', inputs.shape, stream))


@pytest.fixture
def cpu_backend(monkeypatch):
    monkeypatch.setattr(torch.cuda, '_lazy_init', lambda: pytest.fail('CUDA forbidden'))
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda *a: 'compute')
    monkeypatch.setattr(torch.cuda, 'default_stream', lambda *a: pytest.fail('must use compute stream'))
    monkeypatch.setattr(modeling, '_HAS_CUDA_ROUTING', False)
    integer = torch.Tensor.__int__
    def grouped_mm(inputs, weight, *, offs):
        # This CPU-only kernel substitute intentionally poisons unwritten rows.
        assert inputs.dtype == weight.dtype == torch.bfloat16
        assert inputs.is_contiguous() and weight.is_contiguous()
        assert offs.dtype == torch.int32 and offs.is_contiguous()
        output = torch.full((inputs.shape[0], weight.shape[-1]), float('nan'), dtype=inputs.dtype)
        start = 0
        for expert in range(weight.shape[0]):
            end = integer(offs[expert])
            output[start:end] = inputs[start:end] @ weight[expert]
            start = end
        return output
    monkeypatch.setattr(torch, '_grouped_mm', grouped_mm)


def moe(world=8, rank=0):
    cfg = NS(num_experts_per_tok=2, hidden_size=8, intermediate_size=16,
             swiglu_limit=7.0, num_local_experts=8)
    obj = modeling.GptOssMoEDecode(cfg)
    obj.ep_enabled = True
    obj.device = torch.device('cpu')
    obj.rank, obj.world_size = rank, world
    obj.comm = CPUCollectives(world)
    obj.expert_start = 2
    obj.persistent_expert_indices = [2, 3]
    obj.num_local_experts = 2
    obj.router.bfloat16()
    for name, shape in (('gate', (2, 8, 16)), ('up', (2, 8, 16)), ('down', (2, 16, 8))):
        setattr(obj, '_bf16_' + name + '_w_t', torch.randn(shape).bfloat16() / 8)
        setattr(obj, '_bf16_' + name + '_b', torch.randn((2, shape[-1])).bfloat16() / 8)
    return obj


@pytest.mark.parametrize('k', [0, 3, 9])
@pytest.mark.parametrize('local_rows', [0, 1, 5])
def test_manager_binds_flat_verify_tokens_without_reallocation(k, local_rows, monkeypatch, cpu_backend):
    layer = moe()
    capacity = gpt_oss_verify_token_capacity(5, k)
    layer.init_num_tokens(capacity)
    manager = object.__new__(GptOssParallelStrategyManager)
    manager.model_config = NS(num_hidden_layers=1)
    manager.model = NS(model=NS(layers=[NS(mlp=layer)]))
    storages = [layer._all_tokens_storage, layer._padded_hidden_storage, layer._global_results_storage]
    pointers = [x.data_ptr() for x in storages]
    resident_bytes = sum(x.numel() * x.element_size() for x in storages)
    assert resident_bytes == capacity * 8 * 2 * (2 * 8 + 1)
    for width in (k + 1, 1, k + 1):
        counts = (5 * width, local_rows * width, 0, 0, 0, 0, 0, 0)
        inputs = torch.randn(local_rows, width, 8).bfloat16()
        with no_host_reads(monkeypatch):
            bind_serving_spec_counts(model_name='openai/gpt-oss-120b', manager=manager,
                                     counts=counts, device='cpu')
            output = layer(inputs)
        assert output.shape == inputs.shape
        assert layer.num_tokens_per_rank == max(counts)
        assert [x.data_ptr() for x in storages] == pointers
        assert torch.isfinite(output).all()
    with pytest.raises(ValueError, match='exceeds startup capacity'):
        manager.set_num_tokens_per_rank(capacity + 1)
    with pytest.raises(RuntimeError, match='fixed'):
        layer.init_num_tokens(capacity)


@pytest.mark.parametrize('rows,k', [(0, 0), (-1, 3), (2, -1), (True, 9), (2, 1.5)])
def test_capacity_refuses_invalid_geometry(rows, k):
    with pytest.raises(ValueError):
        gpt_oss_verify_token_capacity(rows, k)


@pytest.mark.parametrize('all_nonlocal', [False, True])
def test_grouped_bf16_matches_independent_experts_and_masks_nan_tail(monkeypatch, cpu_backend, all_nonlocal):
    torch.manual_seed(17)
    layer = moe()
    x = torch.randn(3, 8).bfloat16()
    indices = torch.tensor([[2, 0], [3, 7], [2, 3]])
    if all_nonlocal:
        indices.fill_(7)
    weights = torch.tensor([[0.25, 0.75], [0.75, 0.25], [0.5, 0.5]])
    expected = torch.zeros_like(x)
    for row in range(3):
        for slot in range(2):
            expert = int(indices[row, slot]) - 2
            if not 0 <= expert < 2:
                continue
            gate = x[row:row+1] @ layer._bf16_gate_w_t[expert] + layer._bf16_gate_b[expert]
            up = x[row:row+1] @ layer._bf16_up_w_t[expert] + layer._bf16_up_b[expert]
            gate = gate.clamp(max=7)
            up = up.clamp(min=-7, max=7)
            intermediate = gate * torch.sigmoid(gate * 1.702) * (up + 1)
            down = intermediate @ layer._bf16_down_w_t[expert] + layer._bf16_down_b[expert]
            expected[row] += (down * weights[row, slot]).squeeze(0)
    with no_host_reads(monkeypatch):
        output = layer._grouped_forward_bf16(x, indices, weights, 2, 2)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.parametrize('compute_only', [False, True])
def test_blackwell_segment_matches_eager_and_reuses_pool(monkeypatch, cpu_backend, compute_only):
    layer = moe(rank=3)
    pool = SharedMoEBufferPool(8, 8, 8, 2, 2, 16, torch.device('cpu'), use_wgmma=False)
    # Constructing descriptors or the Hopper gate would make this test fail.
    import batchgen.moe.routing as routing
    import batchgen.moe.fused_wgmma_grouped as wgmma
    monkeypatch.setattr(routing, 'FusedGateContext', lambda *a, **kw: pytest.fail('SM90 gate'))
    monkeypatch.setattr(wgmma, 'create_tma_descriptor', lambda *a: pytest.fail('SM90 descriptor'))
    pool.setup([2, 4])
    segment = GroupedBF16MoESegment(layer, pool, layer.comm, 8, 3, 'cpu', compute_only=compute_only)
    layer.init_num_tokens(4)
    pointers = {name: value.data_ptr() for name, value in pool._base.items()}
    for batch in (4, 2, 4):
        segment.setup_static_buffers(batch)
        layer.set_num_tokens_per_rank(batch)
        inputs = torch.randn(batch, 8).bfloat16()
        with no_host_reads(monkeypatch):
            expected = layer._forward_ep(inputs).clone()
            actual = segment.forward(padded=inputs) if compute_only else segment.forward(inputs)
        actual = actual['moe_output']
        if compute_only:
            actual = actual[3 * batch:4 * batch]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert {name: value.data_ptr() for name, value in pool._base.items()} == pointers
        assert pool.get(batch)[1] == {}
    assert all(call[-1] == 'compute' for call in layer.comm.calls)


def test_sm103_never_selects_qkv_wgmma(monkeypatch):
    from batchgen.attention.fused_kernels import qkv_wgmma
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda *a: (10, 3))
    monkeypatch.setattr(qkv_wgmma, '_qkv_wgmma_available', None)
    monkeypatch.setattr(qkv_wgmma, '_get_module', lambda: pytest.fail('must not load SM90 kernels'))
    assert not qkv_wgmma.is_qkv_wgmma_available()


@pytest.mark.parametrize('whole_model', [False, True])
def test_adapter_builds_blackwell_pool_and_both_graph_modes(cpu_backend, monkeypatch, whole_model):
    from tests.models.test_gpt_oss_spec_seam import wrapper
    from batchgen.cuda_graph.graph_manager import BatchSizeBucketing
    from batchgen.models.openai.gpt_oss_120b.cuda_graph_adapter import GptOssCudaGraphAdapter
    import batchgen.attention.fused_kernels as fused
    monkeypatch.setattr(fused, 'is_qkv_wgmma_available', lambda: False)
    mlp = moe()
    cfg = NS(hidden_size=8, num_hidden_layers=1, vocab_size=23, max_position_embeddings=128)
    layer = NS(mlp=mlp, self_attn=wrapper(hidden_size=8), hidden_size=8,
               input_layernorm=modeling.RMSNorm(8), post_attention_layernorm=modeling.RMSNorm(8))
    model = NS(model=NS(layers=[layer]), config=cfg, vocab_size=23)
    adapter = GptOssCudaGraphAdapter(model_config=cfg, engine_config=NS(), world_size=8,
                                   rank=0, use_whole_model=whole_model)
    bundle = adapter.build_segments(model=model, bucketing=BatchSizeBucketing([2, 4]),
        gpu_kv_manager=NS(config=NS(page_size_tokens=64)), world_size=8, rank=0,
        device=torch.device('cpu'), max_seqlen_cap=128)
    assert isinstance(layer._moe_segment, GroupedBF16MoESegment)
    pool = bundle.shared_resources['moe_pool']
    assert not pool.use_wgmma
    assert set(pool._base) == {'padded', 'all_tokens', 'moe_output', 'local_output'}
    if whole_model:
        assert isinstance(bundle.whole_model.moe_segments[0], GroupedBF16MoESegment)
    else:
        assert isinstance(bundle.moe['layer_0_moe'], GroupedBF16MoESegment)
        assert bundle.moe['layer_0_moe'].compute_only


def test_sm103_missing_bf16_experts_fails_before_wgmma_setup(monkeypatch, cpu_backend):
    from batchgen.cuda_graph.graph_manager import BatchSizeBucketing
    from batchgen.models.openai.gpt_oss_120b.cuda_graph_adapter import GptOssCudaGraphAdapter
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda *a: (10, 3))
    monkeypatch.setattr(SharedMoEBufferPool, 'setup', lambda *a: pytest.fail('must not build WGMMA pool'))
    mlp = moe()
    mlp._bf16_gate_w_t = None
    cfg = NS(max_position_embeddings=128, num_hidden_layers=1)
    model = NS(config=cfg, model=NS(layers=[NS(mlp=mlp)]))
    adapter = GptOssCudaGraphAdapter(model_config=cfg, engine_config=NS(), world_size=8, rank=0)
    with pytest.raises(ValueError, match='require prepared BF16 experts'):
        adapter.build_segments(model=model, bucketing=BatchSizeBucketing([2, 4]),
            gpu_kv_manager=NS(config=NS(page_size_tokens=64)), world_size=8, rank=0,
            device=torch.device('cuda'), max_seqlen_cap=128)


@pytest.mark.parametrize('kind', ['input_dtype', 'weight_shape', 'weight_stride', 'routes'])
def test_grouped_contract_rejects_mismatched_operands(cpu_backend, kind):
    layer = moe()
    x = torch.ones(2, 8, dtype=torch.bfloat16)
    indices = torch.zeros(2, 2, dtype=torch.int64)
    weights = torch.ones(2, 2)
    if kind == 'input_dtype':
        x = x.float()
    elif kind == 'weight_shape':
        layer._bf16_down_w_t = layer._bf16_down_w_t[:1]
    elif kind == 'weight_stride':
        layer._bf16_gate_w_t = layer._bf16_gate_w_t.transpose(1, 2).contiguous().transpose(1, 2)
    else:
        indices = indices[:1]
    with pytest.raises(ValueError, match='Grouped BF16'):
        layer._grouped_forward_bf16(x, indices, weights, 2, 2)


@pytest.mark.parametrize('flag', ['BATCHGEN_DEBUG_DECODE', 'BATCHGEN_DEBUG_HIDDEN',
                                  'BATCHGEN_DEBUG_LAYER', 'BATCHGEN_DEBUG_LOGITS'])
def test_legacy_sync_debug_flags_are_refused_before_model_allocation(monkeypatch, flag):
    monkeypatch.setenv(flag, '1')
    with pytest.raises(ValueError, match=flag):
        modeling.GptOss(NS())
