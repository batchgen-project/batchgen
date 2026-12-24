"""CPU regression contract for all pre-GPU audit findings.

Native calls are replaced only at GPU/TP boundaries. Production dimensions are
used for shape and byte accounting, without allocating production-size weights.
"""
from __future__ import annotations

import ast
import importlib.util
import inspect
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from tests.triton_cpu_stub import install_triton_cpu_stub

install_triton_cpu_stub()
from batchgen.models.spec_verify_contexts import (
    NativePagedDraftCache,
    ServingVerifyContexts,
    bind_gpt_verify_context,
    bind_serving_spec_counts,
    capture_prefill_hidden,
)
from batchgen.speculative.algorithms.common import attend
from batchgen.speculative.algorithms.draft_kv import DraftKVCacheStore
from batchgen.worker.spec_serving_stepper import (
    AcceptedHostKVAppend,
    SpecServingControl,
    SpecServingStepper,
)
from batchgen.worker.spec_tap_store import SpecHiddenTapStore
from tests.integration.test_live_serving_worker_spec_wiring import (
    DevicePool,
    HostPool,
    live_runtime,
    retire_step,
    worker_method,
)
from tests.models import test_glm53_spec_seam as glm_model_tests
from tests.models import test_gpt_oss_spec_seam as gpt_model_tests
from tests.models.test_glm53_spec_seam import load_classes, tiny_config
from tests.models.test_gpt_oss_spec_seam import phase, wrapper
from tests.speculative.test_stage5_algorithms import build

gpt_cpu_ops = gpt_model_tests.cpu_ops
glm_model_ns = glm_model_tests.model_ns

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('pre-GPU regressions must not execute CUDA')
    monkeypatch.setattr(torch.cuda, '_lazy_init', forbidden)
    monkeypatch.setattr(torch.cuda, 'synchronize', forbidden)
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize('k', [3, 15])
@pytest.mark.parametrize('wgmma', [False, True])
def test_p0_1_rope_extends_both_projection_paths(monkeypatch, gpt_cpu_ops, k, wgmma):
    obj = wrapper(hidden_size=2880, heads=8, kv_heads=8, head_dim=64)
    obj._use_wgmma = wgmma
    state, _ = phase(monkeypatch, 1, k + 1, kv_heads=8, head_dim=64)
    state.max_seqlen = 64
    rotary = obj.module.rotary_emb
    rotary.cos_cached = rotary.cos_cached[:64]
    rotary.sin_cached = rotary.sin_cached[:64]
    def extend(x, seq_len):
        rotary.cos_cached = torch.arange(seq_len, dtype=x.dtype)[:, None].expand(seq_len, 64)
        rotary.sin_cached = -rotary.cos_cached
        return rotary.cos_cached, rotary.sin_cached
    rotary.forward = extend
    context = NS(primary=state.gpu_paged_kv_manager, write=Mock(),
                 view=NS(state=NS(cache_seqlens=torch.tensor([63], dtype=torch.int32)),
                         plan=NS(ctx_upper=(63,)),
                         write_widths=torch.tensor([k + 1], dtype=torch.int32)))
    with bind_gpt_verify_context(context):
        output = obj._forward_decode(torch.zeros(1, k + 1, 2880, dtype=torch.bfloat16), verify=True)[0]
    assert output.shape == (1, k + 1, 2880)
    assert rotary.cos_cached.shape[0] == 64 + k
    assert gpt_cpu_ops.rope[-1][0].reshape(-1, 64)[:, 0].tolist() == list(range(63, 64 + k))


def test_p0_2_single_pool_binding_receives_list():
    host = HostPool()
    def binding(**kwargs):
        assert type(kwargs['entries']) is list
        return NS(done=lambda: True, result=lambda: None)
    host.async_append_decode_kv_to_host_variable_count_batched_kernel = binding
    AcceptedHostKVAppend(host)(primary_entries=(object(),), auxiliary_entries=())


def test_p0_3_p1_6_kda_prepare_and_cached_interface_after_compaction():
    manager = NS(slots=None, calls=[])
    def prepare(ids):
        manager.calls.append(tuple(ids))
        manager.slots = torch.tensor(list(reversed(ids)), dtype=torch.int32)
        return manager.slots
    manager.prepare_decode_step = prepare
    interface = NS(kda_state_manager=manager, checkpoint_budget_bytes=0)
    get_interface = Mock(return_value=interface)
    model = NS(get_spec_target_interface=get_interface, model=NS(layers=[]))
    ctx = ServingVerifyContexts(model=model, model_name='Kimi-K3.1', primary=DevicePool(3),
                               auxiliary=DevicePool(3), capture=Mock(), max_seqlen=131072, interface=get_interface())
    page_slots = {5: 2, 8: 1, 3: 0}
    for ids in [(5, 8, 3), (3, 5), ()]:
        for pool in (ctx.primary, ctx.auxiliary):
            pool.page_table_slot_index_tensor = torch.tensor([page_slots[i] for i in ids], dtype=torch.int32)
        view = NS(plan=NS(batch_key=ids), write_widths=torch.ones(len(ids), dtype=torch.int32))
        result = ctx.metadata(view, torch.zeros(len(ids), 16, dtype=torch.int64))
        assert result['slot_indices'].tolist() == list(reversed(ids))
    assert manager.calls == [(5, 8, 3), (3, 5), ()]
    assert get_interface.call_count == 1


@pytest.mark.parametrize('family,hidden', [('glm', 6144), ('kimi', 7168)])
def test_p0_4_lm_head_keeps_every_block_position_and_tp_call(glm_model_ns, family, hidden):
    class VocabParallelHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = []
        def forward(self, x):
            self.calls.append(tuple(x.shape))  # the TP collective boundary
            return x[..., :17].float()
    head = VocabParallelHead()
    head.register_forward_pre_hook(lambda module, args: args[0][:, -1, :].unsqueeze(1))
    if family == 'glm':
        model = glm_model_ns['Glm5ForCausalLM'](tiny_config())
        model.lm_head = head
        project = model.get_spec_target_interface()['lm_head']
    else:
        from batchgen.models.moonshotai.kimi_linear.spec_target import (
            KimiSpecTargetInterface,
        )
        project = KimiSpecTargetInterface.lm_head.__get__(NS(model=NS(lm_head=head)))
    x = torch.arange(2 * 16, dtype=torch.bfloat16)[:, None].expand(-1, hidden).reshape(2, 16, hidden)
    result = project(x)
    assert result.shape == (2, 16, 17)
    torch.testing.assert_close(result[..., 0], x[..., 0].float())
    assert head.calls == [(32, 1, hidden)]


@pytest.mark.parametrize('family', ['GLM-5.3', 'HY4-A49B', 'Kimi-K3.1'])
def test_p0_5_metadata_empty_rank_without_slot_tensor(family):
    primary, aux = DevicePool(0), DevicePool(0)
    primary.page_table_slot_index_tensor = aux.page_table_slot_index_tensor = None
    pool = torch.empty((1, 64, 1, 576), dtype=torch.bfloat16)
    primary.get_layer_kv_with_page_table = aux.get_layer_kv_with_page_table = lambda i: (pool, None, torch.empty(0, 2048, dtype=torch.int32))
    manager = NS(prepare_decode_step=Mock(), get_prepared_state_slots=lambda: torch.empty(0, dtype=torch.int32))
    model = NS(model=NS(layers=[]), get_spec_target_interface=lambda: NS(kda_state_manager=manager, checkpoint_budget_bytes=0))
    ctx = ServingVerifyContexts(model=model, model_name=family, primary=primary, auxiliary=aux, capture=Mock(), max_seqlen=131072,
                               interface=model.get_spec_target_interface() if family == 'Kimi-K3.1' else None)
    view = NS(plan=NS(batch_key=()), draft_k=15, state=NS(cache_seqlens=torch.empty(0,dtype=torch.int32)),
              write_widths=torch.empty(0,dtype=torch.int32))
    result = ctx.metadata(view, torch.empty(0,16,dtype=torch.int64))
    assert result
    if family == 'GLM-5.3':
        assert result['primary_slot_indices'].shape == result['aux_slot_indices'].shape == (0,)


def test_p0_5_empty_attention_keeps_model_moe_body():
    ns = dict(torch=torch, AttnWrapperBase=torch.nn.Module)
    load_classes('wrappers.py', {'GLM5AttnWrapper'}, ns, methods={'forward_verify'})
    obj = ns['GLM5AttnWrapper']()
    obj.module = NS(hidden_size=6144, indexer=NS(index_topk=2048))
    context = NS()
    assert obj.forward_verify(torch.empty(0,1,6144), context).shape == (0,1,6144)
    assert context.topk_indices.shape == (0,2048)
    from batchgen.models.hy.hy_v4.serving_attn import (
        HyV4ServingIndexerState,
        verify_sparse_mla,
    )
    carry = HyV4ServingIndexerState()
    result = verify_sparse_mla(NS(config=NS(index_topk=2048)), torch.empty(0,6144,dtype=torch.bfloat16), None, None,
            causal_lengths=torch.empty(0,dtype=torch.int32), context=None, indexer_state=carry, full=True)
    assert result.shape == (0,6144) and carry.topk_indices.shape == (0,2048)
    from batchgen.models.moonshotai.kimi_linear.dsa_decode import (
        dsa_verify_multi_token,
    )
    step = dsa_verify_multi_token(NS(indexer=NS(index_head_dim=128)), torch.empty(0,16,7168), layer_idx=3,
        start_positions=torch.empty(0,dtype=torch.int32), page_table=None, aux_page_table=None, num_valid_sequences=None,
        page_size_tokens=64, blocked_k=torch.empty(1,64,1,576,dtype=torch.bfloat16), aux_blocked_k=None, aux_page_size=64, max_seqlen=131072)
    assert step.attn_output.shape == (0,16,7168)
    assert step.index_k_fp8.dtype == torch.float8_e4m3fn
    assert step.index_scales.dtype == torch.float32


def test_p0_6_p2_3_hy_pooled_selection_inverse_remap_and_right_padding():
    from batchgen.models.hy.hy_v4.model import HyV4IndexerSelection
    assert hasattr(HyV4IndexerSelection(), 'causal_starts')
    class Taps(dict):
        pass
    taps = Taps({77: torch.ones(1,3,6144,dtype=torch.bfloat16)})
    taps.selections = {77: (torch.tensor([[9,-1],[9,5],[5,7]],dtype=torch.int32),
                            torch.tensor([9,5,7]), torch.zeros(3,dtype=torch.int64))}
    @contextmanager
    def capture(*args):
        yield taps
    store = SpecHiddenTapStore((77,))
    with store.prefill_capture(NS(config=NS(index_topk=2048)), capture, [('a',0,3,0)], torch.tensor([1,2,3])):
        pass
    selected = store.entries['a'].selections[77]
    assert selected.shape == (3,2048)
    assert selected[:,:2].tolist() == [[0,-1],[0,1],[1,2]]
    assert (selected[:,2:] == -1).all()
    tree = ast.parse((ROOT/'batchgen/worker/spec_tap_store.py').read_text())
    method = next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='prefill_capture')
    assert not any(isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='row' for n in ast.walk(method))


@pytest.mark.parametrize('streamed,shape,expected', [(False,(2,3,7168),0),(True,(2,3,7168),0),(True,(1,6,7168),0),(True,(1,3,7168),1)])
def test_p0_7_padded_and_streamed_prefill_gather_guard(streamed, shape, expected):
    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.self_attn=NS()
        def forward(self,x):
            return x
    layer=Layer()
    gather=Mock(return_value=torch.empty(6,7168))
    model=NS(config=NS(dfly_config={}),model=NS(layers=[layer]))
    with capture_prefill_hidden(model,(0,),gather_hidden=gather,num_input_rows=6,streamed_sp8=streamed):
        layer(torch.empty(shape))
    assert gather.call_count==expected


@pytest.mark.parametrize('algorithm,ihc', [('dfly',True),('dfly',False),('eagle3',True),('dflash',True)])
def test_p0_8_hy_carrier_capture_and_metadata(algorithm,ihc):
    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.self_attn=NS()
        def forward(self,x):
            return x
    collapse=not(algorithm=='dfly' and ihc)
    layer=Layer()
    model=NS(config=NS(dfly_config={}),model=NS(layers=[layer],hc_head=lambda x:x.sum(1)))
    with capture_prefill_hidden(model,(0,),collapse_ihc=collapse) as taps:
        layer(torch.ones(3,4,6144,dtype=torch.bfloat16))
    assert taps[0].shape==((3,6144) if collapse else (3,4,6144))
    ctx=ServingVerifyContexts(model=model,model_name='HY4-A49B',primary=None,auxiliary=None,
                             capture=Mock(),max_seqlen=8192,collapse_ihc=collapse)
    ctx._hy_contexts=lambda *args: []
    view=NS(plan=NS(batch_key=(0,)),state=NS(cache_seqlens=torch.tensor([3])),write_widths=torch.tensor([4]))
    assert ctx.metadata(view,torch.ones(1,4,dtype=torch.int64))['capture_collapse_ihc']==collapse


def test_p0_9_draft_reservation_is_lazy_and_ragged():
    cache=DraftKVCacheStore(max_tokens=131072+16)
    cache.reserve(128,5,8,64,torch.bfloat16,'cpu')
    assert cache.reserved_bytes < 2**21
    cache.prepare_rows({1:64,2:128},token_budget=192)
    cache.allocate((1,2),5,8,64,torch.bfloat16,'cpu')
    assert cache.reserved_bytes < 3*2**20
    assert cache._k.shape == cache._v.shape == (5, 192, 8, 64)
    assert [cache.slice_rows((sid,)).k.shape[1] for sid in (1, 2)] == [64, 128]
    assert cache.slice_rows((1, 2)).k.shape == (2, 128, 8, 64)
    assert not hasattr(SpecHiddenTapStore((0,)), 'device_rows')
    with pytest.raises(RuntimeError):
        cache.prepare_rows({1:131072},token_budget=131072)


@pytest.mark.parametrize('batch',[64,128])
@pytest.mark.parametrize('tokens',[8192,32768,131072])
def test_p0_9_production_memory_budget_identity(batch,tokens):
    # Arithmetic bounds, not a hardware measurement. Account one jointly sized
    # 32 GiB KV budget; target admission, not offered B*T, bounds resident tokens.
    from batchgen.models.kv_profiles import (
        GLM5_MLA_PROFILE,
        GPT_OSS_GQA_PROFILE,
        HY4_MLA_PROFILE,
        KIMI_K3_MLA_PROFILE,
    )
    profiles=[GPT_OSS_GQA_PROFILE,GLM5_MLA_PROFILE,HY4_MLA_PROFILE,KIMI_K3_MLA_PROFILE]
    budget=32*2**30
    for profile in profiles:
        target=profile.bytes_per_page()*profile.num_layers
        for layers,heads,dim in [(5,8,64),(1,8,64),(0,1,576)]:
            private=2*layers*heads*dim*2
            pages=budget//(target+64*private)
            active=min(batch*((tokens+63)//64),pages)
            assert active*(target+64*private)<=budget
    # HY compact sparse context and one-sequence kv_b_proj workspace.
    context_bytes=5*batch*2048*576*2
    projection_bytes=2048*64*(192+256)*2
    assert context_bytes+projection_bytes<2*2**30
    native_bytes=budget//(78*576*2+576*2)*(576*2)
    assert native_bytes<2**30


def test_p0_9_sdpa_fp32_matches_masked_attention_with_sink(monkeypatch):
    torch.manual_seed(73)
    q,k,v=torch.randn(2,4,4,8),torch.randn(2,7,2,8),torch.randn(2,7,2,6)
    mask=torch.rand(2,4,7)>.3
    sink=torch.randn(4)
    scores=torch.einsum('bthd,bshd->bhts',q,k.repeat_interleave(2,2))*(8**-.5)
    scores.masked_fill_(~mask[:,None],-torch.inf)
    probs=torch.softmax(torch.cat((scores,sink[None,:,None,None].expand(2,4,4,1)),-1),-1)[...,:-1]
    expected=torch.einsum('bhts,bshd->bthd',probs,v.repeat_interleave(2,2))
    actual=attend(q,k,v,mask,sink=sink)
    torch.testing.assert_close(actual,expected)
    monkeypatch.setattr(torch,'einsum',Mock(side_effect=AssertionError('score materialization')))
    assert torch.isfinite(attend(q,k,v,mask,sink=sink)).all()


@pytest.mark.parametrize('linear',[False,True])
def test_p1_1_retirement_only_serializes_kda(linear):
    stepper=SpecServingStepper(runtime=NS(linear=linear),inputs=None,max_step_tokens=16)
    assert stepper.retire_before_launch is linear


def test_p1_2_steady_decode_reuses_pinned_staging(tmp_path,monkeypatch):
    worker,control,seqs,store,runtime,*_=live_runtime(tmp_path,monkeypatch)
    pointers=[slot[1].data_ptr() for slot in store.staging]
    real_empty=torch.empty
    def empty(*args,**kwargs):
        assert not kwargs.get('pin_memory',False),'per-step cudaHostAlloc'
        return real_empty(*args,**kwargs)
    monkeypatch.setattr(torch,'empty',empty)
    for step in range(2):
        retire_step(worker,control,seqs,step)
    assert pointers==[slot[1].data_ptr() for slot in store.staging]
    assert not store._staging_busy


def test_p1_3_native_cursor_rollback_does_not_rewrite_prefix():
    cache=NativePagedDraftCache(model=NS(),max_rows=128,max_tokens=131072,device='cpu')
    cache.manager=NS(free_pages_for_sequences=Mock(), allocate_pages_for_sequences=Mock(), rebuild_page_table=Mock())
    cache.prepare_rows({8:64, 2:64}, token_budget=128)
    cache.allocate((8,2))
    k=torch.empty(2,16,1,576,dtype=torch.bfloat16)
    cache.append((8,2),0,k,counts=torch.tensor([16,9]))
    cache.rollback((8,2),torch.tensor([3,4]))
    assert cache.lengths((2,8)).tolist()==[4,3]
    assert not hasattr(cache,'_records')
    assert vars(cache.slice_rows((8,2))).keys()=={'lengths'}


def test_p1_4_spec_skips_vanilla_graph_and_rank_hooks():
    from batchgen.worker import decode_engine

    worker = Mock(_spec_settings=object(), _phase_runtime=NS(live_phase_key=None))
    capture = worker_method('_startup_decode_graph_capture')(worker, None)
    capture()
    worker._prewarm_startup_spec_graphs.assert_called_once_with(can_suspend=False)
    assert worker_method('_whole_model_decode_graphs_requested')(worker) is False
    assert not worker._graph.mock_calls

    # Exercise the rank decision in the live loop without starting a GPU round.
    deps = Mock(spec_settings=worker._spec_settings)
    loop = ast.parse(inspect.getsource(decode_engine.run_decoupled_gpu_decode))
    decision, = (node for node in ast.walk(loop) if isinstance(node, ast.If)
                 and ast.unparse(node.test) == 'deps.spec_settings is None')
    resolve = Mock()
    scope = dict(deps=deps, batch=[1, 2], resolve_decode_step_rank_batch_size=resolve)
    exec(compile(ast.Module([decision], []), '<rank decision>', 'exec'), scope)
    resolve.assert_not_called()
    assert scope['_max_bs'] == 2 and scope['_all_rank_counts'] is None
    assert scope['_rank_counts_synced'] is scope['_whole_model_graph_requested'] is False

    decode_engine.prepare_decode_step_kv_and_profiling(
        deps, local_iteration=0, batch=[], batch_sequences=[], gpu_manager=None,
        live_max_rank_bsz=0, live_rank_counts=None, whole_model_graph_requested=False)
    deps.kv_engine.install_decode_kv_append_callbacks.assert_called_once()
    deps.graph_runtime.cuda_graph_adapter.on_decode_step_pre_forward.assert_not_called()


def test_p1_5_boundary_break_precedes_rebind():
    from batchgen.worker.decode_engine import run_decoupled_gpu_decode

    loop = inspect.getsource(run_decoupled_gpu_decode)
    decision = loop[loop.index('_control = _decision.control'):]
    guard = decision.index('if _control == _BOUNDARY_BREAK')
    assert guard < decision.index('break', guard) < decision.index('step_control.bind(')


def test_p2_1_empty_topk_is_int64(tmp_path,monkeypatch):
    *_,runtime,pool,host,dma=live_runtime(tmp_path,monkeypatch,rows=1)
    runtime.bind_rows([],batch_key=(),row_epochs=(),model_context_length=128)
    assert runtime.algorithm.sampling_parameters[2].dtype==torch.int64


def test_p2_2_resume_does_not_restore_discarded_gpu_history(tmp_path,monkeypatch):
    _,_,seqs,store,runtime,*_=live_runtime(tmp_path,monkeypatch)
    monkeypatch.setattr(store,'restore',Mock(side_effect=AssertionError('discarded restore')))
    runtime.on_sequences_resumed([seqs[0].global_idx])


def test_p2_4_native_dfly_checkpoint_fp32_is_preserved():
    original,engine=build('dfly', dtype=torch.bfloat16)
    state={name: value.bfloat16() for name, value in original.head.state_dict().items()}
    for name,value in state.items():
        if name.endswith('gate') or name.endswith('norm.weight') or 'confidence_head.proj' in name or name.endswith('learnable_sink_param'):
            state[name]=value.float()
    from batchgen.speculative.algorithms.mtp import HyV4DflyAlgorithm
    algorithm=HyV4DflyAlgorithm(cfg=original.cfg)
    algorithm.load(engine,cfg={'state_dict':state})
    for name,value in state.items():
        assert algorithm.head.state_dict()[name].dtype==value.dtype
    from tests.speculative.test_stage5_algorithms import (
        make_state,
        make_view,
        prime,
    )
    serving_state = make_state(algorithm.cfg, dtype=torch.bfloat16)
    prime(algorithm, serving_state)
    proposal = algorithm.propose(make_view(serving_state, 4), serving_state.hidden_taps, serving_state.last_tokens)
    assert proposal.tokens.shape == (3, 4)


@pytest.mark.parametrize('batch',[0,64,128])
def test_p0_9_native_prefill_chunks_at_most_512_flat_rows(batch):
    from batchgen.speculative.algorithms.mtp import (
        NativeMtpAlgorithm,
        NativeMtpConfig,
    )
    cfg=NativeMtpConfig(hidden_size=6144, intermediate_size=2048, num_attention_heads=64,
                        num_key_value_heads=1,head_dim=576,vocab_size=154880,max_draft_k=15)
    algorithm=NativeMtpAlgorithm(cfg=cfg,max_cache_tokens=131072)
    cache=NativePagedDraftCache(model=NS(),max_rows=128,max_tokens=131072,device='cpu')
    cache.manager=NS(allocate_pages_for_sequences=Mock(), rebuild_page_table=Mock(), clear_page_table=Mock())
    cache.prepare_rows({sid:64 for sid in range(batch)}, token_budget=batch * 64)
    calls=[]
    class Head:
        def fuse(self,taps):
            return taps[77]
        def step(self,h,e,positions,*,context,metadata):
            calls.append((h.shape, positions.clone(), context.lengths.clone()))
            return h, torch.empty(batch,h.shape[1],1,576,dtype=torch.bfloat16),None
    algorithm.cache,algorithm.head=cache,Head()
    algorithm.device,algorithm.dtype,algorithm._loaded=torch.device('cpu'),torch.bfloat16,True
    algorithm.target_embed_tokens=lambda ids: torch.zeros(*ids.shape,6144,dtype=torch.bfloat16)
    taps={77:torch.ones(batch,17,6144,dtype=torch.bfloat16)}
    state=NS(batch_key=tuple(range(batch)),row_epochs=tuple(range(batch)),
             cache_seqlens=torch.full((batch,),17,dtype=torch.int32))
    view=NS(state=state,input_ids=torch.zeros(batch,17,dtype=torch.int64),prefill_rows=128)
    algorithm.on_prefill(view,taps,torch.zeros(batch,dtype=torch.int64))
    assert len(calls)==4
    assert max(shape[0]*shape[1] for shape,_,_ in calls)<=512
    assert torch.equal(cache.lengths(state.batch_key),torch.full((batch,),16,dtype=torch.int64))
    assert [int(pos[0,0]) for _,pos,_ in calls] == [1,5,9,13] if batch else len(calls)==4


def test_p0_4_dflash_forward_guards_hooked_head():
    algorithm,engine=build('dflash')
    cfg=algorithm.cfg
    ids=(0,1)
    algorithm.cache.allocate(ids,cfg.num_layers,cfg.num_key_value_heads,cfg.head_dim,torch.float32,'cpu')
    head=torch.nn.Linear(cfg.hidden_size,cfg.vocab_size)
    seen=[]
    head.register_forward_pre_hook(lambda module,args: (seen.append(args[0].shape) or args[0][:,-1,:].unsqueeze(1)))
    tokens=torch.zeros(2,16,dtype=torch.int64)
    logits=algorithm.head(tokens,torch.arange(16).expand(2,-1),target_embed_tokens=engine.target_embed_tokens,
                          target_lm_head=head,cache=algorithm.cache,seq_ids=ids)
    assert logits.shape==(2,16,cfg.vocab_size)
    assert seen==[torch.Size([32,1,cfg.hidden_size])]


@pytest.mark.parametrize('family', ['gpt','glm','hy','kimi'])
def test_p1_7_nan_on_finished_rows_is_zero_before_projection(family):
    # Execute the real post-kernel code through the projection boundary with
    # poisoned kernel output. This isolates native kernels without replacing
    # the invalid-row mask under test.
    paths={
        'gpt':('batchgen/models/openai/gpt_oss_120b/wrappers.py','_forward_decode','attn_output'),
        'glm':('batchgen/models/glm/glm5/wrappers.py','forward_verify','output'),
        'hy':('batchgen/models/hy/hy_v4/serving_attn.py','decode_sparse_mla','o_latent'),
        'kimi':('batchgen/models/moonshotai/kimi_linear/dsa_decode.py','dsa_decode_graph_safe','attn_out'),
    }
    path,method,tensor_name=paths[family]
    tree=ast.parse((ROOT/path).read_text())
    function=next(n for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==method)
    mask=next(n for n in function.body if isinstance(n,ast.Assign) and
              any(isinstance(t,ast.Name) and t.id==tensor_name for t in n.targets) and
              isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='torch.where')
    value=torch.ones(2,1,2,4) if family!='gpt' else torch.ones(2,1,8)
    value[1]=torch.nan
    lengths=torch.tensor([3,0])
    scope=dict(torch=torch,rows=2,bsz=2,valid=lengths>0,
               lengths=lengths[:,None] if family=='gpt' else lengths, cache_seqlens=lengths)
    scope[tensor_name]=value
    exec(compile(ast.Module(body=[mask],type_ignores=[]),str(ROOT/path),'exec'),scope)
    projected=torch.nn.functional.linear(scope[tensor_name].reshape(2,-1),torch.ones(5,8))
    assert torch.isfinite(projected).all()
    assert torch.equal(projected[1],torch.zeros(5))
    assert torch.equal(projected[0],torch.full((5,),8.))


@pytest.mark.parametrize("tokens", [8192, 131072])
def test_p0_9_fp32_sdpa_math_workspace_is_bounded(monkeypatch, tokens):
    calls = []
    def sdpa(q, k, v, **kwargs):
        calls.append((q.shape, k.shape))
        assert q.dtype == k.dtype == v.dtype == torch.float32
        assert q.shape[0] * q.shape[1] * q.shape[2] * k.shape[2] <= 16 * 1024 * 1024
        assert k.numel() + v.numel() <= 128 * 1024 * 1024
        return q.new_empty((*q.shape[:-1], v.shape[-1]))
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", sdpa)
    # Shape-only meta tensors exercise production extents without HBM/DRAM allocation.
    q = torch.empty(1, 512, 64, 128, dtype=torch.bfloat16, device="meta")
    k = torch.empty(1, tokens, 8, 128, dtype=torch.bfloat16, device="meta")
    mask = torch.empty(1, 512, tokens, dtype=torch.bool, device="meta")
    result = attend(q, k, k, mask)
    assert result.shape == q.shape and result.dtype == torch.bfloat16
    assert calls


def test_p0_5_native_mtp_empty_rank_reads_empty_kv_and_runs_moe(glm_model_ns):
    model = glm_model_ns["Glm5ForCausalLM"](tiny_config(), load_mtp_layer=True)
    manager = DevicePool(0)
    manager.config.max_model_len = 131072
    manager.page_table_slot_index_tensor = None
    ctx = ServingVerifyContexts(model=model, model_name="GLM-5.3", primary=manager,
        auxiliary=None, capture=Mock(), max_seqlen=131072,
        native_resources=NS(manager=manager, validate_append=Mock(), slot_indices=lambda ids: torch.empty(len(ids), dtype=torch.int32)))
    ctx.committed_topk[77] = torch.empty(0, 2048, dtype=torch.int32)
    view = NS(state=NS(batch_key=(), cache_seqlens=torch.empty(0, dtype=torch.int32)), prefill_start=1)
    ctx.selection_history[77] = ()
    context, read = ctx.mtp_context(positions=torch.empty(0, 4, dtype=torch.int64),
        context=NS(lengths=torch.empty(0, dtype=torch.int64)),
        metadata={"view": view, "mtp_layer_idx": 78, "index_share_for_mtp_iteration": True})
    ns = dict(torch=torch, AttnWrapperBase=torch.nn.Module)
    load_classes('wrappers.py', {'GLM5AttnWrapper'}, ns, methods={'forward_verify'})
    attention = ns['GLM5AttnWrapper']()
    attention.module = NS(hidden_size=model.config.hidden_size, indexer=None)
    model.mtp_head.self_attn = attention
    calls = []
    handle = model.mtp_head.mlp.register_forward_hook(lambda *args: calls.append(args[2].shape))
    empty = torch.empty(0, 4, model.config.hidden_size)
    output = model.mtp_head(empty, empty, verify_context=context)
    handle.remove()
    assert output.shape == empty.shape and len(calls) == 1
    k, v = read()
    assert k.shape == (0, 4, 1, model.config.kv_lora_rank + model.config.qk_rope_head_dim)
    assert k.dtype == torch.bfloat16 and v is None


@pytest.mark.parametrize('family', ['hy4', 'kimi'])
def test_p0_5_empty_full_target_runs_every_moe_layer(family):
    calls = []
    if family == 'hy4':
        from tests.models.test_hy4_spec_seam import bf16_model
        from tests.models.test_hy4_spec_seam import tiny_config as config
        model = bf16_model(config())
        primary, auxiliary = DevicePool(0), DevicePool(0)
        primary.page_table_slot_index_tensor = None
        primary.get_layer_kv_with_page_table = lambda i: (
            torch.empty(1, 64, 1, model.config.compressed_kv_dim, dtype=torch.bfloat16),
            None, torch.empty(0, 2048, dtype=torch.int32))
        ctx = ServingVerifyContexts(model=model, model_name='HY4-A49B', primary=primary,
            auxiliary=auxiliary, capture=Mock(), max_seqlen=131072)
        view = NS(plan=NS(batch_key=()), draft_k=15,
            state=NS(cache_seqlens=torch.empty(0, dtype=torch.int32)),
            write_widths=torch.empty(0, dtype=torch.int32))
        handles = [layer.mlp.register_forward_hook(lambda *args: calls.append(args[2].shape))
                   for layer in model.model.layers]
        ids = torch.empty(0, 16, dtype=torch.int64)
        result = model.verify_forward(ids, **ctx.metadata(view, ids))
        for handle in handles:
            handle.remove()
        assert result['logits'].shape == (0, model.config.vocab_size)
        assert len(calls) == len(model.model.layers)
    else:
        from tests.models.test_kimi_k31_spec_and_kda_rollback import (
            manager,
            tiny_model,
        )
        model = tiny_model(moe=True)
        state_manager = manager(layers=3, dtype=torch.float32)
        class Resident:
            def forward(self, rows, gate):
                calls.append(rows.shape)
                return rows
        for layer in model.model.layers:
            if hasattr(layer, 'block_sparse_moe'):
                layer.block_sparse_moe._resident_ep_moe = Resident()
        interface = model.get_spec_target_interface(kda_state_manager=state_manager)
        result = interface.verify_multi_token(
            input_ids=torch.empty(0, 16, dtype=torch.int64), slot_indices=torch.empty(0, dtype=torch.int32),
            checkpoint_budget_bytes=0, mla_verify_inputs={3: {}, 4: {}},
            mla_verify_fn=lambda module, hidden, **kwargs: NS(attn_output=torch.empty_like(hidden)))
        assert result.logits.shape == (0, 16, model.config.vocab_size)
        assert len(calls) == 4
        result.abort()


@pytest.mark.parametrize("model", [
    "openai/gpt-oss-120b", "zai-org/GLM-5-FP8", "tencent/Hy4",
    "moonshotai/Kimi-K3.1-Pro", "deepseek-ai/DeepSeek-V4.1-Flash-1214", "packed_mla",
])
@pytest.mark.parametrize('private_bytes', [0, 1152, 2048, 10240])
def test_p0_9_live_pool_planner_charges_draft_and_auxiliary(monkeypatch, model, private_bytes):
    import sys

    from contextlib import nullcontext
    from dataclasses import replace

    from batchgen.contracts.kv_profile import (
        HostKVCatalogEntry, HostKVModelProfile, build_kv_catalog, override_kv_catalog_for_test,
    )
    from batchgen.kv_cache import gpu_paged_kv_manager
    from batchgen.models.kv_profiles import ensure_default_kv_catalog
    from batchgen.worker.kv_capacity_engine import KVCapacityEngine
    from batchgen.worker.kv_capacity_state import KVCapacityState

    # Load the real planner config privately so the CPU stub cannot leak to other tests.
    monkeypatch.setitem(sys.modules, "batchgen.runtime.native_loader", NS(core_engine=NS()))
    name = "batchgen.kv_cache.host_kv_mananger_config"
    spec = importlib.util.spec_from_file_location(name, ROOT / "batchgen/kv_cache/host_kv_mananger_config.py")
    config = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, config)
    spec.loader.exec_module(config)

    packed = model == "packed_mla"
    if packed:
        mla = HostKVModelProfile(num_layers=42, num_k_heads=1, k_head_dim=576)
        entry = HostKVCatalogEntry(
            model, mla, (model,), fp8_ds_mla=replace(mla, k_head_dim=656, kv_dtype="uint8"),
        )
        catalog_context = override_kv_catalog_for_test(build_kv_catalog((entry,)))
        auxiliary = None
        page_bytes = 42 * 64 * 656
    else:
        catalog_context = nullcontext()
        catalog = ensure_default_kv_catalog()
        primary, auxiliary = catalog.resolve_primary(model), catalog.resolve_aux(model)
        page_bytes = primary.bytes_per_page() * primary.num_layers
        if auxiliary is not None:
            page_bytes += auxiliary.bytes_per_page() * auxiliary.num_layers

    class Pool(NS):
        def initialize(self):
            pass

    monkeypatch.setattr(gpu_paged_kv_manager, "GPUPagedKVCacheManager", Pool)
    monkeypatch.setitem(sys.modules, "batchgen.kv_cache.dual_kv_cache_coordinator",
                        NS(DualKVCacheCoordinator=lambda a, b: NS(primary=a, auxiliary=b)))
    engine = KVCapacityEngine(KVCapacityState())
    engine._kv_fixed_address_pool_available = lambda **kwargs: False
    engine._calculate_gpu_kv_cache_size = Mock(side_effect=AssertionError("pre-sized budget"))
    with catalog_context:
        pool = engine._initialize_gpu_kv_manager_fixed_size(
            rank=1, local_rank=0, huggingface_ckpt_name=model, gpu_kv_cache_size_gb=32,
            kv_dtype="fp8_ds_mla" if packed else "bfloat16",
            torch_device="cpu", gpu_memory_frac=1.0, draft_bytes_per_token=private_bytes,
            _with_cuda_graph_page_table_capacity=lambda config: config,
            _bind_gpu_paged_kv_manager=Mock(),
        )
    if auxiliary is not None:
        assert pool.primary.config.num_pages == pool.auxiliary.config.num_pages
    pages = (pool if auxiliary is None else pool.primary).config.num_pages
    budget = 32 * 2**30
    assert pages == budget // (page_bytes + private_bytes * 64)
    assert pages * (page_bytes + private_bytes * 64) <= budget


def test_p1_2_host_count_staging_pins_only_at_setup(monkeypatch):
    allocated = []
    original = torch.empty
    def empty(*args, **kwargs):
        allocated.append(kwargs.pop('pin_memory', False))
        return original(*args, **kwargs)
    monkeypatch.setattr(torch, 'empty', empty)
    manager = NS(set_num_tokens_per_rank=Mock(), set_rank_token_counts=Mock())
    def bind(**kwargs):
        bind_serving_spec_counts(manager=manager, device='cpu', **kwargs)
    control = SpecServingControl(world_size=1, process_group=None, tp_size=1, bind_counts=bind,
        begin_forward=Mock(), end_forward=Mock(), max_draft_k=15, device='cuda')
    assert allocated == [False, True]  # Gather readback, then pinned count staging.
    pointers = []
    control.bind_rows(64)
    for step in range(4):
        control.begin_step()
        control.bind_tokens(64 * 16, width=16)
        pointers.append(manager.set_rank_token_counts.call_args.args[0].data_ptr())
        control.end_step()
    assert allocated == [False, True]
    assert pointers[0] == pointers[2] and pointers[1] == pointers[3]
    assert pointers[0] != pointers[1]


@pytest.mark.parametrize('capacity', [8192, 131072])
@pytest.mark.parametrize('k', [3, 15])
def test_p0_9_hy_sparse_target_kv_never_expands_context(capacity, k):
    config = NS(hidden_size=6144, kv_lora_rank=512, qk_rope_head_dim=64, index_topk=2048)
    primary = DevicePool(2)
    primary.config.page_size_tokens = 64
    primary.page_table_slot_index_tensor = torch.tensor([1, 0], dtype=torch.int32)
    # Shared physical pages keep this a small CPU fixture while the logical
    # table spans the released 8K/131K context. No dense-context gather is allowed.
    blocked = torch.arange(2 * 64 * 576).reshape(2, 64, 1, 576).bfloat16()
    table = torch.arange(capacity // 64, dtype=torch.int32)[None].expand(2, -1) % 2
    primary.get_layer_kv_with_page_table = lambda layer: (blocked, None, table)
    ctx = ServingVerifyContexts(model=NS(config=config), model_name='HY4-A49B', primary=primary,
        auxiliary=None, capture=Mock(), max_seqlen=capacity)
    selected = torch.arange(2048, dtype=torch.int32)[None].expand(2, -1) * (capacity // 2048)
    selected = selected.clone()
    selected[:, 0] = -1
    ctx.committed_topk[61] = selected
    view = NS(draft_k=k, state=NS(cache_seqlens=torch.full((2,), capacity - 1, dtype=torch.int32)))
    positions = torch.full((2, k + 1), capacity - 1, dtype=torch.int64)
    result = ctx.target_kv(view, kv_layer=61, index_layer=61, query_positions=positions)
    assert result.latent.shape == (2, 2048, 512)
    assert result.rope.shape == (2, 2048, 64)
    assert result.mask.shape == (2, k + 1, 2048)
    assert not result.mask[:, :, 0].any()
    assert not result.latent[:, 0].count_nonzero()
    assert result.latent.numel() * result.latent.element_size() < 5 * 2**20


def test_p1_3_native_capacity_and_budget_fail_before_page_write():
    pool = NS(allocate_pages_for_sequences=Mock(), rebuild_page_table=Mock(),
              update_layer_decode_tokens=Mock(), page_table_slot_index_tensor=torch.tensor([0], dtype=torch.int32))
    cache = NativePagedDraftCache(model=NS(), max_rows=128, max_tokens=131072, device='cpu')
    cache.manager = pool
    with pytest.raises(ValueError, match='token budget'):
        cache.prepare_rows({7:65}, token_budget=64)
    pool.allocate_pages_for_sequences.assert_not_called()
    cache.prepare_rows({7:64}, token_budget=64)
    cache.allocate((7,))
    cache.append((7,), 0, torch.empty(1,63,1,576,dtype=torch.bfloat16))
    with pytest.raises(RuntimeError, match='page capacity'):
        cache.append((7,), 0, torch.empty(1,4,1,576,dtype=torch.bfloat16))
    assert cache.lengths((7,)).tolist() == [63]
    ctx = ServingVerifyContexts(model=NS(), model_name='GLM-5.3', primary=None, auxiliary=None,
        capture=Mock(), max_seqlen=131072, native_resources=cache)
    view = NS(state=NS(batch_key=(7,), cache_seqlens=torch.tensor([64],dtype=torch.int32),
                      remaining_budget=torch.tensor([100]),row_finished_mask=torch.tensor([False])),
              write_widths=torch.tensor([4]))
    with pytest.raises(RuntimeError, match='page capacity'):
        ctx.mtp_context(positions=torch.tensor([[64,65,66,67]]),
            context=NS(lengths=cache.lengths((7,))),
            metadata=dict(view=view,mtp_layer_idx=78,index_share_for_mtp_iteration=True))
    pool.update_layer_decode_tokens.assert_not_called()


def test_p0_6_prefill_continuation_cannot_drop_sparse_history():
    store = SpecHiddenTapStore((0,))
    store.capture('x', {0:torch.ones(1,8)}, torch.tensor([1]), 1)
    original = store.entries['x']
    original.selections[4] = torch.tensor([[0,-1,-1,-1]], dtype=torch.int32)
    @contextmanager
    def capture(model, indices):
        yield {0:torch.ones(1,1,8)}
    with pytest.raises(ValueError, match='omitted sparse selection'):
        with store.prefill_capture(NS(), capture, [('x',0,1,1)], torch.tensor([[2]])):
            pass
    assert store.entries['x'] is original
    assert store.entries['x'].input_ids.tolist() == [1]


def test_p0_9_sdpa_rejects_oversized_caller_tile_before_allocation(monkeypatch):
    sdpa = Mock(side_effect=AssertionError('oversized score matrix'))
    monkeypatch.setattr(torch.nn.functional, 'scaled_dot_product_attention', sdpa)
    q = torch.empty(128,1,64,128,device='meta',dtype=torch.bfloat16)
    k = torch.empty(128,131072,8,128,device='meta',dtype=torch.bfloat16)
    mask = torch.empty(128,1,131072,device='meta',dtype=torch.bool)
    with pytest.raises(ValueError, match='score budget'):
        attend(q,k,k,mask)
    sdpa.assert_not_called()
