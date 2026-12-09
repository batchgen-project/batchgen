"""CPU cross-layer sessions with exact target widths, layer maps and KV formats.

Learned target projections and native copy kernels are explicit CPU operators.
The real algorithm, acceptance, scheduler, page allocators, event channel and
KDA transaction implementations execute. This does not measure GPU performance
or certify released-checkpoint numerical parity.
"""
from __future__ import annotations

import ast
from pathlib import Path
from functools import partial

from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch

from tests.triton_cpu_stub import install_triton_cpu_stub

install_triton_cpu_stub()

from batchgen.composition_root import create_runtime_decode_step_executor, create_decode_admission_config
from batchgen.contracts.spec_algorithm import UnsupportedSpecModelError
from batchgen.speculative.composition import AcceptedKVOffload
from batchgen.speculative.vanilla_adapter import DecodeTensorState, StepEvents
from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel, NativeTaskResult
from batchgen.worker.step_control_transport import LocalSingleRankStepControlTransport
from batchgen.worker.step_scheduler import StepScheduler
from tests.kv_cache.test_multi_token_decode_kv_write import KV, HOST, GPU_GLOBALS
from tests.speculative.test_stage5_algorithms import (
    config_for, NativeDecoder, Eagle3DraftHead, DFlashBlockDrafter,
    NativeMtpHead, HyV4DflyHead, DflyTargetKV,
)
from tests.models import test_glm53_spec_seam as glm_seam


@dataclass(frozen=True)
class Shape:
    name: str
    layers: int
    hidden: int
    primary_layers: tuple[int, ...]
    auxiliary_layers: tuple[int, ...]


GPT = Shape('openai/gpt-oss-120b', 36, 2880, tuple(range(36)), ())
GLM = Shape('GLM-5.3', 78, 6144, tuple(range(78)), (0, 1, 2) + tuple(range(6, 78, 4)))
HY = Shape('HY4-A49B', 78, 6144, tuple(range(78)), (0, 1) + tuple(range(5, 78, 4)))
KIMI = Shape('Kimi-K3.1', 93, 7168, tuple(range(3, 92, 4)) + (92,), tuple(range(3, 92, 4)) + (92,))
PAIRS = [(s, a, k) for s, choices in (
    (GPT, [('eagle3', 3), ('dflash', 9), ('dflash', 15)]),
    (GLM, [('eagle3', 3), ('dflash', 15), ('mtp', 1)]),
    (HY, [('eagle3', 3), ('dflash', 15), ('dfly', 4)]),
    (KIMI, [('eagle3', 3), ('dflash', 15)]),
) for a, k in choices]


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    def forbidden(*a, **kw):
        raise AssertionError('GPU execution or host synchronization')
    monkeypatch.setattr(torch.cuda, '_lazy_init', forbidden)
    monkeypatch.setattr(torch.cuda, 'synchronize', forbidden)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def glm_model_ns(monkeypatch):
    return glm_seam.model_ns.__wrapped__(monkeypatch)


class Event:
    def __init__(self, ready=True):
        self.ready = ready
    def query(self):
        return self.ready
    def synchronize(self):
        raise AssertionError('event synchronization')


class CopyTask:
    def __init__(self):
        self.ready = False
    def done(self):
        return self.ready
    def result(self):
        assert self.ready
    def wait(self):
        raise AssertionError('blocking native task wait')


class HostPool:
    """Native UVA copy stand-in; receives only retired CPU counts."""
    def __init__(self):
        self.calls = []
        self.tasks = []
    def async_append_decode_kv_to_host_variable_count_batched_kernel(self, **kw):
        self.calls.append(kw)
        task = CopyTask()
        self.tasks.append(task)
        return task


class Embed:
    def __init__(self, hidden):
        self.hidden = hidden
        self.calls = 0
    @property
    def weight(self):
        raise AssertionError('must preserve callable TP vocabulary')
    def __call__(self, tokens):
        self.calls += 1
        return tokens[..., None].expand(*tokens.shape, self.hidden).to(torch.bfloat16) / 32


class Head:
    def __init__(self):
        self.calls = 0
    @property
    def weight(self):
        raise AssertionError('must preserve callable TP vocabulary')
    def __call__(self, hidden):
        self.calls += 1
        logits = torch.zeros((*hidden.shape[:-1], 23), dtype=torch.float32)
        logits[..., 7] = 4
        return logits


def target_model(shape, target):
    """Run the production model-owned getter without constructing its weights."""
    paths = {
        GPT: 'openai/gpt_oss_120b/model.py', GLM: 'glm/glm5/model.py',
        HY: 'hy/hy_v4/model.py',
    }
    if shape is KIMI:
        return SimpleNamespace(get_spec_target_interface=lambda: SimpleNamespace(**target))
    source = Path(__file__).resolve().parents[2] / 'batchgen/models' / paths[shape]
    tree = ast.parse(source.read_text())
    method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'get_spec_target_interface')
    namespace = dict(partial=partial)
    if shape is HY:
        from batchgen.models.hy.hy_v4.model import project_lm_head, project_lm_head_greedy
        namespace['project_lm_head'] = project_lm_head
        namespace['project_lm_head_greedy'] = project_lm_head_greedy
        head = torch.nn.Linear(shape.hidden, 23, bias=True, dtype=torch.float32)
        with torch.no_grad():
            head.weight.zero_()
            head.bias.zero_()
            head.bias[7] = 4
    else:
        head = target['lm_head']
    exec(compile(ast.Module([method], []), str(source), 'exec'), namespace)
    model = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=target['embed_tokens']), lm_head=head,
        config=SimpleNamespace(hidden_size=shape.hidden, num_hidden_layers=shape.layers,
            vocab_size=23, dfly_config=target.get('dfly_config'), enable_lm_head_fp32=True,
            index_share_for_mtp_iteration=True),
        mtp_head=target.get('mtp_head'), dfly_state_dict=target.get('dfly_state_dict'),
        verify_forward=target['verify_forward'],
    )
    model.get_spec_target_interface = namespace['get_spec_target_interface'].__get__(model)
    return model


def pool(shape, batch, auxiliary=False):
    layers = shape.auxiliary_layers if auxiliary else shape.primary_layers
    mapping = tuple(layers.index(i) if i in layers else -1 for i in range(shape.layers))
    gqa = shape is GPT
    cfg = KV.GPUPagedKVConfig(
        num_layers=len(layers), num_pages=batch * 4, page_size_tokens=64,
        num_k_heads=1 if auxiliary or not gqa else 8,
        k_head_dim=132 if auxiliary else (64 if gqa else 576),
        num_v_heads=8 if gqa and not auxiliary else 0,
        v_head_dim=64 if gqa and not auxiliary else 0,
        kv_dtype=torch.float8_e4m3fn if auxiliary else torch.bfloat16,
        logical_to_physical_layer=mapping,
    )
    result = KV.GPUPagedKVCacheManager(config=cfg, device='cpu')
    result.initialize()
    return result


def cpu_page_write(**kw):
    """Interpret the fused writer's byte addressing, with no scalar readback."""
    slots, positions = kw['slot_indices'], kw['token_indices']
    active = slots >= 0
    slots, positions = slots[active].long(), positions[active].long()
    pages = kw['page_table'][slots, positions // 64].long()
    offsets = positions % 64
    for name in ('k', 'v'):
        cache, tokens = kw[name + '_cache'], kw[name + '_tokens']
        if tokens is not None:
            # Byte indexing also works for e4m3 on CPU.
            target = cache.view(torch.uint8)
            source = tokens.view(torch.uint8).reshape(tokens.shape[0], -1)
            target[pages, offsets] = source[active].reshape(-1, *target.shape[2:])


def checkpoint(name, cfg):
    bindings = {}
    if name == 'eagle3':
        head = Eagle3DraftHead(cfg)
    elif name == 'dflash':
        head = DFlashBlockDrafter(cfg)
    elif name == 'mtp':
        bindings['mtp_decoder'] = NativeDecoder(cfg).to(torch.bfloat16)
        head = NativeMtpHead(cfg, bindings['mtp_decoder'])
    else:
        head = HyV4DflyHead(cfg)
        def target_kv(view, *, kv_layer, index_layer, query_positions):
            b, w = query_positions.shape
            assert kv_layer in cfg.dfly_target_kv_layers
            return DflyTargetKV(torch.zeros(b, 1, cfg.kv_lora_rank, dtype=torch.bfloat16),
                                torch.zeros(b, 1, cfg.qk_rope_head_dim, dtype=torch.bfloat16),
                                torch.ones(b, w, 1, dtype=torch.bool))
        bindings.update(target_kv_provider=target_kv,
                        target_hidden_reduce=lambda x: x[:, 0])
    head = head.to(torch.bfloat16)
    if name == 'dfly':
        for layer in head.layers:
            layer.self_attn.learnable_sink_param.data = layer.self_attn.learnable_sink_param.data.float()
    return head.state_dict(), bindings


def compact(state, permutation, **ids):
    return replace(state, **ids, **{key: getattr(state, key)[permutation] for key in
        ('cache_seqlens', 'remaining_budget', 'row_finished_mask', 'last_tokens')},
        hidden_taps={key: value[permutation] for key, value in state.hidden_taps.items()})


class KDATransaction:
    """Real two-tier manager operations with explicit CPU projection operands."""
    def __init__(self, manager, width, tier):
        from tests.models.test_kimi_k31_spec_and_kda_rollback import projected, pools, snapshot, spec
        self.manager, self.width, self.tier = manager, width, tier
        self.slots = torch.arange(manager.config.num_state_items, dtype=torch.int32)
        self.before = snapshot(manager)
        self.inputs = projected(len(self.slots), width, torch.bfloat16, 99 + width)
        self.spec, self.pools = spec, pools
        manager.begin_speculative_verify(self)
        workspace = manager.get_spec_checkpoint_workspace()
        for layer in range(manager.config.num_kda_layers):
            live = tuple(p[layer] for p in pools(manager))
            if tier == 'checkpoint':
                spec.kda_verify_step_with_checkpoints(*live, self.slots, self.inputs,
                                                      *(p[:, :width] for p in workspace.layer(layer)))
            else:
                spec.kda_verify_step_readonly(*live, self.slots, self.inputs)
        self.counts = None
    def commit(self, counts):
        self.manager.require_speculative_verify_owner(self)
        self.counts = counts.clone()
        if self.tier == 'checkpoint':
            self.manager.commit_from_checkpoints(self.slots, counts,
                *(t[:, :, :self.width] for t in self.manager.get_spec_checkpoint_workspace().tensors()))
        else:
            self.manager.commit_readonly_advance(self.slots, counts,
                [self.inputs] * self.manager.config.num_kda_layers, self.spec.kda_advance_accepted_only)
        self.manager.end_speculative_verify(self)
    def abort(self):
        self.manager.end_speculative_verify(self)
    def assert_sequential_parity(self):
        from tests.models.test_kimi_k31_spec_and_kda_rollback import independent_token
        # Every layer has the same explicit projection operands and zero initial
        # state; compare every live layer to an independent 1-token recurrence.
        expected = tuple(p[0].clone() for p in self.before)
        for row, count in enumerate(self.counts.tolist()):
            states = tuple(p[0, row:row+1].clone() for p in self.before)
            for step in range(count):
                _, states = independent_token(states, self.inputs, row, step)
            for dst, src in zip(expected, states):
                dst[row].copy_(src[0])
        for actual, wanted in zip(self.pools(self.manager), expected):
            torch.testing.assert_close(actual, wanted.expand_as(actual), rtol=0, atol=1e-5 if actual.dtype == torch.float32 else 0)


@pytest.mark.parametrize('shape,name,k', PAIRS, ids=[f'{s.name}-{a}-{k}' for s, a, k in PAIRS])
@pytest.mark.parametrize('reserve', [0, 1])
def test_multistep_composition(shape, name, k, reserve, monkeypatch):
    batch, start = k + 3, 63
    cfg = config_for(name, hidden_size=shape.hidden, dfly_enable_ihc=True) if name == 'dfly' else config_for(name, hidden_size=shape.hidden)
    if name == 'dflash':
        cfg = replace(cfg, block_size=k + 1)
    weights, bindings = checkpoint(name, cfg)
    ids, epochs = tuple(range(batch)), tuple(range(batch))
    taps = {l: torch.zeros((batch, start, *((4,) if name == 'dfly' else ()), shape.hidden), dtype=torch.bfloat16)
            for l in cfg.hidden_state_layers}
    budgets = torch.full((batch,), 96, dtype=torch.int32)
    budgets[0], budgets[1] = 0, 1
    state = DecodeTensorState(ids, epochs, torch.full((batch,), start, dtype=torch.int32), budgets,
                             budgets == 0, torch.full((batch,), 7, dtype=torch.int64), taps, (2,))
    primary, aux = pool(shape, batch), pool(shape, batch, True) if shape.auxiliary_layers else None
    gpu = KV.DualKVCacheCoordinator(primary, aux) if aux else primary
    admission = create_decode_admission_config(page_size=64, speculative_algorithm=name,
        speculative_num_tokens=k, decode_page_crossing_reserve=reserve)
    # Exact current context plus the next clamped verify, then H page crossings.
    pages = [admission.initial_pages(start, start + int(budgets[i])) for i in ids]
    assert pages == [1, 1, *([2 + reserve] * (batch - 2))]
    before_free = gpu.free_page_count_fast()
    assert gpu.allocate_pages_for_sequences(ids, [n * 64 for n in pages])
    assert gpu.free_page_count_fast() == before_free - sum(pages)
    gpu.rebuild_page_table(ids)
    monkeypatch.setitem(GPU_GLOBALS, 'run_paged_kv_token_update_fused', cpu_page_write)
    dma = DecodeRoundAsyncChannel()
    scheduler = StepScheduler(transport=LocalSingleRankStepControlTransport(), async_dma=dma,
        page_size=64, max_step_tokens=k + 1, crossing_reserve_pages=reserve)
    scheduler.bind([SimpleNamespace(global_idx=i, current_context_length=start,
        decoded_length=0, original_prompt_length=start, max_decode_length=int(budgets[i]),
        host_token_capacity=256, gpu_pages_allocated=pages[i]) for i in ids], model_context_length=1024)
    control = scheduler.controller
    host_primary, host_aux = HostPool(), HostPool() if aux else None
    host = HOST.DualHostKVCoordinator(host_primary, host_aux) if aux else host_primary
    offload_events = []
    def append(**kw):
        if aux:
            task = host.async_append_decode_kv_to_host_variable_count_batched_kernel_dual(**kw)
            tasks = task.primary_task, task.aux_task
        else:
            kw.pop('auxiliary_entries')
            kw['entries'] = kw.pop('primary_entries')
            tasks = (HOST.async_append_decode_kv_to_host_variable_count_batched_kernel(host, **kw),)
        events = tuple(Event(False) for _ in tasks)
        offload_events.append((events, tasks))
        return dict(primary_event=events[0], aux_event=events[1] if aux else None,
                    tasks=tuple(NativeTaskResult(t) for t in tasks), keepalive_tensors=(kw,))
    offload = AcceptedKVOffload(positions=dict.fromkeys(ids, start), append=append, record_events=control.record_offload)
    embed, head = Embed(shape.hidden), Head()
    target = dict(embed_tokens=embed, lm_head=head, has_linear_attention_state=shape is KIMI,
                  supports_kda_spec_rollback=shape is KIMI)
    if name == 'mtp':
        target['mtp_head'] = bindings['mtp_decoder']
    if name == 'dfly':
        target.update(dfly_config=cfg, dfly_state_dict=weights)
    transactions = []
    if shape is KIMI:
        from batchgen.kv_cache.kda_state_gpu_manager import KDAStateGPUConfig, KDAStateGPUManager
        manager = KDAStateGPUManager(config=KDAStateGPUConfig(num_kda_layers=69, num_state_items=batch,
            num_heads=2, head_dim=4, conv_width=4, conv_dtype=torch.bfloat16), device='cpu')
        manager.initialize()
        manager.allocate_spec_checkpoint_workspace(batch, k + 1)
    def metadata(view, input_ids):
        return dict(view=view)
    def verify(input_ids, *, capture_layer_indices, view):
        width = input_ids.shape[1]
        slots = primary.page_table_slot_index_tensor
        for layer in shape.primary_layers:
            dims = (8, 64) if shape is GPT else (1, 576)
            values = input_ids[:, :, None, None].expand(batch, width, *dims).to(torch.bfloat16).contiguous()
            offload.write(view, primary, layer=layer, slots=slots, k=values, v=values if shape is GPT else None)
        if aux:
            for layer in shape.auxiliary_layers:
                values = torch.ones(batch, width, 1, 128, dtype=torch.float8_e4m3fn)
                scales = torch.full((batch, width), 0.25, dtype=torch.float32)
                offload.write(view, aux, layer=layer, slots=aux.page_table_slot_index_tensor,
                              k=values, scales=scales, auxiliary=True)
        logits = head(embed(input_ids))
        desired = torch.arange(batch).clamp(max=width)
        # Row i accepts i tokens. Final row has a mid-chain EOS.
        columns = torch.arange(width)[None]
        matches = torch.cat((input_ids[:, 1:], torch.full((batch, 1), 7, dtype=torch.int64)), dim=1)
        mismatch = torch.where(matches == 9, 10, 9)
        chosen = torch.where(columns < (desired - 1)[:, None], matches, mismatch).clone()
        chosen[-1, min(1, width - 1)] = 2
        logits.zero_().scatter_(-1, chosen[:, :, None], 8)
        captures = {l: torch.zeros((batch, width, *((4,) if name == 'dfly' else ()), shape.hidden), dtype=torch.bfloat16)
                    for l in capture_layer_indices}
        if shape is KIMI:
            transaction = KDATransaction(manager, width, 'checkpoint' if reserve else 'readonly_recompute')
            transactions.append(transaction)
            transaction.logits, transaction.captured_hidden_states = logits, captures
            return transaction
        if shape is GPT:
            return logits, captures
        if shape is HY:
            return dict(logits=logits.flatten(0, 1), captured_hidden_states={l: x.flatten(0, 1) for l, x in captures.items()})
        return SimpleNamespace(logits=logits, captured_hidden_states=captures)
    target['verify_multi_token' if shape is KIMI else 'verify_forward'] = verify
    prefill = SimpleNamespace(state=state, input_ids=torch.full((batch, start), 7, dtype=torch.int64))
    def events(acc, flags):
        # CPU buffers stand in for a completed pinned DMA. Read only after query.
        counts, completed = acc.counts.clone(), flags.clone()
        return StepEvents(Event(), Event(), lambda: (tuple(int(x) for x in counts.numpy()), tuple(bool(x) for x in completed.numpy())))
    executor = create_runtime_decode_step_executor(model=target_model(shape, target),
        model_name=shape.name, speculative_algorithm=name, algorithm_config=cfg, state=state, prefill_view=prefill,
        verify_metadata=metadata, compact_fn=compact, event_factory=events, kv_offload=offload,
        resume_view=lambda seqs: prefill, load_config={'state_dict': weights}, engine_bindings=bindings,
        policy_options={'acceptance_threshold': 0}, max_cache_tokens=256)
    scheduler.executor = executor
    delivered = []
    for step in range(4):
        if step == 3:
            executor.policy.acceptance_threshold = 1
            executor.policy.acceptance_ema = 0
        output = scheduler.plan(step)
        with monkeypatch.context() as guard:
            guard.setattr(torch.Tensor, 'item', lambda *a: pytest.fail('item in hot path'))
            guard.setattr(torch.Tensor, 'tolist', lambda *a: pytest.fail('tolist in hot path'))
            outcome = scheduler.execute(output)
        assert outcome.device_tokens.shape[1] == (1 if step == 3 else k + 1)
        scheduler.launched(output, outcome.forward_handle)
        scheduler.offload(step)
        # No empty fence may permit reclamation before accepted-only append.
        assert len(offload_events) == step
        counts, completed = outcome.readback_handle.readback_fn()
        scheduler.harvested(step, counts, completed)
        delivered.extend((r.seq_id, step) for r in control.overlap_cycle(step_id=step, batch_key=ids, row_epochs=epochs))
        if step == 0:
            assert counts == tuple([0, 1, *range(2, k + 2), 2])
        for tx in transactions[-1:] if shape is KIMI else ():
            tx.assert_sequential_parity()
        events_pair, tasks = offload_events[-1]
        events_pair[0].ready = True
        for task in tasks:
            task.ready = True
        if aux:
            assert dma.poll_retired_offloads() == ()
            events_pair[1].ready = True
        assert len(dma.poll_retired_offloads()) == 1
    assert (1, 1) in delivered and (batch - 1, 1) in delivered
    assert all(step <= 2 for seq, step in delivered if seq in (1, batch - 1))
    assert host_primary.calls[0]['token_counts'] == tuple([0, 1, *range(2, k + 2), 2])
    assert not offload.pending and not dma.has_pending_offload_slots()
    assert embed.calls and head.calls
    if name == 'mtp':
        assert all(m['mtp_layer_idx'] == 78 and m['index_share_for_mtp_iteration'] for m in bindings['mtp_decoder'].metadata_seen)


@pytest.mark.parametrize('name,target,error', [
    ('dfly', {}, 'dfly_config'), ('mtp', {}, 'MTP weights'),
    ('unknown', {}, 'unknown speculative'),
    ('eagle3', {'has_linear_attention_state': True}, 'supports_kda_spec_rollback'),
    ('dflash', {'has_linear_attention_state': True, 'supports_kda_spec_rollback': False}, 'supports_kda_spec_rollback'),
])
def test_invalid_pairs_fail_before_loading(name, target, error):
    interface = dict(embed_tokens=Embed(8), lm_head=Head(), has_linear_attention_state=False,
                     verify_forward=lambda **kw: pytest.fail('verify at startup'))
    interface.update(target)
    with pytest.raises((ValueError, UnsupportedSpecModelError), match=error):
        create_runtime_decode_step_executor(speculative_algorithm=name,
            model=SimpleNamespace(get_spec_target_interface=lambda: interface), model_name=GPT.name,
            algorithm_config=None, state=None, prefill_view=None, verify_metadata=None,
            compact_fn=None, event_factory=None, kv_offload=None, resume_view=None)


def test_vanilla_composition_does_not_construct_target_or_algorithm(monkeypatch):
    from batchgen.speculative import composition
    from batchgen.speculative.vanilla_adapter import VanillaDecodeStepExecutor
    from tests.speculative.test_stage1_event_ring_and_adapters import state_for, EventFactory
    monkeypatch.setattr(composition, 'create_spec_algorithm', lambda *a, **kw: pytest.fail('vanilla loaded drafter'))
    executor = create_runtime_decode_step_executor(state=state_for(1), forward_fn=lambda view: None,
        compact_fn=compact, event_factory=EventFactory())
    assert type(executor) is VanillaDecodeStepExecutor


@pytest.mark.parametrize('reserve', [0, 1])
@pytest.mark.parametrize('shape', [GPT, GLM, HY, KIMI], ids=lambda s: s.name)
def test_exact_shared_prefix_onhold_release_and_resume(shape, reserve):
    from batchgen.sequence import SequenceStatus
    from batchgen.continuous_batching import BoundaryDecisions
    from tests.worker.test_stage4_exact_page_admission import sequence, context, leaf
    from tests.speculative.test_stage5_algorithms import build, make_state
    from batchgen.speculative.composition import SpecSequenceLifecycle
    from unittest.mock import Mock
    seqs = [sequence(i, ctx=127, budget=256, mapped=2 + reserve) for i in range(2)]
    for seq in seqs:
        seq.status = SequenceStatus.IN_DECODE
    ids = tuple(s.global_idx for s in seqs)
    primary, aux = pool(shape, 2), pool(shape, 2, True) if shape.auxiliary_layers else None
    gpu = KV.DualKVCacheCoordinator(primary, aux) if aux else primary
    keys = [[11, 100 + i, *([200 + i] if reserve else [])] for i in range(2)]
    aux_keys = [[51, 300 + i, *([400 + i] if reserve else [])] for i in range(2)]
    budget = [64 * (2 + reserve)] * 2
    if aux:
        gpu.allocate_pages_for_sequences_with_page_keys(ids, budget, KV.DualPoolPageKeys.from_rows(keys, aux_keys))
    else:
        gpu.allocate_pages_for_sequences_with_page_keys(ids, budget, keys)
    assert primary.count_exclusive_gpu_pages(ids[0]) == 1 + reserve
    assert primary.free_page_count_fast() == 8 - (3 + 2 * reserve)
    algorithm, _ = build('eagle3', dtype=torch.bfloat16)
    state = make_state(algorithm.cfg, b=2, ctx=3, dtype=torch.bfloat16, ids=ids, epochs=(7, 8))
    initial = SimpleNamespace(state=state, input_ids=torch.full((2, 3), 7, dtype=torch.int64))
    algorithm.on_prefill(initial, state.hidden_taps, state.last_tokens)
    resumed = replace(compact(state, torch.tensor([0]), batch_key=(ids[0],), row_epochs=(7,)), row_epochs=(9,))
    view = SimpleNamespace(state=resumed, input_ids=initial.input_ids[:1])
    observer = SpecSequenceLifecycle(algorithm, lambda requested: view)
    class Resident(set):
        def drop(self, uuid):
            self.discard(uuid)
        def mark_resident(self, uuid):
            self.add(uuid)
    ctx = replace(context(seqs), gpu_resident=Resident(s.uuid for s in seqs), lifecycle_observer=observer)
    module = leaf('boundary_executor', DualKVCacheCoordinator=KV.DualKVCacheCoordinator, _trajectory_slot=lambda *a: 0)
    decisions = BoundaryDecisions(completed_uuids=[], active_uuids=[s.uuid for s in seqs],
        host_growth_uuids=[], host_growth_pages=[], growth_feasible=False, host_evicted_uuids=[],
        onhold_uuids=[seqs[0].uuid], seqs_needing_extension=[], new_load_uuids=[],
        decode_uuids_final=[seqs[1].uuid])
    module.BoundaryExecutor().apply(ctx,
        module.CompletionIO(gather_completed_tokens=lambda ids: {}, report_completion=lambda *a, **kw: None),
        decisions, [s.uuid for s in seqs], [0, 1], gpu, None, {}, 64, SimpleNamespace(), 0, 0,
        register_async_load=lambda *a: None, kv_capacity_engine=Mock(), lifecycle_observer=observer)
    assert seqs[0].status == SequenceStatus.ON_HOLD
    assert ids[0] not in algorithm._rows
    assert primary.free_page_count_fast() == 8 - (2 + reserve)
    if aux:
        gpu.allocate_pages_for_sequences_with_page_keys(ids[:1], budget[:1], KV.DualPoolPageKeys.from_rows(keys[:1], aux_keys[:1]))
    else:
        gpu.allocate_pages_for_sequences_with_page_keys(ids[:1], budget[:1], keys[:1])
    observer.on_sequences_resumed(ids[:1])
    assert algorithm._rows[ids[0]][0] == 9
    assert primary.free_page_count_fast() == 8 - (3 + 2 * reserve)
    observer.on_sequences_finished(ids)
    assert algorithm.stats()['active_sequences'] == 0


@pytest.mark.parametrize('width', [1, 4, 16])
@pytest.mark.parametrize('layout', ['batched', 'flat', 'flat_singleton', 'glm_named', 'ihc'])
def test_target_capture_normalization_including_policy_zero(width, layout):
    from batchgen.speculative.composition import TargetVerifyAdapter
    from batchgen.contracts.spec_algorithm import SpecDraftPlan
    batch = 2
    shape = (batch, width, 4, 8) if layout == 'ihc' else (batch, width, 8)
    expected = torch.arange(torch.tensor(shape).prod()).reshape(shape).to(torch.bfloat16)
    if layout in ('flat', 'ihc'):
        captured = expected.flatten(0, 1)
    elif layout in ('flat_singleton', 'glm_named'):
        captured = expected.reshape(batch * width, 1, 8)
    else:
        captured = expected
    adapter = TargetVerifyAdapter(verify=lambda **kw: SimpleNamespace(
        logits=torch.zeros(batch, width, 23),
        captured_hidden_states={('capture_layer_007_hidden' if layout == 'glm_named' else 7): captured}),
        metadata=lambda *a: {}, capture_layer_indices=(7,))
    result = adapter(SimpleNamespace(state=SimpleNamespace(last_tokens=torch.ones(batch, dtype=torch.int64))),
                     SpecDraftPlan(width - 1, torch.ones(batch, width - 1, dtype=torch.int64)))
    assert torch.equal(result.hidden_taps[7], expected)


def test_native_glm_mtp_head_and_named_target_captures(glm_model_ns):
    from tests.models.test_glm53_spec_seam import tiny_config, make_capture_model, context as build_context
    from tests.speculative.test_stage5_algorithms import make_state, make_view

    model = glm_model_ns['Glm5ForCausalLM'](tiny_config(), load_mtp_layer=True)
    model.model = make_capture_model(glm_model_ns)
    observed = []

    class Attention(torch.nn.Module):
        def forward_verify(self, x, ctx):
            assert ctx.topk_indices is not None
            observed.append(x.shape)
            return x * 0.25

    model.mtp_head.self_attn = Attention()
    cfg = config_for('mtp', vocab_size=17)
    state = make_state(cfg, b=2)
    prefill = SimpleNamespace(state=state, input_ids=torch.ones(2, 3, dtype=torch.int64))

    def mtp_context(*, positions, context: object, metadata):
        assert metadata['mtp_layer_idx'] == 78
        assert metadata['index_share_for_mtp_iteration'] is True
        batch, width = positions.shape
        native = build_context(batch, width)
        native.topk_indices = torch.arange(4).expand(batch * width, -1)
        # Native writer substitute: the separate seam suite checks MLA
        # projection, sparse index sharing and the layer-78 page manager.
        kv = torch.zeros(batch, width, cfg.num_key_value_heads, cfg.head_dim)
        return native, lambda: (kv, kv.clone())

    def metadata(view, inputs):
        return dict(cache_seqlens=view.state.cache_seqlens + inputs.shape[1],
                    primary_slot_indices=torch.arange(2), aux_slot_indices=torch.arange(2),
                    primary_manager=object(), aux_manager=object(), max_seqlen=128)

    offload = SimpleNamespace(begin=lambda view: None, retire=lambda plan, outcome: None)
    executor = create_runtime_decode_step_executor(speculative_algorithm='mtp', model=model,
        model_name=GLM.name, algorithm_config=cfg, state=state, prefill_view=prefill,
        verify_metadata=metadata, compact_fn=compact,
        event_factory=lambda acc, flags: StepEvents(Event(), Event(), lambda: (
            tuple(int(x) for x in acc.counts.numpy()), tuple(bool(x) for x in flags.numpy()))),
        kv_offload=offload, resume_view=lambda ids: prefill,
        engine_bindings={'mtp_context_provider': mtp_context}, max_cache_tokens=64)
    assert executor.algorithm.head.native_head is model.mtp_head
    plan = make_view(state, 1).plan
    outcome = executor.launch_step(plan, executor.prepare_step(plan))
    retired = executor.harvest_retired_step(outcome)
    assert all(1 <= n <= 2 for n in retired.retired_token_counts)
    assert observed == [torch.Size([4, 1, 8]), torch.Size([2, 1, 8]), torch.Size([4, 1, 8])]
    assert executor.state.hidden_taps[77].shape == (2, 2, 8)


@pytest.mark.parametrize('budget', [0, 10**9])
@pytest.mark.parametrize('name,k', [('eagle3', 3), ('dflash', 15)])
def test_real_kimi_interface_transaction_in_composed_executor(name, k, budget):
    from tests.models.test_kimi_k31_spec_and_kda_rollback import tiny_model, manager, pools, snapshot, CallableEmbedding, CallableHead
    from tests.speculative.test_stage5_algorithms import make_state
    model = tiny_model(93)
    model.model.embed_tokens = CallableEmbedding(model.model.embed_tokens)
    model.lm_head = CallableHead(model.lm_head)
    kda_layers = [i for i in range(93) if i not in KIMI.primary_layers]
    mapping = [kda_layers.index(i) if i in kda_layers else -1 for i in range(93)]
    mgr = manager(layers=69, slots=2, dtype=torch.float32, mapping=mapping)
    mgr.allocate_spec_checkpoint_workspace(2, k + 1)
    for layer in model.model.layers:
        if layer.is_linear_attn:
            layer.self_attn.state_manager = mgr
    cfg = config_for(name, vocab_size=24)
    weights, bindings = checkpoint(name, cfg)
    # This supplement runs real target layer bodies at reduced compute width;
    # the matrix above separately pins all released widths and cache geometry.
    model = model.to(torch.bfloat16)
    # KDA reference projections and recurrent state use FP32 in this fixture.
    model = model.float()
    weights = {key: value.float() for key, value in weights.items()}
    state = make_state(cfg, b=2, ctx=1, dtype=torch.float32)
    state = replace(state, remaining_budget=torch.tensor([0, 2], dtype=torch.int32), row_finished_mask=torch.tensor([True, False]))
    prefill = SimpleNamespace(state=state, input_ids=torch.ones(2, 1, dtype=torch.int64))
    transaction_inputs = []
    interface = model.get_spec_target_interface()
    original_verify = interface.verify_multi_token
    def verify(**kw):
        result = original_verify(**kw)
        transaction_inputs.append(result)
        return result
    interface.verify_multi_token = verify
    # Resolve the exact real interface once for this phase.
    model.get_spec_target_interface = lambda: interface
    class Offload:
        def begin(self, view):
            pass
        def retire(self, plan, outcome):
            pass
    def metadata(view, inputs):
        return dict(slot_indices=torch.arange(2, dtype=torch.int32), checkpoint_budget_bytes=budget,
                    mla_verify_inputs={i: {} for i in KIMI.primary_layers},
                    mla_verify_fn=lambda module, hidden, **kw: SimpleNamespace(attn_output=hidden * 0.01))
    def events(acc, flags):
        return StepEvents(Event(), Event(), lambda: (tuple(int(x) for x in acc.counts.numpy()), tuple(bool(x) for x in flags.numpy())))
    executor = create_runtime_decode_step_executor(speculative_algorithm=name, model=model, model_name=KIMI.name,
        algorithm_config=cfg, state=state, prefill_view=prefill, verify_metadata=metadata,
        compact_fn=compact, event_factory=events, kv_offload=Offload(), resume_view=lambda ids: prefill,
        load_config={'state_dict': weights}, engine_bindings=bindings, max_cache_tokens=64)
    from batchgen.contracts.decode_step import DecodeStepPlan
    plan = DecodeStepPlan(0, k, k + 1, k + 1, state.batch_key, state.row_epochs, (1, 1), (1, 3), (64, 64))
    before = snapshot(mgr)
    outcome = executor.launch_step(plan, executor.prepare_step(plan))
    retired = executor.harvest_retired_step(outcome)
    assert retired.retired_token_counts[0] == 0
    assert 1 <= retired.retired_token_counts[1] <= 2
    assert transaction_inputs[0].tier == ('checkpoint' if budget else 'readonly_recompute')
    assert interface._pending is None
    assert all(torch.equal(old[:, 0], live[:, 0]) for old, live in zip(before, pools(mgr)))
    assert any(not torch.equal(old[:, 1], live[:, 1]) for old, live in zip(before, pools(mgr)))
    assert model.model.embed_tokens.calls and model.lm_head.calls
    # A failure after successful target verification must abort its transaction
    # and leave every live state bit unchanged, including the prior commit.
    committed = snapshot(mgr)
    def reject(*args):
        raise ValueError('invalid acceptance')
    executor.algorithm.accept = reject
    next_plan = replace(plan, step_id=1, ctx_upper=(3, 3))
    with pytest.raises(ValueError, match='invalid acceptance'):
        executor.launch_step(next_plan, executor.prepare_step(next_plan))
    assert interface._pending is None
    assert all(torch.equal(a, b) for a, b in zip(committed, pools(mgr)))
