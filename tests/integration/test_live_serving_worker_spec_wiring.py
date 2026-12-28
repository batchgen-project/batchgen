"""Live worker method bodies with CPU substitutes at native/CUDA boundaries.

This suite checks serving wiring and state transitions, not GPU performance or
released-checkpoint numerical parity. No CUDA initialization is permitted.
"""
from __future__ import annotations

import ast
import builtins
import functools
import json
import logging
import math
import os
import time
from concurrent.futures import Future
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file

from tests.triton_cpu_stub import install_triton_cpu_stub

install_triton_cpu_stub()
from batchgen.worker.engine import composition_root
from batchgen.models.spec_verify_contexts import (
    BoundedVerifyWriter,
    ServingVerifyContexts,
)
from batchgen.worker import decode_engine
from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel
from batchgen.worker.decode_state import DecodeRuntimeState
from batchgen.worker.prefix_reuse_state import PrefixReuseState
from batchgen.worker.spec_serving_stepper import (
    AcceptedHostKVAppend,
    SpecServingStepper,
)
from batchgen.worker.spec_tap_store import SpecHiddenTapStore
from batchgen.worker.step_control_transport import (
    LocalSingleRankStepControlTransport,
)
from batchgen.worker.step_scheduler import StepScheduler
from batchgen.worker.vanilla_stepper import (
    DecodeForwardInputs,
    VanillaDecodeStepper,
)
from tests.speculative.test_stage5_algorithms import (
    DFlashBlockDrafter,
    Eagle3DraftHead,
    config_for,
)
from tests.worker.test_stage3_per_step_decode_loop import (
    NativeTask,
    ring_for,
    sequence,
    worker_for,
)

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'batchgen/worker/engine/batchgen_worker.py'
TREE = ast.parse(SOURCE.read_text())
WORKER = next(n for n in TREE.body if isinstance(n, ast.ClassDef) and n.name == 'BatchGenWorker')


ENGINE_TREE = ast.parse(Path(decode_engine.__file__).read_text())
DECODE_LOOP = next(n for n in ENGINE_TREE.body if isinstance(n, ast.FunctionDef)
                   and n.name == "run_decoupled_gpu_decode")


def engine_method(name, **overrides):
    from types import FunctionType
    fn = getattr(decode_engine, name)
    method = FunctionType(fn.__code__, {**vars(decode_engine), **overrides}, name, fn.__defaults__)
    method.__kwdefaults__ = fn.__kwdefaults__
    return method


def worker_method(name, **namespace):
    method = next(n for n in WORKER.body if isinstance(n, ast.FunctionDef) and n.name == name)
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), method], type_ignores=[])
    values = dict(_decode_engine=decode_engine, torch=torch, logging=logging, os=os, functools=functools, math=math, time=time)
    values.update(namespace)
    exec(compile(ast.fix_missing_locations(module), str(SOURCE), 'exec'), values)
    return values[name]


@pytest.fixture(autouse=True)
def no_cuda(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('CUDA execution is forbidden in CPU serving tests')
    monkeypatch.setattr(torch.cuda, '_lazy_init', forbidden)
    monkeypatch.setattr(torch.cuda, 'init', forbidden)
    monkeypatch.setattr(torch.cuda, 'synchronize', forbidden)
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def checkpoint(tmp_path, name, cfg=None):
    cfg = config_for(name) if cfg is None else cfg
    head = (Eagle3DraftHead if name == 'eagle3' else DFlashBlockDrafter)(cfg).bfloat16()
    save_file(head.state_dict(), str(tmp_path / 'model.safetensors'))
    (tmp_path / 'config.json').write_text(json.dumps(asdict(cfg)))
    return str(tmp_path)


def startup(monkeypatch, *, algorithm=None, model='gpt-oss-120b', path=None, worker_args=None):
    """Execute the complete __init__; replace native registrations, not its spec branch."""
    method = next(n for n in WORKER.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
    args = {n.attr: None for n in ast.walk(method) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == 'args'}
    args.update(kv_dtype="bfloat16", global_rank=0, local_rank=0, world_size=1, local_world_size=1, device=0,
                model_name=model, speculative_algorithm=algorithm, speculative_draft_model=path,
                speculative_num_tokens=None if algorithm is None else (15 if algorithm == 'dflash' else 1),
                speculative_kda_checkpoint_budget_bytes=0,
                decode_page_crossing_reserve=0, global_host_kv_cache_size_gb=1, host_kv_chunk_size=64,
                gpu_memory_frac=0.9, input_ids_pool_size_gb=0.1, dist_init_addr='localhost:0',
                kda_record_map_memfd_pid=-1, kda_record_map_memfd_fd=-1)
    if worker_args is not None:
        args.update(vars(worker_args))
    names = {n.id for n in ast.walk(method) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    namespace = {n: Mock(name=n) for n in names if n not in vars(builtins)}
    namespace.update(torch=torch, logging=logging, os=os, time=time,
                     PrefixReuseState=PrefixReuseState,
                     DualHostKVCoordinator=NS(from_budget=lambda **kw: None),
                     build_host_kv_config=lambda **kw: NS(page_size_tokens=64),
                     get_debug_key_registry=lambda: NS(from_wire=lambda _: NS(to_wire=lambda: {'values': {}})))
    import sys

    import batchgen.prefix_reuse.config as prefix
    monkeypatch.setattr(prefix, 'host_kv_page_bytes_all_layers', lambda *a: 1024)
    monkeypatch.setattr(torch.cuda, 'set_device', lambda *a: None)
    monkeypatch.setitem(
        sys.modules,
        'batchgen.worker.replica_transport_engine',
        NS(CrossNodeTransport=lambda: NS(plan=None, stop=lambda: None)),
    )
    worker = NS(_recover_recurrent_record_orphans=lambda: None, _prefill_deployment_config=Mock())
    worker._initialize_tap_store = lambda: worker_method('_initialize_tap_store')(worker)
    worker_method('__init__', **namespace)(worker, NS(**args))
    return worker


@pytest.mark.parametrize('name,model', [('eagle3','gpt-oss-120b'), ('dflash','gpt-oss-120b'), ('mtp','GLM-5.3'), ('dfly','HY4-A49B')])
def test_actual_startup_accepts_supported_provider(monkeypatch, tmp_path, name, model):
    path = checkpoint(tmp_path, name) if name in ('eagle3', 'dflash') else None
    worker = startup(monkeypatch, algorithm=name, model=model, path=path)
    assert worker._spec_settings.algorithm == name
    if name == 'dfly':
        assert worker.spec_tap_store is None
        from batchgen.models.hy.hy_v4.config import HyV4Config
        worker.loaded_model_config = HyV4Config(dfly_config=dict(
            dfly_num_hidden_layers=1, dfly_block_size=7, dfly_target_kv_layers=[70],
            dfly_target_index_layer=[70]))
        worker_method('_bind_dfly_target')(worker)
        assert worker.spec_tap_store.capture_layer_indices == (70,)
        assert worker._prefix.tap_store is worker.spec_tap_store
    assert worker.spec_tap_store.capture_layer_indices
    assert worker.spec_tap_store.retain_hidden_history == (name != 'dfly')
    assert worker.spec_tap_store.retain_selection_history == (name != 'dfly')
    assert worker._spec_runtime is None  # Loads with target decode weights, before pool sizing.


@pytest.mark.parametrize('name', ['mtp', 'dfly', 'unknown', 'eagle3', 'dflash'])
def test_actual_startup_rejects_invalid_pair_or_missing_checkpoint(monkeypatch, name):
    with pytest.raises(ValueError):
        startup(monkeypatch, algorithm=name)


def test_actual_vanilla_startup_and_stepper(monkeypatch):
    worker = startup(monkeypatch)
    assert worker._spec_settings is None
    assert worker.spec_tap_store.capture_layer_indices == ()
    original_import = builtins.__import__

    def vanilla_import(name, *args, **kwargs):
        if name == 'batchgen.worker.spec_serving_stepper':
            pytest.fail('vanilla stepper must not import the speculative adapter')
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', vanilla_import)
    factory = worker_method('_create_serving_decode_stepper', execute_decode_step_forward_and_sample=Mock())
    stepper = factory(worker, boundary_transport=None, forward_inputs=DecodeForwardInputs(), gpu_manager=None, async_dma=None)
    assert isinstance(stepper, VanillaDecodeStepper)


class CPUModel(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = NS(hidden_size=cfg.hidden_size, dfly_config={})
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=torch.bfloat16)
        self.lm_head = torch.nn.Linear(cfg.hidden_size, cfg.vocab_size, dtype=torch.bfloat16)
        self.cfg = cfg
        self.calls = []

    def get_spec_target_interface(self):
        return dict(embed_tokens=self.model.embed_tokens, lm_head=self.lm_head,
                    has_linear_attention_state=False, verify_forward=self.verify_forward)

    def verify_forward(self, input_ids, capture_layer_indices, verify_context):
        self.calls.append(input_ids.clone())
        b, width = input_ids.shape
        kv = torch.ones(b, width, 1, 4, dtype=torch.bfloat16)
        verify_context.write(0, kv, kv)
        logits = torch.zeros(b, width, self.cfg.vocab_size)
        # Match every proposed token to exercise full acceptance, then a bonus.
        if width > 1:
            logits[:, :-1].scatter_(2, input_ids[:, 1:, None], 10)
        logits[:, -1, 7] = 10
        taps = {i: torch.ones(b, width, self.cfg.hidden_size, dtype=torch.bfloat16) for i in capture_layer_indices}
        return logits, taps


class DevicePool:
    def __init__(self, rows):
        self.page_table_slot_index_tensor = torch.arange(rows - 1, -1, -1, dtype=torch.int32)
        self.config = NS(page_size_tokens=64, num_pages=max(1, rows * 4))
        self.calls = []

    def update_layer_decode_tokens(self, *args, **kwargs):
        self.calls.append((args, kwargs))


class HostPool:
    def __init__(self):
        self.calls, self.tasks = [], []

    def async_append_decode_kv_to_host_variable_count_batched_kernel(self, **kwargs):
        self.calls.append(kwargs)
        task = NativeTask(ready=True)
        self.tasks.append(task)
        return task


def live_runtime(tmp_path, monkeypatch, name='eagle3', rows=2, *, settings=None, reserve=0):
    if settings is None:
        path = checkpoint(tmp_path, name)
        settings = composition_root.resolve_serving_spec_settings(model_name='gpt-oss-120b', algorithm=name,
                            draft_path=path, num_tokens=3 if name == 'eagle3' else 15)
    store = SpecHiddenTapStore(settings.capture_layer_indices)
    model = CPUModel(settings.config)
    runtime = composition_root.create_serving_spec_runtime(settings=settings, model=model, store=store,
                device='cpu', max_cache_tokens=128, max_rows=rows, eos_token_ids=(2,))
    seqs = [sequence(i, budget=12) for i in range(rows)]
    for seq in seqs:
        seq.ignore_eos = True
        store.capture(seq.uuid, {i: torch.ones(7, 8, dtype=torch.bfloat16) for i in settings.capture_layer_indices},
                      torch.ones(7, dtype=torch.int64), 7)
    host, pool, dma = HostPool(), DevicePool(rows), DecodeRoundAsyncChannel()
    from batchgen.worker import decode_engine
    deps = worker_for(seqs, settings.num_tokens + 1)
    worker = NS(
        rank=0, rank_ctx=deps.rank_ctx, _decode_state=deps.decode_state, _completion_ctx=deps.completion_ctx,
        _traj=deps.traj_store, max_step_tokens=settings.num_tokens + 1,
        _kv_state=NS(host_paged_kv_worker_view=host),
        _phase_runtime=NS(server_layout=NS(decode=NS(attention=NS(group_size=1)))),
        global_batch=NS(get_sequence={seq.uuid: seq for seq in seqs}.get),
        _begin_deferred_decode_step=functools.partial(decode_engine.begin_deferred_decode_step, deps),
        _consume_deferred_decode_tokens=functools.partial(decode_engine.consume_deferred_decode_tokens, deps),
        _trajectory_decoded_tokens=lambda seq: deps.traj_store.decoded_tokens_for_sequence(seq.uuid),
    )
    worker._spec_settings, worker._spec_runtime = settings, runtime
    worker._ensure_spec_runtime = Mock()
    worker.world_size = 1
    worker.torch_device = torch.device('cpu')
    worker.parallel_manager = NS()
    worker._weight_passes = NS(begin=Mock(), end=Mock())
    worker._step_control_transport = LocalSingleRankStepControlTransport()
    worker._step_boundary_transport = LocalSingleRankStepControlTransport()
    worker._decode_attn_tp_size = lambda: 1
    worker.host_paged_kv_worker_view, worker.model_context_length = host, 128
    lookup = worker_method('_lookup_owned_logprob_history')
    worker._lookup_owned_logprob_history = lambda u: lookup(worker, u)
    # Actual worker factory injects its runtime and event channel into the stepper.
    factory = worker_method('_create_serving_decode_stepper', DualKVCacheCoordinator=type('DualGPU', (), {}),
                            DualHostKVCoordinator=type('DualHost', (), {}))
    stepper = factory(worker, boundary_transport=worker._step_boundary_transport, forward_inputs=DecodeForwardInputs(), gpu_manager=pool, async_dma=dma)
    control = StepScheduler(transport=LocalSingleRankStepControlTransport(), async_dma=dma,
                           page_size=64, max_step_tokens=settings.num_tokens + 1, crossing_reserve_pages=reserve, executor=stepper)
    worker._decode_state.bind_step_scheduler(control)
    control.bind(seqs, model_context_length=128)
    return worker, control, seqs, store, runtime, pool, host, dma


def retire_step(worker, control, seqs, step):
    plan = control.plan(step)
    out = control.execute(plan)
    ring = ring_for(len(seqs), worker.max_step_tokens)
    slot = ring.launch(out.device_tokens, len(seqs), None, out.device_token_counts)
    control.launched(plan, ring.event(slot))
    control.offload(step)
    pending = worker._begin_deferred_decode_step(list(range(len(seqs))), seqs, slot, len(seqs), step)
    tokens, counts = ring.read_tokens_and_counts(slot, len(seqs))
    worker._consume_deferred_decode_tokens(pending, tokens, counts)
    return counts


def test_committed_four_token_block_stops_at_first_cpu_repetition(tmp_path, monkeypatch):
    worker, control, seqs, store, runtime, _, host, dma = live_runtime(tmp_path, monkeypatch, rows=1)
    retire = Mock(wraps=store.retire)
    monkeypatch.setattr(store, "retire", retire)
    seq = seqs[0]
    seq.ignore_eos = False
    seq._rep_last_token, seq._rep_count = 9, 31
    monkeypatch.setattr(runtime.algorithm.head, 'greedy_project',
                        lambda hidden, head: torch.full(hidden.shape[:-1], 9, dtype=torch.int64))
    before_tokens = worker._trajectory_decoded_tokens(seq).numel()
    before_length = seq.decoded_length
    applied = Mock(wraps=decode_engine.apply_decode_row_token)
    monkeypatch.setattr(decode_engine, "apply_decode_row_token", applied)
    # This runs the real retire_tokens + control.harvested after a device
    # commit of four tokens, with repetition triggered by the first one.
    assert retire_step(worker, control, seqs, 0) == [4]
    assert retire.call_args.args[3] == [1]
    assert retire.call_args.kwargs == {"raw_counts": [4]}
    assert seq._rep_detected and seq.eos_reached
    assert seq.decoded_length == before_length + 1
    assert worker._trajectory_decoded_tokens(seq).numel() == before_tokens + 1
    assert applied.call_count == 1
    assert host.calls[-1]['token_counts'] == (1,)
    assert runtime.offload.positions[seq.global_idx] == 8
    assert store.entries[seq.uuid].input_ids.numel() == 8
    assert store.entries[seq.uuid].last_token == 9
    assert control.controller.rows[0].decoded_confirmed == seq.decoded_length
    assert control.controller.rows[0].ctx_confirmed == seq.current_context_length
    assert runtime.executor.state.cache_seqlens.tolist() == [8]
    assert runtime.executor.state.row_finished_mask.tolist() == [True]
    assert not control._pending_readbacks and not runtime.pending_taps
    assert not control.executor._launches and not runtime.offload.pending
    dma.poll_retired_offloads()
    dma.require_retired_offloads()
    control.bind([], model_context_length=128)
    assert not control.controller.rows


def test_live_scheduler_applies_voted_depth_without_a_second_collective(tmp_path, monkeypatch):
    from batchgen.contracts.decode_step import StepActionFlags
    worker, control, seqs, _, runtime, _, _, _ = live_runtime(tmp_path, monkeypatch, rows=1)
    monkeypatch.setattr(runtime.control, '_gather', Mock(side_effect=AssertionError('steady gather')))
    for step, depth in ((0, 3), (1, 0)):
        if step:
            runtime.executor.policy.policy.acceptance_ema = 0
        vote = control.vote(step, StepActionFlags.NONE)
        assert vote.proposed_draft_k == depth
        resolution = control.poll_commit()
        control.apply(resolution)
        assert runtime.control.agreed_depth == depth
        assert retire_step(worker, control, seqs, step) == [depth + 1]
        assert runtime.model.calls[-1].shape[1] == depth + 1


def test_voted_zero_depth_survives_boundary_rebind_and_launch(tmp_path, monkeypatch):
    from batchgen.contracts.decode_step import StepActionFlags
    worker, control, seqs, _, runtime, _, _, dma = live_runtime(tmp_path, monkeypatch, rows=1)
    control.boundary_transport = worker._step_boundary_transport
    control.vote(0, StepActionFlags.NONE)
    control.apply(control.poll_commit())
    assert retire_step(worker, control, seqs, 0) == [4]
    runtime.executor.policy.policy.acceptance_ema = 0
    vote = control.vote(1, StepActionFlags.PHASE_INTERRUPT_REQUESTED)
    assert vote.proposed_draft_k == 0
    resolution = control.poll_commit()
    control.apply(resolution)
    assert runtime.control.agreed_depth == 0
    dma.poll_retired_offloads()
    control.begin_boundary_fence(1)
    assert control.poll_boundary_fence(1)
    control.bind(seqs, model_context_length=128)
    assert runtime.control.agreed_depth == 0
    assert retire_step(worker, control, seqs, 1) == [1]
    assert runtime.model.calls[-1].shape[1] == 1


def test_cpu_stop_discards_an_already_launched_lookahead_block(tmp_path, monkeypatch):
    worker, control, seqs, store, runtime, _, host, dma = live_runtime(tmp_path, monkeypatch, rows=1)
    seq = seqs[0]
    seq.ignore_eos = False
    seq._rep_last_token, seq._rep_count = 9, 31
    monkeypatch.setattr(runtime.algorithm.head, 'greedy_project',
                        lambda hidden, head: torch.full(hidden.shape[:-1], 9, dtype=torch.int64))
    assert not control.executor.retire_before_launch
    pending = []
    for step in (0, 1):
        plan = control.plan(step)
        outcome = control.execute(plan)
        ring = ring_for(1, 4)
        slot = ring.launch(outcome.device_tokens, 1, None, outcome.device_token_counts)
        control.launched(plan, ring.event(slot))
        control.offload(step)
        retired = worker._begin_deferred_decode_step([0], seqs, slot, 1, step)
        pending.append((retired, ring.read_tokens_and_counts(slot, 1)))
    for retired, (tokens, counts) in pending:
        worker._consume_deferred_decode_tokens(retired, tokens, counts)
    assert [step.accepted_counts for step, _ in pending] == [(1,), (0,)]
    assert [call['token_counts'] for call in host.calls] == [(1,), (0,)]
    assert seq.decoded_length == control.controller.rows[0].decoded_confirmed == 2
    assert store.entries[seq.uuid].input_ids.numel() == 8
    assert runtime.executor.state.cache_seqlens.tolist() == [8]
    assert not control._pending_readbacks and not runtime.pending_taps
    dma.poll_retired_offloads()
    control.bind([], model_context_length=128)


def test_worker_spec_factory_borrows_only_boundary_group_and_stream(tmp_path, monkeypatch):
    worker, _, _, _, runtime, pool, _, dma = live_runtime(tmp_path, monkeypatch, rows=1)
    worker._step_control_transport = NS(process_group=object(), stream=object())
    worker._step_boundary_transport = NS(process_group=object(), stream=object())
    factory = worker_method('_create_serving_decode_stepper', DualKVCacheCoordinator=type('DualGPU', (), {}),
                            DualHostKVCoordinator=type('DualHost', (), {}))
    factory(worker, boundary_transport=worker._step_boundary_transport, forward_inputs=DecodeForwardInputs(), gpu_manager=pool, async_dma=dma)
    assert runtime.control.process_group is worker._step_boundary_transport.process_group
    assert runtime.control._gather_stream is worker._step_boundary_transport.stream
    assert runtime.control.process_group is not worker._step_control_transport.process_group


def test_worker_constructs_independent_nccl_transports(monkeypatch):
    from batchgen.worker.step_control_transport import (
        create_step_control_transport,
    )
    groups = []
    backends = {}
    def new_group(*, backend):
        assert backend in ("gloo", "nccl")
        group = object()
        groups.append(group)
        backends[group] = backend
        return group
    monkeypatch.setattr(torch.distributed, "new_group", new_group)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda group: backends[group])
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    entered_streams = []
    def fake_stream_ctx(s):
        entered_streams.append(s)
        return nullcontext()
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kw: object())
    monkeypatch.setattr(torch.cuda, "Event", lambda: object())
    monkeypatch.setattr(torch.cuda, "stream", fake_stream_ctx)
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda shape, **kw: empty(shape, dtype=kw["dtype"], device="cpu"))
    method = DECODE_LOOP
    construct = next(n for n in method.body if isinstance(n, ast.If)
                     and "deps.decode_state.control_transport is None" == ast.unparse(n.test))
    module = ast.Module(body=[construct], type_ignores=[])
    worker = NS(rank_ctx=NS(rank=0, world_size=2), torch_device="cuda",
                phase_ctx=NS(facts=NS(attn_tp_size=1)), decode_state=DecodeRuntimeState(), response_queue=None)
    namespace = dict(deps=worker, create_step_control_transport=create_step_control_transport,
                     CompletionDeliveryChannel=Mock())
    code = compile(ast.fix_missing_locations(module), str(SOURCE), "exec")
    exec(code, namespace)
    assert groups == [worker.decode_state.control_transport.process_group, worker.decode_state.boundary_transport.process_group]
    assert groups[0] is not groups[1]
    assert worker.decode_state.control_transport.name == "gloo"
    assert worker.decode_state.control_transport.stream is None
    assert worker.decode_state.boundary_transport.name == "side_stream_nccl"
    assert entered_streams == [worker.decode_state.boundary_transport.stream]
    assert LocalSingleRankStepControlTransport().stream is None
    exec(code, namespace)
    assert len(groups) == 2  # Transports live across decode rounds.


def step_wait_setup(loop):
    return [next(n for n in loop.body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == "_check_step_wait_deadline"
                         for t in n.targets))]


def wait_namespace(worker, clock):
    def on_shutdown(deps, task):
        worker._cohort_shutdown_observed = True
        worker._quiesce_decode_for_cohort_shutdown(task)

    requested = getattr(worker, "_cohort_shutdown_requested", lambda: False)
    state = DecodeRuntimeState()
    state.set_cumulative_iterations(worker._cumulative_decode_iterations)
    deps = NS(
        rank_ctx=NS(rank=worker.rank),
        step_timeout=worker.args.decode_step_timeout,
        rank_sync=NS(_cohort_shutdown_requested=requested, _cohort_shutdown_probe_value=requested),
        decode_state=state,
        completion_outlet=getattr(worker, "_completion_outlet", Mock())(),
        torch_device=getattr(worker, "torch_device", "cpu"),
        global_batch=getattr(worker, "global_batch", None), seq_table=NS(local_to_uuid={0: "row-0"}),
        completion_ctx=NS(model_context_length=getattr(worker, "model_context_length", None)),
    )
    return dict(
        deps=deps, make_step_wait_deadline=engine_method("make_step_wait_deadline", time=NS(monotonic=clock)),
        handle_decode_cohort_shutdown=on_shutdown,
        finish_deferred_decode_step=getattr(worker, "_finish_deferred_decode_step", decode_engine.finish_deferred_decode_step),
    )


def run_worker_boundary_rebind(worker, control, clock, *, pending_load, timer):
    """Execute the real worker deadline setup, rebind and shutdown catch."""
    method = DECODE_LOOP
    loop = next(n for n in method.body if isinstance(n, ast.While))
    boundary = next(n for n in loop.body if isinstance(n, ast.If)
                    and ast.unparse(n.test) == '_resolution.commit.action_flags & STEP_BOUNDARY_ACTIONS')
    rebind = next(i for i, n in enumerate(boundary.body) if isinstance(n, ast.ImportFrom)
                  and any(a.name == 'BoundaryGatherShutdown' for a in n.names))
    wrapper = ast.parse("def rebind_worker():\n    pass").body[0]
    wrapper.body = [*step_wait_setup(loop), *boundary.body[rebind:rebind + 2],
                    ast.Return(value=ast.Constant(value='bound'))]
    namespace = dict(**wait_namespace(worker, clock), step_control=control, time=NS(monotonic=clock), logging=logging,
                     pending_async_task=pending_load, _step_timer=timer, _step_split=None,
                     decode_uuids=['row-0'], batch=[0])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[])),
                 str(SOURCE), 'exec'), namespace)
    return namespace['rebind_worker']()


def boundary_gather_backend(monkeypatch, control, backend, *, stall_at=None):
    """Keep the production gather intact; replace only CUDA and transport APIs."""
    import torch.distributed as dist

    calls, events, works = [], [], []
    control.world_size = 2
    control._gather_host = torch.empty(2, dtype=torch.int64)
    monkeypatch.setattr(dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(dist, 'get_backend', lambda group: backend)

    def ready():
        return len(calls) != stall_at

    def gather(outputs, local, *, group, async_op=False):
        assert local.dtype == torch.int64
        assert group is control.process_group
        calls.append(local.clone())
        for output in outputs:
            output.copy_(local)
        if async_op:
            work_kwargs = dict(is_completed=Mock(side_effect=ready), wait=Mock())
            if backend == 'nccl':
                work_kwargs['block_current_stream'] = Mock()
            work = NS(**work_kwargs)
            works.append(work)
            return work

    monkeypatch.setattr(dist, 'all_gather', gather)
    if backend == 'nccl':
        class Group:
            pass

        monkeypatch.setattr(dist, 'ProcessGroup', Group)
        control.process_group = Group()
        control.device = torch.device('cuda')
        control._gather_stream = NS(synchronize=Mock(side_effect=AssertionError('stream synchronize')))
        empty = torch.empty

        def cpu_storage(*args, **kwargs):
            kwargs.pop('pin_memory', None)
            kwargs['device'] = 'cpu'
            return empty(*args, **kwargs)

        def event():
            value = NS(record=Mock(), query=Mock(side_effect=ready), synchronize=Mock())
            events.append(value)
            return value

        monkeypatch.setattr(torch, 'empty', cpu_storage)
        monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
        monkeypatch.setattr(torch.cuda, 'stream', lambda stream: nullcontext())
        monkeypatch.setattr(torch.cuda, 'Event', event)
    return calls, events, works


@pytest.mark.parametrize('backend', ['nccl', 'gloo'])
@pytest.mark.parametrize('stall_at', [1, 2, 3, 4, 5])
@pytest.mark.parametrize('shutdown', [False, True])
def test_boundary_rebind_stall_honors_worker_deadline_and_shutdown(
        tmp_path, monkeypatch, backend, stall_at, shutdown):
    worker, scheduler, _, _, runtime, _, _, _ = live_runtime(tmp_path, monkeypatch, rows=1)
    calls, events, works = boundary_gather_backend(monkeypatch, runtime.control, backend, stall_at=stall_at)
    worker.args = NS(decode_step_timeout=10)
    worker._cumulative_decode_iterations = 7
    worker._cohort_shutdown_requested = lambda: shutdown
    worker._quiesce_decode_for_cohort_shutdown = Mock()
    timer, pending_load = Mock(), object()
    clock = Mock(side_effect=[100, 111])
    if shutdown:
        assert run_worker_boundary_rebind(worker, scheduler, clock, pending_load=pending_load,
                                          timer=timer) == (['row-0'], [0])
        assert worker._cohort_shutdown_observed
        worker._quiesce_decode_for_cohort_shutdown.assert_called_once_with(pending_load)
        timer.finish.assert_called_once_with(None)
        assert clock.call_count == 1  # Shutdown takes precedence over timeout.
    else:
        with pytest.raises(TimeoutError, match=r'boundary spec gather timed out.*decode step 7.*decode_step_timeout=10'):
            run_worker_boundary_rebind(worker, scheduler, clock, pending_load=pending_load, timer=timer)
        worker._quiesce_decode_for_cohort_shutdown.assert_not_called()
        timer.finish.assert_not_called()
    assert len(calls) == stall_at
    if backend == 'nccl':
        assert len(events) == 1  # Reused across all of this boundary's gathers.
        assert events[0].record.call_count == stall_at
        events[0].record.assert_called_with(runtime.control._gather_stream)
        events[0].synchronize.assert_not_called()
        runtime.control._gather_stream.synchronize.assert_not_called()
    else:
        assert len(works) == stall_at
        works[-1].wait.assert_not_called()
        assert all(work.wait.call_count == 1 for work in works[:-1])


@pytest.mark.parametrize('backend', ['nccl', 'gloo'])
@pytest.mark.parametrize('poll', [False, True])
def test_boundary_gather_preserves_large_int64_values(tmp_path, monkeypatch, backend, poll):
    _, _, _, _, runtime, _, _, _ = live_runtime(tmp_path, monkeypatch, rows=1)
    _, events, works = boundary_gather_backend(monkeypatch, runtime.control, backend)
    deadline, shutdown = Mock(), Mock(return_value=False)
    runtime.control._require_wait_hooks = poll  # Exercise serving and legacy utility modes.
    hooks = dict(deadline_check=deadline, shutdown_probe=shutdown) if poll else {}
    for value in (2**53 + 17, -(2**53) - 9):
        assert runtime.control._gather(value, **hooks) == [value, value]
    deadline.assert_not_called()
    shutdown.assert_not_called()
    if backend == 'nccl':
        assert len(events) == 1 and events[0].record.call_count == 2
        assert events[0].synchronize.call_count == (0 if poll else 2)
    else:
        assert len(works) == (2 if poll else 0)
        assert all(work.wait.call_count == 1 for work in works)


def run_worker_commit_poll(worker, poll, clock, dma, *, timer=None):
    """Compile the real worker polling block without native loop setup."""
    method = DECODE_LOOP
    loop = next(n for n in method.body if isinstance(n, ast.While))
    start = next(i for i, n in enumerate(loop.body) if isinstance(n, ast.Assign)
                 and ast.unparse(n.value) == "step_control.poll_commit()")
    end = next(i for i in range(start, len(loop.body)) if isinstance(loop.body[i], ast.While))
    wrapper = ast.parse("def poll_worker():\n    pass").body[0]
    wrapper.body = [*step_wait_setup(loop), *loop.body[start:end + 1], ast.Return(value=ast.Name(id="_resolution", ctx=ast.Load()))]
    namespace = dict(**wait_namespace(worker, clock), step_control=NS(poll_commit=poll), async_dma=dma,
                     time=NS(monotonic=clock), logging=logging, pending_async_task=None,
                     _step_timer=timer, _step_split=None, decode_uuids=["row"], batch=[0])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[])), str(SOURCE), "exec"), namespace)
    return namespace["poll_worker"]()


@pytest.mark.parametrize("timeout", [None, 30])
def test_worker_commit_poll_warns_periodically_and_keeps_polling(caplog, timeout):
    resolution = object()
    poll = Mock(side_effect=[None, None, None, None, resolution])
    clock = Mock(side_effect=[100, 106, 107, 112, 113])
    dma = NS(poll_retired_offloads=Mock())
    worker = NS(rank=3, args=NS(decode_step_timeout=timeout), _cumulative_decode_iterations=7,
                _cohort_shutdown_requested=lambda: False)
    with caplog.at_level(logging.WARNING):
        assert run_worker_commit_poll(worker, poll, clock, dma) is resolution
    assert [record.getMessage() for record in caplog.records] == [
        "Rank 3: waiting 6.0s for step control poll_commit at decode step 7",
        "Rank 3: waiting 12.0s for step control poll_commit at decode step 7",
    ]
    assert dma.poll_retired_offloads.call_count == 4


def test_worker_commit_poll_times_out_dead_peer():
    worker = NS(rank=3, args=NS(decode_step_timeout=10), _cumulative_decode_iterations=7,
                _cohort_shutdown_requested=lambda: False)
    poll, dma = Mock(return_value=None), NS(poll_retired_offloads=Mock())
    with pytest.raises(TimeoutError, match=r"Rank 3: step control poll_commit timed out.*decode step 7"):
        run_worker_commit_poll(worker, poll, Mock(side_effect=[100, 111]), dma)
    assert poll.call_count == 1
    dma.poll_retired_offloads.assert_not_called()


def test_worker_commit_poll_fast_path_and_shutdown_do_not_wait():
    resolution = object()
    clock = Mock(return_value=100)
    worker = NS(rank=3, _cumulative_decode_iterations=7, args=NS(decode_step_timeout=10))
    assert run_worker_commit_poll(worker, Mock(return_value=resolution), clock, NS()) is resolution
    clock.assert_called_once_with()
    worker = NS(rank=3, _cumulative_decode_iterations=7, args=NS(decode_step_timeout=10),
                _cohort_shutdown_requested=lambda: True,
                _quiesce_decode_for_cohort_shutdown=Mock())
    timer = Mock()
    assert run_worker_commit_poll(worker, Mock(return_value=None), Mock(side_effect=[100]), NS(), timer=timer) == (["row"], [0])
    assert worker._cohort_shutdown_observed
    worker._quiesce_decode_for_cohort_shutdown.assert_called_once_with(None)
    timer.finish.assert_called_once_with(None)


def run_worker_step_waits(worker, control, clock, dma, *, pending_load=None, timer=None,
                          pending_step=None, ring=None, retire_before_launch=False, steady_readback=False):
    """Execute real step waits and optional overlapped readback with CPU events."""
    from batchgen.contracts.decode_step import STEP_BOUNDARY_ACTIONS

    method = DECODE_LOOP
    loop = next(n for n in method.body if isinstance(n, ast.While))
    start = next(i for i, n in enumerate(loop.body) if isinstance(n, ast.Assign)
                 and ast.unparse(n.value) == "step_control.poll_commit()")
    end = next(i for i in range(start, len(loop.body)) if isinstance(loop.body[i], ast.If)
               and ast.unparse(loop.body[i].test) == "_resolution.commit.action_flags & STEP_BOUNDARY_ACTIONS")
    boundary = loop.body[end]
    flush_end = next(i for i, n in enumerate(boundary.body) if isinstance(n, ast.If)
                     and "step_control.flush_completions" in ast.unparse(n.test))
    retire = next(n for n in loop.body if isinstance(n, ast.If)
                  and "retire_before_launch" in ast.unparse(n.test))
    assert loop.body.index(step_wait_setup(loop)[-1]) < loop.body.index(retire) < start
    wrapper = ast.parse("def wait_worker(_pending_step):\n    pass").body[0]
    wrapper.body = [*step_wait_setup(loop), retire, *loop.body[start:end],
                    ast.If(test=boundary.test, body=boundary.body[:flush_end + 1], orelse=[])]
    namespace = dict(**wait_namespace(worker, clock), step_control=control, async_dma=dma, time=NS(monotonic=clock),
                     logging=logging, pending_async_task=pending_load, _step_timer=timer or Mock(),
                     _step_split=None, decode_uuids=["row"], batch=[0], _control_sequences=[],
                     _executor=NS(retire_before_launch=retire_before_launch), _readback_ring=ring,
                     _DECODE_WAIT_COMPLETED="completed", _bad_rows_drain_due=False,
                     STEP_BOUNDARY_ACTIONS=STEP_BOUNDARY_ACTIONS)
    namespace["deps"].async_dma = dma
    if steady_readback:
        call = next(n for n in loop.body if isinstance(n, ast.Assign)
                    and isinstance(n.value, ast.Call) and ast.unparse(n.value.func) == "complete_decode_step_readback")
        wrapper.body.append(call)
        namespace.update(complete_decode_step_readback=engine_method("complete_decode_step_readback",
                         finish_deferred_decode_step=worker._finish_deferred_decode_step),
                         new_tokens=torch.zeros((1, 1), dtype=torch.int64), batch_sequences=[],
                         forward_start=0, _split_t0=0, _split_t1=0, _new_token_counts=None,
                         _fwd_ring=Mock(), _probe=None, _step_plan=object())
    exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[])), str(SOURCE), "exec"), namespace)
    return namespace["wait_worker"](pending_step)


def step_wait_fakes(phase, *, timeout=10, shutdown=False):
    from batchgen.contracts.decode_step import (
        StepActionFlags,
        StepControlCommit,
    )

    worker = NS(rank=3, args=NS(decode_step_timeout=timeout), _cumulative_decode_iterations=7,
                _cohort_shutdown_requested=lambda: shutdown,
                _quiesce_decode_for_cohort_shutdown=Mock(), _completion_outlet=Mock())
    resolution = NS(commit=StepControlCommit(7, StepActionFlags.PHASE_INTERRUPT_REQUESTED))
    control = NS(poll_commit=Mock(return_value=None if phase == "step control poll_commit" else resolution),
                 apply=Mock(), exchange_completions=Mock(), flush_completions=Mock(),
                 deliver=Mock(), begin_boundary_fence=Mock(),
                 poll_boundary_fence=Mock(return_value=phase != "boundary fence poll"))
    dma = NS(poll_retired_offloads=Mock(), has_pending_offload_slots=Mock(return_value=phase == "boundary DMA drain"))
    return worker, control, dma, resolution


WAIT_PHASES = ["step control poll_commit", "boundary DMA drain", "boundary fence poll"]


@pytest.mark.parametrize("phase", WAIT_PHASES)
def test_each_stalled_step_phase_times_out(phase):
    worker, control, dma, _ = step_wait_fakes(phase)
    with pytest.raises(TimeoutError, match=f"Rank 3: {phase} timed out after 11.0s at decode step 7"):
        run_worker_step_waits(worker, control, Mock(side_effect=[100, 111]), dma)
    dma.poll_retired_offloads.assert_not_called()
    if phase != "boundary fence poll":
        control.begin_boundary_fence.assert_not_called()


def test_boundary_load_drain_uses_step_timeout_without_offload_slots():
    worker, control, dma, _ = step_wait_fakes("boundary DMA drain")
    dma.has_pending_offload_slots.return_value = False
    load = NS(done=Mock(return_value=False))
    with pytest.raises(TimeoutError, match="boundary DMA drain timed out"):
        run_worker_step_waits(worker, control, Mock(side_effect=[100, 111]), dma, pending_load=load)
    control.begin_boundary_fence.assert_not_called()


@pytest.mark.parametrize("phase", WAIT_PHASES)
@pytest.mark.parametrize("timeout", [None, 30])
def test_each_step_wait_warns_periodically_and_can_finish(caplog, phase, timeout):
    worker, control, dma, resolution = step_wait_fakes(phase, timeout=timeout)
    if phase == "step control poll_commit":
        control.poll_commit.side_effect = [None, None, None, resolution]
    elif phase == "boundary DMA drain":
        dma.has_pending_offload_slots.side_effect = [True, True, True, False]
    else:
        control.poll_boundary_fence.side_effect = [False, False, False, True]
    with caplog.at_level(logging.WARNING):
        run_worker_step_waits(worker, control, Mock(side_effect=[100, 106, 107, 112]), dma)
    assert [record.getMessage() for record in caplog.records] == [
        f"Rank 3: waiting 6.0s for {phase} at decode step 7",
        f"Rank 3: waiting 12.0s for {phase} at decode step 7",
    ]


@pytest.mark.parametrize("phase", WAIT_PHASES)
def test_each_wait_honors_shutdown_before_deadline(phase):
    worker, control, dma, _ = step_wait_fakes(phase, shutdown=True)
    timer = Mock()
    assert run_worker_step_waits(worker, control, Mock(side_effect=[100]), dma, timer=timer) == (["row"], [0])
    assert worker._cohort_shutdown_observed
    worker._quiesce_decode_for_cohort_shutdown.assert_called_once_with(None)
    timer.finish.assert_called_once_with(None)
    dma.poll_retired_offloads.assert_not_called()


@pytest.mark.parametrize("last_phase", ["boundary DMA drain", "boundary fence poll"])
def test_step_deadline_is_not_reset_between_wait_phases(last_phase):
    worker, control, dma, resolution = step_wait_fakes(last_phase)
    control.poll_commit.side_effect = [None, resolution]
    if last_phase == "boundary DMA drain":
        clock = Mock(side_effect=[100, 106, 111])
    else:
        dma.has_pending_offload_slots.side_effect = [True, False]
        clock = Mock(side_effect=[100, 104, 108, 111])
    with pytest.raises(TimeoutError, match=f"{last_phase} timed out after 11.0s"):
        run_worker_step_waits(worker, control, clock, dma)


def stalled_readback(worker, *, spin_budget=1.0, perf_counter=None):
    clock = NS(perf_counter=perf_counter or (lambda: 0), sleep=Mock())
    namespace = dict(time=clock, _DECODE_EVENT_SPIN_BUDGET_S=spin_budget,
                     _DECODE_EVENT_POLL_INTERVAL_S=0.001, _DECODE_WAIT_COMPLETED="completed",
                     _DECODE_WAIT_ABANDONED="abandoned", _DECODE_STEP_SHUTDOWN="shutdown")
    wait = engine_method("wait_decode_tokens", **namespace)
    worker._wait_decode_tokens = functools.partial(wait, NS(
        rank_sync=NS(_cohort_shutdown_probe_value=worker._cohort_shutdown_requested)))
    worker._finish_deferred_decode_step = engine_method(
        "finish_deferred_decode_step", wait_decode_tokens=wait,
        consume_deferred_decode_tokens=lambda deps, *a: worker._consume_deferred_decode_tokens(*a),
    )
    ring = NS(event=Mock(return_value=NS(query=Mock(return_value=False))),
              read_tokens_and_counts=Mock(), abandon=Mock(), launch=Mock(return_value=1))
    return ring, clock


@pytest.mark.parametrize("path", ["retire_before_launch", "boundary", "overlapped"])
def test_stalled_readback_uses_worker_step_deadline(monkeypatch, path):
    worker, control, dma, _ = step_wait_fakes("readback")
    ring, _ = stalled_readback(worker)
    if path == "overlapped":
        control.poll_commit.return_value.commit = NS(action_flags=0)
        worker.torch_device = "cpu"
        worker._begin_deferred_decode_step = Mock()
        worker._flush_deferred_kv_to_host = Mock()
        control.launched, control.offload = Mock(), Mock()
        monkeypatch.setattr(torch.cuda, "current_stream", lambda device: None)
    with pytest.raises(TimeoutError, match="Rank 3: decode token readback timed out after 11.0s at decode step 7"):
        run_worker_step_waits(worker, control, Mock(side_effect=[100, 111]), dma,
                              pending_step=NS(slot=0), ring=ring,
                              retire_before_launch=path == "retire_before_launch",
                              steady_readback=path == "overlapped")
    ring.read_tokens_and_counts.assert_not_called()
    control.begin_boundary_fence.assert_not_called()
    if path == "retire_before_launch":
        control.poll_commit.assert_not_called()
    if path == "overlapped":
        control.launched.assert_called_once()
        worker._begin_deferred_decode_step.assert_not_called()


@pytest.mark.parametrize("spin", [True, False])
def test_wait_decode_tokens_checks_deadline_in_spin_and_poll(spin):
    worker = NS(_cohort_shutdown_requested=lambda: False)
    ring, clock = stalled_readback(worker, spin_budget=1 if spin else 0)
    deadline = Mock(side_effect=TimeoutError("decode token readback") if spin else
                    [None, TimeoutError("decode token readback")])
    with pytest.raises(TimeoutError, match="decode token readback"):
        worker._wait_decode_tokens(ring.event(0), deadline_check=deadline)
    assert deadline.call_count == (1 if spin else 2)
    assert all(c.args == ("decode token readback",) for c in deadline.call_args_list)
    clock.sleep.assert_not_called()


def stalled_completions(control, resolution, *, flush):
    from batchgen.contracts.decode_step import StepActionFlags
    from batchgen.worker.completion_delivery import CompletionDeliveryChannel

    channel = CompletionDeliveryChannel(rank=0, world_size=1, response_queue=None)
    future = Future()
    channel._pending = future
    scheduler = StepScheduler(transport=None, async_dma=None, page_size=64, completions=channel)
    control.exchange_completions = scheduler.exchange_completions
    control.flush_completions = scheduler.flush_completions
    if not flush:
        resolution.commit = replace(resolution.commit,
                                    action_flags=resolution.commit.action_flags | StepActionFlags.ANY_COMPLETIONS)
        channel.put({"request_id": "row"})
    return channel, future


@pytest.mark.parametrize("flush", [False, True])
def test_stalled_completion_future_uses_worker_step_deadline(flush):
    worker, control, dma, resolution = step_wait_fakes("completion")
    channel, future = stalled_completions(control, resolution, flush=flush)
    phase = "drain" if flush else "advance"
    with pytest.raises(TimeoutError, match=f"completion delivery {phase} timed out after 11.0s"):
        run_worker_step_waits(worker, control, Mock(side_effect=[100, 111]), dma)
    assert channel._pending is future and not future.done()
    assert channel._jobs.empty()
    assert channel.has_payload is (not flush)


@pytest.mark.parametrize("flush", [False, True])
def test_completion_wait_keeps_deadline_started_before_consensus(flush):
    worker, control, dma, resolution = step_wait_fakes("completion")
    stalled_completions(control, resolution, flush=flush)
    control.poll_commit.side_effect = [None, resolution]
    phase = "drain" if flush else "advance"
    with pytest.raises(TimeoutError, match=f"completion delivery {phase} timed out after 11.0s"):
        run_worker_step_waits(worker, control, Mock(side_effect=[100, 106, 111]), dma)


def test_consensus_keeps_deadline_started_before_retire_before_launch():
    worker, control, dma, _ = step_wait_fakes("step control poll_commit")
    ring, _ = stalled_readback(worker)
    ring.event.return_value.query.side_effect = [False, False, True]
    ring.read_tokens_and_counts.return_value = ([[7]], [1])
    worker._ensure_async_dma = lambda: dma
    worker._consume_deferred_decode_tokens = Mock()
    with pytest.raises(TimeoutError, match="step control poll_commit timed out after 11.0s"):
        run_worker_step_waits(worker, control, Mock(side_effect=[100, 106, 111]), dma,
                              pending_step=NS(slot=0, bs=1), ring=ring, retire_before_launch=True)
    ring.read_tokens_and_counts.assert_called_once_with(0, 1)
    worker._consume_deferred_decode_tokens.assert_called_once()


@pytest.mark.parametrize("flush", [False, True])
def test_completion_shutdown_exits_worker_without_replacing_pending_frame(flush):
    worker, control, dma, resolution = step_wait_fakes("completion", shutdown=True)
    channel, future = stalled_completions(control, resolution, flush=flush)
    timer = Mock()
    assert run_worker_step_waits(worker, control, Mock(side_effect=[100]), dma,
                                 timer=timer) == (["row"], [0])
    assert channel._pending is future and not future.done()
    assert channel.has_payload is (not flush)
    assert channel._jobs.empty()
    assert worker._cohort_shutdown_observed
    worker._quiesce_decode_for_cohort_shutdown.assert_called_once_with(None)
    timer.finish.assert_called_once_with(None)
    # The frame remains observable and can be retired once the daemon finishes.
    future.set_result(None)
    channel.drain()
    assert channel._pending is None


@pytest.mark.parametrize("error", [RuntimeError("collective failed"), TimeoutError("collective timed out")])
@pytest.mark.parametrize("flush", [False, True])
def test_completion_future_errors_are_not_swallowed_by_poll_timeout(error, flush):
    worker, control, dma, resolution = step_wait_fakes("completion", shutdown=True)
    channel, future = stalled_completions(control, resolution, flush=flush)
    future.set_exception(error)
    with pytest.raises(type(error)) as exc:
        run_worker_step_waits(worker, control, Mock(side_effect=[100]), dma)
    assert exc.value is error
    assert channel._pending is future
    worker._quiesce_decode_for_cohort_shutdown.assert_not_called()


@pytest.mark.parametrize("method", ["advance", "drain"])
def test_completion_polling_preserves_default_fast_path_and_can_finish(method):
    from batchgen.worker.completion_delivery import CompletionDeliveryChannel

    channel = CompletionDeliveryChannel(rank=0, world_size=1, response_queue=None)
    call = getattr(channel, method)
    kwargs = {"has_completions": True} if method == "advance" else {}
    pending = Mock()
    channel._pending = pending
    assert call(**kwargs) is None
    pending.result.assert_called_once_with()
    assert channel._pending is None
    pending = Mock()
    pending.result.side_effect = [TimeoutError(), None]
    pending.done.return_value = False
    channel._pending = pending
    deadline = Mock()
    assert call(**kwargs, deadline_check=deadline) is None
    assert channel._pending is None
    assert [c.kwargs for c in pending.result.call_args_list] == [{"timeout": 0.05}, {"timeout": 0.05}]
    deadline.assert_called_once_with(f"completion delivery {method}")


@pytest.mark.parametrize("method", ["advance", "drain"])
def test_completion_shutdown_probe_alone_bounds_wait(method):
    from batchgen.worker.completion_delivery import CompletionDeliveryChannel

    channel = CompletionDeliveryChannel(rank=0, world_size=1, response_queue=None)
    future = Future()
    channel._pending = future
    kwargs = {"has_completions": True} if method == "advance" else {}
    assert getattr(channel, method)(**kwargs, shutdown_probe=lambda: True) is False
    assert channel._pending is future and not future.done()
    assert channel._jobs.empty()


@pytest.mark.parametrize('name', ['eagle3', 'dflash'])
def test_live_stepper_retired_counts_host_kv_eviction_resume(tmp_path, monkeypatch, name):
    worker, control, seqs, store, runtime, pool, host, dma = live_runtime(tmp_path, monkeypatch, name)
    seqs[1].max_decode_length = 3
    control.bind(seqs, model_context_length=128)
    first_epochs = runtime.executor.state.row_epochs
    first = retire_step(worker, control, seqs, 0)
    assert first[1] == 2
    assert first[0] > first[1]
    assert host.calls[-1]['token_counts'] == tuple(first)
    assert host.calls[-1]['raw_start_positions'] == (7, 7)
    assert pool.calls[-1][1]['valid_token_widths'].tolist() == first
    assert [store.entries[s.uuid].input_ids.numel() for s in seqs] == [7 + n for n in first]
    dma.poll_retired_offloads()
    runtime.on_sequences_evicted([seqs[0].global_idx])
    assert not hasattr(store, 'device_rows')
    assert all(t.device.type == 'cpu' for t in store.entries[seqs[0].uuid].hidden_taps.values())
    runtime.on_sequences_resumed([seqs[0].global_idx])
    assert seqs[0].uuid in store.entries
    control.bind(seqs, model_context_length=128)
    assert runtime.executor.state.row_epochs != first_epochs
    second = retire_step(worker, control, seqs, 1)
    assert second[1] == 0
    assert host.calls[-1]['token_counts'] == tuple(second)
    runtime.on_sequences_finished([s.global_idx for s in seqs])
    assert store.entries == {} and not hasattr(store, "device_rows")


@pytest.mark.parametrize('name', ['eagle3', 'dflash'])
def test_live_boundary_preserves_survivors_and_primes_only_resumed_rows(tmp_path, monkeypatch, name):
    worker, control, seqs, store, runtime, pool, host, dma = live_runtime(tmp_path, monkeypatch, name)
    retire_step(worker, control, seqs, 0)
    dma.poll_retired_offloads()
    prime = Mock(wraps=runtime.algorithm.on_prefill)
    restore = Mock(wraps=store.restore)
    monkeypatch.setattr(runtime.algorithm, 'on_prefill', prime)
    monkeypatch.setattr(store, 'restore', restore)
    records = dict(runtime.algorithm.cache._records)
    before = {sid: (record.k.clone(), record.v.clone(), record.lengths.clone())
              for sid, record in records.items()}
    # Reordering and repeated allocator boundaries retain all committed data.
    control.bind(seqs[::-1], model_context_length=128)
    control.bind(seqs, model_context_length=128)
    prime.assert_not_called()
    assert all(call.args[0] == () for call in restore.call_args_list)
    for sid, record in records.items():
        assert runtime.algorithm.cache._records[sid] is record
        for actual, expected in zip((record.k, record.v, record.lengths), before[sid]):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    retire_step(worker, control, seqs, 1)
    dma.poll_retired_offloads()
    runtime.on_sequences_evicted([seqs[0].global_idx])
    survivor = runtime.algorithm.cache._records[seqs[1].global_idx]
    control.bind(seqs, model_context_length=128)
    assert prime.call_count == 1
    assert prime.call_args.args[0].state.batch_key == (seqs[0].global_idx,)
    assert restore.call_args.args[0] == (seqs[0].uuid,)
    assert runtime.algorithm.cache._records[seqs[1].global_idx] is survivor
    retire_step(worker, control, seqs, 2)


def test_native_mtp_boundary_grows_pages_without_resetting_cursors():
    from batchgen.models.spec_verify_contexts import NativePagedDraftCache
    pool = NS(allocate_pages_for_sequences=Mock(), rebuild_page_table=Mock(), clear_page_table=Mock())
    cache = NativePagedDraftCache(model=NS(), max_rows=3, max_tokens=256, device='cpu')
    cache.manager = pool
    cache.prepare_rows({1: 64, 2: 64}, token_budget=128)
    cache.allocate((1, 2))
    cache.append((1, 2), 0, torch.empty(2, 63, 1, 4))
    cursors = cache._lengths
    row_indices = dict(cache._rows)
    lengths = cache.lengths((1, 2)).clone()
    cache.prepare_rows({2: 64, 1: 128, 3: 64}, token_budget=256)
    cache.allocate((3,))
    assert cache._lengths is cursors
    assert all(cache._rows[sid] == row for sid, row in row_indices.items())
    torch.testing.assert_close(cache.lengths((1, 2)), lengths, atol=0, rtol=0)
    assert cache.lengths((2, 1, 3)).tolist() == [63, 63, 0]
    pool.allocate_pages_for_sequences.assert_called_with((2, 1, 3), [64, 128, 64])
    cache.bind_slots((3,))
    assert cache.slot_indices((3,)).tolist() == [2]
    cache.bind_slots((2, 1, 3))
    assert cache.slot_indices((2, 1, 3)).tolist() == [0, 1, 2]
    cache.prepare_rows({1: 64, 2: 64, 3: 64}, token_budget=256)
    assert cache._capacities[1] == 128


def test_surviving_rank_joins_remote_prefill_without_replaying_local_rows(tmp_path, monkeypatch):
    worker, control, seqs, store, runtime, pool, host, dma = live_runtime(tmp_path, monkeypatch)
    retire_step(worker, control, seqs, 0)
    dma.poll_retired_offloads()
    records = dict(runtime.algorithm.cache._records)
    before = {sid: record.lengths.clone() for sid, record in records.items()}
    # A peer admits four rows with a 600-token history. This rank retains all
    # local rows and must join the same tiled native collective schedule.
    runtime.control = NS(uniform=torch.rand, history_width=Mock(side_effect=[600, 4]),
                         bind_rows=Mock(), validate_sampling=Mock())
    run = Mock(wraps=runtime.algorithm._run)
    monkeypatch.setattr(runtime.algorithm, '_run', run)
    native = NS(bind_slots=Mock())
    runtime.native_resources = native
    control.bind(seqs, model_context_length=128)
    assert run.call_count == 5  # ceil((600 - 1) / (512 / 4))
    assert [call.args[2].shape for call in run.call_args_list] == [(0, 128)] * 4 + [(0, 87)]
    assert all(call.args[0].state.batch_key == () for call in run.call_args_list)
    assert [call.args[0] for call in native.bind_slots.call_args_list] == [(), tuple(records)]
    assert all(runtime.algorithm.cache._records[sid] is record for sid, record in records.items())
    for sid, record in records.items():
        torch.testing.assert_close(record.lengths, before[sid], atol=0, rtol=0)


@pytest.mark.parametrize('draft_bytes', [0, 3 * 1024**2])
@pytest.mark.parametrize('headroom', [0, 1024**2])
def test_actual_worker_charges_draft_before_pool_allocation(monkeypatch, draft_bytes, headroom):
    from tests.worker.test_kv_capacity_context import (
        runtime as capacity_runtime,
    )
    engine, _, _ = capacity_runtime(monkeypatch, free=8 - draft_bytes / 1024**3, total=10)
    order = []
    worker = NS(_spec_settings=object(), _spec_runtime=None, model=object(),
                spec_tap_store=SpecHiddenTapStore((0,)), torch_device=torch.device('cpu'),
                model_context_length=128, _max_decode_rank_bsz=lambda: 2, eos_token_ids=(),
                rank=1, local_rank=0, gpu_memory_frac=0.75, gpu_paged_kv_cache_manager=None,
                _phase_runtime=NS(phase="decode"), _kv_capacity_engine=engine, huggingface_ckpt_name="test",
                _with_cuda_graph_page_table_capacity=Mock(), _bind_gpu_paged_kv_manager=Mock())
    def create(**kw):
        order.append('draft')
        return NS(draft_pool_bytes_per_token=0, draft_allocation_bytes=draft_bytes + headroom, resident_draft_allocation_bytes=draft_bytes)
    monkeypatch.setattr(composition_root, 'create_serving_spec_runtime', create)
    worker._ensure_spec_runtime = worker_method('_ensure_spec_runtime').__get__(worker)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *a: None)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda *a: (8 * 1024**3 - draft_bytes, 10 * 1024**3))
    worker._remap_reused_kv_pool = Mock()
    worker._verify_deployment_max_model_len = Mock()
    def allocate(**kw):
        order.append('pool')
        assert kw['gpu_kv_cache_size_gb'] * 1024**3 == 5.5 * 1024**3 - draft_bytes - headroom
        return object()
    engine._initialize_gpu_kv_manager_fixed_size = allocate
    worker_method('_init_gpu_kv_with_actual_size')(worker)
    assert order == ['draft', 'pool']
    assert worker.draft_allocation_bytes == draft_bytes + headroom
    assert worker.resident_draft_allocation_bytes == draft_bytes


def live_decode_loop(tmp_path, monkeypatch, *, budget=2, retire_before_launch=False):
    """Run the full worker with real scheduler/readback and CPU device substitutes."""
    from batchgen.worker import decode_engine as engine
    from batchgen.worker.completion_delivery import CompletionDeliveryChannel
    worker, _, seqs, store, runtime, pool, host, dma = live_runtime(tmp_path, monkeypatch, rows=1)
    seq = seqs[0]
    seq.max_decode_length = budget
    seq.gpu_pages_allocated = 1
    worker.core_engine = NS(host_paged_kv_worker_view=host)
    worker._collect_step_control_flags = decode_engine.collect_step_control_flags
    worker._quiesce_decode_for_cohort_shutdown = Mock()
    worker._admission_queue = None
    worker._step_control_transport = LocalSingleRankStepControlTransport()
    worker._step_boundary_transport = LocalSingleRankStepControlTransport()
    worker._completion_delivery = CompletionDeliveryChannel(rank=0, world_size=1, response_queue=None)
    worker._ensure_async_dma = lambda: dma
    worker._cohort_shutdown_requested = lambda: False
    from batchgen.sequence import SequenceBatch
    worker.global_batch = SequenceBatch()
    worker.global_batch.add_sequence(seq)
    pool.free_page_count_fast = lambda: pool.config.num_pages - seq.gpu_pages_allocated
    worker._uuid_to_local_map = {seq.uuid: 0}
    worker._local_to_uuid_map = {0: seq.uuid}
    worker._flush_deferred_kv_to_host = lambda: None
    worker._create_serving_decode_stepper = worker_method('_create_serving_decode_stepper',
        DualKVCacheCoordinator=type('DualGPU', (), {}), DualHostKVCoordinator=type('DualHost', (), {})).__get__(worker)
    deliveries = []
    @__import__('dataclasses').dataclass
    class Outlet:
        response_queue: object = None
        batch_logprobs: object = None
        gather_completed_tokens = Mock()
        report_completion = Mock()
        def deliver_completion(self, s):
            deliveries.append((s.global_idx, worker._decode_state.cumulative_decode_iterations))
    worker._completion_outlet = Outlet
    ring = ring_for(1, worker.max_step_tokens)
    fwd = NS(begin=lambda *a: 0, end=lambda *a, **kw: None, harvest=lambda: [])
    obs = {f.name: None for f in __import__('dataclasses').fields(engine.DecodeRoundObservabilityOutcome)}
    obs.update(local_iteration=0, global_batch_size=1, force_host_boundary=False,
               page_table_verified_this_batch=False, readback_ring=ring,
               bad_rows_drain_due=False, heartbeat_last_time=0, heartbeat_tokens=0, hkv_last_time=0,
               step_split=engine.new_decode_step_split(), forward_event_ring=fwd, probe_mismatch_logged=False)
    def boundary(*args, **kwargs):
        runtime.on_sequences_finished((seq.global_idx,))
        return [], [], None, [], [], [], NS(total_ms=0), False
    worker._page_boundary_fast = boundary
    namespace = dict(vars(engine))
    namespace.pop('__builtins__', None)
    namespace.update(initialize_decode_round_observability=lambda *a, **kw: NS(**obs),
                     record_decode_step_heartbeat=lambda *a, **kw: NS(heartbeat_last_time=0, heartbeat_tokens=0,
                           step_split=engine.new_decode_step_split(), bad_rows_drain_due=False),
                     record_host_kv_health=lambda *a, **kw: NS(hkv_last_time=0),
                     verify_boundary_page_table=lambda *a, **kw: NS(page_table_verified_this_batch=True),
                     decide_after_page_boundary=lambda *a, **kw: NS(decode_uuids=[], batch=[], pending_async_task=None,
                           pending_load_uuids=[], pending_load_local=[], pending_load_global=[], force_host_boundary=False,
                           new_tokens=kw['new_tokens'], control=engine._BOUNDARY_BREAK),
                     prepare_decode_step_kv_and_profiling=lambda *a, **kw: NS(nsys_forward_idx=None),
                     finish_decode_round=lambda *a, **kw: None,
                     BATCHGEN_MULTI_BATCH_DIAG=False, BATCHGEN_DECODE_ASSERT=True, BATCHGEN_CB_DEBUG=False)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda *a: None)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    events, schedulers = [], []

    class TracedScheduler(StepScheduler):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.executor.retire_before_launch = retire_before_launch
            schedulers.append(self)

        def vote(self, step_id, flags):
            events.append(("vote", step_id, worker._decode_state.cumulative_decode_iterations))
            return super().vote(step_id, flags)

        def poll_commit(self):
            events.append(("poll", worker._decode_state.cumulative_decode_iterations))
            return super().poll_commit()

        def execute(self, output):
            events.append(("execute", output.plan.step_id))
            return super().execute(output)

        def harvested(self, step_id, counts, completed):
            events.append(("retire", step_id))
            return super().harvested(step_id, counts, completed)

        def deliver(self, step_id, sequences, outlet):
            events.append(("deliver", step_id, tuple(s.global_idx for s in sequences)))
            return super().deliver(step_id, sequences, outlet)

        def bind(self, sequences, **kwargs):
            if self.controller is not None:
                assert self.controller._pending is None
            events.append(("bind", tuple(s.global_idx for s in sequences)))
            return super().bind(sequences, **kwargs)


    def run():
        from tests.worker.test_decode_round_deps import make_deps
        worker._decode_state.bind_step_channels(worker._step_control_transport, worker._step_boundary_transport,
                                                worker._completion_delivery)
        deps = make_deps(
            rank_ctx=NS(rank=0, local_rank=0, world_size=1), torch_device=worker.torch_device,
            global_batch=worker.global_batch, traj_store=worker._traj,
            decode_state=worker._decode_state, kv_state=NS(gpu_paged_kv_cache_manager=pool),
            phase_ctx=NS(facts=NS(attn_tp_size=1, max_step_tokens=worker.max_step_tokens, page_size=64,
                                  crossing_reserve_pages=0, draft_kv_pages_per_seq=0)),
            completion_ctx=replace(worker._completion_ctx, model_context_length=worker.model_context_length),
            seq_table=NS(local_to_uuid=worker._local_to_uuid_map, uuid_to_local=worker._uuid_to_local_map, bump_row_epoch=Mock()),
            async_dma=dma, core_engine=worker.core_engine, lifecycle=Mock(), kv_engine=Mock(), step_timeout=10, spec_settings=worker._spec_settings,
            rank_sync=NS(_cohort_shutdown_requested=worker._cohort_shutdown_requested,
                         _cohort_shutdown_probe_value=worker._cohort_shutdown_requested),
            scheduler_factory=TracedScheduler, create_stepper=worker._create_serving_decode_stepper,
            completion_outlet=worker._completion_outlet(), admission_queue=worker._admission_queue,
            enable_decode_preemption=False, boundary_executor=Mock(page_boundary_fast=worker._page_boundary_fast),
            boundary_planner=Mock(),
        )
        def shutdown(deps, task):
            worker._cohort_shutdown_observed = True
            worker._quiesce_decode_for_cohort_shutdown(task)
        namespace.update(
            handle_decode_cohort_shutdown=shutdown,
            make_step_wait_deadline=engine_method("make_step_wait_deadline", time=namespace["time"]),
            collect_step_control_flags=worker._collect_step_control_flags,
            decode_profile_capture_state=lambda deps: NS(log_suffix=""),
            bind_decode_entry_model_state=Mock(),
            prepare_decode_round=lambda *a, **kw: NS(pending_async_task=None, pending_load_uuids=[],
                                                      pending_load_local=[], pending_load_global=[]),
            prepare_decode_step_forward_metadata=lambda *a, **kw: NS(batch_sequences=[seqs[i] for i in kw["batch"]], probe_mismatch_logged=False),
            prepare_decode_step_replay_metadata=lambda *a, **kw: NS(new_tokens=kw["new_tokens"], page_table_verified_this_batch=True),
        )
        loop = engine_method("run_decoupled_gpu_decode", **namespace)
        return loop(deps, [seq.uuid], [0], torch.tensor([[7]]))

    return NS(worker=worker, seq=seq, store=store, runtime=runtime, pool=pool, host=host,
              dma=dma, deliveries=deliveries, events=events, schedulers=schedulers,
              namespace=namespace, run=run)


def test_actual_decode_loop_delivers_before_boundary_release(tmp_path, monkeypatch):
    case = live_decode_loop(tmp_path, monkeypatch)

    def boundary(*args, **kwargs):
        assert case.deliveries == [(case.seq.global_idx, 2)]
        assert sum(call['token_counts'][0] for call in case.host.calls) == 1
        assert not case.dma.has_pending_offload_slots()
        case.runtime.on_sequences_finished((case.seq.global_idx,))
        return [], [], None, [], [], [], NS(total_ms=0), False

    case.worker._page_boundary_fast = boundary
    case.run()
    assert case.worker._decode_state.cumulative_decode_iterations == 3
    assert len(case.runtime.model.calls) == 2
    assert not case.store.entries
    assert case.schedulers[0].controller._pending is None


def test_worker_pipelines_next_vote_after_forward_and_delivery(tmp_path, monkeypatch):
    case = live_decode_loop(tmp_path, monkeypatch, budget=10)
    clock = Mock(return_value=100)
    case.namespace["time"] = NS(monotonic=clock, perf_counter=time.perf_counter)
    case.run()
    events = case.events
    assert events.index(("execute", 1)) < events.index(("deliver", 1, (0,)))
    assert events.index(("deliver", 1, (0,))) < events.index(("vote", 2, 1))
    assert events.index(("vote", 2, 1)) < events.index(("poll", 2)) < events.index(("execute", 2))
    steps = case.worker._decode_state.cumulative_decode_iterations
    assert steps >= 3
    assert [e for e in events if e[0] == "vote"] == [
        ("vote", 1, 1), *[("vote", step, step - 1) for step in range(2, steps + 1)],
    ]
    assert [e for e in events if e[0] == "poll"] == [("poll", step) for step in range(1, steps + 1)]
    # One read per step plus entry and teardown; no hot-path polling wait.
    assert clock.call_count == steps + 2
    assert case.schedulers[0].controller._pending is None


@pytest.mark.parametrize("action", ["break", "continue", "fall_through"])
def test_pipelined_vote_boundary_clears_pending_and_uses_current_batch(tmp_path, monkeypatch, action):
    case = live_decode_loop(tmp_path, monkeypatch, budget=20)
    # Intake becomes ready after forward 1, so the pre-submitted vote 2
    # requests a boundary. No request exists when vote 1 is collected.
    case.worker._admission_queue = NS(empty=lambda: ("execute", 1) not in case.events)
    flags = Mock(wraps=case.worker._collect_step_control_flags)
    case.worker._collect_step_control_flags = flags

    def boundary(*args, **kwargs):
        scheduler = case.schedulers[0]
        assert scheduler.controller._pending is None
        case.events.append(("boundary", case.worker._decode_state.cumulative_decode_iterations))
        if case.worker._decode_state.cumulative_decode_iterations == 2 and action != "break":
            # All local rows leave, but a peer still has work. This exercises
            # fresh flags and delivery after rebind with changed membership.
            case.runtime.on_sequences_finished((case.seq.global_idx,))
            case.pool.page_table_slot_index_tensor = torch.empty(0, dtype=torch.int32)
            return ["remote-row"], [], None, [], [], [], NS(total_ms=0), False
        return [], [], None, [], [], [], NS(total_ms=0), False

    def decision(*a, **kwargs):
        first = case.worker._decode_state.cumulative_decode_iterations == 2
        return NS(decode_uuids=kwargs["decode_uuids"], batch=kwargs["batch"], pending_async_task=None,
                  pending_load_uuids=[], pending_load_local=[], pending_load_global=[],
                  force_host_boundary=False, new_tokens=kwargs["new_tokens"],
                  control=action if first else "break")

    case.worker._page_boundary_fast = boundary
    case.namespace["decide_after_page_boundary"] = decision
    case.run()
    assert case.events.count(("vote", 2, 1)) == 1
    assert case.schedulers[0].controller._pending is None
    if action == "break":
        assert [e for e in case.events if e[0] == "vote"] == [("vote", 1, 1), ("vote", 2, 1)]
        assert ("execute", 2) not in case.events
    elif action == "continue":
        assert ("execute", 2) not in case.events
        assert case.events.index(("boundary", 2)) < case.events.index(("vote", 3, 3))
        assert ("vote", 3, 2) not in case.events
        assert flags.call_args.args[4] == []
    else:
        # Boundary delivery uses old rows, then step 2 uses the rebound rows.
        assert ("deliver", 2, (0,)) in case.events
        assert case.events.index(("execute", 2)) < case.events.index(("deliver", 2, ()))
        assert case.events.index(("deliver", 2, ())) < case.events.index(("vote", 3, 2))
        assert flags.call_args.args[4] == []


def test_retire_before_launch_votes_only_after_previous_readback(tmp_path, monkeypatch):
    case = live_decode_loop(tmp_path, monkeypatch, budget=10, retire_before_launch=True)
    case.run()
    assert ("vote", 2, 1) not in case.events
    assert case.events.index(("deliver", 1, (0,))) < case.events.index(("retire", 1))
    assert case.events.index(("retire", 1)) < case.events.index(("vote", 2, 2))
    assert case.events.index(("vote", 2, 2)) < case.events.index(("execute", 2))
    assert all(event[1] == event[2] for event in case.events if event[0] == "vote")
    assert case.schedulers[0].controller._pending is None


@pytest.mark.parametrize("shutdown", [False, True])
def test_stalled_presubmitted_vote_honors_deadline_and_shutdown(tmp_path, monkeypatch, shutdown):
    case = live_decode_loop(tmp_path, monkeypatch, budget=10)
    transport = case.worker._step_control_transport
    original_poll = transport.poll_commit
    stalled = []

    def poll(handle, *, step_id, previous_step_id):
        if step_id == 2:
            stalled.append(step_id)
            return None
        return original_poll(handle, step_id=step_id, previous_step_id=previous_step_id)

    monkeypatch.setattr(transport, "poll_commit", poll)
    case.worker._cohort_shutdown_requested = lambda: shutdown and bool(stalled)
    clock = Mock(side_effect=[100, 100, 100, 111])
    case.namespace["time"] = NS(monotonic=clock, perf_counter=time.perf_counter)
    if shutdown:
        assert case.run() == ([case.seq.uuid], [0])
        assert case.worker._cohort_shutdown_observed
        case.worker._quiesce_decode_for_cohort_shutdown.assert_called_once_with(None)
        assert clock.call_count == 3
    else:
        with pytest.raises(TimeoutError, match="step control poll_commit timed out.*decode step 2"):
            case.run()
    assert stalled == [2]
    assert [e for e in case.events if e[0] == "vote"] == [("vote", 1, 1), ("vote", 2, 1)]
    assert ("execute", 2) not in case.events


def test_presubmitted_vote_step_mismatch_fails_before_poll(tmp_path, monkeypatch):
    case = live_decode_loop(tmp_path, monkeypatch, budget=10)
    advance = case.namespace["advance_decode_step_counts"]

    def skip_step(*a, **kwargs):
        result = advance(*a, **kwargs)
        if result.cumulative_decode_iterations == 2:
            result = replace(result, cumulative_decode_iterations=3)
        return result

    case.namespace["advance_decode_step_counts"] = skip_step
    with pytest.raises(RuntimeError, match="pending control vote step 2 does not match decode step 3"):
        case.run()
    assert [e for e in case.events if e[0] == "vote"] == [("vote", 1, 1), ("vote", 2, 1)]
    assert [e for e in case.events if e[0] == "poll"] == [("poll", 1)]


def test_readback_shutdown_exits_before_presubmitting_vote(tmp_path, monkeypatch):
    case = live_decode_loop(tmp_path, monkeypatch, budget=10)
    readback = case.namespace["complete_decode_step_readback"]

    def shutdown_readback(*a, **kwargs):
        return replace(readback(*a, **kwargs), control=case.namespace["_READBACK_SHUTDOWN"])

    case.namespace["complete_decode_step_readback"] = shutdown_readback
    assert case.run() == ([case.seq.uuid], [0])
    assert [e for e in case.events if e[0] == "vote"] == [("vote", 1, 1)]
    assert case.schedulers[0].controller._pending is None
    case.worker._quiesce_decode_for_cohort_shutdown.assert_called_once_with(None)


def test_cohort_shutdown_at_next_step_does_not_resubmit_pending_vote(tmp_path, monkeypatch):
    case = live_decode_loop(tmp_path, monkeypatch, budget=10)
    case.worker._cohort_shutdown_requested = lambda: ("vote", 2, 1) in case.events
    assert case.run() == ([case.seq.uuid], [0])
    assert [e for e in case.events if e[0] == "vote"] == [("vote", 1, 1), ("vote", 2, 1)]
    assert [e for e in case.events if e[0] == "poll"] == [("poll", 1)]
    assert case.worker._cohort_shutdown_observed
    case.worker._quiesce_decode_for_cohort_shutdown.assert_called_once_with(None)


@pytest.mark.parametrize("checkpoint_tokens", [0, 12])
def test_kimi_device_clamp_and_cpu_repetition_commit_same_prefix(tmp_path, monkeypatch, checkpoint_tokens):
    from tests.models.test_kimi_k31_spec_and_kda_rollback import (
        manager,
        pools,
        snapshot,
        tiny_model,
    )
    cfg = config_for('eagle3', vocab_size=24)
    save_file(Eagle3DraftHead(cfg).bfloat16().state_dict(), str(tmp_path / 'model.safetensors'))
    (tmp_path / 'config.json').write_text(json.dumps(asdict(cfg)))
    settings = composition_root.resolve_serving_spec_settings(model_name='moonshotai/Kimi-K3.1-Pro', algorithm='eagle3',
                        draft_path=str(tmp_path), num_tokens=3)
    model = tiny_model(93).bfloat16()
    kda = [i for i, layer in enumerate(model.model.layers) if layer.is_linear_attn]
    mgr = manager(layers=69, slots=3, mapping=[kda.index(i) if i in kda else -1 for i in range(93)])
    settings = replace(settings, kda_checkpoint_budget_bytes=checkpoint_tokens * mgr.per_sequence_state_bytes())
    checkpoint_inputs = []
    from batchgen.models.moonshotai.kimi_linear import spec_target
    original_checkpoint = spec_target.kda_verify_step_with_checkpoints
    def observe_checkpoint(*args):
        checkpoint_inputs.append(args[5])
        return original_checkpoint(*args)
    monkeypatch.setattr(spec_target, 'kda_verify_step_with_checkpoints', observe_checkpoint)
    mgr.allocate_state_items_for_sequences([0, 1, 2])
    mgr.prepare_decode_step([0, 1, 2])
    for layer in model.model.layers:
        if layer.is_linear_attn:
            layer.self_attn.state_manager = mgr
    with torch.no_grad():
        model.lm_head.weight.zero_()
    # Execute actual TP8 vocabulary modules; mock only the transport. The
    # head hook imposes deterministic EOS/budget/repetition outcomes after
    # the real full-vocabulary gather used by both target and drafter.
    import torch.distributed as dist

    from batchgen.models.moonshotai.kimi_linear.vocab_parallel import (
        VocabParallelEmbedding,
        VocabParallelLMHead,
    )
    full_embedding = model.model.embed_tokens.weight.detach().clone()
    group, lookup, collectives = object(), {}, []
    model.model.embed_tokens = VocabParallelEmbedding(full_embedding[15:18], 15, group)
    def remember_ids(module, args):
        lookup['ids'] = args[0]
    model.model.embed_tokens.register_forward_pre_hook(remember_ids)
    def reduce(out, *, group):
        ids = lookup['ids']
        expected = torch.nn.functional.embedding(ids, full_embedding)
        local = expected * ((ids >= 15) & (ids < 18))[..., None]
        torch.testing.assert_close(out, local)
        out.copy_(expected)
        collectives.append('embedding')
    def gather(out, local, *, group):
        assert out.shape[0] == 8 and local.shape[-1] == 3
        assert torch.count_nonzero(local) == 0
        out.copy_(local.expand_as(out))
        collectives.append('logits')
    monkeypatch.setattr(dist, 'all_reduce', reduce)
    monkeypatch.setattr(dist, 'all_gather_into_tensor', gather)
    model.lm_head = VocabParallelLMHead(model.lm_head.weight[15:18], 24, 8, group)
    def fixed_logits(module, args, logits):
        logits = logits.float()
        logits[..., 7] = 100
        rows = logits.reshape(3, -1, 24)
        rows[2, :, 7] = 0
        rows[2, :, 9] = 100
        return logits
    model.lm_head.register_forward_hook(fixed_logits)
    store = SpecHiddenTapStore(cfg.hidden_state_layers)
    seqs = [sequence(i, budget=20) for i in range(3)]
    seqs[1].max_decode_length = 3
    seqs[1].ignore_eos = True
    seqs[2]._rep_last_token, seqs[2]._rep_count = 9, 30
    for seq in seqs:
        store.capture(seq.uuid, {l: torch.ones(7, 8, dtype=torch.bfloat16) for l in cfg.hidden_state_layers},
                      torch.ones(7, dtype=torch.int64), 7)
    runtime = composition_root.create_serving_spec_runtime(settings=settings, model=model, store=store,
                    device='cpu', max_cache_tokens=128, max_rows=3, eos_token_ids=(7,))
    assert runtime.target_state_allocation_bytes == settings.kda_checkpoint_budget_bytes
    assert runtime.interface.checkpoint_budget_bytes == settings.kda_checkpoint_budget_bytes
    assert runtime.resident_draft_allocation_bytes >= runtime.target_state_allocation_bytes
    primary, auxiliary = DevicePool(3), DevicePool(3)
    table = torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.int32)
    primary.get_layer_kv_with_page_table = lambda i: (torch.zeros(6, 64, 1, 6, dtype=torch.bfloat16), None, table)
    auxiliary.get_layer_kv_with_scoring_page_table = lambda i: (torch.zeros(6, 64, 1, 4, dtype=torch.float8_e4m3fn), None, table)
    host, auxhost, dma = HostPool(), HostPool(), DecodeRoundAsyncChannel()
    class DualHost:
        def async_append_decode_kv_to_host_variable_count_batched_kernel_dual(self, **kw):
            args = {k: v for k, v in kw.items() if not k.endswith('_entries')}
            return NS(primary_task=host.async_append_decode_kv_to_host_variable_count_batched_kernel(entries=kw['primary_entries'], **args),
                      aux_task=auxhost.async_append_decode_kv_to_host_variable_count_batched_kernel(entries=kw['auxiliary_entries'], **args))
    runtime.bind_pools(primary=primary, auxiliary=auxiliary, append=AcceptedHostKVAppend(DualHost(), dual=True),
                       record_events=dma.record_offload_events, max_seqlen=128)
    real_metadata = runtime.contexts.metadata
    def metadata(view, ids):
        args = real_metadata(view, ids)
        def mla(module, hidden, *, layer_idx, kv_writer, **kwargs):
            b, w, _ = hidden.shape
            kv_writer(layer_idx, torch.zeros(b, w, 1, 6, dtype=torch.bfloat16))
            kv_writer(layer_idx, torch.zeros(b, w, 1, 4, dtype=torch.float8_e4m3fn),
                      scales=torch.ones(b, w, dtype=torch.float32), auxiliary=True)
            return NS(attn_output=hidden * 0.01)
        return dict(args, mla_verify_fn=mla)
    runtime.contexts.metadata = metadata
    transactions = []
    verify = runtime.verify
    def observed_verify(**kw):
        result = verify(**kw)
        assert result.tier == ("checkpoint" if checkpoint_tokens else "readonly_recompute")
        transactions.append((result, tuple(checkpoint_inputs if checkpoint_tokens else result._context.saved_inputs)))
        return result
    runtime.verify = observed_verify
    deps = worker_for(seqs, 4)
    deps = replace(deps, completion_ctx=replace(deps.completion_ctx, eos_token_ids=frozenset({7})))
    worker = NS(
        max_step_tokens=4, _decode_state=deps.decode_state,
        _begin_deferred_decode_step=functools.partial(decode_engine.begin_deferred_decode_step, deps),
        _consume_deferred_decode_tokens=functools.partial(decode_engine.consume_deferred_decode_tokens, deps),
    )
    stepper = SpecServingStepper(runtime=runtime, inputs=DecodeForwardInputs(), max_step_tokens=4)
    control = StepScheduler(transport=LocalSingleRankStepControlTransport(), async_dma=dma,
                           page_size=64, max_step_tokens=4, executor=stepper)
    worker._decode_state.bind_step_scheduler(control)
    control.bind(seqs, model_context_length=128)
    before = snapshot(mgr)
    counts = retire_step(worker, control, seqs, 0)
    assert counts == [1, 2, 4]
    assert collectives.count("embedding") >= 2
    assert collectives.count("logits") >= 2
    assert seqs[2]._rep_detected
    assert runtime.executor.state.row_finished_mask.tolist() == [True, True, True]
    # KDA storage retains its device-committed prefix until reclamation.
    # CPU repetition truncates only the visible/host prefix of the finished row.
    assert host.calls[-1]["token_counts"] == auxhost.calls[-1]["token_counts"] == (1, 2, 2)
    assert seqs[2].decoded_length == 3
    assert control.controller.rows[2].decoded_confirmed == 3
    assert store.entries[seqs[2].uuid].input_ids.numel() == 9
    assert runtime.executor.state.cache_seqlens[2] == 9
    assert len(transactions[0][1]) == 69
    for layer, inputs in enumerate(transactions[0][1]):
        for row, count in enumerate(counts):
            expected = tuple(t[layer, row:row + 1].clone() for t in before)
            for token in range(count):
                from batchgen.models.moonshotai.kimi_linear.kda_spec_verify import (
                    kda_single_token_step,
                )
                row_inputs = replace(inputs, **{name: getattr(inputs, name)[row:row + 1]
                                                for name in ('q', 'k', 'v', 'g', 'beta')})
                _, expected = kda_single_token_step(*expected, row_inputs, token)
            for actual, wanted in zip(pools(mgr), expected):
                torch.testing.assert_close(actual[layer, row:row + 1], wanted, rtol=0, atol=0)
    committed = snapshot(mgr)
    assert retire_step(worker, control, seqs, 1) == [0, 0, 0]
    assert all(torch.equal(a, b) for a, b in zip(committed, pools(mgr)))
    assert host.calls[-1]['token_counts'] == auxhost.calls[-1]['token_counts'] == (0, 0, 0)


@pytest.mark.parametrize('layout', ['padded', 'packed', 'shared_pool'])
def test_worker_prefill_capture_retains_only_sequence_tokens(layout):
    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = NS()
        def forward(self, hidden):
            return hidden + 1
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = NS(dfly_config={})
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([Layer(), Layer()])
        def forward(self, ids):
            hidden = ids[..., None].expand(*ids.shape, 8).to(torch.bfloat16)
            for layer in self.model.layers:
                hidden = layer(hidden)
            return hidden
    model = Model()
    store = SpecHiddenTapStore((0, 1))
    worker = NS(model=model, spec_tap_store=store, parallel_manager=NS(), _spec_settings=NS(algorithm='eagle3'))
    capture = worker_method('_capture_spec_prefill').__get__(worker)
    if layout == 'padded':
        passes = [(torch.tensor([[1, 2, 3, 0], [1, 2, 3, 4]]), [('a', 0, 3, 0), ('b', 4, 8, 0)])]
    elif layout == 'packed':
        passes = [(torch.tensor([1, 2, 3, 1, 2, 3, 4]), [('a', 0, 3, 0), ('b', 3, 7, 0)])]
    else:
        passes = [(torch.tensor([1, 2, 3]), [('a', 0, 3, 0), ('b', 0, 3, 0)]),
                  (torch.tensor([4]), [('b', 0, 1, 3)])]
    for ids, rows in passes:
        with capture(rows, ids):
            model(ids)
    assert store.entries['a'].input_ids.tolist() == [1, 2, 3]
    assert store.entries['b'].input_ids.tolist() == [1, 2, 3, 4]
    assert store.entries['b'].hidden_taps[1].tolist() == [6] * 8
    store.set_last_token('a', 11)
    store.on_sequences_evicted(['a', 'b'])
    taps, tokens = store.restore(['b', 'a'], device='cpu')
    assert taps[1].shape == (2, 4, 8)
    assert tokens[1].tolist() == [1, 2, 3, 0]
    assert store.entries['a'].last_token == 11
    store.on_sequences_finished(['a', 'b'])
    assert store.entries == {}


def test_native_glm_context_reuses_target_layer77_and_writes_layer78():
    from batchgen.contracts.decode_step import DecodeStepPlan
    from batchgen.speculative.algorithms.draft_kv import DraftKVSlice
    from batchgen.speculative.vanilla_adapter import DecodeTensorState, StepView
    model = NS(config=NS(index_topk=4), mtp_head=object())
    pool = DevicePool(2)
    pool.config.max_model_len = 128
    contexts = ServingVerifyContexts(model=model, model_name='GLM-5.3', primary=pool,
                                    auxiliary=DevicePool(2), capture=Mock(), max_seqlen=128, native_resources=NS(manager=pool, validate_append=Mock(),
                                            slot_indices=lambda ids: pool.page_table_slot_index_tensor))
    entries = [NS(selections={77: torch.tensor([[0,-1,-1,-1], [0,1,-1,-1], [0,1,2,-1]], dtype=torch.int32)}) for _ in range(2)]
    contexts.bind_rows(entries, [3, 3], 'cpu')
    state = DecodeTensorState((0,1), (1,2), torch.tensor([3,3],dtype=torch.int32),
                torch.tensor([1,0],dtype=torch.int32), torch.tensor([False,True]), torch.tensor([7,7]))
    plan = DecodeStepPlan(0,3,4,4,(0,1),(1,2),(3,3),(4,3),(64,64))
    view = StepView(state,plan,torch.tensor([1,0],dtype=torch.int32),torch.tensor([[1,0,0,0],[0,0,0,0]],dtype=torch.bool))
    context = DraftKVSlice(torch.zeros(2,128,1,576,dtype=torch.bfloat16),
                           torch.zeros(2,128,1,576,dtype=torch.bfloat16), torch.tensor([2,2]))
    native, read = contexts.mtp_context(positions=torch.tensor([[3,4,5,6],[3,4,5,6]]), context=context,
                                       metadata=dict(view=view,mtp_layer_idx=78,index_share_for_mtp_iteration=True))
    assert native.topk_indices.tolist() == [[0,1,2,-1]] * 8
    native.kv_writer(78, torch.ones(8,1,1,576,dtype=torch.bfloat16))
    assert read()[0].shape == (2,4,1,576)
    assert pool.calls[-1][0][2] == 78
    assert pool.calls[-1][1]['valid_token_widths'].tolist() == [1,0]
    with pytest.raises(ValueError, match='layer 78'):
        contexts.mtp_context(positions=torch.tensor([[3],[3]]), context=context,
                            metadata=dict(view=view,mtp_layer_idx=77,index_share_for_mtp_iteration=True))


def test_hy4_dfly_context_gathers_target_pages_and_indexer_selection():
    layers = (61,65,69,73,77)
    model = NS(config=NS(dfly_config={'dfly_target_index_layer':layers}, index_topk=4,
                        kv_lora_rank=512, qk_rope_head_dim=64))
    pool = DevicePool(2)
    blocked = torch.arange(4*64, dtype=torch.bfloat16)[:,None,None].expand(-1,1,576).reshape(4,64,1,576)
    table = torch.tensor([[0,1],[2,3]],dtype=torch.int32)
    pool.get_layer_kv_with_page_table = lambda i: (blocked,None,table)
    ctx = ServingVerifyContexts(model=model,model_name='HY4-A49B',primary=pool,auxiliary=DevicePool(2),
                               capture=Mock(),max_seqlen=128)
    entries = [NS(selections={i: torch.tensor([[0,-1,-1,-1],[0,1,-1,-1],[0,2,-1,-1]],dtype=torch.int32) for i in layers}) for _ in range(2)]
    ctx.bind_rows(entries,[3,3],'cpu')
    view = NS(state=NS(cache_seqlens=torch.tensor([3,3])))
    for layer in layers:
        target = ctx.target_kv(view,kv_layer=layer,index_layer=layer,query_positions=torch.tensor([[3,4],[3,4]]))
        assert target.latent.shape == (2,4,512)
        assert target.rope.shape == (2,4,64)
        assert target.mask[0,0,:4].tolist() == [False,False,True,True]
        assert target.latent[0,2,0] == 128  # Nonidentity slot binding.
        assert target.latent[1,2,0] == 0


@pytest.mark.parametrize('k', [1,3,15])
def test_hy4_real_context_writes_flat_mla_with_tail_mask(k):
    primary = DevicePool(3)
    table = torch.tensor([[0,1], [2,3], [4,5]], dtype=torch.int32)
    primary.get_layer_kv_with_page_table = lambda layer: (torch.zeros(6,64,1,576), None, table)
    model = NS(config=NS(indexer_types=['sliding']),
               model=NS(layers=[NS(self_attn=NS())]))
    widths = torch.tensor([0,1,k+1], dtype=torch.int32)
    view = NS(plan=NS(batch_key=(3,2,1)), draft_k=k, write_widths=widths,
              state=NS(cache_seqlens=torch.tensor([63,64,65], dtype=torch.int32)))
    contexts = ServingVerifyContexts(model=model, model_name='HY4-A49B', primary=primary,
                                    auxiliary=None, capture=Mock(), max_seqlen=128)
    metadata = contexts.metadata(view, torch.zeros(3,k+1,dtype=torch.int64))
    ctx = metadata['attention_contexts'][0]
    flat = torch.arange(3*(k+1)*576, dtype=torch.float32).to(torch.bfloat16).reshape(-1,576)
    ctx.write_kv(flat, torch.zeros(3*(k+1), dtype=torch.int64))
    args, kwargs = primary.calls[-1]
    assert args[0].shape == (3,k+1,1,576)
    assert torch.equal(args[0].flatten(), flat.flatten())
    assert kwargs['valid_token_widths'] is widths


@pytest.mark.parametrize('k', [1,3,15])
def test_bounded_primary_and_fp8_auxiliary_writer_uses_same_widths(k):
    primary, aux = DevicePool(3), DevicePool(3)
    widths = torch.tensor([0,1,k+1],dtype=torch.int32)
    view = NS(plan=NS(batch_key=(3,2,1)),draft_k=k,write_widths=widths,
              state=NS(cache_seqlens=torch.tensor([63,64,65],dtype=torch.int32)))
    captured = []
    writer = BoundedVerifyWriter(view,primary,aux,lambda *a, **kw: captured.append(kw))
    writer.write(0,torch.zeros(3,k+1,1,576,dtype=torch.bfloat16))
    writer.write(0,torch.zeros(3,k+1,1,128,dtype=torch.float8_e4m3fn),
                 scales=torch.ones(3,k+1,dtype=torch.float32),auxiliary=True)
    assert primary.calls[0][1]['valid_token_widths'] is widths
    assert aux.calls[0][1]['valid_token_widths'] is widths
    assert captured[1]['k'].dtype == torch.float8_e4m3fn
    assert captured[1]['scales'].dtype == torch.float32


def test_prefix_kv_hit_requires_matching_host_tap_artifact():
    from batchgen.prefix_reuse.prefill import lookup_prefix_cache_for_prefill
    store = SpecHiddenTapStore((0,), prefix_capacity_bytes=4096)
    ids = torch.arange(64)
    store.capture('old', {0: torch.ones(64,8,dtype=torch.bfloat16)}, ids, 63)
    store.on_sequences_finished(('old',))
    assert 'old' not in store.entries
    cap = store.seed_prefix('new', list(range(65)))
    assert cap == 64
    assert store.entries['new'].hidden_history[0].device.type == 'cpu'
    calls = []
    def lookup(namespace, tokens):
        calls.append(tokens)
        cached = len(tokens) // 64 * 64
        return NS(common_cached_tokens=cached, attachment_handle=int(bool(cached)),
                  materialization_spans=[] if not cached else [NS(group_id=0, raw_end_token=64,
                                                                  pages=[NS(page_id=3)])])
    coordinator = NS(lookup_and_attach=lookup, release_attachment=Mock())
    result = lookup_prefix_cache_for_prefill(coordinator=coordinator, namespace_digest=(0,0,0,0),
        prompt_token_ids=[list(range(65)), [99]*65], page_size_tokens=64,
        max_cached_tokens=[cap, store.seed_prefix('miss', [99]*65)])
    assert calls == [list(range(64)), []]
    assert result.compute_cached_tokens == (64,0)
    store.capture('new', {0: torch.full((1,8),2,dtype=torch.bfloat16)}, torch.tensor([64]),64,start=64)
    assert store.entries['new'].hidden_history[0].shape == (65,8)
    # A bounded sidecar eviction is an ordinary composite prefix-cache miss.
    bounded = SpecHiddenTapStore((0,), prefix_capacity_bytes=1600)
    for uuid, tokens in [('first', ids), ('second', torch.full((64,),99))]:
        bounded.capture(uuid, {0: torch.ones(64,8,dtype=torch.bfloat16)}, tokens,99)
        bounded.on_sequences_finished((uuid,))
    assert len(bounded.prefixes) == 1
    assert bounded.seed_prefix('after_eviction', list(range(65))) == 0


def test_prefill_group_mirror_carries_host_taps(monkeypatch):
    import batchgen.distributed.decode_dp_group as groups
    from batchgen.worker.prefill_mirror import mirror_group_host_kv
    monkeypatch.setattr(groups, 'host_page_table_payload', lambda *a: {'global_ids': [0]})
    monkeypatch.setattr(groups, 'install_host_page_tables', lambda *a: None)
    slots = [None,None]
    def gather(out, payload):
        if payload is not None:
            slots[0] = payload
        out[:] = slots
    leader, follower = SpecHiddenTapStore((0,)), SpecHiddenTapStore((0,))
    leader.capture('a', {0: torch.ones(3,8,dtype=torch.bfloat16)}, torch.arange(3),2)
    common = dict(uuids=['a'], prefix_states={}, trajectory=False, group_size=2,
                  global_batch=NS(get_sequence=lambda _: NS()), host_views={},
                  prefill_state=None, prefix_reuse=NS(install_state=Mock()), traj_store=None,
                  dist_module=NS(all_gather_object=gather))
    for rank, store in enumerate((leader, follower)):
        rank_ctx = NS(rank=rank, world_size=2, local_world_size=2, owns_host_kv=lambda _, r=rank: r == 0)
        mirror_group_host_kv(**common, rank_ctx=rank_ctx, tap_store=store)
    assert torch.equal(follower.entries['a'].hidden_history[0], leader.entries['a'].hidden_history[0])
    assert follower.entries['a'].input_ids.device.type == 'cpu'


def test_worker_gathers_sharded_prefill_taps_before_host_retention():
    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = NS()
        def forward(self, value):
            return value + 1
    layer = Layer()
    model = NS(config=NS(dfly_config={}), model=NS(layers=[layer]))
    store = SpecHiddenTapStore((0,))
    calls = []
    def gather(hidden, total):
        calls.append(total)
        return hidden[0].repeat(2,1)
    worker = NS(model=model, spec_tap_store=store, _spec_settings=NS(algorithm='eagle3'),
                parallel_manager=NS(gather_prefill_hidden_rows=gather, prefill_uses_streamed_sp8=lambda: True))
    with worker_method('_capture_spec_prefill')(worker, [('a',0,4,0)], torch.arange(4)):
        layer(torch.zeros(1,2,8,dtype=torch.bfloat16))
    assert calls == [4]
    assert store.entries['a'].hidden_history[0].shape == (4,8)


def test_spec_control_agrees_depth_token_layout_and_tp_random_draws(monkeypatch):
    import torch.distributed as dist

    from batchgen.worker.spec_serving_stepper import SpecServingControl
    gathered = [3,3,1,1]
    def gather(out, value, **kw):
        for result, count in zip(out, gathered):
            result.fill_(count)
    monkeypatch.setattr(dist, 'all_gather', gather)
    monkeypatch.setattr(dist, 'all_gather_object', Mock(side_effect=AssertionError('object collective')))
    broadcasts = []
    def broadcast(value, **kwargs):
        broadcasts.append(kwargs)
        value.fill_(0.125)
    monkeypatch.setattr(dist, 'broadcast', broadcast)
    bindings = []
    control = SpecServingControl(world_size=4, process_group=object(), tp_size=2,
        bind_counts=lambda **kw: bindings.append(kw['counts']), begin_forward=Mock(), end_forward=Mock(),
        max_draft_k=3, rank=1, tp_group=object())
    control.apply_agreed_draft_k(1)
    assert control.choose_depth(3,2) == 1
    gathered[:] = [4,4,6,6]
    control.bind_rows(4)
    control.bind_tokens(4, width=1)
    assert bindings == [(4,4,6,6)]
    assert torch.equal(control.uniform((2,4),device='cpu'), torch.full((2,4),0.125))
    assert broadcasts[0]['src'] == 0
    gathered[:] = [4,3,6,6]
    with pytest.raises(ValueError, match='TP peers'):
        control.bind_rows(4)


def test_startup_rejects_config_without_draft_weights(monkeypatch, tmp_path):
    path = checkpoint(tmp_path, 'eagle3')
    (tmp_path / 'model.safetensors').unlink()
    with pytest.raises(ValueError, match='weights must exist'):
        startup(monkeypatch, algorithm='eagle3', path=path)


def test_empty_serving_rows_still_execute_the_target_collective(tmp_path, monkeypatch):
    worker, control, _, store, runtime, pool, host, dma = live_runtime(tmp_path,monkeypatch,rows=1)
    pool.page_table_slot_index_tensor = torch.empty(0,dtype=torch.int32)
    control.bind([],model_context_length=128)
    counts = retire_step(worker,control,[],0)
    assert tuple(counts) == ()
    assert len(runtime.model.calls) == 1
    runtime.control.begin_forward.assert_called_once_with(carry=True)
    runtime.control.end_forward.assert_called_once()
    assert not runtime.pending_taps


@pytest.mark.parametrize("prefix,max_seqlen", [(63, 128), (1150, 32768)])
def test_hy4_selector_preserves_released_fp8_query_scaling(monkeypatch, prefix, max_seqlen):
    import sys
    from types import ModuleType

    from batchgen.models.hy.hy_v4 import serving_indexer as indexer_ops
    primary, aux = DevicePool(1), DevicePool(1)
    from tests.test_gpu_page_table_stability import (
        GPUPagedKVCacheManager,
        GPUPagedKVConfig,
    )
    scoring = GPUPagedKVCacheManager(config=GPUPagedKVConfig(
        num_layers=1, num_pages=32, page_size_tokens=64, num_k_heads=1, k_head_dim=132,
        num_v_heads=0, v_head_dim=0, kv_dtype=torch.uint8, max_model_len=max_seqlen,
        cuda_graph_max_slots=1), device="cpu")
    scoring.initialize()
    scoring.allocate_pages_for_sequences([0], [prefix + 4])
    scoring.rebuild_page_table([0])
    aux.get_layer_kv_with_scoring_page_table = scoring.get_layer_kv_with_scoring_page_table
    hidden = torch.zeros(4,8,dtype=torch.bfloat16)
    query = torch.tensor([1.,2.,4.,8.],dtype=torch.bfloat16)[None,None].expand(4,2,4)
    gates = torch.full((4,2),3.)
    monkeypatch.setattr(indexer_ops, 'ensure_rotary_tables', lambda *a: (None,None))
    writes = []
    def write(indexer, h, **kw):
        writes.append(kw)
        return torch.zeros(4,128,dtype=torch.float8_e4m3fn), torch.ones(4,dtype=torch.float32)
    monkeypatch.setattr(indexer_ops, 'write_decode_index_keys_fp8', write)
    monkeypatch.setattr(indexer_ops, 'project_index_q_and_gates', lambda *a: (query,gates))
    scorer = ModuleType('batchgen_kernels.attention.dsa.paged_mqa_scorer')
    observed = []
    def score(**kw):
        observed.append(kw)
        assert kw["aux_page_table"].shape[1] == (max_seqlen + 63) // 64
        assert kw["block_table"].shape[1] == (max_seqlen + 63) // 64
        assert kw["max_seqlen"] == max_seqlen
        kw['top_k_indices'].fill_(-1)
        kw['top_k_indices'][:,0] = 0
    scorer.paged_mqa_score_and_topk_out = score
    monkeypatch.setitem(sys.modules, scorer.__name__, scorer)
    cfg = NS(index_topk=4)
    contexts = ServingVerifyContexts(model=NS(config=cfg),model_name='HY4-A49B',primary=primary,
                                    auxiliary=aux,capture=Mock(),max_seqlen=max_seqlen)
    widths = torch.tensor([1],dtype=torch.int32)
    view = NS(plan=NS(batch_key=(0,)),draft_k=3,write_widths=widths,
              state=NS(cache_seqlens=torch.tensor([prefix],dtype=torch.int32)))
    writer = BoundedVerifyWriter(view,primary,aux,Mock())
    module = NS(indexer=NS(index_n_heads=2,index_head_dim=4),rotary_emb=NS())
    selected = contexts._hy_select(view,writer,0,module,query,hidden,None,None,
                                   torch.full((4,),prefix + 1,dtype=torch.int32))
    assert selected.dtype == torch.int32 and selected.shape == (4,4)
    assert torch.equal(writes[0]['slot_indices'], torch.full((4,),-1,dtype=torch.int32))
    assert aux.calls[-1][1]['valid_token_widths'] is widths
    assert observed[0]['q_prequantized'] is True
    assert observed[0]['q_fp8'].dtype == torch.float8_e4m3fn
    torch.testing.assert_close(observed[0]['head_gates'], gates * (8 / 448))


def test_last_sparse_prefill_layer_captures_topk_before_carry_reset(monkeypatch):
    """Execute the real final-layer wrapper method inside the serving tap scope."""
    from batchgen.models.glm.glm5 import sparse_prefill
    from batchgen.models.spec_verify_contexts import capture_prefill_hidden
    source = ROOT / 'batchgen/models/glm/glm5/wrappers.py'
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='GLM5AttnWrapper')
    methods = [n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in (
        '_forward_prefill_glm52_sparse','_reset_glm52_prefill_carry')]
    namespace=dict(torch=torch, __package__='batchgen.models.glm.glm5')
    code=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),*methods],type_ignores=[])
    exec(compile(ast.fix_missing_locations(code),str(source),'exec'),namespace)
    topk=torch.arange(4097*4,dtype=torch.int32).reshape(4097,4)
    class Wrapper(torch.nn.Module):
        _dsa_prefill_prev_topk_indices=topk
        _dsa_prefill_pool=None
        _dsa_prefill_causal_starts=torch.zeros(4097,dtype=torch.int32)
        _dsa_prefill_causal_ends=torch.arange(1,4098,dtype=torch.int32)
        _reset_glm52_prefill_carry=namespace['_reset_glm52_prefill_carry']
        _forward_prefill_glm52_sparse=namespace['_forward_prefill_glm52_sparse']
        def __init__(self):
            super().__init__()
            self.layer_idx=77
            self.module=NS(config=NS(num_hidden_layers=78),indexer=None)
            self.phase_state=NS(position_ids=torch.arange(4097),prepack_max_seqlen=4097)
            self.weight_dequant_scale={}
            self._fp8_absorb_weights=object()
        def _indexer_applies_hadamard(self): return False
        def _record_glm52_prefill_path(self,*a): pass
        def _offload_prepacked_kv(self,*a): pass
        def _finish_glm52_prefill_path_counts(self): pass
        def forward(self,x): return self._forward_prefill_glm52_sparse(x)[0]
    namespace['GLM5AttnWrapper']=Wrapper
    monkeypatch.setattr(sparse_prefill,'glm52_sparse_prefill_prepacked',lambda **kw:
                        NS(topk_indices=topk,attn_output=kw['hidden_states'],primary_kv=None))
    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn=Wrapper()
        def forward(self,x): return self.self_attn(x)
    last=Layer()
    model=NS(config=NS(),model=NS(layers=[None]*77+[last]))
    with capture_prefill_hidden(model,(77,)) as captures:
        last(torch.ones(4097,8))
    assert Wrapper._dsa_prefill_prev_topk_indices is None
    assert not hasattr(last.self_attn,'_prefill_selection_callback')
    torch.testing.assert_close(captures.selections[77][0],topk)
    assert captures[77].shape==(1,4097,8)


def test_kimi_context_requires_the_reserved_runtime_interface():
    # Creating another interface here would silently reset the reserved
    # checkpoint budget to zero and make the checkpoint tier unreachable.
    with pytest.raises(ValueError, match="runtime-reserved target interface"):
        ServingVerifyContexts(model=NS(), model_name="moonshotai/Kimi-K3.1-Pro",
                              primary=None, auxiliary=None, capture=None, max_seqlen=128)


@pytest.mark.parametrize("model_name,algorithm,num_tokens,expected", [
    ("openai/gpt-oss-120b", "eagle3", 3, {"max_draft_k": 3}),
    ("openai/gpt-oss-120b", "dflash", 9, {"max_draft_k": 9}),
    ("zai-org/GLM-5.3-FP8", "mtp", 3, {"load_mtp_layer": True}),
    ("tencent/Hy4", "dfly", 6, {"load_dfly": True}),
    ("moonshotai/Kimi-K3.1-Pro", "dflash", 4, {}),
])
def test_input_arguments_accepts_native_spec_manager_options(model_name, algorithm, num_tokens, expected):
    from dataclasses import dataclass
    from typing import Dict, List, Optional

    cls_node = next(n for n in TREE.body if isinstance(n, ast.ClassDef) and n.name == "InputArguments")
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), cls_node],
        type_ignores=[],
    )
    values = {"dataclass": dataclass, "Optional": Optional, "List": List, "Dict": Dict, "detect_gpu_arch": lambda: "sm_103"}
    exec(compile(ast.fix_missing_locations(module), str(SOURCE), "exec"), values)
    InputArguments = values["InputArguments"]

    settings = NS(model_name=model_name, algorithm=algorithm, num_tokens=num_tokens)
    options = composition_root.native_spec_manager_options(settings)
    assert options == expected
    args = InputArguments(huggingface_ckpt_name=model_name, **options)
    for key, value in expected.items():
        assert getattr(args, key) == value


@pytest.mark.parametrize("backend", ["nccl", "gloo"])
@pytest.mark.parametrize("stall_at", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("shutdown", [False, True])
def test_initial_bind_uses_deadline_and_clean_shutdown(tmp_path, monkeypatch, backend, stall_at, shutdown):
    case = live_decode_loop(tmp_path, monkeypatch)
    factory = case.worker._create_serving_decode_stepper
    observed = []

    def create(**kwargs):
        executor = factory(**kwargs)
        assert case.runtime.control._require_wait_hooks
        observed.append(boundary_gather_backend(
            monkeypatch, case.runtime.control, backend, stall_at=stall_at))
        return executor

    case.worker._create_serving_decode_stepper = create
    case.worker._cohort_shutdown_requested = lambda: shutdown
    case.namespace["time"] = NS(monotonic=Mock(side_effect=[100, 111]))
    if shutdown:
        assert case.run() == ([case.seq.uuid], [0])
        assert case.worker._cohort_shutdown_observed
        case.worker._quiesce_decode_for_cohort_shutdown.assert_called_once_with(None)
    else:
        with pytest.raises(TimeoutError, match="boundary spec gather timed out.*decode step 0"):
            case.run()
        case.worker._quiesce_decode_for_cohort_shutdown.assert_not_called()
    assert not case.runtime.model.calls
    calls, events, works = observed[0]
    assert len(calls) == stall_at
    for event in events:
        event.synchronize.assert_not_called()
    if works:
        works[-1].wait.assert_not_called()


@pytest.mark.parametrize("shutdown", [False, True])
def test_post_loop_completion_drain_is_bounded(tmp_path, monkeypatch, shutdown):
    case = live_decode_loop(tmp_path, monkeypatch)
    channel = case.worker._completion_delivery
    drain = channel.drain
    draining = []
    pending = Future()
    teardown = []
    decide = case.namespace["decide_after_page_boundary"]

    def decide_and_mark(*a, **kwargs):
        result = decide(**kwargs)
        teardown.append(True)
        return result

    case.namespace["decide_after_page_boundary"] = decide_and_mark

    def stall(**hooks):
        if not teardown:
            return drain(**hooks)
        assert callable(hooks["deadline_check"]) and callable(hooks["shutdown_probe"])
        draining.append(True)
        channel._pending = pending
        return drain(**hooks)

    monkeypatch.setattr(channel, "drain", stall)
    finish = Mock()
    case.namespace["finish_decode_round"] = finish
    case.namespace["time"] = NS(monotonic=lambda: 111 if draining else 100, perf_counter=time.perf_counter)
    case.worker._cohort_shutdown_requested = lambda: shutdown and bool(draining)
    if shutdown:
        assert case.run() == ([], [])
        case.worker._quiesce_decode_for_cohort_shutdown.assert_called_once_with(None)
        assert case.worker._cohort_shutdown_observed
    else:
        with pytest.raises(TimeoutError, match="completion delivery drain timed out"):
            case.run()
    assert channel._pending is pending
    finish.assert_not_called()


def test_finish_round_receives_same_deadline_as_completion_drain(tmp_path, monkeypatch):
    case = live_decode_loop(tmp_path, monkeypatch)
    channel = case.worker._completion_delivery
    drain = Mock(wraps=channel.drain)
    monkeypatch.setattr(channel, "drain", drain)
    finish = Mock()
    case.namespace["finish_decode_round"] = finish
    case.run()
    assert finish.call_args.kwargs["deadline_check"] is drain.call_args.kwargs["deadline_check"]
    assert finish.call_args.kwargs["shutdown_probe"] == case.worker._cohort_shutdown_requested
    assert case.worker._decode_state.step_scheduler is None


def attach_real_quiesce(worker):
    from batchgen.worker.async_dma_channel import (
        quiesce_decode_for_cohort_shutdown,
    )
    if not hasattr(worker, "_decode_state"):
        worker._decode_state = DecodeRuntimeState()
    worker._decode_state.bind_step_channels(worker._step_control_transport, worker._step_boundary_transport, None)
    worker._decode_state.bind_step_scheduler(getattr(worker, "_decode_step_scheduler", None))
    worker._async_dma = worker._ensure_async_dma()
    worker._kv_capacity_engine = Mock()
    worker._decode_phase_context = Mock()
    worker.disable_decode_watchdog = Mock()
    worker._rank_sync_engine = NS(
        self_exit_on_quiesce_deadline=Mock(), record_quiesce_device_event=lambda **kw: NS(query=lambda: True),
        pending_kv_appends_done=lambda **kw: all(t.done() for t in kw["pending_tasks"]),
        poll_until=lambda **kw: kw["ready"](),
    )
    worker._self_exit_on_quiesce_deadline = Mock(side_effect=AssertionError("quiesce failed"))
    worker._quiesce_decode_for_cohort_shutdown = worker_method(
        '_quiesce_decode_for_cohort_shutdown',
        quiesce_decode_for_cohort_shutdown=quiesce_decode_for_cohort_shutdown,
        os=NS(_exit=lambda code: worker._self_exit_on_quiesce_deadline(code))).__get__(worker)


def test_shutdown_resets_presubmitted_vote_and_allows_transport_reentry(tmp_path, monkeypatch):
    case = live_decode_loop(tmp_path, monkeypatch, budget=10)
    attach_real_quiesce(case.worker)
    old_control = case.worker._decode_state.control_transport
    old_boundary = case.worker._decode_state.boundary_transport
    case.worker._cohort_shutdown_requested = lambda: ("vote", 2, 1) in case.events
    assert case.run() == ([case.seq.uuid], [0])
    assert old_control._pending is not None
    assert case.worker._decode_state.step_scheduler is None
    assert case.worker._decode_state.control_transport is not old_control
    assert case.worker._decode_state.boundary_transport is not old_boundary
    assert case.worker._decode_state.control_transport._pending is None
    assert case.worker._decode_state.boundary_transport._pending is None
    # Re-enter the real control scheduler without discarding unretired
    # speculative tokens: the speculative runtime independently guards those.
    from batchgen.contracts.decode_step import StepActionFlags
    scheduler = StepScheduler(transport=case.worker._decode_state.control_transport,
                              async_dma=DecodeRoundAsyncChannel(), page_size=64,
                              boundary_transport=case.worker._decode_state.boundary_transport)
    scheduler.bind([case.seq], model_context_length=128)
    scheduler.vote(2, StepActionFlags.NONE)
    assert scheduler.poll_commit() is not None
    scheduler.begin_boundary_fence(2)
    assert scheduler.poll_boundary_fence(2)
    assert case.worker._decode_state.control_transport._pending is None
    assert case.worker._decode_state.boundary_transport._pending is None


@pytest.mark.parametrize("shutdown", [False, True])
def test_worker_kv_wait_threads_deadline_without_losing_shutdown_outcome(shutdown):
    from batchgen.worker.admission.context import WaitOutcome
    from tests.worker.test_wave2_dma_quiesce import _engine_wait

    dma = DecodeRoundAsyncChannel()
    task = NS(done=lambda: False, wait=Mock(side_effect=AssertionError("blocking wait")))
    dma.record_kv_append(task, "keepalive")
    engine_wait = _engine_wait(dma, Mock(side_effect=AssertionError("device sync")))
    worker = NS(_ensure_async_dma=lambda: dma, _decode_phase_context=object,
                _kv_capacity_engine=NS(_wait_pending_kv_append_tasks=
                    lambda ctx, async_dma, **kw: engine_wait(**kw)))
    deadline = Mock(side_effect=TimeoutError("KV deadline"))
    worker = NS(async_dma=dma, kv_engine=worker._kv_capacity_engine, phase_ctx=object())
    wait = decode_engine.wait_pending_kv_append_tasks
    if shutdown:
        outcome = wait(worker, defer_errors=True, cohort_shutdown_probe=lambda: True,
                       deadline_check=deadline)
        assert outcome == WaitOutcome(0, aborted_for_shutdown=True)
        deadline.assert_not_called()
    else:
        with pytest.raises(TimeoutError, match="KV deadline"):
            wait(worker, defer_errors=True, cohort_shutdown_probe=lambda: False,
                 deadline_check=deadline)
    task.wait.assert_not_called()
    assert dma.pending_kv_append_tasks == (task,)
    assert dma.pending_kv_append_tensors == ("keepalive",)


@pytest.mark.parametrize("ready", [False, True])
def test_shutdown_transport_reset_waits_for_both_streams_and_reuses_groups(monkeypatch, ready):
    from batchgen.contracts.decode_step import StepControlVote
    from batchgen.worker.step_control_transport import (
        create_step_control_transport,
    )

    monkeypatch.setattr(torch.distributed, "get_backend", lambda group: "nccl")
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    new_group = Mock(side_effect=AssertionError("new NCCL group on reset"))
    monkeypatch.setattr(torch.distributed, "new_group", new_group)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    recorded = []
    events = []

    def event():
        e = NS(record=lambda stream: recorded.append(stream), query=Mock(return_value=ready))
        events.append(e)
        return e

    monkeypatch.setattr(torch.cuda, "Event", event)
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda shape, **kw: empty(shape, dtype=kw['dtype'], device='cpu'))

    def gather(output, local, **kwargs):
        output.copy_(local.repeat(2))
        return NS(block_current_stream=Mock())

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    transports = [create_step_control_transport(
        'side_stream_nccl', world_size=2, process_group=object(), side_stream=object(),
    ) for _ in range(2)]
    for transport in transports:
        transport.submit_vote(StepControlVote(2))
    dma = DecodeRoundAsyncChannel()
    worker = NS(rank=0, torch_device='cpu', _ensure_async_dma=lambda: dma,
                _step_control_transport=transports[0], _step_boundary_transport=transports[1],
                _decode_step_scheduler=object(), _wait_pending_kv_append_tasks=Mock(),
                disable_decode_watchdog=Mock())
    attach_real_quiesce(worker)
    worker._self_exit_on_quiesce_deadline = Mock()
    scheduler = worker._decode_state.step_scheduler
    recorded.clear()
    worker._quiesce_decode_for_cohort_shutdown()
    assert recorded == [t.stream for t in transports]
    new_group.assert_not_called()
    if ready:
        worker._self_exit_on_quiesce_deadline.assert_not_called()
        assert worker._decode_state.step_scheduler is None
        for old, new in zip(transports, (worker._decode_state.control_transport, worker._decode_state.boundary_transport)):
            assert new is not old and new._pending is None
            assert new.process_group is old.process_group and new.stream is old.stream
            handle = new.submit_vote(StepControlVote(2))
            assert new.poll_commit(handle, step_id=2, previous_step_id=-1) is not None
    else:
        worker._self_exit_on_quiesce_deadline.assert_called_once()
        assert worker._decode_state.step_scheduler is scheduler
        assert worker._decode_state.control_transport is transports[0]
        assert worker._decode_state.boundary_transport is transports[1]
        assert all(t._pending is not None for t in transports)


def run_worker_page_collectives(worker, clock, *, pending_load=None):
    """Run the actual fence, page boundary dispatch, and shutdown catch."""
    import inspect

    from batchgen.worker import decode_engine as engine

    method = ast.parse(inspect.getsource(engine.run_decoupled_gpu_decode)).body[0]
    loop = next(n for n in method.body if isinstance(n, ast.While))
    boundary = next(n for n in loop.body if isinstance(n, ast.If)
                    and ast.unparse(n.test) == '_resolution.commit.action_flags & STEP_BOUNDARY_ACTIONS')
    start = next(i for i, n in enumerate(boundary.body) if isinstance(n, ast.Expr)
                 and isinstance(n.value, ast.Call)
                 and ast.unparse(n.value.func) == 'step_control.begin_boundary_fence')
    stop = next(i for i, n in enumerate(boundary.body) if isinstance(n, ast.Try)
                and any(isinstance(x, ast.Call) and ast.unparse(x.func) == 'deps.boundary_executor.page_boundary_fast'
                        for x in ast.walk(n)))
    wrapper = ast.parse('def page_boundary(decode_uuids, batch, pending_async_task, pending_load_uuids, pending_load_local, pending_load_global):\n    pass').body[0]
    wrapper.body = [*step_wait_setup(loop), *boundary.body[start:stop + 1],
                    ast.Return(value=ast.Constant('complete'))]
    namespace = dict(vars(engine), deps=worker.deps, step_control=worker.control, async_dma=worker.dma,
                     time=NS(monotonic=clock), logging=logging,
                     pending_async_task=pending_load, _step_timer=worker.timer, _step_split=None,
                     decode_uuids=['row-0'], batch=[0], gpu_manager=worker.manager,
                     pending_load_uuids=['row-0'] if pending_load else [],
                     pending_load_local=[0] if pending_load else [],
                     pending_load_global=[0] if pending_load else [])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[])),
                 str(SOURCE), 'exec'), namespace)
    return namespace['page_boundary'](**{name: namespace[name] for name in (
        'decode_uuids', 'batch', 'pending_async_task', 'pending_load_uuids', 'pending_load_local', 'pending_load_global',
    )})


def page_collective_case(monkeypatch, stall_at, shutdown):
    """Real dispatch/planner/KV stats with a peer that stops at one transport op."""
    from batchgen.worker.engine.continuous_batching import FastBoundaryTimingStats
    from batchgen.worker import bounded_collective as bounded
    from batchgen.worker import decode_engine as engine
    from batchgen.worker.admission import boundary_executor
    from batchgen.worker.admission import boundary_planner as planner
    from batchgen.worker.boundary import BoundaryDecisions
    from batchgen.worker.completion import CompletionContext
    from batchgen.worker.decode_state import DecodeRuntimeState
    from batchgen.worker.kv_capacity_engine import KVCapacityEngine
    from batchgen.worker.kv_capacity_state import KVCapacityState
    from tests.worker.test_decode_round_deps import make_deps

    state = NS(stalled=False, gathers=0, broadcasts=0, barriers=0, works=[])
    seq = sequence()
    seq.decode_dp_group = 0
    seq.validate_metadata = Mock()  # This fixture isolates transport, not metadata validation.
    pool = NS(get_sequence=lambda uuid: seq, get_sequences_by_status=lambda status: [])
    host_view = NS(get_stats=lambda: NS(num_free_pages=128, num_total_pages=256))
    facts = NS(rank=0, world_size=2, device='cpu', local_rank=0, local_world_size=2,
               attn_tp_size=2, max_step_tokens=1, crossing_reserve_pages=0, enable_prefix_cache=False,
               enable_host_kv_eviction=False, page_size=64, host_kv_chunk_size=64,
               rank_ctx=NS(num_nodes=1, node_of=lambda rank: 0))
    ctx = NS(facts=facts, host_view=host_view, core_engine=NS(), lifecycle_observer=None, chunk_sizer=None,
             sched=NS(pool=pool, seq_table=NS(uuid_to_local={'row-0': 0}, local_to_uuid={0: 'row-0'}),
                      trajectories=NS(trajectory_book=None, has_sequence=lambda uuid: False)))
    decisions = BoundaryDecisions(
        completed_uuids=[], active_uuids=['row-0'], host_growth_uuids=[], host_growth_pages=[],
        growth_feasible=True, host_evicted_uuids=[], onhold_uuids=[], seqs_needing_extension=[],
        new_load_uuids=[], decode_uuids_final=['row-0'])
    monkeypatch.setattr(planner, '_compute_decisions', lambda *args: decisions)
    kv_state = KVCapacityState()
    kv = KVCapacityEngine(kv_state)
    kv.rebuild_page_table_for_batch = Mock()
    kv._finalize_async_load_minimal = Mock(return_value=(['row-0'], [0]))
    kv._get_host_kv_utilization = Mock(return_value=dict(num_free_pages=128, num_total_pages=256))
    kv._credit_reclaimable_prefix_pages = lambda ctx, stats: stats
    decode_state = DecodeRuntimeState()
    decode_state.set_cumulative_iterations(7)
    worker = NS(rank=0, local_rank=1, world_size=2, torch_device='cpu', global_batch=pool,
                enable_decode_preemption=bool(stall_at and 'watermark' in stall_at),
                enable_host_kv_eviction=False, host_kv_watermark=0,
                _cohort_shutdown_requested=lambda: shutdown and state.stalled,
                _quiesce_decode_for_cohort_shutdown=Mock(return_value=NS(self_exit_required=False)),
                _decode_phase_context=lambda: ctx, _kv_capacity_engine=kv,
                _sync_decode_moe_rank_counts=Mock(), dma=DecodeRoundAsyncChannel())
    worker._apply_boundary_decisions = Mock(return_value=(['row-0'], [0], None, [], [], [], False, None))
    monkeypatch.setattr(boundary_executor.BoundaryExecutor, 'apply', worker._apply_boundary_decisions)
    rank_sync = NS(_cohort_shutdown_requested=worker._cohort_shutdown_requested,
                   mark_cohort_shutdown_observed=Mock(),
                   sync_decode_moe_rank_counts=worker._sync_decode_moe_rank_counts)
    worker.deps = make_deps(
        rank_ctx=facts, torch_device='cpu', phase_ctx=ctx, decode_state=decode_state,
        kv_state=kv_state, kv_engine=kv, async_dma=worker.dma, rank_sync=rank_sync,
        phase_runtime=NS(decode_padding_bsz=0), boundary_timing_factory=FastBoundaryTimingStats,
        boundary_planner=planner, boundary_executor=boundary_executor, lifecycle=Mock(),
        quiesce_decode=worker._quiesce_decode_for_cohort_shutdown,
        completion_ctx=CompletionContext(frozenset(), 10_000, 0),
        step_timeout=10, enable_decode_preemption=worker.enable_decode_preemption,
    )
    worker.manager = NS(is_initialized=True, config=NS(num_pages=128),
                        free_page_count_fast=lambda: 64, count_exclusive_gpu_pages=lambda index: 64,
                        page_table_slot_order=[0], page_table_gpu_table=None)
    worker.control = NS(begin_boundary_fence=Mock(), poll_boundary_fence=Mock(return_value=True),
                        flush_completions=Mock(return_value=True))
    worker.timer = Mock()

    def work_for(label):
        state.stalled = label == stall_at
        work = NS(is_completed=Mock(return_value=not state.stalled),
                  exception=Mock(return_value=None), wait=Mock())
        state.works.append(work)
        return work

    def gather(outputs, local, *, group, async_op):
        assert async_op and group is None
        state.gathers += 1
        labels = {1: 'uuid length', 2: 'uuid payload', 3: 'planner length', 4: 'planner payload',
                  5: 'validation length', 6: 'validation payload', 7: 'host stats', 8: 'watermark length'}
        for out in outputs:
            out.copy_(local)
        if state.gathers == 7:
            outputs[1].fill_(-1)  # Only the node leader publishes host allocator stats.
        return work_for(labels[state.gathers])

    def broadcast(tensor, *, src, group, async_op):
        assert async_op and group is None and src == 0
        state.broadcasts += 1
        return work_for('broadcast length' if state.broadcasts == 1 else 'broadcast payload')

    def barrier(*, group, async_op):
        assert async_op and group is None
        state.barriers += 1
        return work_for('load barrier' if stall_at == 'load barrier' else 'final barrier')

    monkeypatch.setattr(bounded.dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(bounded.dist, 'get_world_size', lambda group=None: 2)
    monkeypatch.setattr(bounded.dist, 'get_backend', lambda group=None: 'gloo')
    monkeypatch.setattr(bounded.dist, 'all_gather', gather)
    monkeypatch.setattr(bounded.dist, 'broadcast', broadcast)
    monkeypatch.setattr(bounded.dist, 'barrier', barrier)
    clock = Mock(side_effect=lambda: 111 if state.stalled else 100)
    monkeypatch.setattr(engine, 'time', NS(monotonic=clock, perf_counter=time.perf_counter))
    return worker, state, clock


@pytest.mark.parametrize('stall_at', [
    'uuid length', 'uuid payload', 'load barrier', 'planner length', 'planner payload',
    'validation length', 'validation payload', 'host stats', 'broadcast length',
    'broadcast payload', 'final barrier', 'watermark length',
])
@pytest.mark.parametrize('shutdown', [False, True])
def test_page_collectives_after_fence_use_worker_deadline_and_quiesce(monkeypatch, stall_at, shutdown):
    worker, state, clock = page_collective_case(monkeypatch, stall_at, shutdown)
    pending = NS(done=Mock(return_value=True), result=Mock()) if stall_at == 'load barrier' else None
    if shutdown:
        assert run_worker_page_collectives(worker, clock, pending_load=pending) == (['row-0'], [0])
        worker.deps.rank_sync.mark_cohort_shutdown_observed.assert_called_once_with()
        worker._quiesce_decode_for_cohort_shutdown.assert_called_once()
        assert worker._quiesce_decode_for_cohort_shutdown.call_args.kwargs['pending_async_task'] is pending
        worker.timer.finish.assert_called_once_with(None)
    else:
        with pytest.raises(TimeoutError, match=r'timed out.*decode step 7.*decode_step_timeout=10'):
            run_worker_page_collectives(worker, clock, pending_load=pending)
        worker._quiesce_decode_for_cohort_shutdown.assert_not_called()
        worker.timer.finish.assert_not_called()
    worker.control.poll_boundary_fence.assert_called_once_with(7)
    assert state.stalled
    state.works[-1].wait.assert_not_called()
    if stall_at == 'load barrier':
        worker._kv_capacity_engine._finalize_async_load_minimal.assert_not_called()
    if 'broadcast' in stall_at:
        worker._apply_boundary_decisions.assert_not_called()


def test_page_collectives_complete_and_forward_same_hooks(monkeypatch):
    worker, state, clock = page_collective_case(monkeypatch, None, False)
    assert run_worker_page_collectives(worker, clock) == 'complete'
    assert state.gathers == 7 and state.broadcasts == 2 and state.barriers == 1
    hooks = worker._apply_boundary_decisions.call_args.kwargs
    assert callable(hooks['deadline_check'])
    assert hooks['shutdown_probe'] == worker._cohort_shutdown_requested
    sync_hooks = worker._sync_decode_moe_rank_counts.call_args.kwargs
    assert sync_hooks['deadline_check'] is hooks['deadline_check']
    assert sync_hooks['shutdown_probe'] is hooks['shutdown_probe']


@pytest.mark.parametrize('boundary', ['dispatch_page_boundary', 'decide_after_page_boundary'])
@pytest.mark.parametrize('shutdown', [False, True])
def test_boundary_real_worker_kv_drain_aborts_before_collectives(monkeypatch, boundary, shutdown):
    from inspect import Parameter, signature

    from batchgen.worker import decode_engine as engine
    from batchgen.worker.bounded_collective import BoundedCollectiveShutdown
    from tests.worker.test_wave2_dma_quiesce import _engine_wait

    dma = DecodeRoundAsyncChannel()
    task = NS(done=lambda: False, wait=Mock(side_effect=AssertionError('blocking wait')))
    dma.record_kv_append(task, 'keepalive')
    engine_wait = _engine_wait(dma, Mock(side_effect=AssertionError('device sync')))
    deps = NS(phase_ctx=object(), async_dma=dma,
              kv_engine=NS(_wait_pending_kv_append_tasks=lambda ctx, async_dma, **kw: engine_wait(**kw)))
    wait = Mock(wraps=functools.partial(engine.wait_pending_kv_append_tasks, deps))
    deadline = Mock(side_effect=TimeoutError('KV deadline'))
    probe = Mock(return_value=shutdown)
    helper = getattr(engine, boundary)
    # The stalled drain must prevent every subsequent collaborator from running.
    inputs = {name: Mock(side_effect=AssertionError(f'unexpected {name}'))
              for name, param in signature(helper).parameters.items()
              if param.default is Parameter.empty}
    inputs.update(deadline_check=deadline, shutdown_probe=probe)
    if boundary == 'dispatch_page_boundary':
        inputs.update(require_decode_tokens_read=Mock(), timing=NS(), world_size=2,
                      wait_pending_kv_append_tasks=wait)
    else:
        inputs['watermark_triggered'] = True
        inputs['deps'].async_dma.require_retired_offloads = wait
    gather = Mock(side_effect=AssertionError('collective after aborted drain'))
    monkeypatch.setattr(engine.dist, 'all_gather_object', gather)
    monkeypatch.setattr(engine, 'bounded_all_gather_object', gather)

    with pytest.raises(BoundedCollectiveShutdown if shutdown else TimeoutError,
                       match='cohort shutdown during KV append drain' if shutdown else 'KV deadline'):
        helper(**inputs)

    wait.assert_called_once_with(sync_distributed_errors=True, defer_errors=True,
                                 deadline_check=deadline, cohort_shutdown_probe=probe)
    gather.assert_not_called()
    task.wait.assert_not_called()
    assert dma.pending_kv_append_tasks == (task,)
    assert dma.pending_kv_append_tensors == ('keepalive',)
    if shutdown:
        deadline.assert_not_called()


def _wave_finalize_scope():
    return next(node for node in ast.walk(WORKER) if isinstance(node, ast.Try)
                and any(isinstance(call, ast.Call)
                        and ast.unparse(call.func) == 'self._exit_decode_phase_context'
                        for statement in node.finalbody for call in ast.walk(statement)))


def test_worker_wave_finalizer_watchdog_and_shutdown_wiring():
    scope = _wave_finalize_scope()
    finalizer = next(node for node in ast.walk(scope) if isinstance(node, ast.Call)
                     and ast.unparse(node.func) == 'finalize_decode_wave_interval')
    kwargs = {kw.arg: ast.unparse(kw.value) for kw in finalizer.keywords}
    assert kwargs['torch_device'] == 'self.torch_device'
    assert kwargs['deadline_check'] == 'deadline_check'
    deadline = next(node for node in ast.walk(scope) if isinstance(node, ast.Assign)
                    and ast.unparse(node.targets[0]) == 'deadline_check')
    assert ast.unparse(deadline.value) == '_decode_engine.make_step_wait_deadline(deps, self._decode_state.cumulative_decode_iterations)'
    assert any(isinstance(node, ast.Delete) and ast.unparse(node) == 'del deps'
               and deadline.lineno < node.lineno < finalizer.lineno for node in ast.walk(scope))
    assert kwargs['shutdown_probe'] == 'self._rank_sync_engine._cohort_shutdown_requested'
    calls_before = [ast.unparse(node.value.func) for node in scope.body
                    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                    and node.lineno < finalizer.lineno]
    assert calls_before[-2:] == ['self.enable_decode_watchdog', 'self.feed_decode_watchdog']
    assert [ast.unparse(node) for node in scope.finalbody] == [
        'deps = None', 'self._exit_decode_phase_context()',
    ]
    exit_fn = next(node for node in ast.walk(WORKER)
                   if isinstance(node, ast.FunctionDef) and node.name == '_exit_decode_phase_context')
    exit_try = next(node for node in exit_fn.body if isinstance(node, ast.Try))
    assert any('disable_decode_watchdog' in ast.unparse(stmt) for stmt in exit_try.body)
    assert [ast.unparse(stmt) for stmt in exit_try.finalbody] == [
        'self._phase_runtime.exit_decode_phase()',
    ]
    handler = next(node for node in ast.walk(scope) if isinstance(node, ast.ExceptHandler)
                   and ast.unparse(node.type) == 'BoundedCollectiveShutdown')
    assert [ast.unparse(node) for node in handler.body] == [
        'self._rank_sync_engine.mark_cohort_shutdown_observed()', 'self._quiesce_decode_for_cohort_shutdown()', 'break',
    ]


@pytest.mark.parametrize('exit_mode', ['normal', 'prefill', 'shutdown', 'timeout', 'error', 'prior_shutdown'])
def test_worker_wave_finalization_keeps_watchdog_until_finally(monkeypatch, exit_mode):
    from batchgen.sequence import SequenceStatus
    from batchgen.worker import decode_engine as engine
    from batchgen.worker.decode_state import DecodeRuntimeState

    scope = _wave_finalize_scope()
    start = next(i for i, node in enumerate(scope.body) if isinstance(node, ast.If)
                 and ast.unparse(node.test) == 'self._rank_sync_engine.cohort_shutdown_observed')
    # Execute the production latch, finalizer, catch and finally inside a real loop.
    wrapper = ast.parse('def run(self, decode_uuids, deps):\n    while True:\n        pass').body[0]
    wrapper.body[0].body = [ast.Try(body=scope.body[start:], handlers=[], orelse=[],
                                  finalbody=scope.finalbody), ast.Break()]
    events = []
    state = NS(active=False, shutdown=False)

    def enable():
        state.active = True
        events.append('enable')

    def feed():
        assert state.active
        events.append('feed')

    def disable():
        state.active = False
        events.append('disable')

    def finish(*, deadline_check=None, shutdown_probe=None):
        assert state.active and events == ['enable', 'feed']
        assert deadline_check is deadline
        assert shutdown_probe == worker._rank_sync_engine._cohort_shutdown_requested
        events.append('finish')
        if exit_mode == 'error':
            raise RuntimeError('finish failure')
        state.shutdown = exit_mode == 'shutdown'

    def deadline(phase):
        assert state.active
        if exit_mode == 'timeout':
            raise TimeoutError('wave deadline')

    def barrier(**kwargs):
        assert state.active
        events.append('barrier')
        return True

    def quiesce():
        assert state.active
        events.append('quiesce')

    pool = Mock()
    pool.has_queueing.return_value = exit_mode == 'prefill'
    pool.get_sequence.return_value.status = SequenceStatus.IN_DECODE
    decode_ctx, deps = object(), object()
    decode_state = DecodeRuntimeState()
    decode_state.set_cumulative_iterations(7)
    rank_sync = NS(
        cohort_shutdown_observed=exit_mode == 'prior_shutdown',
        _cohort_shutdown_requested=lambda: state.shutdown,
        mark_cohort_shutdown_observed=Mock(),
    )
    kv = Mock()
    kv._check_host_kv_watermark_trigger.return_value = True
    worker = NS(rank=1, local_rank=1, world_size=2, torch_device='cpu', global_batch=pool,
                _admission_queue=object(), enable_host_kv_eviction=False,
                enable_decode_preemption=True, host_kv_watermark=0,
                _decode_state=decode_state, _rank_sync_engine=rank_sync,
                enable_decode_watchdog=enable, feed_decode_watchdog=feed, disable_decode_watchdog=disable,
                _finish_decode_wave_model_interval=finish, _poll_admissions=Mock(return_value=False),
                _kv_capacity_engine=kv, _decode_phase_context=lambda: decode_ctx,
                _sync_sequence_metadata=Mock(), _quiesce_decode_for_cohort_shutdown=Mock(side_effect=quiesce),
                _phase_runtime=NS(exit_decode_phase=lambda: events.append('exit')))
    worker._exit_decode_phase_context = worker_method('_exit_decode_phase_context').__get__(worker)
    worker._check_host_kv_watermark_trigger = worker_method('_check_host_kv_watermark_trigger').__get__(worker)
    make_deadline = Mock(return_value=deadline)
    namespace = dict(finalize_decode_wave_interval=engine.finalize_decode_wave_interval,
                     _decode_engine=NS(make_step_wait_deadline=make_deadline),
                     functools=functools, decode_ctx=decode_ctx, BATCHGEN_MULTI_BATCH_DIAG=False)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[])),
                 str(SOURCE), 'exec'), namespace)
    monkeypatch.setattr(engine, 'bounded_barrier', barrier)
    if exit_mode in ('timeout', 'error'):
        with pytest.raises(TimeoutError if exit_mode == 'timeout' else RuntimeError):
            namespace['run'](worker, ['live'], deps)
    else:
        namespace['run'](worker, ['live'], deps)
    assert events[-2:] == ['disable', 'exit']
    assert not state.active
    assert decode_state.decode_group_idx == (1 if exit_mode == 'prefill' else 0)
    if exit_mode == 'shutdown':
        rank_sync.mark_cohort_shutdown_observed.assert_called_once_with()
        worker._quiesce_decode_for_cohort_shutdown.assert_called_once_with()
        assert 'barrier' not in events
    else:
        worker._quiesce_decode_for_cohort_shutdown.assert_not_called()
    if exit_mode in ('normal', 'prefill'):
        make_deadline.assert_called_once_with(deps, 7)
        hooks = dict(deadline_check=deadline, shutdown_probe=rank_sync._cohort_shutdown_requested)
        worker._poll_admissions.assert_called_once_with(**hooks)
        if exit_mode == 'prefill':
            kv._put_sequences_on_hold.assert_called_once_with(
                decode_ctx, ['live'], _sync_sequence_metadata=worker._sync_sequence_metadata, **hooks,
            )
            passed = kv._check_host_kv_watermark_trigger.call_args.kwargs
            assert passed['device'] == worker.torch_device
            assert all(passed[key] is value for key, value in hooks.items())
            assert passed['ctx'] is decode_ctx
            assert '_get_host_kv_utilization' not in passed
            assert '_credit_reclaimable_prefix_pages' not in passed
    else:
        worker._poll_admissions.assert_not_called()
        kv._put_sequences_on_hold.assert_not_called()


@pytest.mark.parametrize('shutdown', [False, True])
def test_wave_watermark_collective_uses_finalizer_deadline(monkeypatch, shutdown):
    from batchgen.worker import decode_engine as engine
    from batchgen.worker.bounded_collective import BoundedCollectiveShutdown

    # This fixture loads the production KV watermark method with CPU transports.
    worker, state, clock = page_collective_case(monkeypatch, 'watermark length', shutdown)
    wm_fn = worker_method('_check_host_kv_watermark_trigger')
    worker.global_batch.has_queueing = lambda: True
    state.gathers = 7  # The fixture labels the next gather as the watermark length exchange.
    finish, poll, hold, disable = Mock(), Mock(return_value=False), Mock(), Mock()
    deadline = engine.make_step_wait_deadline(worker.deps, worker.deps.decode_state.cumulative_decode_iterations)
    with pytest.raises(BoundedCollectiveShutdown if shutdown else TimeoutError,
                       match='watermark gather' if shutdown else 'decode step 7'):
        engine.finalize_decode_wave_interval(
            rank=worker.rank, decode_uuids=['row-0'], decode_group_idx=0,
            global_batch=worker.global_batch, admission_queue=object(),
            enable_host_kv_eviction=False, multi_batch_diag=False,
            finish_decode_interval=finish, poll_admissions=poll,
            check_host_kv_watermark_trigger=lambda **kw: wm_fn(worker, **kw),
            kv_engine=NS(_put_sequences_on_hold=hold), decode_ctx=worker.deps.phase_ctx, sync_sequence_metadata=Mock(),
            torch_device=worker.torch_device,
            deadline_check=deadline,
            shutdown_probe=worker._cohort_shutdown_requested, disable_decode_watchdog=disable,
        )
    assert state.stalled and state.gathers == 8 and state.barriers == 1
    state.works[-1].wait.assert_not_called()
    finish.assert_called_once_with(
        deadline_check=deadline,
        shutdown_probe=worker._cohort_shutdown_requested,
    )
    assert poll.call_count == 1
    hold.assert_not_called()
    disable.assert_called_once_with()
