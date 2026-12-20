"""Exact decode admission and lifecycle simulations; no device execution."""
from __future__ import annotations

import ast
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from batchgen.contracts.decode_step import DecodeAdmissionConfig
from batchgen.sequence import SequenceBatch, SequenceEntry, SequenceStatus
from batchgen.worker.admission.context import (
    DecodePhaseContext,
    RankFacts,
    SchedulingState,
)
from batchgen.worker.boundary import (
    BoundaryDecisionRequest,
    BoundaryHandler,
    BoundarySeqMeta,
)
from batchgen.worker.decode import DecodeCapacitySnapshot, DecodeScheduler
from batchgen.worker.engine.composition_root import (
    create_decode_admission_config,
    validate_decode_options,
)
from batchgen.worker.kv_capacity_engine import KVCapacityEngine

ROOT = Path(__file__).resolve().parents[2]


def leaf(name, **bindings):
    """Load production admission bodies with only native dependencies replaced."""
    path = ROOT / 'batchgen' / 'worker' / 'admission' / (name + '.py')
    tree = ast.parse(path.read_text())
    tree.body = [n for n in tree.body if not (
        isinstance(n, ast.ImportFrom) and n.module in {
            'batchgen.kv_cache.dual_kv_cache_coordinator',
            'batchgen.worker.kv_capacity_engine',
            'batchgen.worker.admission.boundary_planner',
        }
    )]
    namespace = dict(__name__=__name__, KVCapacityEngine=Mock, **bindings)
    exec(compile(tree, str(path), 'exec'), namespace)
    return SimpleNamespace(**namespace)


def sequence(i=0, *, page_size=64, ctx=64, budget=4096, mapped=1):
    entry = type('PageSequence', (SequenceEntry,), {'PAGE_SIZE': page_size})
    seq = entry(f'row-{i}', i + 100, ctx, budget - ctx)
    seq.current_context_length = ctx
    seq.assigned_rank = 0
    seq.host_pages_allocated = (budget + page_size - 1) // page_size
    seq.host_owned_pages = seq.host_pages_allocated
    seq.host_token_capacity = seq.host_pages_allocated * page_size
    seq.gpu_pages_allocated = mapped
    seq.validate_metadata = lambda *a, **kw: None
    return seq


def context(seqs, **facts):
    pool = SequenceBatch()
    for seq in seqs:
        pool.add_sequence(seq)
    return DecodePhaseContext(
        facts=RankFacts(rank=0, world_size=1, local_rank=0, local_world_size=1,
            rank_ctx=SimpleNamespace(owns_sequence=lambda s: True, owns_host_kv=lambda s: True),
            attn_tp_size=1, device='cpu', page_size=seqs[0].PAGE_SIZE if seqs else 64,
            enable_prefix_cache=False, enable_host_kv_eviction=False,
            host_kv_chunk_size=64, **facts),
        sched=SchedulingState(pool, SimpleNamespace(
            uuid_to_local={s.uuid: i for i, s in enumerate(seqs)},
            local_to_uuid={i: s.uuid for i, s in enumerate(seqs)}),
            SimpleNamespace(has_sequence=lambda u: False, trajectory_book=None)),
        gpu_kv=None, host_view=None, core_engine=None,
        gpu_resident=Mock(), prefix_coordinator=None, prefix_runtime=None, chunk_sizer=None,
    )


@pytest.mark.parametrize('page_size', [16, 32, 64, 128])
@pytest.mark.parametrize('k', [0, 1, 3, 15])
@pytest.mark.parametrize('reserve', [0, 1])
def test_exact_initial_resume_and_extension_matrix(page_size, k, reserve):
    width = k + 1
    for ctx in (0, page_size - 1, page_size, page_size + 1, 3 * page_size):
        for budget in (ctx, ctx + 1, ctx + width, ctx + 5 * page_size):
            seq = sequence(page_size=page_size, ctx=ctx, budget=budget, mapped=(ctx + page_size - 1) // page_size)
            opts = dict(max_step_tokens=width, crossing_reserve_pages=reserve)
            end = min(ctx + width, budget)
            target = (end + page_size - 1) // page_size
            cap = (budget + page_size - 1) // page_size
            assert seq.get_gpu_pages_for_initial_load(**opts) == min(target + reserve, cap)
            seq.had_initial_gpu_reservation = True
            assert seq.get_gpu_pages_for_initial_load(**opts) == min(target + reserve, cap)
            horizon = (min(ctx + (reserve + 1) * width, budget) + page_size - 1) // page_size
            assert seq.get_additional_gpu_pages_needed(**opts) == max(0, horizon - seq.gpu_pages_allocated)
    assert sequence(page_size=64).get_additional_gpu_pages_needed() == 1


def request(states, *, free=0, candidates=None, draft=0):
    return BoundaryDecisionRequest(
        decode_uuids=tuple(states), global_seq_state=states,
        global_candidate_info=candidates or {}, per_rank_free=(free,),
        chunk_size=64, per_node_host_stats=None,
        seq_meta={u: BoundarySeqMeta(i, 0, 768, 4096, 64) for i, u in enumerate(states)},
        world_size=1, num_gpus_per_node=1, enable_host_kv_eviction=False,
        draft_kv_pages_per_seq=draft,
    )


def state(*, mapped=12, exclusive=2, need=1, completed=False):
    return dict(assigned_rank=0, decoded_length=1, completed=completed,
                current_context_length=mapped * 64, kv_token_budget=(mapped + need) * 64,
                gpu_pages_allocated=mapped, exclusive_gpu_pages=exclusive,
                additional_pages_needed=need, needs_host_growth=False)


def test_shared_prefix_eviction_credits_only_exclusive_pages_and_removes_debt():
    states = {str(i): state() for i in range(4)}
    plan = BoundaryHandler.compute_decisions(request(states))
    # One victim closes only 2 physical pages + its own 1-page debt.
    # Four pages of total debt therefore require two victims.
    assert plan.onhold_uuids == ['0', '1']
    assert plan.decode_uuids_final == ['2', '3']
    plan = BoundaryHandler.compute_decisions(request(states, free=1))
    assert plan.onhold_uuids == ['0']  # 1 free + 2 exclusive cover three survivors
    assert states['0']['additional_pages_needed'] == 1  # immutable snapshot


@pytest.mark.parametrize('batch', [1, 8, 32, 128])
@pytest.mark.parametrize('page_size', [16, 32, 64, 128])
@pytest.mark.parametrize('k', [0, 1, 3, 15])
@pytest.mark.parametrize('reserve', [0, 1])
def test_full_pool_crossing_hold_resume_simulation(batch, page_size, k, reserve):
    config = DecodeAdmissionConfig(page_size, k + 1, reserve)
    length = 16 * page_size
    # Enough physical pages to resume one row even at its final context.
    capacity = max(batch * 16, 18)
    mapped = {str(i): 16 for i in range(batch)}
    contexts = {str(i): length for i in range(batch)}
    expected = {u: [] for u in mapped}
    host = {u: [] for u in mapped}
    device = {u: [] for u in mapped}
    active = list(mapped)
    held = []
    budget = length + 2 * page_size
    for tick in range(10000):
        free = capacity - sum(mapped.values())
        states = {u: state(mapped=mapped[u], exclusive=mapped[u], need=config.additional_pages(contexts[u], mapped[u], budget)) for u in active}
        plan = BoundaryHandler.compute_decisions(request(states, free=free))
        for u in plan.onhold_uuids:
            mapped[u] = 0
            device.pop(u)
            held.append(u)
        active = plan.decode_uuids_final
        for u in active:
            mapped[u] += states[u]['additional_pages_needed']
            assert contexts[u] + min(k + 1, budget - contexts[u]) <= mapped[u] * page_size
        assert sum(mapped.values()) <= capacity
        for u in list(active):
            for pos in range(contexts[u], min(contexts[u] + k + 1, budget)):
                token = (pos * 17 + int(u)) % 1009
                device[u].append(token)
                host[u].append(token)
                expected[u].append(token)
            contexts[u] = min(contexts[u] + k + 1, budget)
            if contexts[u] == budget:
                assert device[u] == expected[u] == host[u]
                active.remove(u)
                mapped[u] = 0
        for u in list(held):
            pages = config.initial_pages(contexts[u], budget)
            if pages <= capacity - sum(mapped.values()):
                mapped[u] = pages
                device[u] = list(host[u])
                active.append(u)
                held.remove(u)
        if not active and not held:
            break
    else:
        pytest.fail('eviction/resume livelock')
    for u in contexts:
        assert host[u] == [(pos * 17 + int(u)) % 1009 for pos in range(length, budget)]


@pytest.mark.parametrize('ctx_len,req_pages,expected', [(65, 4, 1), (64, 1, 0), (0, 0, 0), (127, 2, 1)])
def test_decode_entry_prefix_credit_clamps_partial_tail(ctx_len, req_pages, expected):
    seqs = [sequence(i, ctx=ctx_len) for i in range(2)]
    for seq in seqs:
        seq.get_gpu_pages_for_initial_load = lambda **kw: req_pages
    ctx = context(seqs)
    engine = Mock()
    engine._shared_page_identity_sources.return_value = [('main', None, SimpleNamespace(build_page_table=lambda ids: [[1, 2, 3]] * len(ids)))]
    module = leaf('decode_entry')
    runs = module._local_decode_shared_prefix_runs(ctx, [s.uuid for s in seqs], kv_engine=engine)
    assert all(sum(pages for _, pages in runs.get(s.uuid, ())) == expected for s in seqs)


@pytest.mark.parametrize("peer_growth", [False, True])
def test_boundary_planner_uses_cpu_snapshot_and_global_allocator_ids(peer_growth):
    seq = sequence(7)
    ctx = context([seq], max_step_tokens=4, crossing_reserve_pages=1)
    ctx = replace(ctx, facts=replace(ctx.facts, world_size=2))
    manager = Mock(is_initialized=True, config=SimpleNamespace(num_pages=64))
    manager.free_page_count_fast.return_value = 20
    manager.count_exclusive_gpu_pages.return_value = 1
    manager.get_stats.side_effect = AssertionError('get_stats in boundary')
    engine = Mock()
    engine._get_effective_chunk_size.return_value = 64
    engine._gather_host_kv_stats_by_node.return_value = None
    module = leaf('boundary_planner')
    fn = module.BoundaryPlanner.plan
    fn.__globals__['_compute_decisions'] = lambda *a: SimpleNamespace(scheduler_error=None, completed_uuids=[], onhold_uuids=[])
    gathered = []
    def gather(out, value):
        if isinstance(value, dict):
            peer = dict(value['seq_state'][seq.uuid], assigned_rank=1, needs_host_growth=peer_growth)
            out[:] = [value, dict(value, seq_state={"remote": peer})]
        else:
            out[:] = [value, []]
        gathered.append(value)
    fn.__globals__['dist'] = SimpleNamespace(all_gather_object=gather, broadcast_object_list=lambda *a, **kw: None)
    module.BoundaryPlanner().plan(ctx, lambda s: False, 128, [seq.uuid, "remote"], manager, SimpleNamespace(), 0, kv_engine=engine)
    engine._gather_host_kv_stats_by_node.assert_called_once_with(ctx, None, need_reclaimable=peer_growth)
    assert not gathered[0]['seq_state'][seq.uuid]['needs_host_growth']
    assert gathered[0]['seq_state'][seq.uuid]['kv_token_budget'] == seq.kv_token_budget
    assert gathered[0]['seq_state'][seq.uuid]['exclusive_gpu_pages'] == 1
    assert gathered[0]['seq_state'][seq.uuid]['additional_pages_needed'] == 1
    manager.free_page_count_fast.assert_called_once_with()
    manager.count_exclusive_gpu_pages.assert_called_once_with(seq.global_idx)
    manager.get_stats.assert_not_called()


def test_draft_page_charge_limits_initial_and_boundary_admission():
    seqs = [sequence(i, ctx=1, mapped=0) for i in range(4)]
    ctx = context(seqs, draft_kv_pages_per_seq=2)
    module = leaf('decode_entry')
    cap = DecodeCapacitySnapshot(8, (8,), (8,), (8,))
    req = module._make_decode_batch_request(ctx, [s.uuid for s in seqs], cap, 128)
    assert len(DecodeScheduler.select_decode_batch(req)) == 2
    candidates = {s.uuid: dict(pages_needed=1, assigned_rank=0, decoded_length=0,
                               current_context_length=1, kv_token_budget=s.kv_token_budget)
                  for s in seqs}
    assert len(BoundaryHandler.compute_decisions(request({}, free=8, candidates=candidates, draft=2)).new_load_uuids) == 2


@pytest.mark.parametrize('name', ['eagle3', 'dflash', 'mtp', 'dfly'])
def test_server_args_valid_speculative_options(name):
    from tests.test_server_args import server_args_module
    parsed = server_args_module._build_parser().parse_args([
        '--model', 'm', '--host-kv-cache-size', '1', '--speculative-algorithm', name,
        '--speculative-draft-model', 'draft', '--speculative-num-tokens', '3',
        '--decode-page-crossing-reserve', '1',
    ])
    assert parsed.speculative_algorithm == name
    config = create_decode_admission_config(page_size=128, speculative_algorithm=name,
        speculative_draft_model=parsed.speculative_draft_model, speculative_num_tokens=parsed.speculative_num_tokens,
        decode_page_crossing_reserve=parsed.decode_page_crossing_reserve)
    assert (config.max_step_tokens, config.crossing_reserve_pages) == (4, 1)


@pytest.mark.parametrize('options', [dict(speculative_algorithm='unknown'), dict(decode_page_crossing_reserve=2),
    dict(speculative_num_tokens=0), dict(speculative_num_tokens=-1), dict(decode_page_crossing_reserve=True)])
def test_server_args_invalid_decode_options(options):
    with pytest.raises(ValueError):
        validate_decode_options(**options)


def test_boundary_lifecycle_release_and_resume_order(monkeypatch):
    from batchgen.worker.engine.continuous_batching import BoundaryDecisions
    seqs = [sequence(i) for i in range(4)]
    for seq in seqs:
        seq.status = SequenceStatus.IN_DECODE
    ctx = context(seqs)
    events = []
    # Observe release-before-notify at the exact production phase boundaries.
    observer = SimpleNamespace(
        on_sequences_finished=lambda ids: events.append(('finished', tuple(ids))),
        on_sequences_evicted=lambda ids: events.append(('evicted', tuple(ids))),
        on_sequences_resumed=lambda ids: events.append(('resumed', tuple(ids))),
    )
    ctx = replace(ctx, lifecycle_observer=observer,
        gpu_resident={s.uuid for s in seqs})
    class Resident(set):
        def drop(self, uuid): self.discard(uuid)
        def mark_resident(self, uuid): self.add(uuid)
    ctx = replace(ctx, gpu_resident=Resident(ctx.gpu_resident))
    engine = Mock()
    engine._release_gpu_kv_pages.side_effect = lambda ctx, ids: events.append(('gpu_release', tuple(ids)))
    engine._release_host_kv_pages_for_batch.side_effect = lambda ctx, ids, **kw: events.append(('host_release', tuple(ids)))
    manager = Mock()
    manager.free_pages_for_sequences.side_effect = lambda ids: events.append(('gpu_free', tuple(ids)))
    ids = [s.uuid for s in seqs]
    decisions = BoundaryDecisions(
        completed_uuids=ids[:1], active_uuids=ids[1:], host_growth_uuids=[], host_growth_pages=[],
        growth_feasible=False, host_evicted_uuids=ids[1:2], onhold_uuids=ids[2:3],
        seqs_needing_extension=[], new_load_uuids=[], decode_uuids_final=ids[3:],
    )
    module = leaf('boundary_executor', DualKVCacheCoordinator=type('Dual', (), {}),
                  _trajectory_slot=lambda *a: 0)
    completion = module.CompletionIO(
        gather_completed_tokens=lambda ids: {},
        report_completion=lambda uuid, **kw: events.append(('report', uuid)),
    )
    result = module.BoundaryExecutor().apply(
        ctx, completion, decisions, ids, list(range(4)), manager, None, {}, 64,
        SimpleNamespace(), 0, 0, register_async_load=lambda *a: None,
        kv_capacity_engine=engine, lifecycle_observer=observer,
    )
    assert result[0] == ids[3:]
    lifecycle = [event for event in events if event[0] in ('finished', 'evicted', 'resumed')]
    assert lifecycle == [('finished', (100,)), ('evicted', (101,)), ('evicted', (102,))]
    assert events.index(('host_release', (ids[0],))) < events.index(('finished', (100,))) < events.index(('report', ids[0]))
    assert events.index(('gpu_free', (102,))) < events.index(('evicted', (102,)))
    assert seqs[2].gpu_pages_allocated == 0
    # Loading only notifies after the real integration changes status and pages.
    import sys
    monkeypatch.setitem(sys.modules, 'batchgen.kv_cache.dual_kv_cache_coordinator',
                        SimpleNamespace(DualKVCacheCoordinator=type('Dual', (), {})))
    monkeypatch.setitem(sys.modules, 'batchgen.kv_cache.dual_host_kv_coordinator',
                        SimpleNamespace(DualAsyncKVTask=type('DualTask', (), {})))
    loaded = KVCapacityEngine()
    resumed = loaded._finalize_async_load_minimal(
        ctx, None, ids[2:3], [2], [102], ids[3:], [3], manager, {}, lambda: None,
    )
    assert resumed[0] == [ids[2], ids[3]]
    assert events[-1] == ('resumed', (102,))
    assert seqs[2].status == SequenceStatus.IN_DECODE
    assert seqs[2].gpu_pages_allocated == 2


def test_exclusive_counter_reads_cpu_refcounts_and_rejects_unknown_rows():
    import torch
    path = ROOT / 'batchgen/kv_cache/gpu_paged_kv_manager.py'
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'GPUPagedKVCacheManager')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'count_exclusive_gpu_pages')
    namespace = {}
    exec(compile(ast.Module([method], []), str(path), 'exec'), namespace)
    pages = {i: SimpleNamespace(pages=torch.tensor(list(range(10)) + [10 + 2*i, 11 + 2*i])) for i in range(4)}
    manager = SimpleNamespace(_sequences=pages, _gpu_page_refcounts=Counter({**{i: 4 for i in range(10)}, **{i: 1 for i in range(10, 18)}}))
    count = namespace['count_exclusive_gpu_pages']
    assert [count(manager, i) for i in range(4)] == [2] * 4
    with pytest.raises(KeyError):
        count(manager, 100)


def test_exact_draft_charge_requires_matching_provider_capability():
    from batchgen.contracts.spec_algorithm import SpecCapability
    provider = SimpleNamespace(name='eagle3', capability=SpecCapability(max_draft_k=15, has_draft_kv=True, draft_kv_layers=1))
    opts = dict(page_size=64, speculative_algorithm='eagle3', speculative_num_tokens=3, algorithm=provider)
    with pytest.raises(ValueError, match='exact positive page charge'):
        create_decode_admission_config(**opts)
    assert create_decode_admission_config(**opts, draft_kv_pages_per_seq=2).draft_kv_pages_per_seq == 2


@pytest.mark.parametrize('name', ['eagle3', 'dflash', 'mtp', 'dfly'])
def test_invalid_serving_configuration_fails_before_gpu_initialization(name):
    from batchgen.worker.engine.composition_root import (
        resolve_serving_spec_settings,
    )
    with pytest.raises(ValueError):
        resolve_serving_spec_settings(model_name='gpt-oss-120b', algorithm=name,
                                      draft_path=None, num_tokens=3)


def test_onhold_keeps_host_growth_needed_for_exact_resume():
    seq = sequence(ctx=127, budget=512, mapped=2)
    seq.host_pages_allocated = seq.host_owned_pages = 2
    seq.host_token_capacity = 128
    assert seq.needs_host_kv_growth(64, crossing_reserve_pages=1)
    states = {'row': dict(state(mapped=2, exclusive=2, need=1),
        needs_host_growth=True, host_growth_pages=1, host_owned_pages=2,
        host_pages_allocated=2, host_token_capacity=128, kda_record_pages=0,
        current_context_length=127)}
    req = replace(request(states), per_node_host_stats=(dict(
        node_id=0, num_total_pages=8, num_free_pages=1),))
    plan = BoundaryHandler.compute_decisions(req)
    assert plan.onhold_uuids == ['row']
    assert plan.host_growth_uuids == ['row']
    assert plan.host_growth_pages == [1]
    assert plan.growth_feasible
    seq.grow_host_kv(1)
    assert seq.get_gpu_pages_for_initial_load(crossing_reserve_pages=1) <= seq.host_pages_allocated


@pytest.mark.parametrize('reserve', [0, 1])
def test_extension_includes_unretired_upper_bound(reserve):
    seq = sequence(ctx=60, mapped=1)
    assert seq.get_additional_gpu_pages_needed(
        max_step_tokens=4, ctx_upper=64, crossing_reserve_pages=reserve,
    ) == 1


@pytest.mark.parametrize('options', [dict(speculative_algorithm='invalid'),
    dict(decode_page_crossing_reserve=2), dict(speculative_algorithm='mtp', speculative_num_tokens=0)])
def test_server_args_validation_rejects_invalid_configuration(tmp_path, monkeypatch, options):
    from tests.test_server_args import _args, server_args_module
    monkeypatch.setattr(server_args_module, '_ensure_local_port_free', lambda *a: None)
    args = _args(tmp_path, model='tencent/Hy4', nnodes=1, world_size=8,
                 distributed_weight_config=None, **options)
    with pytest.raises(ValueError):
        server_args_module.validate_server_args(args)


@pytest.mark.parametrize('name', ['eagle3', 'dflash', 'mtp', 'dfly'])
def test_server_args_validation_accepts_declared_names(tmp_path, monkeypatch, name):
    from tests.integration.test_live_serving_worker_spec_wiring import (
        checkpoint,
    )
    from tests.test_server_args import _args, server_args_module
    monkeypatch.setattr(server_args_module, '_ensure_local_port_free', lambda *a: None)
    path = checkpoint(tmp_path, name) if name in ('eagle3', 'dflash') else None
    args = _args(tmp_path, model='GLM-5.3' if name == 'mtp' else 'tencent/Hy4', nnodes=1, world_size=8,
                 distributed_weight_config=None, speculative_algorithm=name,
                 speculative_draft_model=path,
                 speculative_num_tokens=3, decode_page_crossing_reserve=1)
    server_args_module.validate_server_args(args)


@pytest.mark.parametrize("page_size", [16, 32, 64, 128])
@pytest.mark.parametrize("width", [1, 2, 4, 16])
@pytest.mark.parametrize("reserve", [0, 1])
def test_launch_bounds_with_unretired_advance_and_exact_boundary_extension(page_size, width, reserve):
    from batchgen.contracts.decode_step import StepActionFlags
    from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel
    from batchgen.worker.step_control_transport import (
        LocalSingleRankStepControlTransport,
    )
    from batchgen.worker.step_scheduler import StepScheduler

    # Enumerate every offset at a crossing and a token-budget tail. Vanilla
    # forecasts the known unit advance before retirement; overlapped spec
    # keeps counters unchanged until readback. Both votes must include the
    # still-unretired maximum advance.
    for context_length in range(page_size - width, page_size + width + 1):
        for remaining in (1, width, 3 * width):
            budget = context_length + remaining
            config = DecodeAdmissionConfig(page_size, width, reserve)
            mapped = config.initial_pages(context_length, budget)
            seq = sequence(page_size=page_size, ctx=context_length, budget=budget, mapped=mapped)
            scheduler = StepScheduler(
                transport=LocalSingleRankStepControlTransport(), async_dma=DecodeRoundAsyncChannel(),
                page_size=page_size, max_step_tokens=width, crossing_reserve_pages=reserve)
            scheduler.bind([seq], model_context_length=budget)
            first = scheduler.plan(1)
            assert first.new_pages_primary == (0,)
            scheduler.launched(first, SimpleNamespace(query=lambda: True))
            advance = min(width, remaining)
            if width == 1:
                seq.advance_tokens(advance)
            next_plan = scheduler.plan(2)
            assert next_plan.plan.ctx_upper == (context_length + width,)
            flags = scheduler.flags(sequences=[seq])
            if not flags & (StepActionFlags.ANY_GPU_SHORTFALL | StepActionFlags.ANY_COMPACT_OR_LOAD_READY):
                assert next_plan.new_pages_primary == (0,)
            # A boundary retires the advance before computing extensions. The
            # allocation remains sufficient for every accepted length, including
            # the maximum, without a fixed extra page buffer.
            if width > 1:
                seq.advance_tokens(advance)
            scheduler.harvested(1, [advance], [advance == remaining])
            seq.gpu_pages_allocated += config.additional_pages(seq.current_context_length, mapped, budget)
            scheduler.bind([seq], model_context_length=budget)
            assert scheduler.plan(2).new_pages_primary == (0,)
            assert min(seq.current_context_length + width, budget) <= seq.gpu_pages_allocated * page_size
