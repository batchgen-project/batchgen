"""Direct stateful tests for KVCapacityEngine backed by KVCapacityState."""

import ast
import inspect
import sys
import textwrap
from dataclasses import replace
from pathlib import Path
from types import MethodType, ModuleType, SimpleNamespace

import pytest
import torch

from batchgen.config.max_model_len import MaxModelLenCapacityError
from batchgen.sequence import SequenceEntry, SequenceStatus
from batchgen.worker import kv_capacity_engine
from batchgen.worker.admission.context import (
    DecodePhaseContext,
    RankFacts,
    SchedulingState,
)
from batchgen.worker.admission.plan import StatusEdge
from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel
from batchgen.worker.kv_capacity_engine import KVCapacityEngine
from batchgen.worker.kv_capacity_state import KVCapacityState
from batchgen.worker.kv_manager import (
    KVCacheManager,
    KVStats,
    PageTableCapacityRequest,
)
from batchgen.worker.kv_migration_types import MigrationOp

ENGINE_SOURCE_PATH = Path(kv_capacity_engine.__file__)
D6_3_METHODS = {
    "_make_watermark_trigger_request", "_credit_reclaimable_prefix_pages",
    "_host_capacity_due_local", "_host_capacity_due_all_ranks",
    "_check_host_kv_watermark_trigger", "_make_migration_plan_request",
    "_plan_kv_migration", "_execute_kv_migrations_parallel",
    "_group_migrations_for_parallel_execution",
    "_execute_single_kv_migration", "_rebalance_host_kv",
}
D6_4_METHODS = {
    "_flush_deferred_kv_to_host", "_ensure_host_kv_append_capacity",
    "_aux_layers_with_slots", "_append_decode_kv_to_host_aux_async",
    "_load_host_kv_to_gpu", "_integrate_pending_async_load",
    "_allocate_gpu_kv_for_decode",
}
D6_5_METHODS = {
    "bind_runtime", "exchange_node_memfd_identity", "_collective_prefill_host_capacity_ok",
    "_retry_prefill_host_capacity_after_reclaim",
    "_destroy_gpu_paged_kv_cache", "_prefill_host_reservation_plan",
    "_put_sequences_on_hold", "_try_load_new_sequences",
}

METHODS = {
    "_calculate_gpu_kv_cache_size", "_kv_fixed_address_pool_available",
    "_initialize_gpu_kv_manager_fixed_size", "_bind_gpu_paged_kv_manager",
    "_deployment_context_bound_tokens", "_make_page_table_capacity_request",
    "_with_cuda_graph_page_table_capacity", "_init_gpu_kv_with_actual_size",
    "_finalize_gpu_kv_pool_after_capture", "_get_cuda_graph_gpu_manager",
    "_release_suspended_decode_kv_pool", "_remap_reused_kv_pool",
    "_assert_kv_pool_addresses_are_fixed", "_assert_kv_region_mapped",
    "_assert_kv_region_released",
    # KV stats, host views, the decode cap and the deployment length.
    "_make_kv_utilization_request", "_get_host_kv_utilization",
    "_get_host_kv_total_pages", "_log_host_kv_health", "_max_decode_rank_bsz",
    "_verify_deployment_max_model_len",
} | D6_3_METHODS | D6_4_METHODS | D6_5_METHODS


def engine_method_names():
    return {
        name for name, value in vars(KVCapacityEngine).items()
        if inspect.isfunction(value) or isinstance(value, (staticmethod, classmethod, property))
    }


def _patch_dependencies(monkeypatch, dependencies):
    for name, value in dependencies.items():
        monkeypatch.setattr(kv_capacity_engine, name, value)


class _DualGPU:
    pass


@pytest.fixture(autouse=True)
def _coordinators(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "batchgen.kv_cache.dual_kv_cache_coordinator",
        SimpleNamespace(DualKVCacheCoordinator=_DualGPU),
    )
    monkeypatch.setitem(
        sys.modules, "batchgen.kv_cache.dual_host_kv_coordinator",
        SimpleNamespace(DualHostKVCoordinator=_DualHostKV),
    )


GIB = 1024 ** 3

DELETED_FERRY_SYMBOLS = (
    "GPU_KV_UNCHANGED",
    "GPUKVMemoryContext",
    "GPUKVDeviceContext",
    "GPUKVFixedSizeContext",
    "GPUKVBindContext",
    "DeploymentContext",
    "PageTableContext",
    "GPUKVInitContext",
    "GPUKVFinalizeContext",
    "GPUKVHandleContext",
    "GPUKVPoolContext",
    "GPUKVSizeOutcome",
    "GPUKVBindOutcome",
    "GPUKVInitOutcome",
    "GPUKVFinalizeOutcome",
    "HostKVStatsContext",
    "HostKVHealthContext",
    "DecodeRankBszContext",
    "DeploymentVerifyContext",
    "DeploymentVerifyOutcome",
    "HostKVWatermarkContext",
    "WatermarkTriggerOutcome",
    "MigrationPlanOutcome",
    "KVMigrationReceiveOutcome",
    "DeferredKVFlushContext",
    "DeferredKVFlushOutcome",
    "AuxLayerSlotsContext",
    "AuxLayerSlotsOutcome",
    "NodeMemfdIdentityContext",
    "GPUKVDestroyContext",
)


def runtime(monkeypatch, *, free=12, total=20, override=None, reduced=None, kv_state=None):
    events = []

    def memory(rank):
        events.append(("memory", rank))
        return free * GIB, total * GIB

    def reduce(tensor, op):
        events.append(("reduce", op))
        if reduced is not None:
            tensor.fill_(reduced)

    _patch_dependencies(monkeypatch, {
        "torch": SimpleNamespace(
            cuda=SimpleNamespace(
                synchronize=lambda device=None: events.append("sync"),
                empty_cache=lambda: events.append("empty"),
                mem_get_info=memory, is_available=lambda: True,
            ),
            tensor=torch.tensor, float32=torch.float32, float64=torch.float64,
        ),
        "dist": SimpleNamespace(
            broadcast=lambda tensor, src: events.append(("broadcast", src)),
            all_reduce=reduce, ReduceOp=SimpleNamespace(MIN="MIN"),
        ),
        "gc": SimpleNamespace(collect=lambda: events.append("gc")),
        "_GPU_KV_CACHE_SIZE_OVERRIDE": override,
    })
    state = kv_state if kv_state is not None else KVCapacityState()
    return KVCapacityEngine(state), state, events


def manager(*, initialized=True, mapped=True, fixed=True, pages=1024):
    return SimpleNamespace(
        is_initialized=initialized, pool_is_mapped=mapped,
        uses_fixed_address_pool=fixed,
        get_stats=lambda: SimpleNamespace(num_total_pages=pages),
    )


# --------------------------------------------------------------------------- #
#  Structural & ownership guards
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", sorted(METHODS))
def test_converted_methods_have_no_worker_or_rebinding(name):
    node = ast.parse(textwrap.dedent(inspect.getsource(getattr(KVCapacityEngine, name)))).body[0]
    assert node.args.args[0].arg == "self"
    assert not any(
        isinstance(n, ast.arg) and n.arg in {"worker", "_worker"}
        for n in ast.walk(node)
    )
    assert not any(
        isinstance(n, ast.Name) and n.id in {"worker", "_worker"}
        for stmt in node.body for n in ast.walk(stmt)
    )
    allowed_self_attrs = engine_method_names() | {
        "_kv_state", "_seq_table", "_async_dma", "_node_runtime",
    }
    for stmt in node.body:
        for n in ast.walk(stmt):
            if isinstance(n, ast.Name) and n.id == "self":
                assert isinstance(n.ctx, ast.Load), ast.unparse(stmt)
        for attr in ast.walk(stmt):
            if (
                isinstance(attr, ast.Attribute)
                and isinstance(attr.value, ast.Name)
                and attr.value.id == "self"
            ):
                assert attr.attr in allowed_self_attrs, (name, attr.attr)
    assert not any(isinstance(n, (ast.Yield, ast.YieldFrom))
                   for n in ast.walk(node))
    reduced = {
        id(arg) for call in ast.walk(node)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id in {"sum", "any", "all", "min", "max", "sorted",
                             "tuple", "list", "set", "dict", "frozenset"}
        for arg in call.args
    } | {
        id(loop.iter) for loop in ast.walk(node)
        if isinstance(loop, (ast.For, ast.AsyncFor))
    }
    assert not [ast.unparse(n) for n in ast.walk(node)
                if isinstance(n, ast.GeneratorExp) and id(n) not in reduced]
    for arg in node.args.kwonlyargs:
        if arg.annotation is None:
            continue
        annotation = ast.unparse(arg.annotation)
        assert ("Callable" in annotation) is (arg.arg.startswith("_") or arg.arg in {"deadline_check", "shutdown_probe"}), (
            name, arg.arg, annotation,
        )


def test_the_guard_covers_every_method_this_stage_converted():
    assert D6_3_METHODS <= METHODS
    assert D6_3_METHODS <= engine_method_names()
    assert D6_4_METHODS <= METHODS
    assert D6_4_METHODS <= engine_method_names()
    assert D6_5_METHODS <= METHODS
    assert D6_5_METHODS <= engine_method_names()
    assert "_wait_pending_kv_append_tasks" not in METHODS
    assert "_wait_pending_kv_append_tasks" in engine_method_names()
    assert "rebuild_page_table_for_batch" in engine_method_names()


def test_zero_ferry_dataclasses_remain_and_contract_is_process_owned():
    source = ENGINE_SOURCE_PATH.read_text()
    tree = ast.parse(source, filename=str(ENGINE_SOURCE_PATH))
    defined_classes = {
        node.name for node in tree.body if isinstance(node, ast.ClassDef)
    }
    defined_names = set(defined_classes)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    defined_names.add(target.id)
    remaining = sorted(set(DELETED_FERRY_SYMBOLS) & defined_names)
    assert remaining == [], f"Ferry symbols still present: {remaining}"
    assert "_DualKVLoadPointers" in defined_classes

    contract_node = next(
        node.value for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "MODULE_CONTRACT" for t in node.targets)
    )
    contract = ast.literal_eval(contract_node)
    assert contract["state_lifetime"] == "process"
    assert "batchgen.worker.kv_capacity_state" in contract["allowed_collaborators"]
    assert "KVCapacityEngine._kv_state" in contract["owned_mutable_state"]


def test_engine_file_never_names_self_or_worker():
    tree = ast.parse(ENGINE_SOURCE_PATH.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.arg):
            assert node.arg not in {"worker", "_worker"}, ast.dump(node)
        if isinstance(node, ast.Name):
            assert node.id not in {"worker", "_worker"}, node.lineno
        if isinstance(node, ast.Assign):
            for target in node.targets:
                assert not (
                    isinstance(target, ast.Name) and target.id == "self"
                ), f"self rebinding at line {node.lineno}"


def test_unbound_engine_raises_on_state_owning_ops_and_allows_pure_ops(monkeypatch):
    monkeypatch.setattr(kv_capacity_engine, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True),
    ))
    unbound = KVCapacityEngine()
    assert unbound.kv_state is None
    with pytest.raises(RuntimeError, match="KVCapacityState"):
        unbound._require_kv_state()
    with pytest.raises(RuntimeError, match="KVCapacityState"):
        unbound._bind_gpu_paged_kv_manager(manager(), core_engine=SimpleNamespace())
    with pytest.raises(RuntimeError, match="KVCapacityState"):
        unbound._get_host_kv_total_pages()
    with pytest.raises(RuntimeError, match="KVCapacityState"):
        unbound._aux_layers_with_slots()
    with pytest.raises(RuntimeError, match="KVCapacityState"):
        unbound._flush_deferred_kv_to_host(
            DecodeRoundAsyncChannel(),
            _ensure_host_kv_append_capacity=lambda a, b: None,
        )
    # Pure helpers still run without kv_state (compatibility with admission/*).
    assert unbound._deployment_context_bound_tokens(model_context_length=4096) == 4096
    assert unbound._kv_fixed_address_pool_available(local_rank=0) is True


# --------------------------------------------------------------------------- #
#  GPU KV pool sizing, binding, handle, remap and region asserts
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("rank,override,expected", [(0, None, 7), (0, "4.5", 4.5), (1, "4.5", 4.5)])
def test_memory_calculation_and_override(monkeypatch, rank, override, expected):
    engine, _, events = runtime(monkeypatch, override=override)
    assert engine._calculate_gpu_kv_cache_size(
        rank=rank, local_rank=0, torch_device="cpu", gpu_memory_frac=0.75,
    ) == expected
    assert events == ([] if override else [("memory", 0), ("broadcast", 0)])


def test_nonzero_rank_only_broadcasts_and_nonpositive_budget_keeps_floor(monkeypatch):
    engine, _, events = runtime(monkeypatch, free=1)
    assert engine._calculate_gpu_kv_cache_size(
        rank=0, local_rank=0, torch_device="cpu", gpu_memory_frac=0.75,
    ) == 1
    events.clear()
    assert engine._calculate_gpu_kv_cache_size(
        rank=1, local_rank=0, torch_device="cpu", gpu_memory_frac=0.75,
    ) == 0
    assert events == [("broadcast", 0)]


@pytest.mark.parametrize("device,available,expected", [(0, True, True), ("cpu", True, False), (0, False, False)])
def test_fixed_address_availability(monkeypatch, device, available, expected):
    engine, _, _ = runtime(monkeypatch)
    kv_capacity_engine.torch.cuda.is_available = lambda: available
    assert engine._kv_fixed_address_pool_available(local_rank=device) is expected


@pytest.mark.parametrize("bound", [None, 0, 4096])
def test_deployment_bound(monkeypatch, bound):
    engine, _, _ = runtime(monkeypatch)
    assert engine._deployment_context_bound_tokens(model_context_length=bound) == (bound or 0)


@pytest.mark.parametrize("configured", [False, True])
def test_page_table_request_uses_deployment_and_only_reads_configured_ladder(monkeypatch, configured):
    engine, _, events = runtime(monkeypatch)
    config = SimpleNamespace(
        Basic_Config=SimpleNamespace(num_queries=32, decode_graph_buckets=[1, 160]),
        Module_Batching_Config=SimpleNamespace(global_batch_size=64, attn_decoding_micro_batch_size=8),
    ) if configured else None

    def bound():
        events.append("bound")
        return 4096

    request = engine._make_page_table_capacity_request(
        engine_config=config,
        model_config=SimpleNamespace(max_position_embeddings=8192),
        args=SimpleNamespace(cuda_graph_max_bucket_size=128),
        _deployment_context_bound_tokens=bound,
        decode_graph_top_bucket=192,
    )
    assert request.model_max_position_embeddings == 4096
    assert request.decode_graph_top_bucket == (192 if configured else None)
    assert request.engine_basic_decode_graph_max_bucket == (160 if configured else None)
    assert events == ["bound"]


def test_page_table_config_is_adjusted_from_the_resolved_request(monkeypatch):
    engine, _, _ = runtime(monkeypatch)
    request = PageTableCapacityRequest(
        engine_module_global_batch_size=1, engine_module_attn_decoding_micro_batch_size=1,
        engine_basic_num_queries=1, model_max_position_embeddings=4096,
        args_cuda_graph_max_bucket_size=128, decode_graph_top_bucket=160,
    )
    seen = []
    config = object()
    monkeypatch.setattr(kv_capacity_engine, "KVCacheManager", SimpleNamespace(
        apply_page_table_capacity=lambda req, cfg: seen.append((req, cfg)) or cfg
    ))
    assert engine._with_cuda_graph_page_table_capacity(request, config) is config
    assert seen == [(request, config)]


@pytest.mark.parametrize("dual", [False, True])
def test_bind_updates_kv_state_and_binds_core_slots(monkeypatch, dual):
    engine, state, _ = runtime(monkeypatch)
    pool = _DualGPU() if dual else manager()
    if dual:
        pool.primary, pool.auxiliary = object(), object()
    core = SimpleNamespace(gpu_paged_kv_manager=None, gpu_paged_kv_manager_aux=None)
    assert engine._bind_gpu_paged_kv_manager(pool, core_engine=core) is None
    assert state.gpu_paged_kv_cache_manager is pool
    assert state.gpu_kv_pool_created is True
    assert core.gpu_paged_kv_manager is (pool.primary if dual else pool)
    assert core.gpu_paged_kv_manager_aux is (pool.auxiliary if dual else None)


def test_bind_fatal_core_assignment_leaves_kv_state_untouched(monkeypatch):
    engine, state, _ = runtime(monkeypatch)
    old_pool, new_pool = object(), object()
    state.update_gpu_pool_state(manager=old_pool, pool_created=False)

    class Core:
        @property
        def gpu_paged_kv_manager(self):
            return old_pool

        @gpu_paged_kv_manager.setter
        def gpu_paged_kv_manager(self, value):
            raise RuntimeError("core bind failed")

    with pytest.raises(RuntimeError, match="core bind failed"):
        engine._bind_gpu_paged_kv_manager(new_pool, core_engine=Core())
    assert state.gpu_paged_kv_cache_manager is old_pool
    assert state.gpu_kv_pool_created is False


@pytest.mark.parametrize("kind", ["missing", "single", "dual"])
def test_graph_manager_handle_reads_kv_state_and_falls_back_to_core(monkeypatch, kind):
    engine, state, _ = runtime(monkeypatch)
    pool = None if kind == "missing" else _DualGPU() if kind == "dual" else manager()
    state.update_gpu_pool_state(manager=pool)
    fallback = object()
    core = SimpleNamespace(gpu_paged_kv_manager=fallback)
    assert engine._get_cuda_graph_gpu_manager(core_engine=core) is (
        fallback if pool is None else pool
    )


@pytest.mark.parametrize("dual,initial_size", [(False, None), (False, 2.0), (True, None), (True, 2.0)])
def test_fixed_size_creation_preserves_config_initialize_bind_order(monkeypatch, dual, initial_size):
    engine, state, events = runtime(monkeypatch)
    state.update_gpu_pool_state(cache_size_gb=initial_size)
    profile = SimpleNamespace(
        bytes_per_page=lambda: 1024, num_layers=2, page_size=64,
        num_k_heads=1, k_head_dim=4, num_v_heads=0, v_head_dim=0,
        kv_dtype="float16", logical_to_physical_layer=[0, -1, 1],
    )
    config_module = ModuleType("batchgen.kv_cache.host_kv_mananger_config")
    config_module.build_gpu_kv_config_fixed_size = lambda **kw: SimpleNamespace(num_pages=512, **kw)
    config_module.is_dsa_model = lambda name: dual
    config_module._resolve_profile = lambda name, *, kv_dtype: profile
    config_module._resolve_indexer_profile = lambda name: profile
    config_module._torch_dtype_from_string = lambda value: value
    gpu_module = ModuleType("batchgen.kv_cache.gpu_paged_kv_manager")
    gpu_module.GPUPagedKVConfig = SimpleNamespace
    monkeypatch.setitem(sys.modules, config_module.__name__, config_module)
    monkeypatch.setitem(sys.modules, gpu_module.__name__, gpu_module)

    class Pool:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
            events.append("construct")

        def initialize(self):
            events.append("initialize")

    class Dual:
        def __init__(self, primary, auxiliary):
            self.primary, self.auxiliary = primary, auxiliary
            events.append("coordinate")

    def capacity(config):
        events.append("capacity")
        return config

    gpu_module.GPUPagedKVCacheManager = Pool
    monkeypatch.setitem(
        sys.modules, "batchgen.kv_cache.dual_kv_cache_coordinator",
        SimpleNamespace(DualKVCacheCoordinator=Dual),
    )
    engine._calculate_gpu_kv_cache_size = lambda **kw: events.append("calculate") or 2.0
    engine._kv_fixed_address_pool_available = lambda **kw: events.append("fixed") or True
    pool = engine._initialize_gpu_kv_manager_fixed_size(
        rank=0, local_rank=0, huggingface_ckpt_name="model",
        torch_device="cpu", gpu_memory_frac=0.75,
        _with_cuda_graph_page_table_capacity=capacity,
        _bind_gpu_paged_kv_manager=lambda p: events.append("bind"),
    )
    prefix = ["calculate"] if initial_size is None else []
    assert events == prefix + (
        ["capacity", "capacity", "fixed", "construct", "initialize", "construct", "initialize", "coordinate", "bind"]
        if dual else ["capacity", "fixed", "construct", "initialize", "bind"]
    )
    assert state.gpu_kv_cache_size_gb == 2.0
    if dual:
        assert pool.primary.config.num_pages == 2 * GIB // 4096
        assert pool.auxiliary.config.logical_to_physical_layer == [0, -1, 1]


@pytest.mark.parametrize("cached", [None, 6.0])
def test_actual_size_uses_minimum_rank_or_cached_budget_and_mutates_state(monkeypatch, cached):
    engine, state, events = runtime(monkeypatch, reduced=6)
    state.update_gpu_pool_state(cached_pool_gb=cached, sizing_provisional=True)
    pool = manager()

    def allocate(*, gpu_kv_cache_size_gb, kv_dtype, **kwargs):
        assert kv_dtype == "fp8_ds_mla"
        events.append(("allocate", gpu_kv_cache_size_gb))
        return pool

    engine._initialize_gpu_kv_manager_fixed_size = allocate
    engine._remap_reused_kv_pool = lambda **kw: pytest.fail("unexpected remap")
    assert engine._init_gpu_kv_with_actual_size(
        rank=0, local_rank=0, torch_device="cpu", gpu_memory_frac=0.75, phase="decode",
        huggingface_ckpt_name="model", kv_dtype="fp8_ds_mla",
        _with_cuda_graph_page_table_capacity=lambda config: config,
        _bind_gpu_paged_kv_manager=lambda manager: None,
        _verify_deployment_max_model_len=lambda size: events.append(("verify", size)),
    ) is None
    assert state.gpu_kv_cache_size_gb == 6
    if cached is None:
        assert events == ["sync", "gc", "empty", ("memory", 0), ("verify", 7), ("reduce", "MIN"), ("allocate", 6)]
        assert state.gpu_kv_cached_pool_gb == 6
        assert state.gpu_kv_sizing_provisional is False
    else:
        assert events == ["sync", "gc", "empty", ("memory", 0), ("allocate", 6)]
        assert state.gpu_kv_cached_pool_gb == 6.0
        assert state.gpu_kv_sizing_provisional is True


@pytest.mark.parametrize("kind", ["ready", "remap", "wrong_phase", "shortfall", "verify_error"])
def test_actual_size_early_and_fatal_paths(monkeypatch, kind):
    engine, state, events = runtime(monkeypatch, free=1 if kind == "shortfall" else 12)
    if kind in {"ready", "remap"}:
        state.update_gpu_pool_state(manager=manager(initialized=kind == "ready"))
    if kind == "shortfall":
        state.update_gpu_pool_state(cached_pool_gb=6)

    def refuse(size):
        raise RuntimeError("verification refused")

    engine._remap_reused_kv_pool = lambda **kw: events.append("remap")
    engine._initialize_gpu_kv_manager_fixed_size = lambda **kw: pytest.fail("unexpected allocation")
    kwargs = dict(
        rank=0, local_rank=0, torch_device="cpu", gpu_memory_frac=0.75,
        phase="prefill" if kind == "wrong_phase" else "decode",
        huggingface_ckpt_name="model",
        _with_cuda_graph_page_table_capacity=lambda config: config,
        _bind_gpu_paged_kv_manager=lambda manager: None,
        _verify_deployment_max_model_len=refuse,
    )
    if kind in {"ready", "remap"}:
        assert engine._init_gpu_kv_with_actual_size(**kwargs) is None
        assert events == (["remap"] if kind == "remap" else [])
    else:
        with pytest.raises(RuntimeError):
            engine._init_gpu_kv_with_actual_size(**kwargs)
    assert state.gpu_kv_cached_pool_gb == (6 if kind == "shortfall" else None)


def test_finalize_updates_cache_keeps_live_pool_and_refuses_floor(monkeypatch):
    engine, state, events = runtime(monkeypatch, free=5)
    pool = manager()
    state.update_gpu_pool_state(
        manager=pool, cache_size_gb=4, sizing_provisional=True,
    )
    assert engine._finalize_gpu_kv_pool_after_capture(
        pool,
        rank=0, local_rank=0, torch_device="cpu", gpu_memory_frac=0.75,
        whole_model_bucketing=SimpleNamespace(bucket_sizes=[1, 128]),
    ) is None
    assert state.gpu_kv_cached_pool_gb == 7
    assert state.gpu_kv_sizing_provisional is False
    assert state.gpu_kv_cache_size_gb == 4
    assert events == ["sync", "empty", ("memory", 0), ("broadcast", 0)]
    events.clear()
    # Second call is a no-op once provisional flag is cleared.
    assert engine._finalize_gpu_kv_pool_after_capture(
        pool,
        rank=0, local_rank=0, torch_device="cpu", gpu_memory_frac=0.75,
        whole_model_bucketing=SimpleNamespace(bucket_sizes=[1, 128]),
    ) is None
    assert events == []
    # Floor refusal leaves sizing_provisional untouched.
    state.update_gpu_pool_state(sizing_provisional=True, cached_pool_gb=None)
    with pytest.raises(RuntimeError, match="below floor"):
        engine._finalize_gpu_kv_pool_after_capture(
            pool,
            rank=0, local_rank=0, torch_device="cpu", gpu_memory_frac=0.75,
            whole_model_bucketing=SimpleNamespace(bucket_sizes=[4096]),
        )
    assert state.gpu_kv_sizing_provisional is True
    assert state.gpu_kv_cached_pool_gb is None


def test_release_asserts_before_destroy_and_remap_initializes_once(monkeypatch):
    engine, state, events = runtime(monkeypatch)
    pool = manager(initialized=False, mapped=False)
    pool.device = "cuda:0"
    pool.initialize = lambda: events.append("initialize")
    state.update_gpu_pool_state(manager=pool, pool_created=True, cache_size_gb=4)
    engine._assert_kv_pool_addresses_are_fixed = lambda phase, rank: events.append(phase)
    engine._release_suspended_decode_kv_pool(
        rank=0,
        _destroy_gpu_paged_kv_cache=lambda: events.append("destroy"),
    )
    assert events == ["decode->prefill", "destroy"]
    events.clear()
    engine._remap_reused_kv_pool(rank=0)
    assert events == ["prefill->decode", "sync", "empty", "initialize"]
    events.clear()
    pool.pool_is_mapped = True
    engine._remap_reused_kv_pool(rank=0)
    assert events == ["prefill->decode"]
    state.update_gpu_pool_state(manager=None, pool_created=False)
    engine._assert_kv_pool_addresses_are_fixed = lambda *a, **kw: pytest.fail("unexpected assertion")
    assert engine._remap_reused_kv_pool(rank=0) is None
    state.update_gpu_pool_state(manager=None, pool_created=True)
    with pytest.raises(RuntimeError, match="already created"):
        engine._remap_reused_kv_pool(rank=0)


@pytest.mark.parametrize("name,kind,error", [
    ("_assert_kv_pool_addresses_are_fixed", "none", None),
    ("_assert_kv_pool_addresses_are_fixed", "ready", None),
    ("_assert_kv_pool_addresses_are_fixed", "moving", "not held at fixed addresses"),
    ("_assert_kv_region_mapped", "none", None),
    ("_assert_kv_region_mapped", "missing", "unmapped"),
    ("_assert_kv_region_mapped", "uninitialized", "unmapped"),
    ("_assert_kv_region_mapped", "released", "physical pages unmapped"),
    ("_assert_kv_region_mapped", "ready", None),
    ("_assert_kv_region_released", "none", None),
    ("_assert_kv_region_released", "released", None),
    ("_assert_kv_region_released", "ready", "mapped"),
])
def test_region_assertions(monkeypatch, name, kind, error):
    engine, state, _ = runtime(monkeypatch)
    pool = None if kind in {"none", "missing"} else manager(
        initialized=kind != "uninitialized", mapped=kind != "released", fixed=kind != "moving",
    )
    state.update_gpu_pool_state(manager=pool, pool_created=kind != "none")
    if error:
        with pytest.raises(RuntimeError, match=error):
            getattr(engine, name)("phase", rank=0)
    else:
        assert getattr(engine, name)("phase", rank=0) is None


# --------------------------------------------------------------------------- #
#  KV stats, host views, decode cap and deployment length
# --------------------------------------------------------------------------- #


class _DualHostKV:
    """Two host-KV regions behind one coordinator, as a DSA deployment has."""

    def __init__(self, primary, auxiliary):
        self.primary, self._auxiliary = primary, auxiliary
        self.purposes = []

    def require_auxiliary(self, purpose):
        self.purposes.append(purpose)
        return self._auxiliary


def view(*, free=4, used=6, total=10, audited="audit"):
    return SimpleNamespace(
        get_stats=lambda: SimpleNamespace(
            num_free_pages=free, num_used_pages=used, num_total_pages=total,
        ),
        get_audited_stats=lambda: audited,
    )


def pool(*, prefilled=0, onhold=0, in_decode=0):
    counts = {
        SequenceStatus.PREFILLED: prefilled,
        SequenceStatus.ON_HOLD: onhold,
        SequenceStatus.IN_DECODE: in_decode,
    }
    return SimpleNamespace(
        get_sequences_for_rank_with_status=(
            lambda rank, status: [(rank, status, n) for n in range(counts[status])]
        ),
    )


def phase_context(*, host_view=None, sequences=None, rank=0, world_size=1,
                  local_rank=0, local_world_size=1, node_id=0):
    return DecodePhaseContext(
        facts=RankFacts(
            rank=rank, world_size=world_size, local_rank=local_rank,
            local_world_size=local_world_size,
            rank_ctx=SimpleNamespace(node_id=node_id, num_nodes=1),
            attn_tp_size=1, device="cpu", page_size=64,
            enable_prefix_cache=False, enable_host_kv_eviction=False,
            host_kv_chunk_size=1,
        ),
        sched=SchedulingState(pool=sequences, seq_table=None, trajectories=None),
        gpu_kv=None, host_view=host_view, core_engine=None, gpu_resident=None,
        prefix_coordinator=None, prefix_runtime=None, chunk_sizer=None,
    )


def _real_kv_cache_manager(context):
    stats = context.host_view.get_stats()
    return KVCacheManager(backend=SimpleNamespace(
        get_host_stats=lambda: KVStats(
            num_free_pages=stats.num_free_pages,
            num_used_pages=stats.num_used_pages,
            num_total_pages=stats.num_total_pages,
        ),
        get_gpu_stats=lambda: None,
    ))


def d62(monkeypatch, **extra):
    events = []
    namespace = {
        "logging": SimpleNamespace(
            info=lambda line: events.append(("info", line)),
            debug=lambda line: events.append(("debug", line)),
        ),
        "format_host_kv_health": lambda name, audited: f"{name}={audited}",
    }
    namespace.update(extra)
    _patch_dependencies(monkeypatch, namespace)
    state = KVCapacityState()
    engine = KVCapacityEngine(state)
    engine._make_kv_cache_manager = _real_kv_cache_manager
    return engine, state, events


def test_utilization_request_is_the_phase_context_identity(monkeypatch):
    engine, _, _ = d62(monkeypatch)
    sequences = pool()
    ctx = phase_context(sequences=sequences, rank=3, world_size=8,
                        local_rank=1, local_world_size=4)
    request = engine._make_kv_utilization_request(ctx)
    assert (request.rank, request.world_size) == (3, 8)
    assert (request.local_rank, request.num_gpus_per_node) == (1, 4)
    assert request.global_batch is sequences


def test_host_utilization_counts_every_rank_on_the_node(monkeypatch):
    engine, _, _ = d62(monkeypatch)
    ctx = phase_context(
        host_view=view(free=4, used=6, total=10),
        sequences=pool(prefilled=2, onhold=1, in_decode=3),
        world_size=4, local_world_size=2, node_id=1, rank=2,
    )
    assert engine._get_host_kv_utilization(ctx) == {
        "rank": 2, "node_id": 1, "num_free_pages": 4, "num_total_pages": 10,
        "num_used_pages": 6, "free_percent": 40, "num_in_decode": 6,
        "num_onhold": 2, "num_prefilled": 4, "num_valid_sequences": 12,
    }
    follower = replace(ctx, facts=replace(ctx.facts, local_rank=1))
    assert engine._get_host_kv_utilization(follower)["rank"] == 2


def test_host_utilization_of_an_empty_pool_reports_full_free(monkeypatch):
    engine, _, _ = d62(monkeypatch)
    ctx = phase_context(host_view=view(free=0, used=0, total=0), sequences=pool())
    result = engine._get_host_kv_utilization(ctx)
    assert (result["free_percent"], result["num_valid_sequences"]) == (100, 0)


def test_host_utilization_routes_unconditionally_through_kv_cache_manager(monkeypatch):
    engine, _, _ = d62(monkeypatch)
    ctx = phase_context(
        host_view=view(free=4, used=6, total=10),
        sequences=pool(prefilled=2, onhold=1, in_decode=3),
    )
    built = []

    def mgr(context):
        built.append(context)
        stats = context.host_view.get_stats()
        return KVCacheManager(backend=SimpleNamespace(
            get_host_stats=lambda: KVStats(
                num_free_pages=stats.num_free_pages,
                num_used_pages=stats.num_used_pages,
                num_total_pages=stats.num_total_pages,
            ),
            get_gpu_stats=lambda: None,
        ))

    engine._make_kv_cache_manager = mgr
    result = engine._get_host_kv_utilization(ctx)
    assert result["num_free_pages"] == 4
    assert result["free_percent"] == 40
    assert built == [ctx]


def test_total_pages_reads_kv_state_host_view(monkeypatch):
    engine, state, _ = d62(monkeypatch)
    state.update_host_kv_views(worker_view=view(total=2048))
    assert engine._get_host_kv_total_pages() == 2048
    state.update_host_kv_views(worker_view=None)
    with pytest.raises(AttributeError):
        engine._get_host_kv_total_pages()


@pytest.mark.parametrize("dual", [False, True])
def test_health_line_per_region_carries_the_node_id(monkeypatch, dual):
    engine, state, events = d62(monkeypatch)
    primary, aux = view(audited="p"), view(audited="a")
    region = _DualHostKV(primary, aux) if dual else primary
    state.update_host_kv_views(worker_view=region)
    assert engine._log_host_kv_health(node_id=3) is None
    assert events == ([("info", "[HOST_KV] node=3 primary=p"),
                       ("info", "[HOST_KV] node=3 aux=a")] if dual else
                      [("info", "[HOST_KV] node=3 host=p")])
    if dual:
        assert region.purposes == ["host-KV health"]


def test_health_line_without_a_region_returns_before_reading_anything(monkeypatch):
    engine, state, events = d62(monkeypatch)
    state.update_host_kv_views(worker_view=None)
    assert engine._log_host_kv_health(node_id=None) is None
    assert events == []


def decode_cap_kwargs(*, planned=0, max_bucket=None, args=True):
    return dict(
        engine_config=SimpleNamespace(Module_Batching_Config=SimpleNamespace(
            MoE_decoding_micro_batch_size=planned,
        )),
        args=SimpleNamespace(cuda_graph_max_bucket_size=max_bucket) if args else None,
    )


def decode_cap_helpers(events, *, attn_tp_size=1, whole_model=False):
    return dict(
        decode_attn_tp_size=attn_tp_size,
        _whole_model_decode_graphs_requested=(
            lambda: events.append("whole_model") or whole_model
        ),
    )


def test_decode_cap_refuses_diverging_env_names_before_any_collaborator(monkeypatch):
    engine, _, events = d62(monkeypatch)
    monkeypatch.setenv("BATCHGEN_MAX_DECODE_RANK_BSZ", "128")
    monkeypatch.setenv("BATCHGEN_MAX_RANK_BSZ", "160")
    with pytest.raises(RuntimeError, match="must match when both are set"):
        engine._max_decode_rank_bsz(
            **decode_cap_kwargs(), **decode_cap_helpers(events),
        )
    assert events == []


@pytest.mark.parametrize("attn_tp_size,planned,expected", [
    (8, 320, 320),
    (8, 96, 128),
    (1, 320, 128),
])
def test_decode_cap_takes_a_wider_tp_plan(monkeypatch, attn_tp_size, planned, expected):
    engine, _, events = d62(monkeypatch)
    monkeypatch.delenv("BATCHGEN_MAX_DECODE_RANK_BSZ", raising=False)
    monkeypatch.delenv("BATCHGEN_MAX_RANK_BSZ", raising=False)
    assert engine._max_decode_rank_bsz(
        **decode_cap_kwargs(planned=planned, max_bucket=0),
        **decode_cap_helpers(events, attn_tp_size=attn_tp_size),
    ) == expected
    assert events == []


@pytest.mark.parametrize("max_bucket,whole_model,expected", [
    (256, True, 256),
    (256, False, 128),
    (64, True, 128),
])
def test_decode_cap_follows_the_graph_bucket_flag(monkeypatch, max_bucket,
                                                  whole_model, expected):
    engine, _, events = d62(monkeypatch)
    monkeypatch.delenv("BATCHGEN_MAX_DECODE_RANK_BSZ", raising=False)
    monkeypatch.delenv("BATCHGEN_MAX_RANK_BSZ", raising=False)
    assert engine._max_decode_rank_bsz(
        **decode_cap_kwargs(max_bucket=max_bucket),
        **decode_cap_helpers(events, whole_model=whole_model),
    ) == expected
    assert events == (["whole_model"] if max_bucket > 128
                      else [])


def test_decode_cap_with_an_explicit_env_skips_the_bucket_branch(monkeypatch):
    engine, _, events = d62(monkeypatch)
    monkeypatch.setenv("BATCHGEN_MAX_DECODE_RANK_BSZ", "128")
    monkeypatch.delenv("BATCHGEN_MAX_RANK_BSZ", raising=False)
    assert engine._max_decode_rank_bsz(
        **decode_cap_kwargs(max_bucket=256),
        **decode_cap_helpers(events, whole_model=True),
    ) == 128
    assert events == []


def test_decode_cap_without_launch_args_keeps_the_guard(monkeypatch):
    engine, _, events = d62(monkeypatch)
    monkeypatch.delenv("BATCHGEN_MAX_DECODE_RANK_BSZ", raising=False)
    monkeypatch.delenv("BATCHGEN_MAX_RANK_BSZ", raising=False)
    assert engine._max_decode_rank_bsz(
        **decode_cap_kwargs(args=False),
        **decode_cap_helpers(events),
    ) == 128
    assert events == []


def deployment_profiles(monkeypatch, *, dsa):
    profile = SimpleNamespace(page_size=64, num_layers=2, bytes_per_page=lambda: 512)
    module = ModuleType("batchgen.kv_cache.host_kv_mananger_config")
    module._resolve_profile = lambda name, *, kv_dtype: profile
    module._resolve_indexer_profile = lambda name: profile
    module.is_dsa_model = lambda name: dsa
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return profile


def verify_kwargs(**changes):
    values = dict(
        rank=0, local_rank=0, world_size=1, local_world_size=1,
        huggingface_ckpt_name="test-model", model_context_length=1024,
        args=SimpleNamespace(max_model_len=-1), traj=SimpleNamespace(
            trajectory_book=SimpleNamespace(page_tokens=64, page_count=100),
        ),
    )
    return values | changes


def test_deployment_length_returns_length_and_latches_state(monkeypatch):
    deployment_profiles(monkeypatch, dsa=True)
    gathered = []
    engine, state, events = d62(monkeypatch, dist=SimpleNamespace(
        all_gather_object=lambda out, local: (gathered.extend(local),
                                              out.__setitem__(0, local)),
    ))
    engine._host_views_by_group = lambda ctx: events.append("views") or {
        region: view(total=4) for region in (0, 1)
    }
    length = engine._verify_deployment_max_model_len(
        100 * 2048 / (1024 ** 3),
        **verify_kwargs(),
        decode_attn_tp_size=2,
        ctx=vote_context(),
    )
    assert length == 128
    assert state.deployment_length_verified is True
    assert events == ["views"]
    assert [(row.resource, row.region) for row in gathered] == [
        ("GPU KV", "0"), ("host KV", "0"), ("GPU KV", "1"), ("host KV", "1"),
        ("input IDs", "trajectory"),
    ]
    assert all(row.copies == 2 for row in gathered if row.resource == "host KV")


def test_deployment_length_follower_reports_only_its_device_regions(monkeypatch):
    deployment_profiles(monkeypatch, dsa=False)
    gathered = []
    engine, state, _ = d62(monkeypatch, dist=SimpleNamespace(
        all_gather_object=lambda out, local: (gathered.extend(local),
                                              out.__setitem__(0, local)),
    ))
    length = engine._verify_deployment_max_model_len(
        100 * 1024 / (1024 ** 3),
        **verify_kwargs(local_rank=1, args=SimpleNamespace(max_model_len=1024)),
        decode_attn_tp_size=1,
        ctx=vote_context(host_view=view(total=1)),
    )
    assert [row.resource for row in gathered] == ["GPU KV"]
    assert length == 1024
    assert state.deployment_length_verified is True


@pytest.mark.parametrize("max_model_len,verified", [
    (1024, False),
    (-1, True),
])
def test_deployment_length_refusal_propagates_and_leaves_state_unchanged(
    monkeypatch, max_model_len, verified,
):
    deployment_profiles(monkeypatch, dsa=False)
    engine, state, _ = d62(monkeypatch, dist=SimpleNamespace(
        all_gather_object=lambda out, local: out.__setitem__(0, local),
    ))
    state.verify_deployment_length(verified)
    with pytest.raises(MaxModelLenCapacityError):
        engine._verify_deployment_max_model_len(
            1024 / (1024 ** 3),
            **verify_kwargs(args=SimpleNamespace(max_model_len=max_model_len)),
            decode_attn_tp_size=1,
            ctx=vote_context(host_view=view(total=1)),
        )
    assert state.deployment_length_verified is verified


# --------------------------------------------------------------------------- #
#  Host-KV watermark, host capacity and KV migration
# --------------------------------------------------------------------------- #


def d63(monkeypatch, **extra):
    events = []
    namespace = {
        "logging": SimpleNamespace(
            info=lambda line: events.append(("info", line)),
            debug=lambda line: events.append(("debug", line)),
            error=lambda line: events.append(("error", line)),
        ),
    }
    namespace.update(extra)
    _patch_dependencies(monkeypatch, namespace)
    state = KVCapacityState()
    return KVCapacityEngine(state), state, events


def recording_pool(*, queued=False, evicted=False, by_status=()):
    asked = []
    return SimpleNamespace(
        asked=asked,
        has_queueing=lambda: asked.append("queueing") or queued,
        has_evicted=lambda: asked.append("evicted") or evicted,
        get_sequences_by_status=(
            lambda status: asked.append(("status", status)) or list(by_status)
        ),
    )


def watermark_kwargs(**changes):
    values = dict(
        rank=0, local_rank=0, world_size=1, enable_decode_preemption=True,
        enable_host_kv_eviction=False, host_kv_watermark=70,
        pool=recording_pool(),
    )
    return values | changes


def test_watermark_request_is_the_declared_snapshot_and_stays_lazy(monkeypatch):
    engine, _, _ = d63(monkeypatch)
    seq_pool = recording_pool(queued=True, evicted=True)
    request = engine._make_watermark_trigger_request(
        [{"node_id": 0}],
        host_kv_watermark=65,
        enable_host_kv_eviction=False,
        pool=seq_pool,
    )
    assert request.node_stats == ({"node_id": 0},)
    assert request.host_kv_watermark == 65
    assert request.has_queued is True
    assert request.has_evicted is False
    assert seq_pool.asked == ["queueing"]
    assert engine._make_watermark_trigger_request(
        [],
        host_kv_watermark=70,
        enable_host_kv_eviction=True,
        pool=recording_pool(queued=True, evicted=True),
    ).has_evicted is True


def credit_context(*, prefix=True, coordinator=None, queued=False,
                   evicted=False, eviction=False):
    seq_pool = recording_pool(queued=queued, evicted=evicted)
    return DecodePhaseContext(
        facts=RankFacts(
            rank=0, world_size=1, local_rank=0, local_world_size=1,
            rank_ctx=SimpleNamespace(node_id=0), attn_tp_size=1, device="cpu",
            page_size=64, enable_prefix_cache=prefix,
            enable_host_kv_eviction=eviction, host_kv_chunk_size=1,
        ),
        sched=SchedulingState(pool=seq_pool, seq_table=None, trajectories=None),
        gpu_kv=None, host_view=None, core_engine=None, gpu_resident=None,
        prefix_coordinator=coordinator, prefix_runtime=None, chunk_sizer=None,
    ), seq_pool


def coordinator_with(pages):
    asked = []
    return SimpleNamespace(
        asked=asked,
        count_releasable_pages=lambda group: asked.append(group) or pages,
    )


RAW_STATS = {
    "num_total_pages": 10, "num_used_pages": 8, "num_free_pages": 2,
    "free_percent": 20,
}


@pytest.mark.parametrize("prefix,pages,queued,eviction,evicted,credited", [
    (False, 4, True, False, False, False),
    (True, None, True, False, False, False),
    (True, 4, False, False, False, False),
    (True, 4, True, False, False, True),
    (True, 4, False, True, True, True),
])
def test_reclaimable_credit_only_when_work_is_waiting(
    monkeypatch, prefix, pages, queued, eviction, evicted, credited,
):
    engine, _, _ = d63(monkeypatch)
    coordinator = None if pages is None else coordinator_with(pages)
    ctx, seq_pool = credit_context(
        prefix=prefix, coordinator=coordinator, queued=queued,
        eviction=eviction, evicted=evicted,
    )
    result = engine._credit_reclaimable_prefix_pages(ctx, RAW_STATS)
    if not credited:
        assert result is RAW_STATS
        assert coordinator is None or coordinator.asked == []
    else:
        assert result["num_free_pages"] == 6
        assert result["num_used_pages"] == 4
        assert result["num_reclaimable_prefix_pages"] == 4
        assert result["free_percent"] == 60
        assert coordinator.asked == [0]
    if prefix and coordinator is not None:
        assert ("evicted" in seq_pool.asked) is eviction


def due_context(rows, sequences, *, world_size=1):
    return DecodePhaseContext(
        facts=RankFacts(
            rank=0, world_size=world_size, local_rank=0, local_world_size=1,
            rank_ctx=SimpleNamespace(node_id=0), attn_tp_size=1, device="cpu",
            page_size=64, enable_prefix_cache=False,
            enable_host_kv_eviction=False, host_kv_chunk_size=1,
        ),
        sched=SchedulingState(
            pool=SimpleNamespace(get_sequence=sequences.get),
            seq_table=SimpleNamespace(local_to_uuid=rows),
            trajectories=None,
        ),
        gpu_kv=None, host_view=None, core_engine=None, gpu_resident=None,
        prefix_coordinator=None, prefix_runtime=None, chunk_sizer=None,
    )


def row(*, capacity, context):
    return SimpleNamespace(
        host_token_capacity=capacity, current_context_length=context, kv_token_budget=4096,
    )


def test_host_capacity_due_local_reads_the_rows_of_the_declared_table(monkeypatch):
    engine, _, _ = d63(monkeypatch)
    seen = []
    sequences = {"a": row(capacity=128, context=64), "b": row(capacity=64, context=64)}
    ctx = due_context({0: "a", 2: "b"}, sequences)
    completed = lambda seq: seen.append(seq) or False
    assert engine._host_capacity_due_local(
        ctx, [1, 0], _is_sequence_completed=completed,
    ) is False
    assert seen == [sequences["a"]]
    assert engine._host_capacity_due_local(
        ctx, [0, 2], _is_sequence_completed=completed,
    ) is True
    assert engine._host_capacity_due_local(
        ctx, [2], _is_sequence_completed=lambda seq: True,
    ) is False


def test_host_capacity_due_all_ranks_reduces_the_local_verdict_with_max(monkeypatch):
    collectives = []
    engine, _, _ = d63(monkeypatch, dist=SimpleNamespace(
        all_reduce=lambda tensor, op: collectives.append(
            ("all_reduce", op, int(tensor[0].item()))
        ) or tensor.fill_(1),
        ReduceOp=SimpleNamespace(MAX="MAX"),
    ), torch=torch)
    sequences = {"a": row(capacity=128, context=64)}
    single = due_context({0: "a"}, sequences, world_size=1)
    assert engine._host_capacity_due_all_ranks(
        single, [0], _is_sequence_completed=lambda seq: False,
    ) is False
    assert collectives == []
    many = due_context({0: "a"}, sequences, world_size=4)
    assert engine._host_capacity_due_all_ranks(
        many, [0], _is_sequence_completed=lambda seq: False,
    ) is True
    assert collectives == [("all_reduce", "MAX", 0)]


def gathering_dist(payloads):
    calls = []

    def all_gather_object(out, local, group=None):
        calls.append(local)
        for index, value in enumerate(payloads):
            out[index] = value

    return SimpleNamespace(all_gather_object=all_gather_object), calls


NODE_STATS = {
    "node_id": 0, "free_percent": 90, "num_used_pages": 1,
    "num_total_pages": 10, "num_free_pages": 9,
}


def test_watermark_trigger_without_preemption_reaches_no_collective(monkeypatch):
    engine, state, events = d63(monkeypatch, dist=SimpleNamespace(
        all_gather_object=lambda out, local: pytest.fail("unexpected gather"),
    ))
    assert engine._check_host_kv_watermark_trigger(
        **watermark_kwargs(enable_decode_preemption=False),
        _get_host_kv_utilization=lambda: pytest.fail("unexpected stats read"),
        _credit_reclaimable_prefix_pages=lambda stats: stats,
    ) is False
    assert state.host_kv_page_stats == {}
    assert state.watermark_check_counter is None
    assert events == []


def test_watermark_trigger_on_rank_zero_updates_only_page_stats(monkeypatch):
    distributed, gathered = gathering_dist([NODE_STATS])
    engine, state, events = d63(monkeypatch, dist=distributed)
    seq_pool = recording_pool(queued=True, by_status=("q1", "q2"))
    order = []
    engine._get_host_kv_utilization = lambda ctx: order.append("stats") or dict(NODE_STATS)
    engine._credit_reclaimable_prefix_pages = lambda ctx, stats: order.append("credit") or stats
    should_trigger = engine._check_host_kv_watermark_trigger(
        **watermark_kwargs(pool=seq_pool), ctx=vote_context(),
    )
    assert order == ["stats", "credit"]
    assert gathered == [NODE_STATS]
    assert should_trigger is True
    assert state.host_kv_page_stats == {
        'used': 1, 'total': 10, 'free_percent': 90, 'num_nodes': 1,
    }
    assert state.watermark_check_counter is None
    assert [kind for kind, _ in events] == ["info", "info"]
    assert ("status", SequenceStatus.QUEUEING) in seq_pool.asked


def test_watermark_trigger_on_a_follower_only_advances_its_counter(monkeypatch):
    distributed, _ = gathering_dist([NODE_STATS])
    engine, state, events = d63(monkeypatch, dist=distributed)
    kwargs = watermark_kwargs(rank=1, local_rank=1, pool=recording_pool(queued=True))
    engine._check_host_kv_watermark_trigger(
        **kwargs,
        _get_host_kv_utilization=lambda: pytest.fail("a follower reports nothing"),
        _credit_reclaimable_prefix_pages=lambda stats: stats,
    )
    assert state.watermark_check_counter == 1
    assert state.host_kv_page_stats == {}
    assert events == []
    state.watermark_check_counter = 9
    engine._check_host_kv_watermark_trigger(
        **kwargs,
        _get_host_kv_utilization=lambda: pytest.fail("a follower reports nothing"),
        _credit_reclaimable_prefix_pages=lambda stats: stats,
    )
    assert state.watermark_check_counter == 10
    assert [kind for kind, _ in events] == ["debug"]


def test_watermark_trigger_with_no_node_reporting_writes_nothing(monkeypatch):
    distributed, _ = gathering_dist([None])
    engine, state, _ = d63(monkeypatch, dist=distributed)
    assert engine._check_host_kv_watermark_trigger(
        **watermark_kwargs(local_rank=1),
        _get_host_kv_utilization=lambda: pytest.fail("a follower reports nothing"),
        _credit_reclaimable_prefix_pages=lambda stats: stats,
    ) is False
    assert state.host_kv_page_stats == {}
    assert state.watermark_check_counter is None


def migration_context(*, attn_tp_size=1, rank=0, local_rank=0, world_size=4,
                      local_world_size=2, sequences=None, by_status=None,
                      seq_table=None, trajectories=None, gpu_resident=None,
                      host_view=None, host_view_aux=None, core_engine=None):
    sequences = sequences or {}
    by_status = by_status or {}
    seq_pool = SimpleNamespace(
        get_sequence=sequences.get,
        get_sequences_for_rank_with_status=(
            lambda rank, status: list(by_status.get((rank, status), ()))
        ),
        assign_rank=lambda uuid, new_rank: sequences[uuid].__setattr__(
            "assigned_rank", new_rank
        ),
    )
    return DecodePhaseContext(
        facts=RankFacts(
            rank=rank, world_size=world_size, local_rank=local_rank,
            local_world_size=local_world_size,
            rank_ctx=SimpleNamespace(node_id=rank // max(1, local_world_size)),
            attn_tp_size=attn_tp_size, device="cpu", page_size=64,
            enable_prefix_cache=False, enable_host_kv_eviction=False,
            host_kv_chunk_size=1,
        ),
        sched=SchedulingState(
            pool=seq_pool, seq_table=seq_table, trajectories=trajectories,
        ),
        gpu_kv=None, host_view=host_view, host_view_aux=host_view_aux,
        core_engine=core_engine, gpu_resident=gpu_resident,
        prefix_coordinator=None, prefix_runtime=None, chunk_sizer=None,
    )


def candidate(uuid, *, rank, idx, budget=512, pages=4):
    seq = SimpleNamespace(
        uuid=uuid, assigned_rank=rank, global_idx=idx, kv_token_budget=budget,
        host_pages_allocated=pages, prompt_length=2, decoded_length=1,
    )
    seq.assign_buffer_slot = MethodType(SequenceEntry.assign_buffer_slot, seq)
    return seq


def test_migration_plan_request_enumerates_both_statuses_of_every_rank(monkeypatch):
    engine, _, _ = d63(monkeypatch)
    sequences = {
        "a": candidate("a", rank=0, idx=0), "b": candidate("b", rank=1, idx=1),
        "gone": candidate("gone", rank=1, idx=9),
    }
    del sequences["gone"]
    ctx = migration_context(
        world_size=2, local_world_size=2, sequences=sequences,
        by_status={
            (0, SequenceStatus.PREFILLED): ["a"],
            (1, SequenceStatus.ON_HOLD): ["b", "gone"],
        },
    )
    request = engine._make_migration_plan_request(ctx, {0: NODE_STATS})
    assert request.node_stats == {0: NODE_STATS}
    assert [c.uuid for c in request.candidates] == ["a", "b"]
    assert (request.world_size, request.num_gpus_per_node) == (2, 2)


def test_plan_kv_migration_skips_a_tp_group_and_latches_the_log_once(monkeypatch):
    engine, state, events = d63(monkeypatch, dist=SimpleNamespace(
        all_gather_object=lambda out, local: pytest.fail("unexpected gather"),
    ))
    ctx = migration_context(attn_tp_size=8)
    engine._get_host_kv_utilization = lambda ctx: pytest.fail("unexpected stats read")
    assert engine._plan_kv_migration(ctx) == []
    assert state.logged_migration_skip_tp is True
    assert [kind for kind, _ in events] == ["info"]
    assert "attn_tp_size=8" in events[0][1]
    # Already latched on rank 0: no second line.
    assert engine._plan_kv_migration(ctx) == []
    # Non-zero rank with fresh state: does not log and does not latch.
    state.set_migration_skip_tp(False)
    assert engine._plan_kv_migration(migration_context(rank=1, attn_tp_size=8)) == []
    assert state.logged_migration_skip_tp is False
    assert len(events) == 1


def test_plan_kv_migration_on_one_node_plans_nothing_and_latches_nothing(monkeypatch):
    distributed, gathered = gathering_dist([dict(NODE_STATS), None])
    engine, state, events = d63(monkeypatch, dist=distributed)
    ctx = migration_context(world_size=2)
    engine._get_host_kv_utilization = lambda ctx: dict(NODE_STATS)
    assert engine._plan_kv_migration(ctx) == []
    assert state.logged_migration_skip_tp is False
    assert gathered == [NODE_STATS]
    assert events == [("info", "MIGRATION: Single node detected, skipping rebalancing")]


def test_plan_kv_migration_returns_the_planner_decision_verbatim(monkeypatch):
    second = {**NODE_STATS, "node_id": 1}
    distributed, gathered = gathering_dist([dict(NODE_STATS), second])
    planned = [MigrationOp("a" * 12, from_rank=0, to_rank=2, pages=3, host_pages=3)]
    seen = []
    engine, state, events = d63(
        monkeypatch, dist=distributed,
        KVCacheManager=SimpleNamespace(
            plan_kv_migration=lambda req: seen.append(req) or planned,
        ),
    )
    ctx = migration_context(world_size=2, local_world_size=1)
    engine._get_host_kv_utilization = lambda ctx: dict(NODE_STATS)
    migrations = engine._plan_kv_migration(ctx)
    assert migrations is planned
    assert state.logged_migration_skip_tp is False
    assert seen[0].node_stats == {0: NODE_STATS, 1: second}
    assert gathered == [NODE_STATS]
    assert [line for kind, line in events if "Planned" in line]


def recording_dist(**extra):
    order = []
    stub = SimpleNamespace(barrier=lambda *a, **k: order.append("barrier"))
    for name, value in extra.items():
        setattr(stub, name, value)
    return stub, order


def test_execute_migrations_keeps_the_group_barrier_round_order(monkeypatch):
    distributed, order = recording_dist()
    engine, _, _ = d63(monkeypatch, dist=distributed)
    first = MigrationOp("aaaaaaaaaaaa", from_rank=0, to_rank=1, pages=1, host_pages=1)
    second = MigrationOp("bbbbbbbbbbbb", from_rank=0, to_rank=2, pages=1, host_pages=1)
    sequences = {
        "aaaaaaaaaaaa": candidate("aaaaaaaaaaaa", rank=0, idx=0),
        "bbbbbbbbbbbb": candidate("bbbbbbbbbbbb", rank=0, idx=1),
    }
    for seq in sequences.values():
        seq.status = "PREFILLED"
    ctx = migration_context(sequences=sequences)
    helpers = dict(_get_or_create_gloo_group=lambda: order.append("group"))
    engine._execute_single_kv_migration = (
        lambda ctx, *, uuid, **kwargs: order.append(("migrate", uuid[:4]))
    )
    assert engine._execute_kv_migrations_parallel(ctx, [], **helpers) is None
    assert order == []
    assert engine._execute_kv_migrations_parallel(
        ctx, [first, second], **helpers,
    ) is None
    assert order == [
        "group", "barrier",
        ("migrate", "aaaa"), "barrier",
        ("migrate", "bbbb"), "barrier",
    ]


def test_execute_migrations_still_barriers_when_the_sequence_is_gone(monkeypatch):
    distributed, order = recording_dist()
    engine, _, events = d63(monkeypatch, dist=distributed)
    op = MigrationOp("cccccccccccc", from_rank=0, to_rank=1, pages=1, host_pages=1)
    ctx = migration_context(sequences={})
    assert engine._execute_kv_migrations_parallel(
        ctx, [op],
        _get_or_create_gloo_group=lambda: order.append("group"),
    ) is None
    assert order == ["group", "barrier", "barrier"]
    assert [kind for kind, _ in events if kind == "error"] == ["error"]


def test_a_rank_outside_the_round_reaches_the_same_barriers(monkeypatch):
    distributed, order = recording_dist()
    engine, _, _ = d63(monkeypatch, dist=distributed)
    op = MigrationOp("dddddddddddd", from_rank=1, to_rank=2, pages=1, host_pages=1)
    ctx = migration_context(rank=3, local_rank=1, sequences={})
    assert engine._execute_kv_migrations_parallel(
        ctx, [op],
        _get_or_create_gloo_group=lambda: order.append("group"),
    ) is None
    assert order == ["group", "barrier", "barrier"]


def test_grouping_uses_the_declared_node_width(monkeypatch):
    engine, _, _ = d63(monkeypatch)
    ops = [
        MigrationOp("a", from_rank=0, to_rank=2, pages=1, host_pages=1),
        MigrationOp("b", from_rank=1, to_rank=3, pages=1, host_pages=1),
        MigrationOp("c", from_rank=0, to_rank=3, pages=1, host_pages=1),
    ]
    assert [[op.uuid for op in group] for group in
            engine._group_migrations_for_parallel_execution(
                migration_context(local_world_size=2), ops)] == [["a"], ["b"], ["c"]]
    rounds = engine._group_migrations_for_parallel_execution(
        migration_context(local_world_size=1), ops,
    )
    assert [[op.uuid for op in group] for group in rounds] == [["a", "b"], ["c"]]
    assert sum(len(group) for group in rounds) == len(ops)


def migration_views(*, pages=1, tokens=4):
    written = []
    released = []
    registered = []
    return SimpleNamespace(
        written=written, released=released, registered=registered,
        read_sequence_kv_to_cpu=lambda idx: (
            torch.zeros((pages, tokens), dtype=torch.float32), torch.empty(0)
        ),
        write_sequence_kv_from_cpu=(
            lambda idx, k, v: written.append((idx, tuple(k.shape), v))
        ),
        register_sequences=registered.append,
        allocate_pages_for_sequences=registered.append,
        release_sequence_pages=released.append,
    )


def migration_book(uuid, *, slot=0, present=True):
    restored = []
    return SimpleNamespace(
        restored=restored,
        has_sequence=lambda name: present and name == uuid,
        slot_for=lambda name: slot,
        turns_payload=lambda s: torch.zeros((0, 6), dtype=torch.int64),
        restore=lambda s, tokens, **kw: restored.append((s, tokens.tolist(), kw)),
    )


def test_single_migration_on_the_source_sends_then_releases_and_writes_nothing(monkeypatch):
    order = []
    distributed = SimpleNamespace(
        send=lambda tensor, dst, group=None: order.append(("send", dst, tensor.numel())),
        recv=lambda tensor, src, group=None: pytest.fail("the source never receives"),
    )
    engine, state, _ = d63(monkeypatch, dist=distributed, torch=torch)
    uuid = "eeeeeeeeeeee"
    seq = candidate(uuid, rank=0, idx=5, pages=1)
    host_view = migration_views()
    book = migration_book(uuid)
    ctx = migration_context(
        sequences={uuid: seq}, host_view=host_view,
        trajectories=SimpleNamespace(
            trajectory_book=book,
            tokens=lambda sequence, dtype: torch.zeros(3, dtype=dtype),
            slot_for_sequence=lambda sequence: 0,
        ),
    )
    engine._release_prefix_cache_attachments = (
        lambda context, ids: order.append(("detach", list(ids)))
    )
    assert engine._execute_single_kv_migration(
        ctx, uuid, 0, 1,
        _get_or_create_gloo_group=lambda: order.append("group") or "gloo",
    ) is None
    assert order == [
        "group", ("send", 1, 4), ("send", 1, 5), ("send", 1, 3), ("send", 1, 0),
        ("detach", [5]),
    ]
    assert host_view.released == [[5]]
    assert state.migrated_sequences == set()
    assert state.pending_migrated_query_book == {}


def test_single_migration_on_the_destination_records_into_kv_state_without_replacing(monkeypatch):
    order = []
    header = [1, 3, 2, 1, 0]

    def recv(tensor, src, group=None):
        order.append(("recv", src, tuple(tensor.shape)))
        if tensor.dtype == torch.int64 and tensor.numel() == 5:
            tensor.copy_(torch.tensor(header, dtype=torch.int64))
        elif tensor.dtype == torch.int32:
            tensor.copy_(torch.tensor([7, 8, 9], dtype=torch.int32))

    engine, state, _ = d63(
        monkeypatch, dist=SimpleNamespace(
            send=lambda tensor, dst, group=None: pytest.fail("the dest never sends"),
            recv=recv,
        ),
        torch=torch,
    )
    # Pre-existing migration entry survives a second receive.
    state.record_migration_receive("earlier", {"slot": 1})

    uuid = "ffffffffffff"
    seq = candidate(uuid, rank=0, idx=6, pages=1)
    seq._buffer_slot = -1
    host_view = migration_views()
    book = migration_book(uuid, slot=4)
    ctx = migration_context(
        rank=1, sequences={uuid: seq}, host_view=host_view,
        trajectories=SimpleNamespace(trajectory_book=book),
    )
    assert engine._execute_single_kv_migration(
        ctx, uuid, 0, 1,
        _get_or_create_gloo_group=lambda: order.append("group") or "gloo",
    ) is None
    assert host_view.registered == [[6], [(6, 64)]]
    assert book.restored == [(4, [7, 8, 9], {
        "prompt_length": 2, "decoded_length": 1, "turns": [],
    })]
    assert seq._buffer_slot == 4
    assert state.migrated_sequences == {"earlier", uuid}
    payload = state.pending_migrated_query_book[uuid]
    assert payload["slot"] == 4
    assert payload["restored"] is True
    assert payload["prompt_length"] == 2
    assert payload["trajectory"].tolist() == [7, 8, 9]
    assert state.pending_migrated_query_book["earlier"] == {"slot": 1}


def test_single_migration_refuses_a_destination_without_a_reservation(monkeypatch):
    def recv(tensor, src, group=None):
        if tensor.dtype == torch.int64 and tensor.numel() == 5:
            tensor.copy_(torch.tensor([1, 0, 0, 0, 0], dtype=torch.int64))

    engine, _, _ = d63(
        monkeypatch, dist=SimpleNamespace(send=lambda **kw: None, recv=recv), torch=torch,
    )
    uuid = "gggggggggggg"
    seq = candidate(uuid, rank=0, idx=7, pages=1)
    ctx = migration_context(
        rank=1, sequences={uuid: seq}, host_view=migration_views(),
        trajectories=SimpleNamespace(
            trajectory_book=migration_book(uuid, present=False),
        ),
    )
    with pytest.raises(Exception, match="no admission reservation"):
        engine._execute_single_kv_migration(
            ctx, uuid, 0, 1,
            _get_or_create_gloo_group=lambda: "gloo",
        )


@pytest.mark.parametrize("pages,message", [
    (0, "no host pages allocated"),
])
def test_single_migration_refuses_an_unallocated_sequence(monkeypatch, pages, message):
    engine, _, events = d63(monkeypatch)
    uuid = "hhhhhhhhhhhh"
    ctx = migration_context(sequences={uuid: candidate(uuid, rank=0, idx=8, pages=pages)})
    assert engine._execute_single_kv_migration(
        ctx, uuid, 0, 1,
        _get_or_create_gloo_group=lambda: pytest.fail("no group"),
    ) is None
    assert [line for kind, line in events if message in line]
    missing = migration_context(sequences={})
    assert engine._execute_single_kv_migration(
        missing, uuid, 0, 1,
        _get_or_create_gloo_group=lambda: pytest.fail("no group"),
    ) is None
    assert [line for kind, line in events if "sequence not found" in line]


def rebalance_sequence(uuid, *, rank):
    commits = []
    seq = SimpleNamespace(
        uuid=uuid, assigned_rank=rank, global_idx=0, kv_token_budget=512,
        host_pages_allocated=1, commits=commits, prompt_length=1,
        original_prompt_length=1,
        input_ids=None, decoded_tokens=None,
        log_event=lambda *args, **kwargs: None,
        commit_host_reservation=(
            lambda pages, tokens, owned: commits.append((pages, tokens, owned))
        ),
    )
    seq.assign_buffer_slot = MethodType(SequenceEntry.assign_buffer_slot, seq)
    seq.restore_migrated_lengths = MethodType(SequenceEntry.restore_migrated_lengths, seq)
    seq.rebase_decoded_length = MethodType(SequenceEntry.rebase_decoded_length, seq)
    return seq


def test_rebalance_without_preemption_plans_nothing(monkeypatch):
    engine, _, events = d63(monkeypatch)
    engine._plan_kv_migration = lambda ctx: pytest.fail("no plan without preemption")
    engine._execute_kv_migrations_parallel = lambda ctx, ops, **kw: pytest.fail("no transfer")
    engine._get_host_kv_utilization = lambda ctx: pytest.fail("no stats read")
    assert engine._rebalance_host_kv(
        migration_context(), False, {},
        _get_or_create_gloo_group=lambda: pytest.fail("unexpected group creation"),
        _sync_sequence_metadata=lambda uuids: pytest.fail("no sync"),
        _bump_decode_row_epoch=lambda: pytest.fail("no epoch bump"),
    ) is None
    assert events == []


def test_rebalance_with_an_empty_plan_reaches_no_barrier(monkeypatch):
    distributed, order = recording_dist()
    engine, _, _ = d63(monkeypatch, dist=distributed)
    engine._plan_kv_migration = lambda ctx: order.append("plan") or []
    engine._execute_kv_migrations_parallel = lambda ctx, ops, **kw: pytest.fail("no transfer")
    engine._get_host_kv_utilization = lambda ctx: pytest.fail("no stats read")
    assert engine._rebalance_host_kv(
        migration_context(), True, {},
        _get_or_create_gloo_group=lambda: pytest.fail("unexpected group creation"),
        _sync_sequence_metadata=lambda uuids: pytest.fail("no sync"),
        _bump_decode_row_epoch=lambda: pytest.fail("no epoch bump"),
    ) is None
    assert order == ["plan"]


def test_rebalance_keeps_the_plan_execute_sync_barrier_order_on_the_source(monkeypatch):
    distributed, order = recording_dist()
    engine, _, _ = d63(monkeypatch, dist=distributed)
    uuid = "iiiiiiiiiiii"
    seq = rebalance_sequence(uuid, rank=0)
    op = MigrationOp(uuid, from_rank=0, to_rank=1, pages=2, host_pages=2)
    table = SimpleNamespace(
        unbind=lambda name: order.append(("unbind", name)) or 5,
        local_of=lambda name: 5,
        bind=lambda name: pytest.fail("the source never binds"),
    )
    resident = SimpleNamespace(drop=lambda name: order.append(("drop", name)))
    book = {5: "entry"}
    ctx = migration_context(
        rank=0, sequences={uuid: seq}, seq_table=table, gpu_resident=resident,
        trajectories=SimpleNamespace(trajectory_book=None),
    )
    engine._plan_kv_migration = lambda ctx: order.append("plan") or [op]
    engine._execute_kv_migrations_parallel = lambda ctx, ops, **kw: order.append(("execute", len(ops)))
    engine._get_host_kv_utilization = lambda ctx: order.append("stats") or dict(NODE_STATS)
    assert engine._rebalance_host_kv(
        ctx, True, book,
        _get_or_create_gloo_group=lambda: pytest.fail("unexpected group creation"),
        _sync_sequence_metadata=lambda uuids: order.append(("sync", list(uuids))),
        _bump_decode_row_epoch=lambda: order.append("epoch"),
    ) is None
    assert order == [
        "plan", ("execute", 1),
        "barrier", ("sync", [uuid]), "barrier",
        ("unbind", uuid), "epoch", ("drop", uuid),
        "barrier", "stats",
    ]
    assert seq.assigned_rank == 1
    assert seq.commits == [(2, 2 * 64, 2)]
    assert book == {}


def test_rebalance_on_the_destination_consumes_the_staging_entry_from_kv_state(monkeypatch):
    distributed, order = recording_dist()
    engine, state, events = d63(monkeypatch, dist=distributed)
    uuid = "jjjjjjjjjjjj"
    seq = rebalance_sequence(uuid, rank=0)
    op = MigrationOp(uuid, from_rank=0, to_rank=1, pages=1, host_pages=1)
    table = SimpleNamespace(
        unbind=lambda name: pytest.fail("the destination never unbinds"),
        local_of=lambda name: 3,
        bind=lambda name: order.append(("bind", name)) or 3,
    )
    book = {}
    state.record_migration_receive(uuid, {
        'trajectory': torch.tensor([1, 2, 3], dtype=torch.int32),
        'prompt_length': 2, 'decoded_length': 1, 'turns': (),
        'restored': True, 'slot': 3, 'kv_token_budget': 512,
    })
    trajectory_book = migration_book(uuid, slot=3)
    ctx = migration_context(
        rank=1, sequences={uuid: seq}, seq_table=table,
        gpu_resident=SimpleNamespace(drop=lambda name: pytest.fail("no drop")),
        trajectories=SimpleNamespace(trajectory_book=trajectory_book),
    )
    engine._plan_kv_migration = lambda ctx: [op]
    engine._execute_kv_migrations_parallel = lambda ctx, ops, **kw: order.append("execute")
    engine._get_host_kv_utilization = lambda ctx: pytest.fail("a follower logs nothing")
    assert engine._rebalance_host_kv(
        ctx, True, book,
        _get_or_create_gloo_group=lambda: pytest.fail("unexpected group creation"),
        _sync_sequence_metadata=lambda uuids: order.append("sync"),
        _bump_decode_row_epoch=lambda: order.append("epoch"),
    ) is None
    assert order == [
        "execute", "barrier", "sync", "barrier",
        ("bind", uuid), "epoch", "barrier",
    ]
    assert state.pending_migrated_query_book == {}
    assert trajectory_book.restored == []
    assert book[3]
    missing = [line for kind, line in events if "No pending query_book" in line]
    assert missing == []


def test_rebalance_without_a_staging_entry_logs_the_missing_payload(monkeypatch):
    distributed, _ = recording_dist()
    engine, _, events = d63(monkeypatch, dist=distributed)
    uuid = "kkkkkkkkkkkk"
    seq = rebalance_sequence(uuid, rank=0)
    op = MigrationOp(uuid, from_rank=0, to_rank=1, pages=1, host_pages=1)
    ctx = migration_context(
        rank=1, sequences={uuid: seq},
        seq_table=SimpleNamespace(bind=lambda name: 3, local_of=lambda name: 3),
        trajectories=SimpleNamespace(trajectory_book=None),
    )
    engine._plan_kv_migration = lambda ctx: [op]
    engine._execute_kv_migrations_parallel = lambda ctx, ops, **kw: None
    engine._get_host_kv_utilization = lambda ctx: pytest.fail("a follower logs nothing")
    assert engine._rebalance_host_kv(
        ctx, True, {},
        _get_or_create_gloo_group=lambda: pytest.fail("unexpected group creation"),
        _sync_sequence_metadata=lambda uuids: None,
        _bump_decode_row_epoch=lambda: None,
    ) is None
    assert [line for kind, line in events if "No pending query_book" in line]


# --------------------------------------------------------------------------- #
#  Decode KV append to host and host-to-GPU KV load
# --------------------------------------------------------------------------- #


def d64(monkeypatch, events=None, **extra):
    events = [] if events is None else events

    class _ForbiddenCuda:
        def __getattr__(self, name):
            raise AssertionError(f"the engine touched torch.cuda.{name}")

    namespace = {
        "logging": SimpleNamespace(
            info=lambda *a: events.append(("info", a)),
            debug=lambda *a: events.append(("debug", a)),
            warning=lambda *a: events.append(("warning", a)),
            error=lambda *a: events.append(("error", a)),
        ),
        "torch": SimpleNamespace(
            cuda=_ForbiddenCuda(), Tensor=object, tensor=torch.tensor,
            int64=torch.int64,
        ),
        "time": SimpleNamespace(perf_counter=lambda: len(events) * 0.5),
        "dist": SimpleNamespace(
            barrier=lambda: events.append("barrier"),
        ),
    }
    namespace.update(extra)
    _patch_dependencies(monkeypatch, namespace)
    state = KVCapacityState()
    return KVCapacityEngine(state), state, events


class _FakeTensor:
    def __init__(self, rows=2, dims=3, name="k"):
        self.shape = (rows,) + (1,) * (dims - 1)
        self._dims = dims
        self.name = name
        self.unsqueezed = 0

    def dim(self):
        return self._dims

    def unsqueeze(self, dim):
        assert dim == 2
        self.unsqueezed += 1
        self._dims += 1
        return self

    def __repr__(self):
        return f"<{self.name}>"


def flush_channel(events, *, batched=True):
    def launch_batched(entries, sequence_ids, sequence_lengths):
        events.append(("launch_batched", tuple(e[0] for e in entries),
                       tuple(sequence_ids), tuple(sequence_lengths)))
        return f"task:{tuple(e[0] for e in entries)}"

    def launch_one(layer_idx, sequence_ids, k_tensor, v_tensor,
                   sequence_lengths, scale_tensor=None):
        events.append(("launch_one", layer_idx, k_tensor.name,
                       None if v_tensor is None else v_tensor.name))
        return f"task:{layer_idx}"

    host_view = SimpleNamespace(async_append_decode_kv_to_host=launch_one)
    if batched:
        host_view.async_append_decode_kv_to_host_batched_kernel = launch_batched
    return host_view


class _RecordingChannel(DecodeRoundAsyncChannel):
    def __init__(self, events):
        super().__init__()
        self.events = events

    def record_kv_append(self, task, *tensors):
        for tensor in tensors:
            if tensor is not None:
                self.events.append(("retain", tensor.name))
        if task is not None:
            self.events.append(("task", task))
        return super().record_kv_append(task, *tensors)


def test_deferred_flush_with_an_empty_channel_resets_nothing(monkeypatch):
    engine, state, events = d64(monkeypatch)
    sentinel_view = object()
    state.update_deferred_kv_channel(
        batch=([1], [2]), worker_view=sentinel_view, worker_view_aux=sentinel_view,
    )
    channel = _RecordingChannel(events)
    assert engine._flush_deferred_kv_to_host(
        channel,
        _ensure_host_kv_append_capacity=lambda ids, lengths: events.append("cap"),
    ) is None
    assert state.deferred_kv_batch == ([1], [2])
    assert state.deferred_kv_worker_view is sentinel_view
    assert state.deferred_kv_worker_view_aux is sentinel_view
    assert events == []


def test_deferred_flush_refuses_aux_entries_without_the_aux_view(monkeypatch):
    engine, state, events = d64(monkeypatch)
    channel = _RecordingChannel(events)
    state.update_deferred_kv_channel(entries_aux=[(3, _FakeTensor(), None)])
    with pytest.raises(RuntimeError, match="auxiliary host KV worker view"):
        engine._flush_deferred_kv_to_host(
            channel,
            _ensure_host_kv_append_capacity=lambda ids, lengths: None,
        )
    assert events == []


def test_deferred_flush_without_a_usable_batch_resets_only_the_entry_lists(monkeypatch):
    engine, state, events = d64(monkeypatch)
    channel = _RecordingChannel(events)
    host_view = flush_channel(events)
    state.update_deferred_kv_channel(
        entries=[(0, _FakeTensor(), None)],
        worker_view=host_view,
        batch=None,
    )
    assert engine._flush_deferred_kv_to_host(
        channel,
        _ensure_host_kv_append_capacity=lambda ids, lengths: None,
    ) is None
    assert state.deferred_kv_entries == []
    assert state.deferred_kv_entries_aux == []
    assert state.deferred_kv_batch is None
    assert state.deferred_kv_worker_view is host_view
    assert state.deferred_kv_worker_view_aux is None
    assert events == []


def test_deferred_flush_checks_capacity_before_any_launch_and_retains_in_order(
    monkeypatch,
):
    monkeypatch.setenv("BATCHGEN_KV_OFFLOAD_UVA_KERNEL", "1")
    engine, state, events = d64(monkeypatch)
    channel = _RecordingChannel(events)
    k_primary, v_primary = _FakeTensor(name="kp"), _FakeTensor(name="vp")
    k_aux, scale_aux = _FakeTensor(name="ka"), _FakeTensor(name="sa")
    host_view, aux_view = flush_channel(events), flush_channel(events)
    state.update_deferred_kv_channel(
        entries=[(1, k_primary, v_primary)],
        entries_aux=[(2, k_aux, None, scale_aux)],
        worker_view=host_view,
        worker_view_aux=aux_view,
        batch=([11, 12], [63, 64]),
    )
    assert engine._flush_deferred_kv_to_host(
        channel,
        _ensure_host_kv_append_capacity=(
            lambda ids, lengths: events.append(("capacity", tuple(ids), tuple(lengths)))
        ),
    ) is None
    assert events == [
        ("capacity", (11, 12), (63, 64)),
        ("retain", "kp"), ("retain", "vp"),
        ("launch_batched", (1,), (11, 12), (63, 64)),
        ("task", "task:(1,)"),
        ("retain", "ka"), ("retain", "sa"),
        ("launch_batched", (2,), (11, 12), (63, 64)),
        ("task", "task:(2,)"),
    ]
    assert channel.pending_kv_append_tensors == (k_primary, v_primary, k_aux, scale_aux)
    assert channel.pending_kv_append_tasks == ("task:(1,)", "task:(2,)")
    assert state.deferred_kv_entries == []
    assert state.deferred_kv_entries_aux == []
    assert state.deferred_kv_batch is None
    assert state.deferred_kv_worker_view is None
    assert state.deferred_kv_worker_view_aux is None


def test_deferred_flush_per_layer_path_launches_before_it_retains(monkeypatch):
    monkeypatch.setenv("BATCHGEN_KV_OFFLOAD_UVA_KERNEL", "0")
    engine, state, events = d64(monkeypatch)
    channel = _RecordingChannel(events)
    k0, v0 = _FakeTensor(name="k0"), _FakeTensor(name="v0")
    k1 = _FakeTensor(name="k1")
    state.update_deferred_kv_channel(
        entries=[(0, k0, v0), (1, k1, None)],
        worker_view=flush_channel(events, batched=False),
        batch=([5, 6], [7, 8]),
    )
    engine._flush_deferred_kv_to_host(
        channel,
        _ensure_host_kv_append_capacity=lambda ids, lengths: events.append("capacity"),
    )
    assert events == [
        "capacity",
        ("launch_one", 0, "k0", "v0"), ("retain", "k0"), ("retain", "v0"),
        ("task", "task:0"),
        ("launch_one", 1, "k1", None), ("retain", "k1"), ("task", "task:1"),
    ]


def test_deferred_flush_refuses_a_row_mismatch_before_handing_over_the_task(
    monkeypatch,
):
    monkeypatch.setenv("BATCHGEN_KV_OFFLOAD_UVA_KERNEL", "1")
    engine, state, events = d64(monkeypatch)
    channel = _RecordingChannel(events)
    state.update_deferred_kv_channel(
        entries=[(4, _FakeTensor(rows=3, name="kp"), None)],
        worker_view=flush_channel(events),
        batch=([1, 2], [9, 9]),
    )
    with pytest.raises(RuntimeError, match="primary deferred KV row mismatch at layer 4"):
        engine._flush_deferred_kv_to_host(
            channel,
            _ensure_host_kv_append_capacity=lambda ids, lengths: None,
        )
    assert channel.pending_kv_append_tasks == ()


def test_deferred_flush_skips_the_capacity_check_without_batch_metadata(
    monkeypatch,
):
    monkeypatch.setenv("BATCHGEN_KV_OFFLOAD_UVA_KERNEL", "1")
    engine, state, events = d64(monkeypatch)
    channel = _RecordingChannel(events)
    aux_view = flush_channel(events)
    state.update_deferred_kv_channel(
        entries_aux=[(2, _FakeTensor(name="ka"), None, None)],
        worker_view_aux=aux_view,
        batch=None,
    )
    engine._flush_deferred_kv_to_host(
        channel,
        _ensure_host_kv_append_capacity=lambda ids, lengths: events.append("capacity"),
    )
    assert events == []
    assert state.deferred_kv_entries_aux == []
    assert state.deferred_kv_worker_view_aux is None


def append_capacity_context(sequences, *, has_pool=True):
    rows = {int(gid): seq for gid, seq in sequences.items()}
    return DecodePhaseContext(
        facts=RankFacts(
            rank=0, world_size=1, local_rank=0, local_world_size=1,
            rank_ctx=SimpleNamespace(node_id=0), attn_tp_size=1, device="cpu",
            page_size=64, enable_prefix_cache=False,
            enable_host_kv_eviction=False, host_kv_chunk_size=1,
        ),
        sched=SchedulingState(
            pool=SimpleNamespace(
                get_sequence_by_global_idx=rows.get,
            ) if has_pool else None,
            seq_table=None, trajectories=None,
        ),
        gpu_kv=None, host_view=None, core_engine=None, gpu_resident=None,
        prefix_coordinator=None, prefix_runtime=None, chunk_sizer=None,
    )


def append_row(*, capacity=128, budget=4096, context=64, decoded=0, growth=2):
    return SimpleNamespace(
        host_token_capacity=capacity, kv_token_budget=budget,
        current_context_length=context, decoded_length=decoded,
        status=SimpleNamespace(name="DECODING"),
        get_host_growth_pages=lambda tokens: growth,
    )


def test_append_capacity_passes_a_row_inside_its_reservation(monkeypatch):
    engine, _, _ = d64(monkeypatch)
    ctx = append_capacity_context({7: append_row(capacity=128)})
    assert engine._ensure_host_kv_append_capacity(ctx, [7], [63]) is None


def test_append_capacity_without_a_pool_returns_before_reading_rows(monkeypatch):
    engine, _, _ = d64(monkeypatch)
    ctx = append_capacity_context({}, has_pool=False)
    assert engine._ensure_host_kv_append_capacity(ctx, [7], [63]) is None


@pytest.mark.parametrize("ids,lengths,rows,message", [
    ([7], [1, 2], {}, "host KV append metadata mismatch"),
    ([7], [1], {}, "host KV append for unknown global_idx=7"),
    ([7], [-1], {7: append_row()}, "negative write position"),
    ([7], [3], {7: append_row(capacity=0)}, "unallocated gid=7"),
    ([7], [9], {7: append_row(budget=4)}, "exceed token budget"),
    ([7], [200], {7: append_row(capacity=128, budget=4096)},
     "reached without a boundary reservation"),
])
def test_append_capacity_refuses_every_broken_row(monkeypatch, ids, lengths, rows, message):
    engine, _, _ = d64(monkeypatch)
    ctx = append_capacity_context(rows)
    with pytest.raises(RuntimeError, match=message):
        engine._ensure_host_kv_append_capacity(ctx, ids, lengths)


def _bind_aux_state(state, *, layer_map=(), aux_pool=True, coordinator=True, cache=False):
    coord = None
    if coordinator:
        aux = SimpleNamespace(
            config=SimpleNamespace(logical_to_physical_layer=layer_map)
        ) if aux_pool else None
        coord = SimpleNamespace(auxiliary=aux)
    state.update_gpu_pool_state(manager=coord)
    state.set_aux_layers_with_slots_cache(cache)


def test_aux_slot_map_resolves_the_mapped_layers_and_caches_them(monkeypatch):
    engine, state, _ = d64(monkeypatch)
    _bind_aux_state(state, layer_map=[0, None, 2, -1, 4])
    result = engine._aux_layers_with_slots()
    assert result == frozenset({0, 2, 4})
    assert state.aux_layers_with_slots_cache == frozenset({0, 2, 4})


def test_aux_slot_map_without_a_layer_mapping_caches_none(monkeypatch):
    engine, state, _ = d64(monkeypatch)
    _bind_aux_state(state, layer_map=None)
    result = engine._aux_layers_with_slots()
    assert result is None
    assert state.aux_layers_with_slots_cache is None


@pytest.mark.parametrize("coordinator,aux_pool", [
    (False, True),
    (True, False),
])
def test_aux_slot_map_without_an_aux_pool_returns_none_and_does_not_cache(
    monkeypatch, coordinator, aux_pool,
):
    engine, state, _ = d64(monkeypatch)
    _bind_aux_state(state, coordinator=coordinator, aux_pool=aux_pool)
    result = engine._aux_layers_with_slots()
    assert result is None
    assert state.aux_layers_with_slots_cache is False


@pytest.mark.parametrize("cache", [None, frozenset({3})])
def test_aux_slot_map_cache_hit_returns_the_memo_and_rewrites_nothing(monkeypatch, cache):
    engine, state, _ = d64(monkeypatch)
    state.update_gpu_pool_state(manager=None)
    state.set_aux_layers_with_slots_cache(cache)
    result = engine._aux_layers_with_slots()
    assert result is cache
    assert state.aux_layers_with_slots_cache is cache


def aux_append_context(rows, sequences, *, aux_view):
    return DecodePhaseContext(
        facts=RankFacts(
            rank=0, world_size=1, local_rank=0, local_world_size=1,
            rank_ctx=SimpleNamespace(node_id=0), attn_tp_size=1, device="cpu",
            page_size=64, enable_prefix_cache=False,
            enable_host_kv_eviction=False, host_kv_chunk_size=1,
        ),
        sched=SchedulingState(
            pool=SimpleNamespace(get_sequence=sequences.get),
            seq_table=SimpleNamespace(local_to_uuid=rows),
            trajectories=None,
        ),
        gpu_kv=None, host_view=None, core_engine=None, gpu_resident=None,
        prefix_coordinator=None, prefix_runtime=None, chunk_sizer=None,
        host_view_aux=aux_view,
    )


@pytest.mark.parametrize("aux_view,batch", [(None, [0]), ("view", [])])
def test_aux_append_without_a_view_or_a_batch_never_touches_the_channel(
    monkeypatch, aux_view, batch,
):
    engine, _, events = d64(monkeypatch)
    channel = _RecordingChannel(events)
    ctx = aux_append_context({}, {}, aux_view=aux_view)
    engine._append_decode_kv_to_host_aux_async(
        ctx, channel, 0, batch, _FakeTensor(),
        _aux_layers_with_slots=lambda: events.append("slots"),
        _wait_pending_kv_append_tasks=lambda: events.append("drain"),
    )
    assert events == []


def test_aux_append_drops_an_unmapped_layer_before_resolving_any_row(monkeypatch):
    engine, _, events = d64(monkeypatch)
    channel = _RecordingChannel(events)
    ctx = aux_append_context(
        {0: "u0"}, {}, aux_view=flush_channel(events, batched=False),
    )
    engine._append_decode_kv_to_host_aux_async(
        ctx, channel, 7, [0], _FakeTensor(),
        _aux_layers_with_slots=lambda: frozenset({1, 2}),
        _wait_pending_kv_append_tasks=lambda: events.append("drain"),
    )
    assert events == []
    assert channel.pending_kv_append_tasks == () and channel.pending_kv_append_tensors == ()


def test_aux_append_launches_then_retains_then_queues_the_task(monkeypatch):
    engine, _, events = d64(monkeypatch)
    channel = _RecordingChannel(events)
    k, scale = _FakeTensor(name="ka"), _FakeTensor(name="sa")
    ctx = aux_append_context(
        {0: "u0", 1: "u1"},
        {"u0": SimpleNamespace(global_idx=10, current_context_length=5),
         "u1": SimpleNamespace(global_idx=11, current_context_length=9)},
        aux_view=flush_channel(events, batched=False),
    )
    engine._append_decode_kv_to_host_aux_async(
        ctx, channel, 3, [0, 1], k, None, scale,
        _aux_layers_with_slots=lambda: None,
        _wait_pending_kv_append_tasks=lambda: events.append("drain"),
    )
    assert events == [
        ("launch_one", 3, "ka", None),
        ("retain", "ka"), ("retain", "sa"), ("task", "task:3"),
    ]
    assert k.unsqueezed == 1


def test_aux_append_drains_only_after_the_appends_and_only_at_the_cap(monkeypatch):
    engine, _, events = d64(monkeypatch)
    channel = _RecordingChannel(events)
    for i in range(255):
        channel.record_kv_append(f"old:{i}")
    events.clear()
    ctx = aux_append_context(
        {0: "u0"}, {"u0": SimpleNamespace(global_idx=10, current_context_length=5)},
        aux_view=flush_channel(events, batched=False),
    )

    def drain():
        events.append(("drain", len(channel.pending_kv_append_tasks)))
        channel.clear_pending_kv_appends()

    engine._append_decode_kv_to_host_aux_async(
        ctx, channel, 3, [0], _FakeTensor(name="ka"),
        _aux_layers_with_slots=lambda: None,
        _wait_pending_kv_append_tasks=drain,
    )
    assert events == [
        ("launch_one", 3, "ka", None), ("retain", "ka"), ("task", "task:3"),
        ("drain", 256),
    ]
    assert channel.pending_kv_append_tasks == () and channel.pending_kv_append_tensors == ()
    events.clear()
    for i in range(254):
        channel.record_kv_append(f"old:{i}")
    events.clear()
    engine._append_decode_kv_to_host_aux_async(
        ctx, channel, 3, [0], _FakeTensor(name="kb"),
        _aux_layers_with_slots=lambda: None,
        _wait_pending_kv_append_tasks=drain,
    )
    assert [e for e in events if e[0] == "drain"] == []
    assert len(channel.pending_kv_append_tasks) == 255


def load_context(*, sequences=None, core_engine=..., worker_view=None):
    if core_engine is ...:
        core_engine = SimpleNamespace(host_paged_kv_worker_view=worker_view)
    return DecodePhaseContext(
        facts=RankFacts(
            rank=0, world_size=1, local_rank=0, local_world_size=1,
            rank_ctx=SimpleNamespace(node_id=0), attn_tp_size=1,
            device="cuda:0", page_size=64,
            enable_prefix_cache=False, enable_host_kv_eviction=False,
            host_kv_chunk_size=1,
        ),
        sched=SchedulingState(
            pool=SimpleNamespace(get_sequence=(sequences or {}).get),
            seq_table=SimpleNamespace(
                uuid_to_local={uuid: i for i, uuid in enumerate(sequences or {})},
            ),
            trajectories=None,
        ),
        gpu_kv=None, host_view=None, core_engine=core_engine,
        gpu_resident=None, prefix_coordinator=None, prefix_runtime=None,
        chunk_sizer=None,
    )


def ordered(events):
    return [e for e in events
            if not (isinstance(e, tuple) and e[0] in {"debug", "info"})]


def syncing_runtime(monkeypatch, events, **extra):
    return d64(
        monkeypatch, events,
        torch=SimpleNamespace(
            cuda=SimpleNamespace(
                synchronize=lambda device: events.append(("sync", device)),
            ),
            Tensor=object, tensor=torch.tensor, int64=torch.int64,
        ),
        **extra,
    )


def test_host_to_gpu_load_without_ids_returns_before_reading_the_view(monkeypatch):
    engine, _, events = d64(monkeypatch)
    ctx = load_context(core_engine=None)
    assert engine._load_host_kv_to_gpu(ctx, object(), []) is None
    assert events == []


def test_host_to_gpu_load_refuses_without_a_bound_worker_view(monkeypatch):
    engine, _, _ = d64(monkeypatch)
    ctx = load_context(worker_view=None)
    with pytest.raises(RuntimeError, match="not bound to the core engine"):
        engine._load_host_kv_to_gpu(ctx, object(), [10])


def test_host_to_gpu_load_waits_then_syncs_on_the_declared_device(monkeypatch):
    events = []
    engine, _, _ = syncing_runtime(monkeypatch, events)

    def launch(sequence_ids, active_page_counts, k_device_ptrs, v_device_ptrs):
        events.append(("launch", tuple(sequence_ids.tolist()), active_page_counts))
        return SimpleNamespace(wait=lambda: events.append("wait"))

    host_view = SimpleNamespace(async_load_layer_paged_kv_to_device=launch)
    gpu_mgr = SimpleNamespace(
        get_padded_3d_page_pointers=lambda: ("k", "v"),
        export_active_sequence_page_counts=lambda: "counts",
    )
    ctx = load_context(worker_view=host_view)
    assert engine._load_host_kv_to_gpu(ctx, gpu_mgr, [10, 11]) is None
    assert ordered(events) == [
        ("launch", (10, 11), "counts"), "wait", ("sync", "cuda:0"),
    ]


def test_host_to_gpu_load_dual_path_prepares_launches_waits_then_syncs(monkeypatch):
    events = []
    engine, _, _ = syncing_runtime(monkeypatch, events)
    engine._prepare_dual_kv_load_pointers = (
        lambda ctx, mgr, ids: events.append(("prepare", tuple(ids))) or "ptrs"
    )
    engine._launch_dual_host_kv_load = (
        lambda ctx, ptrs: events.append(("launch", ptrs))
        or SimpleNamespace(wait=lambda: events.append("wait"))
    )
    ctx = load_context(worker_view=object())
    assert engine._load_host_kv_to_gpu(ctx, _DualGPU(), [10]) is None
    assert ordered(events) == [
        ("prepare", (10,)), ("launch", "ptrs"), "wait", ("sync", "cuda:0"),
    ]


def test_integrate_waits_syncs_barriers_then_finalizes(monkeypatch):
    events = []
    engine, _, _ = syncing_runtime(monkeypatch, events)
    task = SimpleNamespace(wait=lambda: events.append("wait"))
    ctx = load_context()
    result = engine._integrate_pending_async_load(
        ctx, task, ["u0"], [0], [10], ["u1"], [1], "mgr",
        _finalize_async_load_minimal=(
            lambda *args: events.append(("finalize", args)) or (["u1", "u0"], [1, 0])
        ),
    )
    assert result == (["u1", "u0"], [1, 0])
    assert ordered(events) == [
        "wait", ("sync", "cuda:0"), "barrier",
        ("finalize", (task, ["u0"], [0], [10], ["u1"], [1], "mgr")),
    ]


def test_integrate_without_a_task_still_barriers_before_finalizing(monkeypatch):
    events = []
    engine, _, _ = syncing_runtime(monkeypatch, events)
    engine._integrate_pending_async_load(
        load_context(), None, [], [], [], ["u1"], [1], "mgr",
        _finalize_async_load_minimal=lambda *args: events.append("finalize") or ([], []),
    )
    assert ordered(events) == ["barrier", "finalize"]


def allocate_context(*, gpu_mgr, rows=None, sequences=None, resident=None):
    rows = rows if rows is not None else {}
    return DecodePhaseContext(
        facts=RankFacts(
            rank=0, world_size=1, local_rank=0, local_world_size=1,
            rank_ctx=SimpleNamespace(node_id=0), attn_tp_size=1, device="cpu",
            page_size=64, enable_prefix_cache=False,
            enable_host_kv_eviction=False, host_kv_chunk_size=1,
        ),
        sched=SchedulingState(
            pool=SimpleNamespace(get_sequence=(sequences or {}).get),
            seq_table=SimpleNamespace(
                local_to_uuid=rows,
                uuid_to_local={uuid: idx for idx, uuid in rows.items()},
            ),
            trajectories=None,
        ),
        gpu_kv=gpu_mgr, host_view=None, core_engine=None,
        gpu_resident=resident, prefix_coordinator=None, prefix_runtime=None,
        chunk_sizer=None,
    )


def alloc_row(global_idx, *, pages=2, decoded=0):
    granted = []
    return SimpleNamespace(
        global_idx=global_idx, decoded_length=decoded,
        current_context_length=64, had_initial_gpu_reservation=False,
        granted=granted,
        get_gpu_pages_for_initial_load=lambda **kw: pages,
        grant_gpu_pages=(
            lambda count, initial: granted.append((count, initial))
        ),
    )


class _ResidentSet(set):
    def mark_resident(self, uuid):
        self.add(uuid)


@pytest.mark.parametrize("mgr_kind,rows,expected", [
    (None, [1], False),
    ("uninitialized", [1], False),
    ("ready", [], True),
])
def test_exact_decode_allocation_early_exits_without_the_collective(
    monkeypatch, mgr_kind, rows, expected,
):
    engine, _, events = d64(monkeypatch)
    gpu_mgr = {
        None: None,
        "uninitialized": SimpleNamespace(is_initialized=False),
        "ready": SimpleNamespace(
            is_initialized=True,
            free_page_count_fast=lambda: 9,
        ),
    }[mgr_kind]
    ctx = allocate_context(gpu_mgr=gpu_mgr)
    engine._collective_gpu_kv_allocation_preflight = (
        lambda c, required, free: events.append(("preflight", required, free))
    )
    assert engine._allocate_gpu_kv_for_decode(ctx, rows) is expected
    assert events == []


@pytest.mark.parametrize("mgr_kind,required,free", [
    (None, 0, 0), ("uninitialized", 0, 0), ("ready", 0, 9),
])
def test_exact_decode_allocation_early_exits_still_join_the_collective(
    monkeypatch, mgr_kind, required, free,
):
    engine, _, events = d64(monkeypatch)
    gpu_mgr = {
        None: None,
        "uninitialized": SimpleNamespace(is_initialized=False),
        "ready": SimpleNamespace(
            is_initialized=True,
            free_page_count_fast=lambda: 9,
        ),
    }[mgr_kind]
    ctx = allocate_context(gpu_mgr=gpu_mgr)
    engine._collective_gpu_kv_allocation_preflight = (
        lambda c, req, fr: events.append(("preflight", req, fr)) or "voted"
    )
    rows = [] if mgr_kind == "ready" else [1]
    result = engine._allocate_gpu_kv_for_decode(
        ctx, rows, collective_preflight=True,
    )
    assert result == "voted"
    assert events == [("preflight", required, free)]


def ready_pool(events, *, free=10):
    return SimpleNamespace(
        is_initialized=True,
        free_page_count_fast=lambda: free,
        count_new_shared_pages=(
            lambda ids, tokens, keys: events.append(("count", tuple(ids))) or 3
        ),
        rebuild_page_table=lambda ids: events.append(("rebuild", tuple(ids))),
        _gpu_page_table_manager=None,
    )


def test_exact_decode_allocation_runs_keys_allocate_rebuild_load_mark_rebuild(monkeypatch):
    engine, _, events = d64(monkeypatch)
    gpu_mgr = ready_pool(events)
    rows = {1: "u1", 2: "u2", 9: "u9"}
    sequences = {"u1": alloc_row(10), "u2": alloc_row(11), "u9": alloc_row(9)}
    resident = _ResidentSet({"u9"})
    ctx = allocate_context(
        gpu_mgr=gpu_mgr, rows=rows, sequences=sequences, resident=resident,
    )
    engine._host_identity_page_keys = (
        lambda c, mgr, ids, tokens: events.append(("keys", tuple(ids), tuple(tokens))) or "K"
    )
    engine._allocate_gpu_pages_with_host_identity = (
        lambda c, mgr, ids, tokens: events.append(("allocate", tuple(ids)))
    )
    engine._load_host_kv_to_gpu = (
        lambda c, mgr, ids: events.append(("load", tuple(ids)))
    )
    assert engine._allocate_gpu_kv_for_decode(ctx, [1, 2]) is True
    assert ordered(events) == [
        ("keys", (10, 11), (128, 128)),
        ("count", (10, 11)),
        ("allocate", (10, 11)),
        ("rebuild", (10, 11)),
        ("load", (10, 11)),
        ("rebuild", (9, 10, 11)),
    ]
    assert sequences["u1"].granted == [(2, True)]
    assert resident == {"u1", "u2", "u9"}


def test_exact_decode_allocation_votes_before_it_reraises_a_key_failure(monkeypatch):
    engine, _, events = d64(monkeypatch)
    gpu_mgr = ready_pool(events)
    ctx = allocate_context(
        gpu_mgr=gpu_mgr, rows={1: "u1"}, sequences={"u1": alloc_row(10)},
    )
    engine._host_identity_page_keys = (
        lambda *a: events.append("keys") or (_ for _ in ()).throw(ValueError("boom"))
    )
    engine._collective_gpu_kv_allocation_preflight = (
        lambda c, req, fr: events.append(("preflight", req, fr))
    )
    with pytest.raises(ValueError, match="boom"):
        engine._allocate_gpu_kv_for_decode(
            ctx, [1], collective_preflight=True,
        )
    assert events == ["keys", ("preflight", 1, 0)]


def test_exact_decode_allocation_refuses_a_demand_over_the_free_pages(monkeypatch):
    engine, _, events = d64(monkeypatch)
    gpu_mgr = ready_pool(events, free=1)
    ctx = allocate_context(
        gpu_mgr=gpu_mgr, rows={1: "u1"}, sequences={"u1": alloc_row(10)},
    )
    engine._host_identity_page_keys = lambda *a: "K"
    engine._allocate_gpu_pages_with_host_identity = (
        lambda *a: events.append("allocate")
    )
    assert engine._allocate_gpu_kv_for_decode(ctx, [1]) is False
    assert "allocate" not in events


def test_exact_decode_allocation_reports_an_insufficient_page_runtime_error(monkeypatch):
    engine, _, events = d64(monkeypatch)
    gpu_mgr = ready_pool(events)
    ctx = allocate_context(
        gpu_mgr=gpu_mgr, rows={1: "u1"}, sequences={"u1": alloc_row(10)},
    )
    engine._host_identity_page_keys = lambda *a: None
    engine._allocate_gpu_pages_with_host_identity = (
        lambda *a: (_ for _ in ()).throw(RuntimeError("Insufficient free pages"))
    )
    assert engine._allocate_gpu_kv_for_decode(ctx, [1]) is False
    engine._allocate_gpu_pages_with_host_identity = (
        lambda *a: (_ for _ in ()).throw(RuntimeError("page table corrupt"))
    )
    with pytest.raises(RuntimeError, match="page table corrupt"):
        engine._allocate_gpu_kv_for_decode(ctx, [1])


# --------------------------------------------------------------------------- #
#  Identity exchange, prefill capacity transaction, destroy, hold, load new
# --------------------------------------------------------------------------- #


def d65(monkeypatch, kv_state=None, **extra):
    events = []
    namespace = {
        "logging": SimpleNamespace(
            info=lambda *a: events.append(("info", a)),
            debug=lambda *a: events.append(("debug", a)),
            error=lambda *a: events.append(("error", a)),
            exception=lambda *a: events.append(("exception", a)),
        ),
        "torch": torch,
    }
    namespace.update(extra)
    _patch_dependencies(monkeypatch, namespace)
    state = kv_state if kv_state is not None else KVCapacityState()
    return KVCapacityEngine(state), state, events


def gathering_identity_dist(identities):
    calls = []

    def all_gather(out, local):
        calls.append(tuple(int(v) for v in local.tolist()))
        for index, pair in enumerate(identities):
            out[index].copy_(torch.tensor(pair, dtype=local.dtype))

    return SimpleNamespace(all_gather=all_gather), calls


@pytest.mark.parametrize("rank,creator", [(0, 0), (1, 0), (2, 2), (3, 2)])
def test_identity_exchange_takes_this_rank_node_leader_pair(monkeypatch, rank, creator):
    identities = [(100, -1), (101, -1), (102, 7), (103, -1)]
    identities[creator] = (200 + creator, 9)
    dist_stub, calls = gathering_identity_dist(identities)
    engine, _, _ = d65(monkeypatch, dist=dist_stub)
    with pytest.raises(RuntimeError, match="bind_runtime"):
        engine.exchange_node_memfd_identity(55, -1)
    engine.bind_runtime(rank=rank, world_size=4, local_world_size=2, torch_device="cpu")
    assert engine.exchange_node_memfd_identity(55, -1) == (200 + creator, 9)
    assert calls == [(55, -1)]


PAGE = 64


def vote_context(
    *, rank=0, world_size=1, local_rank=0, node_id=0,
    host_view=None, core_engine=None,
):
    return DecodePhaseContext(
        facts=RankFacts(
            rank=rank, world_size=world_size, local_rank=local_rank,
            local_world_size=2, rank_ctx=SimpleNamespace(node_id=node_id),
            attn_tp_size=1, device="cpu", page_size=PAGE,
            enable_prefix_cache=False,
            enable_host_kv_eviction=False, host_kv_chunk_size=1,
        ),
        sched=SchedulingState(pool=None, seq_table=None, trajectories=None),
        gpu_kv=None, host_view=host_view, core_engine=core_engine,
        gpu_resident=None, prefix_coordinator=None, prefix_runtime=None,
        chunk_sizer=None,
    )


def stats_view(free, total, *, fail=False):
    def get_stats():
        if fail:
            raise RuntimeError("stats down")
        return SimpleNamespace(num_free_pages=free, num_total_pages=total)

    return SimpleNamespace(get_stats=get_stats)


def voting_dist(peer_rows, *, floor=(1, 1)):
    events = []

    def all_gather(out, local):
        events.append(("all_gather", tuple(int(v) for v in local.tolist())))
        out[0].copy_(local)
        for index, row_vals in enumerate(peer_rows, start=1):
            out[index].copy_(torch.tensor(row_vals, dtype=local.dtype))

    def all_reduce(tensor, op):
        events.append(("all_reduce", op, tuple(int(v) for v in tensor.tolist())))
        tensor.copy_(torch.minimum(
            tensor, torch.tensor(floor, dtype=tensor.dtype)
        ))

    return SimpleNamespace(
        all_gather=all_gather, all_reduce=all_reduce,
        is_initialized=lambda: True,
        ReduceOp=SimpleNamespace(MIN="MIN"),
    ), events


def test_vote_on_one_rank_fits_and_reports_its_own_row(monkeypatch):
    engine, _, _ = d65(monkeypatch)
    assert engine._collective_prefill_host_capacity_ok(
        vote_context(host_view=stats_view(10, 20)),
        [("a", 2 * PAGE)],
        pool_segment_pages=0,
    ) == (True, {0: (2, 10)})


def test_vote_on_one_rank_with_a_broken_snapshot_refuses_the_rows(monkeypatch):
    engine, _, events = d65(monkeypatch)
    assert engine._collective_prefill_host_capacity_ok(
        vote_context(host_view=stats_view(10, 20, fail=True)),
        [("a", PAGE)],
        pool_segment_pages=0,
    ) == (False, None)
    assert [kind for kind, _ in events] == ["exception"]


def test_vote_charges_the_segment_pages_only_with_owner_demand(monkeypatch):
    engine, _, _ = d65(monkeypatch)
    assert engine._collective_prefill_host_capacity_ok(
        vote_context(host_view=stats_view(10, 20)), [],
        pool_segment_pages=3,
    ) == (True, {0: (0, 10)})
    assert engine._collective_prefill_host_capacity_ok(
        vote_context(host_view=stats_view(10, 20)), [("a", 2 * PAGE)],
        kda_record_pages_per_sequence=1,
        pool_segment_pages=3,
    ) == (True, {0: (6, 10)})


def test_vote_falls_back_to_the_core_engine_host_view(monkeypatch):
    engine, _, _ = d65(monkeypatch)
    core = SimpleNamespace(host_paged_kv_worker_view=stats_view(8, 16))
    assert engine._collective_prefill_host_capacity_ok(
        vote_context(host_view=None, core_engine=core), [("a", PAGE)],
        pool_segment_pages=0,
    ) == (True, {0: (1, 8)})
    assert engine._collective_prefill_host_capacity_ok(
        vote_context(host_view=None, core_engine=None), [("a", PAGE)],
        pool_segment_pages=0,
    ) == (False, None)


def test_vote_gathers_the_reports_then_reduces_the_decision(monkeypatch):
    dist_stub, events = voting_dist([[0, 3, -1, -1, 0]])
    engine, _, _ = d65(monkeypatch, dist=dist_stub)
    assert engine._collective_prefill_host_capacity_ok(
        vote_context(world_size=2, host_view=stats_view(10, 20)),
        [("a", 2 * PAGE)],
        pool_segment_pages=0,
    ) == (True, {0: (5, 10)})
    assert [r[0] for r in events] == ["all_gather", "all_reduce"]
    assert events[0][1] == (0, 2, 10, 20, 0)
    assert events[1][1:] == ("MIN", (1, 1))


def test_vote_drops_the_rows_when_a_peer_reduced_them_away(monkeypatch):
    dist_stub, events = voting_dist([[0, 1, -1, -1, 0]], floor=(1, 0))
    engine, _, _ = d65(monkeypatch, dist=dist_stub)
    assert engine._collective_prefill_host_capacity_ok(
        vote_context(world_size=2, host_view=stats_view(10, 20)),
        [("a", PAGE)],
        pool_segment_pages=0,
    ) == (True, None)
    assert [r[0] for r in events] == ["all_gather", "all_reduce"]


def test_vote_refuses_a_multi_rank_deployment_without_a_process_group(monkeypatch):
    dist_stub, _ = voting_dist([])
    dist_stub.is_initialized = lambda: False
    engine, _, _ = d65(monkeypatch, dist=dist_stub)
    with pytest.raises(RuntimeError, match="distributed process group"):
        engine._collective_prefill_host_capacity_ok(
            vote_context(world_size=2, host_view=stats_view(10, 20)),
            [("a", PAGE)],
            pool_segment_pages=0,
        )


def test_retry_reclaims_this_node_deficit_then_rechecks_once(monkeypatch):
    engine, _, _ = d65(monkeypatch)
    seen = []
    engine._reclaim_host_prefix_pages_collective = (
        lambda ctx, page_target, *, reason:
        seen.append(("reclaim", ctx, int(page_target()), reason)) or 0
    )
    engine._collective_prefill_host_capacity_ok = (
        lambda ctx, requests, *args, **kwargs:
        seen.append(("recheck", ctx, requests, kwargs)) or (True, None)
    )
    ctx = vote_context(rank=2, world_size=4)
    assert engine._retry_prefill_host_capacity_after_reclaim(
        ctx, [("a", PAGE)], {1: (9, 4)},
        kda_record_pages_per_sequence=5,
        pool_segment_pages=7,
    ) is True
    assert [r[0] for r in seen] == ["reclaim", "recheck"]
    assert seen[0][1] is ctx and seen[1][1] is ctx
    assert seen[0][2] == 5
    assert seen[0][3] == "host_reserve"
    assert seen[1][3] == {
        "kda_record_pages_per_sequence": 5,
        "pool_segment_pages": 7,
    }


def test_retry_returns_the_second_verdict_unchanged(monkeypatch):
    engine, _, _ = d65(monkeypatch)
    engine._reclaim_host_prefix_pages_collective = (
        lambda ctx, page_target, *, reason: 0
    )
    engine._collective_prefill_host_capacity_ok = (
        lambda ctx, requests, **kwargs: (False, {0: (9, 1)})
    )
    assert engine._retry_prefill_host_capacity_after_reclaim(
        vote_context(), [("a", PAGE)], {0: (9, 1)},
        pool_segment_pages=0,
    ) is False


def destroy_manager(events):
    return SimpleNamespace(
        reset_allocations=lambda: events.append("reset_allocations"),
        destroy=lambda empty_cuda_cache: events.append(
            ("destroy", empty_cuda_cache)
        ),
    )


class _Residency:
    def __init__(self, events):
        self._events = events

    def drop_all(self):
        self._events.append("drop_all")


def destroy_seq(*, status, pages=2, initial=True):
    seq = SimpleNamespace(
        uuid="abcdefgh0", global_idx=3, status=status,
        gpu_pages_allocated=pages, had_initial_gpu_reservation=initial,
        current_context_length=10, decoded_length=1,
    )
    seq.reset_gpu_allocation = lambda: setattr(seq, "reset", True)
    return seq


def test_destroy_without_a_pool_returns_before_touching_anything(monkeypatch):
    events = []
    resident = _Residency(events)
    engine, state, _ = d65(monkeypatch, kv_state=KVCapacityState(gpu_residency_set=resident))
    state.update_gpu_pool_state(manager=None)
    assert engine._destroy_gpu_paged_kv_cache(rank=0, pool=None) is None
    assert events == []


@pytest.mark.parametrize("keep_buffers,expected", [
    (False, [("destroy", True), "drop_all"]),
    (True, ["reset_allocations", "drop_all"]),
])
def test_destroy_keeps_or_drops_the_buffers_then_clears_residency(
    monkeypatch, keep_buffers, expected,
):
    events = []
    resident = _Residency(events)
    engine, state, _ = d65(monkeypatch, kv_state=KVCapacityState(gpu_residency_set=resident))
    state.update_gpu_pool_state(manager=destroy_manager(events))
    engine._destroy_gpu_paged_kv_cache(
        rank=0, pool=None, empty_cuda_cache=True, keep_buffers=keep_buffers,
    )
    assert events == expected


def test_destroy_resets_only_the_sequences_that_are_not_completed(monkeypatch):
    events = []
    resident = _Residency(events)
    engine, state, log_events = d65(monkeypatch, kv_state=KVCapacityState(gpu_residency_set=resident))
    state.update_gpu_pool_state(manager=destroy_manager(events))
    live = destroy_seq(status=SequenceStatus.IN_DECODE)
    done = destroy_seq(status=SequenceStatus.COMPLETED)
    idle = destroy_seq(status=SequenceStatus.PREFILLED, pages=0, initial=False)
    engine._destroy_gpu_paged_kv_cache(rank=0, pool=[live, done, idle])
    assert getattr(live, "reset", False) is True
    assert getattr(done, "reset", False) is False
    assert getattr(idle, "reset", False) is False
    assert events == [("destroy", False), "drop_all"]
    assert [kind for kind, _ in log_events] == ["info"]


def test_destroy_reads_live_rebound_pool_handle_from_kv_state(monkeypatch):
    events = []
    resident = _Residency(events)
    engine, state, _ = d65(monkeypatch, kv_state=KVCapacityState(gpu_residency_set=resident))
    first = SimpleNamespace(destroy=lambda empty_cuda_cache: events.append("first"))
    second = SimpleNamespace(destroy=lambda empty_cuda_cache: events.append("second"))
    state.update_gpu_pool_state(manager=first)
    engine._destroy_gpu_paged_kv_cache(rank=0, pool=None)
    state.update_gpu_pool_state(manager=second)
    engine._destroy_gpu_paged_kv_cache(rank=0, pool=None)
    assert events == ["first", "drop_all", "second", "drop_all"]


def plan_context(sequences, *, prefix_states=None, prefix_cache=False):
    return DecodePhaseContext(
        facts=RankFacts(
            rank=0, world_size=1, local_rank=0, local_world_size=1,
            rank_ctx=SimpleNamespace(node_id=0), attn_tp_size=1, device="cpu",
            page_size=PAGE,
            enable_prefix_cache=prefix_cache,
            enable_host_kv_eviction=False, host_kv_chunk_size=1,
        ),
        sched=SchedulingState(
            pool=SimpleNamespace(get_sequence=sequences.get),
            seq_table=None, trajectories=None,
            prefix=SimpleNamespace(
                prefix_sequence_states=prefix_states or {}
            ),
        ),
        gpu_kv=None, host_view=None, core_engine=None, gpu_resident=None,
        prefix_coordinator=None, prefix_runtime=None, chunk_sizer=None,
    )


def plan_seq(uuid, *, global_idx=0, prompt=128, budget=256):
    return SimpleNamespace(
        uuid=uuid, global_idx=global_idx, prompt_length=prompt,
        kv_token_budget=budget, PAGE_SIZE=PAGE,
    )


def test_plan_refuses_a_uuid_the_pool_does_not_hold(monkeypatch):
    engine, _, _ = d65(monkeypatch)
    engine._get_effective_chunk_size = lambda ctx: 4 * PAGE
    with pytest.raises(RuntimeError, match="references unknown q9"):
        engine._prefill_host_reservation_plan(
            plan_context({}), ["q9"], _owns_host_kv=lambda seq: True,
        )


def test_plan_takes_the_chunk_size_from_its_sibling_once(monkeypatch):
    engine, _, _ = d65(monkeypatch)
    asked = []
    engine._get_effective_chunk_size = (
        lambda ctx: asked.append(ctx) or 4 * PAGE
    )
    ctx = plan_context({"q0": plan_seq("q0")})
    engine._prefill_host_reservation_plan(
        ctx, ["q0"], _owns_host_kv=lambda seq: True,
    )
    assert asked == [ctx]


def test_plan_lists_an_owner_request_only_for_an_owned_sequence(monkeypatch):
    engine, _, _ = d65(monkeypatch)
    engine._get_effective_chunk_size = lambda ctx: 4 * PAGE
    sequences = {"q0": plan_seq("q0", global_idx=0),
                 "q1": plan_seq("q1", global_idx=1)}
    owners = []
    reservations, owner_requests = engine._prefill_host_reservation_plan(
        plan_context(sequences), ["q0", "q1"],
        _owns_host_kv=lambda seq: owners.append(seq) or seq.uuid == "q0",
    )
    assert set(reservations) == {"q0", "q1"}
    assert [uuid for uuid, _ in owner_requests] == ["q0"]
    assert owner_requests[0][1] == reservations["q0"][1]
    assert [seq.uuid for seq in owners] == ["q0", "q1"]


def test_plan_charges_the_owner_only_the_private_remainder_of_a_hit(monkeypatch):
    engine, _, _ = d65(monkeypatch)
    engine._get_effective_chunk_size = lambda ctx: 4 * PAGE
    seq = plan_seq("q0", global_idx=5)
    ctx = plan_context(
        {"q0": seq},
        prefix_states={5: SimpleNamespace(attached_tokens=2 * PAGE)},
        prefix_cache=True,
    )
    reservations, owner_requests = engine._prefill_host_reservation_plan(
        ctx, ["q0"], _owns_host_kv=lambda s: True,
    )
    chain_pages, chain_tokens = reservations["q0"]
    assert owner_requests == [("q0", (chain_pages - 2) * PAGE)]
    assert chain_tokens == chain_pages * PAGE
    off = plan_context(
        {"q0": seq},
        prefix_states={5: SimpleNamespace(attached_tokens=2 * PAGE)},
        prefix_cache=False,
    )
    assert engine._prefill_host_reservation_plan(
        off, ["q0"], _owns_host_kv=lambda s: True,
    )[1] == [("q0", chain_tokens)]


def hold_context(sequences, rows, *, gpu_mgr=None, resident=None, rank=0):
    return DecodePhaseContext(
        facts=RankFacts(
            rank=rank, world_size=2, local_rank=0, local_world_size=2,
            rank_ctx=SimpleNamespace(node_id=0), attn_tp_size=1, device="cpu",
            page_size=PAGE, enable_prefix_cache=False,
            enable_host_kv_eviction=False, host_kv_chunk_size=1,
        ),
        sched=SchedulingState(
            pool=SimpleNamespace(
                get_sequence=sequences.get,
                apply=lambda plan: (),
            ),
            seq_table=SimpleNamespace(uuid_to_local=rows),
            trajectories=None,
        ),
        gpu_kv=gpu_mgr, host_view=None, core_engine=None,
        gpu_resident=resident, prefix_coordinator=None, prefix_runtime=None,
        chunk_sizer=None,
    )


def hold_seq(events, uuid, global_idx):
    seq = SimpleNamespace(uuid=uuid, global_idx=global_idx)
    seq.release_gpu_pages = lambda: events.append(("release", uuid))
    seq.log_event = lambda event, rank, note: events.append(("log", uuid, note))
    return seq


def hold_manager(events, tracked):
    return SimpleNamespace(
        _sequences=tracked,
        free_pages_for_sequences=lambda ids: events.append(("free", list(ids))),
    )


class _HoldResidency:
    def __init__(self, events):
        self._events = events

    def drop(self, uuid):
        self._events.append(("drop", uuid))


def test_hold_of_nothing_never_syncs_and_never_barriers(monkeypatch):
    engine, _, events = d65(monkeypatch, dist=SimpleNamespace(
        barrier=lambda: events.append("barrier")
    ))
    assert engine._put_sequences_on_hold(
        hold_context({}, {}), [],
        _sync_sequence_metadata=lambda uuids: events.append("sync"),
    ) is None
    assert events == []


def test_hold_syncs_then_frees_then_transitions_then_barriers(monkeypatch):
    engine, _, events = d65(monkeypatch, dist=SimpleNamespace(
        barrier=lambda: events.append("barrier")
    ))
    sequences = {
        "u0": hold_seq(events, "u0", 17),
        "u1": hold_seq(events, "u1", 18),
    }
    ctx = hold_context(
        sequences, {"u0": 3, "u1": 4},
        gpu_mgr=hold_manager(events, {17: object()}),
        resident=_HoldResidency(events),
    )
    plans = []
    ctx.sched.pool.apply = lambda plan: plans.append(plan) or ()
    engine._put_sequences_on_hold(
        ctx, ["u0", "u1"],
        _sync_sequence_metadata=lambda uuids: events.append(("sync", list(uuids))),
    )
    assert events[0] == ("info", ("[WATERMARK] Putting 2 sequences ON_HOLD",))
    assert events[1] == ("sync", ["u0", "u1"])
    assert events[2] == ("free", [17])
    assert events[3][0] == "debug"
    assert events[4:6] == [("drop", "u0"), ("drop", "u1")]
    assert events[6:10] == [
        ("release", "u0"), ("log", "u0", "trigger=watermark"),
        ("release", "u1"), ("log", "u1", "trigger=watermark"),
    ]
    assert events[10] == "barrier"
    assert len(plans) == 1
    assert plans[0].edge is StatusEdge.CAPACITY_HOLD
    assert [(t.uuid, t.to) for t in plans[0].transitions] == [
        ("u0", SequenceStatus.ON_HOLD), ("u1", SequenceStatus.ON_HOLD),
    ]


def test_hold_without_a_gpu_pool_still_transitions_and_barriers(monkeypatch):
    engine, _, events = d65(monkeypatch, dist=SimpleNamespace(
        barrier=lambda: events.append("barrier")
    ))
    sequences = {"u0": hold_seq(events, "u0", 17)}
    ctx = hold_context(sequences, {"u0": 3}, gpu_mgr=None)
    engine._put_sequences_on_hold(
        ctx, ["u0"], _sync_sequence_metadata=lambda uuids: events.append("sync"),
    )
    assert [event for event in events if event in ("sync", "barrier")] == [
        "sync", "barrier",
    ]
    assert not [event for event in events if event[0] == "free"]


def test_hold_skips_the_residency_drop_for_a_row_outside_the_local_table(monkeypatch):
    engine, _, events = d65(monkeypatch, dist=SimpleNamespace(
        barrier=lambda: events.append("barrier")
    ))
    sequences = {"u0": hold_seq(events, "u0", 17)}
    ctx = hold_context(
        sequences, {}, gpu_mgr=hold_manager(events, {17: object()}),
        resident=_HoldResidency(events),
    )
    engine._put_sequences_on_hold(
        ctx, ["u0"], _sync_sequence_metadata=lambda uuids: None,
    )
    assert not [event for event in events if event[0] in ("free", "drop")]
    assert "barrier" in events


def load_new_context(sequences, rows, *, by_status=(), gpu_mgr=None):
    uuid_to_local = dict(rows)
    return DecodePhaseContext(
        facts=RankFacts(
            rank=0, world_size=1, local_rank=0, local_world_size=1,
            rank_ctx=SimpleNamespace(node_id=0), attn_tp_size=1, device="cpu",
            page_size=PAGE, enable_prefix_cache=False,
            enable_host_kv_eviction=False, host_kv_chunk_size=1,
        ),
        sched=SchedulingState(
            pool=SimpleNamespace(
                get_sequence=sequences.get,
                get_sequences_by_status=lambda status: list(
                    dict(by_status).get(status, [])
                ),
            ),
            seq_table=SimpleNamespace(
                uuid_to_local=uuid_to_local,
                local_to_uuid={v: k for k, v in uuid_to_local.items()},
            ),
            trajectories=None,
        ),
        gpu_kv=gpu_mgr, host_view=None, core_engine=None, gpu_resident=None,
        prefix_coordinator=None, prefix_runtime=None, chunk_sizer=None,
    )


def test_load_new_without_a_new_uuid_returns_the_batch_untouched(monkeypatch):
    engine, _, events = d65(monkeypatch)
    stamped = []
    engine._allocate_gpu_kv_for_decode = lambda *a, **k: (
        events.append("allocate") or True
    )
    ctx = load_new_context({}, {"u0": 1}, by_status=(
        (SequenceStatus.PREFILLED, ["candidate"]),
    ))
    assert engine._try_load_new_sequences(
        ctx, ["u0"], [1],
        _assign_decode_dp_groups=lambda rows: stamped.append(list(rows)),
        _prepare_decode_batch=lambda: ["u0"],
        _update_batch_status=lambda *a: events.append("status"),
    ) == (["u0"], [1])
    assert stamped == [["candidate"]]
    assert events == []


def test_load_new_stamps_selects_votes_transitions_then_rebuilds(monkeypatch):
    engine, _, events = d65(monkeypatch)
    rebuilt = []
    gpu_mgr = SimpleNamespace(
        rebuild_page_table=lambda ids: rebuilt.append(list(ids))
    )
    sequences = {
        "u0": SimpleNamespace(uuid="u0", global_idx=10),
        "u1": SimpleNamespace(uuid="u1", global_idx=11),
    }
    ctx = load_new_context(
        sequences, {"u0": 1, "u1": 2},
        by_status=((SequenceStatus.ON_HOLD, ["cand"]),), gpu_mgr=gpu_mgr,
    )
    engine._allocate_gpu_kv_for_decode = (
        lambda c, rows, load_from_host, collective_preflight: events.append(
            ("allocate", c is ctx, list(rows), load_from_host,
             collective_preflight)
        ) or True
    )
    assert engine._try_load_new_sequences(
        ctx, ["u0"], [1],
        _assign_decode_dp_groups=lambda rows: events.append(
            ("stamp", list(rows))
        ),
        _prepare_decode_batch=lambda: ["u0", "u1"],
        _update_batch_status=lambda uuids, status, edge: events.append(
            ("status", list(uuids), status, edge)
        ),
    ) == (["u0", "u1"], [1, 2])
    assert [r[0] for r in events[:4]] == [
        "stamp", "stamp", "allocate", "status",
    ]
    assert events[2] == ("allocate", True, [2], True, True)
    assert events[3][1:] == (["u1"], SequenceStatus.IN_DECODE,
                             StatusEdge.DECODE_ENTRY)
    assert rebuilt == [[10, 11]]


def test_load_new_raises_when_the_collective_preflight_refuses(monkeypatch):
    engine, _, events = d65(monkeypatch)
    sequences = {"u1": SimpleNamespace(uuid="u1", global_idx=11)}
    ctx = load_new_context(sequences, {"u1": 2})
    engine._allocate_gpu_kv_for_decode = lambda *a, **k: False
    with pytest.raises(RuntimeError, match="collective GPU KV load preflight"):
        engine._try_load_new_sequences(
            ctx, [], [],
            _assign_decode_dp_groups=lambda rows: None,
            _prepare_decode_batch=lambda: ["u1"],
            _update_batch_status=lambda *a: events.append("status"),
        )
    assert events == []


# --------------------------------------------------------------------------- #
#  rebuild_page_table_for_batch
# --------------------------------------------------------------------------- #


def test_rebuild_page_table_for_batch_covers_empty_filter_and_rebuild(monkeypatch):
    events = []
    _patch_dependencies(monkeypatch, {
        "logging": SimpleNamespace(error=lambda msg: events.append(("error", msg))),
    })
    table = SimpleNamespace(
        local_to_uuid={0: "u0", 1: "u1"},
        uuid_to_local={"u0": 0, "u1": 1},
    )
    engine = KVCapacityEngine(KVCapacityState(), seq_table=table)
    sequences = {
        "u0": SimpleNamespace(global_idx=10),
        "u1": SimpleNamespace(global_idx=20),
    }
    gb = SimpleNamespace(get_sequence=sequences.get)
    ps = SimpleNamespace(bind_step=lambda w, cur_batch: events.append(("bind", list(cur_batch))))
    attn = object()

    # None / uninitialized manager binds empty batch and returns.
    engine.rebuild_page_table_for_batch(
        [0], None, rank=0, global_batch=gb, phase_state=ps, attn_wrapper=attn,
    )
    assert events == [("bind", [])]
    events.clear()

    gpu_mgr = SimpleNamespace(
        is_initialized=True,
        _sequences={10: object()},
        clear_page_table=lambda: events.append("clear"),
        rebuild_page_table=lambda ids: events.append(("rebuild", list(ids))),
    )
    # Empty batch clears page table and binds empty batch.
    engine.rebuild_page_table_for_batch(
        [], gpu_mgr, rank=0, global_batch=gb, phase_state=ps, attn_wrapper=attn,
    )
    assert events == [("bind", []), "clear"]
    events.clear()

    # Filters unallocated global_idx=20, logs error, rebuilds with [10].
    engine.rebuild_page_table_for_batch(
        [0, 1], gpu_mgr, rank=0, global_batch=gb, phase_state=ps, attn_wrapper=attn,
    )
    assert events[0][0] == "error"
    assert events[1:] == [("rebuild", [10]), ("bind", [10])]
    events.clear()

    # All filtered out -> clears page table.
    engine.rebuild_page_table_for_batch(
        [1], gpu_mgr, rank=0, global_batch=gb, phase_state=ps, attn_wrapper=attn,
    )
    assert events[0][0] == "error"
    assert events[1:] == [("bind", []), "clear"]


def test_hold_delegator_injects_its_collaborators(monkeypatch):
    from unittest.mock import Mock

    from batchgen.worker import decode_engine
    from tests.worker.test_decode_round_deps import make_deps
    deps = make_deps(
        kv_engine=Mock(), kv_state=Mock(host_kv_page_stats=None),
        decode_state=Mock(cumulative_decode_iterations=0, cumulative_decode_boundaries=0),
        async_dma=Mock(require_retired_offloads=lambda **kw: 0),
    )
    decode_engine.decide_after_page_boundary(
        deps, watermark_triggered=True, timing=None, decode_uuids=["u0"], batch=[0],
        pending_async_task=None, pending_load_uuids=[], pending_load_local=[],
        pending_load_global=[], gpu_manager=None, force_host_boundary=False,
        new_tokens=None, global_batch_size=1,
    )
    hold = deps.kv_engine._put_sequences_on_hold
    hold.assert_called_once()
    assert hold.call_args.args == (deps.phase_ctx, ["u0"])
    sync = hold.call_args.kwargs["_sync_sequence_metadata"]
    sync_metadata = Mock()
    monkeypatch.setattr(decode_engine, "sync_decode_sequence_metadata", sync_metadata)
    deadline, shutdown = Mock(), Mock()
    sync(["u0"], deadline_check=deadline, shutdown_probe=shutdown)
    sync_metadata.assert_called_once_with(deps, ["u0"], deadline_check=deadline, shutdown_probe=shutdown)
