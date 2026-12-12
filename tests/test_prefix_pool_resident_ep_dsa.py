"""Unit tests for core prefix-pool enablement for resident-EP and sparse-aux DSA models."""

from __future__ import annotations

import importlib
import logging
import sys
import types
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch


def _install_native_loader_stub() -> None:
    if "batchgen.native_loader" in sys.modules:
        return
    try:
        importlib.import_module("batchgen.native_loader")
    except (ImportError, RuntimeError) as exc:
        logging.warning("Installing CPU test stub for batchgen.native_loader: %s", exc)
        stub = types.ModuleType("batchgen.native_loader")
        stub.core_engine = SimpleNamespace()
        sys.modules["batchgen.native_loader"] = stub


_install_native_loader_stub()

from batchgen.prefix_reuse.config import (
    PrefixKVGroupSemantic,
    build_prefix_cache_runtime_config,
    prefix_reuse_requires_prefill_pool,
    require_prefix_cache_model_support,
)
from batchgen.worker.prefill_engine import (
    PrefillDeploymentConfig,
    PrefillEngine,
)
from batchgen.worker.prefill_state import PrefillRuntimeState
from batchgen.worker.prefix_reuse_state import PrefixReuseState
from batchgen.worker.rank_context import RankContext
from batchgen.worker.sequence_table import SequenceTable


def _dummy_host_kv_cfg(num_layers: int, k_head_dim: int, elem_bytes: int, page_size: int = 64):
    return SimpleNamespace(
        num_layers=num_layers,
        num_pages=1024,
        sequence_table_capacity=1024,
        page_size_tokens=page_size,
        num_k_heads=1,
        k_head_dim=k_head_dim,
        k_element_size_bytes=elem_bytes,
        num_v_heads=0,
        v_head_dim=0,
        v_element_size_bytes=0,
    )


def test_hy4_prefix_cache_config_dual_region_pool_only():
    model_type = require_prefix_cache_model_support("hy4-a49b")
    assert model_type == "hy_v4_vl"
    assert prefix_reuse_requires_prefill_pool(model_type) is True

    primary = _dummy_host_kv_cfg(num_layers=78, k_head_dim=576, elem_bytes=2)
    aux = _dummy_host_kv_cfg(num_layers=21, k_head_dim=132, elem_bytes=1)
    runtime = build_prefix_cache_runtime_config(
        model_name="hy4-a49b",
        kv_dtype="bfloat16",
        host_kv_config=primary,
        aux_host_kv_config=aux,
    )
    assert [spec.semantic for spec in runtime.group_specs] == [
        PrefixKVGroupSemantic.MLA_LATENT,
        PrefixKVGroupSemantic.DSA_INDEXER_KEYS,
    ]
    assert [spec.raw_page_tokens for spec in runtime.group_specs] == [64, 64]


def test_prefill_prefix_pool_enabled_allows_resident_ep_when_group_safe():
    engine_config = SimpleNamespace(
        Module_Batching_Config=SimpleNamespace(prefill_prefix_pool_workspace_bytes=1024)
    )
    prefix_runtime = SimpleNamespace(
        group_specs=(
            SimpleNamespace(semantic=PrefixKVGroupSemantic.MLA_LATENT),
            SimpleNamespace(semantic=PrefixKVGroupSemantic.DSA_INDEXER_KEYS),
        )
    )
    prefix_reuse = PrefixReuseState()
    prefix_reuse.update_prefix_cache_state(runtime_config=prefix_runtime)
    cfg = PrefillDeploymentConfig(enable_prefix_cache=True, prefix_integrity=False)

    pm_ok = SimpleNamespace(
        prefill_uses_resident_ep=lambda: True,
        supports_resident_ep_pool_prefill=lambda: True,
        supports_group_pool_prefill=lambda: True,
    )
    engine = PrefillEngine(
        config=cfg,
        prefix_reuse=prefix_reuse,
        engine_config=engine_config,
        parallel_manager=pm_ok,
    )
    assert engine._prefill_prefix_pool_enabled(attn_group_size=8) is True

    pm_not_group_safe = SimpleNamespace(
        prefill_uses_resident_ep=lambda: True,
        supports_resident_ep_pool_prefill=lambda: True,
        supports_group_pool_prefill=lambda: False,
    )
    engine.bind_runtime(parallel_manager=pm_not_group_safe)
    with pytest.raises(RuntimeError, match="group-safe pool prefill"):
        engine._prefill_prefix_pool_enabled(attn_group_size=8)

    # Without supports_resident_ep_pool_prefill, resident-EP stays refused even if group-safe.
    pm_no_ep = SimpleNamespace(
        prefill_uses_resident_ep=lambda: True,
        supports_group_pool_prefill=lambda: True,
    )
    engine.bind_runtime(parallel_manager=pm_no_ep)
    with pytest.raises(RuntimeError, match="joins cross-rank collectives"):
        engine._prefill_prefix_pool_enabled(attn_group_size=8)


def test_materialized_segment_loader_accepts_sparse_aux_layer_count():
    engine = PrefillEngine(
        config=PrefillDeploymentConfig(
            huggingface_ckpt_name="hy4-a49b",
            torch_device=torch.device("cpu"),
        ),
        rank_ctx=RankContext(
            rank=0, world_size=1, local_rank=0, local_world_size=1, decode_group_size=1
        ),
    )
    primary_geom = SimpleNamespace(
        num_layers=78,
        num_k_heads=1,
        k_head_dim=576,
        kv_dtype=torch.bfloat16,
    )
    aux_geom = SimpleNamespace(
        num_layers=21,
        num_k_heads=1,
        k_head_dim=132,
        kv_dtype=torch.float8_e4m3fn,
    )
    # 21 full-indexer layers mapped to dense rows 0..20.
    indexer_row = {layer_idx: row for row, layer_idx in enumerate([0, 1] + list(range(5, 78, 4)))}
    wave = SimpleNamespace(
        materialized=(SimpleNamespace(segment_id=1),),
        page_tokens=64,
        pool=SimpleNamespace(indexer_row=indexer_row),
    )

    class _FakeLoader:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.slab_pages = 2
            self.staging_bytes = 1024

    kv_cfg_mod = types.ModuleType("batchgen.kv_cache.host_kv_mananger_config")
    kv_cfg_mod.build_gpu_kv_config = lambda *a, **kw: primary_geom
    kv_cfg_mod.build_gpu_kv_config_aux = lambda *a, **kw: aux_geom
    pool_mat_mod = types.ModuleType("batchgen.prefix_reuse.pool_materialize")
    pool_mat_mod.DEFAULT_SLAB_BYTES = 1024 * 1024
    pool_mat_mod.MaterializedSegmentLoader = _FakeLoader
    pool_mat_mod.PageSplitIndexKeyLoader = _FakeLoader

    with patch.dict(
        sys.modules,
        {
            "batchgen.kv_cache.host_kv_mananger_config": kv_cfg_mod,
            "batchgen.prefix_reuse.pool_materialize": pool_mat_mod,
        },
    ):
        loaders = engine._materialized_segment_loader(
            wave,
            host_views_by_group=lambda: {0: object(), 1: object()},
        )
        assert sorted(loaders) == [0, 1]
        assert loaders[0].kwargs["num_layers"] == 78
        assert loaders[1].kwargs["num_layers"] == 21

        # Mismatched aux layer count must still fail loud.
        bad_aux = SimpleNamespace(**{**aux_geom.__dict__, "num_layers": 20})
        kv_cfg_mod.build_gpu_kv_config_aux = lambda *a, **kw: bad_aux
        with pytest.raises(RuntimeError, match="expected 21 pool indexer row"):
            engine._materialized_segment_loader(
                wave,
                host_views_by_group=lambda: {0: object(), 1: object()},
            )


def test_prefill_prepacked_pool_syncs_resident_ep_and_reads_constructed_pool_base():
    sync_calls = []

    chunk0 = SimpleNamespace(index=0)
    rows0 = SimpleNamespace(
        items=(SimpleNamespace(kind="tail", tokens=4),),
        input_ids=torch.tensor([1, 2, 3, 4], dtype=torch.long),
        tail_rows=torch.tensor([3], dtype=torch.long),
        tail_wave_indices=(0,),
        materialized=(),
    )

    class _FakeExecutor:
        def build(self, chunk):
            return rows0

        def finish(self, chunk):
            pass

        def close(self):
            pass

    class _FakePool:
        free_pages = 4
        num_pages = 4
        k = object()
        v = None
        indexer = object()
        kernel_dump = None

    wave = SimpleNamespace(
        uuids=("u0",),
        global_ids=(10,),
        pool=None,
        executor=_FakeExecutor(),
        materialized=(),
        probe_debug=None,
        probe_debug_read=False,
        plan=SimpleNamespace(
            chunks=(chunk0,),
            prompt_tokens=4,
            computed_tokens=4,
            segments=(),
            peak_pool_pages=1,
            threshold=2,
        ),
        segment_sids={},
        computed_segments=lambda: (),
        row_host_targets=lambda r: ([10], [0]),
    )

    prefill_state = PrefillRuntimeState()
    # Stale pre-construction baseline (0, 0, 0) must be superseded by _construct's return.
    prefill_state.update_pool_state(pool_wave=wave, pool_base=(0, 0, 0))

    seq = SimpleNamespace(
        prompt_length=4,
        global_idx=10,
        eos_reached=False,
        advance_one_token=lambda: None,
    )
    seq_table = SequenceTable()
    seq_table.bind("u0", 0)
    binder = SimpleNamespace(
        _bind_prefill_pool_segments=lambda w: None,
        _bind_prefill_pool_layer_state=lambda w, layout, offload_recorder=None: None,
        _install_prefill_pool_rows=lambda r, ids, starts: None,
        _drop_prefill_pool_offload_recorder=lambda: None,
        _unbind_prefill_pool_segments=lambda: None,
    )
    engine = PrefillEngine(
        prefill_state=prefill_state,
        seq_table=seq_table,
        rank_ctx=RankContext(
            rank=0, world_size=32, local_rank=0, local_world_size=8, decode_group_size=1
        ),
        engine_config=SimpleNamespace(
            Module_Batching_Config=SimpleNamespace(
                prefill_prefix_pool_workspace_bytes=8 * 1024**3
            )
        ),
        global_batch=SimpleNamespace(get_sequence=lambda u: seq),
        parallel_manager=SimpleNamespace(prefill_uses_resident_ep=lambda: True),
        weight_passes=SimpleNamespace(begin=lambda **kw: None, end=lambda: None),
        model_binder=binder,
    )

    def _construct(w, **kw):
        w.pool = _FakePool()
        base = (80 * 1024**3, 80 * 1024**3, 0)
        prefill_state.update_pool_state(pool_base=base)
        return base

    with (
        patch.object(engine, "_construct_prefill_pool", side_effect=_construct),
        patch.object(engine, "_prefill_model_pass", return_value=torch.zeros((1, 8))),
        patch("torch.cuda.mem_get_info", return_value=(10 * 1024**3, 95 * 1024**3)),
        patch("torch.cuda.memory_reserved", return_value=82 * 1024**3),
        patch("torch.cuda.max_memory_reserved", return_value=82 * 1024**3),
        patch("torch.cuda.max_memory_allocated", return_value=81 * 1024**3),
        patch("torch.cuda.empty_cache"),
        patch(
            "batchgen.prefix_reuse.wave_plan.prefill_plan_work",
            return_value=SimpleNamespace(
                prompt_tokens=4, computed_tokens=4, skipped_tokens=0,
                peak_pool_pages=1, segments=0, full_attention_pairs=16, item_rows=1,
            ),
        ),
    ):
        out = engine._prefill_prepacked_pool(
            [0],
            feed_watchdog=lambda: None,
            select_tokens=lambda logits, seqs: [torch.tensor(42)],
            append_trajectory_token=lambda s, tok: None,
            should_stop_at_eos=lambda tok, s: False,
            release_recurrent_state_slots=lambda sids: None,
            sync_prefill_moe_rank_counts=lambda n, reason="": sync_calls.append((n, reason)),
        )
        assert out.tolist() == [42]
        assert sync_calls == [(4, "prefill_pool_chunk_0")]


def test_half_pool_chunk_cap_enables_64k_grouped_sharing_without_psm_layout():
    """Regression: 64K shared-prefix books (~1,000 pages) under a 2,912-page
    pool and 131K token_cap must cap chunk_tokens to half the pool so segments
    fit instead of starving to 0 shared segments."""
    from batchgen.prefix_reuse.pool import scratch_pages_bound
    from batchgen.prefix_reuse.wave_plan import (
        plan_wave_prefix_sharing,
        validate_wave_prefix_plan,
    )

    page_tokens = 64
    total_pages = 2912
    # 2 books x 4 Qs = 8 prompts of 64,064+70 tokens.
    prompts = []
    for b in range(2):
        book = [1000 + b * 100000 + i for i in range(64008)]
        for q in range(4):
            prompts.append(book + [9000000 + b * 100 + q * 10 + j for j in range(60)])

    uncapped_scratch = scratch_pages_bound(131072, max(map(len, prompts)), len(prompts), page_tokens)
    uncapped_plan = plan_wave_prefix_sharing(
        prompts,
        block_tokens=page_tokens,
        pool_pages=total_pages - uncapped_scratch,
        chunk_tokens=131072,
        same_chunk_ancestors=True,
    )
    assert len(uncapped_plan.segments) == 0

    capped_chunk = min(131072, max(0, (total_pages - len(prompts)) // 2) * page_tokens)
    capped_scratch = scratch_pages_bound(capped_chunk, max(map(len, prompts)), len(prompts), page_tokens)
    capped_plan = plan_wave_prefix_sharing(
        prompts,
        block_tokens=page_tokens,
        pool_pages=total_pages - capped_scratch,
        chunk_tokens=capped_chunk,
        same_chunk_ancestors=True,
    )
    validate_wave_prefix_plan(capped_plan, prompts)
    assert len(capped_plan.segments) == 2
    assert capped_plan.saved_tokens >= 6 * 64000
