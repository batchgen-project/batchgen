import os
import sys
import uuid
from dataclasses import replace

import pytest

if sys.platform != "linux":
    pytest.skip("host paged KV backend is Linux-only", allow_module_level=True)

from batchgen.runtime.native_loader import core_engine as bg
from batchgen.prefix_reuse.commit import (
    build_prefix_commit_request,
    collect_group_pages_for_commit,
    release_evicted_prefix_pages,
    retain_inserted_prefix_pages,
)
from batchgen.prefix_reuse.config import (
    build_prefix_cache_runtime_config,
    create_host_prefix_cache_coordinator,
)
from batchgen.prefix_reuse.prefill import lookup_prefix_cache_for_prefill


def setup_module():
    from batchgen.worker.engine.composition_root import ensure_kv_catalog_initialized

    ensure_kv_catalog_initialized()


def _host_config(shm_name: str):
    config = bg.HostPagedKVConfig()
    config.shm_name = shm_name
    config.num_layers = 1
    config.num_pages = 16
    config.page_size_tokens = 4
    config.num_k_heads = 1
    config.k_head_dim = 8
    config.num_v_heads = 1
    config.v_head_dim = 8
    config.k_element_size_bytes = 2
    config.v_element_size_bytes = 2
    config.sequence_table_capacity = 16
    return config


def test_python_runtime_commit_attach_and_evict_round_trip():
    host_shm = f"/prefix_runtime_host_{uuid.uuid4().hex}"
    host_config = _host_config(host_shm)
    runtime = build_prefix_cache_runtime_config(
        model_name="openai/gpt-oss-120b",
        kv_dtype="bfloat16",
        host_kv_config=host_config,
    )
    host = bg.DefaultHostPagedKVWorkerView(host_config)
    owner = None
    worker = None
    try:
        host.initialize(0, True)
        owner = create_host_prefix_cache_coordinator(
            core_engine_module=bg,
            runtime_config=runtime,
            create_region=True,
        )
        # Attachers reach the owner's anonymous region through its memfd
        # identity, exactly as a spawned worker does in serving.
        worker = create_host_prefix_cache_coordinator(
            core_engine_module=bg,
            runtime_config=replace(
                runtime,
                memfd_creator_pid=os.getpid(),
                memfd_fd=owner.memfd_fd(),
            ),
            create_region=False,
        )

        source_sequence = 101
        tokens = list(range(12))
        host.register_sequences([source_sequence])
        host.allocate_pages_for_sequences([(source_sequence, len(tokens))])
        pages = collect_group_pages_for_commit(
            worker_views_by_group={0: host},
            sequence_id=source_sequence,
            commit_tokens=len(tokens),
            raw_page_tokens_by_group={0: 4},
        )
        request = build_prefix_commit_request(
            namespace_digest=runtime.namespace_digest,
            token_ids=tokens,
            publish_boundary_tokens=runtime.publish_boundary_tokens,
            pages_by_group=pages,
        )
        assert request is not None
        result = request.commit(worker)
        retained = retain_inserted_prefix_pages(
            commit_result=result,
            request=request,
            worker_views_by_group={0: host},
            sequence_id=source_sequence,
        )
        assert retained == {0: pages[0]}

        eviction = owner.clear_unprotected()
        assert release_evicted_prefix_pages(
            eviction_result=eviction,
            worker_views_by_group={0: host},
        ) == {}
        assert host.get_stats().num_used_pages == 3
        assert result.active_attachment_handle != 0

        host.release_sequence_pages([source_sequence])
        assert host.get_stats().num_used_pages == 3

        lookup = lookup_prefix_cache_for_prefill(
            coordinator=worker,
            namespace_digest=runtime.namespace_digest,
            prompt_token_ids=[tokens],
            page_size_tokens=4,
        )
        target_sequence = 202
        host.register_sequences([target_sequence])
        shared_pages = [
            int(page.page_id)
            for page in lookup.lookup_results[0].materialization_spans[0].pages
        ]
        host.attach_shared_prefix_pages(target_sequence, shared_pages)
        private_pages = host.allocate_pages_for_sequences(
            [(target_sequence, 4)]
        )[0]
        assert host.build_page_table([target_sequence]) == [
            shared_pages + private_pages
        ]

        host.release_sequence_pages([target_sequence])
        worker.release_attachment(
            lookup.lookup_results[0].attachment_handle
        )
        assert host.get_stats().num_used_pages == 3

        eviction = owner.clear_unprotected()
        assert release_evicted_prefix_pages(
            eviction_result=eviction,
            worker_views_by_group={0: host},
        ) == {}

        worker.release_attachment(result.active_attachment_handle)

        eviction = owner.clear_unprotected()
        released = release_evicted_prefix_pages(
            eviction_result=eviction,
            worker_views_by_group={0: host},
        )
        assert released == {0: 3}
        assert host.get_stats().num_used_pages == 0
    finally:
        worker = None
        owner = None
        try:
            host.shutdown()
        except Exception:
            pass
        del host
        # Anonymous memfd regions: dropping the references is the cleanup.


def test_cohort_reconcile_reclaims_pinned_prefix_pages_after_worker_crash():
    host_shm = f"/prefix_reconcile_host_{uuid.uuid4().hex}"
    host_config = _host_config(host_shm)
    runtime = build_prefix_cache_runtime_config(
        model_name="openai/gpt-oss-120b",
        kv_dtype="bfloat16",
        host_kv_config=host_config,
    )
    host_manager = bg.DefaultHostPagedKVManager(host_config)
    owner = None
    worker_view = None
    worker_coord = None
    worker_view2 = None
    worker_coord2 = None
    try:
        host_manager.initialize(True)
        host_memfd = host_manager.memfd_fd()
        owner = create_host_prefix_cache_coordinator(
            core_engine_module=bg,
            runtime_config=runtime,
            create_region=True,
        )
        prefix_memfd = owner.memfd_fd()

        # Cohort 1 attaches to server-owned memfds, commits+retains prefix
        # pages with protect_active=True and an active load, then dies without
        # releasing any attachment handle.
        attach_host_cfg = _host_config(host_shm)
        attach_host_cfg.memfd_creator_pid = os.getpid()
        attach_host_cfg.memfd_fd = host_memfd
        worker_view = bg.DefaultHostPagedKVWorkerView(attach_host_cfg)
        worker_view.initialize(0, False)
        worker_coord = create_host_prefix_cache_coordinator(
            core_engine_module=bg,
            runtime_config=replace(
                runtime,
                memfd_creator_pid=os.getpid(),
                memfd_fd=prefix_memfd,
            ),
            create_region=False,
        )

        tokens = list(range(12))
        worker_view.register_sequences([101])
        allocated = worker_view.allocate_pages_for_sequences([(101, len(tokens))])[0]
        assert allocated == [0, 1, 2]
        pages = collect_group_pages_for_commit(
            worker_views_by_group={0: worker_view},
            sequence_id=101,
            commit_tokens=len(tokens),
            raw_page_tokens_by_group={0: 4},
        )
        request = build_prefix_commit_request(
            namespace_digest=runtime.namespace_digest,
            token_ids=tokens,
            publish_boundary_tokens=runtime.publish_boundary_tokens,
            pages_by_group=pages,
        )
        assert request is not None
        commit_res = request.commit(worker_coord)
        retain_inserted_prefix_pages(
            commit_result=commit_res,
            request=request,
            worker_views_by_group={0: worker_view},
            sequence_id=101,
        )
        worker_coord.begin_attachment_load(commit_res.active_attachment_handle)

        # Simulate worker crash: drop cohort 1 without releasing attachments.
        worker_coord = None
        worker_view.shutdown()
        worker_view = None

        # Orphaned pins block clear_unprotected() and hold 3 resident pages.
        assert owner.clear_unprotected().evicted_nodes == 0
        assert host_manager.get_audited_stats().audit.prefix_resident_pages == 3

        # Server cohort reconcile: reset prefix coordinator, then release all.
        owner.reset()
        host_manager.release_all_sequences()

        assert owner.memfd_fd() == prefix_memfd
        assert host_manager.memfd_fd() == host_memfd
        pstats = owner.get_stats()
        assert pstats.resident_nodes == 0
        assert pstats.active_attachments == 0
        assert pstats.pending_load_entries == 0
        assert pstats.pending_load_refs == 0
        assert owner.count_releasable_pages(0) == 0

        hstats = host_manager.get_audited_stats()
        assert hstats.num_free_pages == hstats.num_total_pages == 16
        assert hstats.num_used_pages == 0
        assert hstats.audit.live_sequence_pages == 0
        assert hstats.audit.prefix_resident_pages == 0
        assert hstats.audit.page_identity_delta == 0

        # Cohort 2 attaches to the exact same memfds and uses 100% pool capacity.
        worker_view2 = bg.DefaultHostPagedKVWorkerView(attach_host_cfg)
        worker_view2.initialize(0, False)
        worker_coord2 = create_host_prefix_cache_coordinator(
            core_engine_module=bg,
            runtime_config=replace(
                runtime,
                memfd_creator_pid=os.getpid(),
                memfd_fd=prefix_memfd,
            ),
            create_region=False,
        )
        worker_view2.register_sequences([202])
        all_pages = worker_view2.allocate_pages_for_sequences(
            [(202, 16 * 4)]
        )[0]
        assert all_pages == list(range(16))
        assert worker_coord2.estimate_lookup(
            runtime.namespace_digest, tokens
        ).common_cached_tokens == 0
    finally:
        worker_coord2 = None
        worker_coord = None
        owner = None
        for view in (worker_view2, worker_view):
            if view is not None:
                try:
                    view.shutdown()
                except Exception:
                    pass
        del host_manager
