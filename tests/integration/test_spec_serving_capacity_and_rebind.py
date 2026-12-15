"""CPU regressions for scoring capacity, native admission and retained drafts."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from tests.test_gpu_page_table_stability import GPUPagedKVCacheManager, GPUPagedKVConfig
from tests.test_paged_mqa_logits_contract import _pm, _plan_kwargs
from tests.integration.test_live_serving_worker_spec_wiring import live_runtime, retire_step
from tests.integration import test_kimi_dflash2_serving_cpu as kimi_serving
from batchgen.models.spec_verify_contexts import NativePagedDraftCache, ServingVerifyContexts
from batchgen.speculative.serving_cache import ServingDraftKVCacheStore
from batchgen.worker.spec_serving_stepper import SpecServingControl
from tests.models import test_glm53_spec_seam as glm_seam

glm_model_ns = glm_seam.model_ns


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "_lazy_init", Mock(side_effect=AssertionError("CPU only")))
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def pool():
    config = GPUPagedKVConfig(
        num_layers=1, num_pages=96, page_size_tokens=64, num_k_heads=1,
        k_head_dim=132, num_v_heads=0, v_head_dim=0, kv_dtype=torch.float8_e4m3fn,
        max_model_len=32768, cuda_graph_max_slots=4,
    )
    manager = GPUPagedKVCacheManager(config=config, device="cpu")
    manager.initialize()
    return manager


@pytest.mark.parametrize("model", ["HY4-A49B", "GLM-5.3", "Kimi-K3.1"])
def test_dsa_deployment_capacity_alloc_free_order_and_visible_prefix(model):
    manager = pool()
    manager.allocate_pages_for_sequences([9, 2], [1150, 1147])
    narrow = manager.rebuild_page_table([2, 9])
    assert narrow.shape == (2, 19)  # Reproduces the former speculative input.
    blocked, _, table = manager.get_layer_kv_with_scoring_page_table(0)
    assert table.shape == (2, 512)
    pointer = table.data_ptr()
    kwargs = _plan_kwargs(batch=2, max_seqlen=32768, aux_blocked_k=blocked,
                          cache_seqlens=torch.tensor([1147, 1150], dtype=torch.int32))
    with pytest.raises(ValueError, match="page table has only"):
        _pm.plan_paged_mqa_logits(**{**kwargs, "max_pages_per_seq": narrow.shape[1]})
    _pm.plan_paged_mqa_logits(**{**kwargs, "max_pages_per_seq": table.shape[1]})
    for row, sid in enumerate((2, 9)):
        torch.testing.assert_close(table[row, :18], manager._sequences[sid].pages)
        assert (table[row, 18:] == -1).all()
    # The serving seams must supply this manager/table to the real scorers.
    if model == "Kimi-K3.1":
        state_manager = NS(prepare_decode_step=Mock(),
                           get_prepared_state_slots=lambda: torch.tensor([1, 0], dtype=torch.int32))
        contexts = ServingVerifyContexts(
            model=NS(model=NS(layers=[NS(is_linear_attn=False, layer_idx=0)])),
            model_name=model, primary=manager, auxiliary=manager, capture=Mock(), max_seqlen=32768,
            interface=NS(kda_state_manager=state_manager, checkpoint_budget_bytes=2048),
        )
        view = NS(plan=NS(batch_key=(2, 9)), state=NS(cache_seqlens=kwargs["cache_seqlens"]),
                  write_widths=torch.tensor([3, 3]), draft_k=2)
        metadata = contexts.metadata(view, torch.zeros(2, 3, dtype=torch.int64))
        torch.testing.assert_close(metadata["mla_verify_inputs"][0]["aux_page_table"], table)
    manager.extend_pages_for_sequence(2, 1214)
    with pytest.raises(RuntimeError, match="after allocation"):
        manager.get_layer_kv_with_scoring_page_table(0)
    manager.rebuild_page_table([2, 9])
    assert manager.get_layer_kv_with_scoring_page_table(0)[2].data_ptr() == pointer
    assert table[0, 18] == manager._sequences[2].pages[18]
    manager.free_pages_for_sequences([2])
    manager.allocate_pages_for_sequences([6], [67])
    manager.rebuild_page_table([9, 6])
    assert manager.page_table_slot_order == [9, 6]
    torch.testing.assert_close(table[0, :18], manager._sequences[9].pages)
    torch.testing.assert_close(table[1, :2], manager._sequences[6].pages)
    assert (table[1, 2:] == -1).all()
    manager.free_pages_for_sequences([9, 6])
    manager.clear_page_table()
    empty = manager.get_layer_kv_with_scoring_page_table(0)[2]
    assert empty.shape == (0, 512)
    assert (manager.get_cuda_graph_page_table() == -1).all()


def native_cache():
    cache = NativePagedDraftCache(model=NS(config=NS(kv_lora_rank=4, qk_rope_head_dim=2)),
                                  max_rows=4, max_tokens=32768, device="cpu")
    cache.configure_capacity(1024)
    return cache


def test_native_empty_admission_clears_table_and_preserves_collective_schedule(monkeypatch, glm_model_ns):
    cache = native_cache()
    clear = Mock(wraps=cache.manager.clear_page_table)
    monkeypatch.setattr(cache.manager, "clear_page_table", clear)
    cache.prepare_rows({}, token_budget=1024)
    clear.assert_called_once()
    assert cache.manager.page_table_slot_order == []
    assert cache.slot_indices(()).shape == (0,)
    cache.allocate(())
    assert cache.lengths(()).numel() == 0
    from batchgen.worker.engine import composition_root
    from batchgen.worker.spec_tap_store import SpecHiddenTapStore
    from tests.integration.test_live_serving_worker_spec_wiring import DevicePool
    config = glm_seam.tiny_config()
    config.intermediate_size = 16
    config.kv_lora_rank = 4
    model = glm_model_ns["Glm5ForCausalLM"](config, load_mtp_layer=True).bfloat16()
    namespace = dict(torch=torch, AttnWrapperBase=torch.nn.Module)
    glm_seam.load_classes("wrappers.py", {"GLM5AttnWrapper"}, namespace, methods={"forward_verify"})
    attention = namespace["GLM5AttnWrapper"]()
    attention.module = NS(hidden_size=config.hidden_size, indexer=None)
    model.mtp_head.self_attn = attention
    settings = composition_root.resolve_serving_spec_settings(
        model_name="GLM-5.3", algorithm="mtp", draft_path=None, num_tokens=3)
    runtime = composition_root.create_serving_spec_runtime(
        settings=settings, model=model, store=SpecHiddenTapStore((77,)),
        device="cpu", max_rows=2, max_cache_tokens=32768)
    runtime.bind_pools(primary=DevicePool(2), auxiliary=DevicePool(2), append=Mock(),
                       record_events=Mock(), max_seqlen=32768)
    clear = Mock(wraps=runtime.native_resources.manager.clear_page_table)
    monkeypatch.setattr(runtime.native_resources.manager, "clear_page_table", clear)
    calls, counts = [], []
    model.mtp_head.mlp.register_forward_hook(lambda *args: calls.append(args[2].shape))
    control = SpecServingControl(world_size=2, rank=0, tp_size=1, process_group=object(),
        max_draft_k=3, bind_counts=lambda **kw: counts.append(kw["counts"]),
        begin_forward=Mock(), end_forward=Mock())
    # Sampling mode, new rows, history width, tile rows, full batch.
    gather = Mock(side_effect=[[0, 0], [0, 2], [0, 1150], [1, 2], [0, 2]])
    monkeypatch.setattr(control, "_gather", gather)
    runtime.control = control
    runtime.bind_rows([], batch_key=(), row_epochs=(), model_context_length=32768)
    clear.assert_called_once()
    assert [call.args[0] for call in gather.call_args_list] == [0, 0, 0, 1, 0]
    assert len(calls) == 5  # Same 256-token native tiles as the nonempty peer.
    assert all(shape[0] == 0 for shape in calls)
    assert counts == [(0, 512)] * 4 + [(0, 250)]
    assert runtime.algorithm.cache.lengths(()).numel() == 0


def test_native_extension_retains_kv_cursors_and_subsets_use_identity_slots():
    cache = native_cache()
    cache.prepare_rows({8: 64, 2: 64}, token_budget=256)
    cache.allocate((8, 2))
    cache.append((8, 2), 0, torch.zeros(2, 7, 1, 6))
    manager = cache.manager
    pages = manager._sequences[8].pages.clone()
    manager.get_layer_kv_cache(78)[0][pages.long()] = 7
    cache.prepare_rows({2: 128, 8: 128, 5: 64}, token_budget=320)
    assert cache.lengths((8, 2)).tolist() == [7, 7]
    cache.bind_slots((5, 8))
    assert cache.slot_indices((5, 8)).tolist() == [2, 1]
    torch.testing.assert_close(manager._sequences[8].pages[:1], pages)
    assert (manager.get_layer_kv_cache(78)[0][pages.long()] == 7).all()
    cache.allocate((5,))
    assert cache.lengths((5, 2)).tolist() == [0, 7]
    with pytest.raises(ValueError, match="token budget"):
        cache.prepare_rows({2: 64, 8: 64, 5: 64}, token_budget=192)
    cache.evict((2, 8, 5))
    cache.prepare_rows({})
    assert manager.page_table_slot_order == []


@pytest.mark.parametrize("algorithm", ["eagle3", "dflash"])
def test_page_extension_rebind_preserves_draft_history_and_primes_only_resumed(tmp_path, monkeypatch, algorithm):
    worker, scheduler, seqs, store, runtime, pool, host, dma = live_runtime(tmp_path, monkeypatch, name=algorithm)
    retire_step(worker, scheduler, seqs, 0)
    dma.poll_retired_offloads()
    records = dict(runtime.algorithm.cache._records)
    before = {sid: (record.k.clone(), record.v.clone(), record.lengths.clone())
              for sid, record in records.items()}
    prefill = Mock(wraps=runtime.algorithm.on_prefill)
    restore = Mock(wraps=store.restore)
    monkeypatch.setattr(runtime.algorithm, "on_prefill", prefill)
    monkeypatch.setattr(store, "restore", restore)
    for seq in seqs:
        seq.gpu_pages_allocated += 1  # 64-token target page extension.
    scheduler.bind(list(reversed(seqs)), model_context_length=128)
    prefill.assert_not_called()
    assert restore.call_args.args[0] == ()
    for sid, record in runtime.algorithm.cache._records.items():
        assert record is records[sid]
        for got, expected in zip((record.k, record.v, record.lengths), before[sid]):
            torch.testing.assert_close(got, expected)
        assert runtime.algorithm._rows[sid][0] == runtime.executor.state.row_epochs[runtime.executor.state.batch_key.index(sid)]
    bind = Mock(wraps=runtime.contexts.bind_rows)
    monkeypatch.setattr(runtime.contexts, "bind_rows", bind)
    runtime.on_sequences_evicted((seqs[0].global_idx,))
    scheduler.bind(seqs, model_context_length=128)
    assert prefill.call_count == 1
    assert prefill.call_args.args[0].state.batch_key == (seqs[0].global_idx,)
    assert restore.call_args.args[0] == (seqs[0].uuid,)
    assert restore.call_args.kwargs == dict(device="cpu", include_ids=algorithm == "eagle3")
    view = prefill.call_args.args[0]
    assert [call.args[0] for call in bind.call_args_list] == [
        [store.entries[seqs[0].uuid]], [store.entries[seq.uuid] for seq in seqs],
    ]
    assert all(call.kwargs["retain_selection_history"] for call in bind.call_args_list)
    assert view.anchor_only_taps and view.history_width == store.entries[seqs[0].uuid].input_ids.numel()
    assert (view.input_ids is None) == (algorithm == "dflash")
    runtime.on_sequences_resumed((seqs[1].global_idx,))
    scheduler.bind(seqs, model_context_length=128)
    assert prefill.call_count == 2
    assert prefill.call_args.args[0].state.batch_key == (seqs[1].global_idx,)


def test_dflash2_page_extension_preserves_ring_ends_and_contents(tmp_path, monkeypatch):
    _, _, _, runtime, _, seqs, _, _ = kimi_serving.setup(tmp_path, 10)
    from batchgen.worker.spec_serving_stepper import SpecServingStepper
    stepper = SpecServingStepper(runtime=runtime, inputs=None, max_step_tokens=5)
    stepper.bind_rows(seqs, batch_key=(0, 1), row_epochs=(1, 1), model_context_length=131072)
    records = dict(runtime.algorithm.cache._records)
    before = {sid: (r.latent.clone(), r.rope_key.clone(), r.ends.clone(), r.floors.clone())
              for sid, r in records.items()}
    monkeypatch.setattr(runtime.algorithm, "on_prefill", Mock(side_effect=AssertionError("history replay")))
    for seq in seqs:
        seq.gpu_pages_allocated += 1
    stepper.bind_rows(list(reversed(seqs)), batch_key=(1, 0), row_epochs=(2, 2), model_context_length=131072)
    for sid, record in runtime.algorithm.cache._records.items():
        assert record is records[sid]
        for got, expected in zip((record.latent, record.rope_key, record.ends, record.floors), before[sid]):
            torch.testing.assert_close(got, expected)


def test_dense_draft_growth_copies_existing_kv_without_priming():
    cache = ServingDraftKVCacheStore(max_tokens=256)
    cache.reserve(2, 1, 1, 2, torch.float32, "cpu")
    cache.prepare_rows({1: 64}, token_budget=256)
    cache.allocate((1,), 1, 1, 2, torch.float32, "cpu")
    values = torch.arange(126).reshape(1, 63, 1, 2).float()
    cache.append((1,), 0, values, values)
    lengths = cache._records[1].lengths.clone()
    cache.prepare_rows({1: 128, 2: 64}, token_budget=256)
    torch.testing.assert_close(cache._records[1].lengths, lengths)
    assert cache.lengths((1,)).tolist() == [63]
    torch.testing.assert_close(cache._records[1].k[0, :63], values[0])
    assert cache._records[1].k[:, 63:].count_nonzero() == 0
    with pytest.raises(ValueError, match="token budget"):
        cache.prepare_rows({1: 64, 2: 64}, token_budget=128)


def test_native_runtime_rebind_skips_history_and_new_subset_uses_its_slot(glm_model_ns, monkeypatch):
    from batchgen.worker.engine import composition_root
    from batchgen.worker.spec_tap_store import SpecHiddenTapStore
    from tests.integration.test_live_serving_worker_spec_wiring import DevicePool
    from tests.worker.test_stage3_per_step_decode_loop import sequence
    config = glm_seam.tiny_config()
    config.intermediate_size, config.kv_lora_rank = 16, 4
    model = glm_model_ns["Glm5ForCausalLM"](config, load_mtp_layer=True).bfloat16()
    seen_slots = []
    class Attention(torch.nn.Module):
        def forward_verify(self, hidden, context):
            seen_slots.append(context.primary_slot_indices.clone())
            context.kv_writer(78, hidden.new_ones(hidden.shape[0], 1, 1, 6))
            return hidden * 0.1
    model.mtp_head.self_attn = Attention()
    settings = composition_root.resolve_serving_spec_settings(
        model_name="GLM-5.3", algorithm="mtp", draft_path=None, num_tokens=3)
    store = SpecHiddenTapStore((77,))
    seqs = [sequence(i, budget=20) for i in range(3)]
    for seq in seqs:
        store.capture(seq.uuid, {77: torch.ones(7, 8, dtype=torch.bfloat16)}, torch.ones(7, dtype=torch.int64), 1)
    runtime = composition_root.create_serving_spec_runtime(
        settings=settings, model=model, store=store, device="cpu", max_rows=3, max_cache_tokens=32768)
    runtime.bind_pools(primary=DevicePool(3), auxiliary=DevicePool(3), append=Mock(),
                       record_events=Mock(), max_seqlen=32768)
    # Only the native device writer is replaced; context validation, head,
    # MoE, draft cursors and admission are the real implementations.
    monkeypatch.setattr(runtime.native_resources.manager, "update_layer_decode_tokens", Mock())
    runtime.bind_rows(seqs[:2], batch_key=(0, 1), row_epochs=(1, 1), model_context_length=32768)
    lengths = runtime.native_resources._lengths
    slots = dict(runtime.native_resources._rows)
    assert store.retain_selection_history and 77 in runtime.contexts.selection_history
    prefill = Mock(wraps=runtime.algorithm.on_prefill)
    monkeypatch.setattr(runtime.algorithm, "on_prefill", prefill)
    for seq in seqs:
        seq.gpu_pages_allocated += 1
    runtime.bind_rows(seqs[1::-1], batch_key=(1, 0), row_epochs=(2, 2), model_context_length=32768)
    prefill.assert_not_called()
    assert runtime.algorithm.cache.lengths((1, 0)).tolist() == [6, 6]
    assert runtime.native_resources._lengths is lengths
    assert runtime.native_resources._rows == slots
    runtime.bind_rows([seqs[1], seqs[2], seqs[0]], batch_key=(1, 2, 0),
                      row_epochs=(3, 3, 3), model_context_length=32768)
    assert prefill.call_count == 1
    assert prefill.call_args.args[0].state.batch_key == (2,)
    assert seen_slots[-1].tolist() == [1] * 6
    assert runtime.algorithm.cache.lengths((0, 1, 2)).tolist() == [6, 6, 6]


def test_bind_tokens_has_no_collectives_after_boundary_including_empty_rank(monkeypatch):
    import torch.distributed as dist
    def gather(outputs, value, **kwargs):
        for output, count in zip(outputs, (0, 0, 3, 3)):
            output.fill_(count)
    monkeypatch.setattr(dist, "all_gather", gather)
    monkeypatch.setattr(dist, "all_gather_object", Mock(side_effect=AssertionError("object collective")))
    bindings = []
    control = SpecServingControl(world_size=4, process_group=object(), tp_size=2, rank=0,
        tp_group=object(), max_draft_k=3, bind_counts=lambda **kw: bindings.append(kw),
        begin_forward=Mock(), end_forward=Mock())
    control.bind_rows(0)
    monkeypatch.setattr(dist, "all_gather", Mock(side_effect=AssertionError("per-forward collective")))
    control.begin_step()
    for width in (1, 1, 1, 4, 3):
        control.bind_tokens(0, width=width)
        assert bindings[-1]["counts"] == (0, 0, 3 * width, 3 * width)
        assert bindings[-1]["host_counts"].tolist() == list(bindings[-1]["counts"])
    with pytest.raises(ValueError, match="bound rows"):
        control.bind_tokens(1, width=1)
    control.end_step()
