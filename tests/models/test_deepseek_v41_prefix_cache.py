"""CPU contracts for V4.1 Flash streamed prefill prefix reuse."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.hardware.machine_family import MachineFamily
from batchgen.models.composition import ensure_kv_catalog_initialized
from batchgen.models.deepseek.deepseekv41_flash import (
    deepseekv41_flash_initializer as init,
)
from batchgen.models.deepseek.deepseekv41_flash.Parallel_Strategy_Manager import (
    DeepSeekV41FlashParallelStrategyManager,
)
from batchgen.models.prefix_reuse_profiles import DEFAULT_PREFIX_REUSE_CATALOG
from batchgen.prefix_reuse.config import require_prefix_cache_model_support
from batchgen.prefix_reuse.executor import PoolChunkExecutor
from batchgen.prefix_reuse.pool import PrefillPrefixPool, pool_pages_from_budget
from batchgen.prefix_reuse.wave_plan import PlanItem
from tests.models import test_deepseek_v41_serving_model as seam

MODULE_CONTRACT = {
    "purpose": "Verify V4.1 prefix support, physical page geometry and streamed workspace.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.hardware.machine_family",
        "batchgen.models.composition",
        "batchgen.models.deepseek.deepseekv41_flash.deepseekv41_flash_initializer",
        "batchgen.models.deepseek.deepseekv41_flash.Parallel_Strategy_Manager",
        "batchgen.models.prefix_reuse_profiles",
        "batchgen.prefix_reuse.config",
        "batchgen.prefix_reuse.pool",
        "batchgen.prefix_reuse.executor",
        "batchgen.prefix_reuse.wave_plan",
        "tests.models.test_deepseek_v41_serving_model",
    ),
}


@pytest.fixture(scope="module")
def configs():
    args = SimpleNamespace(
        gpu_arch="hopper",
        machine_family=MachineFamily.H200,
        world_size=8,
        host_kv_cache_size=1,
        max_prompt_length=4096,
        max_decoding_length=257,
        enable_prefix_cache=True,
    )
    return init.DeepSeekV41FlashInitializer(args).get_configs()


def test_prefix_support():
    ensure_kv_catalog_initialized()
    assert require_prefix_cache_model_support("deepseek_v41") == "deepseek_v41"
    assert (
        require_prefix_cache_model_support("deepseek-ai/DeepSeek-V4.1-Flash-1214")
        == "deepseek_v41"
    )
    spec = DEFAULT_PREFIX_REUSE_CATALOG.require_model("deepseek_v41")
    assert spec.semantic == "mla_latent"
    assert spec.requires_prefill_pool
    assert not spec.supports_resident_ep
    assert spec.doc_label == "DeepSeek-V4.1-Flash"


def test_prefill_pool_layout(configs):
    rich, engine, model = configs
    manager = DeepSeekV41FlashParallelStrategyManager(
        rich, engine, model, None, None, 0, 0, 8
    )
    layout = manager.prefill_pool_layout()
    assert layout == {
        "num_layers": 40,
        "num_kv_heads": 1,
        "k_head_dim": 528,
        "v_head_dim": 0,
        "layer_map": tuple(range(40)),
    }
    pool = PrefillPrefixPool(
        num_layers=layout["num_layers"],
        num_pages=2,
        page_tokens=engine.Host_Paged_KV_Config.page_size,
        num_kv_heads=layout["num_kv_heads"],
        head_dim=layout["k_head_dim"],
        v_head_dim=layout["v_head_dim"],
        dtype=engine.Basic_Config.kv_dtype_torch,
        device="cpu",
    )
    assert pool.k.shape == (40, 2, 64, 1, 528)
    assert pool.k.dtype == torch.float8_e4m3fn
    assert pool.page_bytes == 40 * 64 * 528
    assert pool.v is None or pool.v.nbytes == 0


def test_streamed_workspace(configs):
    rich, engine, _ = configs
    batching = engine.Module_Batching_Config
    workspace = init.deepseek_v41_flash_prefill_prefix_pool_workspace_bytes
    assert batching.prefill_prefix_pool_workspace_bytes == workspace(
        rich, batching.prefill_micro_batch_token_cap
    )
    assert batching.prefill_prefix_pool_workspace_bytes > 0
    with pytest.raises(ValueError):
        workspace(rich, 0)

    # Both parity slots hold one backbone layer. Only even layers add
    # compressor and indexer weights. The K pool has its own page budget.
    streamed = 2 * 7_419_069_696 + 16_193_792
    assert init._streamed_layer_bytes() == streamed

    def fixed(tokens):
        side = (tokens + 1) * 69_280
        packed = tokens * (6 * 5120 * 2 + 24 * 4)
        selection = tokens * (545 + 512) * 8
        return streamed + side + packed + selection

    # At 65 queries the CSA2 tile dominates (projections, output, window,
    # FP4 unpack). Above 16K tokens the chunked MoE peak stays constant.
    attention = 65 * (73_528 + 65_536 + 128 * 1033 + 512 * 9792)
    for tokens, peak in ((65, attention), (16_384, 3_529_988_096), (16_385, 3_529_988_096)):
        tensors = fixed(tokens) + peak
        assert workspace(rich, tokens) == (5 * tensors + 3) // 4 + 2 * 2**30


@pytest.mark.parametrize(
    "arch,family,width,free_gib",
    [
        ("hopper", MachineFamily.H200, 65_536, 120),
        ("blackwell", MachineFamily.PRO5000, 8192, 56),
    ],
)
def test_allocator_reserve_leaves_pool_capacity(arch, family, width, free_gib):
    # Synthetic free-memory snapshots after phase entry, not device measurements.
    args = SimpleNamespace(
        gpu_arch=arch, machine_family=family, world_size=8, host_kv_cache_size=8,
        max_prompt_length=width - 256, max_decoding_length=256, enable_prefix_cache=True,
    )
    _, engine, _ = init.DeepSeekV41FlashInitializer(args).get_configs()
    workspace = engine.Module_Batching_Config.prefill_prefix_pool_workspace_bytes
    page_bytes = 40 * 64 * 528
    pages = pool_pages_from_budget(free_gib * 2**30, workspace, page_bytes)
    assert pages * 64 >= width


@pytest.mark.parametrize("split", [False, True])
@torch.no_grad()
def test_shared_prefix_worker_prefill_and_decode(monkeypatch, split):
    torch.manual_seed(541)
    c = replace(seam._small(), index_topk=128, candidate_topk_blocks=32)
    model = seam._runtime(c, "prefill")
    model.max_length = 128
    model.host = host = seam._host(c, 64)
    host_ids = {42: [0], 77: [0, 1], 99: [0, 2]}
    host.view.build_page_table.side_effect = lambda ids: [host_ids[i] for i in ids]
    pool = PrefillPrefixPool(
        num_layers=c.num_hidden_layers, num_pages=3, page_tokens=64, num_kv_heads=1,
        head_dim=33, dtype=torch.float8_e4m3fn, device="cpu", with_v=False,
    )
    prompts = [list(range(64)) + list(range(7)), list(range(64)) + list(range(20, 31))]
    plan = SimpleNamespace(block_tokens=64, segments={1: SimpleNamespace(members=[0])})
    executor = PoolChunkExecutor(plan, prompts, pool)
    root = PlanItem("segment", 1, (), 0, 64)
    tails = [PlanItem("tail", i, (1,), 64, len(row)) for i, row in enumerate(prompts)]
    monkeypatch.setattr(seam.serving_csa2, "mxfp8_linear", seam.reference_mxfp8_linear)
    for name in ("retire_pending_prefill_offloads_before_layer", "pin_prefill_offload_tensor",
                 "track_prefill_offload_task"):
        monkeypatch.setattr(seam.worker_runtime.AttnWrapperBase, name, Mock())
    layers = [seam.DeepSeekV41CSA2Attention(c, i) for i in range(c.num_hidden_layers)]
    ops = [seam.serving_csa2.ServingCSA2Attention(c, i) for i in range(len(layers))]
    embedding = torch.randn(64, c.hidden_size).bfloat16()
    layout = seam.EngramLayout.build((1, 4), 4, 2, 32, 17)
    mapping = seam.DeepSeekV41EngramTokenizerMap(torch.arange(64), 64, 2)
    state = seam.NgramHashState(mapping, layout, 1, 128)

    def network(ids, batches, **kwargs):
        batch, = batches
        shaped = ids if batch.varlen_prefill else ids[:, None]
        seam.hash_interval(state, batch, shaped, None)
        x = embedding[ids]
        outputs = [
            op(x, batches, weights=layer.state_dict())
            for layer, op in zip(layers, ops, strict=True)
        ]
        return torch.cat(outputs, -1), None

    model._network = network

    def independent(row):
        ref = seam.DeepSeekV41MultiPoolKVState(c, max_seq_len=128)
        outputs = []
        for tokens in (row, [54], [55]):
            ids = torch.tensor(tokens)
            with ref.stage(ids[None], ref.positions[0]) as chunk:
                x = embedding[ids][None]
                outputs.append(torch.cat([layer(x, chunk)[0] for layer in layers], -1))
        return torch.cat(outputs), ref

    expected, references = zip(*(independent(row) for row in prompts), strict=True)
    # The two different suffix lengths must not change shared-prefix outputs.
    torch.testing.assert_close(expected[0][:root.token_end], expected[1][:root.token_end],
                               atol=1e-5, rtol=0)

    def ancestor():
        side = host.mapped
        records = [side.history, side.lengths, *side.tails.values(),
                   *side.compressed.values(), *side.indexer.values()]
        return [pool.k[:, 0].view(torch.uint8).clone(), *(r[0].clone() for r in records)]

    snapshot = None
    for items in ([[root], tails] if split else [[root, *tails]]):
        rows = executor.build(SimpleNamespace(items=items))
        sids = [42 if item.kind == "segment" else (77, 99)[item.ref] for item in items]
        ps = SimpleNamespace(
            cur_batch=sids, prefill_pool=pool, prefill_pool_batch=rows,
            prefill_pool_segment_sids={1: 42}, prefill_pool_row_starts=[i.token_start for i in items],
        )
        counts = [i.tokens for i in items]
        actual = model._prefill(rows.input_ids, rows.tail_rows, counts, ps, None, None, None)
        for out, item in zip(actual.split(counts), items, strict=True):
            oracle = expected[0 if item.kind == "segment" else item.ref]
            torch.testing.assert_close(out, oracle[item.token_start:item.token_end], atol=1e-5, rtol=0)
        if snapshot is None:
            snapshot = ancestor()
    assert host.mapped.lengths[:3].tolist() == [64, 71, 75]
    assert host.mapped.history[:3].tolist() == [[61, 62, 63], [4, 5, 6], [28, 29, 30]]
    calls = host.view.async_offload_layer_kv_range_to_host.call_args_list
    assert len(calls) == 3 * len(layers)
    for call in calls:
        sid, = call.kwargs["sequence_ids"]
        assert call.kwargs["raw_start_positions"] == [0 if sid == 42 else 64]
    primary = model.primary = seam._primary(c, 64)
    table = primary.get_cuda_graph_page_table()[:, :2].long()
    for i, data in enumerate(primary.data):
        data[table] = pool.k[i].view(torch.uint8)[rows.page_table[-2:].long()]
    model.pool = seam.PagedKV(c, primary, host, 2, 128, seam.CPU)
    model.layout.phase = "decode"
    positions = torch.tensor([71, 75])
    slots = model._bind_rows((77, 99), positions)
    for j in range(2):
        batch = model._interval(slots, positions + j, torch.ones_like(positions), 1)
        out, _ = network(torch.full((2,), 54 + j), [batch])
        batch.commit(batch.widths)
        target = torch.stack([row[j - 2] for row in expected])
        torch.testing.assert_close(out, target, atol=1e-5, rtol=0)
    assert all(torch.equal(a, b) for a, b in zip(snapshot, ancestor(), strict=True))
    for ref in references:
        for i, window in ref.window_kv.items():
            assert torch.equal(pool.k[i, 0, :, 0].view(torch.uint8),
                               seam.serving_csa2.pack(window)[0, :64])
        for actual_pool, ref_pool in ((host.mapped.compressed, ref.compressed_kv),
                                      (host.mapped.indexer, ref.indexer_k)):
            for i, pages in actual_pool.items():
                assert torch.equal(pages[0], seam.serving_csa2.pack(ref_pool[i])[0, :pages.size(1)])
    host_ids[99] = [0, 1]
    primary.get_page_table_version = lambda: 2
    with pytest.raises(RuntimeError, match="shared writable"):
        model._bind_rows((77, 99), positions + 2)


def test_parallel_manager_propagates_deployed_max_model_len():
    args = SimpleNamespace(
        gpu_arch="hopper",
        machine_family=MachineFamily.H200,
        world_size=8,
        host_kv_cache_size=1,
        max_prompt_length=4096,
        max_decoding_length=4096,
        enable_prefix_cache=True,
    )
    rich, engine, model = init.DeepSeekV41FlashInitializer(args).get_configs()
    assert rich.serving_max_length == 8192
    ws_8k = engine.Module_Batching_Config.prefill_prefix_pool_workspace_bytes
    engine.Basic_Config.max_model_len = 73728
    DeepSeekV41FlashParallelStrategyManager(
        rich, engine, model, None, None, 0, 0, 8
    )
    assert rich.serving_max_length == 73728
    assert engine.KV_Storage_Config.reserved_length == 73728
    assert engine.Module_Batching_Config.prefill_prefix_pool_workspace_bytes > ws_8k
