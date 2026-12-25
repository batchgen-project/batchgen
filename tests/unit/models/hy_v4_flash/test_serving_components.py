"""CPU contracts for the single-node Flash serving components."""
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from batchgen.models.hy.hy_v4_flash import HyV4FlashConfig
from batchgen.models.hy.hy_v4_flash.convert_checkpoint import convert_checkpoint
from batchgen.models.hy.hy_v4_flash.decode_cuda_graph import FlashDecodeGraphs
from batchgen.models.hy.hy_v4_flash.engram import hash_tokens, hash_parameters
from batchgen.models.hy.hy_v4_flash.hy_v4_flash_initializer import cache_bytes, plan_layout, HyV4FlashInitializer
from batchgen.models.hy.hy_v4_flash.hy_v4_flash_parameter_server import HyV4FlashParameterServer
from batchgen.models.hy.hy_v4_flash.hy_v4_flash_publication import text_schema, vision_schema
from batchgen.models.hy.hy_v4_flash.serving_attn import BlockFP8Linear
from batchgen.models.hy.hy_v4_flash.serving_compressed_indexer import (
    chunk_addresses, IndexTailState, select_rows, update_pool,
)
from batchgen.models.hy.hy_v4_flash.serving_engram import TokenHistory, packed_hash
from batchgen.models.hy.hy_v4_flash.serving_swa import swa_rows
from batchgen.models.hy.hy_v4_flash.weight_map import expected_tensor_names
from .test_eager import release as _release_fixture, tiny as _tiny_fixture

release = _release_fixture
tiny = _tiny_fixture
from batchgen.models.hy.hy_v4_flash.compressed_indexer import CompressedIndexer


@pytest.mark.parametrize("quant,total", [("bf16", 437896202324), ("fp8", 285166685268)])
def test_release_bytes(release, quant, total, tmp_path, monkeypatch):
    cfg = replace(release, quantization=quant, quantization_config=(
        dict(weight_block_size=[128, 128], activation_scheme="dynamic", fmt="e4m3") if quant == "fp8" else None))
    monkeypatch.setattr(HyV4FlashConfig, "from_json", lambda _: cfg)
    init = HyV4FlashInitializer(SimpleNamespace(gpu_arch="hopper", world_size=8, cache_dir=tmp_path))
    assert init.engine_config.Basic_Config.enable_cuda_graphs is False
    assert init.engine_config.EP_Config.num_local_expert_per_layer == (
        cfg.n_routed_experts // init.server_layout.decode.moe.group_size
    )
    assert init.engram_table_bytes == 126721231872
    assert init.transformer_bytes == total - init.engram_table_bytes
    cache = cache_bytes(cfg, kv_pages=3, page_tokens=64, index_pages=2, slots=5)
    assert cache.latent_kv == 3 * 64 * 42 * 576 * 2
    assert cache.pooled_index == 2 * 64 * 12 * 132
    assert cache.index_ring == 12 * 5 * 4 * 131 * 4
    assert cache.raw_history == 5 * 2 * 8
    assert cache.mrope_delta == 5 * 4


def test_bf16_host_budget_matches_text_only(release, tmp_path):
    from collections import Counter
    from math import prod
    from batchgen.models.host_weight_budgets import (
        MODEL_BYTE_SIZES, UnknownModelByteSizeError, get_model_byte_size,
    )
    from batchgen.models.hy.hy_v4_flash.manifest import Extent, PublicationManifest, Shard

    schema = text_schema(replace(release, quantization="bf16", quantization_config=None))
    elements = Counter()
    for tensor in schema.values():
        elements[tensor.dtype] += prod(tensor.shape)
    assert elements == {"bfloat16": 218_929_671_168, "float32": 8_731_725, "int32": 483_272}
    # Each tensor in its own shard gives the exact maximum reservation.
    shards = tuple(Shard(tmp_path / name, "", "", (Extent(name, tensor),), {})
                   for name, tensor in schema.items())
    manifest = PublicationManifest(shards, {})
    assert len(shards) == 1436
    assert manifest.payload_bytes == 218_929_671_168 * 2 + (8_731_725 + 483_272) * 4
    assert sum(-(-shard.byte_size // 4096) * 4096 for shard in shards) == 437_898_223_616
    assert manifest.reservation_bytes == 437_900_017_664 == MODEL_BYTE_SIZES["tencent/Hy4-flash"]
    for name in ("tencent/Hy4-flash", "tencent/Hy4-Flash", "hy4-flash", str(tmp_path / "Hy4-flash-Base")):
        assert get_model_byte_size(name) == manifest.reservation_bytes
    assert get_model_byte_size("tencent/Hy4-Flash-FP8") == MODEL_BYTE_SIZES["tencent/Hy4-flash-FP8"]
    assert get_model_byte_size("Hy4-flash-FP8") != manifest.reservation_bytes
    with pytest.raises(UnknownModelByteSizeError):
        get_model_byte_size("tencent/Hy4-flash-unknown")


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@pytest.mark.parametrize("mode", ["streamed", "resident_ep"])
def test_single_node_layout(tp, mode):
    layout = plan_layout(SimpleNamespace(
        gpu_arch="hopper", world_size=8, prefill_attention_tp=tp,
        decode_attention_tp=tp, prefill_moe_mode=mode,
    ))
    assert layout.prefill.attention.group_size == layout.decode.attention.group_size == tp
    assert layout.decode.moe.group_size == 8
    assert layout.prefill.moe.group_size == (1 if mode == "streamed" else 8)


@pytest.mark.parametrize("key,value", [("world_size", 3), ("nnodes", 2), ("prefill_attention_tp", 3),
                                        ("decode_attention_tp", 16), ("decode_moe_ep", 4),
                                        ("prefill_moe_mode", "auto"), ("gpu_arch", "ampere")])
def test_layout_refusal(key, value):
    with pytest.raises(Exception, match=key):
        plan_layout(SimpleNamespace(**{"gpu_arch": "hopper", "world_size": 8, key: value}))


@pytest.mark.parametrize("quant,full,text", [("bf16", 1964, 1436), ("fp8", 2199, 1641)])
@pytest.mark.parametrize("load_dfly", [False, True])
def test_converter_and_owner(release, tiny, quant, full, text, tmp_path, monkeypatch, load_dfly):
    # Preserve every released name and dtype. Shrink matrix dimensions so both
    # conversion and readback exercise real files without allocating release weights.
    primes = {str(n): [[3] * 8, [5] * 8] for n in release.engram["layer_ids"]}
    cfg = replace(tiny, quantization=quant, num_hidden_layers=42, layer_types=release.layer_types,
                  indexer_types=release.indexer_types, vocab_size=120832,
                  engram=dict(tiny.engram, layer_ids=release.engram["layer_ids"], lookup_table_size=120818,
                              pad_id=120002, layer_head_vocab_sizes=primes))
    cfg = replace(cfg, vision_config=SimpleNamespace(**(vars(release.vision_config) | dict(
        hidden_size=16, intermediate_size=24, num_attention_heads=2, max_image_size=32, out_hidden_size=16))))
    if load_dfly:
        cfg = replace(cfg, compressed_indexer=release.compressed_indexer,
                      index_n_heads=release.index_n_heads, index_topk=release.index_topk)
    schema = text_schema(cfg, load_dfly=load_dfly) | vision_schema(cfg)
    if load_dfly:
        text += 87 if quant == "bf16" else 117
    inventory = expected_tensor_names(cfg, quantization=quant)
    assert len(schema) == text + 441 and len(inventory) == full
    tensors = {k: torch.zeros(v.shape, dtype=getattr(torch, v.dtype)) for k, v in schema.items()}
    for k in tensors:
        if k.endswith(".lookup_table"):
            tensors[k][120002] = 91804
        if k.endswith("_scale_inv"):
            tensors[k].fill_(1)
    tensors["lm_head.weight"][0, 0] = 3
    for k in inventory - schema.keys():
        tensors[k] = torch.ones(1)
    shard = "release.safetensors"
    save_file(tensors, str(tmp_path / shard))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(inventory, shard)}))
    for module in ("convert_checkpoint", "hy_v4_flash_parameter_server"):
        monkeypatch.setattr(f"batchgen.models.hy.hy_v4_flash.{module}.load_serving_config", lambda _: cfg)
    dest = tmp_path / "converted"
    manifest = convert_checkpoint(tmp_path, dest, load_dfly=load_dfly)
    assert manifest.load_dfly == load_dfly
    assert manifest.logical_record_count == len(schema)
    assert sum(manifest.deferred_counts.values()) == full - len(schema)
    with (dest / "release.bin").open("rb") as payload:
        for name, record in manifest.shards[0].records.items():
            payload.seek(record.tensor.offset)
            assert payload.read(record.tensor.byte_size) == tensors[name].view(torch.uint8).numpy().tobytes()
    calls = []
    class Owner:
        def __init__(self, *_):
            pass

        def Init(self, *args):
            calls.append(args)
    monkeypatch.setattr("batchgen.models.hy.hy_v4_flash.hy_v4_flash_parameter_server.NativeParameterServer", Owner)
    name = "tencent/Hy4-flash" if quant == "bf16" else "tencent/Hy4-flash-FP8"
    server = HyV4FlashParameterServer(name if load_dfly else "hy4-a12b", tmp_path, dest, False, False)
    assert server.load_dfly == load_dfly
    assert server.Init() == server.Init()
    assert len(calls) == 1 and calls[0][2] == manifest.reservation_bytes


def test_history_commit_reset_and_packed_hash(release):
    lookup = torch.zeros(120818, dtype=torch.int32)
    lookup[0], lookup[120002] = 92619, 91804
    vocab, odd = hash_parameters(lookup, 120002, 120832, 0, 2)
    primes = torch.tensor(release.engram["layer_head_vocab_sizes"]["2"])
    state = TokenHistory(2, 120002, "cpu")
    state.restore(0, [1, -1])
    state.commit(1, [123, 120002, 4])
    ids = torch.tensor([120818, -1, 120831, 3, 0])
    source = torch.cat((state.device[0], ids))
    prev = torch.stack((source[1:-1], source[:-2]), 1)
    external = torch.arange(len(ids))[:, None] < torch.arange(1, 3)
    result = packed_hash(ids, prev, external, vocab, odd, primes, 120002)
    assert torch.equal(result, hash_tokens(ids, state.host[0], vocab, odd, primes, 120002))
    state.restore(0, [])
    torch.testing.assert_close(state.device, torch.tensor([[120002, 120002], [120002, 4]]))


@pytest.mark.parametrize("p", [-1, 0, 1, 510, 511, 512, 768])
def test_window(p):
    table = torch.arange(13, dtype=torch.int32).flip(0)[None]
    values, lengths = swa_rows(torch.tensor([p], dtype=torch.int32), torch.zeros(1, dtype=torch.int32),
                               table, 64)
    expected = [(12 - i//64)*64+i%64 for i in range(max(0, p-511), p+1)]
    assert lengths.item() == len(expected)
    assert values[0].tolist() == expected + [-1]*(512-len(expected))


@pytest.mark.parametrize("p", [0, 3, 4, 511, 512, 2047, 2048, 65535])
def test_coarse_selection(p):
    g = p//4
    scores = torch.arange(g+3).float()[None]
    rows = select_rows(scores, torch.tensor([p]))[0].tolist()
    expected = list(range(max(0, g-511)*4, p+1))
    assert rows == expected + [-1]*(2048-len(expected))


@pytest.mark.parametrize("split", [1, 2, 3, 4])
def test_tail_boundary(tiny, split):
    indexer = CompressedIndexer(tiny)
    x = torch.randn(9, tiny.hidden_size).bfloat16()
    def run(chunks):
        tail = IndexTailState(1, 1, "cpu")
        keys = torch.zeros(2, 128, dtype=torch.float8_e4m3fn)
        scales = torch.zeros(2)
        start = 0
        for n in chunks:
            end = start + n
            meta = chunk_addresses(start, n, 0, range(start//4, end//4), "cpu")
            update_pool(indexer, x[start:end], torch.arange(start, end), tail.device, keys, scales, **meta)
            tail.publish()
            saved = tail.checkpoint(0)
            tail.device.zero_()
            tail.restore(0, saved)
            start = end
        return keys.view(torch.uint8), scales, tail.device
    for actual, expected in zip(run((split, 8-split, 1)), run((9,))):
        torch.testing.assert_close(actual, expected)


def test_precision_and_graph_refusal():
    with pytest.raises(ValueError, match="128x128"):
        BlockFP8Linear(torch.empty(256, 128, dtype=torch.bfloat16), torch.ones(2, 1))
    with pytest.raises(ValueError, match="Uncaptured"):
        FlashDecodeGraphs().replay(regime="dense", input_ids=torch.ones(1, dtype=torch.long))


def test_multisequence_packed_state():
    from batchgen.models.hy.hy_v4_flash.serving_compressed_indexer import PackedIndexPlan
    hist = TokenHistory(3, 120002, "cpu")
    hist.restore(0, [21, 22])
    plan = PackedIndexPlan([2, 0], [0, 3], [2, 3], [[], [7]], "cpu")
    assert plan.positions.tolist() == [0, 1, 3, 4, 5]
    assert plan.write["group_members"].tolist() == [[-1, -2, -3, 2]]
    assert plan.write["group_slots"].tolist() == [7*64]
    assert plan.predecessors(torch.tensor([1, 2, 3, 4, 5]), hist).tolist() == [
        [120002, 120002], [1, 120002], [22, 21], [3, 22], [4, 3]]


def _phase_weights(cfg):
    schema = text_schema(cfg)
    tensors = {}
    for name, record in schema.items():
        path, _, leaf = name.rpartition(".")
        tensors.setdefault(path, {})[leaf] = torch.zeros(record.shape, dtype=getattr(torch, record.dtype))
    return SimpleNamespace(get_weights=tensors.__getitem__)


@pytest.mark.parametrize("quant", ["fp8", "bf16"])
def test_phase_binds_attention_and_expert_shards(tiny, monkeypatch, quant):
    from batchgen.models.hy.hy_v4_flash.Parallel_Strategy_Manager import FlashPhase
    cfg = replace(tiny, quantization=quant, swa_num_attention_heads=4, v_head_dim=128,
                  swa_v_head_dim=128, qk_nope_head_dim=192, swa_qk_nope_head_dim=192,
                  engram=dict(tiny.engram, layer_ids=[]))
    # Use block-aligned K and local head widths so TP weight and scale slices match.
    weights = _phase_weights(cfg)
    layout = plan_layout(SimpleNamespace(gpu_arch="hopper", world_size=2, decode_attention_tp=2))
    phase = FlashPhase(cfg, layout.decode, 1, weights, "cpu", object(), object())
    assert [l.self_attn.num_heads for l in phase.model.model.layers] == [1, 2, 1, 2]
    assert phase.expert_start == 2
    attn = phase.model.model.layers[1].self_attn
    assert attn.kv_b_proj.weight.dtype == torch.bfloat16
    assert phase.experts[1]["gate_up_proj"].shape[0] == 2
    assert isinstance(attn.q_b_proj, BlockFP8Linear) == (quant == "fp8")
    if quant == "fp8":
        assert attn.q_b_proj.weight.dtype == torch.float8_e4m3fn
        assert attn.q_b_proj.scale_inv.dtype == torch.float32
        assert phase.experts[1]["gate_up_proj_scale_inv"].dtype == torch.float32


@pytest.mark.parametrize("fresh", [False, True])
def test_packed_layer_order(tiny, monkeypatch, fresh):
    from batchgen.ops.attention.gqa import flashinfer_gqa as fi
    from contextlib import nullcontext
    from batchgen.models.hy.hy_v4_flash import wrappers
    from batchgen.models.hy.hy_v4_flash.model import HyV4FlashForCausalLM
    model = HyV4FlashForCausalLM(tiny)
    calls = []
    for layer in model.model.layers:
        if layer.engram_layer:
            layer.engram_layer.lookup_table.copy_(torch.arange(27))
            layer.engram_layer.prepare_hash()
    def gather(module, carrier, buckets, *unused):
        calls.append(("engram", module.layer_number-1))
        assert buckets.shape == (3, 16)
        return carrier
    plans, maps = [], []
    def prepare(*args, **kwargs):
        plans.append(object())
        return plans[-1]
    def cached(*args):
        maps.append(swa_rows(*args))
        return maps[-1]
    from batchgen.models.hy.hy_v4_flash import serving_attn
    monkeypatch.setattr(serving_attn, "_is_sm120", lambda device: True)
    monkeypatch.setattr(fi, "prepare_ragged", prepare)
    monkeypatch.setattr(wrappers, "swa_rows", cached)
    def attend(module, hidden, *unused, **kwargs):
        if fresh:
            assert len(plans) == 2 and not maps
            assert kwargs["dense_tiles"][0][-1] is plans[module.layer_idx % 2]
        elif module.compressed_indexer is None:
            assert len(maps) == 1 and kwargs["swa_cached"] is maps[0]
        calls.append(("attention", module.layer_idx))
        assert hidden.shape == (3, 16) and hidden.dtype == torch.bfloat16
        return torch.zeros_like(hidden)
    def moe(module, hidden, **kwargs):
        calls.append(("moe", kwargs["layer"]))
        return torch.zeros_like(hidden)
    monkeypatch.setattr(wrappers, "update_carrier", gather)
    monkeypatch.setattr(wrappers, "attention", attend)
    monkeypatch.setattr(wrappers, "latent_moe", moe)
    ids = torch.arange(3)
    table = torch.arange(3, dtype=torch.int32)[:, None]
    logits = wrappers.forward_packed(model, ids, ids.int(), ids.int(), table, ids, predecessors=torch.zeros(3, 2).long(),
                                     external=torch.ones(3, 2).bool(), kv_stores=[torch.empty(3, 4, 576)]*4, index_rows={},
                                     embeddings={1: (), 3: ()}, moe_weights=lambda i: nullcontext({"layer": i}),
                                     dense_cu_seqlens=torch.tensor([0, 3], dtype=torch.int32) if fresh else None,
                                     max_fresh_length=3 if fresh else None,
                                     decode=False, logit_rows=torch.tensor([2]))
    assert logits.shape == (1, 30) and logits.dtype == torch.float32
    assert calls == [("attention", 0), ("engram", 1), ("attention", 1), ("moe", 1),
                     ("attention", 2), ("moe", 2), ("engram", 3), ("attention", 3), ("moe", 3)]


def test_group_pages_restore_after_chunk(tiny):
    from batchgen.models.hy.hy_v4_flash.serving_compressed_indexer import CompressedPool, PackedIndexPlan
    pool = CompressedPool(3, 2, "cpu")
    indexer = CompressedIndexer(tiny)
    hidden = torch.randn(5, tiny.hidden_size).bfloat16()
    plan = PackedIndexPlan([1], [0], [5], [[2]], "cpu")
    rows = plan.bind(pool)(indexer, hidden, None)
    assert rows[-1, :6].tolist() == [0, 1, 2, 3, 4, -1]
    assert pool.data.nbytes == 3 * 64 * 132
    key = pool.keys[2, 0].view(torch.uint8).clone()
    scale = pool.scales[2, 0].clone()
    assert torch.equal(pool.data[2, :128], key)
    assert pool.data[2, 64*128:64*128+4].view(torch.float32).item() == scale.item()
    pool.publish_pages([2])
    tail = pool.tail.checkpoint(1)
    pool.data.zero_()
    pool.tail.device.zero_()
    pool.restore_pages([2], 1, tail)
    torch.testing.assert_close(pool.keys[2, 0].view(torch.uint8), key)
    torch.testing.assert_close(pool.scales[2, 0], scale)
    torch.testing.assert_close(pool.tail.device[:, 1], tail)


def test_capture_replay_input_contract(monkeypatch):
    from batchgen.models.hy.hy_v4_flash import decode_cuda_graph as graphs
    from batchgen.models.hy.hy_v4_flash.Parallel_Strategy_Manager import HyV4FlashParallelStrategyManager
    from batchgen.cuda_graph.graph_manager import TensorSpec
    from unittest.mock import Mock
    g = graphs.FlashDecodeGraphs()
    manager_mock = Mock()
    g.prepare({1: {"input_ids": torch.ones(1, dtype=torch.int64)}}, Mock())
    g.publish(manager_mock, 0)
    g.device = torch.device("cpu")
    g._specs = {1: {"input_ids": TensorSpec((1,), torch.int64)}}
    with pytest.raises(RuntimeError, match="after readiness"):
        g.prepare({}, None)
    with pytest.raises(ValueError, match="metadata"):
        g.replay(regime="dense", input_ids=torch.ones(1, dtype=torch.int32))
    g.manager.replay.assert_not_called()
    layout = plan_layout(SimpleNamespace(gpu_arch="hopper", world_size=8))
    manager = HyV4FlashParallelStrategyManager(None, SimpleNamespace(Basic_Config=SimpleNamespace(server_layout=layout)),
                                               world_size=8)
    with pytest.raises(ValueError, match="decode layout"):
        manager.prewarm_decode(SimpleNamespace(layout=layout.prefill), None, {})


@pytest.mark.parametrize("length", [0, 3, 4, 263])
def test_prefix_transfer_between_workers(tiny, length):
    from batchgen.models.hy.hy_v4_flash.wrappers import PagedFlashBatch

    def worker():
        kv = [torch.empty((3, 64, tiny.compressed_kv_dim), dtype=torch.bfloat16)
              for _ in tiny.layer_types]
        return PagedFlashBatch(tiny, kv, 3, 2, "cpu")

    src, dst = worker(), worker()
    src.history.commit(0, list(range(length)))
    for i, pool in src.pools.items():
        pool.tail.device[:, 0].fill_(i + 8)
        pool.data[2].fill_(i + 1)
        pool.data[0].fill_(i + 4)
        dst.pools[i].data.fill_(254)
    saved = src.checkpoint(0, length, [2, 0])
    dst.restore(1, [1, 2], saved)
    torch.testing.assert_close(dst.history.device[1], src.history.host[0])
    for i, pool in dst.pools.items():
        torch.testing.assert_close(pool.tail.device[:, 1], src.pools[i].tail.device[:, 0])
        keys = pool.keys.view(torch.uint8)
        n = length // 4
        assert (keys[1, :min(n, 64)] == i + 1).all()
        assert (keys[2, :max(0, n - 64)] == i + 4).all()
        assert (keys[2, max(0, n - 64):] == 254).all()
        assert (pool.scales[1].view(torch.uint8)[:4 * min(n, 64)] == i + 1).all()
    damaged = replace(saved, raw_ids=saved.raw_ids.int())
    with pytest.raises(ValueError, match="history"):
        dst.restore(1, [1, 2], damaged)


@pytest.mark.parametrize("decode_tp,decode_first", [(1, False), (1, True), (2, False), (4, False), (8, False)])
def test_phase_skeleton_and_stream_buffers(tiny, monkeypatch, decode_tp, decode_first):
    from batchgen.config.config import EngineConfig
    from batchgen.models.hy.hy_v4_flash.Parallel_Strategy_Manager import (
        HyV4FlashParallelStrategyManager,
    )
    from batchgen.contracts.phase_lifecycle import ExitMode, PhaseEnterContext, PhaseKey

    cfg = replace(tiny, quantization="bf16", num_attention_heads=8, swa_num_attention_heads=8,
                  n_routed_experts=8, num_local_experts=8, engram=dict(tiny.engram, layer_ids=[]))
    cfg.parameter_server = _phase_weights(cfg)
    engine = EngineConfig()
    engine.Basic_Config.kv_dtype = "bfloat16"
    engine.Basic_Config.server_layout = plan_layout(SimpleNamespace(
        gpu_arch="sm120", world_size=8, decode_attention_tp=decode_tp,
    ))
    pm = HyV4FlashParallelStrategyManager(cfg, engine, local_rank=1, global_rank=1, world_size=8)
    pm.device = torch.device("cpu")
    ep = object()
    monkeypatch.setattr(pm, "_groups", lambda layout: (object(), ep))
    build = pm.build_phase

    def check_lazy_build(*args):
        phase = build(*args)
        if phase.streamed:
            assert phase._buffers is phase._copy_stream is phase._ready is phase._consumed is None
        return phase

    monkeypatch.setattr(pm, "build_phase", check_lazy_build)
    p, d = (PhaseKey(name, "streamed") for name in ("prefill", "decode"))
    ctx = PhaseEnterContext(max_num_seq=4, comm=object())
    if decode_first:
        decode = pm.phase_enter(d, ctx)[0].phase
        pm.phase_exit(d, ExitMode.SUSPEND)
    worker = pm.phase_enter(p, ctx)[0]
    prefill = worker.phase
    buffers = prefill._buffers
    assert len(buffers) == 2 and buffers[0]["gate_up_proj"] is not buffers[1]["gate_up_proj"]
    prefill.ensure_stream_buffers()
    assert prefill._buffers is buffers
    worker.finish_phase()
    assert prefill._buffers is None
    monkeypatch.setattr("batchgen.models.hy.hy_v4_flash.Parallel_Strategy_Manager.forward_packed",
                        lambda *args, **kwargs: prefill._buffers)
    assert prefill.forward(None, rows_per_rank=1) is prefill._buffers
    assert prefill._buffers is not buffers and prefill._buffers is not None
    pm.phase_exit(p, ExitMode.SUSPEND)
    assert prefill._buffers is None
    if not decode_first:
        decode = pm.phase_enter(d, ctx)[0].phase
        pm.phase_exit(d, ExitMode.SUSPEND)

    assert (prefill.model is decode.model) == (decode_tp == 1)
    assert (prefill.embeddings is decode.embeddings) == (decode_tp == 1)
    assert prefill.streamed and not decode.streamed and prefill.experts is not decode.experts
    assert prefill.ep_group is None and decode.ep_group is ep
    assert prefill.expert_start == 0 and decode.expert_start == 1
    assert prefill.experts[1]["gate_up_proj"].shape[0] == 8
    assert decode.experts[1]["gate_up_proj"].shape[0] == 1

    assert pm.phase_enter(p, ctx)[0] is worker and prefill._buffers is not None
    if decode_first:
        pm.phase_exit(d, ExitMode.RETIRE)
        assert prefill.model is decode.model and prefill.embeddings is decode.embeddings
    pm.phase_exit(p, ExitMode.RETIRE)
    assert prefill._buffers is None
    if not decode_first:
        assert pm.phase_enter(d, ctx)[0].phase is decode
        assert decode.model.model.layers[0].self_attn.num_heads == 8 // decode_tp
        pm.phase_exit(d, ExitMode.RETIRE)


@pytest.fixture
def worker_manager(tiny, monkeypatch):
    from batchgen.config.config import EngineConfig
    from batchgen.models.hy.hy_v4_flash.Parallel_Strategy_Manager import HyV4FlashParallelStrategyManager
    from batchgen.models.hy.hy_v4_flash.model import HyV4FlashForCausalLM

    engine = EngineConfig()
    engine.Basic_Config.enable_cuda_graphs = True
    engine.Basic_Config.kv_dtype = "bfloat16"
    engine.Basic_Config.server_layout = plan_layout(SimpleNamespace(gpu_arch="hopper", world_size=1))
    tiny.parameter_server = object()
    pm = HyV4FlashParallelStrategyManager(tiny, engine)
    from batchgen.models.hy.hy_v4_flash.expert_storage import ResidentExperts

    def build(phase, weights, tp, ep):
        assert weights is tiny.parameter_server and tp is ep is None
        return SimpleNamespace(config=tiny, device=torch.device("cpu"), tp_group=tp, rank=0,
                               layout=getattr(pm.layout, phase), model=HyV4FlashForCausalLM(tiny),
                               resident=(ResidentExperts({1: {"w": torch.ones(2)}}, torch.device("cpu"))
                                         if phase == "decode" else None),
                               ensure_stream_buffers=lambda: None, release_stream_buffers=lambda: None)
    monkeypatch.setattr(pm, "build_phase", build)
    return pm


def test_worker_phase_contract(worker_manager):
    from batchgen.contracts.phase_lifecycle import PhaseKey, AdmitContext, PhaseEnterContext, ExitMode, verify_phase_contract
    from batchgen.contracts.model_hooks import verify_model_hooks
    pm = worker_manager
    assert verify_phase_contract(pm) == verify_model_hooks(pm) == []
    p, d = (PhaseKey(k, "streamed") for k in ("prefill", "decode"))
    enter = PhaseEnterContext(max_num_seq=4)
    prefill, task = pm.phase_enter(p, enter)
    assert task == {} and pm.holds_instance("prefill")
    pm.admit(p, AdmitContext(["s1", "s2"]))
    with pytest.raises(RuntimeError, match="exit"):
        pm.phase_enter(d, enter)
    pm.phase_exit(p, ExitMode.SUSPEND)
    decode, _ = pm.phase_enter(d, enter)
    assert decode is not prefill and pm.decode_experts_resident
    pm.admit(d, AdmitContext(["s2"], [3]))
    with pytest.raises(ValueError, match="local_indices"):
        pm.admit(d, AdmitContext(["s2", "s3"], [1, 1]))
    pm.phase_exit(d, ExitMode.SUSPEND)
    assert pm.phase_enter(p, enter)[0] is prefill
    pm.phase_exit(d, ExitMode.RETIRE)
    assert not pm.holds_instance("decode") and pm.model is prefill
    pm.phase_exit(p, ExitMode.RETIRE)
    assert not pm.holds_instance("prefill")
    with pytest.raises(RuntimeError, match="matching"):
        pm.admit(p, AdmitContext(["s1"]))


def test_native_engine_binding(release, monkeypatch):
    from batchgen.models.hy.hy_v4_flash import hy_v4_flash_initializer as module
    from unittest.mock import Mock
    monkeypatch.setattr(module, "load_serving_config", lambda _: release)
    monkeypatch.setattr(torch.cuda, "set_device", Mock())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    native = Mock()
    monkeypatch.setattr(module, "initialize_engine", native)
    owner_tensor = torch.randn(12, 96).bfloat16()
    storage = SimpleNamespace(get_tensor=lambda key: {"weight": owner_tensor})
    args = SimpleNamespace(
        gpu_arch="sm90a", world_size=8, rank=3, device=3, cache_dir="", skeleton_state_dict={},
    )
    init = module.HyV4FlashInitializer(args)
    with pytest.raises(ValueError, match="weights_storage"):
        init.Init(None)
    core, engine, model, rich = init.Init(storage)
    native.assert_called_once_with(engine, model, storage)
    assert core is native.return_value
    assert rich.parameter_server.get_weights("engram")["weight"].data_ptr() == owner_tensor.data_ptr()
    assert engine.Basic_Config.device_torch == torch.device("cuda:3")
    assert engine.Basic_Config.gpu_arch == "hopper"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    with pytest.raises(module.UnsupportedLayoutError, match="planned gpu_arch=hopper, device reports sm120"):
        init.Init(storage)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 3))
    with pytest.raises(module.UnsupportedLayoutError, match="sm103"):
        init.Init(storage)
    native.assert_called_once()
    no_skeleton = module.HyV4FlashInitializer(SimpleNamespace(**{**vars(args), "skeleton_state_dict": None}))
    with pytest.raises(ValueError, match="skeleton_state_dict"):
        no_skeleton.Init(storage)


def test_mapped_embedding_uses_registered_host_pointer(monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import Mock
    import sys
    from batchgen.models.hy.hy_v4_flash.serving_engram import MappedEmbedding
    host = torch.empty(17, 96, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="registered"):
        MappedEmbedding(host, "cuda:0")
    runtime = Mock()
    runtime.cudaHostGetDevicePointer.return_value = (0, 87654321)
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(runtime=runtime))
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda t: t is host)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    for rank in range(8):
        binding = MappedEmbedding(host, torch.device("cuda", rank))
        assert binding.host is host and binding.address == 87654321
    assert all(call.args == (host.data_ptr(), 0) for call in runtime.cudaHostGetDevicePointer.call_args_list)


@pytest.mark.parametrize("world_size", [1, 2])
def test_startup_prewarm_and_rebind(worker_manager, monkeypatch, world_size):
    from batchgen.contracts.phase_lifecycle import PhaseKey, PhaseEnterContext
    from unittest.mock import Mock
    pm = worker_manager
    key = PhaseKey("decode", "streamed")
    model, _ = pm.phase_enter(key, PhaseEnterContext(max_num_seq=2))
    pm.world_size = world_size
    new_group = Mock()
    monkeypatch.setattr(torch.distributed, "new_group", new_group)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: world_size)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    kv = [torch.empty(4, 64, 1, pm.config.compressed_kv_dim, dtype=torch.bfloat16) for _ in pm.config.layer_types]
    pg = SimpleNamespace(config=SimpleNamespace(page_size_tokens=64),
                         get_layer_kv_cache=lambda i: (kv[i], None),
                         get_cuda_graph_page_table_storage=lambda: torch.zeros(2, 8, dtype=torch.int32))
    monkeypatch.setattr(model, "_host", lambda: (None, None))
    with pytest.raises(RuntimeError, match="before readiness"):
        pm.arm_late_compile_guard()
    def capture(inputs, forward):
        assert sorted(inputs) == [1, 2]
        assert all((x["kv_slots"] == -1).all() and (x["host_pages"] == -1).all() for x in inputs.values())
        pm.graphs.publish(graph_manager, 0)
    graph_manager = Mock()
    capturer = Mock(side_effect=pm.graphs.prepare)
    monkeypatch.setattr(pm.graphs, "prepare", capturer)
    pm.prewarm_decode_graphs(pg, decode_buckets=[1, 2])
    capture(pm.graphs.examples, None)
    pm._prefill_prewarmed = True
    pm.arm_late_compile_guard()
    pm.prewarm_decode_graphs(pg, decode_buckets=[1, 2])
    assert capturer.call_count == 1
    if world_size == 1:
        new_group.assert_not_called()
    else:
        new_group.assert_called_once_with(backend="gloo")
        assert model.decode_gloo is new_group.return_value
    kv[0] = kv[0].clone()
    with pytest.raises(ValueError, match="addresses"):
        pm.prewarm_decode_graphs(pg, decode_buckets=[1, 2])


def test_host_side_state_follows_primary_pages(tiny):
    from batchgen.models.hy.hy_v4_flash.host_prefix import FlashHostPages
    from batchgen.models.hy.hy_v4_flash.wrappers import FlashPrefixState
    layers = (0, 2)
    arena = FlashHostPages.create(6, 8, layers, 1, 0)
    ids = torch.arange(21)
    groups = {i: (torch.arange(5 * 132).view(5, 132) + i).byte() for i in layers}
    tails = {i: torch.full((1, 4, 131), float(i+1)) for i in layers}
    end = FlashPrefixState(21, ids[-2:], groups, tails)
    arena.store([5, 2, 4], 0, ids, end)
    first = arena.load([5, 2], 16)
    assert first.raw_ids.tolist() == [14, 15]
    for i in layers:
        torch.testing.assert_close(first.groups[i], groups[i][:4])
        assert first.tails[i].count_nonzero() == 0
    arena.store([3], 16, ids[16:], end, destination_start=0)
    restored = arena.load([5, 2, 3], 21)
    assert restored.raw_ids.tolist() == [19, 20]
    for i in layers:
        torch.testing.assert_close(restored.groups[i], groups[i])
        torch.testing.assert_close(restored.tails[i], tails[i])
    with pytest.raises(ValueError, match="Missing Flash"):
        arena.load([5, 4, 3], 21)


@pytest.mark.parametrize("quant,tp,expected_gib", [
    ("bf16", 1, 21), ("bf16", 2, 20), ("bf16", 4, 20), ("bf16", 8, 20),
    ("fp8", 1, 21), ("fp8", 2, 20), ("fp8", 4, 20), ("fp8", 8, 20),
])
def test_workspace_matches_planner(release, tmp_path, monkeypatch, quant, tp, expected_gib):
    from batchgen.models.hy.hy_v4_flash import hy_v4_flash_initializer as module
    cfg = replace(release, quantization=quant)
    monkeypatch.setattr(module, "load_serving_config", lambda _: cfg)
    monkeypatch.setattr(module, "_device_total_memory_bytes", lambda _: 128 << 30)
    init = module.HyV4FlashInitializer(SimpleNamespace(
        gpu_arch="hopper", world_size=8, cache_dir=tmp_path, gpu_memory_frac=0.90,
        prefill_attention_tp=tp, prefill_moe_mode="resident_ep",
    ))
    assert module.hy4_flash_prefill_prefix_pool_workspace_bytes(cfg, tp, 8, quant, 131072) == expected_gib << 30
    assert init.engine_config.Module_Batching_Config.prefill_prefix_pool_workspace_bytes == expected_gib << 30
    assert module.hy4_flash_prefill_prefix_pool_workspace_bytes(cfg, tp, 8, quant, 1) == 3 << 30


@pytest.mark.parametrize("tp,ep,q,n", [(0, 8, "bf16", 1), (4, 3, "bf16", 1),
                                      (4, 8, "fp8", 1), (4, 8, "bf16", -1)])
def test_workspace_refuses_invalid_geometry(release, tp, ep, q, n):
    from batchgen.models.hy.hy_v4_flash.hy_v4_flash_initializer import hy4_flash_prefill_prefix_pool_workspace_bytes
    with pytest.raises(ValueError, match="workspace layout"):
        hy4_flash_prefill_prefix_pool_workspace_bytes(release, tp, ep, q, n)


@pytest.mark.parametrize("world_size,device_gib,expected_cap,expected_ws_gib", [
    (4, 71.12, 65_536, 15),
    (8, 71.12, 0, 21),
    (4, 141.0, 0, 21),
])
def test_resident_ep_prefill_token_cap_scales_with_device_memory(
    release, tmp_path, monkeypatch, world_size, device_gib, expected_cap, expected_ws_gib
):
    from batchgen.models.hy.hy_v4_flash import hy_v4_flash_initializer as module
    cfg = replace(release, quantization="fp8")
    monkeypatch.setattr(module, "load_serving_config", lambda _: cfg)
    monkeypatch.setattr(module, "_device_total_memory_bytes", lambda _: int(device_gib * (1 << 30)))
    init = module.HyV4FlashInitializer(SimpleNamespace(
        gpu_arch="sm120", world_size=world_size, cache_dir=tmp_path,
        prefill_attention_tp=1, decode_attention_tp=1,
        prefill_moe_mode="resident_ep", gpu_memory_frac=0.90,
    ))
    batching = init.engine_config.Module_Batching_Config
    assert batching.resident_ep_prefill_token_cap == expected_cap
    assert batching.prefill_prefix_pool_workspace_bytes == expected_ws_gib << 30


def test_resident_ep_cap_refuses_unusable_budget(release, monkeypatch):
    from batchgen.models.hy.hy_v4_flash import hy_v4_flash_initializer as module
    cfg = replace(release, quantization="fp8")
    layout = plan_layout(SimpleNamespace(gpu_arch="sm120", world_size=4, prefill_moe_mode="resident_ep"))
    schema = text_schema(cfg)
    # BF16 scales are published at two bytes per element and resident at four.
    expected = sum(
        (entry.byte_size * (2 if name.endswith("_scale_inv") else 1)) // (4 if ".mlp.experts." in name else 1)
        for name, entry in schema.items() if not name.endswith(".multi_head_embedding.embedding.weight")
    )
    assert module.resident_gpu_weight_bytes(schema, 1, 4) == expected
    minimum = module.hy4_flash_prefill_prefix_pool_workspace_bytes(cfg, 1, 4, "fp8", 8192)

    def cap(available, fraction):
        return module.resident_ep_prefill_token_cap_for_device(
            cfg, schema, layout.prefill, default_cap=131072,
            device_total_bytes=expected + available, gpu_memory_frac=fraction,
        )

    assert cap(minimum, 1.0) == 8192
    with pytest.raises(ValueError, match="cannot fit"):
        cap(minimum - 1, 1.0)
    for fraction in (0, -1, 1.1):
        with pytest.raises(ValueError, match="gpu_memory_frac"):
            cap(minimum, fraction)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(ValueError, match="CUDA device 1 unavailable"):
        module._device_total_memory_bytes(1)


def test_admission_restores_host_prefix_before_decode(worker_manager, monkeypatch):
    from batchgen.contracts.phase_lifecycle import AdmitContext, PhaseKey, PhaseEnterContext
    from batchgen.models.wrappers.attention import AttnWrapperBase
    from batchgen.models.hy.hy_v4_flash.host_prefix import FlashHostPages
    from batchgen.models.hy.hy_v4_flash.wrappers import FlashPrefixState, PagedFlashBatch
    pm = worker_manager
    key = PhaseKey("decode", "streamed")
    model, _ = pm.phase_enter(key, PhaseEnterContext(max_num_seq=2))
    kv = [torch.empty(3, 64, pm.config.compressed_kv_dim, dtype=torch.bfloat16) for _ in pm.config.layer_types]
    state = PagedFlashBatch(pm.config, kv, 3, 2, "cpu")
    model.widths, model.free_pages, model.state = (2,), [0, 2], state
    model.group_table = torch.zeros(2, 3, dtype=torch.int32)
    host = FlashHostPages.create(6, 8, state.pools, 1, 0)
    groups = {i: torch.full((2, 132), i + 1, dtype=torch.uint8) for i in state.pools}
    tails = {i: torch.full((1, 4, 131), float(i + 1)) for i in state.pools}
    host.store([4, 1], 0, torch.arange(9), FlashPrefixState(9, torch.tensor([7, 8]), groups, tails))
    view = SimpleNamespace(build_page_table=lambda sids: [[4, 1] for _ in sids])
    monkeypatch.setattr(model, "_host", lambda: (view, host))
    ps = SimpleNamespace(cur_batch=[123], position_ids=torch.tensor([[9]]))
    monkeypatch.setattr(AttnWrapperBase, "current_phase_state", lambda: ps)
    pm.admit(key, AdmitContext(["sequence"], [1]))
    pm.on_decode_step_metadata(None, 2048)
    assert model.bound[123].pages == [2]
    assert state.history.device[0].tolist() == [7, 8]
    for i, pool in state.pools.items():
        assert torch.equal(pool.keys[2, :2].view(torch.uint8), groups[i][:, :128])
        torch.testing.assert_close(pool.tail.device[:, 0], tails[i])
    ps.position_ids = None
    pm.on_decode_step_metadata(None, 2048)  # Only the configure-time call reads the prefix.


def test_materialized_parent_restores_only_from_current_wave(monkeypatch):
    from batchgen.contracts import phase_state
    pool = object()
    wave = SimpleNamespace(pool=pool, segment_host_pages={1: {0: [7, 0]}, 9: {0: [4]}})
    owner = SimpleNamespace(_prefill_pool_wave=wave)
    monkeypatch.setattr(phase_state, "_current_owner", lambda: owner)
    assert phase_state.materialized_prefix_host_pages(pool, (1, 9)) == [7, 0, 4]
    with pytest.raises(ValueError, match="active pool wave"):
        phase_state.materialized_prefix_host_pages(object(), (1,))
    with pytest.raises(KeyError):
        phase_state.materialized_prefix_host_pages(pool, (8,))


def test_select_rows_int32_positions_with_padding():
    from batchgen.models.hy.hy_v4_flash.serving_compressed_indexer import select_rows
    logits = torch.randn(3, 600, dtype=torch.float32)
    positions = torch.tensor([-1, 10, 2100], dtype=torch.int32)
    selected = select_rows(logits, positions)
    assert selected.shape == (3, 2048) and selected.dtype == torch.int32
    assert (selected[0] == -1).all()
    assert selected[1, :11].tolist() == list(range(11))
    assert (selected[1, 11:] == -1).all()
    assert (selected[2, :2045] >= 0).all()
    assert (selected[2, 2045:] == -1).all()


def test_resident_ep_prefill_requires_matching_attention_tp():
    from batchgen.contracts.parallel_declaration import UnsupportedLayoutError
    from batchgen.models.hy.hy_v4_flash.Parallel_Strategy_Manager import FlashPhase
    layout = plan_layout(SimpleNamespace(gpu_arch="hopper", world_size=8, prefill_moe_mode="resident_ep"))
    assert layout.prefill.attention.group_size == 1 and layout.decode.attention.group_size == 1
    with pytest.raises(UnsupportedLayoutError, match="matching prefill_attention_tp and decode_attention_tp"):
        plan_layout(SimpleNamespace(gpu_arch="hopper", world_size=8, prefill_moe_mode="resident_ep",
                                    prefill_attention_tp=1, decode_attention_tp=8))
    stub = SimpleNamespace(
        config=object(), layout=layout.decode, rank=0, tp_group=None, ep_group=object(),
        device=torch.device("cpu"), streamed=False, expert_start=0,
        embeddings={0: object()}, experts={1: {}}, model=object(),
        resident=SimpleNamespace(arena=SimpleNamespace(is_mapped=True)),
    )
    peer = FlashPhase.alias(stub, layout.prefill)
    assert peer.layout is layout.prefill and peer.model is stub.model and peer.experts is stub.experts


def test_decode_completed_row_skip_and_boundary_retire(worker_manager, monkeypatch):
    from batchgen.contracts.phase_lifecycle import AdmitContext, PhaseKey, PhaseEnterContext
    from batchgen.models.wrappers.attention import AttnWrapperBase
    from batchgen.models.hy.hy_v4_flash.host_prefix import FlashHostPages
    from batchgen.models.hy.hy_v4_flash.wrappers import FlashPrefixState, PagedFlashBatch
    pm = worker_manager
    pm.engine_config.Basic_Config.enable_cuda_graphs = False
    key = PhaseKey("decode", "streamed")
    model, _ = pm.phase_enter(key, PhaseEnterContext(max_num_seq=2))
    kv = [torch.empty(3, 64, pm.config.compressed_kv_dim, dtype=torch.bfloat16) for _ in pm.config.layer_types]
    state = PagedFlashBatch(pm.config, kv, 4, 2, "cpu")
    model.widths, model.free_pages, model.state = (2,), [0, 1, 2, 3], state
    model.group_table = torch.zeros(2, 4, dtype=torch.int32)
    page_table = torch.zeros(2, 4, dtype=torch.int32)
    model.kv_manager = SimpleNamespace(
        config=SimpleNamespace(page_size_tokens=64),
        get_cuda_graph_page_table_storage=lambda: page_table,
        get_cuda_graph_page_table=lambda: page_table,
        _gpu_page_table_manager=SimpleNamespace(seq_id_to_slot={10: 0, 20: 1}),
    )
    host = FlashHostPages.create(6, 8, state.pools, 1, 0)
    groups = {i: torch.full((1, 132), i + 1, dtype=torch.uint8) for i in state.pools}
    tails = {i: torch.full((1, 4, 131), float(i + 1)) for i in state.pools}
    host.store([4], 0, torch.arange(5), FlashPrefixState(5, torch.tensor([3, 4]), groups, tails))
    host.store([2], 0, torch.arange(5), FlashPrefixState(5, torch.tensor([1, 2]), groups, tails))
    host_tables = {10: [4], 20: [2]}
    build_calls = []
    view = SimpleNamespace(
        build_page_table=lambda sids: (build_calls.append(tuple(sids)), [host_tables[s] for s in sids])[1]
    )
    monkeypatch.setattr(model, "_host", lambda: (view, host))
    state.decode_kv_staging = torch.zeros((pm.config.num_hidden_layers, 2, pm.config.compressed_kv_dim), dtype=torch.bfloat16)
    committed_rows = {i: torch.full((pm.config.compressed_kv_dim,), float(i + 3), dtype=torch.bfloat16)
                      for i in range(pm.config.num_hidden_layers)}
    recorded = []
    def fake_decode(phase, **kw):
        recorded.append(kw)
        # Mirror append_and_stage_mla_kernel semantics: live writes new_kv, frozen mirrors committed cache.
        for i in range(pm.config.num_hidden_layers):
            if kw["kv_slots"][0].item() >= 0:
                state.decode_kv_staging[i, 0].copy_(committed_rows[i])
            elif kw["stage_kv_slots"][0].item() >= 0:
                state.decode_kv_staging[i, 0].copy_(committed_rows[i])
            else:
                state.decode_kv_staging[i, 0].zero_()
        return torch.zeros(2, 30)
    monkeypatch.setattr(state, "decode", fake_decode)
    appended = []
    ps = SimpleNamespace(
        cur_batch=[10], position_ids=torch.tensor([[5]]),
        kv_append_callback=lambda layer, k, v: appended.append((layer, k.clone())),
    )
    monkeypatch.setattr(AttnWrapperBase, "current_phase_state", lambda: ps)
    pm.admit(key, AdmitContext(["seq10"], [0]))
    pm.on_decode_step_metadata(None, 2048)
    # Advance live steps 5 -> 6 -> 7, then freeze position at 7 past host page capacity (8 tokens).
    for pos in (5, 6, 7, 7, 7, 7):
        model._decode(torch.tensor([1]), torch.tensor([[pos]]), [10], pos + 1)
    assert recorded[0]["positions"][0].item() == 5 and recorded[0]["host_pages"][0].item() == 4
    assert recorded[2]["positions"][0].item() == 7 and recorded[2]["host_pages"][0].item() == 4
    # Completed-row skip: frozen position must be masked to -1, stage_kv_slots stays unmasked,
    # and kv_append_callback still receives the committed cache bytes.
    for step_kw in recorded[3:]:
        assert step_kw["positions"][0].item() == -1
        assert step_kw["host_pages"][0].item() == -1
        assert step_kw["kv_slots"][0].item() == -1
        assert step_kw["state_slots"][0].item() == -1
        assert step_kw["stage_kv_slots"][0].item() == recorded[2]["kv_slots"][0].item()
    # Frozen steps at host capacity must not repeatedly rebuild host page table (P2-F).
    # Expected calls: restore_decode_rows (1) + first step (1) + first cap check (1) = 3.
    assert len(build_calls) <= 3
    for layer, k_val in appended[-pm.config.num_hidden_layers:]:
        assert torch.equal(k_val.reshape(-1), committed_rows[layer])
    # Mid-round page boundary retires seq 10 and integrates seq 20 into freed slot 0.
    ps.cur_batch = [20]
    ps.position_ids = torch.tensor([[5]])
    pm.on_decode_step_metadata(None, 2048)
    assert 10 not in model.bound and 20 in model.bound and model.bound[20].slot == 0


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA RMSNorm requires a GPU"))])
@pytest.mark.parametrize("hidden", [3072, 4096])
def test_vectorized_carrier_matches_channel_loop(device, hidden, tiny, monkeypatch):
    import math
    from batchgen.models.hy.hy_v4_flash.engram import EPS, Engram
    from batchgen.models.hy.hy_v4_flash.serving_engram import stack_carrier_weights, update_carrier

    torch.manual_seed(29)
    module = Engram(replace(tiny, hidden_size=hidden), 2).bfloat16().to(device)
    for norm in [*module.norm_key, *module.norm_query]:
        norm.weight.data.normal_()
    for scale in module.unified_per_hc_scales:
        scale.data.normal_()
    def rand(*size):
        return torch.randn(size, dtype=torch.bfloat16, device=device)
    carrier, lookup = rand(7, 4, hidden), rand(7, 32)
    projection, bias = rand(5 * hidden, 32), rand(5 * hidden)
    buckets = torch.zeros(7, 16, device=device, dtype=torch.int32)
    buckets[2] = -1
    buckets[5, :8] = -1
    binding = SimpleNamespace(gather_norm=lambda *_: lookup)
    projected = torch.nn.functional.linear(lookup, projection, bias).unflatten(-1, (5, hidden))
    value = projected[:, 4].float()
    signal = module.unified_pre_gamma * value * torch.rsqrt(value.square().mean(-1, keepdim=True) + EPS)
    reference = carrier.clone()
    for c in range(4):
        key = module.norm_key[c](projected[:, c]).bfloat16()
        query = module.norm_query[c](carrier[:, c]).bfloat16()
        dot = ((key * query).sum(-1).float() / math.sqrt(hidden)).bfloat16()
        root = (dot.sign() * dot.float().abs().clamp_min(1e-6).sqrt()).bfloat16()
        delta = ((root.sigmoid().float()[:, None] + module.unified_per_hc_scales[c]) * signal).bfloat16()
        reference[:, c] = torch.where((buckets >= 0).any(1)[:, None], carrier[:, c] + delta, carrier[:, c])
    actual = update_carrier(module, carrier, buckets, binding, rand(16, 2), projection, bias,
                            stack_carrier_weights(module))
    assert torch.equal(actual, reference)
    monkeypatch.setattr("batchgen.models.hy.hy_v4_flash.serving_engram.CARRIER_CHUNK_ROWS", 3)
    chunked = update_carrier(module, carrier, buckets, binding, rand(16, 2), projection, bias,
                             stack_carrier_weights(module))
    assert torch.equal(chunked, reference)


def test_global_decode_bucket_and_regime(worker_manager, monkeypatch):
    from batchgen.contracts.phase_lifecycle import PhaseEnterContext, PhaseKey
    from unittest.mock import Mock
    pm = worker_manager
    model, _ = pm.phase_enter(PhaseKey("decode", "streamed"), PhaseEnterContext(max_num_seq=13))
    bind = Mock()
    monkeypatch.setattr(model, "bind_decode_pool", bind)
    pm.prewarm_decode_graphs(None)
    model.widths = bind.call_args.args[1]
    assert model.widths == (1, 2, 4, 8, 13)
    model.config.index_topk = 2048
    for n, expected in ((0, 1), (1, 1), (2, 2), (3, 4), (8, 8), (9, 13), (13, 13)):
        assert model._decode_shape(n, 2048) == (expected, "dense")
        assert model._decode_shape(n, 2049) == (expected, "sparse")
    with pytest.raises(ValueError, match="capacity"):
        model._decode_shape(14, 0)

    # The longest sequence and fullest bucket can come from different ranks,
    # synced once per scheduling boundary (zero Gloo calls on steady steps).
    pm.world_size = 2
    model.decode_gloo = object()
    model.step_maxima = torch.empty(2, dtype=torch.int64)
    gloo_calls = 0
    remote = [6, 2047]
    def remote_max(tensor, *, op, group):
        nonlocal gloo_calls
        gloo_calls += 1
        assert group is model.decode_gloo and op == torch.distributed.ReduceOp.MAX
        assert tensor.device.type == "cpu" and tensor.dtype == torch.int64
        torch.maximum(tensor, torch.tensor(remote, dtype=torch.int64), out=tensor)
    monkeypatch.setattr(torch.distributed, "all_reduce", remote_max)
    assert model._decode_shape(0, 0) == (8, "dense")
    assert gloo_calls == 1
    # Steady decode steps advance max_seqlen deterministically without Gloo.
    assert model._decode_shape(0, 0) == (8, "dense")
    assert model._decode_shape(0, 0) == (8, "sparse")
    assert gloo_calls == 1
    with pytest.raises(RuntimeError, match="boundary-synced max"):
        model._decode_shape(10, 2048)
    # Boundary update via set_rank_token_counts triggers one resync.
    remote[:] = [6, 2049]
    pm.set_rank_token_counts(torch.tensor([10, 6]))
    assert model._decode_shape(10, 2048) == (13, "sparse")
    assert gloo_calls == 2


def test_compressed_decode_transition_updates_before_selection(monkeypatch):
    import sys
    from unittest.mock import MagicMock, Mock
    from batchgen.models.hy.hy_v4_flash import serving_compressed_indexer as index

    pool = index.CompressedPool(9, 1, "cpu")
    group_table = torch.arange(9, dtype=torch.int32)[None]
    slots = torch.tensor([0, -1], dtype=torch.int32)
    table = group_table.expand(2, -1).contiguous()
    write = MagicMock()
    calls = []
    def write_state(data, tail, raw, keys, scales, pos, *args):
        calls.append("write")
        # CPU stand-in for the Triton store. Verify source buffers and the
        # handoff at the last completed group before sparse decoding.
        assert data is pool.data and tail is pool.tail.device and pos[1] == -1
        tail[0, 0, pos[0] % 4, :128].copy_(raw[0])
        if pos[0] % 4 == 3:
            pool.keys.view(torch.uint8)[7, 63].copy_(keys[0, 0])
    write.__getitem__.return_value.side_effect = write_state
    monkeypatch.setitem(sys.modules, "batchgen_kernels.triton.hy4_flash",
                        SimpleNamespace(index_decode_write_kernel=write))
    def plan(**kwargs):
        return SimpleNamespace(topk=kwargs["topk"], max_context_len=kwargs["max_seqlen"])
    monkeypatch.setitem(sys.modules, "batchgen_kernels.attention.dsa.paged_mqa_logits",
                        SimpleNamespace(plan_paged_mqa_logits=plan))
    def logits(q, cache, weights, guarded, blocks, plan, meta):
        calls.append("score")
        assert plan.topk == 511 and cache.data_ptr() == pool.data.data_ptr()
        return torch.arange(plan.max_context_len).float().expand(2, -1)
    scorer = SimpleNamespace(paged_mqa_step_prologue_out=Mock(return_value=object()),
                             deep_gemm_paged_mqa_logits=logits)
    monkeypatch.setitem(sys.modules, "batchgen_kernels.attention.dsa.paged_mqa_scorer", scorer)
    def transform(x, pos, rope):
        return x.to(torch.float8_e4m3fn), torch.ones_like(x[..., :1], dtype=torch.float32)
    monkeypatch.setattr(index, "transform", transform)
    hidden = torch.ones(2, 128, dtype=torch.bfloat16)
    query = Mock(return_value=torch.ones(2, 16 * 128))
    indexer = SimpleNamespace(token_key_norm=lambda x: x, token_key_projection=lambda x: x,
                              pool=lambda x: x[:, -1], rope=None, query_projection=query,
                              head_weight_projection=lambda x: x.new_ones((2, 16)))
    for regime, last in (("dense", 2047), ("sparse", 2048)):
        pos = torch.tensor([last, -1], dtype=torch.int32)
        dense, prepared = index.prepare_decode_index(regime, pos, slots, table)
        rows = pool.bind_decode(pos, slots, table, slots, dense, prepared)(indexer, hidden, hidden)
        assert (rows[1] == -1).all()
        if regime == "dense":
            query.assert_not_called()
            scorer.paged_mqa_step_prologue_out.assert_not_called()
            assert torch.equal(rows[0], torch.arange(2048))
            assert (pool.keys[7, 63].float() == 1).all()
        else:
            query.assert_called_once()
            scorer.paged_mqa_step_prologue_out.assert_called_once()
            assert torch.equal(rows[0, :2045], torch.arange(4, 2049))
            assert (rows[0, 2045:] == -1).all()
    assert calls == ["write", "write", "score"]


@pytest.mark.parametrize("n, rows_per_rank, tp_size, tp_rank", [(3, 4, 1, 0), (0, 2, 1, 0),
                                                                 (5, 3, 2, 1)])
@pytest.mark.parametrize("k, row_bytes", [(6, 3120), (16, 3200)])
def test_single_gather_ep_matches_separate_fields(monkeypatch, n, rows_per_rank, tp_size, tp_rank, k, row_bytes):
    from batchgen.models.hy.hy_v4_flash import serving_moe as moe
    from batchgen.models.hy.hy_v4_flash.moe_tp_reshard import scatter_rows
    from batchgen.models.hy.hy_v4_flash.fused_ops import pack_router_tokens

    # Distinct peer payload and mixed local/nonlocal routes exercise byte
    # offsets, rank order, padding, and both signs of the local-ID filter.
    torch.manual_seed(15)
    h, expert_start = 1536, 3
    hidden = torch.randn(n, h).bfloat16()
    live = torch.arange(n) % 2 == 0
    local = scatter_rows(hidden, tp_size, tp_rank)
    valid = scatter_rows(live, tp_size, tp_rank)
    weights = torch.randn(len(local), k)
    ids = torch.arange(k).expand(len(local), k).contiguous()
    module = SimpleNamespace(gate=lambda _: (weights, ids), routed_expert_down_proj=lambda x: x,
                             routed_expert_up_proj=lambda x: x, shared_experts=lambda x: x,
                             combine_output_norm=lambda x: x)
    peer = torch.randn(rows_per_rank, h).bfloat16()
    peer_w = torch.randn(rows_per_rank, k)
    peer_ids = torch.arange(k - 1, -1, -1).expand(rows_per_rank, k).contiguous().int()
    pad = (0, 0, 0, rows_per_rank - len(local))
    ref_x = torch.cat((torch.nn.functional.pad(local, pad), peer))
    ref_w = torch.cat((torch.nn.functional.pad(weights.masked_fill(~valid[:, None], 0), pad), peer_w))
    ref_ids = torch.cat((torch.nn.functional.pad(ids.masked_fill(~valid[:, None], -1), pad, value=-1),
                         peer_ids))
    owned = (ref_ids >= expert_start) & (ref_ids < expert_start + 2)
    ref_local = torch.where(owned, ref_ids - expert_start, -1)
    ref_w = ref_w.masked_fill(~owned, 0)
    def evaluate(x, w, routes):
        return (x.float() * ((routes + 1) * w).sum(1, keepdim=True)).bfloat16()
    expected = evaluate(ref_x, ref_w, ref_local)
    group = object()
    calls = []
    def gather(dst, send, *, group):
        calls.append("gather")
        assert send.is_contiguous() and send.dtype == torch.uint8 and send.shape == (rows_per_rank, row_bytes)
        # Inspect the wire IDs before the receiver can filter them.
        wire_ids = send[:, h * 2 + k * 4:].view(torch.int32)
        assert torch.equal(wire_ids, ref_ids[:rows_per_rank])
        dst.copy_(torch.cat((send, pack_router_tokens(peer, peer_w, peer_ids).view(torch.uint8))))
    def routed(x, w, routes, experts):
        assert torch.equal(x, ref_x) and torch.equal(w, ref_w) and torch.equal(routes, ref_local)
        return evaluate(x, w, routes)
    def scatter(dst, partial, *, group):
        calls.append("scatter")
        assert torch.equal(partial, expected)
        dst.copy_(partial[:rows_per_rank])
    monkeypatch.setattr(moe.dist, "get_world_size", lambda _: 2)
    monkeypatch.setattr(moe.dist, "all_gather_into_tensor", gather)
    monkeypatch.setattr(moe.dist, "reduce_scatter_tensor", scatter)
    monkeypatch.setattr(moe, "routed_shard", routed)
    monkeypatch.setattr(moe, "all_gather_rows", lambda local, *args: local)
    actual = moe.latent_moe(module, hidden, experts=SimpleNamespace(gate_up_proj=torch.empty(2)),
                            ep_group=group, tp_group=None, tp_size=tp_size, tp_rank=tp_rank,
                            expert_start=expert_start, rows_per_rank=rows_per_rank, live_mask=live)
    assert torch.equal(actual, expected[:len(local)] + local)
    assert calls == ["gather", "scatter"]


def test_bf16_routed_shard_masks_nonlocal_and_padded_weights(release, monkeypatch):
    import sys
    from unittest.mock import Mock
    from batchgen.models.hy.hy_v4_flash.serving_moe import routed_shard

    e = release.n_routed_experts // 8
    k = release.num_experts_per_tok
    local = torch.arange(k, dtype=torch.int32).repeat(2, 1)
    local[0, :5] = torch.tensor([-1, -e, e, e + 1, e - 1])
    local[1].fill_(-1)  # Padded or frozen row.
    weights = torch.arange(1, 2 * k + 1, dtype=torch.float32).view(2, k)
    expected = weights.clone()
    expected[0, :4] = 0
    expected[1].zero_()

    x = torch.zeros(2, release.routed_expert_hidden_size, dtype=torch.bfloat16)
    experts = SimpleNamespace(gate_up_proj=x.new_empty(e, 2, 1), down_proj=x.new_empty(e, 1, 1))
    kernel = Mock(return_value=x)
    monkeypatch.setitem(sys.modules, "batchgen_kernels.triton.fused_moe_bf16",
                        SimpleNamespace(fused_moe_bf16=kernel))
    routed_shard(x, weights, local, experts)
    kernel.assert_called_once()
    _, _, _, actual, ids = kernel.call_args.args
    assert actual.dtype == weights.dtype and torch.equal(actual, expected)
    assert torch.equal(ids, local)
    assert kernel.call_args.kwargs == {"swiglu_limit": 10.0}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Hopper expert kernels require CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("local_experts, k", [(16, 6), (64, 16)])
def test_routed_shard_skips_masked_experts(dtype, local_experts, k):
    from batchgen.models.hy.hy_v4_flash.serving_moe import routed_shard

    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("Hopper expert kernels require SM90")
    torch.manual_seed(19)
    def matrix(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16).to(dtype)
    experts = SimpleNamespace(gate_up_proj=matrix(local_experts, 256, 128),
                              down_proj=matrix(local_experts, 128, 128),
                              gate_up_proj_scale_inv=torch.ones(local_experts, 2, 1, device="cuda"),
                              down_proj_scale_inv=torch.ones(local_experts, 1, 1, device="cuda"))
    x = torch.randn(32, 128, device="cuda", dtype=torch.bfloat16)
    ids = torch.arange(len(x) * k, device="cuda", dtype=torch.int32).view(len(x), k) % local_experts
    weights = torch.rand(32, k, device="cuda")
    baseline = routed_shard(x, weights, ids, experts)
    live = torch.arange(len(x), device="cuda") % 3 != 1
    masked = routed_shard(x, weights.masked_fill(~live[:, None], 0),
                          ids.masked_fill(~live[:, None], -1), experts)
    assert torch.equal(masked[live], baseline[live])
    assert (masked[~live] == 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="paged FP8 scorer requires Hopper")
def test_hopper_dense_to_sparse_index_state(tiny):
    from batchgen.models.hy.hy_v4_flash.serving_compressed_indexer import CompressedPool, prepare_decode_index

    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("paged FP8 scorer requires SM90")
    torch.manual_seed(31)
    cfg = replace(tiny, index_n_heads=16, index_topk=2048,
                  compressed_indexer=dict(tiny.compressed_indexer, num_attention_heads=16,
                                          group_topk=512, candidate_topk=2048))
    indexer = CompressedIndexer(cfg).cuda()
    table = torch.arange(9, device="cuda", dtype=torch.int32)[None].repeat(2, 1)
    slots = torch.tensor([0, -1], device="cuda", dtype=torch.int32)
    switched, reference = (CompressedPool(9, 2, "cuda") for _ in range(2))
    for pool in (switched, reference):
        pool.data.zero_()
        pool.scales.fill_(1)
    for position in (2047, 2048):
        pos = torch.tensor([position, -1], device="cuda", dtype=torch.int32)
        hidden = torch.randn(2, cfg.hidden_size, device="cuda", dtype=torch.bfloat16)
        latent = torch.randn(2, cfg.q_lora_rank, device="cuda", dtype=torch.bfloat16)
        results = []
        for pool, regime in ((switched, "dense" if position == 2047 else "sparse"), (reference, "sparse")):
            metadata = prepare_decode_index(regime, pos, slots, table)
            results.append(pool.bind_decode(pos, slots, table, slots, *metadata)(indexer, hidden, latent))
        assert torch.equal(*results)
        assert (results[0][1] == -1).all()
        assert torch.equal(switched.data, reference.data)
        assert torch.equal(switched.tail.device, reference.tail.device)


def test_fused_ihc_wrappers_match_eager_with_real_rmsnorm(tiny):
    from batchgen.models.hy.hy_v4_flash.layers import HyV4HCPre, HyV4RMSNorm
    from batchgen.models.hy.hy_v4_flash.wrappers import _ihc_post_and_pre, _ihc_pre

    torch.manual_seed(42)
    hc = HyV4HCPre(tiny)
    norm = HyV4RMSNorm(tiny.hidden_size, eps=tiny.rms_norm_eps)
    carrier = torch.randn(4, 4, tiny.hidden_size, dtype=torch.bfloat16)
    x_eager, gate_eager = _ihc_pre(carrier, hc, norm, use_fused=False)
    x_fused, gate_fused = _ihc_pre(carrier, hc, norm, use_fused=True)
    torch.testing.assert_close(x_fused, x_eager, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(gate_fused, gate_eager, rtol=1e-4, atol=1e-4)

    sub_out = torch.randn(4, tiny.hidden_size, dtype=torch.bfloat16)
    c_eager = carrier.clone()
    c_fused = carrier.clone()
    x2_eager, g2_eager = _ihc_post_and_pre(sub_out, c_eager, gate_eager, hc, norm, use_fused=False)
    x2_fused, g2_fused = _ihc_post_and_pre(sub_out, c_fused, gate_fused, hc, norm, use_fused=True)
    torch.testing.assert_close(c_fused, c_eager, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(x2_fused, x2_eager, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(g2_fused, g2_eager, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Hopper FP8 masked vs contiguous parity requires CUDA")
@pytest.mark.parametrize("m", [24, 128, 512, 1024])
def test_hopper_fp8_masked_matches_contiguous(m):
    from types import SimpleNamespace
    from batchgen.models.hy.hy_v4_flash.serving_moe import _grouped_fp8_contiguous, _grouped_fp8_masked

    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("DeepGEMM FP8 requires SM90")
    torch.manual_seed(7 + m)
    if m >= 512:
        # Production HY4-Flash EP=8 shape with hot-expert skew and non-local (-1) slots.
        e_local, h, n, k = 64, 1024, 512, 8
    else:
        e_local, h, n, k = 8, 256, 256, 4
    w13 = (torch.randn(e_local, 2 * n, h, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    w2 = (torch.randn(e_local, h, n, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    # Randomize per-block weight scales so scale-layout/indexing mismatches cannot hide.
    s13 = torch.empty((e_local, (2 * n) // 128, h // 128), device="cuda", dtype=torch.float32).uniform_(0.1, 0.6)
    s2 = torch.empty((e_local, h // 128, n // 128), device="cuda", dtype=torch.float32).uniform_(0.1, 0.6)
    experts = SimpleNamespace(
        gate_up_proj=w13, gate_up_proj_scale_inv=s13,
        down_proj=w2, down_proj_scale_inv=s2,
    )
    x = torch.randn(m, h, device="cuda", dtype=torch.bfloat16)
    if m >= 512:
        # Distinct experts per token across global EP=8 space, keeping local hits and -1 misses.
        global_ids = torch.stack([torch.randperm(e_local * 8, device="cuda")[:k] for _ in range(m)]).to(torch.int32)
        ids = torch.where(global_ids < e_local, global_ids, torch.full_like(global_ids, -1))
        # Inject hot-expert skew on expert 0 while preserving per-token uniqueness.
        dup_mask = (ids[:128] == 0).any(dim=1)
        ids[:128, 0] = torch.where(dup_mask, ids[:128, 0], torch.zeros(128, device="cuda", dtype=torch.int32))
        weights = torch.where(ids >= 0, torch.softmax(torch.randn(m, k, device="cuda"), dim=-1), 0.0)
    else:
        ids = torch.stack([torch.randperm(e_local, device="cuda")[:k] for _ in range(m)]).to(torch.int32)
        weights = torch.softmax(torch.randn(m, k, device="cuda"), dim=-1)
    out_masked = _grouped_fp8_masked(x, weights, ids, experts)
    out_contig = _grouped_fp8_contiguous(x, weights, ids, experts)
    torch.testing.assert_close(out_masked, out_contig, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Hopper CUDA arena round-trip requires CUDA")
def test_hopper_arena_batch_store_restore_parity(tiny):
    from batchgen.models.hy.hy_v4_flash.host_prefix import FlashHostPages
    from batchgen.models.hy.hy_v4_flash.wrappers import PagedFlashBatch

    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("Zero-copy arena kernels require SM90")
    torch.manual_seed(11)
    page_tokens = 64
    device = torch.device("cuda:0")
    # Allocate enough device group pages for a >64-group (260-token) multi-group-page sequence.
    src = PagedFlashBatch(tiny, [torch.empty((8, page_tokens, tiny.compressed_kv_dim),
                                             dtype=torch.bfloat16, device=device)
                                 for _ in tiny.layer_types], 12, 4, device)
    dst = PagedFlashBatch(tiny, [torch.empty((8, page_tokens, tiny.compressed_kv_dim),
                                             dtype=torch.bfloat16, device=device)
                                 for _ in tiny.layer_types], 12, 4, device)
    layers = sorted(src.pools)
    assert layers, "tiny config must include at least one DSA layer"
    host_gpu = FlashHostPages.create(16, page_tokens, layers, world=1, rank=0)
    host_gpu.map_device(0)
    try:
        host_cpu = FlashHostPages.create(16, page_tokens, layers, world=1, rank=0)
        for layer in layers:
            src.pools[layer].data.copy_(torch.randint(1, 200, src.pools[layer].data.shape, dtype=torch.uint8, device=device))
            src.pools[layer].tail.device.uniform_(-1.0, 1.0)
        # Cover: (0) multi-group-page partial tail (260 tok = 65 groups across 2 group pages),
        # (1) page-aligned root (64 tok), (2) shifted segment (start=64, end=131, dest_start=0),
        # (3) empty (0 tok).
        starts = [0, 0, 64]
        ends = [260, 64, 131]
        dest_starts = [0, 0, 0]
        host_tables_store = [[0, 1, 2, 3, 4], [5], [6, 7]]
        group_tables_store = [[0, 1], [2], [3]]
        cpu_ids_store = [
            torch.arange(10, 10 + 260, dtype=torch.long),
            torch.arange(500, 500 + 64, dtype=torch.long),
            torch.arange(600, 600 + 67, dtype=torch.long),
        ]
        host_gpu.store_prefill_batch_cuda(
            src, host_tables_store, group_tables_store, starts, ends, dest_starts, cpu_ids_store, device,
        )
        for row in range(3):
            saved = src.checkpoint(row, ends[row], group_tables_store[row])
            host_cpu.store(host_tables_store[row], starts[row], cpu_ids_store[row], saved,
                           destination_start=dest_starts[row])
        assert torch.equal(host_gpu.data, host_cpu.data)
        # Restore: (0) 260-tok multi-group-page, (1) 64-tok root,
        # (2) chained root+shifted segment (131 tok = pages [5, 6, 7]), (3) empty (0 tok).
        restore_tables = [[0, 1, 2, 3, 4], [5], [5, 6, 7], []]
        restore_lengths = [260, 64, 131, 0]
        dst_group_tables = [[4, 5], [6], [7], []]
        host_gpu.restore_batch_cuda(dst, restore_tables, dst_group_tables, restore_lengths, [0, 1, 2, 3], device)
        torch.cuda.synchronize()
        for row, length in enumerate(restore_lengths):
            if length == 0:
                pad_pair = torch.full((2,), dst.history.pad_id, dtype=torch.long)
                assert torch.equal(dst.history.device[row].cpu(), pad_pair)
                assert torch.equal(dst.history.host[row], pad_pair)
                for layer in layers:
                    assert (dst.pools[layer].tail.device[:, row] == 0).all()
                continue
            expected = host_cpu.load(restore_tables[row], length)
            assert torch.equal(dst.history.device[row].cpu(), expected.raw_ids)
            assert torch.equal(dst.history.host[row], expected.raw_ids)
            for layer in layers:
                pool = dst.pools[layer]
                torch.testing.assert_close(pool.tail.device[:, row].cpu(), expected.tails[layer])
                n_groups = length // 4
                exp_bytes = expected.groups[layer][:n_groups]
                for g in range(n_groups):
                    gp = dst_group_tables[row][g // 64]
                    go = g % 64
                    assert torch.equal(pool.keys[gp, go].view(torch.uint8).cpu(), exp_bytes[g, :128])
                    assert torch.equal(pool.scales[gp, go:go + 1].view(torch.uint8).cpu(), exp_bytes[g, 128:])
    finally:
        host_gpu.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="append_and_stage_mla_kernel requires CUDA")
def test_hopper_decode_frozen_row_staging_preserves_committed_kv():
    from batchgen_kernels.triton.hy4_flash import append_and_stage_mla_kernel

    torch.manual_seed(19)
    cache = torch.randn((4, 576), dtype=torch.bfloat16, device="cuda")
    committed_row2 = cache[2].clone()
    new_kv = torch.randn((3, 576), dtype=torch.bfloat16, device="cuda")
    staging = torch.full((3, 576), -9.0, dtype=torch.bfloat16, device="cuda")
    # Row 0: live -> writes slot 1; Row 1: frozen -> kv_slots=-1, stage_slot=2; Row 2: pad -> -1, -1.
    kv_slots = torch.tensor([1, -1, -1], dtype=torch.int32, device="cuda")
    stage_slots = torch.tensor([1, 2, -1], dtype=torch.int32, device="cuda")
    append_and_stage_mla_kernel[(3,)](cache, new_kv, kv_slots, staging, stage_slots, 576, 1024)
    torch.cuda.synchronize()
    assert torch.equal(cache[1], new_kv[0])
    assert torch.equal(staging[0], new_kv[0])
    assert torch.equal(cache[2], committed_row2)
    assert torch.equal(staging[1], committed_row2)
    assert not torch.equal(staging[1], new_kv[1])
    assert torch.equal(staging[2], torch.zeros(576, dtype=torch.bfloat16, device="cuda"))


def test_same_chunk_prefix_segments_plan_and_history_parity(tiny):
    from types import SimpleNamespace
    from batchgen.models.hy.hy_v4_flash.host_prefix import FlashHostPages
    from batchgen.models.hy.hy_v4_flash.worker_runtime import FlashWorkerModel
    from batchgen.models.hy.hy_v4_flash.serving_compressed_indexer import PackedIndexPlan

    # Direct PackedIndexPlan test: 2-level same-chunk ancestors (seg0 [0..64], seg1 [64..128], tail [128..136]).
    page_tables = [[0], [1], [2]]
    sources = [
        None,
        [(0, 16, 0), (16, 32, 1)],
        [(0, 16, 0), (16, 32, 1), (32, 34, 2)],
    ]
    plan = PackedIndexPlan([0, 1, 2], [0, 64, 128], [64, 64, 8], page_tables, "cpu",
                           read_group_sources=sources)
    # Row 2 (tail) reads seg0 groups [0..15] from page 0, seg1 groups [16..31] from page 1,
    # and its own groups [32..33] from page 2.
    _, _, tail_base, tail_groups = plan.sequences[2]
    assert tail_groups == 34
    tail_read = plan.read_slots[tail_base:tail_base + tail_groups].tolist()
    assert tail_read[:16] == list(range(0, 16))
    assert tail_read[16:32] == [64 + g for g in range(16, 32)]
    assert tail_read[32:34] == [128 + g for g in range(32, 34)]

    # End-to-end _prefill dry-run with same-chunk parent segment + child segment + child tail on CPU.
    page_tokens = 64
    layers = [i for i, kind in enumerate(tiny.layer_types) if kind == "deepseek_sparse_attention"]
    host = FlashHostPages.create(8, page_tokens, layers, world=1, rank=0)
    page_map = {100: [0], 101: [1], 102: [0, 1, 2]}
    offloaded = []

    class FakeView:
        def build_page_table(self, sids):
            return [page_map[s] for s in sids]
        def async_offload_layer_kv_range_to_host(self, **kw):
            offloaded.append(kw)
            return None

    captured = {}

    class FakePhase:
        layout = SimpleNamespace(
            phase="prefill",
            attention=SimpleNamespace(group_size=1),
            moe=SimpleNamespace(group_size=1),
        )
        config = tiny
        device = torch.device("cpu")
        model = SimpleNamespace(model=SimpleNamespace(layers=[]))
        def forward(self, input_ids, **kwargs):
            captured["predecessors"] = kwargs["predecessors"].clone()
            captured["external"] = kwargs["external"].clone()
            captured["positions"] = kwargs["positions"].clone()
            return torch.zeros((len(kwargs["logit_rows"]), tiny.vocab_size))

    owner = SimpleNamespace(
        rank=0, world_size=1, host_pages=host,
        core_engine=SimpleNamespace(host_paged_kv_worker_view=FakeView()),
        engine_config=SimpleNamespace(Basic_Config=SimpleNamespace(enable_cuda_graphs=False, kv_dtype="bfloat16")),
    )
    runtime = FlashWorkerModel(owner, FakePhase())
    runtime._host = lambda: (FakeView(), host)
    items = (
        SimpleNamespace(kind="segment", ref=10, prefix_segments=(), token_start=0, token_end=64, tokens=64),
        SimpleNamespace(kind="segment", ref=11, prefix_segments=(10,), token_start=64, token_end=128, tokens=64),
        SimpleNamespace(kind="tail", ref=0, prefix_segments=(10, 11), token_start=128, token_end=136, tokens=8),
    )
    rows = SimpleNamespace(
        items=items,
        page_table=torch.tensor([[0, 0, 0], [0, 1, 0], [0, 1, 2]], dtype=torch.int32),
    )
    pool_kv = [torch.zeros((3, page_tokens, 1, tiny.compressed_kv_dim), dtype=torch.bfloat16)
               for _ in tiny.layer_types]
    ps = SimpleNamespace(
        cur_batch=[100, 101, 102],
        prefill_pool=SimpleNamespace(k=pool_kv),
        prefill_pool_segment_sids={10: 100, 11: 101},
        prefill_pool_row_starts=[0, 0, 128],
    )
    ids = torch.arange(1000, 1136, dtype=torch.long)
    cu = torch.tensor([0, 64, 128, 136], dtype=torch.int32)
    runtime._prefill(ids, torch.tensor([135], dtype=torch.long), [64, 64, 8], cu, rows, ps)
    # Verify Engram predecessors at boundaries:
    # row 1 (tok 64) sees [tok 63, tok 62] = [1063, 1062];
    # row 2 (tok 128) sees [tok 127, tok 126] = [1127, 1126]!
    assert captured["predecessors"][64].tolist() == [1063, 1062]
    assert captured["predecessors"][65].tolist() == [1064, 1063]
    assert captured["predecessors"][128].tolist() == [1127, 1126]
    assert captured["predecessors"][129].tolist() == [1128, 1127]
    # Verify host arena lengths published for all 3 pages (64, 128, 136).
    assert host.lengths[0].item() == 64
    assert host.lengths[1].item() == 128
    assert host.lengths[2].item() == 136
    assert host.raw_ids[2].tolist() == [1134, 1135]


@pytest.mark.parametrize("n_rows", [4, 5, 7, 8, 9])
def test_prefill_tiled_attention_matches_untiled(n_rows, tiny, monkeypatch):
    from batchgen.models.hy.hy_v4_flash import serving_attn as sa
    from batchgen.models.hy.hy_v4_flash.model import FlashMLA

    torch.manual_seed(31)
    # Build a small SWA FlashMLA module on CPU; mock sparse_mla_prefill with a
    # row-local (ctx, lse) in FA3's (N, H, 1) LSE layout. One tile loop runs
    # absorb_q -> sparse attention -> sink finish per tile; tile=4 covers an exact
    # boundary (4, 8), a single-row remainder (5, 9) and a multi-row remainder (7).
    cfg = replace(tiny, kv_lora_rank=512, qk_rope_head_dim=64, qk_nope_head_dim=128,
                  v_head_dim=128, swa_num_attention_heads=4, num_attention_heads=4,
                  hidden_size=128, q_lora_rank=64,
                  swa_qk_nope_head_dim=128, swa_qk_rope_head_dim=64, swa_v_head_dim=128)
    swa_layer = next(i for i, kind in enumerate(cfg.layer_types) if kind == "sliding_attention")
    mod = FlashMLA(cfg, swa_layer).float()
    hidden = torch.randn(n_rows, cfg.hidden_size, dtype=torch.float32)
    positions = torch.arange(n_rows, dtype=torch.int32)
    slots = torch.zeros(n_rows, dtype=torch.int32)
    block_table = torch.zeros((1, 2), dtype=torch.int32)
    kv_slots = torch.arange(n_rows, dtype=torch.int32)
    kv_store = torch.zeros((2, 64, 1, 576), dtype=torch.float32)

    calls = []

    def fake_sparse_mla(q_rope, q_abs, kv, physical, lengths, scale, return_lse=True):
        assert return_lse is True
        rows = q_abs.shape[0]
        assert q_rope.shape[0] == physical.shape[0] == lengths.shape[0] == rows
        assert q_abs.ndim == 4 and q_abs.shape[1] == 1
        calls.append((q_rope.clone(), q_abs.clone(), physical.clone(), lengths.clone(), scale))
        # Row-local outputs: each row depends only on its own q_abs and q_rope,
        # matching the real per-query-row sparse kernel contract.
        ctx = q_abs * 0.5
        lse = torch.tanh(q_rope[:, 0].sum(-1, keepdim=True))
        return ctx, lse

    def run(tile_rows):
        calls.clear()
        monkeypatch.setattr(sa, "_PREFILL_ATTN_TILE_ROWS", tile_rows)
        out = sa.attention(mod, hidden, positions, slots, block_table, kv_slots, kv_store.clone(),
                           decode=False)
        return out, list(calls)

    monkeypatch.setattr(sa, "sparse_mla_prefill", fake_sparse_mla)
    ref, ref_calls = run(1024)
    tiled, tiled_calls = run(4)
    assert len(ref_calls) == 1 and ref_calls[0][1].shape[0] == n_rows
    if n_rows <= 4:
        # At or below the tile size the untiled path runs unchanged.
        assert len(tiled_calls) == 1
    else:
        assert [c[1].shape[0] for c in tiled_calls] == [
            min(4, n_rows - start) for start in range(0, n_rows, 4)
        ]
    assert all(c[1].shape[0] <= 4 for c in tiled_calls)
    # Each tile's rope query, KV rows, lengths and scale are bit-identical to the
    # matching rows of the untiled call, so tiles cover every row exactly once.
    for field in (0, 2, 3):
        assert torch.equal(torch.cat([c[field] for c in tiled_calls]), ref_calls[0][field])
    assert all(c[4] == ref_calls[0][4] for c in tiled_calls)
    # absorb_q and the out-absorb are CPU FP32 bmm calls whose reduction blocking
    # depends on the row count, so they agree to FP32 rounding, not bitwise.
    torch.testing.assert_close(torch.cat([c[1] for c in tiled_calls]), ref_calls[0][1],
                               rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(tiled, ref, rtol=1e-5, atol=1e-5)

    # Also verify P2-1 fail-fast guard: decode staging without stage_kv_slots must raise.
    with pytest.raises(ValueError, match="stage_kv_slots"):
        sa.attention(mod, hidden[:1], positions[:1], slots[:1], block_table, kv_slots[:1],
                     kv_store, decode=True, kv_staging_row=torch.empty(1, 576))


def test_fused_moe_bf16_align_launch_scales_wide_experts():
    pytest.importorskip("triton")
    from batchgen_kernels.triton.fused_moe_bf16 import _ALIGN_TRITON_MAX_EXPERTS, _align_launch

    assert _ALIGN_TRITON_MAX_EXPERTS == 64
    assert _align_launch(16, 4096, (1024, 8)) == (1024, 8)
    assert _align_launch(32, 4096, (512, 8)) == (512, 8)
    assert _align_launch(64, 8192, (1024, 8)) == (256, 8)
    assert _align_launch(64, 128, (256, 4)) == (128, 4)
    with pytest.raises(ValueError, match="Alignment tile"):
        _align_launch(128, 8192, (1024, 8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
@pytest.mark.parametrize("m", [16, 256, 512, 1024])
def test_fused_moe_bf16_64_local_experts_matches_eager(m):
    from batchgen_kernels.triton.fused_moe_bf16 import fused_moe_bf16

    torch.manual_seed(41 + m)
    e_local, k, n, top_k = 64, 1024, 512, 8
    x = (torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.2).contiguous()
    w13 = (torch.randn((e_local, 2 * n, k), device="cuda", dtype=torch.bfloat16) * 0.05).contiguous()
    w2 = (torch.randn((e_local, k, n), device="cuda", dtype=torch.bfloat16) * 0.05).contiguous()
    # Mix local experts (with hot skew on expert 0..3) and non-local (-1) slots.
    raw = torch.randint(0, e_local * 8, (m, top_k), device="cuda", dtype=torch.int32)
    ids = torch.where(raw < e_local, raw, torch.full_like(raw, -1))
    if m >= 256:
        ids[:48, 0] = 0
        ids[48:96, 0] = 63
    weights = torch.where(ids >= 0, torch.rand((m, top_k), device="cuda", dtype=torch.float32), 0.0)

    out = fused_moe_bf16(x, w13, w2, weights, ids, swiglu_limit=10.0)
    ref = torch.zeros((m, k), device="cuda", dtype=torch.float32)
    for e in range(e_local):
        tok_idx, slot_idx = torch.where(ids == e)
        if tok_idx.numel() == 0:
            continue
        xe = x[tok_idx].float()
        gu = xe @ w13[e].float().T
        g = gu[:, :n].clamp(max=10.0)
        u = gu[:, n:].clamp(min=-10.0, max=10.0)
        act = (torch.nn.functional.silu(g) * u).bfloat16().float()
        ye = act @ w2[e].float().T
        ref.index_add_(0, tok_idx, ye * weights[tok_idx, slot_idx].unsqueeze(-1))
    torch.testing.assert_close(out.float(), ref, atol=3e-2, rtol=3e-2)

    # All-empty (-1) routing must return exact zeros without out-of-bounds access.
    empty_ids = torch.full((m, top_k), -1, device="cuda", dtype=torch.int32)
    empty_w = torch.zeros((m, top_k), device="cuda", dtype=torch.float32)
    empty_out = fused_moe_bf16(x, w13, w2, empty_w, empty_ids, swiglu_limit=10.0)
    assert torch.equal(empty_out, torch.zeros_like(empty_out))


def test_flash_decode_shares_immutable_prefix_compressed_group_pages(tiny):
    """Sibling decode sequences sharing host prefix pages must share immutable
    256-token compressed group pages by refcount while keeping partial tails
    and post-admission decode growth pages private."""
    from batchgen.models.hy.hy_v4_flash.worker_runtime import FlashWorkerModel

    model = object.__new__(FlashWorkerModel)
    model.device = torch.device("cpu")
    model.bound = {}
    model.shared_group_pages = {}
    model.widths = (8,)
    # 8 siblings × 2 full prefix group pages (512 tokens) + 1 private tail each = 24 unshared pages;
    # with sharing, only 2 shared + 8 private = 10 pages are needed, fitting inside a 12-page pool.
    total_pages = 12
    model.free_pages = list(reversed(range(total_pages)))
    model.group_table = torch.zeros((8, 16), dtype=torch.int32)
    model.seq_lengths = torch.zeros(8, dtype=torch.int32)

    shared_host_prefix = [10, 11, 12, 13, 14, 15, 16, 17]  # 8 × 64 = 512 tokens = 2 full group pages
    seqs = []
    restore_lists = []
    for i in range(8):
        seq = SimpleNamespace(slot=i, start=530, length=530, pages=[], shared_keys=[])
        host_pages = shared_host_prefix + [100 + i]  # 9th host page is private tail (18 tokens -> 4 groups)
        rpages = model._allocate_restored_groups(seq, host_pages, 530, 64)
        seqs.append(seq)
        restore_lists.append(rpages)
        model.bound[i] = seq

    # Only 2 shared + 8 private = 10 device group pages consumed (2 remain free).
    assert len(model.free_pages) == 2
    assert len(model.shared_group_pages) == 2
    # All 8 siblings point to the exact same 2 shared device group pages and distinct private tails.
    shared_pair = seqs[0].pages[:2]
    assert all(s.pages[:2] == shared_pair for s in seqs)
    assert len({s.pages[2] for s in seqs}) == 8
    # Only sibling 0 copies the 2 shared pages; siblings 1..7 get -1 (skip copy) + their private tail.
    assert restore_lists[0] == seqs[0].pages
    for i in range(1, 8):
        assert restore_lists[i] == [-1, -1, seqs[i].pages[2]]

    # Decode growth past 768 tokens allocates a private 4th group page without mutating shared keys.
    model._allocate_groups(seqs[0], 772)
    assert len(seqs[0].pages) == 4 and seqs[0].shared_keys[3] is None
    assert len(model.free_pages) == 1

    # Retiring 7 of 8 siblings frees their private pages while keeping both shared pages pinned (refcount=1).
    model._invalidate_step_caches = lambda: None
    model.retire_decode_rows([0])
    assert len(model.shared_group_pages) == 2
    assert all(ref == 1 for _, ref in model.shared_group_pages.values())
    assert len(model.free_pages) == 8

    # Retiring the final sibling drops refcount to 0 and returns every page cleanly.
    model.retire_decode_rows([])
    assert model.shared_group_pages == {}
    assert sorted(model.free_pages) == list(range(total_pages))
