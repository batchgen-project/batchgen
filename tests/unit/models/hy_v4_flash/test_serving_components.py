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
from batchgen.models.hy.hy_v4_flash.hy_v4_flash_publication import text_schema
from batchgen.models.hy.hy_v4_flash.serving_attn import BlockFP8Linear
from batchgen.models.hy.hy_v4_flash.serving_compressed_indexer import (
    chunk_addresses, IndexTailState, select_rows, update_pool,
)
from batchgen.models.hy.hy_v4_flash.serving_engram import TokenHistory, packed_hash
from batchgen.models.hy.hy_v4_flash.serving_swa import swa_rows
from batchgen.models.hy.hy_v4_flash.weight_map import expected_tensor_names
from .test_eager import release, tiny
from batchgen.models.hy.hy_v4_flash.compressed_indexer import CompressedIndexer


@pytest.mark.parametrize("quant,total", [("bf16", 437896202324), ("fp8", 285166685268)])
def test_release_bytes(release, quant, total, tmp_path, monkeypatch):
    cfg = replace(release, quantization=quant, quantization_config=(
        dict(weight_block_size=[128, 128], activation_scheme="dynamic", fmt="e4m3") if quant == "fp8" else None))
    monkeypatch.setattr(HyV4FlashConfig, "from_json", lambda _: cfg)
    init = HyV4FlashInitializer(SimpleNamespace(world_size=8, cache_dir=tmp_path))
    assert init.engram_table_bytes == 126721231872
    assert init.transformer_bytes == total - init.engram_table_bytes
    cache = cache_bytes(cfg, kv_pages=3, page_tokens=64, index_pages=2, slots=5)
    assert cache.latent_kv == 3 * 64 * 42 * 576 * 2
    assert cache.pooled_index == 2 * 64 * 12 * 132
    assert cache.index_ring == 12 * 5 * 4 * 131 * 4
    assert cache.raw_history == 5 * 2 * 8


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@pytest.mark.parametrize("mode", ["streamed", "resident_ep"])
def test_single_node_layout(tp, mode):
    layout = plan_layout(SimpleNamespace(world_size=8, prefill_attention_tp=tp, decode_attention_tp=tp,
                                         prefill_moe_mode=mode))
    assert layout.prefill.attention.group_size == layout.decode.attention.group_size == tp
    assert layout.decode.moe.group_size == 8
    assert layout.prefill.moe.group_size == (1 if mode == "streamed" else 8)


@pytest.mark.parametrize("key,value", [("world_size", 3), ("nnodes", 2), ("prefill_attention_tp", 3),
                                        ("decode_attention_tp", 16), ("decode_moe_ep", 4),
                                        ("prefill_moe_mode", "auto"), ("gpu_arch", "blackwell")])
def test_layout_refusal(key, value):
    with pytest.raises(Exception, match=key):
        plan_layout(SimpleNamespace(**{"world_size": 8, key: value}))


@pytest.mark.parametrize("quant,full,text", [("bf16", 1964, 1436), ("fp8", 2199, 1641)])
def test_converter_and_owner(release, tiny, quant, full, text, tmp_path, monkeypatch):
    # Preserve every released name and dtype. Shrink matrix dimensions so both
    # conversion and readback exercise real files without allocating release weights.
    primes = {str(n): [[3] * 8, [5] * 8] for n in release.engram["layer_ids"]}
    cfg = replace(tiny, quantization=quant, num_hidden_layers=42, layer_types=release.layer_types,
                  indexer_types=release.indexer_types, vocab_size=120832,
                  engram=dict(tiny.engram, layer_ids=release.engram["layer_ids"], lookup_table_size=120818,
                              pad_id=120002, layer_head_vocab_sizes=primes))
    schema = text_schema(cfg)
    inventory = expected_tensor_names(cfg, quantization=quant)
    assert len(schema) == text and len(inventory) == full
    tensors = {k: torch.zeros(v.shape, dtype=getattr(torch, v.dtype)) for k, v in schema.items()}
    for k in tensors:
        if k.endswith(".lookup_table"):
            tensors[k][120002] = 91804
    tensors["lm_head.weight"][0, 0] = 3
    for k in inventory - schema.keys():
        tensors[k] = torch.ones(1)
    shard = "release.safetensors"
    save_file(tensors, str(tmp_path / shard))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(inventory, shard)}))
    for module in ("convert_checkpoint", "hy_v4_flash_parameter_server"):
        monkeypatch.setattr(f"batchgen.models.hy.hy_v4_flash.{module}.load_serving_config", lambda _: cfg)
    dest = tmp_path / "converted"
    manifest = convert_checkpoint(tmp_path, dest)
    assert manifest.logical_record_count == len(schema)
    assert sum(manifest.deferred_counts.values()) == full-text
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
    server = HyV4FlashParameterServer("hy4-a12b", tmp_path, dest, False, False)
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
        FlashDecodeGraphs().replay(input_ids=torch.ones(1, dtype=torch.long))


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


@pytest.mark.parametrize("quant", ["fp8", "bf16"])
def test_phase_binds_attention_and_expert_shards(tiny, monkeypatch, quant):
    from batchgen.models.hy.hy_v4_flash.Parallel_Strategy_Manager import FlashPhase
    cfg = replace(tiny, quantization=quant, swa_num_attention_heads=4, v_head_dim=128,
                  swa_v_head_dim=128, qk_nope_head_dim=192, swa_qk_nope_head_dim=192,
                  engram=dict(tiny.engram, layer_ids=[]))
    # Use block-aligned K and local head widths so TP weight and scale slices match.
    schema = text_schema(cfg)
    tensors = {}
    for name, record in schema.items():
        path, _, leaf = name.rpartition(".")
        tensors.setdefault(path, {})[leaf] = torch.zeros(record.shape, dtype=getattr(torch, record.dtype))
    weights = SimpleNamespace(get_weights=tensors.__getitem__)
    layout = plan_layout(SimpleNamespace(world_size=2, decode_attention_tp=2))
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


def test_packed_layer_order(tiny, monkeypatch):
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
    def attend(module, hidden, *unused, **kwargs):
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
    logits = wrappers.forward_packed(model, ids, ids, ids, None, ids, predecessors=torch.zeros(3, 2).long(),
                                     external=torch.ones(3, 2).bool(), kv_stores=[None]*4, index_rows={},
                                     embeddings={1: (), 3: ()}, moe_weights=lambda i: nullcontext({"layer": i}),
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
    g.manager = Mock()
    g.device = torch.device("cpu")
    g._specs = {1: {"input_ids": TensorSpec((1,), torch.int64)}}
    with pytest.raises(RuntimeError, match="after readiness"):
        g.capture({}, None)
    with pytest.raises(ValueError, match="metadata"):
        g.replay(input_ids=torch.ones(1, dtype=torch.int32))
    g.manager.replay.assert_not_called()
    layout = plan_layout(SimpleNamespace(world_size=8))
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


@pytest.fixture
def worker_manager(tiny, monkeypatch):
    from batchgen.config.config import EngineConfig
    from batchgen.models.hy.hy_v4_flash.Parallel_Strategy_Manager import HyV4FlashParallelStrategyManager
    from batchgen.models.hy.hy_v4_flash.model import HyV4FlashForCausalLM

    engine = EngineConfig()
    engine.Basic_Config.enable_cuda_graphs = True
    engine.Basic_Config.server_layout = plan_layout(SimpleNamespace(world_size=1))
    tiny.parameter_server = object()
    pm = HyV4FlashParallelStrategyManager(tiny, engine)
    def build(phase, weights, tp, ep):
        assert weights is tiny.parameter_server and tp is ep is None
        return SimpleNamespace(config=tiny, device=torch.device("cpu"), tp_group=tp, rank=0,
                               layout=getattr(pm.layout, phase), model=HyV4FlashForCausalLM(tiny))
    monkeypatch.setattr(pm, "build_phase", build)
    return pm


def test_worker_phase_contract(worker_manager):
    from batchgen.phase_lifecycle import PhaseKey, AdmitContext, PhaseEnterContext, ExitMode, verify_phase_contract
    from batchgen.model_hooks import verify_model_hooks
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
    native = Mock()
    monkeypatch.setattr(module, "initialize_engine", native)
    owner_tensor = torch.randn(12, 96).bfloat16()
    storage = SimpleNamespace(get_tensor=lambda key: {"weight": owner_tensor})
    args = SimpleNamespace(world_size=8, rank=3, device=3, cache_dir="", skeleton_state_dict={})
    init = module.HyV4FlashInitializer(args)
    with pytest.raises(ValueError, match="weights_storage"):
        init.Init(None)
    core, engine, model, rich = init.Init(storage)
    native.assert_called_once_with(engine, model, storage)
    assert core is native.return_value
    assert rich.parameter_server.get_weights("engram")["weight"].data_ptr() == owner_tensor.data_ptr()
    assert engine.Basic_Config.device_torch == torch.device("cuda:3")
    no_skeleton = module.HyV4FlashInitializer(
        SimpleNamespace(world_size=8, rank=3, device=3, cache_dir="", skeleton_state_dict=None)
    )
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


def test_startup_prewarm_and_rebind(worker_manager, monkeypatch):
    from batchgen.phase_lifecycle import PhaseKey, PhaseEnterContext
    from unittest.mock import Mock
    pm = worker_manager
    key = PhaseKey("decode", "streamed")
    model, _ = pm.phase_enter(key, PhaseEnterContext(max_num_seq=2))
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
        pm.graphs.manager = object()
    capturer = Mock(side_effect=capture)
    monkeypatch.setattr(pm.graphs, "capture", capturer)
    pm.prewarm_decode_graphs(pg, decode_buckets=[1, 2])
    pm.arm_late_compile_guard()
    pm.prewarm_decode_graphs(pg, decode_buckets=[1, 2])
    assert capturer.call_count == 1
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
    ("bf16", 1, 35), ("bf16", 2, 21), ("bf16", 4, 16), ("bf16", 8, 16),
    ("fp8", 1, 38), ("fp8", 2, 22), ("fp8", 4, 16), ("fp8", 8, 16),
])
def test_workspace_matches_planner(release, tmp_path, monkeypatch, quant, tp, expected_gib):
    from batchgen.models.hy.hy_v4_flash import hy_v4_flash_initializer as module
    cfg = replace(release, quantization=quant)
    monkeypatch.setattr(module, "load_serving_config", lambda _: cfg)
    init = module.HyV4FlashInitializer(SimpleNamespace(world_size=8, cache_dir=tmp_path,
                                                        prefill_attention_tp=tp, prefill_moe_mode="resident_ep"))
    assert module.hy4_flash_prefill_prefix_pool_workspace_bytes(cfg, tp, 8, quant, 131072) == expected_gib << 30
    assert init.engine_config.Module_Batching_Config.prefill_prefix_pool_workspace_bytes == expected_gib << 30
    assert module.hy4_flash_prefill_prefix_pool_workspace_bytes(cfg, tp, 8, quant, 1) == 3 << 30


@pytest.mark.parametrize("tp,ep,q,n", [(0, 8, "bf16", 1), (4, 3, "bf16", 1),
                                      (4, 8, "fp8", 1), (4, 8, "bf16", -1)])
def test_workspace_refuses_invalid_geometry(release, tp, ep, q, n):
    from batchgen.models.hy.hy_v4_flash.hy_v4_flash_initializer import hy4_flash_prefill_prefix_pool_workspace_bytes
    with pytest.raises(ValueError, match="workspace layout"):
        hy4_flash_prefill_prefix_pool_workspace_bytes(release, tp, ep, q, n)


def test_admission_restores_host_prefix_before_decode(worker_manager, monkeypatch):
    from batchgen.phase_lifecycle import AdmitContext, PhaseKey, PhaseEnterContext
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
    from batchgen.models.wrappers import phase_state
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
    from batchgen.parallel_declaration import UnsupportedLayoutError
    from batchgen.models.hy.hy_v4_flash.Parallel_Strategy_Manager import FlashPhase
    layout = plan_layout(SimpleNamespace(world_size=8, prefill_moe_mode="resident_ep"))
    assert layout.prefill.attention.group_size == 1 and layout.decode.attention.group_size == 1
    with pytest.raises(UnsupportedLayoutError, match="matching prefill_attention_tp and decode_attention_tp"):
        plan_layout(SimpleNamespace(world_size=8, prefill_moe_mode="resident_ep",
                                    prefill_attention_tp=1, decode_attention_tp=8))
    stub = SimpleNamespace(
        config=object(), layout=layout.decode, rank=0, tp_group=None, ep_group=object(),
        device=torch.device("cpu"), streamed=False, expert_start=0,
        embeddings={0: object()}, experts={1: {}}, model=object(),
    )
    peer = FlashPhase.alias(stub, layout.prefill)
    assert peer.layout is layout.prefill and peer.model is stub.model and peer.experts is stub.experts


def test_decode_completed_row_skip_and_boundary_retire(worker_manager, monkeypatch):
    from batchgen.phase_lifecycle import AdmitContext, PhaseKey, PhaseEnterContext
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
    view = SimpleNamespace(build_page_table=lambda sids: [host_tables[s] for s in sids])
    monkeypatch.setattr(model, "_host", lambda: (view, host))
    recorded = []
    monkeypatch.setattr(state, "decode", lambda phase, **kw: (recorded.append(kw), torch.zeros(2, 30))[1])
    ps = SimpleNamespace(cur_batch=[10], position_ids=torch.tensor([[5]]), kv_append_callback=None)
    monkeypatch.setattr(AttnWrapperBase, "current_phase_state", lambda: ps)
    pm.admit(key, AdmitContext(["seq10"], [0]))
    pm.on_decode_step_metadata(None, 2048)
    # Advance live steps 5 -> 6 -> 7, then freeze position at 7 past host page capacity (8 tokens).
    for pos in (5, 6, 7, 7, 7, 7):
        model._decode(torch.tensor([1]), torch.tensor([[pos]]), [10])
    assert recorded[0]["positions"][0].item() == 5 and recorded[0]["host_pages"][0].item() == 4
    assert recorded[2]["positions"][0].item() == 7 and recorded[2]["host_pages"][0].item() == 4
    # Completed-row skip: frozen position must be masked to -1 and never index page 1.
    for step_kw in recorded[3:]:
        assert step_kw["positions"][0].item() == -1
        assert step_kw["host_pages"][0].item() == -1
        assert step_kw["kv_slots"][0].item() == -1
        assert step_kw["state_slots"][0].item() == -1
    # Mid-round page boundary retires seq 10 and integrates seq 20 into freed slot 0.
    ps.cur_batch = [20]
    ps.position_ids = torch.tensor([[5]])
    pm.on_decode_step_metadata(None, 2048)
    assert 10 not in model.bound and 20 in model.bound and model.bound[20].slot == 0
