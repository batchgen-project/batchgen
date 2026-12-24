"""V4.1 serving contracts. CPU fixtures replace only the named CUDA operators."""

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from batchgen.contracts.phase_lifecycle import AdmitContext
from batchgen.contracts.spec_algorithm import CapturedHiddenStates, CaptureSpec
from batchgen.models.deepseek.deepseekv41_flash import (
    BackboneConfig,
    DeepSeekV41CSA2Attention,
    DeepSeekV41EngramTokenizerMap,
    DeepSeekV41FlashForCausalLM,
    DeepSeekV41MultiPoolKVState,
    EngramLayout,
    NgramHashState,
    VisionConfig,
    decode_cuda_graph,
    serving_csa2,
    serving_draft,
    serving_fp4_moe,
    serving_hc,
    serving_model,
    serving_moe,
    worker_runtime,
    wrappers,
)
from batchgen.models.deepseek.deepseekv41_flash.serving_engram import (
    hash_interval,
)
from batchgen.models.deepseek.deepseekv41_flash.serving_kv import (
    HostPages,
    PagedKV,
    SidePages,
)
from batchgen.models.deepseek.deepseekv41_flash.serving_model import (
    DeepSeekV41FlashServingModel,
    create_serving_model,
)
from batchgen.models.deepseek.deepseekv41_flash.serving_mxfp8 import (
    reference_mxfp8_linear,
)
from batchgen.models.deepseek.deepseekv41_flash.vision import (
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_START,
    IMAGE_TOKEN_ID,
    DeepSeekV41Aligner,
    DeepSeekV41VisionTower,
)
from batchgen.speculative.algorithms.dspark import DSparkConfig, DSparkDraft
from batchgen.speculative.composition import AcceptedKVOffload
from batchgen.speculative.vanilla_adapter import DecodeTensorState

MODULE_CONTRACT = {
    "purpose": "Exercise the V4.1 worker, paged attention and EP8 routing contracts.",
    "state_lifetime": "round",
    "owned_mutable_state": ("_Graphs.calls", "_Graphs.segment", "_Graphs.bucketing"),
    "allowed_collaborators": (
        "batchgen.contracts.spec_algorithm",
        "batchgen.models.deepseek.deepseekv41_flash",
        "batchgen.models.deepseek.deepseekv41_flash.decode_cuda_graph",
        "batchgen.models.deepseek.deepseekv41_flash.serving_csa2",
        "batchgen.models.deepseek.deepseekv41_flash.serving_draft",
        "batchgen.models.deepseek.deepseekv41_flash.serving_engram",
        "batchgen.models.deepseek.deepseekv41_flash.serving_fp4_moe",
        "batchgen.models.deepseek.deepseekv41_flash.serving_hc",
        "batchgen.models.deepseek.deepseekv41_flash.serving_kv",
        "batchgen.models.deepseek.deepseekv41_flash.serving_model",
        "batchgen.models.deepseek.deepseekv41_flash.serving_moe",
        "batchgen.models.deepseek.deepseekv41_flash.serving_mxfp8",
        "batchgen.models.deepseek.deepseekv41_flash.vision",
        "batchgen.models.deepseek.deepseekv41_flash.worker_runtime",
        "batchgen.models.deepseek.deepseekv41_flash.wrappers",
        "batchgen.ops.moe.marlin_weight_prep",
        "batchgen_kernels.triton.dsv41_marlin",
        "batchgen.contracts.phase_lifecycle",
        "batchgen.speculative.algorithms.dspark",
        "batchgen.speculative.composition",
        "batchgen.speculative.vanilla_adapter",
    ),
}

CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def _small():
    return BackboneConfig(
        vocab_size=64, hidden_size=32, num_hidden_layers=6, num_attention_heads=2,
        head_dim=32, q_lora_rank=32, o_lora_rank=16, o_groups=2, qk_rope_head_dim=8,
        n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=32,
        max_position_embeddings=256, compress_ratios=(0, 2, 2, 1, 1, 1),
        kv_source_layer_ids=(1, 3), index_source_layer_ids=(1, 3, 4),
        candidate_source_layer_id=3, index_head_dim=32, index_n_heads=2,
        index_topk=16, candidate_block_size=4, candidate_topk_blocks=4,
        engram_layer_ids=(), vision_config=None, dspark_target_layer_ids=(3, 4, 5),
        dspark_noise_token_id=63,
    )


def _host(c, p=4, count=12):
    host = HostPages.__new__(HostPages)
    host.count, host.page_size, host.scratch, host.view = count, p, count, Mock()
    host.mapped = SidePages.empty(c, p, count + 1, CPU)
    return host


def _primary(c, p=4, count=12):
    data = [
        torch.zeros(count, p, 1, c.head_dim + c.head_dim // 32, dtype=torch.uint8)
        for _ in range(c.num_hidden_layers)
    ]
    table = torch.tensor([[2, 0, 4, 1], [7, 8, 9, 6]], dtype=torch.int32)
    return SimpleNamespace(
        config=SimpleNamespace(page_size_tokens=p), page_table_slot_order=[77, 99],
        get_layer_kv_cache=lambda i: (data[i].view(torch.float8_e4m3fn), None),
        get_cuda_graph_page_table_storage=lambda: table,
        get_cuda_graph_page_table=lambda: table, get_page_table_version=lambda: 1,
        data=data,
    )


def _runtime(c, phase):
    # The public constructor rejects CPU. These stubs exercise the worker
    # methods directly, including their real page, metadata and commit code.
    m = DeepSeekV41FlashServingModel.__new__(DeepSeekV41FlashServingModel)
    nn.Module.__init__(m)
    m.device, m.config, m.rank = CPU, c, 0
    m.layout = SimpleNamespace(phase=phase, attention=SimpleNamespace(group_size=1))
    m.max_num_seq, m.max_length = 2, 16
    m.capture_spec = CaptureSpec(
        c.dspark_target_layer_ids, "pre_layer_hc_mean", c.hidden_size, "deepseek-v41-dspark"
    )
    m._init_runtime()
    m.attach_host(_host(c))
    m.host.view.build_page_table.side_effect = lambda ids: [
        {77: [4, 3, 0, 5], 99: [8, 7, 1, 6]}[i] for i in ids
    ]
    return m


def test_factory_and_parallel_layout_fail_closed():
    with pytest.raises(RuntimeError, match="CUDA"):
        create_serving_model(
            config=object(), layout=None, rank=0, device=CPU, comm=None,
            max_num_seq=1, weights={},
        )
    layout = SimpleNamespace(
        world_size=8, phase="decode",
        attention=SimpleNamespace(scheme="dp", group_size=1, residency="resident"),
        moe=SimpleNamespace(scheme="ep", group_size=8, residency="resident"),
    )
    comm = SimpleNamespace(available=True, world_size=8, rank=7)
    serving_model._check_layout(layout, 7, comm)
    with pytest.raises(ValueError, match="communicator"):
        serving_model._check_layout(layout, 0, comm)
    layout.moe.residency = "streamed"
    with pytest.raises(ValueError, match="resident"):
        serving_model._check_layout(layout, 7, comm)
    layout.phase, layout.moe.group_size = "prefill", 1
    layout.moe.scheme, layout.attention.residency = "dp", "streamed"
    serving_model._check_layout(layout, 0, None)
    layout.attention.group_size = 2
    with pytest.raises(ValueError, match="replicated"):
        serving_model._check_layout(layout, 0, None)


@pytest.mark.parametrize("local,top_k", [(48, 6), (16, 3)])
def test_ep8_route_agrees_with_all_experts(local, top_k):
    torch.manual_seed(13)
    hidden, tokens = 32, 5
    x = torch.randn(8, tokens, hidden).bfloat16()
    weights = {
        "gate.weight": torch.randn(local * 8, hidden),
        "gate.bias": torch.randn(local * 8),
        "gate.bias_vl": torch.randn(local * 8),
    }
    mask = torch.tensor([True, False, False, True, True])
    for part in x:
        idx, scale = serving_moe.route(part, weights, top_k, 1.5, mask)
        assert (idx.diff(dim=1) > 0).all()
        score = F.softplus(part.float() @ weights["gate.weight"].T).sqrt()
        bias = torch.where(mask[:, None], weights["gate.bias_vl"], weights["gate.bias"])
        expected = (score + bias).topk(top_k).indices.sort(-1).values
        assert torch.equal(idx, expected)
        raw = score.gather(1, idx)
        torch.testing.assert_close(scale, 1.5 * raw / raw.sum(-1, True))


@pytest.mark.parametrize("experts,k", [(48, 6), (16, 3)])
@pytest.mark.parametrize("native", [False, True])
def test_ep8_padding_does_not_enter_grouped_gemm(experts, k, native):
    ids = torch.arange(8 * 7 * k).view(-1, k) % experts
    for live in (ids < 0, ids == 0, ids % 3 == 0, ids >= 0):
        ptr, rows, scales, capacity, sf_capacity = serving_fp4_moe._route_layout(
            ids, experts, native, live=live
        )
        expected = torch.bincount(ids[live], minlength=experts)
        if native:
            expected = (expected + 3) // 4 * 4
            assert scales.max() < sf_capacity
            assert scales.unique().numel() == ids.numel()
        assert torch.equal(ptr.diff(), expected)
        assert rows.max() < capacity
        assert rows.unique().numel() == ids.numel()
        assert (rows[~live.flatten()] >= ptr[-1]).all()
        assert (rows[live.flatten()] < ptr[-1]).all()


@pytest.mark.parametrize("device,available", [("cuda:1", True), ("cpu", True), ("cuda:1", False)])
def test_suspend_releases_cached_slots_before_decode(monkeypatch, device, available):
    device = torch.device(device)
    events = []
    copies = wrappers._LayerCopies.__new__(wrappers._LayerCopies)
    copies.stream = Mock(device=device)
    copies.stream.synchronize.side_effect = lambda: events.append("stream")
    copies.consumed = [Mock(), Mock()]
    for i, event in enumerate(copies.consumed):
        event.synchronize.side_effect = lambda i=i: events.append(i)
    copies.buffers, copies.packed = [{}, {}], [object(), object()]

    def empty_cache():
        assert copies.buffers is None and copies.packed is None
        events.append("empty")

    select = Mock(return_value=nullcontext())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "device", select)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    copies.suspend()
    copies.suspend()
    if available and device.type == "cuda":
        select.assert_called_once_with(device)
        assert events == ["stream", 0, 1, "empty"]
    else:
        select.assert_not_called()
        assert events == ["stream", 0, 1]


def test_runtime_suspend_releases_cache_after_components(monkeypatch):
    events = []

    def component(name):
        return SimpleNamespace(suspend=lambda: events.append(name))

    layer = SimpleNamespace(
        attn=SimpleNamespace(copies=component("attn")),
        ffn=SimpleNamespace(copies=component("ffn")),
    )
    runtime = SimpleNamespace(
        device=torch.device("cuda:1"), layout=SimpleNamespace(phase="prefill"),
        on_decode_round_cleanup=lambda: events.append("cleanup"), layers=[layer],
        expert_store=component("experts"), pool=component("pool"),
    )
    select = Mock(return_value=nullcontext())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", select)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty"))
    worker_runtime.WorkerRuntime.suspend(runtime)
    select.assert_called_once_with(runtime.device)
    assert events == ["cleanup", "attn", "ffn", "experts", "pool", "empty"]


def test_grouped_copy_destinations_and_streamed_prefill_forward(monkeypatch):
    def source(bias):
        return {
            f"experts.{i}.w{w}.{kind}": torch.full(
                (4, 3 if kind == "weight" else 2), bias + i * 4 + w, dtype=torch.uint8
            )
            for i in (4, 5) for w in (1, 2, 3) for kind in ("weight", "scale")
        }

    layers = [source(i * 10) for i in range(3)]
    stream = Mock(device=CPU)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext(s))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: Mock())
    monkeypatch.setattr(torch.cuda, "Event", Mock)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: None)
    copies = wrappers._LayerCopies(layers, stream, group_experts=True)
    for i in range(3):
        packed = copies.run(i, lambda *, weights: weights["packed"], (), {})
        gate_up, scale, down, down_scale = packed
        assert gate_up.shape == (2, 8, 3) and scale.shape == (2, 8, 2)
        for j, expert in enumerate((4, 5)):
            for name, dest in (
                ("w1.weight", gate_up[j, :4]), ("w3.weight", gate_up[j, 4:]),
                ("w2.weight", down[j]), ("w1.scale", scale[j, :4]),
                ("w3.scale", scale[j, 4:]), ("w2.scale", down_scale[j]),
            ):
                assert torch.equal(dest, layers[i][f"experts.{expert}.{name}"])
                assert dest.data_ptr() == copies.buffers[i % 2][f"experts.{expert}.{name}"].data_ptr()
    with pytest.raises(RuntimeError, match="expected streamed layer"):
        copies.run(2, Mock(), (), {})
    copies.suspend()
    assert copies.buffers is None and copies.packed is None
    with pytest.raises(RuntimeError, match="suspended"):
        copies.run(0, Mock(), (), {})
    copies.resume()
    restarted = copies.run(0, lambda *, weights: weights["packed"], (), {})
    assert torch.equal(restarted[0][0, :4], layers[0]["experts.4.w1.weight"])


@pytest.mark.parametrize("capability", [(10, 0), (10, 3), (12, 0)])
def test_resident_dense_scale_cache(monkeypatch, capability):
    scale = torch.arange(15, dtype=torch.uint8).reshape(3, 5)
    weights = {"shared_experts.w1.scale": scale, "gate.weight": scale}
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    wrappers._pack_dense_scales(weights, "cuda")
    assert weights["shared_experts.w1.scale"] is scale
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    wrappers._pack_dense_scales(weights, "cuda")
    packed = weights["shared_experts.w1.scale"]
    assert packed.shape == (1024,) and packed.dtype == torch.uint8
    assert weights["gate.weight"] is scale
    wrappers._pack_dense_scales(weights, "cuda")
    assert weights["shared_experts.w1.scale"] is packed


def test_resident_resume_repacks_fresh_bytes_once(monkeypatch):
    synchronize = Mock()
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    store = wrappers.ResidentExperts.__new__(wrappers.ResidentExperts)
    store.device = torch.device("cuda:0")
    store.arena = SimpleNamespace(is_mapped=False)
    store.arena.map = lambda: setattr(store.arena, "is_mapped", True)
    source = torch.arange(8, dtype=torch.uint8)
    dest = torch.zeros_like(source)
    store.copies = [(dest, source)]
    restore = Mock(side_effect=lambda: dest.add_(1))
    store.backends = [SimpleNamespace(restore_layout=restore)]
    store.resume()
    store.resume()
    restore.assert_called_once_with()
    synchronize.assert_called_once_with(store.device)
    assert torch.equal(dest, source + 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_hopper_marlin_pack_matches_checkpoint_permutation():
    from batchgen.ops.moe.marlin_weight_prep import repack_mxfp4_to_marlin_gs32
    from batchgen_kernels.triton.dsv41_marlin import pack_marlin

    raw = torch.randint(256, (2, 256, 128), dtype=torch.uint8)
    scales = torch.randint(1, 255, (2, 256, 8), dtype=torch.uint8)
    packed, permuted = pack_marlin(raw.cuda(), scales.cuda())
    for e in range(2):
        w, s = repack_mxfp4_to_marlin_gs32(raw[e], scales[e], 256, 256)
        assert torch.equal(packed[e].cpu().view(torch.int32).reshape_as(w), w)
        assert torch.equal(permuted[e].cpu().reshape_as(s), s)


def test_graph_ladder_static_replay_and_pre_readiness(monkeypatch):
    graphs = decode_cuda_graph.DecodeGraphs("cuda:0", 3)
    with pytest.raises(RuntimeError, match="before readiness"):
        graphs.seal()
    with pytest.raises(RuntimeError, match="not prewarmed"):
        graphs.replay(1)
    for invalid in ([], [1, 1, 4], [0, 4], [4, 1], [1, 2]):
        with pytest.raises(ValueError):
            decode_cuda_graph.decode_widths(3, invalid)
    assert decode_cuda_graph.decode_widths(3, [1, 2, 4]) == (1, 2, 4)
    real = decode_cuda_graph.CUDAGraphManager
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: None)

    def cpu_manager(bucketing, device):
        assert device.type == "cuda"
        manager = real(bucketing, device=CPU)

        def capture():
            segment = manager._segments["decode"]
            for n in bucketing.bucket_sizes:
                inputs = manager._static_inputs["decode"][n]
                assert all(not t.any() for t in inputs.values())
                outputs = segment.forward(**inputs)

                def replay(src=inputs, dst=outputs):
                    for key, value in segment.forward(**src).items():
                        dst[key].copy_(value)

                manager._graphs["decode"][n] = SimpleNamespace(
                    static_inputs=inputs, static_outputs=outputs,
                    input_fill_values={}, graph=SimpleNamespace(replay=replay),
                )

        manager.warmup_and_capture_all = capture
        return manager

    def forward(input_ids, positions, slots, active):
        return {"logits": torch.stack((input_ids, positions, slots), -1).float() * active[:, None]}

    monkeypatch.setattr(decode_cuda_graph, "CUDAGraphManager", cpu_manager)
    graphs.capture([1, 2, 4], forward)
    graphs.seal()
    graphs.device = CPU
    assert isinstance(graphs.bucketing, decode_cuda_graph.BatchSizeBucketing)
    assert all(isinstance(s, decode_cuda_graph.TensorSpec) for s in graphs.specs.values())
    with pytest.raises(RuntimeError, match="recapture"):
        graphs.capture([1], forward)
    ptr = graphs.manager._static_inputs["decode"][4]["input_ids"].data_ptr()
    graphs.manager.prepare_static_inputs("decode", [4])
    for rows in (4, 1, 0, 3):
        ids = torch.arange(1, rows + 1)
        result = graphs.replay(
            4, input_ids=ids, positions=ids + 1, slots=ids + 2, active=ids > 0
        )
        static = graphs.manager._static_inputs["decode"][4]
        assert ptr == static["input_ids"].data_ptr()
        assert not static["active"][rows:].any()
        assert not static["slots"][rows:].any()
        assert torch.equal(result["logits"], torch.stack((ids, ids + 1, ids + 2), -1).float())
    with pytest.raises(ValueError, match="graph inputs"):
        graphs.replay(4, input_ids=ids)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires CUDA")
def test_cuda_real_graph_static_addresses_and_masked_padding():
    device = torch.device("cuda", torch.cuda.current_device())
    graphs = decode_cuda_graph.DecodeGraphs(device, 2)

    def segment(input_ids, positions, slots, active):
        return {"logits": torch.stack((input_ids + positions, slots), -1).float() * active[:, None]}

    graphs.capture((1, 4), segment)
    graphs.seal()
    inputs = graphs.manager._static_inputs["decode"][4]
    original = {name: t.data_ptr() for name, t in inputs.items()}
    for n in (4, 2, 0, 1):
        ids = torch.arange(n, device=device)
        data = dict(input_ids=ids + 1, positions=ids + 2, slots=ids, active=ids >= 0)
        actual = graphs.replay(4, **data)
        assert torch.equal(actual["logits"], segment(**data)["logits"])
        assert not inputs["active"][n:].any()
        assert original == {name: t.data_ptr() for name, t in inputs.items()}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CSA2 capture requires CUDA")
@torch.no_grad()
def test_cuda_paged_csa2_replay_crosses_page_and_window_boundaries():
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) not in ((9, 0), (10, 0), (10, 3), (12, 0)):
        pytest.skip("V4.1 kernels require SM90, SM100, SM103, or SM120")
    torch.manual_seed(812)
    c = replace(
        _small(), hidden_size=128, q_lora_rank=128, head_dim=128,
        qk_rope_head_dim=64, index_head_dim=128, o_lora_rank=128,
    )
    weights = DeepSeekV41CSA2Attention(c, 1).to(device).state_dict()
    layer = serving_csa2.ServingCSA2Attention(c, 1)
    table = torch.tensor([[2, 0, 1]], device=device)
    remote = torch.tensor([[1, 2, 0]], device=device)
    x = torch.randn(1, 128, dtype=torch.bfloat16, device=device)
    starts = torch.zeros(1, dtype=torch.long, device=device)
    widths = torch.zeros_like(starts)

    def stores():
        host = SimpleNamespace(
            page_size=64, count=3, scratch=3, mapped=SidePages.empty(c, 64, 4, device)
        )
        window = {1: torch.zeros(192, 132, dtype=torch.uint8, device=device)}
        return SidePages.empty(c, 64, 4, device), window, host

    def step(pages, primary, host):
        batch = serving_csa2.CSA2Batch(
            c, starts, widths, 1, 192, table, pages, primary, remote, host
        )
        out = layer(x, [batch], weights=weights)
        batch.commit(widths)
        return out

    replay, eager = stores(), stores()
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for _ in range(3):
            step(*replay)
    torch.cuda.current_stream(device).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = step(*replay)
    widths.fill_(1)
    for position in range(131):
        starts.fill_(position)
        x.normal_()
        graph.replay()
        expected = step(*eager)
        if position in (0, 1, 63, 64, 127, 128, 130):
            torch.testing.assert_close(captured, expected, rtol=0, atol=0)
    pages, window, host = replay
    assert torch.equal(window[1], eager[1][1])
    assert torch.equal(pages.compressed[1], eager[0].compressed[1])
    assert torch.equal(pages.indexer[1], eager[0].indexer[1])
    assert torch.equal(pages.tails[1], eager[0].tails[1])
    assert host.mapped.lengths[remote[0]].tolist() == [64, 128, 131]
    assert pages.lengths[table[0]].tolist() == [64, 128, 131]


@torch.no_grad()
def test_paged_csa2_prefill_odd_pair_page_crossing_and_partial_verify(monkeypatch):
    torch.manual_seed(97)
    c = _small()
    host, primary = _host(c), _primary(c)
    local = PagedKV(c, primary, host, 2, 16, CPU)
    table = primary.get_cuda_graph_page_table()[:1].long()
    remote = torch.tensor([[4, 3, 0, 5]])
    local.table[1] = table[0]
    local.host_table[1] = remote[0]
    ref = DeepSeekV41MultiPoolKVState(c, max_seq_len=16)
    layers = [DeepSeekV41CSA2Attention(c, i) for i in range(c.num_hidden_layers)]
    operators = [serving_csa2.ServingCSA2Attention(c, i) for i in range(len(layers))]
    monkeypatch.setattr(serving_csa2, "mxfp8_linear", reference_mxfp8_linear)

    def offload(i, raw):
        # Simulate the worker's primary offload and subsequent restore with
        # unrelated physical CPU/GPU page numbers.
        for j in range(raw.size(1)):
            primary.data[i][table[0, j // 4], j % 4, 0] = raw[0, j]

    for start, width, accepted in ((0, 5, 5), (5, 6, 2), (7, 3, 0), (7, 1, 1), (8, 1, 1)):
        fresh = start == 0
        batch = serving_csa2.CSA2Batch(
            c, torch.tensor([start]), torch.tensor([width]), width, width if fresh else 16,
            remote if fresh else table, host.mapped if fresh else local.pages,
            None if fresh else local.window, remote, host, prefill=fresh,
            offload=offload if fresh else None,
        )
        snapshot = [t.clone() for t in primary.data]
        before = host.mapped.lengths.clone()
        ref.snapshot()
        with ref.stage(torch.empty(1, width), start) as chunk:
            for layer, op in zip(layers, operators, strict=True):
                x = torch.randn(1, width, c.hidden_size).bfloat16()
                expected = layer(x, chunk)
                actual = op(x.flatten(0, 1), [batch], weights=layer.state_dict())
                torch.testing.assert_close(actual, expected[0], rtol=0, atol=0)
        assert torch.equal(host.mapped.lengths, before)
        if not fresh:
            assert all(torch.equal(x, y) for x, y in zip(snapshot, primary.data, strict=True))
        if accepted:
            batch.commit(torch.tensor([accepted]))
            ref.commit(accepted)
        else:
            batch.abort()
            ref.rollback()
        with pytest.raises(RuntimeError, match="resolved"):
            batch.abort()
        length = start + accepted
        last = (length - 1) // 4
        if fresh:
            local.restore(torch.tensor([1]), torch.tensor([length]))
        for j in range(last + 1):
            end = min(length, (j + 1) * 4)
            assert host.mapped.lengths[remote[0, j]] == end
            assert local.pages.lengths[table[0, j]] == end
        for i in c.kv_source_layer_ids:
            r = c.compress_ratios[i]
            for group in range(length // r):
                raw = group * r
                a, b = table[0, raw // 4], remote[0, raw // 4]
                j = raw % 4 // r
                for pool, target in (
                    ("compressed", ref.compressed_kv[i]), ("indexer", ref.indexer_k[i])
                ):
                    expected = serving_csa2.pack(target)[0, group]
                    assert torch.equal(getattr(host.mapped, pool)[i][b, j], expected)
                    assert torch.equal(getattr(local.pages, pool)[i][a, j], expected)
            if r == 2 and length % 2:
                tail = ref.tails[i]
                expected = torch.stack((tail.kv_state[0, 0], tail.score_state[0, 0]))
                assert torch.equal(local.pages.tails[i][table[0, last]], expected)
                assert torch.equal(host.mapped.tails[i][remote[0, last]], expected)


def test_candidate_block_reuse_reserves_most_recent_and_masks_future():
    c = replace(_small(), index_topk=3, candidate_block_size=2, candidate_topk_blocks=2)
    scores = torch.tensor([[[9, 8, 7, 6, 5, 4, 3, 2]]], dtype=torch.float32).expand(1, 3, 8)
    lengths = torch.tensor([[[6], [7], [8]]])
    idx, keep = serving_csa2.rank_keys(scores, lengths, c, 3, None)
    assert idx.tolist() == [[[0, 1, 2]] * 3]
    other = torch.tensor([[[1, 0, 100, 200, 3, 4, 5, 6]]], dtype=scores.dtype).expand_as(scores)
    idx, _ = serving_csa2.rank_keys(other, lengths, c, 4, keep)
    assert idx.tolist() == [[[0, 4, 5], [0, 1, 6], [0, 6, 7]]]
    with pytest.raises(RuntimeError, match="candidate source"):
        serving_csa2.rank_keys(other, lengths, c, 4, None)


def test_paged_engram_hash_history_respects_dead_images_and_rejected_tokens():
    c = _small()
    layout = EngramLayout.build((1, 4), 4, 2, 32, 17)
    mapping = DeepSeekV41EngramTokenizerMap(torch.arange(64), 64, 2)
    state = NgramHashState(mapping, layout, 1, 32)
    host = _host(c)
    table = torch.tensor([[2, 1, 5]])
    ids = torch.tensor([[7, 4, 3, 13, 28, 12, 5, 1, 19]])
    mask = torch.tensor([[False, True, True, False, False, False, False, True, False]])
    for start, n, accepted in ((0, 5, 4), (4, 5, 2), (6, 3, 3)):
        sl = slice(start, start + n)
        batch = serving_csa2.CSA2Batch(
            c, torch.tensor([start]), torch.tensor([n]), n, 12, table,
            host.mapped, None, table, host, prefill=True,
        )
        actual = hash_interval(state, batch, ids[:, sl], mask[:, sl])
        expected = state(ids[:, sl], start, ~mask[:, sl])
        assert torch.equal(actual, expected[0])
        for i, pool in batch.pages.tails.items():
            batch.tails[i] = pool.new_zeros(1, n, *pool.shape[1:])
        batch.commit(torch.tensor([accepted]))
        end = start + accepted
        state.rollback(end)
        page = table[0, (end - 1) // 4]
        assert torch.equal(host.mapped.history[page], state.cache[0, end - 3:end])


def test_packed_engram_chains_local_and_restored_prefix_history():
    c = _small()
    layout = EngramLayout.build((1, 4), 4, 2, 32, 17)
    mapping = DeepSeekV41EngramTokenizerMap(torch.arange(64), 64, 2)
    state = NgramHashState(mapping, layout, 1, 16)
    host = _host(c)
    table = torch.tensor([[0, 1, -1], [0, 1, 2], [0, 1, 3], [0, 4, -1]])
    pages = SidePages.empty(c, 4, 6, CPU)
    prefix = torch.tensor([1, 7, 8, 2])
    pages.lengths[0] = len(prefix)
    pages.history[0] = prefix[-3:]
    counts = [4, 1, 3, 2]
    batch = serving_csa2.CSA2Batch.packed(
        c, [4, 8, 8, 4], counts, table, pages, [], table, host, Mock(), parents=[-1, 0, 0, -1],
    )
    ids = torch.arange(10, 20)
    mask = ids == 12
    actual = hash_interval(state, batch, ids, mask)
    expected = []
    for i, row in enumerate(ids.split(counts)):
        full = torch.cat((prefix, ids[:4], row)) if i in (1, 2) else torch.cat((prefix, row))
        expected.append(state(full[None], 0, full[None] != 12)[0, -len(row):])
    assert torch.equal(actual, torch.cat(expected))
    assert batch.prior_history.tolist() == [[7, 8, 2], [11, -1, 13], [11, -1, 13], [7, 8, 2]]


@torch.no_grad()
def test_packed_varlen_network_matches_independent_engram_rows(monkeypatch):
    torch.manual_seed(211)
    layout = EngramLayout.build((1, 4), 4, 2, 32, 17)
    mapping = DeepSeekV41EngramTokenizerMap(torch.arange(64), 64, 2)
    c = replace(
        _small(), engram_layer_ids=layout.layer_ids, engram_num_embeddings=layout.num_embeddings,
        engram_head_dim=32, engram_n_heads=2, engram_vocab_size=17, engram_compressed_vocab_size=64,
    )
    oracle = DeepSeekV41FlashForCausalLM(c, token_map=mapping)
    m = _runtime(c, "prefill")
    m.embed_tokens, m.norm, m.lm_head = oracle.embed, oracle.norm.weight, oracle.head
    m.hash_state = NgramHashState(mapping, layout, 1, 1)
    monkeypatch.setattr(serving_hc, "hc_pre", serving_hc.reference_hc_pre)
    monkeypatch.setattr(serving_hc, "hc_post", serving_hc.reference_hc_post)
    monkeypatch.setattr(serving_hc, "hc_mixes", serving_hc.reference_hc_mixes)
    monkeypatch.setattr(serving_csa2, "mxfp8_linear", reference_mxfp8_linear)
    m.layers = nn.ModuleList()
    for i, ref in enumerate(oracle.layers):
        block = serving_model._Block(_small(), i, ref.state_dict(), CPU, None)
        block.attn.register_forward_pre_hook(
            lambda module, args, kwargs, layer=ref: (args, {"weights": layer.attn.state_dict()}),
            with_kwargs=True,
        )
        block.ffn = ref.ffn
        if ref.engram is not None:
            block.engram_index = ref.engram_index
            block.engram = ref.engram
            block.engram.register_forward_pre_hook(
                lambda module, args: (args[0], args[1], ~args[2]) if args[0].ndim == 3 else None
            )
        m.layers.append(block)
    counts = [5, 11, 7]
    ids = torch.randint(0, 64, (sum(counts),))
    table = torch.tensor([[1, 3, -1], [6, 0, 2], [4, 5, -1]])
    window = [torch.zeros(7 * 4, 33, dtype=torch.uint8) for _ in m.layers]
    batch = serving_csa2.CSA2Batch.packed(
        c, [0] * 3, counts, table, SidePages.empty(c, 4, 8, CPU), window, table, m.host, Mock()
    )
    expected = [oracle(row[None]) for row in ids.split(counts)]
    logits, taps = m._network(ids, [batch], tail_rows=torch.tensor([4, 15, 22]))
    torch.testing.assert_close(logits, torch.cat([r.logits[:, -1] for r in expected]), atol=1e-5, rtol=0)
    for i in c.dspark_target_layer_ids:
        target = torch.cat([r.hidden_taps[i][0] for r in expected])
        torch.testing.assert_close(taps[i], target, atol=0, rtol=0)


def _stub_network(m, ids, batches, *, tail_rows=None, **kw):
    cursor = 0
    for batch in batches:
        n = len(ids) if batch.varlen_prefill else len(batch.starts) * batch.width
        shape = (n, 1) if batch.varlen_prefill else (len(batch.starts), batch.width, 1)
        values = ids[cursor:cursor + n].view(shape)
        raw = values.byte().expand(*shape[:-1], 33).contiguous()
        if batch.varlen_prefill:
            for target, pools, dim in (
                (batch.compressed, batch.pages.compressed, 2),
                (batch.keys, batch.pages.indexer, 2),
                (batch.tails, batch.pages.tails, 1),
            ):
                for layer, pool in pools.items():
                    target[layer] = pool.new_zeros(1, n, *pool.shape[dim:])
        else:
            for layer, pool in batch.pages.tails.items():
                batch.tails[layer] = pool.new_zeros(*shape[:-1], *pool.shape[1:])
        for i in range(m.config.num_hidden_layers):
            if batch.offload is not None:
                batch.offload(i, raw + i)
            else:
                batch.window[i] = raw + i
        cursor += n
    output = ids.float().unsqueeze(-1).repeat(1, m.config.vocab_size)
    if tail_rows is not None:
        output = output.index_select(0, tail_rows) if len(tail_rows) else None
    taps = CapturedHiddenStates(capture_spec=m.capture_spec)
    for layer in m.config.dspark_target_layer_ids:
        taps[layer] = ids.bfloat16().unsqueeze(-1).repeat(1, m.config.hidden_size) + layer
    return output, taps


def _phase(monkeypatch, ids):
    ps = SimpleNamespace(cur_batch=ids, position_ids=None, kv_append_callback=Mock())
    monkeypatch.setattr(worker_runtime.AttnWrapperBase, "current_phase_state", lambda: ps)
    return ps


def test_packed_and_padded_prefill_host_offload_and_last_rows(monkeypatch):
    m = _runtime(_small(), "prefill")
    ps = _phase(monkeypatch, [77, 99])
    ps.prepack_seq_lengths = [3, 2]
    m._network = Mock(side_effect=lambda *args, **kwargs: _stub_network(m, *args, **kwargs))
    for name in (
        "retire_pending_prefill_offloads_before_layer", "pin_prefill_offload_tensor",
        "track_prefill_offload_task",
    ):
        monkeypatch.setattr(worker_runtime.AttnWrapperBase, name, Mock())
    m.admit(AdmitContext(["a", "b"]))
    ids = torch.tensor([11, 7, 3, 22, 13])
    logits = m.run_prefill_model_pass(ids, torch.tensor([2, 4]))
    assert logits[:, 0].tolist() == [3, 13]
    assert m.host.mapped.lengths[[4, 8]].tolist() == [3, 2]
    calls = m.host.view.async_offload_layer_kv_range_to_host.call_args_list
    assert len(calls) == 12
    for i, call in enumerate(calls):
        layer, row = divmod(i, 2)
        data = call.kwargs
        assert data["layer_idx"] == layer
        assert data["raw_start_positions"] == [0]
        assert data["sequence_ids"] == [ps.cur_batch[row]]
        assert data["token_counts"] == [ps.prepack_seq_lengths[row]]
        assert data["v_tensor"] is None
        raw = data["k_tensor"].view(torch.uint8)
        assert raw.shape == (1, ps.prepack_seq_lengths[row], 1, 33)
        assert torch.equal(raw[0, :, 0, 0], ids.split([3, 2])[row] + layer)
    assert m.run_prefill_model_pass(ids, None) is None
    padded = torch.tensor([[11, 7, 3], [22, 13, 0]])
    out = m(padded, attention_mask=padded != 0)
    assert torch.equal(out.logits[:, 0], logits)
    with pytest.raises(ValueError, match="lengths"):
        m.run_prefill_model_pass(ids[:2], None)


class _Graphs:
    def __init__(self):
        self.calls = []

    def capture(self, widths, forward):
        self.bucketing = decode_cuda_graph.BatchSizeBucketing(list(widths))
        self.segment = forward

    def replay(self, size, **data):
        n = len(data["input_ids"])
        width = self.bucketing.get_padded_size(size)
        self.calls.append((n, width))
        padded = {key: F.pad(value, (0, width - n)) for key, value in data.items()}
        return {k: t[:n] for k, t in self.segment(**padded).items()}


def _decoder(monkeypatch):
    m = _runtime(_small(), "decode")
    ps = _phase(monkeypatch, [77, 99])
    m.draft = Mock()
    m.embed_tokens, m.lm_head = Mock(), Mock()
    m._network = lambda *a, **kw: _stub_network(m, *a, **kw)
    m.graphs = _Graphs()
    m.admit(AdmitContext(["a", "b"], [2, 4]))
    pg = _primary(m.config)
    assert m.prewarm_decode_graphs(pg, (1, 2)) == (1, 2)
    m.draft.prewarm.assert_called_once()
    assert m.prewarm_decode_graphs(pg, (1, 2)) == (1, 2)
    m.draft.prewarm.assert_called_once()
    m.set_num_tokens_per_rank(2)
    return m, ps


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("major", [9, 10, 12])
def test_decode_sm90_prewarm_before_capture(monkeypatch, major, wrapped):
    m = _runtime(_small(), "decode")
    m.device = torch.device("cuda")
    m.comm = m.embed_tokens = m.lm_head = None
    events = []

    def layer(index):
        module = nn.Module()
        module.backend = SimpleNamespace(
            prewarm_humming=lambda width: events.append((index, width))
        )
        ffn = wrappers.DeepSeekV41FlashExpertWrapper(module, index, resident={})
        return SimpleNamespace(ffn=ffn)

    m.draft = SimpleNamespace(prewarm=lambda *a, **kw: events.append("draft"))
    if wrapped:
        m.layers = [layer(i) for i in range(40)]
        m.draft.experts = [{}]
        m.draft.head = SimpleNamespace(mtp=[layer(40)])
    m.graphs = SimpleNamespace(capture=lambda *a: events.append("capture"))
    pool = Mock(v4_ptrs={} if major == 9 else None)
    pool._restore_v4_fused.side_effect = lambda *a, **kw: events.append("restore")
    monkeypatch.setattr(worker_runtime, "PagedKV", Mock(return_value=pool))
    prewarm = Mock(side_effect=lambda *a, **kw: events.append("ep"))
    monkeypatch.setattr(worker_runtime, "prewarm_ep8", prewarm)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (major, 0))
    zeros = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda n, *, dtype, device: zeros(n, dtype=dtype))

    def forward(ids, positions, slots, active):
        assert not slots.any() and not active.any()
        events.append(len(ids))

    m._graph_forward = forward
    m.prewarm_decode_graphs(object(), (1, 2))
    humming = [(i, 2) for i in range(41)] if wrapped else []
    assert prewarm.call_args.kwargs["vocab_size"] == m.config.vocab_size
    if major == 9:
        pool._restore_v4_fused.assert_called_once()
        assert pool._restore_v4_fused.call_args.kwargs == {"columns": 1, "compressed": True}
    warmup = ["restore", *humming, 1, 2] if major == 9 else []
    assert events == ["ep", *warmup, "draft", "capture"]


def test_shared_expert_cuda_fused_projection(monkeypatch):
    x = SimpleNamespace(is_cuda=True)
    weights = {
        f"shared_experts.{name}.{kind}": object()
        for name in ("w13", "w2") for kind in ("weight", "scale")
    }
    quant = Mock(return_value=(object(), object()))
    gemm, fused = Mock(), Mock()
    monkeypatch.setattr(serving_moe, "act_quant_for_linear", quant)
    monkeypatch.setattr(serving_moe, "fp8_block32_gemm", gemm)
    monkeypatch.setattr(serving_moe, "swiglu_clamp_mxfp8_linear", fused)
    assert serving_moe.shared_expert(x, weights, 10.0) is fused.return_value
    quant.assert_called_once_with(x)
    gemm.assert_called_once_with(
        *quant.return_value, weights["shared_experts.w13.weight"], weights["shared_experts.w13.scale"]
    )
    fused.assert_called_once_with(
        gemm.return_value, 10.0, weights["shared_experts.w2.weight"], weights["shared_experts.w2.scale"]
    )


def test_decode_host_lease_validation(monkeypatch):
    m, _ = _decoder(monkeypatch)
    positions = torch.zeros(2, dtype=torch.long)
    table = m.host.view.build_page_table
    table.side_effect = None
    for invalid in ([[4]], [[], [8]], [[4, 4], [8]], [[-1], [8]], [[4], [m.host.count]]):
        table.return_value = invalid
        with pytest.raises(ValueError, match="host page leases"):
            m._bind_rows((77, 99), positions)
    table.return_value = [[4], [8, 7]]
    m._bind_rows((77, 99), positions)
    assert m.pool.host_table[1:3, :2].tolist() == [[4, -1], [8, 7]]


def test_decode_page_version_refresh_reuses_slots(monkeypatch):
    m, _ = _decoder(monkeypatch)
    positions = torch.zeros(2, dtype=torch.long)
    sids = (77, 99)
    slots = m._bind_rows(sids, positions)
    assert m._bind_rows(sids, positions) is slots
    assert m.host.view.build_page_table.call_count == 1
    m.primary.get_page_table_version = lambda: 2
    m.primary.get_cuda_graph_page_table()[0, 1] = 10
    assert m._bind_rows(sids, positions) is slots
    assert m.pool.table[1, 1] == 10
    assert m.host.view.build_page_table.call_count == 2
    assert m._bind_rows((99, 77), positions) is slots
    assert m.pool.table[1:3, 0].tolist() == [7, 2]
    assert m.pool.host_table[1:3, 0].tolist() == [8, 4]
    with pytest.raises(ValueError, match="active sequence IDs"):
        m._bind_rows((77, 77), positions)


def test_decode_lifecycle_reorder_completed_row_and_empty_peer(monkeypatch):
    m, ps = _decoder(monkeypatch)
    assert m.model is m
    assert m.get_spec_target_interface() is m
    with pytest.raises(RuntimeError, match="cannot change"):
        m.prewarm_decode_graphs(_primary(m.config), (1, 2))
    with pytest.raises(ValueError, match="duplicate"):
        m.admit(AdmitContext(["a", "a"], [0, 1]))
    with pytest.raises(ValueError, match="admission rows"):
        m.admit(AdmitContext(["a", "b"], [1, 1]))
    m.on_decode_step_metadata(torch.tensor([1, 1]), m.config.index_topk)
    out = m(torch.tensor([[8], [11]]), position_ids=torch.tensor([[0], [0]]))
    assert out.logits[:, 0, 0].tolist() == [8, 11]
    assert ps.kv_append_callback.call_count == 6
    assert m.host.mapped.lengths[[4, 8]].tolist() == [1, 1]
    assert m.primary.data[0][2, 0, 0, 0] == 8
    # The second row is complete. Reorder before testing its frozen position.
    ps.cur_batch = [99, 77]
    m.on_decode_step_metadata(torch.tensor([1, 2]), None)
    m(torch.tensor([[19], [17]]))
    assert m.host.mapped.lengths[[4, 8]].tolist() == [2, 1]
    assert m.primary.data[0][7, 0, 0, 0] == 11
    assert m.primary.data[0][2, 1, 0, 0] == 17
    staged = ps.kv_append_callback.call_args_list[6].args[1]
    assert staged.view(torch.uint8)[:, 0, 0, 0].tolist() == [11, 17]
    ps.cur_batch = []
    m.on_decode_step_empty()
    out = m(torch.empty(0, 1, dtype=torch.long))
    assert out.logits.shape == (0, 1, 64)
    assert m.graphs.calls == [(2, 2), (2, 2), (0, 2)]
    assert ps.kv_append_callback.call_count == 12
    m.on_decode_round_cleanup()
    assert not m._bound and m._step_lengths is None
    with pytest.raises(RuntimeError, match="synchronized"):
        m.parallel_width()


def test_capture_failure_releases_arena_and_allows_clean_retry(monkeypatch):
    m = _runtime(_small(), "decode")
    m.draft, m.embed_tokens, m.lm_head = Mock(), Mock(), Mock()
    m.graphs = Mock()
    m.graphs.capture.side_effect = RuntimeError("capture failed")
    pg = _primary(m.config)
    suspend = Mock()
    monkeypatch.setattr(PagedKV, "suspend", suspend)
    m.set_num_tokens_per_rank(2)
    with pytest.raises(RuntimeError, match="capture failed"):
        m.prewarm_decode_graphs(pg, (1, 2))
    suspend.assert_called_once()
    assert m.pool is None and m.primary is None
    assert m.parallel_width() == 2
    m.graphs = _Graphs()
    assert m.prewarm_decode_graphs(pg, (1, 2)) == (1, 2)
    assert m.primary is pg


def test_dspark_verified_prefix_transaction_and_abort(monkeypatch):
    m, _ = _decoder(monkeypatch)
    capture = Mock()
    ids = torch.tensor([[4, 5, 6, 7, 8, 9], [10, 11, 12, 13, -1, -1]])
    params = dict(
        input_ids=ids, prefix_lengths=torch.tensor([0, 0]),
        valid_token_widths=torch.tensor([6, 4]),
        capture_layer_indices=m.capture_spec.target_layer_ids,
        capture_spec=m.capture_spec, kv_capture=capture,
    )
    before = m.primary.data[0].clone()
    result = m.verify_forward(**params)
    assert result.logits.shape == (2, 6, 64)
    assert result.captured_hidden_states.capture_spec == m.capture_spec
    assert result.captured_hidden_states[3].shape == (2, 6, 32)
    assert torch.equal(m.primary.data[0], before)
    result.abort()
    assert torch.equal(m.primary.data[0], before)
    capture.assert_not_called()
    capture.side_effect = RuntimeError("offload failed")
    result = m.verify_forward(**params)
    with pytest.raises(RuntimeError, match="offload failed"):
        result.commit(torch.tensor([2, 1]))
    result.abort()
    assert torch.equal(m.primary.data[0], before)
    assert not m.host.mapped.lengths.any()
    capture.reset_mock(side_effect=True)
    result = m.verify_forward(**params)
    with pytest.raises(RuntimeError, match="resolved verification"):
        m.verify_forward(**params)
    result.commit(torch.tensor([5, 0]))
    assert capture.call_count == 6
    payload = capture.call_args_list[0].args[1].view(torch.uint8)
    assert payload.shape == (2, 6, 1, 33)
    assert not payload[0, 5:].any() and not payload[1].any()
    assert m.host.mapped.lengths[[4, 3, 8]].tolist() == [4, 5, 0]
    assert m.primary.data[0][2, :, 0, 0].tolist() == [4, 5, 6, 7]
    assert m.primary.data[0][0, :, 0, 0].tolist() == [8, 0, 0, 0]
    assert not m.primary.data[0][7].any()
    with pytest.raises(RuntimeError, match="already been resolved"):
        result.abort()
    with pytest.raises(RuntimeError, match="non-contiguous"):
        m.verify_forward(**params)
    with pytest.raises(ValueError, match="HC mean"):
        m.verify_forward(**{**params, "capture_layer_indices": (2, 3, 4)})


@torch.no_grad()
def test_published_draft_binds_projectors_and_requires_every_scale(monkeypatch):
    c = _small()
    cfg = DSparkConfig(
        hidden_size=32, vocab_size=64, noise_token_id=63, num_attention_heads=2,
        head_dim=32, qk_rope_head_dim=8, q_lora_rank=32, o_groups=2, o_lora_rank=16,
        n_routed_experts=4, moe_intermediate_size=32, markov_rank=16,
        target_layer_ids=c.dspark_target_layer_ids,
    )
    monkeypatch.setattr(serving_draft, "DSparkConfig", lambda: cfg)
    model = DSparkDraft(cfg)
    weights = {}
    for name, value in model.state_dict().items():
        if name.endswith((".wq_a.weight", ".wq_b.weight", ".wkv.weight",
                          ".wo_b.weight", ".main_proj.weight")):
            weights[name] = value.to(torch.float8_e4m3fn)
            weights[name.removesuffix("weight") + "scale"] = torch.full(
                tuple(n // 32 for n in value.shape), 127, dtype=torch.uint8
            )
        else:
            weights[name] = value.bfloat16()
    store = Mock()
    store.bind.side_effect = lambda module, shard: shard
    draft = serving_draft.DraftWeights(c, weights, CPU)
    draft.bind(store, None, lambda: 1)
    head = draft.get(cfg, DSparkDraft)
    assert store.bind.call_count == 3
    assert isinstance(head.mtp[0].main_proj, serving_draft._Projection)
    for layer in head.mtp:
        assert isinstance(layer.attn.wo_b, serving_draft._Projection)
        assert layer.attn.wo_a.weight.dtype == torch.bfloat16
        assert layer.attn.attn_sink.dtype == torch.float32
        assert layer.hc is serving_hc
        assert layer.ffn.module.top_k == 3
    with pytest.raises(RuntimeError, match="already bound"):
        draft.bind(store, None, lambda: 1)
    del weights["mtp.1.attn.wkv.scale"]
    incomplete = serving_draft.DraftWeights(c, weights, CPU)
    with pytest.raises(ValueError, match="missing DSpark MXFP8 scale"):
        incomplete.bind(store, None, lambda: 1)
    assert incomplete.head is None


@torch.no_grad()
def test_dspark_executor_proposes_verifies_and_retires_only_accepted_rows(monkeypatch):
    torch.manual_seed(1589)
    m, _ = _decoder(monkeypatch)
    c = m.config
    cfg = DSparkConfig(
        hidden_size=c.hidden_size, vocab_size=c.vocab_size, noise_token_id=63,
        num_attention_heads=2, head_dim=32, qk_rope_head_dim=8,
        q_lora_rank=32, o_groups=2, o_lora_rank=16,
        n_routed_experts=4, moe_intermediate_size=32, markov_rank=16,
        target_layer_ids=c.dspark_target_layer_ids,
    )
    draft = DSparkDraft(cfg)
    for key, param in draft.named_parameters():
        if ".hc_" in key:
            param.normal_(0, 0.1)
    m.draft = SimpleNamespace(cfg=cfg)
    m.mtp_state_dict = draft.state_dict()
    m.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size, dtype=torch.bfloat16)
    m.lm_head = nn.Linear(c.hidden_size, c.vocab_size, bias=False, dtype=torch.bfloat16)
    taps = CapturedHiddenStates(
        {i: torch.randn(2, 2, c.hidden_size).bfloat16() for i in cfg.target_layer_ids},
        capture_spec=m.capture_spec,
    )
    state = DecodeTensorState(
        batch_key=(77, 99), row_epochs=(0, 0),
        cache_seqlens=torch.tensor([2, 1], dtype=torch.int32),
        remaining_budget=torch.tensor([6, 1], dtype=torch.int32),
        row_finished_mask=torch.zeros(2, dtype=torch.bool),
        last_tokens=torch.tensor([2, 15]), hidden_taps=taps,
    )
    m.host.mapped.lengths[[4, 8]] = state.cache_seqlens.long()
    plan = SimpleNamespace(
        step_id=7, batch_key=state.batch_key, row_epochs=state.row_epochs, step_advance_cap=6
    )
    view = SimpleNamespace(state=state, plan=plan, draft_k=5, write_widths=state.remaining_budget)
    append = Mock(return_value={})
    offload = AcceptedKVOffload(positions={77: 2, 99: 1}, append=append, record_events=Mock())
    executor = m.create_dspark_executor(
        state=state, prefill_view=view, kv_offload=offload,
        compact_fn=Mock(), event_factory=Mock(), resume_view=Mock(),
        control=SimpleNamespace(agreed_depth=5),
    )
    assert executor.algorithm.name == "dspark"
    assert executor.policy.decide_draft_k(7, 0, executor.algorithm.capability) == 5
    accepted, verify = executor._forward_accept(view)
    assert accepted.counts[1] == 1
    assert not m.primary.data[0].any()
    assert verify.hidden_taps.capture_spec == m.capture_spec
    executor._on_commit(view, accepted, verify)
    assert m._pending is None
    ends = state.cache_seqlens + accepted.counts
    for row, end in zip(([4, 3], [8, 7]), ends.tolist(), strict=True):
        for j in range((end + 3) // 4):
            assert m.host.mapped.lengths[row[j]] == min(end, (j + 1) * 4)
    append.assert_not_called()
    counts = tuple(accepted.counts.tolist())
    offload.retire(plan, SimpleNamespace(retired_token_counts=counts))
    assert append.call_args.kwargs["token_counts"] == counts
    assert len(append.call_args.kwargs["primary_entries"]) == c.num_hidden_layers
    assert append.call_args.kwargs["raw_start_positions"] == (2, 1)


@torch.no_grad()
def test_vision_grid_delimiters_bias_vl_and_packed_offsets():
    torch.manual_seed(841)
    c = replace(_small(), vision_config=VisionConfig(2, 16, 2, 32, 1, dim=32))
    m = _runtime(c, "prefill")
    vision = DeepSeekV41VisionTower(c.vision_config)
    aligner = DeepSeekV41Aligner(c.vision_config)
    weights = {
        **{"vision." + name: t for name, t in vision.state_dict().items()},
        **{"aligner." + name: t for name, t in aligner.state_dict().items()},
        "image_start": torch.full((32,), -2, dtype=torch.bfloat16),
        "image_newline": torch.full((32,), -3, dtype=torch.bfloat16),
        "image_end": torch.full((32,), -4, dtype=torch.bfloat16),
    }
    m._bind_vision(weights)
    m.embed_tokens = nn.Embedding(IMAGE_TOKEN_ID + 1, 32, dtype=torch.bfloat16)
    patches = torch.randn(9, 12, dtype=torch.bfloat16)
    image = SimpleNamespace(
        types=torch.tensor([IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END]),
        n_vit_h=3, n_vit_w=3, patches=patches, start=1,
    )
    ids = torch.tensor([1, 2, 3, *([IMAGE_TOKEN_ID] * 4), 6])
    types = torch.tensor([-1, -1, -1, 0, 1, 2, 3, -1])
    h, mask = m._embed(ids, [2, 6], [None, [image]], types)
    assert torch.equal(mask, types >= 0)
    assert torch.equal(h[~mask], m.embed_tokens(ids[~mask]))
    assert torch.equal(h[4:5], aligner(vision(patches, 3, 3), 3, 3))
    assert h[[3, 5, 6], 0].tolist() == [-2, -3, -4]
    gate = {
        "gate.weight": torch.zeros(2, c.hidden_size),
        "gate.bias": torch.tensor([1.0, 0.0]),
        "gate.bias_vl": torch.tensor([0.0, 1.0]),
    }
    routes, _ = serving_moe.route(h, gate, 1, 1.5, mask)
    assert torch.equal(routes[:, 0], mask.long())
    with pytest.raises(RuntimeError, match="without vision"):
        m._embed(ids, [2, 6], None, None)


@torch.no_grad()
def test_backbone_taps_are_pre_layer_hc_means_and_hooks_agree(monkeypatch):
    c = replace(
        _small(), num_hidden_layers=40, compress_ratios=(0,) * 40,
        kv_source_layer_ids=(), index_source_layer_ids=(), candidate_source_layer_id=-1,
        dspark_target_layer_ids=(37, 38, 39),
    )
    m = _runtime(c, "prefill")
    m.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size, dtype=torch.bfloat16)
    m.norm = torch.ones(c.hidden_size)
    m.vision = None
    m.lm_head = nn.Linear(c.hidden_size, c.vocab_size, bias=False, dtype=torch.bfloat16)
    m.hash_state = NgramHashState(
        DeepSeekV41EngramTokenizerMap(torch.arange(64), 64, 2),
        EngramLayout.build((1, 14), 4, 2, 32, 17), 1, 1,
    )
    monkeypatch.setattr(serving_hc, "hc_pre", serving_hc.reference_hc_pre)
    monkeypatch.setattr(serving_hc, "hc_post", serving_hc.reference_hc_post)
    monkeypatch.setattr(serving_hc, "hc_mixes", serving_hc.reference_hc_mixes)

    class Branch(nn.Module):
        def forward(self, x, metadata):
            return x * 0.01

    weights = {}
    for part in ("attn", "ffn"):
        weights[part + "_norm.weight"] = torch.ones(32)
        weights["hc_" + part + "_fn"] = torch.randn(24, 128) * 0.02
        weights["hc_" + part + "_base"] = torch.randn(24)
        weights["hc_" + part + "_scale"] = torch.ones(3)
    m.layers = nn.ModuleList()
    incoming, hooked = {}, {}
    for i in range(40):
        layer = serving_model._Block(c, i, weights, CPU, None)
        layer.attn = Branch()
        layer.ffn = Branch()
        assert layer.self_attn is layer.attn
        if i in c.dspark_target_layer_ids:
            def before(module, args, index=i):
                incoming[index] = args[0].mean(-2)

            def after(module, args, outputs, index=i):
                hooked[index] = outputs[0]

            layer.register_forward_pre_hook(before)
            layer.register_forward_hook(after)
        m.layers.append(layer)
    table = torch.tensor([[2]])
    batch = serving_csa2.CSA2Batch(
        c, torch.tensor([0]), torch.tensor([3]), 3, 3,
        table, m.host.mapped, None, table, m.host, prefill=True,
    )
    probe = Mock()
    logits, taps = m._network(
        torch.tensor([3, 4, 5]), [batch], tail_rows=torch.tensor([2]), layer_probe=probe
    )
    assert logits.shape == (1, 64)
    assert probe.call_count == 40
    assert tuple(taps) == (37, 38, 39)
    shared = m.shared_phase_weights()
    assert shared["head.weight"] is m.lm_head.weight
    assert shared["embed.weight"] is m.embed_tokens.weight
    assert shared["layers.37.hc_attn_fn"] is m.layers[37].mixes["attn"][0]
    assert shared["layers.39.ffn_norm.weight"] is m.layers[39].norms["ffn"]
    assert not any(".experts." in key or ".attn." in key for key in shared)
    for index in taps:
        assert torch.equal(taps[index], incoming[index])
        assert torch.equal(taps[index], hooked[index])


def test_preserve_module_shapes_protects_embed_and_vision_under_archer_init(monkeypatch):
    from batchgen.models.deepseek.deepseekv41_flash.vision import (
        DeepSeekV41Aligner,
        DeepSeekV41VisionTower,
        VisionConfig,
    )
    from batchgen.runtime.utils import config_torch_module_initializer

    modules = {
        m
        for m in torch.nn.modules.__dict__.values()
        if isinstance(m, type) and issubclass(m, torch.nn.Module)
    }
    for module in modules:
        for name in ("__init__", "reset_parameters", "_old_init", "_old_reset_parameters"):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, getattr(module, name))
            elif name.startswith("_old_"):
                monkeypatch.setattr(module, name, None, raising=False)
    config_torch_module_initializer()

    assert nn.Embedding.from_pretrained(torch.randn(8, 4), freeze=True).weight.shape == (1,)

    vc = VisionConfig(
        vision_patch_size=2,
        vision_dim=16,
        vision_n_heads=2,
        vision_inter_dim=32,
        vision_n_layers=1,
        vision_downsample_ratio=2,
        dim=32,
    )
    with torch.device("meta"):
        tower = DeepSeekV41VisionTower(vc)
        aligner = DeepSeekV41Aligner(vc)
    assert tower.patch_embed.proj.weight.shape == (16, 12)
    assert aligner.w1.weight.shape == (32, 64)
    assert aligner.w2.weight.shape == (32, 32)

    assert hasattr(serving_model.DeepSeekV41FlashServingModel.__init__, "__wrapped__")
    with serving_model.preserve_module_shapes():
        w = torch.randn(32, 16, dtype=torch.bfloat16)
        emb = nn.Embedding.from_pretrained(w, freeze=True)
    assert emb.weight.shape == (32, 16)
    assert emb(torch.tensor([[0, 1]])).shape == (1, 2, 16)


def test_bf16_head_returns_float_logits():
    weight = torch.randn(13, 16)
    hidden = torch.randn(2, 3, 16)
    head = serving_model._Head(weight, torch.device("cpu"))
    assert head.weight.dtype == torch.bfloat16
    expected = F.linear(hidden.bfloat16(), weight.bfloat16()).float()
    torch.testing.assert_close(head(hidden), expected, rtol=0, atol=0)
