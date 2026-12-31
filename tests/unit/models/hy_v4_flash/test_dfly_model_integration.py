"""Packed layer taps and six-input target state publication on CPU."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from batchgen.contracts.kv_profile import FP8_DS_MLA_BYTES_PER_TOKEN
from batchgen.models.hy import hy_v4_flash
from batchgen.models.hy.hy_v4_flash import serving_attn, serving_compressed_indexer as index, wrappers
from .test_serving_dfly_rollback import DSA, config, host, oracle_step, pool, transform


def test_flash_imports_are_independent():
    for path in Path(hy_v4_flash.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [alias.name for alias in node.names]
                if isinstance(node, ast.ImportFrom) and node.module:
                    names.append(node.module)
                assert all("hy_v4" not in name.split(".") for name in names), (path, node.lineno)


def test_forward_packed_taps(monkeypatch):
    cfg = config()
    ids = torch.arange(3)
    positions = ids.int()
    x = torch.ones(3, 2)
    monkeypatch.setattr(serving_attn, "project_mla_2d", lambda *args: (x, x, x, x))
    monkeypatch.setattr(serving_attn, "prefill_dense_varlen_mla", lambda *a, **kw: x)
    monkeypatch.setattr(wrappers, "prepare_dense_tiles", lambda *a: [(0, 3, None, 3, None, None)])

    def hc(carrier):
        return carrier[:, 0], torch.ones(3, 4)

    mlp = torch.nn.Identity()
    mlp.post_fc2_norm = lambda h: x
    layers = []
    for i in range(42):
        attn = NS(compressed_indexer=i if i in DSA else None,
                  rotary_emb=lambda p: (None, None), post_proj_norm=lambda h: h)
        layers.append(NS(engram_layer=None, self_attn=attn, hc_attn_layer=hc,
                         hc_mlp_layer=hc, input_layernorm=lambda h: h,
                         post_attention_layernorm=lambda h: h, dense=True, mlp=mlp))
    model = NS(model=NS(embed_tokens=lambda ids: x, layers=layers), config=cfg)
    taps, selections = {}, {}
    wrappers.forward_packed(
        model, ids, positions, positions, None, positions, predecessors=None, external=None,
        kv_stores=[torch.empty(1, 64, 2) for _ in layers], embeddings={}, moe_weights=None,
        index_rows={i: lambda layer, *_: positions + layer for i in DSA},
        decode=False, logit_rows=ids[:0], capture_layer_indices=(41,),
        hidden_callback=taps.__setitem__, selection_callback=selections.__setitem__)
    assert list(taps) == [41]
    assert torch.equal(taps[41], torch.full((3, 4, 2), 85.0))
    assert tuple(selections) == DSA[-5:]
    for layer, logical in selections.items():
        assert torch.equal(logical, positions + layer)


@pytest.mark.parametrize("kv_dtype,kv_width", [
    (torch.bfloat16, 576),
    (torch.uint8, FP8_DS_MLA_BYTES_PER_TOKEN),
])
def test_verify_then_commit(monkeypatch, kv_dtype, kv_width):
    generator = torch.Generator().manual_seed(21)
    n = 14
    cfg = config()
    cfg.pad_token_id, cfg.compressed_kv_dim = 0, 576
    batch = wrappers.PagedFlashBatch(cfg, [torch.empty(1, 64, kv_width, dtype=kv_dtype)] * 42,
                                    n * 2, n, "cpu")
    slots = torch.randperm(n, generator=generator)
    starts = torch.tensor([59, 60, 61, 62, 63, 64, 65, 251, 252, 253, 254, 255, 256, 257])
    ids = torch.randint(1000, (n, 6), generator=generator)
    counts = torch.randperm(n, generator=generator) % 7
    table = torch.randperm(n*2, generator=generator).view(n, 2)
    host_table = torch.randperm(n*6, generator=generator).view(n, 6)
    arena, expected = host(n*6), host(n*6)
    batch.host_arena = arena
    raw = torch.randn(12, n, 6, 128, generator=generator).bfloat16()
    tails = torch.randn(12, n, 4, 131, generator=generator).bfloat16().float()
    history = torch.randint(200, (n, 2), generator=generator)
    data = torch.full((12, n*2, 64*132), 99, dtype=torch.uint8)
    batch.history.device.copy_(history)
    for j, layer in enumerate(DSA):
        batch.pools[layer].tail.device[0].copy_(tails[j])
        batch.pools[layer].data.copy_(data[j])
    monkeypatch.setattr(index, "transform", lambda x, p, rope: transform(x, p))
    indexer = NS(pool=pool, rope=None, token_key_norm=lambda h: h, token_key_projection=lambda h: h)

    def forward(tokens, **kw):
        assert torch.equal(tokens, ids.flatten())
        chain = torch.cat((history[slots], ids), 1)
        assert torch.equal(kw["predecessors"].view(n, 6, 2), chain[:, :-1].unfold(1, 2, 1).flip(-1))
        for j, layer in enumerate(DSA):
            selected = kw["index_rows"][layer](indexer, raw[j].flatten(0, 1), None)
            if layer in DSA[-5:]:
                kw["selection_callback"](layer, selected)
        return tokens

    phase = NS(layout=NS(phase="decode", attention=NS(group_size=1)), forward=forward)
    _, _, selections, view = batch.verify(
        phase, input_ids=ids, prev_lens=starts, slots=slots, state_slots=slots,
        block_table=None, group_table=table, kv_slots=torch.arange(n*6).view(n, 6), regime="dense")
    assert tuple(selections) == DSA[-5:]
    assert torch.equal(batch.history.device, history)
    assert torch.equal(arena.data, expected.data)
    for j, layer in enumerate(DSA):
        assert torch.equal(batch.pools[layer].tail.device[0], tails[j])
        assert torch.equal(batch.pools[layer].data, data[j])
    for b, slot in enumerate(slots):
        oracle_step(b, slot, int(starts[b]), int(counts[b]), ids, raw, view, tails, history,
                    data, expected, table, host_table)
    batch.commit_speculative_verify(counts, input_ids=ids, view=view, slots=slots,
                                    group_table=table, host_arena=arena, host_page_table=host_table)
    assert torch.equal(batch.history.device, history)
    assert torch.equal(arena.data, expected.data)
    for j, layer in enumerate(DSA):
        assert torch.equal(batch.pools[layer].tail.device[0].view(torch.uint8), tails[j].view(torch.uint8))
        assert torch.equal(batch.pools[layer].data, data[j])


def test_private_scores_only_visible_after_group_boundary():
    logits = torch.zeros(6, 520)
    queries = torch.ones(6, 16, 128, dtype=torch.float8_e4m3fn)
    view = NS(slots=torch.tensor([0]), keys=queries[:1, :2].unsqueeze(0),
              scales=torch.tensor([[[1., 2.]]]), first_groups=torch.tensor([511]),
              historical_counts=torch.tensor([[511, 512, 512, 512, 512, 513]]))
    index.overlay_candidates(logits, queries, torch.ones(6, 16), view)
    expected = torch.zeros_like(logits)
    expected[1:, 511] = 2048
    expected[5, 512] = 4096
    assert torch.equal(logits, expected)


def _worker(graphs, kv_dtype=torch.bfloat16, kv_width=2):
    from batchgen.models.hy.hy_v4_flash.worker_runtime import FlashWorkerModel

    model = FlashWorkerModel.__new__(FlashWorkerModel)
    torch.nn.Module.__init__(model)
    model.device = torch.device("cpu")
    model.widths = (1, 2, 4)
    model.config = NS(index_topk=2048)
    model.kv_dtype, model.kv_width = kv_dtype, kv_width
    model._verify_graphs, model._pending_verify = {}, None
    model.owner = NS(_sealed=False, rank=0, engine_config=NS(Basic_Config=NS(enable_cuda_graphs=graphs)))
    model.phase = NS(layout=NS(attention=NS(group_size=1)))
    table = torch.arange(20, dtype=torch.int32).reshape(4, 5)
    model.kv_manager = NS(config=NS(page_size_tokens=64), get_cuda_graph_page_table_storage=lambda: table,
                          get_cuda_graph_page_table=lambda: table, page_table_slot_index_tensor=torch.tensor([1, 0, 2]))
    model.group_table = torch.zeros(4, 2, dtype=torch.int32)
    model.seq_lengths = torch.zeros(4, dtype=torch.int32)
    model.seq_lengths[:3] = 254
    model.free_pages = list(range(3, 8))
    model.bound = {i: NS(slot=2-i, pages=[i], reservation=254, shared_keys=[None]) for i in range(3)}
    host = NS(page_tokens=64)
    model._host = lambda: (NS(build_page_table=lambda ids: [list(range(5)) for _ in ids]), host)
    calls = []

    def verify(phase, **inputs):
        b = len(inputs["input_ids"])
        calls.append(("verify", b))
        tensor = inputs["input_ids"].reshape(-1, 1)
        return (tensor.float(), {41: tensor[:, None]}, {layer: tensor for layer in DSA[-5:]},
                NS(slots=inputs["state_slots"].long(), prev_lens=inputs["prev_lens"]))

    def commit(counts, **kwargs):
        calls.append(("commit", counts.clone()))

    store = (torch.arange(20 * 64 * kv_width, dtype=torch.int64) % 251).to(kv_dtype).reshape(20, 64, kv_width)
    model.state = NS(verify=verify, commit_speculative_verify=commit, host_arena=host,
                     kv_stores=[store])
    return model, calls


def _prewarm(model):
    return model.prewarm_verify_graphs(primary=model.kv_manager, auxiliary=None, max_seqlen=320,
                                       width=6, max_batch=4, capture_spec=NS(target_layer_ids=(41,)))


@pytest.mark.parametrize("kv_dtype,kv_width", [
    (torch.bfloat16, 2),
    (torch.uint8, FP8_DS_MLA_BYTES_PER_TOKEN),
])
def test_verify_ladder_owner_teardown(monkeypatch, kv_dtype, kv_width):
    from batchgen.models.hy.hy_v4_flash import decode_cuda_graph as graphs
    from batchgen.worker.graph_runtime import CapturedGraphOwner, GraphRuntime

    model, calls = _worker(True, kv_dtype=kv_dtype, kv_width=kv_width)
    class Manager:
        def __init__(self, bucketing, device):
            self.buckets = bucketing.bucket_sizes

        def register_segment(self, name, segment):
            assert name == "verify"
            self.segment = segment

        def warmup_and_capture_all(self):
            for b in self.buckets:
                assert self.segment.get_static_input_specs(b)["input_ids"].shape == (b, 6)

        def has_graph(self, name, bucket):
            return name == "verify" and bucket in self.buckets

    monkeypatch.setattr(graphs, "CUDAGraphManager", Manager)
    assert _prewarm(model)
    assert tuple(model._verify_graphs) == model.widths
    assert [b for action, b in calls if action == "verify"] == list(model.widths)
    runtime = GraphRuntime()
    runtime.record_capture(CapturedGraphOwner.verify("spec_runtime.verify", model))
    events = []
    runtime.cuda_graph_adapter = NS(release_context=lambda: events.append(model.has_captured_verify_graphs))
    runtime.release_decode_instance()
    assert events == [False]
    assert not runtime.decode_graph_captures


@pytest.mark.parametrize("kv_dtype,kv_width", [
    (torch.bfloat16, 2),
    (torch.uint8, FP8_DS_MLA_BYTES_PER_TOKEN),
])
def test_worker_commit_abort_and_padded_bucket(kv_dtype, kv_width):
    model, calls = _worker(False, kv_dtype=kv_dtype, kv_width=kv_width)
    assert not _prewarm(model)
    calls.clear()
    ctx = NS(primary=model.kv_manager, last_topk={})
    captured = []
    ids = torch.arange(18).reshape(3, 6)
    kwargs = dict(input_ids=ids, sequence_ids=(0, 1, 2), prefix_lengths=torch.full((3,), 254),
                  valid_token_widths=torch.tensor([6, 0, 5]), verify_context=ctx, capture_layer_indices=(41,),
                  kv_capture=lambda i, k: captured.append(k), capture_collapse_ihc=False)
    first = model.verify_forward(**kwargs)
    assert calls == [("verify", 4)]
    assert captured[0].shape == (3, 6, 1, kv_width)
    assert captured[0].dtype == kv_dtype
    assert torch.equal(first.logits[..., 0], ids)
    assert tuple(ctx.last_topk) == DSA[-5:]
    assert all(len(row.pages) == 2 for row in model.bound.values())
    first.abort()
    assert len(calls) == 1
    second = model.verify_forward(**kwargs)
    counts = torch.tensor([6, 0, 3])
    with pytest.raises(RuntimeError, match="matching"):
        first.commit(counts)
    second.commit(counts)
    assert torch.equal(calls[-1][1], torch.tensor([6, 0, 3, 0]))
    assert torch.equal(model.seq_lengths, torch.tensor([257, 254, 260, 0]))
    with pytest.raises(RuntimeError, match="matching"):
        second.commit(counts)


def test_flash_spec_target_interface_kv_dtype_gate():
    cfg = config()
    for kv_dtype, kv_width in ((torch.bfloat16, 576), (torch.uint8, FP8_DS_MLA_BYTES_PER_TOKEN)):
        model, _ = _worker(False, kv_dtype=kv_dtype, kv_width=kv_width)
        model.config = cfg
        assert model.get_spec_target_interface() is model
    bad, _ = _worker(False, kv_dtype=torch.float16, kv_width=576)
    bad.config = cfg
    with pytest.raises(ValueError, match="primary KV"):
        bad.get_spec_target_interface()
