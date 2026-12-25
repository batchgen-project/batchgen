"""Compare entire backing stores against independent one-input decode."""
import ast
import inspect
from types import SimpleNamespace as NS

import pytest
import torch

from batchgen.models.hy.hy_v4_flash import serving_dfly as dfly

DSA = (0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41)
Index = dfly.CompressedIndexerVerifyTransaction
History = dfly.EngramVerifyTransaction


def pool(x):
    # Order-sensitive and uses every member.
    a, b, c, d = x.float().unbind(1)
    return ((a + 2*b + 3*c + 4*d) / 10).bfloat16()


def transform(x, positions):
    y = x.float() + positions[:, None, None] / 256
    scale = y.abs().amax(-1, keepdim=True).clamp_min(0.01) / 448
    return (y / scale).clamp(-448, 448).to(torch.float8_e4m3fn), scale


def view_for(tail, raw, lengths, slots):
    return Index.prepare_verify_view(tail, raw, lengths, slot_indices=slots,
                                     pool_fn=[pool]*12, transform_fn=[transform]*12)


def host(n):
    size = 24 + 12 * (16*132 + 4*131*4)
    data = torch.full((n, size), 71, dtype=torch.uint8)
    cut = 24 + 12*16*132
    return NS(data=data, layers=DSA, page_tokens=64, lengths=data[:, :8].view(torch.long)[:, 0],
              raw_ids=data[:, 8:24].view(torch.long), groups=data[:, 24:cut].view(n, 12, 16, 132),
              tails=data[:, cut:].view(torch.float32).view(n, 12, 1, 4, 131))


def test_history():
    rng = torch.Generator().manual_seed(82)
    history = torch.randint(100, (18, 2), generator=rng)
    expected = history.clone()
    slots = torch.randperm(16, generator=rng).int()
    slots[2:4] = -1
    for _ in range(20):
        ids = torch.randint(100, (16, 6), generator=rng, dtype=torch.int32)
        counts = torch.randint(7, (16,), generator=rng)
        counts[:2] = torch.tensor([0, 6])
        pairs = torch.zeros(16, 6, 2, dtype=torch.long)
        for b, s in enumerate(slots):
            if s < 0:
                continue
            older, newer = expected[s].clone()
            for k, token in enumerate(ids[b]):
                pairs[b, k] = torch.stack((older, newer))
                older, newer = newer, token
        for reverse in (False, True):
            actual = History.build_block_predecessors(history, ids, slot_indices=slots, newest_first=reverse)
            assert actual.dtype == torch.long
            assert torch.equal(actual, pairs.flip(-1) if reverse else pairs)
            assert torch.equal(history, expected)
        for b, s in enumerate(slots):
            if s >= 0:
                for token in ids[b, :counts[b]]:
                    expected[s, 0] = expected[s, 1]
                    expected[s, 1] = token
        History.commit_accepted(history, ids, counts, slot_indices=slots)
        assert torch.equal(history, expected)
    assert torch.equal(History.build_block_predecessors(history[:16], ids)[:, 0], history[:16])


def oracle_group(ring, p):
    keys, scales = transform(pool(ring[:, :, :128].bfloat16())[:, None],
                             torch.full((12,), p-3))
    return keys[:, 0].view(torch.uint8), scales[:, 0].contiguous().view(torch.uint8)


def write_lane(ring, p, raw):
    ring[:, p % 4, :128] = raw.float()
    ring[:, p % 4, 128:] = p


def oracle_step(b, slot, start, count, ids, raw, view, tail, history, data, arena, table, host_table):
    ring = tail[:, slot].clone()
    completed = 0
    for k in range(6):
        p = start + k
        assert view.first_groups[b] == start // 4
        assert view.historical_counts[b, k] == p // 4
        write_lane(ring, p, raw[:, b, k])
        if p % 4 == 3:
            keys, scales = oracle_group(ring, p)
            assert torch.equal(view.keys.view(torch.uint8)[:, b, completed], keys)
            assert torch.equal(view.scales.view(torch.uint8)[:, b, 4*completed:4*completed+4], scales)
            completed += 1
        assert view.group_counts[b, k] == start // 4 + completed
        if k >= count:
            continue
        tail[:, slot] = ring
        history[slot, 0] = history[slot, 1]
        history[slot, 1] = ids[b, k]
        hp = host_table[slot, p // 64]
        arena.lengths[hp] = p + 1
        arena.raw_ids[hp] = history[slot]
        if p % 4 == 3:
            page = table[slot, p // 256]
            g = p // 4 % 64
            data[:, page, g*128:(g+1)*128] = keys
            data[:, page, 8192+g*4:8196+g*4] = scales
            arena.groups[hp, :, g % 16, :128] = keys
            arena.groups[hp, :, g % 16, 128:] = scales
        else:
            arena.tails[hp, :, 0] = ring
    return completed


@pytest.mark.parametrize("trajectory", [True, False])
def test_bitwise_publication(trajectory):
    rng = torch.Generator().manual_seed(310)
    starts = list(range(58, 66)) + list(range(250, 258)) if trajectory else [
        p for p in range(58, 65) for _ in range(7)]
    batch = len(starts)
    slots = torch.randperm(batch, generator=rng)
    if trajectory:
        slots[-2:] = -1
    table = torch.randperm(batch*2, generator=rng).view(batch, 2).int()
    host_table = torch.randperm(batch*6, generator=rng).view(batch, 6).int()
    history = torch.randint(200, (batch, 2), generator=rng)
    tail = torch.randn(12, batch, 4, 131, generator=rng).bfloat16().float()
    for b, slot in enumerate(slots):
        if slot >= 0:
            for p in range(starts[b]-4, starts[b]):
                tail[:, slot, p % 4, 128:] = p
    data = torch.full((12, batch*2, 64*132), 99, dtype=torch.uint8)
    pools = {layer: NS(data=x) for layer, x in zip(DSA, data)}
    arena, ref_host = host(batch*6), host(batch*6)
    ref_tail, ref_history, ref_data = tail.clone(), history.clone(), data.clone()
    seen = set()
    for _ in range(20 if trajectory else 1):
        lengths = torch.tensor(starts)
        counts = (torch.randint(7, (batch,), generator=rng) if trajectory else torch.arange(batch) % 7)
        ids = torch.randint(10000, (batch, 6), generator=rng)
        raw = torch.randn(12, batch, 6, 128, generator=rng).bfloat16()
        view = view_for(tail, raw, lengths, slots)
        assert torch.equal(tail, ref_tail) and torch.equal(data, ref_data)
        for b, slot in enumerate(slots):
            if slot >= 0:
                count = int(counts[b])
                seen.add(((starts[b] % 4) + count) // 4)
                oracle_step(b, slot, starts[b], count, ids, raw, view, ref_tail, ref_history,
                            ref_data, ref_host, table, host_table)
                starts[b] += count
        raw.zero_()  # The verify workspace can be reused before acceptance.
        Index.commit_accepted(view, counts, pools, table, tail_state=tail)
        dfly.HostPagesVerifyCommitter.plan_and_commit_accepted(
            arena, slots, lengths, counts, host_page_table=host_table, history_buf=history,
            verify_token_ids=ids, view=view)
        History.commit_accepted(history, ids, counts, slot_indices=slots)
        assert torch.equal(tail.view(torch.uint8), ref_tail.view(torch.uint8))
        assert torch.equal(data, ref_data)
        assert torch.equal(history, ref_history)
        assert torch.equal(arena.data, ref_host.data)
    assert seen == {0, 1, 2}


def test_single_layer_split_slots_and_unallocated_rejected_page():
    tail = NS(device=torch.zeros(1, 4, 4, 131))
    cache = NS(data=torch.zeros(1, 8448, dtype=torch.uint8), tail=tail)
    raw = torch.ones(1, 6, 128, dtype=torch.bfloat16)
    view = Index.prepare_verify_view(tail, raw, torch.tensor([254]), slot_indices=torch.tensor([3]),
                                     pool_fn=pool, transform_fn=transform)
    Index.commit_accepted(view, torch.tensor([5]), cache, torch.tensor([[0]]), page_rows=torch.tensor([0]))
    assert torch.equal(cache.data[0, 63*128:8192], view.keys[0, 0, 0].view(torch.uint8))
    assert torch.equal(cache.data[0, -4:], view.scales[0, 0, :1].view(torch.uint8))
    assert tail.device[0, 3, :, 128].tolist() == [256, 257, 258, 255]
    assert not tail.device[:, :3].any()


def test_page_math():
    lengths = torch.tensor([0, 1, 3, 4, 249, 250, 253, 254, 255, 256, 257, 259, 260, 512])
    for width in range(7):
        expected = []
        for n in lengths.tolist():
            pages = {p // 256 for p in range(3, n + width, 4)}
            expected.append(len(pages))
            assert Index.required_group_pages(n, width) == len(pages)
        assert torch.equal(Index.required_group_pages(lengths, width), torch.tensor(expected))
    assert torch.equal(Index.delta_group_pages(lengths),
                       Index.required_group_pages(lengths) - Index.required_group_pages(lengths, 0))


def config():
    return NS(num_hidden_layers=42, rms_norm_eps=1e-5, index_head_dim=128,
              layer_types=["deepseek_sparse_attention" if i in DSA else "sliding_attention"
                           for i in range(42)],
              rope_parameters={"deepseek_sparse_attention": {"rope_theta": 1e7}},
              compressed_indexer={"compress_ratio": 4, "head_dim": 128},
              dfly_config=dict(dfly_block_size=6, dfly_num_hidden_layers=5,
                               dfly_target_kv_layers=list(DSA[-5:]),
                               dfly_target_index_layer=list(DSA[-5:])))


def test_spec():
    spec = dfly.HyV4FlashDflySpec.from_config(config())
    assert spec.target_kv_layers == spec.target_index_layers == DSA[-5:]
    assert spec.dsa_layer_indices == DSA and spec.n_dsa_layers == 12
    assert spec.anchor_layer == 41
    assert spec.verify_width == spec.dfly_block_size == 6
    assert spec.max_draft_k == spec.dfly_num_hidden_layers == 5
    assert spec.group_page_size == spec.host_page_size == 64
    assert spec.compress_ratio == 4 and spec.index_head_dim == 128
    assert spec.rms_norm_eps == 1e-5 and spec.dsa_rope_theta == 1e7
    assert spec.draft_quantized_suffixes == (
        "self_attn.linear_gate.weight", "self_attn.q_b_proj.weight", "self_attn.o_proj.weight",
        "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")


@pytest.mark.parametrize("name,value", [
    ("num_hidden_layers", 43), ("rms_norm_eps", 1e-6), ("index_head_dim", 64),
    ("layer_types", ["sliding_attention"]*42), ("rope_theta", 10000),
    ("compress_ratio", 8), ("head_dim", 64), ("dfly_block_size", 5),
    ("dfly_num_hidden_layers", 6), ("dfly_target_kv_layers", DSA[:5]),
    ("dfly_target_index_layer", DSA[:5]), ("dfly_anchor_layer", 37),
])
def test_invalid_config(name, value):
    cfg = config()
    if name == "rope_theta":
        cfg.rope_parameters["deepseek_sparse_attention"][name] = value
    elif name.startswith("dfly"):
        cfg.dfly_config[name] = value
    elif name in cfg.compressed_indexer:
        cfg.compressed_indexer[name] = value
    else:
        setattr(cfg, name, value)
    with pytest.raises(ValueError, match=name):
        dfly.HyV4FlashDflySpec.from_config(cfg)


def test_validation_before_writes():
    history = torch.ones(2, 2, dtype=torch.long)
    ids = torch.zeros(2, 6, dtype=torch.long)
    with pytest.raises(ValueError):
        History.build_block_predecessors(history.float(), ids)
    for counts in ([-1, 2], [1, 7]):
        with pytest.raises(RuntimeError):
            History.commit_accepted(history, ids, torch.tensor(counts))
        assert history.eq(1).all()
    tail = torch.zeros(1, 2, 4, 131)
    raw = torch.ones(2, 6, 128)
    with pytest.raises(ValueError, match="raw_keys"):
        Index.prepare_verify_view(tail, raw, torch.zeros(2).long(), pool_fn=pool, transform_fn=transform)
    with pytest.raises(ValueError, match="pooled"):
        Index.prepare_verify_view(tail, raw.bfloat16(), torch.zeros(2).long(),
                                  pool_fn=lambda x: x.float(), transform_fn=transform)


def test_imports_and_sync():
    tree = ast.parse(inspect.getsource(dfly))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names]
            if isinstance(node, ast.ImportFrom):
                names.append(node.module or "")
            assert all("hy_v4" not in name.split(".") for name in names)
        if isinstance(node, ast.Call):
            name = getattr(node.func, "attr", getattr(node.func, "id", None))
            assert name not in {"item", "cpu", "tolist", "numpy", "synchronize", "nonzero"}


def test_single_row_host_commit():
    # A single strided page endpoint can report contiguous with stride two.
    slots = torch.tensor([0])
    arena = host(2)
    lengths = torch.tensor([63])
    view = view_for(torch.zeros(12, 1, 4, 131), torch.ones(12, 1, 6, 128).bfloat16(), lengths, slots)
    dfly.HostPagesVerifyCommitter.plan_and_commit_accepted(
        arena, slots, lengths, torch.tensor([6]), host_page_table=torch.tensor([[1, 0]]),
        history_buf=torch.tensor([[61, 62]]), verify_token_ids=torch.arange(63, 69)[None], view=view)
    assert arena.lengths.tolist() == [69, 64]
    assert arena.raw_ids.tolist() == [[67, 68], [62, 63]]
