"""Device materialization of the trtllm-gen shuffled MXFP4 layout from the
RAW expert store must be byte-identical to the host-side in-place shuffle
(``expert_store_shuffle._shuffle_one_expert`` + ``read_shuffled_views``), and
a TP rank's operands gathered from the EP-shuffled store must be
byte-identical to the TP materialize of the raw store."""

import pytest

torch = pytest.importorskip("torch")

from batchgen.ops.moe.expert_layout_device import (  # noqa: E402
    ByteWindow,
    compose_into_ep,
    copy_window,
    covering_window,
    decode_positions,
    encode_positions,
    gather_raw_layer,
    num_position_planes,
    raw_rank_row_ranges,
    trace_byte_sources,
)

N = 3072
K = 3584
E = 4


def _random_sources(num_experts, n_rows=N, k=K, seed=0):
    g = torch.Generator().manual_seed(seed)

    def rnd(*shape):
        return torch.randint(0, 256, shape, dtype=torch.uint8, generator=g)

    return [
        {
            "w1": (rnd(n_rows, k // 2), rnd(n_rows, k // 32)),
            "w3": (rnd(n_rows, k // 2), rnd(n_rows, k // 32)),
            "w2": (rnd(n_rows // 2, k), rnd(n_rows // 32, k)),
        }
        for _ in range(num_experts)
    ]


def _clone_sources(sources):
    return [{k: tuple(t.clone() for t in v) for k, v in s.items()}
            for s in sources]


# ---------------------------------------------------------------- CPU only --

@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_raw_rank_row_ranges_tile_the_containers(tp_size):
    seen_g1, seen_p, seen_s = [], [], []
    for r in range(tp_size):
        rr = raw_rank_row_ranges(N, r, tp_size)
        n = N // tp_size
        assert rr["g1"] == (r * n, (r + 1) * n)
        assert rr["w2_packed"] == (r * n // 2, (r + 1) * n // 2)
        assert rr["w2_scale"] == (r * n // 32, (r + 1) * n // 32)
        seen_g1.append(rr["g1"])
        seen_p.append(rr["w2_packed"])
        seen_s.append(rr["w2_scale"])
    for seen, total in ((seen_g1, N), (seen_p, N // 2), (seen_s, N // 32)):
        assert seen[0][0] == 0 and seen[-1][1] == total
        assert all(a[1] == b[0] for a, b in zip(seen, seen[1:]))


@pytest.mark.parametrize("rank,size", [(0, 0), (1, 1), (-1, 2), (0, 7)])
def test_raw_rank_row_ranges_rejects_bad_slices(rank, size):
    with pytest.raises(ValueError):
        raw_rank_row_ranges(N, rank, size)


@pytest.mark.parametrize("tp_size", [1, 8])
def test_gather_raw_layer_cpu_row_ranges(tp_size):
    sources = _random_sources(2, seed=1)
    for r in range(tp_size):
        g1p, g1s, w2p, w2s = gather_raw_layer(sources, "cpu", r, tp_size)
        n = N // tp_size
        lo = r * n
        assert tuple(g1p.shape) == (2, 2 * n, K // 2)
        assert tuple(g1s.shape) == (2, 2 * n, K // 32)
        assert tuple(w2p.shape) == (2, n // 2, K)
        assert tuple(w2s.shape) == (2, n // 32, K)
        for i, src in enumerate(sources):
            assert torch.equal(g1p[i, :n], src["w3"][0][lo:lo + n])
            assert torch.equal(g1p[i, n:], src["w1"][0][lo:lo + n])
            assert torch.equal(g1s[i, :n], src["w3"][1][lo:lo + n])
            assert torch.equal(g1s[i, n:], src["w1"][1][lo:lo + n])
            assert torch.equal(
                w2p[i], src["w2"][0][lo // 2:(lo + n) // 2])
            assert torch.equal(
                w2s[i], src["w2"][1][lo // 32:(lo + n) // 32])


def test_gather_raw_layer_rejects_mismatched_shapes():
    sources = _random_sources(1, seed=2)
    w2p, w2s = sources[0]["w2"]
    sources[0]["w2"] = (w2p.t().contiguous(), w2s)
    with pytest.raises(ValueError):
        gather_raw_layer(sources, "cpu", 0, 1)


def test_gather_raw_layer_rejects_non_uint8():
    sources = _random_sources(1, seed=3)
    w1p, w1s = sources[0]["w1"]
    sources[0]["w1"] = (w1p.to(torch.int32), w1s)
    with pytest.raises(ValueError):
        gather_raw_layer(sources, "cpu", 0, 1)


def test_num_position_planes():
    assert num_position_planes(0) == 1
    assert num_position_planes(255) == 1
    assert num_position_planes(256) == 2
    assert num_position_planes(2**24 - 1) == 3
    assert num_position_planes(2**24) == 4


def test_position_encoding_round_trip():
    g = torch.Generator().manual_seed(20)
    pos = torch.randperm(70000, generator=g).view(350, 200)
    planes = encode_positions(pos, num_position_planes(int(pos.max())))
    assert planes.dtype == torch.uint8 and planes.shape[0] == 3
    assert torch.equal(decode_positions(planes), pos)


def test_trace_byte_sources_fake_permutation():
    g = torch.Generator().manual_seed(21)
    rows, cols, m = 40, 30, 500
    perm = torch.randperm(m, generator=g)
    pos_a = torch.arange(rows * cols, dtype=torch.int64).view(rows, cols)
    pos_b = torch.arange(1000, 1000 + m, dtype=torch.int64)

    def fake(a, b):  # batched over dim 0, byte-moving only
        return a.flip(1).transpose(1, 2).contiguous(), b[:, perm]

    src_a, src_b = trace_byte_sources(fake, (pos_a, pos_b))
    assert torch.equal(src_a, pos_a.flip(0).t().reshape(-1))
    assert torch.equal(src_b, pos_b[perm])


def test_compose_into_ep_addresses_ep_layout():
    g = torch.Generator().manual_seed(22)
    total = 600
    raw = torch.randint(0, 256, (total,), dtype=torch.uint8, generator=g)
    ep_src = torch.randperm(total, generator=g)
    tp_src = torch.randperm(total, generator=g)[:150]
    ep_layout = raw[ep_src]
    idx = compose_into_ep(ep_src, tp_src, "fake")
    assert torch.equal(ep_layout[idx], raw[tp_src])


def test_compose_into_ep_rejects_non_permutation():
    ep_src = torch.arange(10)
    ep_src[3] = 4
    with pytest.raises(RuntimeError, match="fake"):
        compose_into_ep(ep_src, torch.arange(4), "fake")


def _check_window_gather(space, parts, idx, expect_win):
    win, local = covering_window(idx, "op")
    assert win == expect_win
    dst = torch.empty(win.nbytes, dtype=torch.uint8)
    copy_window(parts, win, dst)
    assert torch.equal(dst[local], space[idx])


def test_covering_window_contiguous_run_across_containers():
    g = torch.Generator().manual_seed(23)
    space = torch.randint(0, 256, (1000,), dtype=torch.uint8, generator=g)
    parts = (space[:500], space[500:])
    idx = torch.arange(420, 620)[torch.randperm(200, generator=g)]
    _check_window_gather(space, parts, idx, ByteWindow(420, 1, 200, 200))


def test_covering_window_strided_runs():
    g = torch.Generator().manual_seed(24)
    rows, width = 16, 64
    space = torch.randint(0, 256, (rows * width,), dtype=torch.uint8,
                          generator=g)
    grid = torch.arange(rows * width).view(rows, width)
    idx = grid[:, 24:32].reshape(-1)
    idx = idx[torch.randperm(idx.numel(), generator=g)]
    _check_window_gather(space, (space,), idx, ByteWindow(24, rows, width, 8))


def test_covering_window_locality_error():
    with pytest.raises(ValueError, match="g2_packed.*locality"):
        covering_window(torch.tensor([0, 1, 2, 900, 950]), "g2_packed")


# ---------------------------------------------------------------- GPU ------

def _require_gpu_flashinfer():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    try:
        import flashinfer.fused_moe.core  # noqa: F401
        import flashinfer.quantization.fp4_quantization  # noqa: F401
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"flashinfer unavailable: {exc}")


@pytest.mark.parametrize("tp_size", [1, 8])
def test_materialize_matches_host_inplace_shuffle(tp_size):
    _require_gpu_flashinfer()
    from batchgen.ops.moe.expert_layout_device import materialize_trtllm_shuffled
    from batchgen.ops.moe.expert_store_shuffle import (
        _shuffle_one_expert,
        read_shuffled_views,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    sources = _random_sources(E, seed=10 + tp_size)
    reference = _clone_sources(sources)
    ref_cache = {}
    for src in reference:
        _shuffle_one_expert(src, device, tp_size, ref_cache)
    torch.cuda.synchronize(device)

    cache = {}
    for r in range(tp_size):
        raw = gather_raw_layer(sources, device, r, tp_size)
        g1_w, g1_s, g2_w, g2_s = materialize_trtllm_shuffled(*raw, cache)
        torch.cuda.synchronize(device)
        g1_w, g1_s, g2_w, g2_s = (t.cpu() for t in (g1_w, g1_s, g2_w, g2_s))
        n = N // tp_size
        assert tuple(g1_w.shape) == (E, 2 * n, K // 2)
        assert tuple(g1_s.shape) == (E, 2 * n * (K // 32))
        assert tuple(g2_w.shape) == (E, K, n // 2)
        assert tuple(g2_s.shape) == (E, K * (n // 32))
        for i, src in enumerate(reference):
            top, bot, s_a, s_b, g2p, g2sf = read_shuffled_views(
                src, r, tp_size)
            assert torch.equal(g1_w[i], torch.cat((top, bot))), (r, i, "g1w")
            assert torch.equal(g1_s[i], torch.cat((s_a, s_b))), (r, i, "g1s")
            assert torch.equal(g2_w[i], g2p), (r, i, "g2w")
            assert torch.equal(g2_s[i], g2sf), (r, i, "g2s")


def _ep_store(raw_sources, device):
    """The startup state: a clone of the raw experts shuffled in place to
    the EP layout (tp_size 1)."""
    from batchgen.ops.moe.expert_store_shuffle import _shuffle_one_expert

    store = _clone_sources(raw_sources)
    cache = {}
    for src in store:
        _shuffle_one_expert(src, device, 1, cache)
    torch.cuda.synchronize(device)
    return store


def test_tp_from_ep_matches_raw_materialize():
    _require_gpu_flashinfer()
    from batchgen.ops.moe.expert_layout_device import (
        OPERANDS,
        materialize_trtllm_shuffled,
        select_tp_from_ep,
        stage_ep_windows,
        tp_from_ep_gather_maps,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    raw = _random_sources(E, seed=40)
    store = _ep_store(raw, device)
    cache = {}
    tp_size = 8
    for r in range(tp_size):
        expect = materialize_trtllm_shuffled(
            *gather_raw_layer(raw, device, r, tp_size), cache)
        maps = tp_from_ep_gather_maps(N, K, r, tp_size, device, cache)
        got = select_tp_from_ep(stage_ep_windows(store, device, maps), maps)
        torch.cuda.synchronize(device)
        for name, a, b in zip(OPERANDS, got, expect):
            assert a.shape == b.shape, (r, name)
            assert torch.equal(a, b), (r, name)


class _DeviceArena:
    """The builder's arena contract (carve + is_mapped) on plain device
    allocations; production uses the VMM arena."""

    is_mapped = True

    def __init__(self, device):
        self.device = device

    def carve(self, shape, dtype):
        return torch.empty(shape, dtype=dtype, device=self.device)


def _require_trtllm_fused():
    _require_gpu_flashinfer()
    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("trtllm-gen fused MoE needs SM100+")


@pytest.mark.parametrize("tp_rank", [0, 3, 4, 7])
def test_shuffled_builder_tp_operands_match_the_raw_materialize(tp_rank):
    """The production TP build reads its rank's operands out of the EP-shuffled
    store; they must be byte-identical to shuffling that rank's raw slice. A
    plain row slice of the EP layout is not (the w2 slice is a column block of
    the kernel-orientation matrix, and the gated reorder interleaves units)."""
    _require_trtllm_fused()
    from batchgen.ops.moe.expert_layout_device import materialize_trtllm_shuffled
    from batchgen.ops.moe.fused_moe_mxfp4_flashinfer import (
        build_layer_shard_flashinfer_shuffled,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    num_experts, top_k, tp_size = 8, 2, 8
    raw = _random_sources(num_experts, seed=41)
    store = _ep_store(raw, device)
    shard = build_layer_shard_flashinfer_shuffled(
        store, device, num_experts=num_experts, top_k=top_k, expert_start=0,
        arena=_DeviceArena(device), tp_slice=(tp_rank, tp_size))
    expect = materialize_trtllm_shuffled(
        *gather_raw_layer(raw, device, tp_rank, tp_size), {})
    torch.cuda.synchronize(device)
    for got, want, name in zip(shard._weight_blocks, expect,
                               ("g1_w", "g1_s", "g2_w", "g2_s")):
        got = got.view(torch.uint8).reshape(want.shape)
        assert torch.equal(got, want), (tp_rank, name)


def test_tp_partial_sums_reduce_to_the_whole_expert_result():
    """Summing the eight TP ranks' fused outputs over the same routed tokens
    reproduces the whole-expert (EP, one rank holding every expert) output:
    the slice boundaries (n = 384) are multiples of the 32-element MXFP8
    activation block, so only the fp32 accumulation order differs."""
    _require_trtllm_fused()
    from batchgen.ops.moe.fused_moe_mxfp4_flashinfer import (
        build_layer_shard_flashinfer_shuffled,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    num_experts, top_k, tp_size, rows = 8, 2, 8, 64
    g = torch.Generator().manual_seed(43)
    raw = _random_sources(num_experts, seed=42)
    for src in raw:  # E8M0 scales near 2^-4 keep the products finite
        for key in ("w1", "w3", "w2"):
            src[key][1].copy_(torch.randint(119, 124, src[key][1].shape,
                                            dtype=torch.uint8, generator=g))
    store = _ep_store(raw, device)
    latent = (torch.randn(rows, K, generator=g) * 0.5).to(
        device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(num_experts, generator=g)[:top_k]
                       for _ in range(rows)]).to(device=device, dtype=torch.int32)
    weights = torch.softmax(torch.randn(rows, top_k, generator=g), -1).to(device)

    def run(tp_slice):
        shard = build_layer_shard_flashinfer_shuffled(
            store, device, num_experts=num_experts, top_k=top_k,
            expert_start=0, arena=_DeviceArena(device), tp_slice=tp_slice)
        return shard.run_fused(latent, ids, weights).float()

    whole = run(None)
    summed = sum(run((r, tp_size)) for r in range(tp_size))
    torch.cuda.synchronize(device)
    assert torch.isfinite(whole).all()
    rel = (summed - whole).norm() / whole.norm()
    assert rel < 1e-2, float(rel)
