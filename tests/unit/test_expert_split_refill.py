"""CPU checks of the TP resident refill via whole-expert H2D + all-to-all.

The windows are the analytic form of the traced native windows (as in
``test_native_fp4_resident_arena``): gate/up operands one contiguous run per
rank, the down weight ``K`` rows of ``n/2`` bytes at stride ``N/2``, its
scales ``K/128`` tile rows at stride ``tp * row``. The all-to-all runs over a
real multi-process gloo group, and every result is compared byte for byte
with the direct window copy (``ShuffledLayerCopy``) and with an independent
slice of the host part.
"""

import contextlib
import ctypes
import multiprocessing as mp
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from batchgen.ops.moe.expert_layout_device import (
    ByteWindow,
    ExpertSplitA2ACopy,
    ExpertSplitScratch,
    rank_interleaved_operands,
)
from tests.unit.test_native_fp4_resident_arena import (
    build_resident_arena_modules,
    manager,
    sources,
)


@pytest.fixture(name="modules")
def _modules_fixture(monkeypatch):
    return build_resident_arena_modules(monkeypatch)

N, K = 512, 256


def analytic_windows(N, K, tp_rank, tp_size, device):
    n = N // tp_size
    g1, g1s = 2 * n * (K // 2), 2 * n * (K // 32)
    tiles = max(K // 128, 1)
    s_row = (K // tiles) * (n // 32)
    return {
        "g1_packed": ByteWindow(tp_rank * g1, 1, g1, g1),
        "g1_scale": ByteWindow(tp_rank * g1s, 1, g1s, g1s),
        "g2_packed": ByteWindow(tp_rank * (n // 2), K, N // 2, n // 2),
        "g2_scale": ByteWindow(tp_rank * s_row, tiles, s_row * tp_size, s_row),
    }


def store_sources(count, seed):
    """Host containers in the store's native shapes, random bytes."""
    gen = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randint(0, 256, shape, generator=gen, dtype=torch.uint8)

    return [{
        "w1": (rand(N, K // 2), rand(N, K // 32)),
        "w3": (rand(N, K // 2), rand(N, K // 32)),
        "w2": (rand(N // 2, K), rand(N // 32, K)),
    } for _ in range(count)]


# ------------------------------------------------------ geometric identity --


def _part_bytes():
    return {"g2_packed": K * N // 2, "g2_scale": K * N // 32}


@pytest.mark.parametrize("tp", [2, 4, 8])
def test_native_down_operands_are_rank_interleaved(tp):
    wins = [analytic_windows(N * tp // 4, K, r, tp, "cpu") for r in range(tp)]
    parts = {"g2_packed": K * (N * tp // 4) // 2, "g2_scale": K * (N * tp // 4) // 32}
    assert rank_interleaved_operands(wins, parts) == ("g2_packed", "g2_scale")


@pytest.mark.parametrize("breakage", ["base", "stride", "partial", "contiguous", "rows"])
def test_identity_must_hold_for_every_rank(breakage):
    tp = 4
    wins = [analytic_windows(N, K, r, tp, "cpu") for r in range(tp)]
    w = wins[3]["g2_packed"]
    if breakage == "base":
        wins[3]["g2_packed"] = ByteWindow(w.base + 1, w.rows, w.stride, w.row_len)
    elif breakage == "stride":
        wins[3]["g2_packed"] = ByteWindow(w.base, w.rows, w.stride + w.row_len, w.row_len)
    elif breakage == "partial":
        wins = [dict(win, g2_packed=ByteWindow(win["g2_packed"].base, K // 2,
                                               win["g2_packed"].stride,
                                               win["g2_packed"].row_len))
                for win in wins]
    elif breakage == "contiguous":
        wins = [dict(win, g2_packed=ByteWindow(r * K * N // 8, 1, K * N // 8, K * N // 8))
                for r, win in enumerate(wins)]
    else:
        wins[3]["g2_packed"] = ByteWindow(w.base, w.rows // 2, w.stride, w.row_len * 2)
    assert rank_interleaved_operands(wins, _part_bytes()) == ("g2_scale",)


def test_scratch_reuses_and_releases():
    scratch = ExpertSplitScratch()
    a = scratch.get(("staging", "x"), 64, torch.device("cpu"))
    b = scratch.get(("staging", "x"), 32, torch.device("cpu"))
    assert a.data_ptr() == b.data_ptr() and b.numel() == 32
    c = scratch.get(("staging", "x"), 128, torch.device("cpu"))
    assert c.numel() == 128 and scratch.nbytes == 128
    scratch.release()
    assert scratch.nbytes == 0


# ------------------------------------------------- transport selection -----


def test_no_group_or_no_process_group_keeps_direct_windows(monkeypatch):
    from batchgen.ops.moe import fused_moe_mxfp4_flashinfer as flash
    from batchgen.ops.moe.expert_layout_device import ShuffledLayerCopy

    monkeypatch.setattr(flash, "_rank_windows", analytic_windows)
    srcs = store_sources(8, seed=1)
    blocks = [torch.empty(s, dtype=d)
              for s, d in flash.flashinfer_shuffled_weight_layout(srcs, (1, 4))]
    assert not dist.is_initialized()
    for group in (None, object()):
        plan = flash._shuffled_copy_plan(srcs, "cpu", blocks, (1, 4), group)
        assert type(plan) is ShuffledLayerCopy


# --------------------------------------------- all-to-all over real ranks --


def _worker(rank, world, init_file):
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if os.uname().sysname == "Darwin" else "lo")
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank,
                            world_size=world)
    try:
        from batchgen.ops.moe import fused_moe_mxfp4_flashinfer as flash
        from batchgen.ops.moe.expert_layout_device import (
            OPERANDS,
            ExpertSplitA2ACopy,
            ShuffledLayerCopy,
            _ep_operand_parts,
        )

        flash._rank_windows = analytic_windows
        group = dist.group.WORLD
        scratch = ExpertSplitScratch()
        staging_ptr = None
        for layer in range(2):
            srcs = store_sources(8, seed=10 + layer)
            layout = flash.flashinfer_shuffled_weight_layout(srcs, (rank, world))
            blocks = [torch.zeros(s, dtype=d) for s, d in layout]
            ref = [torch.zeros(s, dtype=d) for s, d in layout]
            plan = flash._shuffled_copy_plan(srcs, "cpu", blocks, (rank, world), group)
            assert type(plan) is ExpertSplitA2ACopy, type(plan)
            assert tuple(plan.split) == ("g2_packed", "g2_scale")
            # Only this rank's whole experts cross the host link for the
            # split operands; gate/up stay direct for every expert.
            assert len(plan.staged) == 2 * len(srcs) // world
            plan.enqueue(blocks, scratch)
            ShuffledLayerCopy(srcs, analytic_windows(N, K, rank, world, "cpu"), ref).enqueue(ref)
            for name, got, want in zip(OPERANDS, blocks, ref, strict=True):
                assert torch.equal(got, want), (rank, layer, name)
            n = N // world
            for e, src in enumerate(srcs):
                part = _ep_operand_parts(src)["g2_packed"][0]
                expect = part.view(K, world, n // 2)[:, rank, :]
                assert torch.equal(blocks[2][e], expect), (rank, e)
            ptr = scratch.get(("staging", "g2_packed"), 1, torch.device("cpu")).data_ptr()
            assert staging_ptr in (None, ptr), "staging moved between layers"
            staging_ptr = ptr
        scratch.release()

        # A rank whose traced window breaks the identity sends every rank
        # back to direct windows (same decision before any collective).
        # Shifting rank world-1's base to 0 keeps the window in-bounds for
        # ShuffledLayerCopy while violating base == r * row_len.
        def broken(N_, K_, r, tp, device):
            wins = analytic_windows(N_, K_, r, tp, device)
            if r == world - 1:
                for name in ("g2_packed", "g2_scale"):
                    w = wins[name]
                    wins[name] = ByteWindow(0, w.rows, w.stride, w.row_len)
            return wins

        flash._rank_windows = broken
        srcs = store_sources(8, seed=3)
        blocks = [torch.zeros(s, dtype=d)
                  for s, d in flash.flashinfer_shuffled_weight_layout(srcs, (rank, world))]
        assert type(flash._shuffled_copy_plan(
            srcs, "cpu", blocks, (rank, world), group)) is ShuffledLayerCopy
        # Experts that do not divide over the group stay direct too.
        flash._rank_windows = analytic_windows
        srcs = store_sources(world + 1, seed=4)
        blocks = [torch.zeros(s, dtype=d)
                  for s, d in flash.flashinfer_shuffled_weight_layout(srcs, (rank, world))]
        assert type(flash._shuffled_copy_plan(
            srcs, "cpu", blocks, (rank, world), group)) is ShuffledLayerCopy
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(),
                    reason="needs torch.distributed with gloo")
@pytest.mark.parametrize("world", [2, 4, 8])
def test_all_to_all_refill_matches_direct_windows(tmp_path, world):
    ctx = mp.get_context("spawn")
    init_file = tmp_path / "init"
    procs = [ctx.Process(target=_worker, args=(r, world, str(init_file))) for r in range(world)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=240)
    for p in procs:
        if p.is_alive():
            p.kill()
    assert [p.exitcode for p in procs] == [0] * world


# ----------------------------------------------- resident layer loop -------


def _recorders(flash, monkeypatch, events):
    build = flash.build_layer_shard_flashinfer_shuffled
    refill = flash.refill_layer_shard_flashinfer_shuffled

    def record_build(*args, **kwargs):
        events.append(("build", kwargs["tp_group"], kwargs["scratch"]))
        return build(*args, **kwargs)

    def record_refill(shard, *args, **kwargs):
        events.append(("refill", kwargs["tp_group"], kwargs["scratch"]))
        return refill(shard, *args, **kwargs)

    monkeypatch.setattr(flash, "build_layer_shard_flashinfer_shuffled", record_build)
    monkeypatch.setattr(flash, "refill_layer_shard_flashinfer_shuffled", record_refill)


@pytest.mark.parametrize("layout", ["ep", "tp"])
def test_layer_loop_threads_group_and_one_scratch(modules, monkeypatch, layout):
    _, flash = modules
    group = object()
    obj = manager(modules, sources(count=8, n=256), layout=layout, world=8, rank=3)
    obj._resident_moe_tp_group = lambda moe_layout: group if moe_layout == "tp" else None
    events = []
    _recorders(flash, monkeypatch, events)
    obj._init_resident_ep_decode()
    obj._release_resident_ep_decode()
    obj._init_resident_ep_decode()
    kinds = [kind for kind, _, _ in events]
    assert kinds == ["build", "build", "refill", "refill"]
    want = group if layout == "tp" else None
    assert all(g is want for _, g, _ in events)
    first, second = {id(s) for _, _, s in events[:2]}, {id(s) for _, _, s in events[2:]}
    # One scratch per loop, shared by every layer, released at loop end.
    assert len(first) == len(second) == 1
    assert all(s.nbytes == 0 for _, _, s in events)
    # A group that does not qualify for the all-to-all never re-plans.
    plans = [id(s._copy_plan) for s in obj._resident_ep_shards.values()]
    obj._release_resident_ep_decode()
    obj._init_resident_ep_decode()
    assert [id(s._copy_plan) for s in obj._resident_ep_shards.values()] == plans


class _Stream:
    def __init__(self, events, name):
        self.events, self.name = events, name

    def wait_stream(self, other):
        self.events.append((self.name, "wait", other.name))

    def synchronize(self):
        self.events.append((self.name, "sync"))


def test_layer_loop_runs_on_one_copy_stream_with_one_sync(modules, monkeypatch):
    from batchgen.ops.moe.expert_layout_device import ShuffledLayerCopy

    _, flash = modules
    events, active = [], []
    current = _Stream(events, "current")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: current)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: _Stream(events, "copy"))

    @contextlib.contextmanager
    def stream(s):
        active.append(s.name)
        try:
            yield
        finally:
            active.pop()

    monkeypatch.setattr(torch.cuda, "stream", stream)
    enqueue = ShuffledLayerCopy.enqueue

    def record_enqueue(self, blocks, scratch=None):
        events.append(("enqueue", tuple(active)))
        return enqueue(self, blocks, scratch)

    prepare = flash._prepare_flashinfer_shard

    def record_prepare(*args, **kwargs):
        events.append(("prepare", tuple(active)))
        return prepare(*args, **kwargs)

    monkeypatch.setattr(ShuffledLayerCopy, "enqueue", record_enqueue)
    monkeypatch.setattr(flash, "_prepare_flashinfer_shard", record_prepare)
    obj = manager(modules, sources(count=8, n=256), layout="tp", world=8, rank=3)
    obj.engine_config.Basic_Config.device_torch = "cuda:0"
    obj._init_resident_ep_decode()
    assert events == [
        ("copy", "wait", "current"),
        ("enqueue", ("copy",)),
        ("prepare", ()),
        ("enqueue", ("copy",)),
        ("prepare", ()),
        ("copy", "sync"),
    ]


def test_manager_group_spans_the_tp_slices(modules, monkeypatch):
    obj = manager(modules, sources(count=8, n=256), layout="tp", world=8, rank=3)
    attn = object()
    obj._attn_tp_group, obj._attn_tp_size = attn, 8
    assert obj._resident_moe_tp_group("tp") is None  # no process group
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    assert obj._resident_moe_tp_group("ep") is None
    assert obj._resident_moe_tp_group("tp") is attn
    obj._attn_tp_size = 4
    world = SimpleNamespace()
    monkeypatch.setattr(dist, "group", SimpleNamespace(WORLD=world))
    assert obj._resident_moe_tp_group("tp") is world
    obj.world_size = 1
    assert obj._resident_moe_tp_group("tp") is None


def test_layer_loop_releases_scratch_on_error(modules, monkeypatch):
    _, flash = modules
    seen = []
    build = flash.build_layer_shard_flashinfer_shuffled

    def fail_second(*args, **kwargs):
        scratch = kwargs["scratch"]
        seen.append(scratch)
        scratch.get(("staging", "g2_packed"), 128, torch.device("cpu"))
        if len(seen) == 2:
            raise RuntimeError("injected layer failure")
        return build(*args, **kwargs)

    monkeypatch.setattr(flash, "build_layer_shard_flashinfer_shuffled", fail_second)
    obj = manager(modules, sources(count=8, n=256), layout="tp", world=8, rank=3)
    with pytest.raises(RuntimeError, match="injected layer failure"):
        obj._init_resident_ep_decode()
    assert len(seen) == 2 and seen[0] is seen[1]
    assert seen[0].nbytes == 0


def test_cuda_descriptor_patching_and_single_batch_enqueue(monkeypatch):
    from batchgen.ops.moe import fused_moe_mxfp4_flashinfer as flash
    from batchgen.ops.moe.expert_layout_device import (
        ShuffledLayerCopy,
        _ep_operand_parts,
    )

    def operand():
        return SimpleNamespace(op=SimpleNamespace(ptr=SimpleNamespace()))

    batch_calls = []

    def batch(count, ops, flags, stream):
        batch_calls.append((count, flags, stream))
        for op in ops:
            assert op.srcAccessOrder == 1 and op.extent.depth == 1
            for row in range(op.extent.height):
                src, dst = op.src.op.ptr, op.dst.op.ptr
                ctypes.memmove(dst.ptr + row * dst.rowLength, src.ptr + row * src.rowLength,
                               op.extent.width)
        return (0,)

    rt = SimpleNamespace(
        cudaMemcpy3DBatchOp=lambda: SimpleNamespace(src=operand(), dst=operand(),
                                                    extent=SimpleNamespace()),
        cudaMemcpy3DOperandType=SimpleNamespace(cudaMemcpyOperandTypePointer=1),
        cudaMemcpySrcAccessOrder=SimpleNamespace(cudaMemcpySrcAccessOrderStream=1),
        cudaMemcpy3DBatchAsync=Mock(side_effect=batch),
        cudaError_t=SimpleNamespace(cudaSuccess=0),
    )
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(runtime=rt))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(
        cuda_stream=99, wait_event=lambda e: None, wait_stream=lambda s: None,
    ))

    class _FakeCudaEvent:
        def record(self, stream=None):
            pass

    class _FakeCudaStream:
        def __init__(self, device=None):
            self.cuda_stream = 100

        def wait_event(self, event):
            pass

        def wait_stream(self, other):
            pass

        def synchronize(self):
            pass

    @contextlib.contextmanager
    def _fake_stream_ctx(s):
        yield

    monkeypatch.setattr(torch.cuda, "Stream", _FakeCudaStream)
    monkeypatch.setattr(torch.cuda, "Event", _FakeCudaEvent)
    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, s: None)

    gathers = []

    def fake_all_gather(out, inp, group=None):
        gathers.append((out.numel(), inp.clone(), group))
        out.zero_()
        out.view(tp_size, -1)[tp_rank].copy_(inp)

    monkeypatch.setattr(
        dist, "all_to_all_single",
        Mock(side_effect=AssertionError("all_to_all_single must not be called")),
    )
    monkeypatch.setattr(dist, "all_gather_into_tensor", fake_all_gather)

    tp_rank, tp_size = 2, 4
    srcs = store_sources(8, seed=7)
    wins = analytic_windows(N, K, tp_rank, tp_size, "cpu")
    blocks = [torch.zeros(s, dtype=d)
              for s, d in flash.flashinfer_shuffled_weight_layout(srcs, (tp_rank, tp_size))]
    group = object()
    plan = ExpertSplitA2ACopy(
        srcs, wins, blocks, tp_rank=tp_rank, tp_size=tp_size, tp_group=group,
        split=("g2_packed", "g2_scale"),
    )
    # Build CUDA descriptors over the CPU buffer addresses, then drive the
    # CUDA enqueue branch with a scratch buffer whose backing tensor is on CPU.
    plan.direct = [ShuffledLayerCopy._descriptor(s, d) for s, d in plan.direct]
    plan.staged = [(name, j, ShuffledLayerCopy._descriptor(s, s)) for name, j, s in plan.staged]
    plan.device = torch.device("cuda:0")
    scratch = ExpertSplitScratch()
    orig_get = scratch.get
    scratch.get = lambda key, nbytes, device: orig_get(key, nbytes, torch.device("cpu"))

    plan.enqueue(blocks, scratch)
    # All 8 experts' g1_packed/g1_scale direct copies (8 * 4 = 32) plus this
    # rank's 2 local experts' whole g2_packed/g2_scale staged copies (2 * 2 = 4)
    # go in one batch call on stream 99.
    assert batch_calls == [(len(plan.direct) + len(plan.staged), 0, 99)]
    # Chunked all-gather of the staged wire slab on tp_group.
    assert len(gathers) >= 1
    assert all(g is group for _, _, g in gathers)
    n = N // tp_size
    for j in range(2):
        part = _ep_operand_parts(srcs[tp_rank * 2 + j])["g2_packed"][0].view(K, tp_size, n // 2)
        assert torch.equal(blocks[2][tp_rank * 2 + j], part[:, tp_rank, :])
    scratch.release()
