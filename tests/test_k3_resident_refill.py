"""CPU checks for the native resident copy plan and the phase boundary."""

import ctypes
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.ops.moe.expert_layout_device import ShuffledLayerCopy
from tests.unit.test_native_fp4_resident_arena import (
    build_resident_arena_modules,
    manager,
    sources,
)


@pytest.fixture(name="modules")
def _modules_fixture(monkeypatch):
    return build_resident_arena_modules(monkeypatch)


@pytest.mark.parametrize("layout,rank", [("ep", 0), ("tp", 6)])
def test_build_and_refill_queue_once_per_layer(modules, monkeypatch, layout, rank):
    srcs = sources(count=8, n=1280)
    for src in srcs:
        for pair in src.values():
            for tensor in pair:
                tensor.random_(256)
    obj = manager(modules, srcs, layout=layout, world=8, rank=rank)
    events = []
    stream = SimpleNamespace(synchronize=lambda: events.append("sync"))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    enqueue = ShuffledLayerCopy.enqueue

    def record(plan, blocks, scratch=None):
        events.append(id(plan))
        enqueue(plan, blocks, scratch)

    monkeypatch.setattr(ShuffledLayerCopy, "enqueue", record)
    obj._init_resident_ep_decode()
    shards = list(obj._resident_ep_shards.values())
    cycle = [id(s._copy_plan) for s in shards] + ["sync"]
    assert events == cycle
    snapshots = [[(b.data_ptr(), b.clone()) for b in s._weight_blocks] for s in shards]
    obj._release_resident_ep_decode()
    obj.core_engine.get_tensor = Mock(side_effect=AssertionError("rebuilt host descriptors"))
    obj._init_resident_ep_decode()
    assert events == cycle * 2
    for shard, expected in zip(shards, snapshots, strict=True):
        for block, (ptr, value) in zip(shard._weight_blocks, expected, strict=True):
            assert block.data_ptr() == ptr
            assert torch.equal(block, value)


def test_tp8_tile_ownership(modules):
    resident, _ = modules
    for n in (1280, 3072):
        srcs = sources(count=1, n=n)
        counts = [0] * 8
        for layer in range(1, 93):
            offset = 0
            for rank in range(8):
                index, count = resident._resident_tp_slice(srcs, layer, rank, 8)
                width = n // count
                assert width % 128 == 0
                assert index * width == offset
                offset += width
                counts[rank] += width
            assert offset == n
        assert counts == [92 * n // 8] * 8


def test_cuda_batch_descriptors_copy_split_and_pitched_bytes(modules, monkeypatch):
    _, flash = modules

    def operand():
        return SimpleNamespace(op=SimpleNamespace(ptr=SimpleNamespace()))

    def batch(count, ops, flags, stream):
        assert (count, flags, stream) == (12, 0, 77)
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
    stream = SimpleNamespace(cuda_stream=77)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    srcs = sources()
    # Build aliases on CPU, then run the CUDA descriptor encoder against
    # those same addresses. Use non-unit pitch for the down operand.
    blocks = [torch.empty(shape, dtype=dtype)
              for shape, dtype in flash.flashinfer_shuffled_weight_layout(srcs)]
    windows = flash._rank_windows(64, 128, 0, 1, "cpu")
    blocks[2] = torch.empty(2, 128, 16, dtype=torch.uint8)
    for src in srcs:
        src["w2"][0].random_(256)
    windows["g2_packed"] = type(windows["g2_packed"])(16, 128, 32, 16)
    plan = ShuffledLayerCopy(srcs, windows, blocks)
    plan.ops = [plan._descriptor(src, dst) for src, dst in plan.ops]
    plan.device = torch.device("cuda:0")
    plan.enqueue(blocks)
    rt.cudaMemcpy3DBatchAsync.assert_called_once()
    for i, src in enumerate(srcs):
        assert torch.equal(blocks[0][i], torch.cat((src["w3"][0], src["w1"][0])))
        assert torch.equal(blocks[1][i], torch.cat((src["w3"][1], src["w1"][1])).flatten())
        assert torch.equal(blocks[2][i], src["w2"][0][:, 16:])
        assert torch.equal(blocks[3][i], src["w2"][1].flatten())
    with pytest.raises(RuntimeError, match="address changed"):
        plan.enqueue([blocks[0].clone(), *blocks[1:]])


@pytest.mark.parametrize("rank", [None, 0, 7])
def test_blackwell_refill_against_raw_shuffle(rank):
    from batchgen.ops.moe.expert_layout_device import (
        gather_raw_layer,
        materialize_trtllm_shuffled,
    )
    from batchgen.ops.moe.fused_moe_mxfp4_flashinfer import (
        build_layer_shard_flashinfer_shuffled,
        refill_layer_shard_flashinfer_shuffled,
    )
    from batchgen.models.moonshotai.kimi_linear.k3.fused_moe_mxfp4_resident import _resident_tp_slice
    from tests.test_expert_layout_device import (
        _DeviceArena,
        _ep_store,
        _random_sources,
        _require_trtllm_fused,
    )

    _require_trtllm_fused()
    device = torch.device("cuda", torch.cuda.current_device())
    raw = _random_sources(8, n_rows=1280, k=4096, seed=49)
    store = [{k: tuple(t.pin_memory() for t in pair) for k, pair in src.items()}
             for src in _ep_store(raw, device)]
    window = None if rank is None else _resident_tp_slice(store, 0, rank, 8)
    shard = build_layer_shard_flashinfer_shuffled(
        store, device, num_experts=8, top_k=2, expert_start=0,
        arena=_DeviceArena(device), tp_slice=window,
    )
    expected = materialize_trtllm_shuffled(
        *gather_raw_layer(raw, device, *(window or (0, 1))), {},
    )
    pointers = [t.data_ptr() for t in shard._weight_blocks]
    for block in shard._weight_blocks:
        block.zero_()
    refill_layer_shard_flashinfer_shuffled(shard)
    torch.cuda.current_stream(device).synchronize()
    for block, ptr, want in zip(shard._weight_blocks, pointers, expected, strict=True):
        assert block.data_ptr() == ptr
        assert torch.equal(block.view_as(want), want)
