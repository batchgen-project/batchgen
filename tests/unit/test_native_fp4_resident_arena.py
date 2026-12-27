"""CPU checks of resident weight ownership, accounting and phase re-entry.

Like test_resident_ep_shard_across_rebuild, compile the production resident
functions and manager methods from their AST to avoid CUDA extension imports.
Load the flashinfer adapter itself with CPU torch; sys.modules fakes replace
flashinfer and the host shuffle reader. This is not a real-module import smoke.
"""

import ast
import importlib.util
import logging
import math
from pathlib import Path
import sys
import time
from types import MethodType, ModuleType, SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]
RESIDENT = ROOT / "batchgen/models/moonshotai/kimi_linear/k3/fused_moe_mxfp4_resident.py"
FLASH = ROOT / "batchgen/ops/moe/fused_moe_mxfp4_flashinfer.py"
PSM = ROOT / "batchgen/models/moonshotai/kimi_linear/Parallel_Strategy_Manager.py"
WEIGHT_KEYS = (
    "gemm1_weights", "gemm1_weights_scale",
    "gemm2_weights", "gemm2_weights_scale",
)


class CpuArena:
    """One allocation, monotonic aligned carves, stable views across remaps."""

    def __init__(self, nbytes):
        self.storage = torch.empty(nbytes, dtype=torch.uint8)
        self.size = nbytes
        self.cursor = 0
        self.carves = 0
        self.allocations = 1
        self.is_mapped = False
        self.unmaps = 0

    def map(self):
        assert not self.is_mapped
        self.is_mapped = True

    def unmap(self):
        assert self.is_mapped
        self.is_mapped = False
        self.unmaps += 1
        self.storage.zero_()  # Remapping production VMM does not retain bytes.

    def carve(self, shape, dtype):
        assert self.is_mapped
        begin = (self.cursor + 255) // 256 * 256
        end = begin + math.prod(shape) * dtype.itemsize
        assert end <= self.size
        self.cursor = end
        self.carves += 1
        return self.storage[begin:end].view(dtype).reshape(shape)


def _load_functions(path, namespace, *, classes=()):
    tree = ast.parse(path.read_text())
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
            or isinstance(node, ast.ClassDef) and node.name in classes]
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"),
         namespace)


@pytest.fixture(name="modules")
def _modules_fixture(monkeypatch):
    return build_resident_arena_modules(monkeypatch)


def build_resident_arena_modules(monkeypatch):
    spec = importlib.util.spec_from_file_location("_cpu_flash_adapter", FLASH)
    flash = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(flash)
    monkeypatch.setitem(sys.modules, "batchgen.ops.moe.fused_moe_mxfp4_flashinfer", flash)

    class Pack:
        def prepare_for(self, backend, view):
            assert backend == "trtllm_fp4_routed"
            self.view = view

    fapi = SimpleNamespace(MoEWeightPack=Pack)
    fused = ModuleType("flashinfer.fused_moe")
    fused.api = fapi
    monkeypatch.setitem(sys.modules, "flashinfer.fused_moe", fused)
    prepare = ModuleType("flashinfer.fused_moe.prepare")
    prepare._activation_param_view = lambda *args: {}
    prepare._normalize_activation = lambda value: value
    prepare._gemm1_rows = lambda n, act: 2 * n
    monkeypatch.setitem(sys.modules, prepare.__name__, prepare)
    shuffle = ModuleType("batchgen.ops.moe.expert_store_shuffle")

    def read_shuffled_views(src, rank, world):
        n = src["w1"][0].shape[0] // world
        sl = slice(rank * n, (rank + 1) * n)
        return (src["w3"][0][sl], src["w1"][0][sl],
                src["w3"][1][sl].reshape(-1), src["w1"][1][sl].reshape(-1),
                src["w2"][0][:, rank * n // 2:(rank + 1) * n // 2],
                src["w2"][1][:, rank * n // 32:(rank + 1) * n // 32].reshape(-1))

    shuffle.read_shuffled_views = read_shuffled_views
    monkeypatch.setitem(sys.modules, shuffle.__name__, shuffle)

    def rank_windows(N, K, tp_rank, tp_size, device):
        # The analytic form of the traced windows (measured on the native
        # geometry): gate/up weights and scales are one contiguous run per
        # rank; the down weight is K rows of n/2 bytes at stride N/2, its
        # scales K/128 tile rows of 128*n/32 bytes at stride 128*N/32.
        from batchgen.ops.moe.expert_layout_device import ByteWindow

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

    monkeypatch.setattr(flash, "_rank_windows", rank_windows)
    monkeypatch.setattr(flash, "_moe_config", lambda *a: SimpleNamespace(
        activation=object(), quant=object()))
    monkeypatch.setattr(flash, "_get_moe_layer", lambda *a: object())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: SimpleNamespace(
        synchronize=lambda: None))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    resident = ModuleType("batchgen.models.moonshotai.kimi_linear.k3.fused_moe_mxfp4_resident")
    resident.__dict__.update(torch=torch, math=math, time=time, logging=logging,
                             _CARVE_ALIGN_BYTES=256, _PROJECTIONS=("w1", "w3", "w2"))
    _load_functions(RESIDENT, resident.__dict__, classes=("MXFP4LayerShard",))

    class ResidentLayer:
        def __init__(self, layer_idx, shard, *a, **kw):
            self.shard = shard

        @staticmethod
        def release_prefill_output():
            pass

    resident.ResidentEPMXFP4MoELayer = ResidentLayer
    monkeypatch.setitem(sys.modules, resident.__name__, resident)
    resident._k3_mxfp4_layout = lambda: (16, 2, None)
    quant_module = ModuleType("_cpu_psm.k3.mxfp4_expert")
    quant_module.is_mxfp4_quantized = lambda cfg: True
    monkeypatch.setitem(sys.modules, quant_module.__name__, quant_module)
    return resident, flash


def sources(count=2, n=64, k=128):
    return [{name: (torch.full((out, inp // 2), 10 * e + i + 1, dtype=torch.uint8),
                    torch.full((out, inp // 32), 40 + 10 * e + i, dtype=torch.uint8))
             for i, (name, out, inp) in enumerate((("w1", n, k), ("w3", n, k),
                                                  ("w2", k, n)))}
            for e in range(count)]


def model_store(srcs, layers=2):
    model_layers = [SimpleNamespace(block_sparse_moe=SimpleNamespace(
        experts=object(), gate=SimpleNamespace(weight=SimpleNamespace(shape=(len(srcs),))),
        top_k=1, routed_expert_down_proj=None, routed_expert_up_proj=None,
    )) for _ in range(layers)]

    def get_tensor(name):
        expert = int(name.rsplit("_", 1)[1])
        return {f"{proj}.weight_{suffix}": tensor
                for proj, pair in srcs[expert].items()
                for suffix, tensor in zip(("packed", "scale"), pair)}

    return model_layers, get_tensor


def manager(modules, srcs, *, layout="ep", world=1, rank=0):
    resident, _ = modules
    layers, get_tensor = model_store(srcs)
    obj = SimpleNamespace(
        model=SimpleNamespace(model=SimpleNamespace(layers=layers)),
        core_engine=SimpleNamespace(get_tensor=get_tensor),
        engine_config=SimpleNamespace(Basic_Config=SimpleNamespace(device_torch="cpu"),
                                      Module_Batching_Config=SimpleNamespace(
                                          k3_moe_decode_impl="flashinfer_trtllm")),
        loaded_model_config=SimpleNamespace(), _resident_ep_built=False,
        _resident_ep_arena=None, _resident_ep_shards={}, _resident_ep_moes=[],
        local_expert_start=0, experts_per_rank=len(srcs) // world,
        world_size=world, global_rank=rank, rank=rank, _comm=object(),
        _decode_moe_mode=lambda: "resident_" + layout,
        _latent_projections_sharded=lambda: False,
        _make_resident_ep_arena=CpuArena,
    )
    cls = next(n for n in ast.parse(PSM.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == "KimiLinearParallelStrategyManager")
    names = ("_init_resident_ep_decode", "_release_resident_ep_decode",
             "_resident_ep_arena_bytes", "_resident_layer_nbytes", "_assert_resident_ep_attached",
             "_resident_moe_tp_group")
    body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    ns = dict(torch=torch, time=time, logging=logging, __package__="_cpu_psm")
    exec(compile(ast.Module(body=body, type_ignores=[]), str(PSM), "exec"), ns)
    for name in names:
        function = ns[name]
        setattr(obj, name, function.__func__ if isinstance(function, staticmethod)
                else MethodType(function, obj))
    return obj


def test_native_weight_blocks_are_arena_views_and_preserve_shuffled_bytes(modules):
    obj = manager(modules, sources())
    obj._init_resident_ep_decode()
    arena = obj._resident_ep_arena
    base = arena.storage.data_ptr()
    for shard in obj._resident_ep_shards.values():
        for key in WEIGHT_KEYS:
            tensor = shard._view[key]
            assert base <= tensor.data_ptr() < base + arena.size, key
            assert tensor.untyped_storage().data_ptr() == base
        assert torch.equal(shard._view["gemm1_weights"][0, :64], sources()[0]["w3"][0])
        assert torch.equal(shard._view["gemm2_weights"][1], sources()[1]["w2"][0])


@pytest.mark.parametrize("layout,world", [("ep", 1), ("ep", 8), ("tp", 2)])
def test_declared_shapes_size_exactly_one_copy_per_rank(modules, layout, world):
    resident, _ = modules
    srcs = sources(count=16)
    obj = manager(modules, srcs, layout=layout, world=world)
    obj._init_resident_ep_decode()
    local_sources = srcs if layout == "tp" else srcs[:len(srcs) // world]
    declaration = resident.layer_shard_layout(
        local_sources, decode_impl="flashinfer_trtllm",
        tp_slice=(0, world) if layout == "tp" else None)
    expected_layer = sum(math.prod(shape) * dtype.itemsize for shape, dtype in declaration)
    host_copy = sum(t.numel() * t.element_size() for src in srcs
                    for pair in src.values() for t in pair) // world
    assert expected_layer == host_copy
    arena = obj._resident_ep_arena
    assert arena.size == arena.cursor == 2 * expected_layer
    assert arena.carves == 8
    unique = {(t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
              for shard in obj._resident_ep_shards.values()
              for key in WEIGHT_KEYS for t in (shard._view[key],)}
    assert sum(size for _, size in unique) == 2 * expected_layer
    assert sum(s.nbytes() for s in obj._resident_ep_shards.values()) == (
        2 * expected_layer + 2 * len(local_sources) * torch.float32.itemsize)


@pytest.mark.parametrize("layout,world,rank,rebuild", [
    ("ep", 8, 0, False), ("ep", 8, 0, True), ("tp", 2, 1, True),
])
def test_native_build_release_build_reuses_storage_and_weight_pack(
    modules, monkeypatch, layout, world, rank, rebuild,
):
    srcs = sources(count=16)
    obj = manager(modules, srcs, layout=layout, world=world, rank=rank)
    obj._init_resident_ep_decode()
    arena = obj._resident_ep_arena
    snapshots = {i: {key: shard._view[key].clone() for key in WEIGHT_KEYS}
                 for i, shard in obj._resident_ep_shards.items()}
    records = dict(obj._resident_ep_shards)
    packs = {i: s._weight_pack for i, s in records.items()}
    pointers = {i: [s._view[key].data_ptr() for key in WEIGHT_KEYS]
                for i, s in records.items()}
    carves = arena.carves
    obj._release_resident_ep_decode()
    assert not arena.is_mapped and arena.unmaps == 1
    if rebuild:
        layers, _ = model_store(srcs)
        obj.model = SimpleNamespace(model=SimpleNamespace(layers=layers))

    def no_allocation(*args, **kwargs):
        pytest.fail("refill allocated fresh tensor storage")

    monkeypatch.setattr(torch, "empty", no_allocation)
    monkeypatch.setattr(torch, "ones", no_allocation)
    obj._init_resident_ep_decode()
    assert arena.is_mapped and arena.carves == carves and arena.allocations == 1
    for i, shard in obj._resident_ep_shards.items():
        assert shard is records[i] and shard._weight_pack is packs[i]
        assert [shard._view[key].data_ptr() for key in WEIGHT_KEYS] == pointers[i]
        for key in WEIGHT_KEYS:
            assert torch.equal(shard._view[key], snapshots[i][key])


def test_nbytes_counts_scale_storage_once_even_for_distinct_alias_views(modules):
    _, flash = modules
    ones = torch.ones(112, dtype=torch.float32)
    shard = flash.FlashinferTrtllmLayerShard(112, 64, 128, None, None, None, {
        "output1_scale_scalar": ones,
        "output1_scale_gate_scalar": ones.view_as(ones),
        "output2_scale_scalar": ones.view_as(ones),
    })
    assert shard.nbytes() == 112 * 4


def test_unknown_backend_is_refused_before_arena_allocation(modules):
    obj = manager(modules, sources())
    obj.engine_config.Module_Batching_Config.k3_moe_decode_impl = "unresolved"
    with pytest.raises(ValueError, match="decode-MoE impl"):
        obj._init_resident_ep_decode()
    assert obj._resident_ep_arena is None


def test_marlin_uses_the_same_declaration_for_sizing_carve_and_refill(modules):
    resident, _ = modules
    # Stored-marlin CPU tensors exercise the real copy path, without repack.
    srcs = [{name: (torch.full((inp // 16, out * 2), i + 1, dtype=torch.int32),
                    torch.full((inp // 32, out), i + 40, dtype=torch.uint8))
             for i, (name, out, inp) in enumerate((("w1", 64, 128), ("w3", 64, 128),
                                                  ("w2", 128, 64)))}]
    resident._bind_grouped_kernels = lambda *a: None
    declaration = resident.layer_shard_layout(srcs)
    arena = CpuArena(resident.layer_shard_nbytes(srcs))
    arena.map()
    shard = resident.build_layer_shard(srcs, "cpu", arena=arena)
    assert arena.size == arena.cursor == sum(math.prod(s) * d.itemsize for s, d in declaration)
    ptrs = [t.data_ptr() for pair in shard._tensors[0].values() for t in pair]
    arena.unmap()
    arena.map()
    resident.refill_layer_shard(shard, srcs)
    assert ptrs == [t.data_ptr() for pair in shard._tensors[0].values() for t in pair]
    for name, pair in shard._tensors[0].items():
        for actual, expected in zip(pair, srcs[0][name]):
            assert torch.equal(actual, expected)


def test_native_rejects_unmapped_access_and_refill_geometry_change(modules):
    _, flash = modules
    srcs = sources()
    obj = manager(modules, srcs)
    obj._init_resident_ep_decode()
    shard = obj._resident_ep_shards[0]
    obj._release_resident_ep_decode()
    with pytest.raises(RuntimeError, match="unmapped"):
        flash.refill_layer_shard_flashinfer_shuffled(shard, srcs)
    with pytest.raises(RuntimeError, match="unmapped"):
        shard.run_fused(None, None, None)
    obj._resident_ep_arena.map()
    with pytest.raises(RuntimeError, match="layout does not match"):
        flash.refill_layer_shard_flashinfer_shuffled(shard, srcs[:1])


def test_native_layout_never_uses_marlin_projection_shapes(modules):
    resident, _ = modules

    def forbidden(*args):
        pytest.fail("native sizing/build consulted marlin projection layout")

    resident._projection_layout = forbidden
    obj = manager(modules, sources())
    obj._init_resident_ep_decode()
