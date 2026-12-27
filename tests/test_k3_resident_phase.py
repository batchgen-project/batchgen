"""Drive the manager's resident phase transitions with real CPU-backed shard views."""

import ast
import logging
from types import MethodType

import pytest
import torch

from tests.unit.test_native_fp4_resident_arena import (
    PSM,
    WEIGHT_KEYS,
    build_resident_arena_modules,
    manager,
    model_store,
    sources,
)


@pytest.fixture(name="modules")
def _modules_fixture(monkeypatch):
    return build_resident_arena_modules(monkeypatch)


def phase_manager(modules, prefill, decode):
    from batchgen.models.moonshotai.kimi_linear.planner import (
        kimi_linear_layout,
    )

    srcs = sources(count=16, n=256)
    obj = manager(modules, srcs, layout=decode, world=8)
    obj.engine_config.Basic_Config.server_layout = kimi_linear_layout(
        world_size=8, attention_group_size=8, stream_all_modules=False,
        prefill_moe_mode="resident_" + prefill, decode_moe_mode="resident_" + decode,
        decode_context_parallel=True,
    )
    obj._prefill_moe_mode = "resident_ep"
    obj._resident_mode = None
    obj._parked_resident = {}
    obj.release_decode_graph = lambda: None
    cls = next(n for n in ast.parse(PSM.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == "KimiLinearParallelStrategyManager")
    methods = {
        "_activate_resident_moe", "release_decode_routed_experts",
        "_prefill_layout_mode", "prefill_uses_resident_ep", "_decode_moe_is_resident",
        "_retire_resident_ep_decode",
    }
    body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    ns = dict(logging=logging)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(PSM), "exec"), ns)
    for name in methods:
        setattr(obj, name, MethodType(ns[name], obj))
    return obj, srcs


@pytest.mark.parametrize("prefill,decode", [("ep", "ep"), ("tp", "tp"),
                                            ("ep", "tp"), ("tp", "ep")])
def test_resident_arena_phase_cycle(modules, prefill, decode, caplog, monkeypatch):
    obj, srcs = phase_manager(modules, prefill, decode)
    obj._activate_resident_moe(obj._decode_moe_mode())
    arena = obj._resident_ep_arena
    moe = obj._resident_ep_moes[0]
    original = moe._resident_ep_moe
    ptrs = [original.shard._view[key].data_ptr() for key in WEIGHT_KEYS]
    refills = []
    for shard in obj._resident_ep_shards.values():
        plan = shard._copy_plan
        enqueue = plan.enqueue

        def record(blocks, *args, submit=enqueue, **kwargs):
            refills.append(1)
            submit(blocks, *args, **kwargs)

        monkeypatch.setattr(plan, "enqueue", record)
    if prefill == decode:
        obj.core_engine.get_tensor = lambda *a: pytest.fail("isomorphic refill")
    caplog.set_level(logging.INFO)
    obj.release_decode_routed_experts()
    assert arena.is_mapped == (prefill == decode)
    obj._activate_resident_moe(obj._prefill_layout_mode())
    prefill_arena = obj._resident_ep_arena
    assert prefill_arena.is_mapped
    assert (prefill_arena is arena) == (prefill == decode)
    obj._activate_resident_moe(obj._decode_moe_mode())
    assert obj._resident_ep_arena is arena and arena.is_mapped
    assert moe._resident_ep_moe is original
    assert ptrs == [original.shard._view[key].data_ptr() for key in WEIGHT_KEYS]
    assert arena.unmaps == prefill_arena.unmaps == int(prefill != decode)
    assert len(refills) == (0 if prefill == decode else len(obj._resident_ep_shards))
    assert ("0 B moved" if prefill == decode else "refilled from host") in caplog.text
    obj._retire_resident_ep_decode()
    assert not arena.is_mapped and moe._resident_ep_moe is None
    if prefill != decode:
        obj.model.model.layers, _ = model_store(srcs)
        obj._activate_resident_moe(obj._prefill_layout_mode())
        assert obj._resident_ep_arena is prefill_arena
        assert obj._resident_ep_moes[0] is not moe and moe._resident_ep_moe is None


@pytest.mark.parametrize("minor", [0, 3])
def test_blackwell_refuses_marlin_before_reservation(modules, monkeypatch, minor):
    obj, _ = phase_manager(modules, "ep", "ep")
    obj.engine_config.Module_Batching_Config.k3_moe_decode_impl = "marlin"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, minor))
    with pytest.raises(RuntimeError, match="Blackwell"):
        obj._activate_resident_moe(obj._prefill_layout_mode())
    assert obj._resident_ep_arena is None
