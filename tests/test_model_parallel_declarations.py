"""Every registered model's parallel declaration: each manager must declare.

The declarations are computed from launch configuration at start-up, so each
test drives the real method on a bare instance (``__new__`` plus exactly the
attributes it reads). MiniMax-M2.5 and DeepSeek-V3's manager modules cannot
be imported on a CPU-only host (their import chain needs a real triton), so
their methods are lifted straight from the source files with ``ast`` and
compiled standalone; the ratchet below checks every registered manager's
source either way.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.triton_cpu_stub import install_triton_cpu_stub

install_triton_cpu_stub()

ROOT = Path(__file__).resolve().parents[1]

# Every (source file, manager class) the registration seam
# (batchgen/models/get_parallel_strategy_manager.py) can return.
REGISTERED_MANAGERS = {
    "minimax-m2.5": (
        "batchgen/models/minimax/minimax_m25/Parallel_Strategy_Manager.py",
        "MiniMaxM25ParallelStrategyManager",
    ),
    "kimi-linear": (
        "batchgen/models/moonshotai/kimi_linear/Parallel_Strategy_Manager.py",
        "KimiLinearParallelStrategyManager",
    ),
    "kimi-k2.5": (
        "batchgen/models/moonshotai/kimi_k25/Parallel_Strategy_Manager.py",
        "KimiK25ParallelStrategyManager",
    ),
    "deepseek-v41-flash": (
        "batchgen/models/deepseek/deepseekv41_flash/Parallel_Strategy_Manager.py",
        "DeepSeekV41FlashParallelStrategyManager",
    ),
    "hy-v4-flash": (
        "batchgen/models/hy/hy_v4_flash/Parallel_Strategy_Manager.py",
        "HyV4FlashParallelStrategyManager",
    ),
    "deepseek-v4-flash": (
        "batchgen/models/deepseek/deepseekv4_flash/Parallel_Strategy_Manager.py",
        "DeepSeekV4FlashParallelStrategyManager",
    ),
    "deepseek-v3": (
        "batchgen/models/deepseek/deepseekv3/Parallel_Strategy_Manager.py",
        "DeepseekV3ParallelStrategyManager",
    ),
    "gpt-oss-120b": (
        "batchgen/models/openai/gpt_oss_120b/Parallel_Strategy_Manager.py",
        "GptOssParallelStrategyManager",
    ),
    "glm-5": (
        "batchgen/models/glm/glm5/Parallel_Strategy_Manager.py",
        "GLM5ParallelStrategyManager",
    ),
    "hy-v4": (
        "batchgen/models/hy/hy_v4/Parallel_Strategy_Manager.py",
        "HyV4ParallelStrategyManager",
    ),
}

def test_registration_seam_and_this_list_agree():
    source = (ROOT / "batchgen/models/get_parallel_strategy_manager.py").read_text()
    for name, (_, cls) in REGISTERED_MANAGERS.items():
        assert cls in source, f"{name}: {cls} not in the registration seam"
    tree = ast.parse(source)
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if node.module and node.module.endswith(".Parallel_Strategy_Manager")
    }
    assert imported == {cls for _, cls in REGISTERED_MANAGERS.values()}, (
        "a manager was registered or removed without updating this ratchet"
    )


def test_every_registered_manager_is_declared():
    missing = []
    for name, (path, cls_name) in REGISTERED_MANAGERS.items():
        tree = ast.parse((ROOT / path).read_text())
        cls = next(
            node for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == cls_name
        )
        if not any(
            isinstance(node, ast.FunctionDef) and node.name == "parallel_declaration"
            for node in cls.body
        ):
            missing.append(name)
    # A model without a declared layout is refused at start, so every
    # registered manager declares.
    assert missing == []


def _lift_methods(model: str, names, namespace):
    """Compile manager methods straight from source (CPU-unimportable modules)."""
    path, cls_name = REGISTERED_MANAGERS[model]
    tree = ast.parse((ROOT / path).read_text())
    cls = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == cls_name
    )
    out = {}
    for node in cls.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            scope = dict(namespace)
            exec(
                compile(ast.Module(body=[node], type_ignores=[]), path, "exec"),
                scope,
            )
            out[node.name] = scope[node.name]
    assert set(out) == set(names), f"{model}: methods missing from {cls_name}"
    return out


def _ep_config(offloading=False, ratio=0.0, num_local=None, **extra):
    return SimpleNamespace(
        EP_Config=SimpleNamespace(
            enable_offloading=offloading,
            offloading_ratio=ratio,
            num_local_expert_per_layer=num_local,
            **extra,
        ),
        Basic_Config=SimpleNamespace(),
    )


def rendered(declaration):
    return declaration.rendered_slots()


def graph_decl(mode="graph", buckets=(1, 2, 4)):
    from batchgen.contracts.parallel_declaration import DecodeGraphDeclaration

    return DecodeGraphDeclaration(mode=mode, buckets=buckets)


# -- GLM-5 (required by the acceptance ratchet) ------------------------------

def _glm5(world_size, engine_config):
    from batchgen.models.glm.glm5.Parallel_Strategy_Manager import (
        GLM5ParallelStrategyManager,
    )

    pm = GLM5ParallelStrategyManager.__new__(GLM5ParallelStrategyManager)
    pm.world_size = world_size
    pm.engine_config = engine_config
    return pm


def test_glm5_declares_resident_ep_decode():
    pm = _glm5(8, _ep_config())
    declared = pm.parallel_declaration()
    assert rendered(declared) == {
        "prefill_attention": "dp:streamed",
        "prefill_moe": "dp:streamed",
        "decode_attention": "dp:resident",
        "decode_moe": "ep8:resident",
    }
    assert declared.decode_graph.mode == "off"

    enabled = pm.parallel_declaration(graph_decl())
    assert enabled.decode_graph == graph_decl()


def test_glm5_declares_partial_residency_under_offloading():
    pm = _glm5(8, _ep_config(offloading=True, ratio=0.5))
    assert rendered(pm.parallel_declaration())["decode_moe"] == "ep8:partial"
    # The declaration follows the same planner the configure assigns from.
    assert pm._plan_local_expert_split() == (True, 16)


# -- GPT-OSS-120B ------------------------------------------------------------

def _gptoss(world_size, engine_config, num_local_experts=128):
    from batchgen.models.openai.gpt_oss_120b.Parallel_Strategy_Manager import (
        GptOssParallelStrategyManager,
    )

    pm = GptOssParallelStrategyManager.__new__(GptOssParallelStrategyManager)
    pm.world_size = world_size
    pm.engine_config = engine_config
    pm.model_config = SimpleNamespace(num_local_experts=num_local_experts)
    return pm


def test_gptoss_single_gpu_keeps_everything_resident_but_streams_prefill_attn():
    pm = _gptoss(1, _ep_config())
    declared = pm.parallel_declaration()
    assert rendered(declared) == {
        "prefill_attention": "dp:streamed",
        "prefill_moe": "dp:resident",
        "decode_attention": "dp:resident",
        "decode_moe": "ep1:resident",
    }
    assert declared.decode_graph.mode == "off"
    assert pm.parallel_declaration(graph_decl()).decode_graph == graph_decl()


def test_gptoss_offloading_streams_prefill_and_splits_decode():
    declared = rendered(
        _gptoss(4, _ep_config(offloading=True, ratio=0.5)).parallel_declaration()
    )
    assert declared["prefill_moe"] == "dp:streamed"
    assert declared["decode_moe"] == "ep4:partial"


# -- Kimi-Linear / K3 --------------------------------------------------------

def _kimi_linear(world_size, G, stream_all, prefill_mode, decode_mode,
                 decode_context_parallel=False):
    from batchgen.models.moonshotai.kimi_linear.Parallel_Strategy_Manager import (
        KimiLinearParallelStrategyManager,
    )
    from batchgen.models.moonshotai.kimi_linear.planner import (
        kimi_linear_layout,
    )

    pm = KimiLinearParallelStrategyManager.__new__(KimiLinearParallelStrategyManager)
    pm.world_size = world_size
    pm._attn_tp_size = G
    pm._decode_context_parallel = decode_context_parallel
    pm._stream_all_modules = stream_all
    pm._prefill_moe_mode = prefill_mode
    pm.engine_config = _ep_config(decode_moe_mode=decode_mode)
    # The manager reads the decode MoE mode back from the planner-resolved
    # layout (K5), so the fake carries the layout the planner would resolve.
    # Only the DECODE slot is read back, and a case that passes an unknown
    # PREFILL mode is testing the manager's own refusal, so the fake resolves
    # the layout with a valid prefill mode and leaves the unknown one on the
    # manager where that refusal lives.
    pm.engine_config.Basic_Config.server_layout = kimi_linear_layout(
        world_size=world_size,
        attention_group_size=G,
        stream_all_modules=stream_all,
        prefill_moe_mode="streamed",
        decode_moe_mode=decode_mode,
        decode_context_parallel=decode_context_parallel,
    )
    return pm


def test_kimi_built_layout_reports_decode_context_parallel():
    """The manager reports the decode KV sharding it was built with, so a
    planned tp8+cp layout passes the built-equals-planned check (start 37 of
    the B300 round died on that check: the report dropped +cp)."""
    from batchgen.models.moonshotai.kimi_linear.planner import (
        kimi_linear_layout,
    )
    from batchgen.contracts.parallel_declaration import (
        check_built_layout_is_planned,
        resolve_server_layout,
    )

    for cp in (False, True):
        pm = _kimi_linear(8, 8, False, "streamed", "resident_ep",
                          decode_context_parallel=cp)
        # The worker's own path: resolve the manager's declaration, compare.
        built, _ = resolve_server_layout(pm, 8)
        planned = kimi_linear_layout(
            world_size=8, attention_group_size=8, stream_all_modules=False,
            prefill_moe_mode="streamed", decode_moe_mode="resident_ep",
            decode_context_parallel=cp,
        )
        check_built_layout_is_planned("Kimi", planned, built)
        assert built.decode.attention.render() == ("tp8+cp:resident" if cp else "tp8:resident")


def test_kimi_k3_declares_head_parallel_attention_and_resident_ep():
    pm = _kimi_linear(16, 8, False, "streamed_sp8", "resident_ep")
    declared = pm.parallel_declaration()
    assert rendered(declared) == {
        "prefill_attention": "tp8:resident",
        # The 8-way streamed shard is an expert-parallel group of 8, not DP.
        "prefill_moe": "ep8:streamed",
        "decode_attention": "tp8:resident",
        "decode_moe": "ep16:resident",
    }
    from batchgen.contracts.parallel_declaration import (
        server_layout_from_declaration,
    )

    layout = server_layout_from_declaration(declared, pm.world_size)
    # Prefill: a DP worker is one attention group; decode EP spans the world.
    assert layout.prefill.dp_worker_size == 8 and layout.prefill.num_dp_workers == 2
    assert layout.decode.dp_worker_size == 16
    assert declared.decode_graph.mode == "off"
    pm._decode_graph = SimpleNamespace(
        mode="graph", bucketing=SimpleNamespace(bucket_sizes=[1, 2, 4])
    )
    assert pm.parallel_declaration().decode_graph == graph_decl()


def test_kimi_48b_default_is_resident_dp_attention():
    pm = _kimi_linear(8, 1, False, "streamed", "resident_ep")
    assert rendered(pm.parallel_declaration()) == {
        "prefill_attention": "dp:resident",
        "prefill_moe": "dp:streamed",
        "decode_attention": "dp:resident",
        "decode_moe": "ep8:resident",
    }


def test_kimi_streamed_prefill_and_unknown_modes():
    from batchgen.contracts.parallel_declaration import ParallelDeclarationError

    pm = _kimi_linear(8, 1, True, "streamed", "streamed")
    declared = rendered(pm.parallel_declaration())
    assert declared["prefill_attention"] == "dp:streamed"
    assert declared["decode_moe"] == "dp:streamed"
    pm = _kimi_linear(8, 1, False, "quantum", "resident_ep")
    with pytest.raises(ParallelDeclarationError, match="prefill MoE mode"):
        pm.parallel_declaration()


# -- Kimi-K2.5 ---------------------------------------------------------------

def _k25(world_size, engine_config):
    from batchgen.models.moonshotai.kimi_k25.Parallel_Strategy_Manager import (
        KimiK25ParallelStrategyManager,
    )

    pm = KimiK25ParallelStrategyManager.__new__(KimiK25ParallelStrategyManager)
    pm.world_size = world_size
    pm.engine_config = engine_config
    return pm


def test_k25_declares_resident_ep_decode_and_partial_under_offloading():
    pm = _k25(8, _ep_config())
    declared = pm.parallel_declaration()
    assert rendered(declared) == {
        "prefill_attention": "dp:streamed",
        "prefill_moe": "dp:streamed",
        "decode_attention": "dp:resident",
        "decode_moe": "ep8:resident",
    }
    assert declared.decode_graph.mode == "off"
    assert pm.parallel_declaration(graph_decl()).decode_graph == graph_decl()
    pm = _k25(8, _ep_config(offloading=True, ratio=0.25))
    assert rendered(pm.parallel_declaration())["decode_moe"] == "ep8:partial"
    assert pm._plan_local_expert_split() == (True, 36)


# -- DeepSeek-V4-Flash -------------------------------------------------------

def test_deepseek_v4_flash_streams_every_module_in_both_phases():
    from batchgen.models.deepseek.deepseekv4_flash.Parallel_Strategy_Manager import (
        DeepSeekV4FlashParallelStrategyManager,
    )

    pm = DeepSeekV4FlashParallelStrategyManager.__new__(
        DeepSeekV4FlashParallelStrategyManager
    )
    pm.world_size = 4
    declared = pm.parallel_declaration()
    assert rendered(declared) == {
        "prefill_attention": "dp:streamed",
        "prefill_moe": "dp:streamed",
        "decode_attention": "dp:streamed",
        "decode_moe": "ep4:streamed",
    }
    assert declared.decode_graph.mode == "off"


# -- DeepSeek-V3 and MiniMax-M2.5 (source-lifted; modules need real triton) --

def _lifted_manager(model, namespace, world_size, engine_config, **attrs):
    methods = _lift_methods(
        model, ["parallel_declaration", "_plan_local_expert_split"], namespace
    )
    pm = SimpleNamespace(world_size=world_size, engine_config=engine_config, **attrs)
    pm._plan_local_expert_split = lambda: methods["_plan_local_expert_split"](pm)
    pm.parallel_declaration = lambda: methods["parallel_declaration"](pm)
    return pm


def test_deepseek_v3_declares_resident_ep_decode():
    pm = _lifted_manager(
        "deepseek-v3", {}, 8, _ep_config(), NUM_TOTAL_EXPERTS=256
    )
    declared = pm.parallel_declaration()
    assert rendered(declared) == {
        "prefill_attention": "dp:streamed",
        "prefill_moe": "dp:streamed",
        "decode_attention": "dp:resident",
        "decode_moe": "ep8:resident",
    }
    assert declared.decode_graph.mode == "off"
    pm = _lifted_manager(
        "deepseek-v3", {}, 8, _ep_config(offloading=True, ratio=0.5),
        NUM_TOTAL_EXPERTS=256,
    )
    assert rendered(pm.parallel_declaration())["decode_moe"] == "ep8:partial"


def test_minimax_declares_resident_ep_decode():
    namespace = {"NUM_TOTAL_EXPERTS": 256}
    pm = _lifted_manager("minimax-m2.5", namespace, 8, _ep_config())
    declared = pm.parallel_declaration()
    assert rendered(declared) == {
        "prefill_attention": "dp:streamed",
        "prefill_moe": "dp:streamed",
        "decode_attention": "dp:resident",
        "decode_moe": "ep8:resident",
    }
    assert declared.decode_graph.mode == "off"
    pm = _lifted_manager(
        "minimax-m2.5", namespace, 8,
        _ep_config(num_local=16),
    )
    assert rendered(pm.parallel_declaration())["decode_moe"] == "ep8:partial"


def test_kimi_decode_moe_tp_is_a_named_layout_slot():
    """resident_tp is the decode MoE tensor-parallel layout: every expert on
    every rank at a 1/world intermediate slice. The mode name and the layout
    slot are one table, so the manager reads the scheme back from the layout
    (K5) instead of from a second config string."""
    from batchgen.models.moonshotai.kimi_linear.planner import (
        decode_moe_mode_of_layout,
        kimi_linear_layout,
    )

    layout = kimi_linear_layout(
        world_size=8, attention_group_size=8, stream_all_modules=False,
        prefill_moe_mode="streamed", decode_moe_mode="resident_tp",
    )
    assert layout.decode.moe.render() == "tp8:resident"
    assert decode_moe_mode_of_layout(layout) == "resident_tp"
    pm = _kimi_linear(8, 8, False, "streamed", "resident_tp")
    assert rendered(pm.parallel_declaration())["decode_moe"] == "tp8:resident"


def test_the_decode_moe_tp_flag_resolves_the_tensor_parallel_slot():
    """--decode-moe-tp reaches the planner and is the only way the decode MoE
    slot becomes tensor-parallel; without it the planner default stands, and a
    width other than the world is refused by name before any layout exists."""
    from types import SimpleNamespace

    from batchgen.models.moonshotai.kimi_linear.planner import (
        decode_moe_mode_of_layout,
        kimi_linear_server_layout,
        server_decode_moe_mode,
    )

    def config(tp):
        return SimpleNamespace(
            Basic_Config=SimpleNamespace(
                stream_all_modules=False, distributed_weight_sharded=False,
                prefill_moe_mode=None, prefill_moe_ep=None, decode_moe_tp=tp,
            ),
            Module_Batching_Config=SimpleNamespace(k3_shard_latent_projections=False),
            EP_Config=SimpleNamespace(decode_moe_mode="resident_ep"),
        )

    tp = kimi_linear_server_layout(config(8), 8, is_k3=True, attention_group_size=8)
    assert tp.decode.moe.render() == "tp8:resident"
    assert decode_moe_mode_of_layout(tp) == "resident_tp"
    ep = kimi_linear_server_layout(config(None), 8, is_k3=True, attention_group_size=8)
    assert decode_moe_mode_of_layout(ep) == "resident_ep"
    assert server_decode_moe_mode(default="resident_ep", requested_tp=None, world_size=8) == "resident_ep"
    with pytest.raises(ValueError, match="--decode-moe-tp 4"):
        server_decode_moe_mode(default="resident_ep", requested_tp=4, world_size=8)


def _prefill_mode(**overrides):
    from batchgen.models.moonshotai.kimi_linear.planner import (
        server_prefill_moe_mode,
    )

    kwargs = dict(
        requested=None, is_k3=True, latent_tp_planned=True,
        distributed_weight_sharded=False, stream_all_modules=False,
        attention_group_size=8, requested_ep=None, requested_tp=8,
    )
    kwargs.update(overrides)
    return server_prefill_moe_mode(**kwargs)


def test_the_prefill_moe_tp_flag_resolves_the_streamed_tp_slot():
    from batchgen.models.moonshotai.kimi_linear.planner import (
        kimi_linear_layout,
        prefill_moe_path,
    )

    assert _prefill_mode() == "streamed_tp"
    assert _prefill_mode(requested="resident_ep") == "resident_tp"
    layout = kimi_linear_layout(
        world_size=8, attention_group_size=8, stream_all_modules=False,
        prefill_moe_mode="streamed_tp", decode_moe_mode="resident_ep",
    )
    assert layout.prefill.moe.render() == "tp8:streamed"
    assert prefill_moe_path(layout.prefill.moe) == "streamed_tp"


@pytest.mark.parametrize("overrides, refused", [
    (dict(requested_ep=8), "two schemes"),
    (dict(requested_tp=4), "--prefill-moe-tp 4"),
    (dict(is_k3=False), "only for Kimi-K3"),
    (dict(attention_group_size=4), "TP8 attention"),
    (dict(stream_all_modules=True), "TP8 attention"),
    (dict(distributed_weight_sharded=True), "distributed"),
    (dict(requested="unknown_mode"), "invalid --prefill-moe-mode"),
])
def test_unrunnable_prefill_moe_tp_requests_are_refused_by_name(overrides, refused):
    with pytest.raises(ValueError, match=refused):
        _prefill_mode(**overrides)


def test_the_initializer_refuses_an_unrunnable_decode_moe_slot_before_the_build():
    """The runnable check is called where the layout is resolved, not only
    defined: an uncalled check is how the refusal silently never ran."""
    import ast
    from pathlib import Path

    source = Path(
        "batchgen/models/moonshotai/kimi_linear/kimi_initializer.py").read_text()
    calls = [
        node for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None) == "check_decode_moe_layout_runnable"
    ]
    assert len(calls) == 1
    # The planner now resolves both MoE slots inside generate_config.
    # The initializer must validate that exact layout before model build.
    assert ast.unparse(calls[0].args[0]) == "self.engine_config.Basic_Config.server_layout"
    assert calls[0].lineno > next(
        node.lineno for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "self.planner.generate_config"
    )
    planner = Path("batchgen/models/moonshotai/kimi_linear/planner.py").read_text()
    assert "Basic_Config.server_layout = kimi_linear_server_layout(" in planner


@pytest.mark.parametrize("decode_mode, resident", [
    ("resident_ep", True), ("resident_tp", True), ("streamed", False),
])
def test_decode_residency_is_read_from_the_slot_not_the_scheme_name(decode_mode, resident):
    """The decode build, the copy schedule and instance reuse decide on
    residency. Comparing the mode to "resident_ep" sent a resident TP decode
    down the streamed path: no shard was built, the routed-expert stream task
    stayed, and the worker refused it at the first start (start 25)."""
    pm = _kimi_linear(8, 8, False, "streamed_sp8", decode_mode)
    assert pm._decode_moe_is_resident() is resident


def test_no_residency_decision_compares_the_decode_scheme_name():
    import re
    from pathlib import Path

    source = Path(
        "batchgen/models/moonshotai/kimi_linear/Parallel_Strategy_Manager.py"
    ).read_text()
    assert not re.search(r"_decode_moe_mode\(\)\s*[!=]=\s*\"resident_ep\"", source)


def test_every_decode_moe_mode_round_trips_through_its_layout():
    from batchgen.models.moonshotai.kimi_linear.planner import (
        MOE_MODE_SLOTS,
        decode_moe_mode_of_layout,
        kimi_linear_layout,
    )

    for mode in MOE_MODE_SLOTS:
        if mode == "streamed_sp8":
            continue  # a prefill-only streamed partition, never a decode slot
        layout = kimi_linear_layout(
            world_size=8, attention_group_size=8, stream_all_modules=False,
            prefill_moe_mode="streamed", decode_moe_mode=mode,
        )
        assert decode_moe_mode_of_layout(layout) == mode, mode


def test_an_unnamed_decode_moe_slot_raises_instead_of_defaulting():
    from batchgen.models.moonshotai.kimi_linear.planner import (
        decode_moe_mode_of_layout,
        kimi_linear_layout,
    )
    from batchgen.contracts.parallel_declaration import (
        RESIDENCY_PARTIAL,
        SCHEME_EP,
        ModuleParallelism,
        PhaseLayout,
        ServerLayout,
    )

    good = kimi_linear_layout(
        world_size=8, attention_group_size=8, stream_all_modules=False,
        prefill_moe_mode="streamed", decode_moe_mode="resident_ep",
    )
    odd = PhaseLayout(
        "decode", good.decode.attention,
        ModuleParallelism(SCHEME_EP, RESIDENCY_PARTIAL, group_size=8), 8,
    )
    with pytest.raises(ValueError, match="has no mode name"):
        decode_moe_mode_of_layout(ServerLayout(good.prefill, odd))


def test_tensor_parallel_decode_moe_needs_the_native_fp4_implementation():
    """The marlin stage-1 kernel needs its N dimension to be a multiple of 256,
    which the 1/world intermediate slice is not, so a tensor-parallel decode
    MoE on the marlin implementation is refused rather than mis-shaped."""
    from batchgen.models.moonshotai.kimi_linear.k3.fused_moe_mxfp4_resident import ResidentEPMXFP4MoELayer

    with pytest.raises(RuntimeError, match="needs the native FP4"):
        ResidentEPMXFP4MoELayer(
            0, object(), None, None, None,
            comm=None, world_size=8, rank=0, expert_start=0,
            decode_impl="marlin", moe_layout="tp",
        )


def test_the_resident_layer_refuses_an_unknown_scheme():
    from batchgen.models.moonshotai.kimi_linear.k3.fused_moe_mxfp4_resident import ResidentEPMXFP4MoELayer

    with pytest.raises(ValueError, match="moe_layout must be"):
        ResidentEPMXFP4MoELayer(
            0, object(), None, None, None,
            comm=None, world_size=8, rank=0, expert_start=0,
            decode_impl="flashinfer_trtllm", moe_layout="quantum",
        )


def test_the_layout_check_refuses_tensor_parallel_moe_on_marlin():
    """The same refusal keyed on the RESOLVED layout, before any model exists."""
    from batchgen.models.moonshotai.kimi_linear.planner import (
        check_decode_moe_layout_runnable,
        kimi_linear_layout,
    )

    tp = kimi_linear_layout(
        world_size=8, attention_group_size=8, stream_all_modules=False,
        prefill_moe_mode="streamed", decode_moe_mode="resident_tp",
    )
    ep = kimi_linear_layout(
        world_size=8, attention_group_size=8, stream_all_modules=False,
        prefill_moe_mode="streamed", decode_moe_mode="resident_ep",
    )
    # An expert-parallel decode passes on either implementation.
    check_decode_moe_layout_runnable(ep, is_k3=True, decode_impl="marlin")
    check_decode_moe_layout_runnable(tp, is_k3=True, decode_impl="flashinfer_trtllm")
    with pytest.raises(ValueError, match="requires the native FP4"):
        check_decode_moe_layout_runnable(tp, is_k3=True, decode_impl="marlin")
    with pytest.raises(ValueError, match="K3 branch only"):
        check_decode_moe_layout_runnable(
            tp, is_k3=False, decode_impl="flashinfer_trtllm"
        )


def _kimi_config(**basic):
    from types import SimpleNamespace

    base = dict(
        stream_all_modules=False, distributed_weight_sharded=False,
        prefill_moe_mode=None, prefill_moe_ep=None, decode_moe_tp=None,
        decode_attention_cp=False,
    )
    base.update(basic)
    return SimpleNamespace(
        Basic_Config=SimpleNamespace(**base),
        Module_Batching_Config=SimpleNamespace(k3_shard_latent_projections=False),
        EP_Config=SimpleNamespace(decode_moe_mode="resident_ep"),
    )


def test_decode_attention_cp_marks_the_decode_attention_kv_context_parallel():
    """--decode-attention-cp reaches the planner, which shards the decode
    attention group's KV (rendered tp8+cp); prefill attention is untouched."""
    from batchgen.models.moonshotai.kimi_linear.planner import (
        kimi_linear_server_layout,
    )
    from batchgen.contracts.parallel_declaration import KV_CONTEXT_PARALLEL, KV_REPLICATED

    cp = kimi_linear_server_layout(
        _kimi_config(decode_attention_cp=True), 8, is_k3=True, attention_group_size=8)
    assert cp.decode.attention.kv_shard == KV_CONTEXT_PARALLEL
    assert cp.decode.attention.render() == "tp8+cp:resident"
    assert cp.prefill.attention.kv_shard == KV_REPLICATED
    plain = kimi_linear_server_layout(_kimi_config(), 8, is_k3=True, attention_group_size=8)
    assert plain.decode.attention.kv_shard == KV_REPLICATED


def test_decode_attention_cp_on_a_one_rank_attention_group_is_refused_by_name():
    from batchgen.models.moonshotai.kimi_linear.planner import (
        kimi_linear_server_layout,
    )
    from batchgen.contracts.parallel_declaration import ParallelDeclarationError

    with pytest.raises(ParallelDeclarationError, match="context"):
        kimi_linear_server_layout(
            _kimi_config(decode_attention_cp=True), 8, is_k3=True, attention_group_size=1)


def test_kimi_admits_decode_context_parallel_on_the_tp_attention_rows():
    """tp8+cp decode attention is declared with resident EP and with TP
    decode MoE; the same KV sharding with a streamed decode MoE (a
    second-wave cell) stays refused by name."""
    from batchgen.models.moonshotai.kimi_linear.Parallel_Strategy_Manager import (
        KimiLinearParallelStrategyManager,
    )
    from batchgen.models.moonshotai.kimi_linear.planner import (
        kimi_linear_server_layout,
    )
    from batchgen.contracts.parallel_declaration import (
        PHASE_DECODE,
        RESIDENCY_STREAMED,
        SCHEME_DP,
        ModuleParallelism,
        PhaseLayout,
        ServerLayout,
        UnsupportedLayoutError,
        check_planned_server_layout,
    )

    cp = kimi_linear_server_layout(
        _kimi_config(decode_attention_cp=True), 8, is_k3=True, attention_group_size=8)
    check_planned_server_layout(KimiLinearParallelStrategyManager, cp, 8)
    cp_tp_moe = kimi_linear_server_layout(
        _kimi_config(decode_attention_cp=True, decode_moe_tp=8), 8, is_k3=True,
        attention_group_size=8)
    check_planned_server_layout(KimiLinearParallelStrategyManager, cp_tp_moe, 8)
    plain = kimi_linear_server_layout(_kimi_config(), 8, is_k3=True, attention_group_size=8)
    check_planned_server_layout(KimiLinearParallelStrategyManager, plain, 8)

    streamed_moe = ServerLayout(
        prefill=cp.prefill,
        decode=PhaseLayout(PHASE_DECODE, cp.decode.attention,
                           ModuleParallelism(SCHEME_DP, RESIDENCY_STREAMED), 8),
    )
    with pytest.raises(UnsupportedLayoutError, match=r"tp8\+cp"):
        check_planned_server_layout(KimiLinearParallelStrategyManager, streamed_moe, 8)


def test_a_cp_request_the_layout_does_not_honour_is_refused_by_name():
    from batchgen.models.moonshotai.kimi_linear.planner import (
        kimi_linear_server_layout,
    )
    from batchgen.contracts.parallel_declaration import (
        UnsupportedLayoutError,
        check_requested_kv_shard,
    )

    plain = kimi_linear_server_layout(_kimi_config(), 8, is_k3=True, attention_group_size=8)
    check_requested_kv_shard("Kimi", plain, decode_attention_cp=False)
    with pytest.raises(UnsupportedLayoutError, match="--decode-attention-cp was requested"):
        check_requested_kv_shard("Kimi", plain, decode_attention_cp=True)
    cp = kimi_linear_server_layout(
        _kimi_config(decode_attention_cp=True), 8, is_k3=True, attention_group_size=8)
    check_requested_kv_shard("Kimi", cp, decode_attention_cp=True)
