"""The server layout is resolved by the family's planner before the model
manager is built, checked then, and the built manager must match it."""

import ast
import pathlib
from types import SimpleNamespace

import pytest

from batchgen.contracts.parallel_declaration import (
    GROUP_WORLD,
    LayoutSupport,
    ModuleSupport,
    ParallelDeclarationError,
    UnsupportedLayoutError,
    check_built_layout_is_planned,
    check_planned_server_layout,
    check_requested_group_sizes,
    planned_resident_experts,
    replicated_prefill_world_ep_decode,
    replicated_prefill_world_ep_decode_layout,
    resolve_server_layout,
    server_layout_from_declaration,
)
from batchgen.worker.phase_runtime import PhaseRuntime

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODELS = ROOT / "batchgen" / "models"


def _ep(offloading=False, ratio=0.0, local=None):
    return SimpleNamespace(
        enable_offloading=offloading,
        offloading_ratio=ratio,
        num_local_expert_per_layer=local,
    )


def _render(layout):
    return (
        f"{layout.prefill.render()} | {layout.decode.render()}"
    )


@pytest.mark.parametrize(
    "ep, world, expected",
    [
        (_ep(), 8, (False, 32)),
        (_ep(offloading=True, ratio=0.5), 8, (True, 16)),
        (_ep(offloading=True, ratio=0.5), 16, (True, 8)),  # multi-node offloading honored
        (_ep(), 16, (False, 16)),  # multi-node without offloading: resident
        (_ep(local=20), 8, (False, 20)),
        (_ep(local=0), 4, (False, 64)),
    ],
)
def test_the_resident_expert_rule(ep, world, expected):
    assert planned_resident_experts(ep, world, 256) == expected


def test_the_common_layout_is_resident_or_partial_in_decode():
    full = replicated_prefill_world_ep_decode_layout(8, decode_moe_fully_resident=True)
    part = replicated_prefill_world_ep_decode_layout(8, decode_moe_fully_resident=False)
    assert _render(full) == (
        "attention=dp:streamed moe=dp:streamed | attention=dp:resident moe=ep8:resident"
    )
    assert _render(part) == (
        "attention=dp:streamed moe=dp:streamed | attention=dp:resident moe=ep8:partial"
    )


def test_glm5_layout_follows_the_expert_split():
    from batchgen.models.glm.glm5.planner import glm5_server_layout

    resident = glm5_server_layout(SimpleNamespace(EP_Config=_ep()), 8)
    partial = glm5_server_layout(
        SimpleNamespace(EP_Config=_ep(offloading=True, ratio=0.5)), 8
    )
    assert resident.decode.moe.render() == "ep8:resident"
    assert partial.decode.moe.render() == "ep8:partial"
    assert resident.prefill.moe.render() == "dp:streamed"


def test_gpt_oss_layout_streams_prefill_experts_only_with_offloading():
    from batchgen.models.openai.gpt_oss_120b.planner import (
        gpt_oss_local_expert_split,
        gpt_oss_server_layout,
    )

    plain = gpt_oss_server_layout(SimpleNamespace(EP_Config=_ep()), 8, 128)
    offload = gpt_oss_server_layout(
        SimpleNamespace(EP_Config=_ep(offloading=True, ratio=0.5)), 8, 128
    )
    assert _render(plain) == (
        "attention=dp:streamed moe=dp:resident | attention=dp:resident moe=ep8:resident"
    )
    assert _render(offload) == (
        "attention=dp:streamed moe=dp:streamed | attention=dp:resident moe=ep8:partial"
    )
    # A single-GPU deployment keeps every expert resident.
    assert gpt_oss_local_expert_split(_ep(offloading=True, ratio=0.5), 1, 128) == (
        False, 128, 128,
    )


def test_deepseek_v4_flash_streams_both_phases():
    from batchgen.models.deepseek.deepseekv4_flash.set_basic_config import (
        deepseekv4_flash_server_layout,
    )

    assert _render(deepseekv4_flash_server_layout(8)) == (
        "attention=dp:streamed moe=dp:streamed | attention=dp:streamed moe=ep8:streamed"
    )


def _kimi_config(
    *, group=1, stream_all=False, distributed=False, mode=None,
    shard_latent=False, ep=None,
):
    return SimpleNamespace(
        group=group,
        Basic_Config=SimpleNamespace(
            stream_all_modules=stream_all,
            distributed_weight_sharded=distributed,
            prefill_moe_mode=mode,
            prefill_moe_ep=ep,
        ),
        Module_Batching_Config=SimpleNamespace(k3_shard_latent_projections=shard_latent),
        EP_Config=SimpleNamespace(),
    )


@pytest.mark.parametrize(
    "config, world, expected",
    [
        (
            _kimi_config(group=1, stream_all=True),
            8,
            "attention=dp:streamed moe=dp:streamed | attention=dp:resident moe=ep8:resident",
        ),
        (
            _kimi_config(group=8),
            16,
            "attention=tp8:resident moe=dp:streamed | attention=tp8:resident moe=ep16:resident",
        ),
        (
            _kimi_config(group=8, shard_latent=True),
            16,
            "attention=tp8:resident moe=ep8:streamed | attention=tp8:resident moe=ep16:resident",
        ),
        (
            _kimi_config(group=8, distributed=True),
            32,
            "attention=tp8:resident moe=ep8:streamed | attention=tp8:resident moe=ep32:resident",
        ),
        (
            _kimi_config(group=8, mode="resident_ep"),
            16,
            "attention=tp8:resident moe=ep16:resident | attention=tp8:resident moe=ep16:resident",
        ),
        (  # the group is asked for explicitly, on a topology that does not need it
            _kimi_config(group=8, mode="streamed", ep=8),
            16,
            "attention=tp8:resident moe=ep8:streamed | attention=tp8:resident moe=ep16:resident",
        ),
        (  # an explicit mode still takes the group the topology needs
            _kimi_config(group=8, shard_latent=True, mode="streamed"),
            16,
            "attention=tp8:resident moe=ep8:streamed | attention=tp8:resident moe=ep16:resident",
        ),
        (
            _kimi_config(group=8, mode="streamed", ep=1),
            16,
            "attention=tp8:resident moe=dp:streamed | attention=tp8:resident moe=ep16:resident",
        ),
    ],
)
def test_kimi_layout_is_resolved_from_the_planned_config(config, world, expected):
    from batchgen.models.moonshotai.kimi_linear.planner import (
        kimi_linear_server_layout,
    )

    assert _render(kimi_linear_server_layout(
        config, world, is_k3=True, attention_group_size=config.group
    )) == expected


@pytest.mark.parametrize(
    "config, message",
    [
        (_kimi_config(group=8, shard_latent=True, ep=1), "unsharded LatentMoE"),
        (_kimi_config(group=8, distributed=True, ep=1), "distributed K3 host weights require"),
        (_kimi_config(group=1, mode="resident_ep"), "resident TP"),
        (_kimi_config(group=4, ep=8), "resident TP8"),
        (_kimi_config(group=8, ep=4), "replicated per rank .1. or partitioned"),
        (_kimi_config(group=8, mode="bogus"), "must be 'streamed' or 'resident_ep'"),
        (
            _kimi_config(group=8, mode="streamed_sp8"),
            "streamed_sp8 is retired.*--prefill-moe-mode streamed --prefill-moe-ep 8",
        ),
    ],
)
def test_kimi_refuses_a_mode_the_topology_cannot_run_before_any_model(config, message):
    from batchgen.models.moonshotai.kimi_linear.planner import (
        kimi_linear_server_layout,
    )

    with pytest.raises(ValueError, match=message):
        kimi_linear_server_layout(
            config, 16, is_k3=True, attention_group_size=config.group
        )


def test_kimi_non_k3_refuses_the_k3_modes():
    from batchgen.models.moonshotai.kimi_linear.planner import (
        kimi_linear_server_layout,
    )

    with pytest.raises(ValueError, match="only for Kimi-K3"):
        kimi_linear_server_layout(
            _kimi_config(group=8, mode="resident_ep"), 16, is_k3=False,
            attention_group_size=8,
        )


class _Manager:
    SUPPORTED_LAYOUTS = replicated_prefill_world_ep_decode()


def test_a_model_without_a_planned_layout_is_refused_by_name():
    with pytest.raises(ParallelDeclarationError, match="_Manager has no planned layout"):
        check_planned_server_layout(_Manager, None, 8)


def test_a_planned_layout_is_checked_before_the_manager_is_built():
    planned = replicated_prefill_world_ep_decode_layout(8, decode_moe_fully_resident=True)
    check_planned_server_layout(_Manager, planned, 8)
    with pytest.raises(ParallelDeclarationError, match="over 8 ranks but the server runs 16"):
        check_planned_server_layout(_Manager, planned, 16)
    with pytest.raises(ParallelDeclarationError, match="must be a ServerLayout"):
        check_planned_server_layout(_Manager, "tp8", 8)


def test_a_planned_layout_outside_the_table_is_refused_by_name():
    class Narrow:
        SUPPORTED_LAYOUTS = {
            "prefill": (
                LayoutSupport(
                    ModuleSupport("dp", ("streamed",)),
                    ModuleSupport("ep", ("streamed",), GROUP_WORLD),
                ),
            ),
            "decode": replicated_prefill_world_ep_decode()["decode"],
        }

    planned = replicated_prefill_world_ep_decode_layout(8, decode_moe_fully_resident=True)
    with pytest.raises(UnsupportedLayoutError, match="not implemented for Narrow"):
        check_planned_server_layout(Narrow, planned, 8)


def test_a_manager_built_for_another_layout_is_refused_with_both_named():
    planned = replicated_prefill_world_ep_decode_layout(8, decode_moe_fully_resident=True)
    other = replicated_prefill_world_ep_decode_layout(8, decode_moe_fully_resident=False)
    check_built_layout_is_planned("M", planned, planned)
    with pytest.raises(ParallelDeclarationError) as error:
        check_built_layout_is_planned("M", planned, other)
    assert "planned" in str(error.value) and "ep8:partial" in str(error.value)


# The worker's `_check_planned_server_layout` / `_check_requested_group_sizes`
# / `_resolve_server_layout` shells are retired with the Wave 3/4 strip. The
# construction seam they composed is pinned here on its real owners instead:
# `batchgen.contracts.parallel_declaration` performs every check, and the adopted layout
# lives on `PhaseRuntime.server_layout` (the one object every later group-width
# reader takes it from).


def _requested(**flags):
    base = dict(
        prefill_attention_tp=None,
        prefill_moe_ep=None,
        decode_attention_tp=None,
        decode_moe_ep=None,
    )
    base.update(flags)
    return {
        ("prefill", "attention"): base["prefill_attention_tp"],
        ("prefill", "moe"): base["prefill_moe_ep"],
        ("decode", "attention"): base["decode_attention_tp"],
        ("decode", "moe"): base["decode_moe_ep"],
    }


def _built_manager(declared):
    return SimpleNamespace(
        parallel_declaration=lambda graph_state=None: declared.declaration()
    )


def test_the_worker_takes_the_planned_layout_before_the_manager_exists():
    # Both construction-time checks take only the manager CLASS and the
    # planned layout — nothing built exists yet — and the checked layout is
    # then the PhaseRuntime's server layout, by identity.
    planned = replicated_prefill_world_ep_decode_layout(8, decode_moe_fully_resident=True)
    check_planned_server_layout(_Manager, planned, 8)
    check_requested_group_sizes(_Manager.__name__, planned, _requested())
    runtime = PhaseRuntime()
    runtime.update_phase_state(server_layout=planned)
    assert runtime.server_layout is planned


def test_a_launch_flag_is_checked_against_the_planned_layout_before_the_build():
    planned = replicated_prefill_world_ep_decode_layout(8, decode_moe_fully_resident=True)
    check_requested_group_sizes(
        _Manager.__name__, planned, _requested(decode_moe_ep=8)
    )
    with pytest.raises(ParallelDeclarationError, match="--decode-attention-tp"):
        check_requested_group_sizes(
            _Manager.__name__, planned, _requested(decode_attention_tp=8)
        )


def test_the_worker_refuses_a_manager_built_for_another_layout():
    planned = replicated_prefill_world_ep_decode_layout(8, decode_moe_fully_resident=True)
    other = replicated_prefill_world_ep_decode_layout(8, decode_moe_fully_resident=False)
    built, _ = resolve_server_layout(_built_manager(other), 8)
    with pytest.raises(ParallelDeclarationError, match="another layout than the planned"):
        check_built_layout_is_planned("M", planned, built)
    built, _ = resolve_server_layout(_built_manager(planned), 8)
    check_built_layout_is_planned("M", planned, built)
    assert built == server_layout_from_declaration(planned.declaration(), 8)


def _assigns_server_layout(path: pathlib.Path) -> bool:
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Attribute) and target.attr == "server_layout":
                    return True
    return False


def test_every_family_with_an_implemented_table_plans_its_layout():
    """A manager that declares SUPPORTED_LAYOUTS belongs to a family whose
    initializer resolves the layout before the manager is built."""
    families = sorted(
        path.parent
        for path in MODELS.rglob("Parallel_Strategy_Manager.py")
        if "SUPPORTED_LAYOUTS" in path.read_text()
    )
    assert len(families) == 10
    assert MODELS / "deepseek/deepseekv41_flash" in families
    assert MODELS / "hy/hy_v4_flash" in families
    missing = [
        str(family.relative_to(MODELS))
        for family in families
        if not any(
            _assigns_server_layout(path) for path in family.glob("*initializer*.py")
        )
    ]
    assert missing == []


@pytest.mark.parametrize(
    "family, constant",
    [
        ("glm/glm5", "GLM5_NUM_ROUTED_EXPERTS"),
        ("openai/gpt_oss_120b", "GPT_OSS_NUM_ROUTED_EXPERTS"),
        ("moonshotai/kimi_k25", "KIMI_K25_NUM_ROUTED_EXPERTS"),
        ("minimax/minimax_m25", "MINIMAX_M25_NUM_ROUTED_EXPERTS"),
        ("deepseek/deepseekv3", "DEEPSEEKV3_NUM_ROUTED_EXPERTS"),
    ],
)
def test_the_planner_and_the_manager_count_the_same_routed_experts(family, constant):
    import re

    def literal(path, name):
        match = re.search(rf"^\s*{name}\s*=\s*(\d+)", path.read_text(), re.M)
        assert match, (path, name)
        return int(match.group(1))

    planned = literal(MODELS / family / "planner.py", constant)
    built = literal(MODELS / family / "Parallel_Strategy_Manager.py", "NUM_TOTAL_EXPERTS")
    assert planned == built


def test_the_kimi_manager_and_planner_name_the_same_prefill_modes():
    def modes(path):
        node = next(
            node
            for node in ast.parse(path.read_text()).body
            if isinstance(node, ast.Assign)
            and any(getattr(t, "id", None) == "PREFILL_MOE_MODES" for t in node.targets)
        )
        return ast.literal_eval(node.value)

    family = MODELS / "moonshotai" / "kimi_linear"
    assert modes(family / "planner.py") == modes(family / "Parallel_Strategy_Manager.py")


def test_the_kimi_prefill_path_is_read_back_from_the_layout():
    """The manager takes its prefill MoE path from the planned layout; the
    mapping is the inverse of the one the planner builds the layout with."""
    from batchgen.models.moonshotai.kimi_linear.planner import (
        PREFILL_MOE_MODES,
        kimi_linear_layout,
        prefill_moe_path,
    )

    for mode in PREFILL_MOE_MODES:
        layout = kimi_linear_layout(
            world_size=16, attention_group_size=8, stream_all_modules=False,
            prefill_moe_mode=mode, decode_moe_mode="resident_ep",
        )
        assert prefill_moe_path(layout.prefill.moe) == mode
    with pytest.raises(ParallelDeclarationError, match="no prefill MoE path"):
        prefill_moe_path(SimpleNamespace(scheme="dp", residency="resident", render=lambda: "dp:resident"))
