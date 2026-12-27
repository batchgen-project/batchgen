"""Implemented layouts are declared as data, and a resolved layout outside a
family's table is refused by name (batchgen.contracts.parallel_declaration)."""
import ast
import pathlib

import pytest

from batchgen.contracts.parallel_declaration import (
    GROUP_ATTENTION,
    GROUP_DIVISOR,
    GROUP_WORLD,
    LAYOUT_PHASES,
    LayoutSupport,
    ModuleParallelism,
    ModuleSupport,
    ParallelDeclaration,
    ParallelDeclarationError,
    PHASE_DECODE,
    PHASE_PREFILL,
    UnsupportedLayoutError,
    check_layout_supported,
    read_supported_layouts,
    render_supported_layouts,
    replicated_prefill_world_ep_decode,
    resolve_server_layout,
    server_layout_from_declaration,
)

REPO = pathlib.Path(__file__).resolve().parents[2]
MANAGERS = sorted((REPO / "batchgen" / "models").glob("*/*/Parallel_Strategy_Manager.py"))


def _declaration(prefill_attn, prefill_moe, decode_attn, decode_moe):
    return ParallelDeclaration(
        prefill_attention=ModuleParallelism(*prefill_attn),
        prefill_moe=ModuleParallelism(*prefill_moe),
        decode_attention=ModuleParallelism(*decode_attn),
        decode_moe=ModuleParallelism(*decode_moe),
    )


def _kimi_table():
    module = ast.parse(
        (REPO / "batchgen/models/moonshotai/kimi_linear/Parallel_Strategy_Manager.py").read_text()
    )
    cls = next(
        n for n in module.body
        if isinstance(n, ast.ClassDef) and n.name == "KimiLinearParallelStrategyManager"
    )
    assign = next(
        n for n in cls.body
        if isinstance(n, ast.Assign) and n.targets[0].id == "SUPPORTED_LAYOUTS"
    )
    import batchgen.contracts.parallel_declaration as pd

    return eval(compile(ast.Expression(assign.value), "kimi-table", "eval"), vars(pd))


# --- the table types ------------------------------------------------------- #
@pytest.mark.parametrize("kwargs", [
    dict(scheme="dp", residencies=("resident",), group=GROUP_WORLD),
    dict(scheme="ep", residencies=("resident",)),
    dict(scheme="tp", residencies=(), group=GROUP_DIVISOR),
    dict(scheme="tp", residencies=("warm",), group=GROUP_DIVISOR),
    dict(scheme="ep", residencies=("resident",), group=1),
    dict(scheme="ep", residencies=("resident",), group="node"),
    dict(scheme="none", residencies=("resident",)),
])
def test_an_ill_formed_module_support_is_refused(kwargs):
    with pytest.raises(ParallelDeclarationError):
        ModuleSupport(**kwargs)


def test_the_attention_group_cannot_be_defined_by_itself():
    with pytest.raises(ParallelDeclarationError):
        LayoutSupport(
            ModuleSupport("tp", ("resident",), GROUP_ATTENTION),
            ModuleSupport("dp", ("streamed",)),
        )


@pytest.mark.parametrize("group, size, world, attention, admitted", [
    (GROUP_WORLD, 16, 16, 8, True),
    (GROUP_WORLD, 8, 16, 8, False),
    (GROUP_DIVISOR, 4, 16, 4, True),
    (GROUP_DIVISOR, 3, 16, 3, False),
    (GROUP_ATTENTION, 8, 16, 8, True),
    (GROUP_ATTENTION, 16, 16, 8, False),
    (8, 8, 16, 8, True),
    (8, 4, 16, 4, False),
])
def test_group_rules(group, size, world, attention, admitted):
    support = ModuleSupport("ep", ("resident",), group)
    module = ModuleParallelism("ep", "resident", group_size=size)
    assert support.admits(module, world, attention) is admitted


def test_scheme_and_residency_must_match():
    support = ModuleSupport("dp", ("streamed",))
    assert support.admits(ModuleParallelism("dp", "streamed"), 8, 1)
    assert not support.admits(ModuleParallelism("dp", "resident"), 8, 1)
    assert not support.admits(ModuleParallelism("tp", "streamed", group_size=2), 8, 2)


# --- today's layouts are admitted, others refused by name ------------------ #
def test_the_common_table_admits_the_replicated_prefill_world_ep_decode_layout():
    table = replicated_prefill_world_ep_decode()
    for decode_moe in ("resident", "partial"):
        layout = server_layout_from_declaration(
            _declaration(("dp", "streamed"), ("dp", "streamed"),
                         ("dp", "resident"), ("ep", decode_moe, 8)), 8,
        )
        check_layout_supported("family", table, layout)


def test_an_unimplemented_layout_is_refused_by_name_with_the_implemented_list():
    table = replicated_prefill_world_ep_decode()
    layout = server_layout_from_declaration(
        _declaration(("tp", "resident", 2), ("dp", "streamed"),
                     ("dp", "resident"), ("ep", "resident", 8)), 8,
    )
    with pytest.raises(UnsupportedLayoutError) as error:
        check_layout_supported("GLM5ParallelStrategyManager", table, layout)
    message = str(error.value)
    assert "prefill attention=tp2:resident moe=dp:streamed" in message
    assert "GLM5ParallelStrategyManager" in message
    assert "implemented prefill layouts: attention=dp:streamed moe=dp:streamed" in message


def test_the_decode_phase_is_checked_too():
    table = replicated_prefill_world_ep_decode()
    layout = server_layout_from_declaration(
        _declaration(("dp", "streamed"), ("dp", "streamed"),
                     ("dp", "resident"), ("ep", "resident", 4)), 8,
    )
    with pytest.raises(UnsupportedLayoutError, match="layout decode"):
        check_layout_supported("family", table, layout)


@pytest.mark.parametrize("declaration, world", [
    # K3 on two 8-GPU nodes: TP8 attention, streamed experts over the group.
    ((("tp", "resident", 8), ("ep", "streamed", 8), ("tp", "resident", 8), ("ep", "resident", 16)), 16),
    # K3 resident-EP prefill control.
    ((("tp", "resident", 8), ("ep", "resident", 16), ("tp", "resident", 8), ("ep", "resident", 16)), 16),
    # K3 at group size 1: everything streamed in prefill.
    ((("dp", "streamed"), ("dp", "streamed"), ("dp", "resident"), ("ep", "resident", 8)), 8),
    # The 48B: resident attention, streamed experts.
    ((("dp", "resident"), ("dp", "streamed"), ("dp", "resident"), ("ep", "resident", 8)), 8),
    ((("tp", "resident", 4), ("dp", "streamed"), ("tp", "resident", 4), ("ep", "resident", 8)), 8),
    # K3 on one 8-GPU node, tensor-parallel streamed prefill MoE (--prefill-moe-tp 8).
    ((("tp", "resident", 8), ("tp", "streamed", 8), ("tp", "resident", 8), ("ep", "resident", 8)), 8),
    # K3 on one 8-GPU node, tensor-parallel decode MoE (--decode-moe-tp 8).
    ((("tp", "resident", 8), ("ep", "streamed", 8), ("tp", "resident", 8), ("tp", "resident", 8)), 8),
])
def test_kimi_table_admits_the_layouts_the_manager_can_declare(declaration, world):
    layout = server_layout_from_declaration(_declaration(*declaration), world)
    check_layout_supported("KimiLinearParallelStrategyManager", _kimi_table(), layout)


def test_kimi_table_refuses_streamed_tp_experts_outside_the_tp8_attention_group():
    layout = server_layout_from_declaration(
        _declaration(("tp", "resident", 4), ("tp", "streamed", 4),
                     ("tp", "resident", 4), ("ep", "resident", 8)), 8,
    )
    with pytest.raises(UnsupportedLayoutError, match="moe=tp4:streamed"):
        check_layout_supported("KimiLinearParallelStrategyManager", _kimi_table(), layout)


@pytest.mark.parametrize("decode_attn, decode_moe, refused", [
    # Tensor-parallel decode MoE is declared with head-parallel attention only.
    (("dp", "resident"), ("tp", "resident", 8), "moe=tp8:resident"),
    # ... and over the whole world only.
    (("tp", "resident", 8), ("tp", "resident", 4), "moe=tp4:resident"),
])
def test_kimi_table_refuses_the_undeclared_tensor_parallel_moe_neighbours(
    decode_attn, decode_moe, refused
):
    layout = server_layout_from_declaration(
        _declaration(("tp", "resident", 8), ("ep", "streamed", 8), decode_attn, decode_moe), 8,
    )
    with pytest.raises(UnsupportedLayoutError, match=refused):
        check_layout_supported("KimiLinearParallelStrategyManager", _kimi_table(), layout)


def test_kimi_table_refuses_streamed_group_experts_outside_the_tp8_group():
    layout = server_layout_from_declaration(
        _declaration(("tp", "resident", 4), ("ep", "streamed", 4),
                     ("tp", "resident", 4), ("ep", "resident", 16)), 16,
    )
    with pytest.raises(UnsupportedLayoutError, match="moe=ep4:streamed"):
        check_layout_supported("KimiLinearParallelStrategyManager", _kimi_table(), layout)


# --- the manager seam ------------------------------------------------------ #
class _Manager:
    SUPPORTED_LAYOUTS = replicated_prefill_world_ep_decode()

    def __init__(self, prefill_attention=("dp", "streamed")):
        self._prefill_attention = prefill_attention

    def parallel_declaration(self, decode_graph_state=None):
        return _declaration(self._prefill_attention, ("dp", "streamed"),
                            ("dp", "resident"), ("ep", "resident", 8))


def test_resolve_returns_the_layout_the_report_is_rendered_from():
    layout, declaration = resolve_server_layout(_Manager(), 8)
    assert layout.declaration(declaration.decode_graph).rendered_slots() == declaration.rendered_slots()
    assert layout.decode.moe_groups == (tuple(range(8)),)


def test_resolve_refuses_an_unimplemented_layout():
    with pytest.raises(UnsupportedLayoutError, match="_Manager"):
        resolve_server_layout(_Manager(prefill_attention=("tp", "resident", 2)), 8)


def test_a_manager_without_a_declaration_is_refused_by_name():
    from batchgen.contracts.parallel_declaration import ParallelDeclarationError

    with pytest.raises(ParallelDeclarationError, match="object declares no parallel layout"):
        resolve_server_layout(object(), 8)


@pytest.mark.parametrize("table", [
    {PHASE_PREFILL: ()},
    {PHASE_PREFILL: (), PHASE_DECODE: ()},
    {PHASE_PREFILL: ["x"], PHASE_DECODE: ["y"]},
    "prefill",
])
def test_an_ill_formed_table_is_a_hard_error(table):
    manager = type("M", (), {"SUPPORTED_LAYOUTS": table})()
    with pytest.raises(ParallelDeclarationError):
        read_supported_layouts(manager)


# --- every family declares its table --------------------------------------- #
def test_every_manager_that_declares_a_layout_declares_its_implemented_table():
    assert len(MANAGERS) >= 7
    missing = []
    for path in MANAGERS:
        tree = ast.parse(path.read_text())
        for cls in (n for n in tree.body if isinstance(n, ast.ClassDef)):
            names = {m.name for m in cls.body if isinstance(m, ast.FunctionDef)}
            if "parallel_declaration" not in names:
                continue
            tables = [
                n for n in cls.body
                if isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", None) == "SUPPORTED_LAYOUTS"
            ]
            if len(tables) != 1:
                missing.append(f"{path.relative_to(REPO)}::{cls.name}")
    assert not missing, f"managers without one SUPPORTED_LAYOUTS table: {missing}"


def test_the_tables_render_into_one_page():
    page = render_supported_layouts(
        {"kimi-linear": _kimi_table(), "common": replicated_prefill_world_ep_decode()}
    )
    lines = page.splitlines()
    assert lines[0] == "| family | phase | attention | MoE |"
    assert "| common | decode | dp:resident | ep<world>:resident|partial |" in lines
    assert "| kimi-linear | prefill | tp<8>:resident | ep<attn>:streamed |" in lines
    assert {line.split(" | ")[1] for line in lines[2:]} == set(LAYOUT_PHASES)


# --- launch flags: honoured or refused, never ignored ---------------------- #
def _glm_like_layout():
    return server_layout_from_declaration(
        _declaration(("dp", "streamed"), ("dp", "streamed"),
                     ("dp", "resident"), ("ep", "resident", 8)), 8,
    )


def test_a_requested_group_size_the_model_resolved_to_is_accepted():
    from batchgen.contracts.parallel_declaration import check_requested_group_sizes

    # A one-rank group is the module run per rank, whatever the scheme word.
    check_requested_group_sizes("M", _glm_like_layout(), {
        ("prefill", "attention", "tp"): 1, ("prefill", "moe", "ep"): 1,
        ("decode", "attention", "tp"): None, ("decode", "moe", "ep"): 8,
    })
    check_requested_group_sizes("M", _glm_like_layout(), {})


@pytest.mark.parametrize("slot, value, flag, resolved", [
    (("decode", "attention", "tp"), 2, "--decode-attention-tp 2", "decode attention=dp:resident"),
    (("prefill", "attention", "tp"), 8, "--prefill-attention-tp 8", "prefill attention=dp:streamed"),
    (("decode", "moe", "ep"), 4, "--decode-moe-ep 4", "decode moe=ep8:resident"),
    (("prefill", "moe", "ep"), 8, "--prefill-moe-ep 8", "prefill moe=dp:streamed"),
    # Right width, wrong scheme: the EP8 slot does not honour a TP8 request.
    (("decode", "moe", "tp"), 8, "--decode-moe-tp 8", "decode moe=ep8:resident"),
])
def test_a_requested_group_size_the_model_did_not_resolve_to_is_refused_by_name(
    slot, value, flag, resolved
):
    from batchgen.contracts.parallel_declaration import check_requested_group_sizes

    with pytest.raises(UnsupportedLayoutError) as error:
        check_requested_group_sizes("GLM5ParallelStrategyManager", _glm_like_layout(), {slot: value})
    message = str(error.value)
    assert flag in message and resolved in message
    assert "GLM5ParallelStrategyManager" in message


def _tp_moe_decode_layout():
    return server_layout_from_declaration(
        _declaration(("dp", "streamed"), ("dp", "streamed"),
                     ("tp", "resident", 8), ("tp", "resident", 8)), 8,
    )


def test_a_moe_tp_request_is_honoured_by_a_tp_slot_and_an_ep_request_is_not():
    from batchgen.contracts.parallel_declaration import check_requested_group_sizes

    check_requested_group_sizes("M", _tp_moe_decode_layout(), {
        ("decode", "attention", "tp"): 8, ("decode", "moe", "tp"): 8,
    })
    with pytest.raises(UnsupportedLayoutError, match="--decode-moe-ep 8"):
        check_requested_group_sizes(
            "M", _tp_moe_decode_layout(), {("decode", "moe", "ep"): 8})


def test_two_schemes_for_one_slot_are_refused_together():
    from batchgen.contracts.parallel_declaration import check_requested_group_sizes

    with pytest.raises(UnsupportedLayoutError) as error:
        check_requested_group_sizes("M", _tp_moe_decode_layout(), {
            ("decode", "moe", "ep"): 8, ("decode", "moe", "tp"): 8,
        })
    assert "--decode-moe-ep 8" in str(error.value)
    assert "--decode-moe-tp 8" in str(error.value)


def test_a_request_for_an_undeclared_flag_slot_is_an_error():
    from batchgen.contracts.parallel_declaration import (
        ParallelDeclarationError,
        check_requested_group_sizes,
    )

    with pytest.raises(ParallelDeclarationError, match="no layout-request flag"):
        check_requested_group_sizes(
            "M", _glm_like_layout(), {("decode", "unknown"): 8})


# --- Kimi: one attention group for both phases, taken from the flags ------- #
def _kimi_group(**kwargs):
    from batchgen.models.moonshotai.kimi_linear.planner import (
        requested_attention_group_size,
    )

    kwargs.setdefault("environ", {})
    kwargs.setdefault("prefill_tp", None)
    kwargs.setdefault("decode_tp", None)
    return requested_attention_group_size(**kwargs)


def test_kimi_group_size_comes_from_either_flag_and_defaults_to_one():
    assert _kimi_group() == 1
    assert _kimi_group(decode_tp=8) == 8
    assert _kimi_group(prefill_tp=4) == 4
    assert _kimi_group(prefill_tp=8, decode_tp=8) == 8


def test_kimi_refuses_a_different_group_per_phase_by_name():
    with pytest.raises(ValueError, match="--prefill-attention-tp 4 and --decode-attention-tp 8 differ"):
        _kimi_group(prefill_tp=4, decode_tp=8)


def test_kimi_refuses_the_retired_environment_variable_by_name():
    with pytest.raises(ValueError, match="BATCHGEN_KIMI_ATTENTION_GROUP_SIZE is retired"):
        _kimi_group(decode_tp=8, environ={"BATCHGEN_KIMI_ATTENTION_GROUP_SIZE": "8"})


def test_kimi_refuses_a_non_positive_group_size():
    with pytest.raises(ValueError, match="must be positive"):
        _kimi_group(decode_tp=0)



# --- the record head-unit count (max implemented attention group size) ----- #
def test_max_attention_group_size_reads_the_kimi_table():
    from batchgen.contracts.parallel_declaration import max_supported_attention_group_size

    table = _kimi_table()
    # The kimi table admits divisor-rule TP attention, so the maximum on a
    # world of 8 is 8 and on a world of 2 is 2 (the fixed-8 prefill entry is
    # not realizable on 2 ranks and must not leak in).
    assert max_supported_attention_group_size(table, 8) == 8
    assert max_supported_attention_group_size(table, 2) == 2


def test_max_attention_group_size_of_a_pure_dp_family_is_one():
    from batchgen.contracts.parallel_declaration import max_supported_attention_group_size

    table = replicated_prefill_world_ep_decode()
    assert max_supported_attention_group_size(table, 8) == 1


def test_max_attention_group_size_counts_only_realizable_fixed_sizes():
    from batchgen.contracts.parallel_declaration import (
        RESIDENCY_RESIDENT,
        SCHEME_DP,
        SCHEME_EP,
        SCHEME_TP,
        max_supported_attention_group_size,
    )

    table = {
        PHASE_PREFILL: (
            LayoutSupport(
                ModuleSupport(SCHEME_TP, (RESIDENCY_RESIDENT,), 4),
                ModuleSupport(SCHEME_DP, (RESIDENCY_RESIDENT,)),
            ),
        ),
        PHASE_DECODE: (
            LayoutSupport(
                ModuleSupport(SCHEME_DP, (RESIDENCY_RESIDENT,)),
                ModuleSupport(SCHEME_EP, (RESIDENCY_RESIDENT,), GROUP_WORLD),
            ),
        ),
    }
    assert max_supported_attention_group_size(table, 8) == 4
    # A fixed size that does not divide the world is not realizable there.
    assert max_supported_attention_group_size(table, 6) == 1


def test_max_attention_group_size_refuses_a_missing_table_by_name():
    from batchgen.contracts.parallel_declaration import max_supported_attention_group_size

    with pytest.raises(ParallelDeclarationError, match="SUPPORTED_LAYOUTS"):
        max_supported_attention_group_size(None, 8)


# --- K5: no declared table means no start ---------------------------------- #
def test_a_family_without_a_table_cannot_start_a_server():
    """K5 is "no declared layout means no start". The resolve path used to skip
    the check when a family declared nothing, so such a family would have
    started with every layout silently accepted."""
    from batchgen.contracts.parallel_declaration import (
        ParallelDeclarationError,
        check_planned_server_layout,
        replicated_prefill_world_ep_decode_layout,
        require_supported_layouts,
    )

    # A manager that declares its layout but no implemented table at all.
    undeclared = type("UndeclaredFamilyManager", (), {
        "parallel_declaration": lambda self, graph_state=None: None,
    })()
    with pytest.raises(ParallelDeclarationError, match="declares no SUPPORTED_LAYOUTS"):
        require_supported_layouts(undeclared)
    # And the start-up path refuses it rather than accepting any layout.
    with pytest.raises(ParallelDeclarationError, match="declares no SUPPORTED_LAYOUTS"):
        check_planned_server_layout(
            type(undeclared),
            replicated_prefill_world_ep_decode_layout(8, decode_moe_fully_resident=True),
            8,
        )


def test_require_returns_the_table_when_it_is_declared():
    from batchgen.contracts.parallel_declaration import require_supported_layouts

    manager = type("M", (), {"SUPPORTED_LAYOUTS": _kimi_table()})()
    assert require_supported_layouts(manager) == _kimi_table()


# --- decode context parallel: KV ownership, not a third scheme -------------- #
def _cp_imports():
    from batchgen.contracts.parallel_declaration import (
        KV_CONTEXT_PARALLEL,
        KV_REPLICATED,
        ModuleParallelism,
        PhaseLayout,
        RESIDENCY_RESIDENT,
        SCHEME_DP,
        SCHEME_EP,
        SCHEME_TP,
    )
    return (KV_CONTEXT_PARALLEL, KV_REPLICATED, ModuleParallelism, PhaseLayout,
            RESIDENCY_RESIDENT, SCHEME_DP, SCHEME_EP, SCHEME_TP)


def test_context_parallel_kv_is_a_decode_attention_property():
    (CP, _REPL, MP, PL, RES, DP, EP, TP) = _cp_imports()
    attention = MP(TP, RES, 8, kv_shard=CP)
    moe = MP(EP, RES, 8)
    decode = PL(PHASE_DECODE, attention, moe, 8)
    assert decode.attention.render() == "tp8+cp:resident"
    # the group is unchanged: DCP shards KV over the ranks the attention is
    # already TP-sharded over, so every width reader keeps one meaning.
    assert decode.attention.group_size == 8
    assert decode.attention_groups == ((0, 1, 2, 3, 4, 5, 6, 7),)


@pytest.mark.parametrize("phase", [PHASE_PREFILL])
def test_context_parallel_kv_is_refused_outside_decode(phase):
    (CP, _REPL, MP, PL, RES, DP, EP, TP) = _cp_imports()
    with pytest.raises(ParallelDeclarationError, match="context-parallel KV is a decode layout"):
        PL(phase, MP(TP, RES, 8, kv_shard=CP), MP(EP, RES, 8), 8)


def test_context_parallel_kv_needs_a_tp_group_of_at_least_two():
    (CP, _REPL, MP, PL, RES, DP, EP, TP) = _cp_imports()
    with pytest.raises(ParallelDeclarationError, match="needs a tp attention group"):
        MP(DP, RES, 1, kv_shard=CP)
    with pytest.raises(ParallelDeclarationError, match="at least 2 ranks"):
        MP(TP, RES, 1, kv_shard=CP)


def test_the_moe_slot_carries_no_kv_ownership():
    """A tp MoE slot (MoE tensor parallel) passes the module-level check, so
    the phase layout is what refuses KV ownership on a module that has none."""
    (CP, _REPL, MP, PL, RES, DP, EP, TP) = _cp_imports()
    with pytest.raises(ParallelDeclarationError, match="moe carries no KV"):
        PL(PHASE_DECODE, MP(TP, RES, 8), MP(TP, RES, 8, kv_shard=CP), 8)


def test_an_undeclared_context_parallel_decode_is_refused_by_name():
    """A family whose table does not admit context-parallel KV must refuse it,
    not serve it: the default kv_shards is replicated-only."""
    (CP, _REPL, MP, PL, RES, DP, EP, TP) = _cp_imports()
    from batchgen.contracts.parallel_declaration import (
        UnsupportedLayoutError,
        check_layout_supported,
        replicated_prefill_world_ep_decode,
        replicated_prefill_world_ep_decode_layout,
        ServerLayout,
    )

    table = replicated_prefill_world_ep_decode()
    plain = replicated_prefill_world_ep_decode_layout(8, decode_moe_fully_resident=True)
    check_layout_supported("Family", table, plain)  # the declared one passes
    cp_decode = PL(
        PHASE_DECODE, MP(TP, RES, 8, kv_shard=CP), plain.decode.moe, 8
    )
    with pytest.raises(UnsupportedLayoutError, match="is not implemented for Family"):
        check_layout_supported("Family", table, ServerLayout(plain.prefill, cp_decode))


def test_a_table_can_admit_both_kv_ownerships():
    (CP, REPL, MP, PL, RES, DP, EP, TP) = _cp_imports()
    from batchgen.contracts.parallel_declaration import (
        GROUP_DIVISOR,
        GROUP_WORLD,
        LayoutSupport,
        ModuleSupport,
    )

    entry = LayoutSupport(
        ModuleSupport(TP, (RES,), GROUP_DIVISOR, kv_shards=(REPL, CP)),
        ModuleSupport(EP, (RES,), GROUP_WORLD),
    )
    assert "+kv(replicated|context_parallel)" in entry.render()
    for kv in (REPL, CP):
        layout = PL(PHASE_DECODE, MP(TP, RES, 8, kv_shard=kv), MP(EP, RES, 8), 8)
        assert entry.admits(layout)
