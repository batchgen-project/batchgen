"""K5 counter-examples, one per registered model family.

For every family ``get_parallel_strategy_manager`` can return, the start-up
check must refuse, naming the family, (a) a layout outside the family's
declared ``SUPPORTED_LAYOUTS`` and (b) the same family with no table at all.

The family list is read from the registry's own source, and each table is
RESOLVED (never grepped for a constructor name): the
``SUPPORTED_LAYOUTS`` expression in the class body is evaluated against
``batchgen.contracts.parallel_declaration``, which is where every helper and constant a
table may use lives. Importing the managers instead would make the result
depend on the host (several import triton at module level, and another
test's triton stub turns that into a partial import), so the source
expression is the one resolution path; a table built any other way fails
here loudly.
"""

import ast
from pathlib import Path

import pytest

from batchgen.contracts import parallel_declaration as pd

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "batchgen" / "models" / "get_parallel_strategy_manager.py"


def _registered_families():
    tree = ast.parse(REGISTRY.read_text())
    fn = next(n for n in tree.body
              if isinstance(n, ast.FunctionDef) and n.name == "get_parallel_strategy_manager")
    found = []
    for node in ast.walk(fn):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(
            "batchgen.models."
        ):
            for alias in node.names:
                found.append((node.module, alias.name))
    return found


FAMILIES = _registered_families()


def test_the_registry_lists_every_family_it_can_return():
    assert len(FAMILIES) == len(set(FAMILIES)) >= 7
    assert ("batchgen.models.moonshotai.kimi_linear.Parallel_Strategy_Manager",
            "KimiLinearParallelStrategyManager") in FAMILIES
    assert ("batchgen.models.glm.glm5.Parallel_Strategy_Manager",
            "GLM5ParallelStrategyManager") in FAMILIES


def _declared_table(module, class_name):
    """The family's SUPPORTED_LAYOUTS, resolved from its class body's
    expression."""
    path = ROOT / Path(*module.split(".")).with_suffix(".py")
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    value = next(
        node.value for node in cls.body
        if isinstance(node, ast.Assign)
        and any(getattr(t, "id", None) == "SUPPORTED_LAYOUTS" for t in node.targets)
    )
    ns = dict(vars(pd))
    referenced = {n.id for n in ast.walk(value) if isinstance(n, ast.Name)}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in referenced:
            exec(compile(ast.Module([node], []), str(path), "exec"), ns)
    expression = ast.Expression(body=value)
    return eval(compile(expression, str(path), "eval"), ns)


def _context_parallel_layout(world_size=8):
    """A layout no family implements: TP8 decode attention with its KV
    sharded by context parallel together with a streamed decode MoE (a
    second-wave cell), otherwise the common replicated plan."""
    base = pd.replicated_prefill_world_ep_decode_layout(
        world_size, decode_moe_fully_resident=True)
    cp_attention = pd.ModuleParallelism(
        pd.SCHEME_TP, pd.RESIDENCY_RESIDENT, group_size=world_size,
        kv_shard=pd.KV_CONTEXT_PARALLEL,
    )
    streamed_moe = pd.ModuleParallelism(pd.SCHEME_DP, pd.RESIDENCY_STREAMED)
    return pd.ServerLayout(
        prefill=base.prefill,
        decode=pd.PhaseLayout(pd.PHASE_DECODE, cp_attention, streamed_moe, world_size),
    )


@pytest.mark.parametrize("module, class_name", FAMILIES,
                         ids=[name for _, name in FAMILIES])
def test_each_family_refuses_an_unimplemented_layout_by_name(module, class_name):
    table = _declared_table(module, class_name)
    family = type(class_name, (), {"SUPPORTED_LAYOUTS": table})
    with pytest.raises(pd.UnsupportedLayoutError, match=class_name):
        pd.check_planned_server_layout(family, _context_parallel_layout(), 8)


@pytest.mark.parametrize("module, class_name", FAMILIES,
                         ids=[name for _, name in FAMILIES])
def test_each_family_without_its_table_cannot_start(module, class_name):
    undeclared = type(class_name, (), {})
    with pytest.raises(pd.ParallelDeclarationError,
                       match=f"{class_name} declares no SUPPORTED_LAYOUTS"):
        pd.check_planned_server_layout(
            undeclared,
            pd.replicated_prefill_world_ep_decode_layout(8, decode_moe_fully_resident=True),
            8,
        )
