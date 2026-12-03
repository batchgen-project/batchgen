"""Source guard: track direct ``AttnWrapperBase.<phase_state_field>`` reads in models.

Phase E1 M2 migrates each model family from reading global class attributes on
``AttnWrapperBase`` (e.g. ``AttnWrapperBase.cache_seqlens``) to reading the
structured ``ModelPhaseState`` object (``self.phase_state.<field>`` or
``AttnWrapperBase.current_phase_state().<field>``).

This ratchet pins exact per-family read counts. Counts may only shrink as each
family migrates; adding a new direct class-attribute read fails immediately.
"""

from __future__ import annotations

import ast
import importlib.util
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
MODELS_DIR = REPO / "batchgen" / "models"
PHASE_STATE_PATH = MODELS_DIR / "wrappers" / "phase_state.py"

# Exact per-family counts of direct AttnWrapperBase.<PHASE_STATE_FIELD> and
# getattr(AttnWrapperBase, "<PHASE_STATE_FIELD>", ...) reads.
# Shrinks to {} as M2 migrates each family (gpt_oss -> glm5 -> kimi_linear ->
# kimi_k25 -> deepseekv3 -> deepseekv4_flash -> minimax).
KNOWN_FAMILY_READ_COUNTS = {
    "deepseek/deepseekv3": 9,
    "deepseek/deepseekv4_flash": 7,
    "glm/glm5": 34,
    "minimax/minimax_m25": 4,
    "moonshotai/kimi_k25": 15,
    "moonshotai/kimi_linear": 85,
    "openai/gpt_oss_120b": 30,
}


def _phase_state_fields() -> frozenset:
    spec = importlib.util.spec_from_file_location(
        "_model_phase_state_reads_probe", PHASE_STATE_PATH
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.PHASE_STATE_FIELDS


def _is_getattr_phase_read(node: ast.AST, fields: frozenset) -> bool:
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "getattr"
        and len(node.args) >= 2
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id in ("AttnWrapperBase", "Attn_Wrapper")
    ):
        return False
    arg1 = node.args[1]
    return isinstance(arg1, ast.Constant) and isinstance(arg1.value, str) and arg1.value in fields


def _count_direct_reads() -> dict:
    fields = _phase_state_fields()
    counts: dict[str, int] = {}
    for path in sorted(MODELS_DIR.rglob("*.py")):
        if path.name in ("phase_state.py", "attention.py"):
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        hits = [
            node
            for node in ast.walk(tree)
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in ("AttnWrapperBase", "Attn_Wrapper")
                and node.attr in fields
            )
            or _is_getattr_phase_read(node, fields)
        ]
        if hits:
            rel = path.relative_to(MODELS_DIR)
            family = "/".join(rel.parts[:2])
            counts[family] = counts.get(family, 0) + len(hits)
    return counts


def test_model_direct_phase_state_class_reads_only_shrink():
    assert _count_direct_reads() == KNOWN_FAMILY_READ_COUNTS


def test_non_model_direct_phase_state_class_reads_are_zero():
    """No file under batchgen/ outside batchgen/models/ reads PHASE_STATE_FIELDS
    directly off AttnWrapperBase / Attn_Wrapper / _AWB (attr or getattr)."""
    fields = _phase_state_fields()
    offenders = []
    batchgen_dir = REPO / "batchgen"
    for path in sorted(batchgen_dir.rglob("*.py")):
        rel = path.relative_to(REPO)
        if str(rel).startswith("batchgen/models/"):
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in ("AttnWrapperBase", "Attn_Wrapper", "_AWB")
                and node.attr in fields
            ):
                offenders.append(f"{rel}:{node.lineno} {node.value.id}.{node.attr}")
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "getattr"
                and len(node.args) >= 2
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id in ("AttnWrapperBase", "Attn_Wrapper", "_AWB")
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value in fields
            ):
                offenders.append(
                    f"{rel}:{node.lineno} getattr({node.args[0].id}, {node.args[1].value!r})"
                )
    assert not offenders, (
        "Non-model modules must read ModelPhaseState via "
        "AttnWrapperBase.current_phase_state(), not class attributes:\n"
        + "\n".join(offenders)
    )
