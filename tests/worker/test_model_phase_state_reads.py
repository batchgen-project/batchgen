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
KNOWN_FAMILY_READ_COUNTS = {}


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


def test_attn_wrapper_subclasses_do_not_read_phase_state_via_self_or_cls():
    """Subclasses of AttnWrapperBase must read phase state via self.phase_state
    or AttnWrapperBase.current_phase_state(), never via inherited class attrs."""
    fields = _phase_state_fields()
    offenders = []
    for path in sorted((REPO / "batchgen").rglob("*.py")):
        if path.name == "phase_state.py":
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
            bases = [ast.unparse(b) for b in cls.bases]
            if not any("AttnWrapper" in b for b in bases) and cls.name != "AttnWrapperBase":
                continue
            for node in ast.walk(cls):
                if (
                    isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name)
                    and node.value.id in ("self", "cls")
                    and node.attr in fields
                ):
                    if cls.name == "GptOssAttnWrapper" and node.attr == "scale":
                        continue
                    rel = path.relative_to(REPO)
                    offenders.append(
                        f"{rel}:{node.lineno} {cls.name}.{node.value.id}.{node.attr}"
                    )
    assert not offenders, (
        "AttnWrapper subclasses must use self.phase_state.<field>, not inherited "
        "class attributes:\n" + "\n".join(offenders)
    )


def test_attn_wrapper_base_defines_no_phase_state_class_attrs_and_bind_does_not_dual_write():
    """M3: AttnWrapperBase defines zero PHASE_STATE_FIELDS class attributes,
    and phase_state.bind_* writes only to ModelPhaseState (no class-attr dual write)."""
    from batchgen.models.wrappers import phase_state
    from batchgen.models.wrappers.attention import AttnWrapperBase

    fields = _phase_state_fields()
    declared = sorted(fields.intersection(AttnWrapperBase.__dict__.keys()))
    assert not declared, (
        f"AttnWrapperBase still declares retired phase-state class attrs: {declared}"
    )

    prev = AttnWrapperBase.current_phase_state().max_seqlen
    try:
        phase_state.bind_step(AttnWrapperBase, max_seqlen=42)
        assert AttnWrapperBase.current_phase_state().max_seqlen == 42
        assert "max_seqlen" not in AttnWrapperBase.__dict__
    finally:
        phase_state.bind_step(AttnWrapperBase, max_seqlen=prev)
