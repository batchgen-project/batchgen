"""Package-wide AST checks for writes through worker state handles."""

from __future__ import annotations

import ast
from collections import defaultdict
from functools import cache
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parents[2] / "batchgen"
_HANDLES = {
    "DecodeRuntimeState": {"decode_state"},
    "PrefillRuntimeState": {"prefill_state"},
    "GraphRuntime": {"graph", "graph_state", "graph_runtime"},
    "WeightPasses": {"weight_passes"},
}
_MUTATORS = {
    "add",
    "append",
    "clear",
    "discard",
    "extend",
    "pop",
    "remove",
    "setdefault",
    "update",
}


def _name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _writes(nodes):
    for node in nodes:
        if isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(
            node.ctx, (ast.Store, ast.Del)
        ):
            # Includes augmented, annotated and destructuring assignments.
            target = node
            while isinstance(target, ast.Subscript):
                target = target.value
            if isinstance(target, ast.Attribute):
                yield node, target.value, target.attr
        elif isinstance(node, ast.Call):
            if _name(node.func) in {"setattr", "delattr"} and len(node.args) >= 2:
                obj, key = node.args[:2]
                yield (
                    node,
                    obj,
                    key.value if isinstance(key, ast.Constant) else None,
                )
            elif isinstance(node.func, ast.Attribute) and node.func.attr in _MUTATORS:
                target = node.func.value
                if isinstance(target, ast.Attribute):
                    yield node, target.value, target.attr


@cache
def _external_writes():
    # Parse once for all four owners. Model layers also have fields such as
    # cuda_graph_manager, so check the receiver as well as the field name.
    handles = {name: owner for owner, names in _HANDLES.items() for name in names}
    handles.update({owner: owner for owner in _HANDLES})
    writes = {owner: [] for owner in _HANDLES}
    for path in sorted(_PACKAGE.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        if not any(handle in source for handle in handles):
            continue
        relative = path.relative_to(_PACKAGE).as_posix()
        nodes = list(ast.walk(ast.parse(source, filename=str(path))))
        # One local name (e.g. state) may stand for different owners in
        # different functions. Never let a later binding mask a write.
        aliases = defaultdict(set)
        for handle, owner in handles.items():
            aliases[handle].add(owner)
        for node in nodes:
            if isinstance(node, ast.arg) and _name(node.annotation) in _HANDLES:
                aliases[node.arg.lstrip("_")].add(_name(node.annotation))
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                value = node.value
                binding = _name(value.func if isinstance(value, ast.Call) else value).lstrip("_")
                if binding in aliases:
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for target in targets:
                        if isinstance(target, ast.Name):
                            aliases[target.id.lstrip("_")].update(aliases[binding])
        for node, receiver, field in _writes(nodes):
            for owner in aliases.get(_name(receiver).lstrip("_"), ()):
                writes[owner].append((relative, node.lineno, field, ast.unparse(node)))
    return writes


def assert_single_writer(owner, fields, *, exempt=()):
    violations = [
        f"{path}:{line}: {expr}"
        for path, line, field, expr in _external_writes()[owner.__name__]
        if path not in exempt and (field is None or field in fields)
    ]
    assert not violations, f"Use {owner.__name__} mutators:\n" + "\n".join(violations)
