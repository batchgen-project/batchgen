"""Keep HY4 code and fixtures independent of other model packages."""

import ast
from importlib.util import resolve_name
from pathlib import Path

import batchgen.models.hy.hy_v4 as hy_v4


def test_no_sibling_model_imports():
    package = Path(hy_v4.__file__).parent
    models = package.parents[1]
    # Shared model infrastructure lives in top-level modules and wrappers.
    shared = {p.stem for p in models.glob("*.py")} | {"wrappers"}
    for root, namespace in (
        (package, hy_v4.__name__),
        (Path(__file__).parent, __package__),
    ):
        for path in root.rglob("*.py"):
            parent = ".".join((namespace, *path.relative_to(root).parent.parts))
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom):
                    module = resolve_name(
                        "." * node.level + (node.module or ""), parent
                    )
                    names = [f"{module}.{item.name}" for item in node.names]
                elif isinstance(node, ast.Import):
                    names = [item.name for item in node.names]
                else:
                    continue
                for name in names:
                    if not name.startswith("batchgen.models."):
                        continue
                    if name == hy_v4.__name__ or name.startswith(
                        hy_v4.__name__ + "."
                    ):
                        continue
                    # Parent family package registration helpers (batchgen.models.hy.<symbol>)
                    # are allowed; sibling model subpackages (e.g. hy_v4_flash) are forbidden.
                    parts = name.split(".")
                    if len(parts) == 4 and parts[2] == "hy" and parts[3] != "hy_v4_flash":
                        continue
                    assert parts[2] in shared, (
                        f"{path}:{node.lineno} imports {name}"
                    )
