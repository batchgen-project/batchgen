"""Exercise kernel-wheel checks before the engine is installed or CUDA is available."""

import ast
from pathlib import Path
import runpy
import site
import sys
from types import ModuleType

import pytest

from batchgen.runtime.kernel_compat import MIN_KERNELS_VERSION, check_kernels_version

ROOT = Path(__file__).resolve().parents[2]
SOURCE = runpy.run_path(str(ROOT / "batchgen_kernels" / "_version.py"))
CURRENT = SOURCE["version_info"]


def _wheel(monkeypatch, version):
    package = ModuleType("batchgen_kernels")
    package.__file__ = str(Path(site.getsitepackages()[0]) / "batchgen_kernels" / "__init__.py")
    if version is not None:
        package.version_info = version
        package.__version__ = ".".join(map(str, version))
    monkeypatch.setitem(sys.modules, package.__name__, package)


def test_checkout_satisfies_engine_and_includes_relocated_triton_api(monkeypatch):
    assert CURRENT >= MIN_KERNELS_VERSION >= (0, 7, 2)
    assert SOURCE["__version__"] == ".".join(map(str, CURRENT))
    _wheel(monkeypatch, CURRENT)
    check_kernels_version()


@pytest.mark.parametrize("version", [(0, 6, 2), (0, 7, 0), (0, 7, 1), None])
def test_old_or_unversioned_wheel_is_refused(monkeypatch, version):
    _wheel(monkeypatch, version)
    with pytest.raises(RuntimeError, match="requires batchgen_kernels|no version_info"):
        check_kernels_version()


def test_installer_checks_version_even_with_all_extensions(monkeypatch):
    # Execute the real neutral-directory probe without running pip or a GPU build.
    script = (ROOT / "scripts" / "install_deps.sh").read_text()
    probe = script.split("batchgen_kernels_contract_ok() {", 1)[1]
    code = probe.split("<<'PY'", 1)[1].partition("\n")[2].split("\nPY\n", 1)[0]
    monkeypatch.setattr(sys, "argv", ["-", str(ROOT)])
    preflight = ast.parse((ROOT / "batchgen" / "runtime" / "runtime_preflight.py").read_text())
    for node in ast.walk(preflight):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value.startswith("batchgen_kernels.") and "._C_" in node.value:
                monkeypatch.setitem(sys.modules, node.value, ModuleType(node.value))

    _wheel(monkeypatch, (0, 7, 1))
    with pytest.raises(RuntimeError, match="requires batchgen_kernels"):
        exec(code, {})
    _wheel(monkeypatch, CURRENT)
    exec(code, {})
