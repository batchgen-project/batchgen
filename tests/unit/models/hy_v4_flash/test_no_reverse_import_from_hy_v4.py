"""Keep HY4 variants independent during model discovery."""

import ast
from pathlib import Path
import subprocess
import sys


def test_no_reverse_import_from_hy_v4():
    package = Path(__file__).resolve().parents[4] / "batchgen/models/hy/hy_v4"
    files = sorted(package.rglob("*.py"))
    assert files, package
    violations = []
    for path in files:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        if "hy_v4_flash" in source or "hyv4flash" in ast.dump(tree).lower().replace("_", ""):
            violations.append(path.relative_to(package))
    assert not violations, violations


def test_hy4_registry_discovery():
    # Start fresh so test collection cannot pre-register either variant.
    subprocess.run([sys.executable, __file__], check=True)


if __name__ == "__main__":
    import importlib

    importlib.import_module("batchgen.models")
    from batchgen.config.model_registry import get_registered_models

    registry = get_registered_models()

    from batchgen.models.get_initializer import get_initializer
    from batchgen.models.get_parallel_strategy_manager import get_parallel_strategy_manager
    from batchgen.models.hy.hy_v4 import HyV4Config
    from batchgen.models.hy.hy_v4_flash import HyV4FlashConfig
    from batchgen.models.hy.hy_v4.hy_v4_initializer import HyV4Initializer
    from batchgen.models.hy.hy_v4_flash.hy_v4_flash_initializer import HyV4FlashInitializer
    from batchgen.models.hy.hy_v4.Parallel_Strategy_Manager import HyV4ParallelStrategyManager
    from batchgen.models.hy.hy_v4_flash.Parallel_Strategy_Manager import HyV4FlashParallelStrategyManager

    assert registry["hy_v4_vl"] is HyV4Config
    assert registry["hy_v4_flash"] is HyV4FlashConfig
    assert get_initializer("tencent/Hy4") is HyV4Initializer
    assert get_initializer("tencent/Hy4-flash") is HyV4FlashInitializer
    assert get_parallel_strategy_manager("tencent/Hy4") is HyV4ParallelStrategyManager
    assert get_parallel_strategy_manager("tencent/Hy4-flash") is HyV4FlashParallelStrategyManager
