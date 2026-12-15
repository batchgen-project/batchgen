"""Shared CPU stand-ins for ``tests/unit``.

The Wave 1-4 engine migration imports the real ``batchgen.worker`` engines
directly instead of lifting methods out of the AST, so the import chain now
reaches ``batchgen.kv_cache`` (Triton kernels at import time) and
``batchgen.runtime.native_loader`` (UCX preflight + AOT ``core_engine``). On a
CPU-only box without those runtimes the stand-ins below keep the imports
loadable; no kernel body and no native call ever runs in a unit test.

Both installs are no-ops when the real runtime is importable, so CI with the
full GPU stack imports the genuine modules.
"""

from __future__ import annotations

import sys
import types

from tests.triton_cpu_stub import install_triton_cpu_stub

install_triton_cpu_stub()


def _install_native_loader_stub() -> None:
    try:
        from batchgen.runtime.native_loader import core_engine  # noqa: F401

        return
    except Exception:
        pass
    stub = types.ModuleType("batchgen.runtime.native_loader")
    stub.core_engine = types.SimpleNamespace()
    stub.__batchgen_cpu_stub__ = True
    sys.modules["batchgen.runtime.native_loader"] = stub


_install_native_loader_stub()
