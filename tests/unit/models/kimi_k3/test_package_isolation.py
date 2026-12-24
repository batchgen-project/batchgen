# Copyright (c) 2025-2026 BatchGen Team
# Licensed under the Apache License, Version 2.0

"""Kimi prefill and startup must work without importing another model family."""

import ast
from pathlib import Path

import pytest

from batchgen.models.moonshotai.kimi_linear import triton_prewarm as warmup


@pytest.mark.parametrize("package", ["kimi_k3", "kimi_linear"])
def test_kimi_imports_are_self_contained(package):
    root = Path(warmup.__file__).parents[1] / package
    forbidden = {"hy_v4", "hy_v4_flash", "deepseekv41_flash", "glm5"}
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [alias.name for alias in node.names]
                if isinstance(node, ast.ImportFrom) and node.module:
                    names.append(node.module)
                for name in names:
                    assert forbidden.isdisjoint(name.split(".")), f"{path}:{node.lineno}: {name}"


def test_local_deepgemm_guard_reports_new_kernels_once(monkeypatch, tmp_path):
    monkeypatch.setenv("DG_JIT_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(warmup, "_deepgemm_baseline", None)
    monkeypatch.setattr(warmup, "_unarmed_reported", set())
    monkeypatch.setattr(warmup, "get_recorder", lambda: None)
    monkeypatch.setattr(warmup._core, "arm_at_readiness", lambda **kwargs: None)
    debug = {}
    monkeypatch.setattr(warmup, "_batch_debug", lambda: debug)
    events = []
    monkeypatch.setattr(warmup.post_readiness, "record",
                        lambda kind, where, count: events.append((kind, where, count)))
    check = warmup.check_late_deepgemm_compiles
    assert check(0, "startup") is None
    assert warmup._deepgemm_kernel_names() == frozenset()
    cache = tmp_path / "cache"
    old = cache / "kernel.index.a"
    old.mkdir(parents=True)
    warmup.arm_at_readiness(0)
    (cache / "kernel.incomplete").touch()
    (cache / "other").mkdir()
    assert check(0, "prefill") == ()
    old.rename(cache / "kernel.index.b")
    assert check(0, "prefill") == ("kernel.index.b",)
    assert check(0, "prefill") == ()
    debug[warmup.STRICT_DEBUG_KEY] = True
    (cache / "kernel.index.c").mkdir()
    with pytest.raises(warmup.LateDeepGemmCompileError, match="kernel.index.c"):
        check(0, "decode")
    assert events == [
        (warmup.post_readiness.DEEPGEMM_COMPILE, "prefill", 1),
        (warmup.post_readiness.DEEPGEMM_COMPILE, "decode", 1),
    ]
