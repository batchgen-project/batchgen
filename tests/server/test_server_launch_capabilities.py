"""Unit tests for model-declared host weight budgets and launch capabilities."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from batchgen.worker.engine.composition_root import (
    get_declared_host_weight_budgets,
    get_model_launch_capabilities,
)

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def pu():
    # Load process_utils by file path: batchgen.server.__init__ eagerly imports the GPU stack.
    spec = importlib.util.spec_from_file_location(
        "_test_process_utils_budgets",
        ROOT / "batchgen" / "server" / "process_utils.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_process_utils_uses_model_layer_declared_budgets(pu) -> None:
    declared = get_declared_host_weight_budgets()
    assert pu.MODEL_BYTE_SIZES is declared
    assert pu.get_model_byte_size("zai-org/GLM-5.2-FP8") == 760 * 1024**3
    assert pu.get_model_byte_size("openai/gpt-oss-120b") == 70 * 1024**3
    assert pu.get_model_byte_size("/data/GLM-5.2-FP8") == 760 * 1024**3
    with pytest.raises(pu.UnknownModelByteSizeError):
        pu.get_model_byte_size("unknown-org/unregistered-model")


def test_shared_runtime_qualification_requires_exact_release_id() -> None:
    exact = get_model_launch_capabilities("openai/gpt-oss-120b")
    assert exact.supports_shared_runtime is True

    # Local path or variant alias must NOT widen shared-mode qualification!
    for alias in (
        "/data/gpt-oss-120b",
        "openai/gpt-oss-120b-Instruct",
        "zai-org/GLM-5.2-FP8",
        "moonshotai/Kimi-K3",
    ):
        caps = get_model_launch_capabilities(alias)
        assert caps.supports_shared_runtime is False, f"{alias} must not qualify for shared runtime"


def test_distributed_weight_store_capabilities_match_registered_k3_family() -> None:
    for m in ("moonshotai/Kimi-K3", "moonshotai/Kimi-K3.1-Pro"):
        caps = get_model_launch_capabilities(m)
        assert caps.supports_distributed_weight_store is True
        assert caps.distributed_weight_node_counts == (2, 4)
        assert caps.default_multi_node_distributed_weights is True

    for m in (
        "moonshotai/Kimi-Linear-48B-A3B-Instruct",
        "zai-org/GLM-5.2-FP8",
        "someorg/kimi-k3-unregistered",
    ):
        caps = get_model_launch_capabilities(m)
        assert caps.supports_distributed_weight_store is False
        assert caps.default_multi_node_distributed_weights is False
