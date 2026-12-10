"""The installed FA2 backend must include the unsplit graph padding-mask fix."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from packaging.requirements import Requirement

from batchgen import runtime_preflight
from batchgen.other_kernels import flashinfer_plan
from batchgen.kernel_compat import check_flashinfer_version


@pytest.mark.parametrize("version", [None, "unknown", "0.5.3", "0.6.18",
                                     "0.7.0", "0.7.0.post1", "0.7.1rc1"])
def test_unfixed_backend_is_rejected_before_plan_allocation(monkeypatch, version):
    def unexpected(*args, **kwargs):
        pytest.fail("an unsafe FlashInfer runtime must fail before allocating or launching")

    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(__version__=version))
    monkeypatch.setattr(flashinfer_plan, "workspace", unexpected)
    monkeypatch.setattr(torch.cuda, "_lazy_init", unexpected)
    with pytest.raises(RuntimeError, match="FlashInfer"):
        flashinfer_plan.prepare_paged(
            torch.arange(4, dtype=torch.int32), torch.zeros(3, 2, dtype=torch.int32),
            torch.ones(3, dtype=torch.int32), page_size=64, num_q_heads=64,
            num_kv_heads=8, head_dim=64, dtype=torch.bfloat16, device="cpu",
            fixed_schedule=True,
        )


@pytest.mark.parametrize("version", ["0.7.1", "0.7.1+cu130", "0.7.6.post1"])
def test_fixed_backend_is_accepted(version):
    check_flashinfer_version(SimpleNamespace(__version__=version))


def test_package_requirement_selects_fixed_kernel_release():
    requirements = Path(__file__).resolve().parents[2] / "requirements.txt"
    requirement = next(Requirement(line) for line in requirements.read_text().splitlines()
                       if line.startswith("flashinfer-python"))
    assert "0.7.1" in requirement.specifier
    assert "0.7.0.post1" not in requirement.specifier


def test_server_rejects_shadowed_old_runtime_before_core_or_workers(monkeypatch):
    # Inspect the imported module, not unrelated dist-info in another install.
    monkeypatch.setattr(runtime_preflight.importlib.metadata, "version", lambda _: "0.7.6")
    monkeypatch.setattr(runtime_preflight, "_check_torch", lambda: None)
    monkeypatch.setattr(runtime_preflight, "_resolve_model_type", lambda _: "gpt_oss")
    monkeypatch.setattr(runtime_preflight, "_detect_runtime_capability", lambda: ((10, 3), 1))
    monkeypatch.setattr(runtime_preflight, "_check_tokenizer", lambda _: None)
    imports = []

    def import_module(name, *, origin=None):
        imports.append(name)
        return SimpleNamespace(__version__="0.7.0.post1")

    monkeypatch.setattr(runtime_preflight, "_import_required", import_module)
    with pytest.raises(runtime_preflight.RuntimePreflightError, match="FlashInfer >= 0.7.1"):
        runtime_preflight.run_runtime_preflight(SimpleNamespace(model="openai/gpt-oss-120b"))
    assert imports == ["flashinfer"]
