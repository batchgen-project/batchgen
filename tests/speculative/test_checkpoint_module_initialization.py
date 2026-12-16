"""Checkpoint-owned heads retain their shapes under the serving init policy."""

import pytest
import torch

from batchgen.worker.engine.composition_root import create_spec_algorithm
from batchgen.speculative.algorithms.common import strict_load
from batchgen.runtime.utils import config_torch_module_initializer, preserve_module_shapes
from tests.speculative.test_stage5_algorithms import NAMES, build


def install_server_initializer(monkeypatch):
    # Restore every class attribute touched by the real process-wide installer.
    modules = {m for m in torch.nn.modules.__dict__.values()
               if isinstance(m, type) and issubclass(m, torch.nn.Module)}
    for module in modules:
        for name in ("__init__", "reset_parameters", "_old_init", "_old_reset_parameters"):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, getattr(module, name))
            elif name.startswith("_old_"):
                monkeypatch.setattr(module, name, None, raising=False)
    config_torch_module_initializer()


@pytest.mark.parametrize("name", NAMES)
def test_all_owned_heads_load_under_server_initializer(monkeypatch, name):
    source, engine = build(name, dtype=torch.bfloat16)
    state = source.head.state_dict()
    install_server_initializer(monkeypatch)
    assert torch.nn.Linear(3, 4).weight.shape == (1,)
    algorithm = create_spec_algorithm(name, cfg=source.cfg)
    algorithm.load(engine, cfg={"state_dict": state})
    for key, tensor in algorithm.head.state_dict().items():
        torch.testing.assert_close(tensor, state[key], rtol=0, atol=0)
    if name == "mtp":
        assert algorithm.head.decoder is engine.mtp_decoder
    assert torch.nn.Linear(3, 4).weight.shape == (1,)


def test_shape_scope_nests_and_restores_on_failure(monkeypatch):
    from contextvars import Context

    install_server_initializer(monkeypatch)
    with pytest.raises(RuntimeError, match="construction failed"):
        with preserve_module_shapes():
            assert torch.nn.Linear(3, 4).weight.shape == (4, 3)
            # An unrelated context still constructs host-weight placeholders.
            assert Context().run(lambda: torch.nn.Linear(3, 4).weight.shape) == (1,)
            with preserve_module_shapes():
                assert torch.nn.Linear(3, 4).weight.shape == (4, 3)
            assert torch.nn.Linear(3, 4).weight.shape == (4, 3)
            raise RuntimeError("construction failed")
    assert torch.nn.Linear(3, 4).weight.shape == (1,)


@pytest.mark.parametrize("shape,dtype", [((4,), torch.float32), ((2, 3), torch.float64)])
def test_strict_load_reports_actual_and_expected_metadata(shape, dtype):
    module = torch.nn.Linear(3, 2, bias=False)
    with pytest.raises(ValueError) as error:
        strict_load(module, {"weight": torch.zeros(shape, dtype=dtype)})
    assert str(error.value) == (
        "checkpoint shape/dtype mismatch for weight: "
        f"got shape={shape} dtype={dtype}, expected shape=(2, 3) dtype=torch.float32"
    )


def test_dfly_rejects_unsupported_precision_with_metadata():
    source, engine = build("dfly", dtype=torch.bfloat16)
    state = source.head.state_dict()
    name = "layers.4.mlp.gate_proj.weight"
    state[name] = state[name].half()
    algorithm = create_spec_algorithm("dfly", cfg=source.cfg)
    with pytest.raises(ValueError) as error:
        algorithm.load(engine, cfg={"state_dict": state})
    assert str(error.value) == (
        f"checkpoint shape/dtype mismatch for {name}: "
        "got shape=(16, 8) dtype=torch.float16, "
        "expected shape=(16, 8) dtype=torch.bfloat16"
    )
