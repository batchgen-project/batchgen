"""Removed scheduler settings fail before startup; exact budgets still propagate."""
import ast
import os
from dataclasses import MISSING, dataclass, fields
from pathlib import Path
from types import SimpleNamespace

import pytest

from batchgen.contracts.deprecation import (
    LEGACY_DECODE_OPTIONS,
    LegacyDecodeScheduleDeprecated,
    reject_legacy_decode_options,
)
from batchgen.sequence import SequenceEntry, configure_page_buffers
from batchgen.worker.prefill import PrefillSelectionRequest, compute_prefill_host_reservation
from tests.test_server_args import server_args_module


@pytest.mark.parametrize("name", LEGACY_DECODE_OPTIONS)
@pytest.mark.parametrize("value", [0, 1, 2, 32, False])
def test_removed_options_refused_even_when_zero_or_false(name, value):
    with pytest.raises(LegacyDecodeScheduleDeprecated, match=name.replace("_", "-")) as error:
        reject_legacy_decode_options(SimpleNamespace(**{name: value}))
    assert error.value.code == "legacy_decode_schedule_deprecated"


@pytest.mark.parametrize("name", LEGACY_DECODE_OPTIONS)
def test_cli_and_programmatic_server_settings_refused_before_runtime_identity(monkeypatch, name):
    def forbidden(*args, **kwargs):
        pytest.fail("removed options must fail before startup side effects")
    monkeypatch.setattr(server_args_module.RuntimeIdentity, "create", forbidden)
    with pytest.raises(LegacyDecodeScheduleDeprecated, match=name.replace("_", "-")):
        server_args_module.prepare_server_args([
            "--model", "test", "--host-kv-cache-size", "1", "--" + name.replace("_", "-"), "0",
        ])
    with pytest.raises(LegacyDecodeScheduleDeprecated):
        server_args_module.ServerArgs(model="test", **{name: 2})


@pytest.mark.parametrize("value", ["0", "1", "", "false", "true"])
def test_removed_sync_environment_refused_at_worker_startup(monkeypatch, value):
    namespace, cls, required = _worker_constructors()
    args = cls(**required)
    monkeypatch.setenv("BATCHGEN_SYNC_KV", value)
    with pytest.raises(LegacyDecodeScheduleDeprecated, match="BATCHGEN_SYNC_KV") as error:
        namespace["__init__"](object(), args)
    assert error.value.code == "legacy_decode_schedule_deprecated"


def test_default_worker_options_reach_process_claim_when_sync_environment_is_unset(monkeypatch):
    namespace, cls, required = _worker_constructors()
    monkeypatch.delenv("BATCHGEN_SYNC_KV", raising=False)
    calls = []

    class ReachedProcessClaim(Exception):
        pass

    def claim(worker):
        calls.append("claim")
        raise ReachedProcessClaim

    namespace.update(logging=SimpleNamespace(info=lambda *args: calls.append("log")),
                     claim_process_phase_state=claim)
    with pytest.raises(ReachedProcessClaim):
        namespace["__init__"](object(), cls(**required))
    assert calls == ["log", "claim"]


@pytest.mark.parametrize("name", LEGACY_DECODE_OPTIONS)
def test_mutated_server_options_are_revalidated(name):
    args = server_args_module.ServerArgs(model="test")
    setattr(args, name, 0)
    with pytest.raises(LegacyDecodeScheduleDeprecated, match=name.replace("_", "-")):
        server_args_module.validate_server_args(args)


@pytest.mark.parametrize("value", ["legacy", "2page", "per-step", ""])
def test_removed_schedule_selector_never_selects_a_schedule(value):
    with pytest.raises(LegacyDecodeScheduleDeprecated, match="--decode-schedule"):
        server_args_module.prepare_server_args([
            "--model", "test", "--host-kv-cache-size", "1", "--decode-schedule=" + value,
        ])


def test_unset_legacy_options_are_accepted():
    reject_legacy_decode_options(SimpleNamespace())
    reject_legacy_decode_options(SimpleNamespace(**dict.fromkeys(LEGACY_DECODE_OPTIONS)))


def test_old_python_configuration_entrypoint_is_not_a_noop():
    with pytest.raises(LegacyDecodeScheduleDeprecated, match="configure_page_buffers"):
        configure_page_buffers()


def test_exact_admission_has_no_ignored_internal_buffer_field():
    assert "initial_gpu_page_buffer" not in {f.name for f in fields(PrefillSelectionRequest)}
    with pytest.raises(TypeError, match="initial_gpu_page_buffer"):
        compute_prefill_host_reservation(prompt_length=63, kv_token_budget=1024,
                                        page_size=64, chunk_size=64, initial_gpu_page_buffer=2)


@pytest.mark.parametrize("page_size", [16, 32, 64, 128])
@pytest.mark.parametrize("width", [1, 2, 4, 16])
@pytest.mark.parametrize("reserve", [0, 1])
def test_prefill_and_initial_decode_share_exact_write_geometry(page_size, width, reserve):
    prompt, budget = page_size - 1, 8 * page_size
    entry = type("PageSequence", (SequenceEntry,), {"PAGE_SIZE": page_size})
    seq = entry("row", 0, prompt, budget - prompt)
    seq.current_context_length = prompt + 1
    pages, tokens = compute_prefill_host_reservation(
        prompt_length=prompt, kv_token_budget=budget, page_size=page_size, chunk_size=0,
        max_step_tokens=width, crossing_reserve_pages=reserve)
    expected = (min(prompt + 1 + width, budget) + page_size - 1) // page_size + reserve
    assert seq.get_gpu_pages_for_initial_load(max_step_tokens=width, crossing_reserve_pages=reserve) == pages == expected
    assert tokens == pages * page_size


def _worker_constructors():
    path = Path(__file__).resolve().parents[2] / "batchgen/worker/engine/batchgen_worker.py"
    tree = ast.parse(path.read_text())
    args_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BatchGenWorkerArgs")
    worker = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BatchGenWorker")
    init = next(n for n in worker.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    # Run the real constructors without GPU/lifecycle globals. Any startup
    # side effect before rejection fails the test instead of being mocked away.
    namespace = {"dataclass": dataclass, "__name__": __name__, "os": os}
    module = ast.Module([ast.ImportFrom("__future__", [ast.alias("annotations")], 0), args_node, init], [])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    cls = namespace["BatchGenWorkerArgs"]
    required = {f.name: None for f in fields(cls) if f.default is MISSING and f.default_factory is MISSING}
    return namespace, cls, required


@pytest.mark.parametrize("name", LEGACY_DECODE_OPTIONS)
@pytest.mark.parametrize("value", [0, False, ""])
def test_direct_worker_construction_refuses_removed_options_before_claiming_process(name, value):
    namespace, cls, required = _worker_constructors()
    with pytest.raises(LegacyDecodeScheduleDeprecated, match=name.replace("_", "-")):
        cls(**required, **{name: value})
    with pytest.raises(LegacyDecodeScheduleDeprecated, match=name.replace("_", "-")):
        namespace["__init__"](object(), SimpleNamespace(**{name: value}))
