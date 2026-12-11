"""Unit tests covering Wave 1D state owners and standalone WeightPasses."""

from __future__ import annotations

import ast
import logging
import threading
import time
from pathlib import Path
from typing import Any, Optional

import pytest

from batchgen.worker import phase_runtime, rank_sync_engine, weight_passes, worker_lifecycle_engine
from batchgen.worker.phase_runtime import PhaseRuntime
from batchgen.worker.rank_sync_engine import RankSyncEngine
from batchgen.worker.weight_passes import WeightPasses, _WeightPasses
from batchgen.worker.worker_lifecycle_engine import WorkerLifecycleEngine

ROOT = Path(__file__).resolve().parents[2]
REPLICA_ENGINE_PATH = ROOT / "batchgen" / "worker" / "replica_transport_engine.py"


def _load_cross_node_transport() -> tuple[dict, type]:
    """Lift MODULE_CONTRACT and CrossNodeTransport from source without native imports."""
    tree = ast.parse(
        REPLICA_ENGINE_PATH.read_text(encoding="utf-8"),
        filename=str(REPLICA_ENGINE_PATH),
    )
    contract = None
    cls_node = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "MODULE_CONTRACT" for t in node.targets
        ):
            contract = ast.literal_eval(node.value)
        elif isinstance(node, ast.ClassDef) and node.name == "CrossNodeTransport":
            cls_node = node
    assert contract is not None
    assert cls_node is not None
    namespace: dict[str, Any] = {
        "Any": Any,
        "Optional": Optional,
        "logging": logging,
        "threading": threading,
        "time": time,
    }
    mod = ast.Module(body=[cls_node], type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(REPLICA_ENGINE_PATH), "exec"), namespace)  # noqa: S102
    return contract, namespace["CrossNodeTransport"]


def test_phase_runtime_prefill_profile_and_lifecycle() -> None:
    runtime = PhaseRuntime()
    assert runtime.phase_prefill_profile is None
    assert "PhaseRuntime.phase_prefill_profile" in phase_runtime.MODULE_CONTRACT["owned_mutable_state"]

    profile = {"mode": "streamed"}
    runtime.update_phase_state(phase="prefill", phase_prefill_profile=profile)
    assert runtime.phase == "prefill"
    assert runtime.phase_prefill_profile is profile

    ctx = object()
    assert runtime.enter_decode_phase(ctx, rank=0) is ctx
    assert runtime.held_decode_phase_context is ctx
    runtime.exit_decode_phase()
    assert runtime.held_decode_phase_context is None


def test_rank_sync_engine_cohort_shutdown_observed_mutators() -> None:
    assert (
        "RankSyncEngine._cohort_shutdown_observed"
        in rank_sync_engine.MODULE_CONTRACT["owned_mutable_state"]
    )
    engine = RankSyncEngine()
    assert engine._cohort_shutdown_observed is False
    assert engine.cohort_shutdown_observed is False

    engine.mark_cohort_shutdown_observed()
    assert engine._cohort_shutdown_observed is True
    assert engine.cohort_shutdown_observed is True

    engine.reset_cohort_shutdown_observed()
    assert engine._cohort_shutdown_observed is False
    assert engine.cohort_shutdown_observed is False


def test_cross_node_transport_owned_replica_state_mutators() -> None:
    contract, cross_node_transport_cls = _load_cross_node_transport()
    owned = set(contract["owned_mutable_state"])
    assert {
        "CrossNodeTransport.replica_block_cache",
        "CrossNodeTransport.replica_plan_installed",
        "CrossNodeTransport.weight_copy_task",
    }.issubset(owned)

    transport = cross_node_transport_cls()
    assert transport.replica_block_cache == {}
    assert transport.replica_plan_installed is False
    assert transport.weight_copy_task is None

    transport.set_replica_plan_installed(True)
    assert transport.replica_plan_installed is True
    transport.set_replica_plan_installed(False)
    assert transport.replica_plan_installed is False

    task = {"attention": ["layers.0.attn"]}
    transport.set_weight_copy_task(task)
    assert transport.weight_copy_task is task
    transport.set_weight_copy_task(None)
    assert transport.weight_copy_task is None

    transport.cache_replica_block((2, 4, 1), ("tensor", "memfd"))
    assert transport.replica_block_cache == {(2, 4, 1): ("tensor", "memfd")}

    replacement = {(4, 8, 2): ("tensor2", None)}
    transport.set_replica_block_cache(replacement)
    assert transport.replica_block_cache == replacement
    assert transport.replica_block_cache is not replacement

    transport.clear_replica_block_cache()
    assert transport.replica_block_cache == {}


def test_worker_lifecycle_engine_process_state_mutators() -> None:
    owned = set(worker_lifecycle_engine.MODULE_CONTRACT["owned_mutable_state"])
    assert {
        "WorkerLifecycleEngine._startup_probe",
        "WorkerLifecycleEngine._pre_readiness_startup_completed",
        "WorkerLifecycleEngine._core_initialized",
        "WorkerLifecycleEngine._shutdown_requested",
        "WorkerLifecycleEngine.server_config",
    }.issubset(owned)

    engine = WorkerLifecycleEngine()
    assert engine.startup_probe is None
    assert engine.pre_readiness_startup_completed is False
    assert engine.core_initialized is False
    assert engine.shutdown_requested is False
    assert engine.server_config is None

    probe = object()
    engine.set_startup_probe(probe)
    assert engine.startup_probe is probe
    assert engine._startup_probe is probe

    engine.mark_pre_readiness_startup_completed()
    assert engine.pre_readiness_startup_completed is True
    engine.reset_pre_readiness_startup_completed()
    assert engine.pre_readiness_startup_completed is False

    engine.mark_core_initialized()
    assert engine.core_initialized is True
    engine.reset_core_initialized()
    assert engine.core_initialized is False

    engine.request_shutdown()
    assert engine.shutdown_requested is True
    engine.set_shutdown_requested(False)
    assert engine.shutdown_requested is False
    engine.set_shutdown_requested(True)
    assert engine.shutdown_requested is True

    cfg = {"world_size": 8}
    engine.set_server_config(cfg)
    assert engine.server_config is cfg
    engine.set_server_config(None)
    assert engine.server_config is None


class _FakeCoreEngine:
    def __init__(self, *, installed: bool = True, stop_error: Optional[Exception] = None) -> None:
        self._installed = installed
        self._next_pass = 1
        self._stop_error = stop_error
        self.begun: list[tuple[int, bool]] = []
        self.ended: list[int] = []
        self.cancelled: list[int] = []
        self.stopped = 0
        self.aborted = 0

    def begin_weight_pass(self, *, produce_only: bool = False) -> int:
        if not self._installed:
            self.begun.append((0, produce_only))
            return 0
        pass_id = self._next_pass
        self._next_pass += 1
        self.begun.append((pass_id, produce_only))
        return pass_id

    def end_weight_pass(self, pass_id: int) -> dict[str, Any]:
        self.ended.append(pass_id)
        return {
            "pass": pass_id,
            "copied": {"attention": 2},
            "skipped": {"routed_expert": 1},
            "released_on_landing": {},
            "carried": 1 if pass_id in self.cancelled else 0,
        }

    def cancel_weight_pass(self, pass_id: int) -> None:
        self.cancelled.append(pass_id)

    def stop_h2d_worker(self) -> None:
        self.stopped += 1
        if self._stop_error is not None:
            raise self._stop_error

    def abort_weight_passes(self) -> dict[str, int]:
        self.aborted += 1
        return {"aborted": 1}


def test_weight_passes_contract_and_alias() -> None:
    assert WeightPasses is _WeightPasses
    contract = weight_passes.MODULE_CONTRACT
    assert contract["state_lifetime"] == "process"
    assert contract["allowed_collaborators"] == ()
    assert set(contract["owned_mutable_state"]) == {
        "WeightPasses._carried",
        "WeightPasses._carried_produce_only",
        "WeightPasses._current",
        "WeightPasses._phase",
        "WeightPasses.end_delay_s",
        "WeightPasses.totals",
    }


def test_weight_passes_carry_close_and_totals() -> None:
    core = _FakeCoreEngine()
    passes = WeightPasses(core, rank=0)

    with passes.scope("prefill") as active:
        assert active is passes
        passes.begin(carry=True)
        passes.end()
        passes.begin(carry=True)
        passes.end()

    # Pass 1 armed + carried 2; second begin took 2 and carried 3; scope exit cancelled 3.
    assert core.begun == [(1, False), (2, False), (3, False)]
    assert core.cancelled == [3]
    assert core.ended == [1, 2, 3]
    assert passes.totals["passes"] == 3
    assert passes.totals["copied"] == {"attention": 6}
    assert passes.totals["skipped"] == {"routed_expert": 3}
    assert passes.totals["carried"] == 1
    assert passes._phase is None
    assert passes._current is None
    assert passes._carried is None


def test_weight_passes_guards_and_uninstalled_pass_zero() -> None:
    core = _FakeCoreEngine(installed=False)
    passes = WeightPasses(core, rank=1)

    with pytest.raises(RuntimeError, match="outside a scope"):
        passes.begin()
    with pytest.raises(RuntimeError, match="no weight pass to end"):
        passes.end()

    with passes.scope("decode"):
        with pytest.raises(RuntimeError, match="opened inside"):
            with passes.scope("prefill"):
                pass
        passes.begin(carry=True)
        with pytest.raises(RuntimeError, match="was not ended"):
            passes.begin()
        passes.end()

    assert core.begun == [(0, False)]
    assert core.ended == []
    assert core.cancelled == []
    assert passes.totals["passes"] == 0


def test_weight_passes_produce_only_mismatch_and_abort_on_exception() -> None:
    core = _FakeCoreEngine(stop_error=RuntimeError("stop boom"))
    passes = WeightPasses(core, rank=2)

    with pytest.raises(ValueError, match="forward boom"):
        with passes.scope("prefill"):
            passes.begin(carry=True, produce_only=False)
            passes.end()
            with pytest.raises(RuntimeError, match="cannot begin as produce_only=True"):
                passes.begin(produce_only=True)
            raise ValueError("forward boom")

    assert core.stopped == 1
    assert core.aborted == 1
    assert passes._phase is None
    assert passes._current is None
    assert passes._carried is None


def test_weight_passes_end_delay_only_in_prefill(monkeypatch: pytest.MonkeyPatch) -> None:
    slept: list[float] = []
    monkeypatch.setattr(weight_passes.time, "sleep", lambda sec: slept.append(sec))

    core = _FakeCoreEngine()
    passes = WeightPasses(core, rank=0)
    passes.end_delay_s = 0.25

    with passes.scope("decode"):
        passes.begin()
        passes.end()
    assert slept == []

    with passes.scope("prefill"):
        passes.begin()
        passes.end()
    assert slept == [0.25]
