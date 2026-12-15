"""One decode-phase context per decode wave (AS3.3).

The decode admission context is built exactly ONCE per decode phase, at
decode-phase entry in ``generate`` (after the wave's GPU KV pool init), held
for the whole phase, and dropped on every path out. ``PhaseRuntime`` is the
single-writer owner of the held context: ``enter_decode_phase`` pins the one
frozen snapshot, ``decode_phase_context`` returns the held context inside a
phase and builds a fresh frozen snapshot outside one — outside a phase every
context field is setup-stable, so a per-call build is correct there.

Covered here:

* executable, on the real ``PhaseRuntime``: a decode phase builds the context
  exactly once, every in-phase read returns THE held object, and a source
  field reassigned mid-phase does NOT leak into the held context (no silent
  rebuild);
* executable: the exit bracket drops the context, after which an out-of-phase
  read builds fresh; a nested entry raises by name; entering with no context
  is refused;
* executable: ``assert_gpu_kv_rebind_allowed`` — the guard on the one
  post-setup reassignment point of a context field — refuses a held
  decode-phase context, and ``KVCapacityEngine._bind_gpu_paged_kv_manager``
  (the real bind) writes the pool into ``KVCapacityState`` and the core
  engine once the guard passes;
* source-level on the kept orchestrator ``generate``: each decode wave enters
  the bracket once, after ``prepare_decode_wave_model_and_kv`` (which runs
  ``_init_gpu_kv_with_actual_size``), and the whole remainder of the wave
  sits in a ``try`` whose ``finally`` is exactly the exit bracket (so
  completion break, cohort-shutdown break, watermark break, loop-back and
  exceptions all drop it);
* source-level: the brackets have no other call site, the held context is
  written by nobody but ``PhaseRuntime``, and ``decoding_continuous`` refuses
  to run with no held context.
"""

from __future__ import annotations

import ast
import pathlib
from types import SimpleNamespace

import pytest

from batchgen.worker.admission.context import (
    DecodePhaseContext,
    RankFacts,
    SchedulingState,
)
from batchgen.worker.gpu_residency import GpuResidencySet
from batchgen.worker.kv_capacity_engine import KVCapacityEngine
from batchgen.worker.kv_capacity_state import KVCapacityState
from batchgen.worker.phase_runtime import (
    PhaseRuntime,
    assert_decode_phase_active,
    assert_gpu_kv_rebind_allowed,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
WORKER_SOURCE = ROOT / "batchgen" / "worker" / "engine" / "batchgen_worker.py"


class _PhaseDriver:
    """The worker's decode-phase bracket pattern on the real ``PhaseRuntime``.

    ``_build`` snapshots this driver's mutable fields into a real frozen
    ``DecodePhaseContext`` — the shape of the builder ``generate`` hands to
    ``enter_decode_phase`` — with a call counter, so the once-per-phase and
    no-silent-rebuild invariants are observable.
    """

    def __init__(self):
        self.runtime = PhaseRuntime()
        self.gpu_paged_kv_cache_manager = object()
        self.build_count = 0

    def _build(self) -> DecodePhaseContext:
        self.build_count += 1
        return DecodePhaseContext(
            facts=RankFacts(
                rank=2,
                world_size=4,
                local_rank=0,
                local_world_size=2,
                rank_ctx=None,
                attn_tp_size=2,
                device="cpu",
                page_size=64,
                enable_prefix_cache=True,
                enable_host_kv_eviction=True,
                host_kv_chunk_size=256,
            ),
            sched=SchedulingState(
                pool=object(),
                seq_table=object(),
                trajectories=object(),
                prefix=object(),
            ),
            gpu_kv=self.gpu_paged_kv_cache_manager,
            host_view=object(),
            core_engine=object(),
            gpu_resident=GpuResidencySet(),
            prefix_coordinator=object(),
            prefix_runtime=object(),
            chunk_sizer=None,
            parallel_manager=SimpleNamespace(attn_tp_size=2),
        )

    def enter(self):
        return self.runtime.enter_decode_phase(self._build(), rank=2)

    def exit(self):
        self.runtime.exit_decode_phase()

    def context(self):
        return self.runtime.decode_phase_context(self._build)

    @property
    def held(self):
        return self.runtime.held_decode_phase_context


def test_a_decode_phase_builds_the_context_exactly_once():
    driver = _PhaseDriver()
    driver.enter()
    held = driver.held
    assert isinstance(held, DecodePhaseContext)
    reads = [driver.context() for _ in range(5)]
    assert all(ctx is held for ctx in reads)
    assert driver.build_count == 1


def test_a_mid_phase_field_reassignment_does_not_fork_the_phase():
    """Inside the phase the held context wins; no silent rebuild per call."""
    driver = _PhaseDriver()
    original_manager = driver.gpu_paged_kv_cache_manager
    driver.enter()
    driver.gpu_paged_kv_cache_manager = object()
    ctx = driver.context()
    assert ctx.gpu_kv is original_manager
    assert driver.build_count == 1


def test_exit_drops_the_context_and_out_of_phase_reads_build_fresh():
    driver = _PhaseDriver()
    driver.enter()
    held = driver.context()
    driver.exit()
    assert driver.held is None
    # Out of a decode phase each call snapshots fresh state.
    fresh = driver.context()
    assert fresh is not held
    assert driver.build_count == 2
    # Exit is the drop on EVERY path out, so a second drop is a no-op.
    driver.exit()
    assert driver.held is None


def test_a_nested_decode_phase_entry_fails_by_name():
    driver = _PhaseDriver()
    driver.enter()
    with pytest.raises(RuntimeError, match="held decode"):
        driver.enter()


def test_entering_without_a_context_is_refused():
    with pytest.raises(ValueError, match="non-None context"):
        PhaseRuntime().enter_decode_phase(None, rank=0)


def test_the_gpu_kv_rebind_point_refuses_a_held_decode_context():
    """The one post-setup reassignment of a context field is pinned shut.

    The retired worker shell's structural pin (the bind point calls the
    guard) is restated at the engine level: the module guard refuses a held
    context, ``PhaseRuntime`` delegates to the same guard against its own
    held context, and the real ``KVCapacityEngine`` bind writes the pool
    only once the guard passes.
    """
    kv_state = KVCapacityState()
    engine = KVCapacityEngine(kv_state)
    core_engine = SimpleNamespace(gpu_paged_kv_manager=None)
    manager = object()

    with pytest.raises(RuntimeError, match="decode-phase context is held"):
        assert_gpu_kv_rebind_allowed(object(), rank=0)
    assert kv_state.gpu_paged_kv_cache_manager is None
    assert kv_state.gpu_kv_pool_created is False

    # PhaseRuntime delegates the guard to its own held context.
    driver = _PhaseDriver()
    driver.enter()
    with pytest.raises(RuntimeError, match="decode-phase context is held"):
        driver.runtime.assert_gpu_kv_rebind_allowed(rank=0)
    driver.exit()
    driver.runtime.assert_gpu_kv_rebind_allowed(rank=0)

    assert_gpu_kv_rebind_allowed(None, rank=0)
    engine._bind_gpu_paged_kv_manager(manager, core_engine=core_engine)
    assert kv_state.gpu_paged_kv_cache_manager is manager
    assert kv_state.gpu_kv_pool_created is True
    assert core_engine.gpu_paged_kv_manager is manager


# ---------------------------------------------------------- source pins --- #
# AST pins touch ONLY the kept orchestrator methods (``generate``,
# ``decoding_continuous``) and the PhaseRuntime bracket names; no Wave 3/4
# worker shell is looked up by name.

_TREE = ast.parse(WORKER_SOURCE.read_text())
_CLASS = next(
    node
    for node in _TREE.body
    if isinstance(node, ast.ClassDef) and node.name == "BatchGenWorker"
)


def _worker_method(name):
    return next(
        node
        for node in _CLASS.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == name
    )


def _method_calls(root, name):
    return [
        node
        for node in ast.walk(root)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == name
    ]


def test_generate_brackets_the_decode_wave_with_enter_and_a_finally_exit():
    generate = _worker_method("generate")
    decode_loop = next(
        node
        for node in ast.walk(generate)
        if isinstance(node, ast.While)
        and "has_prefilled" in ast.unparse(node.test)
    )
    body = decode_loop.body
    enters = [
        index
        for index, stmt in enumerate(body)
        if isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Attribute)
        and stmt.value.func.attr == "enter_decode_phase"
    ]
    assert len(enters) == 1, "exactly one decode-phase entry per wave"
    index = enters[0]
    enter_call = body[index].value
    # The entry pins ONE freshly built frozen snapshot.
    assert len(enter_call.args) == 1
    assert isinstance(enter_call.args[0], ast.Call)

    # The entry runs after the wave's pool init: the GPU KV bind is the one
    # post-setup reassignment of a context field, so it precedes the build.
    before = ast.unparse(ast.Module(body=body[:index], type_ignores=[]))
    assert "prepare_decode_wave_model_and_kv(" in before
    assert "init_gpu_kv_with_actual_size=self._init_gpu_kv_with_actual_size" in before
    assert "self._decode_phase_context()" not in before

    # The entry and the try are the LAST two statements of the wave: every
    # statement that follows the entry is inside the try, and the finally is
    # exactly the exit bracket — so completion break, cohort-shutdown break,
    # watermark break, loop-back and exceptions all drop the held context.
    assert index == len(body) - 2
    guarded = body[index + 1]
    assert isinstance(guarded, ast.Try)
    assert guarded.handlers == [] and guarded.orelse == []
    assert [ast.unparse(stmt) for stmt in guarded.finalbody] == [
        "self._exit_decode_phase_context()"
    ]
    cleanup, = _worker_method("_exit_decode_phase_context").body[-1:]
    assert isinstance(cleanup, ast.Try)
    assert [ast.unparse(stmt) for stmt in cleanup.body] == ["self.disable_decode_watchdog()"]
    assert [ast.unparse(stmt) for stmt in cleanup.finalbody] == ["self._phase_runtime.exit_decode_phase()"]
    assert _method_calls(guarded, "decoding_continuous"), (
        "the continuous decode loop runs inside the held span"
    )
    assert "select_and_sync_decode_wave_batch(" in ast.unparse(guarded) and (
        "prepare_decode_batch=self._select_decode_wave_entry_batch" in ast.unparse(guarded)
    ), "decode batch selection runs inside the held span"


def test_the_brackets_have_no_other_call_site_and_one_writer_of_the_held_context():
    enters = _method_calls(_TREE, "enter_decode_phase")
    exits = _method_calls(_TREE, "exit_decode_phase")
    assert len(enters) == 1 and len(exits) == 1

    # PhaseRuntime is the single writer of the held context: no worker code
    # reaches around the brackets to the holder field itself.
    assert "_held_decode_phase_context" not in WORKER_SOURCE.read_text()


def test_decoding_continuous_refuses_to_run_with_no_held_context():
    method = _worker_method("decoding_continuous")
    guards = _method_calls(method, "assert_decode_phase_active")
    assert len(guards) == 1
    assert ast.unparse(guards[0].func) == (
        "self._phase_runtime.assert_decode_phase_active"
    )

    # The guard the orchestrator consults refuses a missing context by name
    # and passes a held one.
    with pytest.raises(RuntimeError, match="no held decode-phase context"):
        assert_decode_phase_active(None, rank=0)
    assert_decode_phase_active(object(), rank=0)
