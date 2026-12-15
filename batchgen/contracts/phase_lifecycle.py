"""Phase lifecycle contracts for parallel strategy managers.

Responsibility: Define phase contexts and verify manager hooks for entry, admission, exit and retention.
Owns: None (stateless).
Depends on: Model hook validation and Python introspection.
Out of scope: Holding model instances or switching worker resources.

Every parallel strategy manager implements exactly four hooks:

    phase_enter(self, key: PhaseKey, ctx: PhaseEnterContext)
        -> tuple[object, dict]          # (model, weight_copy_task)
    admit(self, key: PhaseKey, ctx: AdmitContext) -> None
    phase_exit(self, key: PhaseKey, mode: ExitMode) -> None
    holds_instance(self, phase: str) -> bool

``phase_enter`` runs only on a phase transition and returns the
``(model, weight_copy_task)`` pair the worker installs; whether the manager
builds a fresh instance or resumes a suspended one is its private strategy.
``admit`` runs once per admission wave inside a live phase. ``phase_exit``
leaves the live phase in one of the two ``ExitMode`` s. ``holds_instance``
reports whether the manager retains a resumable instance for the named phase.

The hooks are required, not optional capabilities: ``verify_phase_contract``
reports every missing or drifted hook so a nonconforming manager fails at
startup, never at its first phase switch, and there is no ``hasattr``-style
downgrade path.

Manager hooks own MANAGER state only: phase instances, routed experts,
grouped prefill buffers, copy-task identity. Worker-owned mechanics -- H2D
worker stop and ring release, GPU KV destroy and remap,
``deep_free_model_memory``, CUDA-graph handling -- stay worker methods and
are orchestrated by the worker in a fixed order around these hooks.

The worker calls these hooks at phase transitions and admission waves. The
manager owns phase-instance state while the worker owns the surrounding
device mechanics.

Phase state is keyed by ``(phase, prefill_moe_mode, profile_overrides)``.
The prefill MoE mode is fixed per server: it is chosen once at start
(``--prefill-moe-mode``, else the manager's default), every ``PhaseKey`` the
worker enters carries it, and the worker refuses an entry that carries
another mode, naming both. No batch or debug flag changes it; only
``profile_overrides`` may differ between waves.
"""

from __future__ import annotations

import enum
import inspect
import types
from dataclasses import dataclass

from batchgen.contracts.model_hooks import verify_sync_bound_hook

PHASES = ("prefill", "decode")


@dataclass(frozen=True)
class PhaseKey:
    """Compatibility key of a phase instance.

    Two keys that compare equal name the same instance: re-entering with an
    equal key never rebuilds, while a key that differs from the live one
    forces ``phase_exit(RETIRE)`` followed by ``phase_enter``.

    ``prefill_moe_mode`` is the server's prefill MoE mode, the same in every
    key of a server's lifetime (see the module docstring); it is part of the
    key so that keys compare whole, never to switch modes between waves.

    ``profile_overrides`` is the normalized projection of the batch-level
    debug/profile selections that change which instance is valid, as sorted
    ``(name, value)`` pairs, and the only field that may differ between
    waves. The only selection that feeds phase selection today is
    ``(("k3_prefill_profile", bool),)``.
    """

    phase: str
    prefill_moe_mode: str | None
    profile_overrides: tuple[tuple[str, object], ...] = ()

    def __post_init__(self):
        if self.phase not in PHASES:
            raise ValueError(
                f"PhaseKey.phase must be one of {PHASES}, got {self.phase!r}"
            )
        if not isinstance(self.profile_overrides, tuple) or not all(
            isinstance(item, tuple)
            and len(item) == 2
            and isinstance(item[0], str)
            for item in self.profile_overrides
        ):
            raise ValueError(
                "PhaseKey.profile_overrides must be a tuple of (str, value) "
                f"pairs, got {self.profile_overrides!r}"
            )


class ExitMode(enum.Enum):
    """How ``phase_exit`` leaves the live phase.

    SUSPEND: stop the phase's consumers and release its transient memory,
    but keep every fixed-address structure -- KV pool virtual addresses,
    captured CUDA graphs, pinned host expert copies -- so the next
    ``phase_enter`` of the same key resumes without rebuilding. This is
    today's implicit decode suspend: the reused-instance switch keeps the
    decode graphs, KV pools and their addresses
    (the worker's decode suspend orchestration),
    the persistent switch keeps the pool buffers and releases only the
    routed experts (batchgen_worker.py:12075-12081,
    and the prefill H2D ring is
    released before decode builds (batchgen_worker.py:11603-11608).

    A hold (a kept instance) may stay across the prefill-decode switch
    only while the model it references is live: holding never pins a model
    past its retirement. ``deep_free_model_memory`` is that retirement and
    refuses to run under any hold, and a manager must not build a new
    model skeleton while it holds a previous instance. Release every hold
    with RETIRE first so the old device mappings cannot exhaust memory
    during the next build.

    RETIRE: full deep free; nothing of the instance survives. This is
    today's rebuild path: ``deep_free_model_memory()`` before a prefill or
    decode rebuild (batchgen_worker.py:11291-11292, :11633) and the GPU KV
    destroy (batchgen_worker.py:11295-11305). Used on a key mismatch (a
    ``profile_overrides`` change; the prefill MoE mode never changes inside
    a server), cohort end, memory pressure and shutdown.

    The worker keeps the key every held instance was entered with: a held
    instance is resumed only under that exact key, and a RETIRE retires
    every held instance (each under its own key) before the deep free, so
    no instance outlives the model it references.
    """

    SUSPEND = "suspend"
    RETIRE = "retire"


@dataclass(frozen=True)
class PhaseEnterContext:
    """Worker-supplied inputs of ``phase_enter``.

    Both fields are decode-only; prefill ignores them. A decode entry
    requires both whichever internal strategy the manager runs, because the
    worker cannot know whether the manager resumes or builds.

    comm: the NCCL communicator the decode MoE all-gathers/reduces over.
    max_num_seq: the per-rank decode batch the decode buffers are sized for,
        already resolved by the worker (the admissible maximum for a reused
        instance, the batch estimate otherwise).
    """

    comm: object | None = None
    max_num_seq: int | None = None


@dataclass(frozen=True)
class AdmitContext:
    """One admission wave.

    uuids: the sequences admitted by this wave.
    local_indices: decode only -- each admitted sequence's local decode row.
    """

    uuids: list[str]
    local_indices: list[int] | None = None


_HOOK_PARAMETERS = types.MappingProxyType(
    {
        "phase_enter": ("self", "key", "ctx"),
        "admit": ("self", "key", "ctx"),
        "phase_exit": ("self", "key", "mode"),
        "holds_instance": ("self", "phase"),
    }
)


def verify_phase_contract(manager) -> list[str]:
    """Return one readable error per contract violation of ``manager``.

    Inspects ``type(manager)`` and ``manager`` via :func:`verify_sync_bound_hook`
    for exactly ``phase_enter``, ``admit``, ``phase_exit``, and ``holds_instance``
    using function bytecode, sync flags, instance-shadowing, and bound-method
    identity checks, plus type annotations on ``holds_instance``. An empty list
    means the manager conforms.
    """
    owner = type(manager).__qualname__
    errors = []
    for name, expected in _HOOK_PARAMETERS.items():
        member, hook_errors = verify_sync_bound_hook(
            manager, name, expected, missing_label="phase hook"
        )
        errors.extend(hook_errors)
        if name == "holds_instance" and member is not None and inspect.isfunction(member):
            code = member.__code__
            ann = inspect.get_annotations(member)
            if code.co_argcount + code.co_kwonlyargcount == 2 and code.co_varnames[1] == "phase":
                if ann.get("phase") not in (str, "str"):
                    errors.append(
                        f"{owner}.holds_instance: parameter 'phase' must be "
                        "annotated str"
                    )
            if ann.get("return") not in (bool, "bool"):
                errors.append(
                    f"{owner}.holds_instance: return must be annotated bool"
                )
    return errors
