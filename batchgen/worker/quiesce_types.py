"""Shared contracts for bounded decode shutdown.

Responsibility:
    Define how a rank reports readiness and the outcome of local shutdown.
Owns:
    The shared deadline, probe interface and immutable result.
Depends on:
    Python standard library dataclasses and typing.
Out of scope:
    Polling devices, draining pending transfers and exiting the process.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": "Define the deadline, readiness probes and result of local decode quiescence.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (),
}

from dataclasses import dataclass
from typing import Any, Callable, Protocol, Tuple


# Total budget for the LOCAL quiesce on a decode teardown exit.  An abandoned
# step leaves its host-KV appends and its async KV load parked behind device
# work the dead collective will never let finish, so the quiesce bounds them
# itself and self-exits rather than
# unwind while they still hold page-table pointers.
#
# The bound is established by NON-BLOCKING probes only -- never by running a
# blocking wait under a timeout, on this thread or any other.  MEASURED: the
# append task's wait is bound as `.def("wait", &kv::KVAsyncTask::wait)`
# (core/batchgen_Binding.cpp:968) with no `py::call_guard<gil_scoped_release>`,
# so a task parked behind the dead collective blocks in
# `std::shared_future::get` HOLDING THE GIL.  No other Python can then run --
# not the deadline, not the abort watchdog, not the supervisor's self-exit net
# -- so the rank burns the whole grace window.  `KVAsyncTask::done()`
# (core/KV_Storage/host_paged_kv_worker_view.h:93-99) is a `wait_for(0s)` status
# test, and a CUDA event query is the same class of probe for device work; both
# are safe to call under the GIL because neither can wait.
COHORT_QUIESCE_DEADLINE_S = 5.0


class QuiesceProbeProtocol(Protocol):
    """Narrow public protocol for bounded non-blocking decode quiesce probes."""

    def poll_until(self, *, rank: int, ready: Callable[[], bool], deadline: float) -> bool: ...

    def pending_kv_appends_done(self, *, pending_tasks: Any) -> bool: ...

    def record_quiesce_device_event(self, *, torch_device: Any) -> Any: ...


@dataclass(frozen=True)
class QuiesceOutcome:
    self_exit_required: bool
    diagnostics: Tuple[str, ...] = ()
