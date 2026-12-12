"""Expose worker readiness signaling to server callers."""

MODULE_CONTRACT = {
    "purpose": "Re-export the node-local worker readiness signal.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": ("batchgen.worker.readiness",),
}

from batchgen.worker.readiness import _signal_local_worker_manager_ready

__all__ = ("_signal_local_worker_manager_ready",)
