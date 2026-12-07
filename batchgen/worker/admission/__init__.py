"""Admission decisions and the status transition plans they produce."""

MODULE_CONTRACT = {
    "purpose": "Export admission transitions and their application API.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.worker.admission.plan",
    ),
}

from batchgen.worker.admission.plan import (
    RejectedTransition,
    StatusEdge,
    Transition,
    TransitionPlan,
    apply_or_raise,
)

__all__ = [
    "RejectedTransition",
    "StatusEdge",
    "Transition",
    "TransitionPlan",
    "apply_or_raise",
]
