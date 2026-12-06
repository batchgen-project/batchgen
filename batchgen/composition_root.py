"""Sole authorized process composition root bridging entrypoints to model providers.

All model-specific imports and family bindings stay inside ``batchgen/models/composition.py``.
Authorized server and worker entrypoints import narrow factory callables from this
module rather than importing concrete model packages directly.
"""

from __future__ import annotations

from batchgen.models.composition import create_local_parameter_server

MODULE_CONTRACT = {
    "purpose": "Sole authorized process composition root exposing narrow model-provider factories to server and worker entrypoints.",
    "state_lifetime": "stateless",
    "owned_mutable_state": [],
    "allowed_collaborators": [
        "batchgen/models/composition.py",
    ],
}

__all__ = [
    "create_local_parameter_server",
]
