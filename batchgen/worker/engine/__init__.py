"""Rank-local orchestration and process entry points. Importing this package never starts a worker.

Responsibility: Group worker orchestration and process entry points.
Owns: No mutable state.
Depends on: No runtime modules.
Out of scope: Launching workers at import time.
"""

MODULE_CONTRACT = {
    "purpose": "Group worker orchestration and process entry points.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (),
}
