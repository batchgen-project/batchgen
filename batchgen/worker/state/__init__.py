"""Rank and node state owners for sequence identity, token storage and slot bindings.

Responsibility: Group rank and node state owners.
Owns: No mutable state.
Depends on: No runtime modules.
Out of scope: Allocating state at import time.
"""

MODULE_CONTRACT = {
    "purpose": "Group rank and node state owners.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (),
}
