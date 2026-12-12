"""Shared worker diagnostics.

Responsibility: Read continuous batching and multi-batch logging settings once.
Owns: Immutable process-wide flag values.
Depends on: The process environment via os.
Out of scope: Log emission and decode-specific assertions.
"""

import os

MODULE_CONTRACT = {
    "purpose": "Read shared worker diagnostic flags at import time.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (),
}

BATCHGEN_CB_DEBUG = os.environ.get("BATCHGEN_CB_LOG", "").upper() == "DEBUG"
BATCHGEN_MULTI_BATCH_DIAG = os.environ.get("BATCHGEN_MULTI_BATCH_DIAG", "0") == "1"
