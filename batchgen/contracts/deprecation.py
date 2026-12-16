"""Shared errors for removed public serving interfaces.

Responsibility: Define device-independent refusal errors and messages for removed serving APIs.
Owns: None (stateless constants and exception types).
Depends on: batchgen.contracts.decode_step.
Out of scope: HTTP request routing, worker scheduling, and GPU execution.

Three modules must agree on this text and cannot import one another:
`batchgen_client` (requests), `server/http_server` (FastAPI + pydantic) and
`batchgen_worker` (torch). Only device-independent leaf contracts are imported, so the three can
share the same refusal text without loading one another.
"""

LEGACY_INFERENCE_ERROR_CODE = "legacy_inference_deprecated"

LEGACY_INFERENCE_MESSAGE = (
    "/v1/inference is deprecated and disabled. Submit inference through the "
    "batch API instead: POST /v1/files (purpose=batch), then POST /v1/batches. "
    "The legacy path carried no request-id routing: on a pool-mode server it "
    "parked in the worker admission loop and then took the next completion off "
    "the shared response queue, corrupting a concurrent batch."
)


class LegacyInferenceDeprecated(RuntimeError):
    """Raised wherever a /v1/inference-shaped request is refused."""

    def __init__(self, message: str = LEGACY_INFERENCE_MESSAGE) -> None:
        super().__init__(message)
        self.code = LEGACY_INFERENCE_ERROR_CODE


# Decode contracts are a cross-cutting leaf shared with SequenceEntry and
# worker startup. Re-export the public refusal here alongside serving errors.
from batchgen.contracts.decode_step import (  # noqa: F401
    LEGACY_DECODE_OPTIONS,
    LEGACY_DECODE_SCHEDULE_ERROR_CODE,
    LEGACY_DECODE_SCHEDULE_MESSAGE,
    LegacyDecodeScheduleDeprecated,
    reject_legacy_decode_options,
)
