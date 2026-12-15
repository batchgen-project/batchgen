"""Per-turn agent API: POST /v1/turns and the session lifecycle endpoints.

An offline agent harness submits one model turn at a time and gets the answer
back in the same HTTP response: no file upload and no batch polling. Each turn
carries its trajectory and session identity in-band (the ``session`` object of
the body); the session lifecycle is signalled out of band:

    POST /v1/sessions                       open (traj_id, session_id, parent)
    POST /v1/sessions/{session_id}/close    reason end_of_session | end_of_trajectory
    POST /v1/sessions/{session_id}/abort    cancels the in-flight turn, if any
                                            (session_id may contain "/")
    POST /v1/turns                          one chat-completions turn

A turn is rendered exactly as a /v1/batches chat request, submitted to the
shared IntakePool as one entry, and answered when the completion listener
routes its worker completion; it coexists with running batches.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": "HTTP routes for chat completions, agent turns and sessions.",
    "state_lifetime": 'stateless',
    "owned_mutable_state": (),
    "allowed_collaborators": (
        'batchgen.server.agent_sessions',
        'batchgen.server.io_struct',
    ),
}

import asyncio
import json
import time
import uuid
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from pydantic import ValidationError

from batchgen.server.agent_sessions import SessionRegistry, TurnError
from batchgen.server.io_struct import (
    AbortSessionRequest,
    CloseSessionRequest,
    SessionIdentity,
    TurnRequest,
    batchgen_debug_refusal,
)

# Request-size limits of POST /v1/turns (documented in docs/batch-api.md).
# The batch path has no request-size limit to share; the model's context
# length (``app.state.model_object.max_context_length``, what GET /v1/models
# reports) bounds max_tokens. Module-level so a deployment test can lower them.
MAX_TURN_BODY_BYTES = 32 * 1024 * 1024
MAX_TURN_MESSAGES = 8192
MAX_TURN_TOOLS = 1024


async def _read_body_capped(request: Request, limit: int) -> bytes:
    """The request body, or 413 request_body_too_large past ``limit`` bytes.

    Checks a declared Content-Length first and then counts what actually
    arrives, so a missing or false header cannot get a larger body read.
    """
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            declared_bytes = int(declared)
        except ValueError:
            raise TurnError(
                400, "invalid_content_length",
                f"Content-Length {declared!r} is not an integer",
            ) from None
        if declared_bytes > limit:
            raise TurnError(
                413, "request_body_too_large",
                f"request body is {declared_bytes} bytes; the limit is {limit}",
            )
    chunks = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise TurnError(
                413, "request_body_too_large",
                f"request body exceeds the {limit}-byte limit",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _check_turn_limits(body: TurnRequest, max_context_length: int) -> None:
    """Reject a parsed turn whose budget or fields exceed the server limits."""
    for field in ("max_tokens", "max_completion_tokens"):
        value = getattr(body, field)
        if value is not None and value > max_context_length:
            raise TurnError(
                400, "max_tokens_exceeds_context",
                f"{field}={value} exceeds the model context length "
                f"{max_context_length}",
            )
    if len(body.messages) > MAX_TURN_MESSAGES:
        raise TurnError(
            400, "too_many_messages",
            f"{len(body.messages)} messages; the limit is {MAX_TURN_MESSAGES}",
        )
    if body.tools is not None and len(body.tools) > MAX_TURN_TOOLS:
        raise TurnError(
            400, "too_many_tools",
            f"{len(body.tools)} tools; the limit is {MAX_TURN_TOOLS}",
        )
    debug_refusal = batchgen_debug_refusal(body.batchgen_debug)
    if debug_refusal is not None:
        raise TurnError(400, "batchgen_debug_not_accepted", debug_refusal)


def _http_error(exc: TurnError) -> HTTPException:
    # A 503 (pool not serving, or failed and not yet restarted) is retryable,
    # as the batch path's 503 is.
    headers = {"Retry-After": "30"} if exc.status_code == 503 else None
    return HTTPException(
        status_code=exc.status_code, detail=exc.detail(), headers=headers
    )


def register_turn_routes(app: FastAPI) -> None:
    """Install the turn and session routes and the app's session registry.

    The handlers read ``app.state.scheduler`` (a BatchScheduler) and
    ``app.state.worker`` (its WorkerManager) at request time.
    """
    registry = SessionRegistry()
    app.state.session_registry = registry

    @app.post("/v1/sessions")
    async def open_session(body: SessionIdentity):
        try:
            record = registry.open(
                body.traj_id, body.session_id, body.parent_session_id
            )
        except TurnError as exc:
            raise _http_error(exc) from exc
        return record.to_dict()

    # ``:path`` so a session id may contain "/" (the documented
    # "<traj>/<name>" form); a plain parameter stops at the first slash and
    # the request 404s before reaching the handler.
    @app.post("/v1/sessions/{session_id:path}/close")
    async def close_session(session_id: str, body: CloseSessionRequest):
        try:
            closed = registry.close(session_id, body.reason)
        except TurnError as exc:
            raise _http_error(exc) from exc
        return {
            "object": "session.close",
            "reason": body.reason,
            "closed": [record.to_dict() for record in closed],
        }

    @app.post("/v1/sessions/{session_id:path}/abort")
    async def abort_session(
        request: Request,
        session_id: str,
        body: Optional[AbortSessionRequest] = None,
    ):
        reason = body.reason if body is not None else None
        try:
            record, turn_id = registry.abort(session_id, reason)
        except TurnError as exc:
            raise _http_error(exc) from exc
        # registry.abort refused (409 already_completed) a turn whose
        # completion is routed, so a turn cancelled here has not completed.
        cancelled = None
        if turn_id is not None:
            cancelled = request.app.state.scheduler.cancel_turn(
                turn_id, f"session {session_id} aborted ({record.end_reason})"
            )
        return {
            **record.to_dict(),
            "cancelled_turn_id": turn_id,
            "cancelled_turn": cancelled,
        }

    @app.post("/v1/chat/completions")
    async def chat_completion(request: Request):
        return await submit_chat(request, standalone=True)

    @app.post("/v1/turns")
    async def create_turn(request: Request):
        return await submit_chat(request, standalone=False)

    async def submit_chat(request: Request, *, standalone: bool):
        # Stamped before the body is read: the receipt -> submit leg includes
        # body parsing, validation and prompt rendering.
        received_at = time.time()
        scheduler = request.app.state.scheduler
        worker_manager = request.app.state.worker

        # Same admission gates as POST /v1/batches.
        pool_state = worker_manager.state
        if pool_state != "serving":
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Worker pool is not serving (state={pool_state}). "
                    "Turn submission is unavailable until the pool is serving "
                    "again. Retry later."
                ),
                headers={"Retry-After": "30"},
            )
        if scheduler.intake_pool_usage_pct() > 0.9:
            pool_size = scheduler.intake_pool_size()
            pool_cap = scheduler.intake_pool_capacity()
            raise HTTPException(
                status_code=429,
                detail=f"Server at capacity ({pool_size}/{pool_cap} requests in queue). Retry later.",
                headers={"Retry-After": "30"},
            )

        try:
            raw = await _read_body_capped(request, MAX_TURN_BODY_BYTES)
        except TurnError as exc:
            raise _http_error(exc) from exc
        try:
            payload = json.loads(raw)
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail=f"request body is not JSON: {exc}"
            ) from exc
        if not isinstance(payload, dict):
            raise HTTPException(
                status_code=400, detail="request body must be a JSON object"
            )
        turn_id = f"turn_{uuid.uuid4().hex[:24]}"
        if standalone:
            # A single completion has no persistent session or prefix affinity.
            payload["session"] = {"traj_id": turn_id, "session_id": turn_id}
        try:
            body = TurnRequest(**payload)
        except ValidationError as exc:
            raise HTTPException(
                status_code=422, detail=json.loads(exc.json())
            ) from exc
        try:
            length = request.app.state.scheduler.max_model_len
            if length is None:
                raise TurnError(503, "workers_not_ready", "deployment capacity is not ready")
            _check_turn_limits(body, length)
        except TurnError as exc:
            raise _http_error(exc) from exc

        session = body.session
        if not standalone:
            try:
                registry.begin_turn(
                    session.traj_id,
                    session.session_id,
                    session.parent_session_id,
                    turn_id,
                )
            except TurnError as exc:
                raise _http_error(exc) from exc
        try:
            waiter = scheduler.submit_turn(
                turn_id, body, received_at,
                on_routed=None if standalone else lambda: registry.complete_turn(
                    session.session_id, turn_id
                ),
            )
            try:
                result = await waiter.future
            except asyncio.CancelledError:
                # The request itself went away (client gone, server shutting
                # down): the turn must not stay pending.
                scheduler.cancel_turn(turn_id, "HTTP request cancelled")
                raise
            response = scheduler.build_turn_response(waiter, result)
            if standalone:
                response.pop("batchgen", None)
            return response
        except TurnError as exc:
            raise _http_error(exc) from exc
        finally:
            if not standalone:
                registry.end_turn(session.session_id, turn_id)
