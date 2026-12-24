"""
Pydantic models for batch request body structures and OpenAI-compatible schemas.

This module centralizes all IO models used by the FastAPI server, including
request/response shapes for batch execution, file management, and worker input.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": 'HTTP request/response schemas, chat request normalization and batch object builders.',
    "state_lifetime": 'stateless',
    "owned_mutable_state": (),
    "allowed_collaborators": ("batchgen.sequence.video",),
}

import base64
import logging
import re
from datetime import datetime
from enum import Enum
from typing import Annotated, Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field, root_validator, validator

from batchgen.contracts.server_debug_state import request_field_refusal

logger = logging.getLogger(__name__)


def _is_inline_image_data_url(url: str) -> bool:
    header, _, payload = url.partition(",")
    if not re.fullmatch(r"data:image/[a-zA-Z0-9.+-]+;base64", header):
        return False
    try:
        return bool(base64.b64decode(payload, validate=True))
    except ValueError:
        return False


def _validate_image(part):
    """Check every source field before any model-owned image loader runs."""
    if part["type"] == "image_url":
        source = part.get("image_url")
        url = source.get("url") if isinstance(source, dict) else source
        if isinstance(url, str) and _is_inline_image_data_url(url):
            return
        raise ValueError("Expected an inline base64 image data URL")

    keys = [key for key in ("image", "url", "source", "data") if key in part]
    if len(keys) != 1:
        raise ValueError("Expected exactly one inline image source")
    key, = keys
    source = part[key]
    if key == "source":
        if not isinstance(source, dict) or ("url" in source) == ("data" in source):
            raise ValueError("Invalid image source")
        key = "url" if "url" in source else "data"
        source = source[key]
    if key == "data" and isinstance(source, str) and base64.b64decode(source, validate=True):
        return
    if key in ("image", "data") and isinstance(source, bytes) and source:
        return
    if key == "image" and source is not None and not isinstance(source, str):
        from PIL import Image

        if isinstance(source, Image.Image):
            return
    if isinstance(source, str):
        if _is_inline_image_data_url(source):
            return
        if key == "image" and source and not source.startswith(("http://", "https://", "file://", "/")):
            return
    raise ValueError("Expected an inline base64 image data URL")


def _validate_content(content):
    if isinstance(content, str):
        return
    if not isinstance(content, list):
        raise ValueError("Expected text or a list of content parts")
    for part in content:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind == "text" and isinstance(part.get("text"), str):
            continue
        if kind == "tool_result":
            _validate_content(part.get("content"))
        elif kind in ("image", "image_url"):
            _validate_image(part)
        elif kind in ("video", "video_url"):
            from batchgen.sequence.video import parse_video_source

            parse_video_source(part)
        else:
            raise ValueError(f"Unsupported or malformed chat content part: {kind}")


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: Optional[Union[str, List[Dict[str, Any]]]] = None
    reasoning_content: Optional[str] = None
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None

    @validator("content")
    def validate_content(cls, content):
        if content is not None:
            _validate_content(content)
        return content


class ChatCompletionRequest(BaseModel):
    """Body structure for /v1/chat/completions batch requests."""

    model: str = Field(..., description="ID of the model to use")
    messages: List[ChatMessage] = Field(
        ..., description="Conversation messages"
    )
    temperature: Optional[float] = Field(default=None, ge=0, le=2)
    logprobs: Optional[bool] = None
    top_logprobs: Optional[int] = Field(default=None, ge=0, le=8)
    echo: Optional[bool] = False
    top_p: Optional[float] = Field(default=1.0, ge=0, le=1)
    top_k: Optional[int] = Field(default=None, ge=0, description="Top-k filtering. None or 0 = disabled.")
    n: Optional[int] = Field(default=1, ge=1, le=128)
    stream: Optional[bool] = Field(
        default=False, description="Must be false for batch requests"
    )
    max_tokens: Optional[int] = Field(default=None, ge=1)
    max_completion_tokens: Optional[int] = Field(default=None, ge=1)
    presence_penalty: Optional[float] = Field(default=0, ge=-2, le=2)
    frequency_penalty: Optional[float] = Field(default=0, ge=-2, le=2)
    logit_bias: Optional[Dict[str, float]] = None
    user: Optional[str] = None
    # GPT-OSS and GLM-5.3 reasoning effort control. GLM-5.3 uses low/high/max;
    # medium remains accepted for GPT-OSS compatibility and is rejected by the
    # GLM-5.3 request normalization with a model-specific error.
    reasoning_effort: Optional[Union[
        Literal["low", "medium", "high", "max"],
        Annotated[int, Field(strict=True, ge=1, le=100)],
    ]] = Field(
        default=None,
        description="Model-specific reasoning effort level or integer from 1 to 100",
    )
    tools: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="List of tools the model may call (OpenAI function-calling format)",
    )
    response_format: Optional[Dict[str, Any]] = None
    thinking: Optional[bool] = Field(
        default=None,
        description="Enable/disable thinking mode (None = model default)",
    )
    enable_thinking: Optional[bool] = Field(
        default=None,
        description=(
            "Alternate name for `thinking` (GLM/SGLang convention). "
            "If both set, `enable_thinking` takes precedence."
        ),
    )
    clear_thinking: Optional[bool] = Field(
        default=None,
        description="GLM chat-template control for retaining prior assistant reasoning",
    )
    preserve_thinking: Optional[bool] = Field(
        default=None,
        description="Preserve prior assistant reasoning_content in Kimi-style chat templates",
    )
    # Vendor extension, as in vLLM/SGLang: pass via the OpenAI SDK `extra_body`
    # (or as a top-level body key in a Batch JSONL line). Per request.
    ignore_eos: bool = Field(
        default=False,
        description="If true, EOS and stop tokens do not end generation; max tokens and the context limit still do.",
    )

    def _template_inputs(self, *, prepare_inputs: bool) -> tuple[list[dict], dict]:
        """Normalize request controls once for both single and batched chat."""
        uses_effort_template = "glm-5.3" in self.model.lower()
        if uses_effort_template:
            if self.enable_thinking is False or self.thinking is False:
                raise ValueError(
                    "GLM-5.3 does not support enable_thinking=false; "
                    "use reasoning_effort=low/high/max with thinking enabled."
                )
            if self.reasoning_effort == "medium":
                raise ValueError(
                    "GLM-5.3 reasoning_effort must be low, high, or max; "
                    "medium is unsupported."
                )
        messages = [m.model_dump(exclude_none=True) for m in self.messages]
        if "gpt-oss" in self.model.lower():
            # Harmony encodes effort in the first system message. Work on
            # the copied messages so a chunk retry never injects it twice.
            effort = self.reasoning_effort if self.reasoning_effort is not None else "low"
            header = f"Reasoning: {effort}"
            for message in messages:
                if message["role"] == "system":
                    content = message.get("content")
                    prefix = header + "\n"
                    message["content"] = (
                        [{"type": "text", "text": prefix}, *content]
                        if isinstance(content, list) else prefix + (content or "")
                    )
                    break
            else:
                messages.insert(0, {"role": "system", "content": header})
        options = {}
        thinking = self.enable_thinking if self.enable_thinking is not None else self.thinking
        if thinking is not None:
            options.update(enable_thinking=thinking, thinking=thinking)
        for name in ("tools", "clear_thinking", "preserve_thinking"):
            value = getattr(self, name)
            if value is not None:
                options[name] = value
        # Keep the legacy template-only argument list unchanged.
        if prepare_inputs and self.response_format is not None:
            options["response_format"] = self.response_format
        if self.reasoning_effort is not None and (prepare_inputs or uses_effort_template):
            options["reasoning_effort"] = self.reasoning_effort
        return messages, options

    @validator("stream")
    def validate_stream(cls, value: Optional[bool]) -> Optional[bool]:
        if value is True:
            raise ValueError("Streaming is not supported in batch requests")
        return value


class SessionIdentity(BaseModel):
    """Who a model turn belongs to: its trajectory and its model context.

    ``traj_id`` names one agent task (shared by its sub-agents); ``session_id``
    names one model context inside it; ``parent_session_id`` names the session
    that spawned this one, if any.
    """

    traj_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    parent_session_id: Optional[str] = Field(default=None, min_length=1)


class TurnRequest(ChatCompletionRequest):
    """Body of POST /v1/turns: one chat-completions turn of an agent session."""

    session: SessionIdentity
    batchgen_debug: Optional[Dict[str, Any]] = None


class CloseSessionRequest(BaseModel):
    """Body of POST /v1/sessions/{session_id}/close."""

    reason: Literal["end_of_session", "end_of_trajectory"]


class AbortSessionRequest(BaseModel):
    """Body of POST /v1/sessions/{session_id}/abort (optional)."""

    reason: Optional[str] = None


class CompletionRequest(BaseModel):
    """Body structure for /v1/completions batch requests."""

    model: str = Field(..., description="ID of the model to use")
    prompt: Union[str, List[str]] = Field(
        ..., description="Prompt(s) for completion"
    )
    max_tokens: Optional[int] = Field(default=None, ge=1)
    max_completion_tokens: Optional[int] = Field(default=None, ge=1)
    temperature: Optional[float] = Field(default=None, ge=0, le=2)
    top_p: Optional[float] = Field(default=1.0, ge=0, le=1)
    top_k: Optional[int] = Field(default=None, ge=0, description="Top-k filtering. None or 0 = disabled.")
    n: Optional[int] = Field(default=1, ge=1, le=128)
    stream: Optional[bool] = Field(default=False)
    logprobs: Optional[int] = Field(default=None, ge=0, le=8)
    echo: Optional[bool] = Field(default=False)
    presence_penalty: Optional[float] = Field(default=0, ge=-2, le=2)
    frequency_penalty: Optional[float] = Field(default=0, ge=-2, le=2)
    user: Optional[str] = None
    # Vendor extension (see ChatCompletionRequest.ignore_eos).
    ignore_eos: bool = Field(
        default=False,
        description="If true, EOS and stop tokens do not end generation; max tokens and the context limit still do.",
    )

    @validator("stream")
    def validate_stream(cls, value: Optional[bool]) -> Optional[bool]:
        if value is True:
            raise ValueError("Streaming is not supported in batch requests")
        return value


class FilePurpose(str, Enum):
    BATCH = "batch"
    BATCH_OUTPUT = "batch_output"


class FileStatus(str, Enum):
    PROCESSED = "processed"
    FAILED = "failed"


class FileObject(BaseModel):
    id: str
    object: Literal["file"] = "file"
    bytes: int
    created_at: int
    filename: str
    purpose: str
    status: str
    status_details: Optional[str] = None
    checksum: Optional[str] = None


class DeleteFileResponse(BaseModel):
    id: str
    deleted: bool
    object: Literal["file"] = "file"


class ListFilesRequest(BaseModel):
    purpose: Optional[str] = None
    limit: int = Field(default=10000, ge=1, le=10000)
    order: Literal["asc", "desc"] = "desc"
    after: Optional[str] = None


class ListFilesResponse(BaseModel):
    data: List[FileObject]
    has_more: bool


class BatchEndpoint(str, Enum):
    CHAT_COMPLETIONS = "/v1/chat/completions"
    COMPLETIONS = "/v1/completions"


class CompletionWindow(str, Enum):
    ONE_DAY = "24h"


class BatchStatus(str, Enum):
    VALIDATING = "validating"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLING = "cancelling"
    CANCELLED = "cancelled"


def batchgen_debug_refusal(debug: Optional[Dict[str, Any]]) -> Optional[str]:
    """Why a request that carries ``batchgen_debug`` switches is refused.

    Debug switches belong to the server (``batchgen/contracts/server_debug_state.py``): they
    are set through the admin endpoint and hold for every request. Admission
    refuses a request that carries any (HTTP 400 on /v1/batches and /v1/turns,
    a failed batch for one already stored), so none reaches a worker.
    """
    if not debug:
        return None
    return f"{request_field_refusal()} Keys sent: {', '.join(sorted(debug))}."


class CreateBatchRequest(BaseModel):
    input_file_id: str
    endpoint: BatchEndpoint = BatchEndpoint.CHAT_COMPLETIONS
    completion_window: CompletionWindow = CompletionWindow.ONE_DAY
    metadata: Optional[Dict[str, Any]] = None
    # Inference parameters (serve as defaults when per-request values are None)
    max_decoding_length: Optional[int] = Field(default=None, ge=1)
    # Deprecated: accepted so existing callers keep working, then discarded.
    # The deployment max_model_len bounds every request's prompt + completion.
    max_context_length: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "Deprecated and ignored. The deployment max_model_len (published "
            "on GET /v1/models) bounds prompt + completion for every request."
        ),
        json_schema_extra={"deprecated": True},
    )
    temperature: Optional[float] = Field(default=None, ge=0, le=2)
    top_p: Optional[float] = Field(default=None, ge=0, le=1)
    top_k: Optional[int] = Field(default=None, ge=0)
    batchgen_debug: Optional[Dict[str, Any]] = None

    @validator("max_context_length")
    def discard_max_context_length(cls, value: Optional[int]) -> None:
        if value is not None:
            logger.warning(
                "POST /v1/batches: max_context_length=%d is deprecated and "
                "ignored. The deployment max_model_len (published on GET "
                "/v1/models) bounds prompt + completion for every request; "
                "limit decode length with max_tokens / max_completion_tokens "
                "per request or max_decoding_length per batch.",
                value,
            )
        return None


class BatchRequestCounts(BaseModel):
    """Per-request outcome counts of a batch, as in the OpenAI Batch object.

    ``total`` is the number of requests in the validated input file, 0 until
    the file is validated. ``completed`` counts requests whose output item
    carries a response and ``failed`` those whose output item carries an
    error; each request is counted once, so ``completed + failed <= total``.
    """
    total: int = 0
    completed: int = 0
    failed: int = 0


class BatchObject(BaseModel):
    id: str
    object: Literal["batch"] = "batch"
    endpoint: BatchEndpoint
    input_file_id: str
    output_file_id: Optional[str] = None
    completion_window: CompletionWindow
    status: BatchStatus
    created_at: int
    expires_at: int
    started_at: Optional[int] = None
    completed_at: Optional[int] = None
    cancelled_at: Optional[int] = None
    cancelling_at: Optional[int] = None
    error: Optional[str] = None
    # A batch persisted before the field existed loads with zero counts.
    request_counts: BatchRequestCounts = Field(default_factory=BatchRequestCounts)
    metadata: Optional[Dict[str, Any]] = None
    # Inference parameters (serve as defaults when per-request values are None)
    max_decoding_length: Optional[int] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    batchgen_debug: Optional[Dict[str, Any]] = None

    @root_validator(pre=True)
    def default_timestamps(cls, values: Dict[str, Any]) -> Dict[str, Any]:
        created_at = values.get("created_at")
        if created_at is None:
            values["created_at"] = int(datetime.now().timestamp())
        return values


def build_batch_object_from_create_request(
    *,
    batch_id: str,
    body: CreateBatchRequest,
    created_at: int,
    expires_at: int,
) -> BatchObject:
    return BatchObject(
        id=batch_id,
        endpoint=body.endpoint,
        input_file_id=body.input_file_id,
        completion_window=body.completion_window,
        status=BatchStatus.VALIDATING,
        created_at=created_at,
        expires_at=expires_at,
        metadata=body.metadata,
        max_decoding_length=body.max_decoding_length,
        temperature=body.temperature,
        top_p=body.top_p,
        top_k=body.top_k,
        batchgen_debug=body.batchgen_debug,
    )


class ListBatchesRequest(BaseModel):
    after: Optional[str] = None
    limit: int = Field(default=20, ge=1, le=1000)


class ListBatchesResponse(BaseModel):
    data: List[BatchObject]
    first_id: Optional[str]
    last_id: Optional[str]
    has_more: bool


class BatchError(BaseModel):
    code: str
    message: str
    status_code: Optional[int] = None


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ToolCallFunction(BaseModel):
    name: str
    arguments: str


class ToolCall(BaseModel):
    id: str
    type: Literal["function"] = "function"
    function: ToolCallFunction


class ChatCompletionChoiceMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: Optional[str] = None
    reasoning_content: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = None


class ChatCompletionChoice(BaseModel):
    index: int
    message: ChatCompletionChoiceMessage
    logprobs: Optional[Any] = None
    finish_reason: Optional[str] = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: List[ChatCompletionChoice]
    usage: Optional[Usage] = None
    system_fingerprint: Optional[str] = None


class CompletionChoice(BaseModel):
    index: int
    text: str
    logprobs: Optional[Any] = None
    finish_reason: Optional[str] = None


class CompletionResponse(BaseModel):
    id: str
    object: Literal["text_completion"] = "text_completion"
    created: int
    model: str
    choices: List[CompletionChoice]
    usage: Optional[Usage] = None
    system_fingerprint: Optional[str] = None


BatchResponseBody = Union[ChatCompletionResponse, CompletionResponse]


class BatchResponse(BaseModel):
    status_code: int
    request_id: str
    body: BatchResponseBody


class BatchResultItem(BaseModel):
    """Result record persisted to the output file."""

    id: str
    custom_id: str
    response: Optional[BatchResponse] = None
    error: Optional[BatchError] = None


class BatchRequestItem(BaseModel):
    """Single line from an OpenAI batch file."""

    custom_id: str
    method: Literal["POST"]
    url: BatchEndpoint
    body: Union[ChatCompletionRequest, CompletionRequest]

    @validator("body", pre=True)
    def parse_body(
        cls, value: Dict[str, Any], values: Dict[str, Any]
    ) -> Union[ChatCompletionRequest, CompletionRequest]:
        url = values.get("url")
        if url == BatchEndpoint.CHAT_COMPLETIONS:
            return ChatCompletionRequest(**value)
        if url == BatchEndpoint.COMPLETIONS:
            return CompletionRequest(**value)
        raise ValueError(f"Unsupported url {url}")


class RawInferenceRequest(BaseModel):
    """Direct inference request without going through the batch file flow."""

    prompts: List[str] = Field(
        ..., min_items=1, description="List of prompt strings"
    )
    max_input_len: Optional[int] = Field(default=None, ge=1)
    max_output_len: Optional[int] = Field(default=None, ge=1)
    ignore_eos: bool = False
    # Sampling parameters (None = greedy decoding)
    temperature: Optional[float] = Field(default=None, ge=0, le=2)
    top_p: Optional[float] = Field(default=None, ge=0, le=1)

    @validator("prompts")
    def validate_prompts(cls, value: List[str]) -> List[str]:
        if not all(isinstance(p, str) and p.strip() for p in value):
            raise ValueError("All prompts must be non-empty strings")
        return value


def normalize_inference_results(results: List[Any]) -> List[Any]:
    return [_normalize_result_value(item) for item in results]


def _normalize_result_value(value: Any) -> Any:
    if (
        hasattr(value, "detach")
        and hasattr(value, "cpu")
        and hasattr(value, "tolist")
    ):
        return value.detach().cpu().tolist()
    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except Exception:
            pass
    if isinstance(value, (list, tuple)):
        return [_normalize_result_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _normalize_result_value(val) for key, val in value.items()}
    return value


# ======================== Model Metadata ========================


class StartupTransientObject(BaseModel):
    """One flavor of the startup decode transient, maximum over ranks.

    Measured at the startup decode configure at the per-rank cap. Report-only:
    the pool budget does not deduct it. GiB fields are null exactly when
    ``unavailable`` names why the flavor was not measured.
    """

    flavor: Literal["eager", "capture"]
    seam: str
    padding_bsz: int
    allocator_gib: Optional[float] = None
    external_gib: Optional[float] = None
    retained_gib: Optional[float] = None
    deterministic: Optional[bool] = None
    unavailable: Optional[str] = None


class ModelObject(BaseModel):
    """OpenAI-compatible model object with BatchGen extensions."""

    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str = "batchgen"
    max_context_length: int = Field(
        description="Deployment prompt + completion limit (alias of max_model_len)"
    )
    max_model_len: Optional[int] = Field(
        default=None, description="Verified deployment prompt + completion limit"
    )
    startup_transient: Optional[List[StartupTransientObject]] = Field(
        default=None,
        description="Measured startup decode transient per flavor (report-only)",
    )


class ListModelsResponse(BaseModel):
    """OpenAI-compatible response for GET /v1/models."""

    object: Literal["list"] = "list"
    data: List[ModelObject]
