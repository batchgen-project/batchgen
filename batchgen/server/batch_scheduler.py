"""Batch scheduling and execution loop for OpenAI-compatible batch API."""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": 'Schedule batches and turns, including ordered, capability-based prompt preparation.',
    "state_lifetime": 'process',
    "owned_mutable_state": (
        "BatchScheduler._task",
        "BatchScheduler._stopped",
        "BatchScheduler._intake_pool",
        "BatchScheduler._island_router",
        "BatchScheduler._deployments",
        "BatchScheduler._capacities",
        "BatchScheduler._scheduling_pool",
        "BatchScheduler._turn_waiters",
        "BatchScheduler._detached_turns",
        "BatchScheduler.max_model_len",
    ),
    "allowed_collaborators": (
        'batchgen.config.tokenizer_registry',
        'batchgen.sequence.multimodal',
        'batchgen.sequence.video',
        'batchgen.server.agent_sessions',
        'batchgen.server.intake_pool',
        'batchgen.server.island_router',
        'batchgen.server.io_struct',
        'batchgen.server.scheduling_pool',
        'batchgen.server.server_args',
        'batchgen.server.storage',
        'batchgen.server.worker_manager',
    ),
}

import asyncio
import concurrent.futures
import json
import logging
import math
import os
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from batchgen.server.agent_sessions import TurnError
from batchgen.server.intake_pool import IntakeEntry, IntakePool, Priority
from batchgen.server.io_struct import (
    BatchEndpoint,
    BatchObject,
    BatchRequestCounts,
    BatchRequestItem,
    BatchStatus,
    ChatCompletionRequest,
    CompletionRequest,
    FileObject,
    FilePurpose,
    FileStatus,
    StartupTransientObject,
    ToolCall,
    ToolCallFunction,
    batchgen_debug_refusal,
)
from batchgen.server.island_router import IslandRouter, startup_transient_contract
from batchgen.server.scheduling_pool import SchedulingPool
from batchgen.server.server_args import ServerArgs
from batchgen.server.storage import StorageManager
from batchgen.server.worker_manager import WorkerManager

logger = logging.getLogger(__name__)


def completion_prompt_to_text(prompt: str | List[str]) -> str:
    if isinstance(prompt, list):
        return "\n".join(prompt)
    return prompt


def _completion_text_offsets(tokenizer, entries, tokens, text):
    """Character positions in the returned text, including split UTF-8 tokens."""
    offsets = []
    ids = [entry[0] for entry in entries]
    offset = stable_offset = 0
    context = stable = 0
    for i, token in enumerate(tokens):
        offsets.append(offset)
        if offset == len(text):
            continue
        if stable == i and token and text.startswith(token, offset):
            offset += len(token)
        else:
            # Some decoders need preceding IDs for a space or a complete
            # code point. Keep the last settled span as decoding context.
            prefix = tokenizer.decode(ids[context:stable], skip_special_tokens=True) if stable else ""
            window = tokenizer.decode(ids[context:i + 1], skip_special_tokens=True)
            if window.startswith(prefix):
                delta = window[len(prefix):]
                start = stable_offset
            else:
                delta = tokenizer.decode(ids[:i + 1], skip_special_tokens=True)
                start = 0
            matched = 0
            while matched < len(delta) and start + matched < len(text):
                if delta[matched] != text[start + matched]:
                    break
                matched += 1
            offset = max(offset, start + matched)
            if not delta or matched < len(delta):
                continue
        context, stable, stable_offset = stable, i + 1, offset
    return offsets


def _render_batch_logprobs(tokenizer, entries, decoded_length, k, *, chat, text):
    """Render one host-side sampling record for every generated token."""
    if not isinstance(entries, (list, tuple)) or len(entries) != decoded_length:
        raise ValueError(f"expected logprobs for all {decoded_length} generated tokens")
    output = {"content": []} if chat else {
        "tokens": [], "token_logprobs": [], "top_logprobs": [],
    }
    for position, entry in enumerate(entries):
        if not isinstance(entry, (tuple, list)) or len(entry) != 4:
            raise ValueError(f"missing logprobs at generated token {position}")
        token_id, chosen, ids, values = entry
        if (not isinstance(ids, (tuple, list)) or not isinstance(values, (tuple, list))
                or len(ids) != k or len(values) != k):
            raise ValueError(f"expected {k} top_logprobs at generated token {position}")
        if not math.isfinite(chosen) or not all(map(math.isfinite, values)):
            raise ValueError(f"non-finite logprobs at generated token {position}")
        token = tokenizer.decode([token_id], skip_special_tokens=False)
        alternatives = [
            (tokenizer.decode([candidate], skip_special_tokens=False), value)
            for candidate, value in zip(ids, values)
        ]
        if chat:
            output["content"].append({
                "token": token,
                "logprob": chosen,
                "top_logprobs": [
                    {"token": text, "logprob": value} for text, value in alternatives
                ],
            })
        else:
            output["tokens"].append(token)
            output["token_logprobs"].append(chosen)
            # The completion API keys by decoded text. Keep the highest-ranked
            # candidate when multiple vocabulary entries decode identically.
            top = {}
            for candidate_text, value in alternatives:
                top.setdefault(candidate_text, value)
            output["top_logprobs"].append(top)
    if not chat:
        output["text_offset"] = _completion_text_offsets(tokenizer, entries, output["tokens"], text)
    return output


_INT32_MAX = np.iinfo(np.int32).max

# Build capability: only a worker that publishes every sampled token's
# logprobs through its completion outlet can advertise this at intake.
_WORKER_RETURNS_BATCH_LOGPROBS = True

# Threads that build a batch's prompt ids off the event loop. Native encode
# releases the GIL; template rendering does not, so more threads than cores
# buy nothing.
_PROMPT_BUILD_THREADS = max(1, min(8, os.cpu_count() or 1))
# A batch is split into this many contiguous chunks per thread, so a slow
# chunk does not leave the other threads idle while it finishes.
_PROMPT_BUILD_CHUNKS_PER_THREAD = 4
# A native batch encoder can parallelize internally. Bound the number of
# potentially long prompts materialized together in a single invocation.
_CHAT_BATCH_SIZE = 64


def prompt_ids_array(token_ids: Any) -> np.ndarray:
    """One prompt's token ids as the array that crosses the worker seam.

    A contiguous 1-D int32 array: it pickles as raw bytes onto the worker
    queue and the rank broadcast, and the trajectory book stores int32. A
    tokenizer that returns anything else for ONE prompt (a string, a nested
    list, an encoding dict, an id outside int32) is a server defect, so it
    raises TypeError and fails the batch instead of one request.
    """
    if not isinstance(token_ids, (list, tuple, np.ndarray)):
        raise TypeError(
            f"prompt token ids must be a flat sequence of ints, got "
            f"{type(token_ids).__name__}"
        )
    array = np.asarray(token_ids)
    if array.ndim != 1 or (array.size and array.dtype.kind not in "iu"):
        raise TypeError(
            f"prompt token ids must be a flat sequence of ints, got an "
            f"array of shape {array.shape} and dtype {array.dtype}"
        )
    if array.size and (array.min() < 0 or array.max() > _INT32_MAX):
        raise TypeError(
            f"prompt token ids must lie in [0, {_INT32_MAX}], got "
            f"[{array.min()}, {array.max()}]"
        )
    return np.ascontiguousarray(array, dtype=np.int32)


@dataclass(frozen=True)
class _MultimodalPrompt:
    input_ids: np.ndarray
    token_types: Any
    multimodal_inputs: Any
    media_digest: Optional[str] = None

    def __len__(self):
        return len(self.input_ids)


def _prompt_fields(prompt):
    if isinstance(prompt, _MultimodalPrompt):
        fields = {
            "input_ids": prompt.input_ids,
            "token_types": prompt.token_types,
            "multimodal_inputs": prompt.multimodal_inputs,
        }
        if prompt.media_digest is not None:
            fields["media_digest"] = prompt.media_digest
        return fields
    return {"input_ids": prompt}


def _prepare_media(messages):
    """Keep request objects reusable and record media in prompt order."""
    videos, media_types = [], []

    def prepare(part):
        kind = part.get("type")
        if kind == "tool_result":
            return dict(part, content=content(part.get("content")))
        if kind in ("video", "video_url"):
            from batchgen.sequence.video import decode_video, parse_video_source

            video = decode_video(*parse_video_source(part))
            videos.append(video)
            media_types.append(1)
            return {"type": "video", "video": video.frames, "video_metadata": video}
        if kind in ("image", "image_url"):
            media_types.append(0)
        elif kind != "text":
            raise ValueError(f"Unsupported multimodal part: {kind}")
        return part

    def content(value):
        return [prepare(part) for part in value] if isinstance(value, list) else value

    prepared = [dict(m, content=content(m["content"])) if "content" in m else m for m in messages]
    return prepared, media_types, videos


def _processor_output(result, model, media_types, videos):
    import torch

    if isinstance(result, Mapping):
        inputs = dict(result)
        ids, types = inputs.pop("input_ids"), inputs.pop("token_types")
    else:
        ids, types, inputs = result
    if isinstance(ids, torch.Tensor):
        if ids.device.type != "cpu" or ids.dtype != torch.int64:
            raise ValueError(f"{model}: expected CPU int64 input_ids tensor")
        ids = ids.numpy()
    if types is not None and (
        not isinstance(types, torch.Tensor) or types.device.type != "cpu" or types.dtype != torch.long
    ):
        raise ValueError(f"{model}: expected CPU int64 token_types tensor")
    if media_types and (types is None or not inputs):
        raise ValueError(f"Tokenizer for {model} did not prepare multimodal content")
    if media_types and ((types < -1).any() or (types >= 0).sum() < len(media_types)):
        raise ValueError("Expected token_types to mark each media item")
    if isinstance(inputs, Mapping):
        inputs = dict(inputs)
        for key in ("pixel_values", "grid_thw"):
            tensor = inputs.get(key)
            dtypes = (torch.bfloat16, torch.float32) if key == "pixel_values" else (torch.int64,)
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.device.type != "cpu"
                or not tensor.numel()
                or tensor.dtype not in dtypes
            ):
                raise ValueError(f"{model}: expected nonempty CPU {key} tensor with dtype in {dtypes}")
        if inputs["grid_thw"].shape != (len(media_types), 3):
            raise ValueError("Expected one grid_thw triple per media item")
        if "mrope_delta" in inputs and torch.as_tensor(inputs["mrope_delta"]).device.type != "cpu":
            raise ValueError(f"{model}: mrope_delta must be on the host")
        inputs["media_types"] = media_types
        if videos:
            digests = [video.source_digest for video in videos]
            inputs.setdefault("source_digests", digests)
            inputs.update(
                video_digests=digests,
                frame_indices=[video.frame_indices for video in videos],
                timestamps_sec=[video.timestamps_sec for video in videos],
                sample_fps=[video.sample_fps for video in videos],
                source_fps=[video.source_fps for video in videos],
            )
    elif videos:
        raise ValueError("Expected a multimodal mapping for video inputs")
    return ids, types, inputs


def _process_images(tokenizer, messages, model, image_count, template_kwargs):
    """The tokenizer declares image support by exposing process_multimodal."""
    process = getattr(tokenizer, "process_multimodal", None)
    if not callable(process):
        raise ValueError(f"Model {model!r} does not support multimodal image inputs")

    import torch

    with torch.no_grad():
        inputs = dict(process(messages, add_generation_prompt=True, **template_kwargs))
    for key in ("input_ids", "token_types", "pixel_values", "grid_thw"):
        tensor = inputs.get(key)
        dtypes = (torch.bfloat16, torch.float32) if key == "pixel_values" else (torch.int64,)
        if (not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
                or tensor.dtype not in dtypes):
            raise ValueError(f"{model}: expected CPU {key} tensor with dtype in {dtypes}")
    ids = inputs.pop("input_ids").numpy()
    types = inputs.pop("token_types")
    if ids.ndim != 1 or not ids.size or types.shape != ids.shape:
        raise ValueError(f"{model}: expected aligned, nonempty flat input_ids and token_types")
    if ids.min() < 0 or ids.max() > _INT32_MAX:
        raise ValueError(f"{model}: input_ids outside [0, {_INT32_MAX}]")
    if (types < -1).any() or (types >= 0).sum().item() < image_count:
        raise ValueError(f"{model}: token_types must mark image tokens and use -1 for text")
    if "mrope_delta" in inputs and torch.as_tensor(inputs["mrope_delta"]).device.type != "cpu":
        raise ValueError(f"{model}: mrope_delta must be on the host")
    grid = inputs["grid_thw"]
    pixels = inputs["pixel_values"]
    if grid.shape != (image_count, 3) or (grid <= 0).any():
        raise ValueError(f"{model}: expected a positive grid_thw triple per image")
    patches = sum(math.prod(row) for row in grid.tolist())
    if pixels.ndim < 2 or not pixels.numel() or len(pixels) not in (image_count, patches):
        raise ValueError(f"{model}: pixel_values must contain one row per image or patch")
    return _MultimodalPrompt(np.ascontiguousarray(ids), types, inputs)


def tokenizer_family_mismatch(
    request_model: str, served_model: str,
) -> Optional[str]:
    """Return an error when a request names another tokenizer family.

    The scheduler builds the prompt token ids with the tokenizer resolved
    from the request's ``model``; the worker serves those ids with the served
    checkpoint's vocabulary. A request from another tokenizer family would be
    encoded with that family's template, control markers and vocabulary.
    Family is the tokenizer type the registry resolves, so aliases of the
    served model still pass. A request name that resolves to no family is
    left to the tokenizer load.
    """
    from batchgen.config.tokenizer_registry import resolve_tokenizer_type

    served_family = resolve_tokenizer_type(served_model)
    if served_family is None:
        return (
            f"served model {served_model!r} resolves to no registered "
            f"tokenizer family"
        )
    request_family = resolve_tokenizer_type(request_model)
    if request_family is None or request_family == served_family:
        return None
    return (
        f"model {request_model!r} uses tokenizer family {request_family!r}, "
        f"but this server serves {served_model!r} with tokenizer family "
        f"{served_family!r}; send a model name of the {served_family!r} family"
    )


def parse_batch_file(
    content: bytes,
    served_model: Optional[str] = None,
) -> Tuple[bool, Optional[str], List[BatchRequestItem]]:
    """Validate and parse a JSONL batch file.

    With ``served_model`` set, a request whose model is a different tokenizer
    family than the served checkpoint is rejected.
    """
    try:
        lines = content.decode("utf-8").strip().split("\n")
    except UnicodeDecodeError:
        return False, "File must be UTF-8 encoded", []

    requests: List[BatchRequestItem] = []
    model_name: Optional[str] = None
    custom_id_lines: Dict[str, int] = {}

    for idx, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
            request = BatchRequestItem(**payload)
            if request.body.logprobs:
                if request.body.echo:
                    raise ValueError("echo with logprobs is unsupported for batch requests")
                if not _WORKER_RETURNS_BATCH_LOGPROBS:
                    raise ValueError("batch logprobs are unavailable in this worker build")
        except Exception as exc:
            return False, f"Line {idx}: {exc}", []

        # custom_id names the output line and, in pool mode, the in-flight
        # request; an empty one gets a unique index-based fallback.
        if request.custom_id:
            first = custom_id_lines.setdefault(request.custom_id, idx)
            if first != idx:
                return False, (
                    f"Line {idx}: duplicate custom_id {request.custom_id!r} "
                    f"(first on line {first})"
                ), []

        if isinstance(request.body, ChatCompletionRequest):
            current_model = request.body.model
        elif isinstance(request.body, CompletionRequest):
            current_model = request.body.model
        else:
            return False, f"Line {idx}: Unsupported request body", []

        if model_name is None:
            model_name = current_model
            if served_model is not None:
                mismatch = tokenizer_family_mismatch(current_model, served_model)
                if mismatch is not None:
                    return False, f"Line {idx}: {mismatch}", []
        elif model_name != current_model:
            return False, f"Line {idx}: Inconsistent model value", []

        requests.append(request)

    if not requests:
        return False, "Batch file cannot be empty", []
    return True, None, requests


def tracker_request_counts(tracker: Any) -> BatchRequestCounts:
    """The Batch API request_counts of a SchedulingPool batch tracker."""
    return BatchRequestCounts(
        total=tracker.total_requests,
        completed=tracker.completed_requests,
        failed=tracker.failed_requests,
    )


# Worker per-request error codes that describe the request itself; any other
# worker error on a turn is a server-side failure.
_TURN_REQUEST_ERROR_CODES = ("context_length_exceeded", "host_kv_capacity_exceeded")


def turn_timing_summary(timing: Dict[str, Optional[float]]) -> Dict[str, Any]:
    """Wall-clock stamps of one turn plus the per-leg durations in ms.

    Legs: HTTP receipt -> IntakePool submit -> admit message sent -> worker
    admit, worker admit -> worker completion (service), and worker completion
    -> completion routed -> HTTP response. ``overhead_ms`` is everything but
    the worker's service time. A leg whose stamp is missing is None.
    """
    def ms(start: str, end: str) -> Optional[float]:
        a, b = timing.get(start), timing.get(end)
        if a is None or b is None:
            return None
        return round((b - a) * 1000.0, 3)

    summary: Dict[str, Any] = dict(timing)
    summary["receipt_to_submit_ms"] = ms("http_received_at", "intake_submitted_at")
    summary["submit_to_admit_sent_ms"] = ms("intake_submitted_at", "admit_sent_at")
    summary["admit_sent_to_worker_admit_ms"] = ms("admit_sent_at", "worker_admitted_at")
    summary["submit_to_worker_admit_ms"] = ms("intake_submitted_at", "worker_admitted_at")
    summary["worker_admit_to_complete_ms"] = ms("worker_admitted_at", "worker_completed_at")
    summary["worker_complete_to_routed_ms"] = ms("worker_completed_at", "completion_routed_at")
    summary["routed_to_response_ms"] = ms("completion_routed_at", "http_responded_at")
    summary["worker_complete_to_response_ms"] = ms("worker_completed_at", "http_responded_at")
    before = ms("http_received_at", "worker_admitted_at")
    after = summary["worker_complete_to_response_ms"]
    summary["overhead_ms"] = (
        None if before is None or after is None else round(before + after, 3)
    )
    return summary


class _TurnWaiter:
    """One submitted turn waiting for its completion (scheduler-loop only)."""

    __slots__ = ("turn_id", "model", "session", "future", "timing", "on_routed")

    def __init__(self, turn_id, model, session, future, received_at,
                 on_routed=None) -> None:
        self.turn_id = turn_id
        self.model = model
        self.session = session
        self.future = future
        # Called on the loop when the completion is routed, before the future
        # resolves (the session registry marks the turn finished).
        self.on_routed = on_routed
        self.timing: Dict[str, Optional[float]] = {"http_received_at": received_at}


class BatchScheduler:
    """Async scheduler that executes batches sequentially."""

    # Response-channel items after which a worker generation sends nothing
    # more: the pump forwards one and exits. ``None`` (end-of-stream) is
    # terminal too. Every other item, including a per-request completion that
    # carries an ``error``, keeps the pump reading.
    _num_islands = 1
    _PUMP_TERMINAL_TYPES = frozenset({"pool_shutdown", "channel_error"})

    def __init__(
        self,
        storage: StorageManager,
        worker: WorkerManager,
        server_args: ServerArgs,
    ):
        self.storage = storage
        self.worker = worker
        self.server_args = server_args
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._task: Optional[asyncio.Task] = None
        self._stopped = asyncio.Event()
        self._tokenizer = None
        self._tokenizer_model: Optional[str] = None
        # The worker publishes the fixed token-pool-derived capacity after the
        # model context is known. Keep no independent row cap here.
        self._pool_mode = True
        self._max_intake_capacity = getattr(server_args, 'max_intake_capacity', 1_000_000)
        self._batch_timeout = 86400  # 24h default, matches completion_window
        self._num_islands = getattr(worker, "num_islands", 1)
        self._island_router = IslandRouter() if self._num_islands > 1 else None
        self._deployments: Dict[int, dict] = {}
        self._capacities: Dict[int, dict] = {}
        self._intake_pool = IntakePool(
            max_capacity=self._max_intake_capacity,
            # 256 tokens (4 x 64-token KV pages) clears standard chat/system
            # headers so unrelated prompts never collapse into one sticky group
            # while genuine shared-prefix cohorts still group cleanly.
            prefix_block_size=256 if self._island_router else 0,
        )
        self._scheduling_pool = SchedulingPool(capacity=0)
        self._trajectory_pool_info: Optional[Dict[str, Any]] = None
        self.max_model_len: Optional[int] = None
        # Published with max_model_len by the same worker message; report-only.
        self.startup_transient: Optional[List[StartupTransientObject]] = None
        self._deployment_ready = asyncio.Event()
        # Multi-island startup already broadcast init to obtain all capacities.
        self._pool_initialized = self._num_islands > 1
        self._completion_listener_task: Optional[asyncio.Task] = None
        self._drain_task: Optional[asyncio.Task] = None
        # Completion delivery is generation-scoped: one daemon pump thread per
        # worker generation owns the blocking read of that generation's
        # response queue and forwards items into this asyncio queue, which the
        # listener task consumes.  See _completion_pump.
        self._completion_inbox: Optional[asyncio.Queue] = None
        self._pump_lock = threading.Lock()
        self._pump_generation = 0
        self._pump_thread: Optional[threading.Thread] = None
        self._pump_stop: Optional[threading.Event] = None
        # Per-request metadata for building output JSONL in pool mode
        # Structure: {batch_id: {request_id: {custom_id, url, model}}}
        # where request_id is f"{custom_id}@{batch_id}"
        self._pool_request_meta: Dict[str, Dict[str, Dict[str, Any]]] = {}
        # Batches whose leftover intake entries the drain discarded; each is
        # logged once.
        self._stale_intake_batches: set = set()
        self._quiesced = threading.Event()
        self._quiesce_ack = threading.Event()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        # Per-turn path (POST /v1/turns). Each turn is a one-entry intake batch
        # keyed by its turn id; the completion listener resolves its waiter's
        # future directly, with no batch tracker and no output file.
        self._turn_waiters: Dict[str, _TurnWaiter] = {}
        # Aborted turns already sent to a worker. The worker still finishes
        # them (there is no worker-side cancel); their completion is dropped.
        self._detached_turns: set = set()
        # A turn submission wakes an idle drain at once instead of at its next
        # 0.1 s poll.
        self._intake_wakeup = asyncio.Event()
        # Why turn submission is refused (None while it is accepted). Set by a
        # worker fatal or restart, cleared when the restart resumes the
        # scheduler. Loop-confined, like _turn_waiters: written only by
        # _close_turn_gate / _open_turn_gate and read only by submit_turn, all
        # on the scheduler loop, so a submit is ordered either before a fatal
        # (and failed by it) or after it (and refused).
        self._turn_gate_closed: Optional[str] = None

    async def start(self) -> None:
        if self._task:
            return
        self._stopped.clear()
        self._loop = asyncio.get_running_loop()
        self._completion_inbox = asyncio.Queue()
        self._task = asyncio.create_task(self._run())
        # Start pool mode background tasks.  The startup path uses the same
        # mechanism as a restart: the first worker generation gets pump #1.
        self._ensure_completion_listener()
        self._start_completion_pump()
        self._drain_task = asyncio.create_task(
            self._drain_intake_to_worker()
        )

    async def wait_for_deployment(self) -> None:
        """Wait until the current worker generation publishes its verified L."""
        await self._deployment_ready.wait()

    async def stop(self) -> None:
        if not self._task:
            return
        self._stopped.set()
        # Ask the live pump to leave its read loop.  It is never joined: a
        # pump blocked on a truncated frame can never return, and it is a
        # daemon thread precisely so that cannot hold up process exit.
        with self._pump_lock:
            if self._pump_stop is not None:
                self._pump_stop.set()
            self._pump_stop = None
            self._pump_thread = None
        # Cancel all tasks (background pool tasks + main task)
        for task in [self._completion_listener_task, self._drain_task, self._task]:
            if task:
                task.cancel()
        for task in [self._completion_listener_task, self._drain_task, self._task]:
            if task:
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._task = None
        self._completion_listener_task = None
        self._drain_task = None
        executor = getattr(self, "_prompt_executor", None)
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
            self._prompt_executor = None

    def intake_pool_usage_pct(self) -> float:
        """Return intake pool usage as a fraction (0.0-1.0)."""
        cap = self._intake_pool.max_capacity
        return self._intake_pool.size() / cap if cap > 0 else 0.0

    def intake_pool_size(self) -> int:
        return self._intake_pool.size()

    def intake_pool_capacity(self) -> int:
        return self._intake_pool.max_capacity

    async def enqueue(self, batch_id: str) -> None:
        await self._queue.put(batch_id)

    def quiesce(self) -> None:
        """Stop dispatching new work while retaining the upstream queues."""
        self._quiesced.set()
        self._call_on_loop(self._clear_deployment, "retire deployment capacity")
        if self._loop is not None and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(asyncio.sleep(0), self._loop)
            self._quiesce_ack.wait(timeout=5)

    def _clear_deployment(self) -> None:
        self.max_model_len = None
        self.startup_transient = None
        self._deployment_ready.clear()
        self._trajectory_pool_info = None
        self._deployments.clear()
        self._capacities.clear()

    def resume(self) -> None:
        self._quiesced.clear()
        self._quiesce_ack.clear()
        # The restart that called this has replaced the failed generation;
        # turns are accepted again (queued behind any earlier fatal callback).
        self._call_on_loop(self._open_turn_gate, "reopen turn submission")

    def fail_in_flight(self, error_msg: str) -> int:
        return self._fail_all_active_batches(error_msg)

    def worker_generation_ready(self) -> None:
        # WorkerManager sends the generation's init message before this hook;
        # the drain task must not send a duplicate init after resume.
        self._pool_initialized = True
        # The new cohort writes to a new response queue, and the previous
        # generation's pump owns a queue that was abandoned with its cohort.
        # Completion delivery therefore has to be rebuilt here or no batch of
        # this generation can ever complete.  This runs on the restart's
        # thread, not the scheduler loop, so the task side is scheduled
        # through the loop.
        # Clear any late snapshots from the retiring generation before
        # accepting the new queue's first item.
        self._call_on_loop(self._clear_deployment, "reset generation capacity")
        self._start_completion_pump()
        loop = self._loop
        if loop is None or not loop.is_running():
            return
        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None
        if current_loop is loop:
            # Already on the scheduler loop. Waiting for a scheduled callback
            # here would deadlock, because this thread IS the one that would
            # have to run it.
            self._ensure_completion_listener()
            return
        ensured = threading.Event()

        def ensure_on_loop() -> None:
            try:
                self._ensure_completion_listener()
            finally:
                ensured.set()

        loop.call_soon_threadsafe(ensure_on_loop)
        if not ensured.wait(timeout=5.0):
            raise RuntimeError(
                "completion listener could not be re-armed for the new worker "
                "generation: the scheduler event loop did not run the "
                "scheduling callback"
            )

    def _ensure_completion_listener(self) -> None:
        """Start the completion listener task unless one is already running.

        Runs on the scheduler loop.  The listener serves every worker
        generation and ends only when the scheduler stops, so this is crash
        recovery: it recreates a listener task that died, and is otherwise a
        no-op.
        """
        task = self._completion_listener_task
        if task is not None and not task.done():
            return
        self._completion_listener_task = asyncio.create_task(
            self._pool_completion_listener()
        )

    def _start_completion_pump(self) -> None:
        """Supersede the previous generation's pump and start this one's.

        The pump captures the response queue object at start, so it can never
        reach into a later generation's channel, and it is a daemon thread so
        a read that can never return cannot block process exit.
        """
        with self._pump_lock:
            previous = self._pump_stop
            if previous is not None:
                previous.set()
            self._pump_generation += 1
            generation = self._pump_generation
            stop_event = threading.Event()
            self._pump_stop = stop_event
            thread = threading.Thread(
                target=self._completion_pump,
                args=(generation, self.worker.response_queue, stop_event),
                name=f"pool-completion-pump-{generation}",
                daemon=True,
            )
            self._pump_thread = thread
            thread.start()

    def stop_completion_pump(self) -> None:
        """Retire the live pump ahead of its channel being abandoned.

        Called (on the restart thread) before WorkerManager closes the old
        cohort's queues, so the pump treats the resulting read failure as
        retirement instead of a channel error.  The next generation's pump
        is started separately by worker_generation_ready().
        """
        with self._pump_lock:
            if self._pump_stop is not None:
                self._pump_stop.set()
            # Retire the generation itself, not only its reader: anything the
            # retired cohort's pump still forwards, or that already waits in
            # the inbox, now fails the generation check and is dropped instead
            # of acting during the restart.  _start_completion_pump advances
            # the generation again for the next cohort.
            self._pump_generation += 1

    def _completion_pump(
        self,
        generation: int,
        response_queue: Any,
        stop_event: threading.Event,
    ) -> None:
        """Forward one generation's worker responses to the scheduler loop.

        Owns the only blocking read of ``response_queue``.  It exits when the
        scheduler stops, when it is superseded by a later generation, or once
        it has forwarded a terminal item (``None``, ``pool_shutdown`` or
        ``channel_error``).  A completion that reports one request's error is
        not terminal: it is that request's result, and the generation keeps
        serving every other request.  A pump whose read never returns
        leaks one idle daemon thread and nothing else: it holds no lock, it
        cannot touch a later generation's queue, and whatever it forwards
        after supersession is dropped.
        """
        import queue as queue_mod

        logger.info("[POOL] Completion pump gen=%d started", generation)
        try:
            while not stop_event.is_set() and not self._stopped.is_set():
                try:
                    item = response_queue.get(timeout=1.0)
                except queue_mod.Empty:
                    continue
                except Exception as exc:
                    if stop_event.is_set() or self._stopped.is_set():
                        # The restart retired this channel before abandoning
                        # it; the failed read is the expected wake-up, not a
                        # live generation losing its channel.
                        logger.info(
                            "[POOL] Completion pump gen=%d exiting: "
                            "channel retired (%s)",
                            generation,
                            exc,
                        )
                        break
                    # The channel of a killed cohort is abandoned rather than
                    # drained, so a read on it can fail once it is closed.
                    # Report it as this generation's terminal item.
                    logger.error(
                        "[POOL] Completion pump gen=%d read failed: %s",
                        generation,
                        exc,
                        exc_info=True,
                    )
                    self._forward_completion(
                        generation,
                        {"type": "channel_error", "error": str(exc)},
                    )
                    break
                if (self._num_islands > 1 and isinstance(item, dict)
                        and item.get("generation") != self.worker.response_generation):
                    logger.warning("[POOL] Dropping stale island response from generation %s",
                                   item.get("generation"))
                    continue
                terminal = item is None or (
                    isinstance(item, dict)
                    and item.get("type") in self._PUMP_TERMINAL_TYPES
                )
                self._forward_completion(generation, item)
                if terminal:
                    break
        finally:
            logger.info("[POOL] Completion pump gen=%d stopped", generation)

    def _forward_completion(self, generation: int, item: Any) -> None:
        """Hand one item to the scheduler loop. Called on the pump thread."""
        loop = self._loop
        if loop is None:
            return
        try:
            loop.call_soon_threadsafe(self._offer_completion, generation, item)
        except RuntimeError:
            # The loop is closed; the scheduler is gone and so is the batch
            # state this item would have updated.
            logger.warning(
                "[POOL] Completion pump gen=%d dropped an item: "
                "the scheduler loop is closed",
                generation,
            )

    def _offer_completion(self, generation: int, item: Any) -> None:
        """Accept an item only from the live pump. Runs on the scheduler loop.

        The item is queued with its generation: an item accepted here can
        still be waiting in the inbox when a restart advances the generation,
        so the listener checks the tag again when it takes the item.
        """
        if generation != self._pump_generation:
            logger.warning(
                "[POOL] Dropping an item from superseded completion pump "
                "gen=%d (live generation is %d)",
                generation,
                self._pump_generation,
            )
            return
        inbox = self._completion_inbox
        if inbox is None:
            return
        inbox.put_nowait((generation, item))

    def pool_init_params(self) -> Dict[str, Any]:
        """Pool capacity for a worker generation's init message."""
        return {
            "max_output_len": getattr(self, "_pool_max_output_len", 4096),
        }

    async def _run(self) -> None:
        while not self._stopped.is_set():
            try:
                batch_id = await self._queue.get()
            except asyncio.CancelledError:
                break
            try:
                await self.wait_for_deployment()
                await self._process_batch(batch_id)
            except Exception:
                logger.exception("Batch %s failed", batch_id)
            finally:
                self._queue.task_done()

    async def _process_batch(self, batch_id: str) -> None:
        batch = self.storage.load_batch(batch_id)
        if not batch:
            logger.warning("Batch %s not found", batch_id)
            return
        if batch.status in {BatchStatus.CANCELLED, BatchStatus.CANCELLING}:
            logger.info(
                "Batch %s already cancelled, skipping execution", batch_id
            )
            return

        # POST /v1/batches refuses debug switches on a request; a batch stored
        # before the refusal existed (the store survives restarts) fails
        # here, before any of its requests reaches a worker.
        debug_refusal = batchgen_debug_refusal(batch.batchgen_debug)
        if debug_refusal is not None:
            logger.error("Batch %s: %s", batch_id, debug_refusal)
            self.storage.update_batch_status(
                batch_id, BatchStatus.FAILED, error=debug_refusal
            )
            return

        input_meta = self.storage.load_metadata(batch.input_file_id)
        if not input_meta:
            logger.error(
                "Input file %s not found for batch %s",
                batch.input_file_id,
                batch_id,
            )
            self.storage.update_batch_status(
                batch_id, BatchStatus.FAILED, error="Input file not found"
            )
            return

        input_path = self.storage.files_dir / batch.input_file_id
        if not input_path.exists():
            logger.error("Input file content missing at %s", input_path)
            self.storage.update_batch_status(
                batch_id, BatchStatus.FAILED, error="Input file content missing"
            )
            return

        started_at = int(time.time())
        self.storage.update_batch_status(
            batch_id, BatchStatus.IN_PROGRESS, started_at=started_at
        )
        # From here on the batch is IN_PROGRESS and only this method can move
        # it to a terminal status: _run's handler only logs. Any exception
        # below therefore ends here as FAILED with the error recorded;
        # otherwise the client polls an in_progress batch forever.
        try:
            prepared = await self._prepare_in_progress_batch(
                batch_id, batch, input_path
            )
            if prepared is None:
                return
            (requests, prompts, per_request_max_tokens, sampling_params,
             rejections) = prepared
            await self._process_batch_pool_mode(
                batch_id, batch, requests, prompts,
                per_request_max_tokens, sampling_params,
                rejections=rejections,
            )
        except Exception as exc:
            logger.exception(
                "Batch %s failed after it was marked in_progress", batch_id
            )
            # The exception can come after the pool registered the batch, so
            # its scheduler state is released with the status.
            self._discard_failed_batch(
                batch_id,
                f"Batch processing failed: {type(exc).__name__}: {exc}",
            )

    async def _prepare_in_progress_batch(
        self, batch_id: str, batch: Any, input_path: Any,
    ) -> Optional[
        Tuple[
            List[BatchRequestItem], List[Optional[np.ndarray | _MultimodalPrompt]],
            List[Optional[int]], List[Dict[str, Any]], Dict[int, str],
        ]
    ]:
        """Parse a batch already marked IN_PROGRESS and build its prompt ids.

        Returns (requests, prompts, per_request_max_tokens, sampling_params,
        rejections), or None after an expected rejection has set FAILED with
        its own message. Anything raised is turned into FAILED by
        _process_batch. A request the prompt construction rejects (an unknown
        chat role, a conversation the tokenizer cannot render faithfully, a
        malformed tool call) is in ``rejections`` by index and fails alone;
        the rest of the batch is served.

        Parsing, validation and every status update run on the event loop;
        only the prompt-id construction runs on worker threads
        (_build_prompts), so a large batch does not stall the loop.
        """
        with input_path.open("rb") as handle:
            content = handle.read()

        ok, error_message, requests = parse_batch_file(
            content, served_model=self.server_args.model
        )
        if not ok:
            self.storage.update_batch_status(
                batch_id, BatchStatus.FAILED, error=error_message
            )
            return None

        # One model per batch (parse_batch_file): resolve its tokenizer here,
        # on the loop, so the construction threads never touch the cache.
        tokenizer = self._get_tokenizer(requests[0].body.model)
        built = await self._build_prompts(requests, tokenizer)
        prompts, per_request_max_tokens, sampling_params, rejections = (
            self._convert_requests_to_worker_inputs(requests, built, batch)
        )
        del built
        # Log batch-level sampling param defaults
        if batch.temperature is not None or batch.top_p is not None or batch.top_k is not None:
            logger.warning(
                f"Batch {batch_id}: batch-level sampling params "
                f"(temperature={batch.temperature}, top_p={batch.top_p}, top_k={batch.top_k}) "
                f"serve as defaults only; per-request values take priority"
            )

        return (
            requests, prompts, per_request_max_tokens, sampling_params,
            rejections,
        )

    def _build_prompt(
        self, request: BatchRequestItem, tokenizer: Any, *, prepared_chat=None,
    ) -> Tuple[Optional[np.ndarray | _MultimodalPrompt], Optional[str]]:
        """One request's (prompt ids, None), or (None, reason) if it is rejected.

        The one prompt construction of both the batch path and the turn path.
        A ValueError rejects only this request; anything else propagates and
        fails the caller's batch or turn. It reads no scheduler state, so the
        batch path runs it on worker threads.
        """
        try:
            return self._construct_prompt(request, tokenizer, prepared_chat=prepared_chat), None
        except ValueError as exc:
            return None, f"{type(exc).__name__}: {exc}"

    def _prompt_build_executor(self) -> concurrent.futures.ThreadPoolExecutor:
        """The bounded pool _build_prompts runs on; created on first use."""
        executor = getattr(self, "_prompt_executor", None)
        if executor is None:
            executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=_PROMPT_BUILD_THREADS,
                thread_name_prefix="prompt-build",
            )
            self._prompt_executor = executor
        return executor

    async def _build_prompts(
        self, requests: List[BatchRequestItem], tokenizer: Any,
    ) -> List[Tuple[Optional[np.ndarray | _MultimodalPrompt], Optional[str]]]:
        """Every request's _build_prompt result, in request order.

        Runs on the bounded prompt-build pool in contiguous chunks, so the
        event loop keeps serving while a large batch is encoded. The first
        exception other than a rejection propagates to the caller.
        """
        if not requests:
            return []
        loop = asyncio.get_running_loop()
        executor = self._prompt_build_executor()
        prepare_batch = getattr(tokenizer, "prepare_chat_inputs_batch", None)
        if callable(prepare_batch) and any(
            isinstance(request.body, ChatCompletionRequest) for request in requests
        ):
            return await loop.run_in_executor(
                executor, self._build_chat_batches, requests, tokenizer, prepare_batch
            )
        chunks = _PROMPT_BUILD_THREADS * _PROMPT_BUILD_CHUNKS_PER_THREAD
        size = -(-len(requests) // chunks)

        def build_chunk(chunk: List[BatchRequestItem]):
            return [self._build_prompt(request, tokenizer) for request in chunk]

        parts = await asyncio.gather(*(
            loop.run_in_executor(executor, build_chunk, requests[i:i + size])
            for i in range(0, len(requests), size)
        ))
        return [result for part in parts for result in part]

    def _build_chat_batches(self, requests: List[BatchRequestItem], tokenizer: Any, prepare_batch):
        """One (ids, types, inputs) triple per conversation, in input order."""
        groups = {}
        results = {}

        def _flush_admit_group(rows, key):
            # Recreate the JSON options so a tokenizer mutating nested tool
            # schemas cannot alter the original requests during a retry.
            kwargs = json.loads(key)
            try:
                outputs = prepare_batch(
                    [messages for _, messages, _, _ in rows],
                    add_generation_prompt=True, **kwargs,
                )
            except ValueError as exc:
                # Only the single-request hook can identify which row failed
                # and attach the usual custom_id and rejection reason.
                if not callable(getattr(tokenizer, "prepare_chat_inputs", None)):
                    raise TypeError(
                        "prepare_chat_inputs_batch requires prepare_chat_inputs for per-request retry"
                    ) from exc
                logger.warning(
                    "Batch chat preparation raised ValueError; retrying %d requests individually",
                    len(rows),
                )
                for index, _, _, _ in rows:
                    results[index] = self._build_prompt(requests[index], tokenizer)
                return
            if len(outputs) != len(rows):
                raise RuntimeError(
                    f"prepare_chat_inputs_batch returned {len(outputs)} results for {len(rows)} prompts"
                )
            for (index, messages, media_types, videos), output in zip(rows, outputs, strict=True):
                if not isinstance(output, (tuple, list)) or len(output) != 3:
                    raise TypeError("Expected a batch chat result of (ids, types, inputs)")
                results[index] = self._build_prompt(
                    requests[index], tokenizer, prepared_chat=(messages, (output, media_types, videos)),
                )

        for index, request in enumerate(requests):
            body = request.body
            if not isinstance(body, ChatCompletionRequest):
                results[index] = self._build_prompt(request, tokenizer)
                continue
            try:
                messages, kwargs = body._template_inputs(prepare_inputs=True)
            except ValueError as exc:
                results[index] = None, f"{type(exc).__name__}: {exc}"
                continue
            try:
                messages, media_types, videos = _prepare_media(messages)
            except Exception as exc:
                results[index] = None, (
                    f"ValueError: request {request.custom_id!r}: the chat template rejected "
                    f"this conversation: {type(exc).__name__}: {exc}"
                )
                continue
            # Tool and schema key order can affect the rendered token stream.
            key = json.dumps(kwargs, ensure_ascii=False, separators=(",", ":"))
            rows = groups.setdefault(key, [])
            rows.append((index, messages, media_types, videos))
            if len(rows) == _CHAT_BATCH_SIZE:
                _flush_admit_group(rows, key)
                del groups[key]
        for key, rows in groups.items():
            _flush_admit_group(rows, key)
        return [results[i] for i in range(len(requests))]

    def _convert_requests_to_worker_inputs(
        self,
        requests: List[BatchRequestItem],
        built: List[Tuple[Optional[np.ndarray | _MultimodalPrompt], Optional[str]]],
        batch=None,
    ) -> Tuple[
        List[Optional[np.ndarray | _MultimodalPrompt]], List[Optional[int]], List[Dict[str, Any]],
        Dict[int, str],
    ]:
        """Convert batch requests to worker inputs with per-request sampling params.

        ``built`` holds each request's _build_prompt result, in request order.

        Returns:
            (prompts, per_request_max_tokens, sampling_params, rejections)
            where prompts holds each request's prompt token ids (see
            prompt_ids_array), per_request_max_tokens is a per-sequence list
            of max output token limits, sampling_params is a list of dicts with keys:
            temperature, top_p, top_k (per-request values take priority;
            batch-level values serve as defaults), and rejections maps the
            index of each request whose prompt cannot be constructed (a
            ValueError from validation or the chat template) to the reason.
            A rejected request's prompt is None; it fails on its own and
            never reaches a worker.
        """
        prompts: List[Optional[np.ndarray | _MultimodalPrompt]] = []
        per_request_max_tokens: List[Optional[int]] = []
        sampling_params: List[Dict[str, Any]] = []
        rejections: Dict[int, str] = {}

        # Batch-level defaults (fallback when per-request is None)
        batch_temp = batch.temperature if batch else None
        batch_top_p = batch.top_p if batch else None
        batch_top_k = batch.top_k if batch else None

        if len(built) != len(requests):
            raise RuntimeError(
                f"{len(built)} built prompts for {len(requests)} requests"
            )
        for index, (request, (prompt, reason)) in enumerate(zip(requests, built)):
            body = request.body
            current_max_tokens = getattr(body, "max_completion_tokens", None)
            if current_max_tokens is None:
                current_max_tokens = getattr(body, "max_tokens", None)
            if current_max_tokens is None and batch is not None:
                current_max_tokens = batch.max_decoding_length
            if reason is None:
                length = self.max_model_len
                if length is None:
                    raise RuntimeError("worker has not published deployment max_model_len")
                prompt_length = len(prompt)
                if prompt_length >= length:
                    reason = (
                        f"prompt has {prompt_length} tokens; deployment max_model_len={length} "
                        "must leave room for at least one completion token"
                    )
                else:
                    remaining = length - prompt_length
                    current_max_tokens = (
                        remaining if current_max_tokens is None
                        else min(current_max_tokens, remaining)
                    )
            if reason is not None:
                rejections[index] = reason
                prompt = None

            prompts.append(prompt)
            per_request_max_tokens.append(current_max_tokens)

            # Extract per-request sampling params with batch-level fallback
            req_temp = getattr(body, 'temperature', None)
            req_top_p = getattr(body, 'top_p', None)
            req_top_k = getattr(body, 'top_k', None)

            # Apply fallback: per-request → batch-level → None
            effective_temp = req_temp if req_temp is not None else batch_temp
            effective_top_p = req_top_p if req_top_p is not None else batch_top_p
            effective_top_k = req_top_k if req_top_k is not None else batch_top_k

            sampling_params.append({
                'temperature': effective_temp,
                'top_p': effective_top_p,
                'top_k': effective_top_k,
            })
            if batch is not None and getattr(body, "logprobs", None):
                sampling_params[-1]["logprobs_k"] = (
                    (body.top_logprobs or 0) if isinstance(body, ChatCompletionRequest)
                    else body.logprobs
                )

        return prompts, per_request_max_tokens, sampling_params, rejections

    def _construct_prompt(
        self, request: BatchRequestItem, tokenizer: Any, *, prepared_chat=None,
    ) -> np.ndarray | _MultimodalPrompt:
        """The prompt token ids for one request; ValueError rejects the request.

        A chat request uses the tokenizer's preparation hook when available.
        Otherwise it takes the ids the chat template defines
        (``apply_chat_template(tokenize=True)``); rendering to text and
        re-encoding is not the identity for templates defined on token
        segments. A completion request's text is encoded exactly as the
        worker encoded prompt text before ids crossed the seam.
        """
        body = request.body
        if isinstance(body, ChatCompletionRequest):
            if prepared_chat is None:
                messages, template_kwargs = body._template_inputs(
                    prepare_inputs=callable(getattr(tokenizer, "prepare_chat_inputs", None))
                )
                prepared = None
            else:
                messages, prepared = prepared_chat
                template_kwargs = {}
            try:
                if prepared is None and not callable(getattr(tokenizer, "prepare_chat_inputs", None)):
                    has_video = any(
                        part.get("type") in ("video", "video_url")
                        for message in messages if isinstance(message.get("content"), list)
                        for part in message["content"]
                    )
                    image_count = sum(
                        part.get("type") in ("image", "image_url")
                        for message in messages if isinstance(message.get("content"), list)
                        for part in message["content"]
                    )
                    if image_count and not has_video:
                        return _process_images(tokenizer, messages, body.model, image_count, template_kwargs)
                token_ids, types, inputs = self._chat_prompt_ids(
                    messages, body.model, tokenizer, prepared=prepared, **template_kwargs
                )
            except Exception as exc:
                # Attach the custom_id: the request fails with this reason,
                # and the id says which of N requests it was.
                custom_id = request.custom_id or "<no custom_id>"
                raise ValueError(
                    f"request {custom_id!r}: the chat template rejected "
                    f"this conversation: {type(exc).__name__}: {exc}"
                ) from exc
            ids = prompt_ids_array(token_ids)
            if types is not None and tuple(types.shape) != ids.shape:
                raise ValueError("Expected one token type per prompt token")
            if inputs is not None or types is not None:
                from batchgen.sequence.multimodal import media_identity

                digest = media_identity(inputs, types)
                return _MultimodalPrompt(ids, types, inputs, digest)
            return ids
        if isinstance(body, CompletionRequest):
            encoded = tokenizer(
                [completion_prompt_to_text(body.prompt)],
                return_tensors=None,
                truncation=False,
                padding=False,
                return_attention_mask=False,
            )
            (token_ids,) = encoded["input_ids"]
            return prompt_ids_array(token_ids)
        raise ValueError("Unsupported request body type")

    def _chat_prompt_ids(
        self, messages: List[dict], model: str, tokenizer: Any, *, prepared=None, **kwargs,
    ) -> tuple[Any, Any, Any]:
        """Return token IDs, optional 1-D CPU token types and model-owned media."""
        if prepared is not None:
            if isinstance(prepared, tuple) and len(prepared) == 3 and isinstance(prepared[1], list):
                result, media_types, videos = prepared
                return _processor_output(result, model, media_types, videos)
            ids, types, inputs = prepared
            return ids, types, inputs
        media_types, videos = [], []
        if any(isinstance(message.get("content"), list) for message in messages):
            messages, media_types, videos = _prepare_media(messages)
        prepare = getattr(tokenizer, "prepare_chat_inputs", None)
        if media_types and not callable(prepare):
            prepare = getattr(tokenizer, "process_multimodal", None)
        if callable(prepare):
            result = prepare(messages, add_generation_prompt=True, **kwargs)
            return _processor_output(result, model, media_types, videos)
        if media_types:
            raise ValueError(f"Tokenizer for {model} does not support multimodal chat inputs")
        if not hasattr(tokenizer, "apply_chat_template"):
            raise RuntimeError(
                f"Tokenizer for {model} does not support apply_chat_template"
            )
        ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, **kwargs
        )
        return ids, None, None

    def _parse_output(
        self,
        model: str,
        decoded_text: str,
    ) -> tuple[str, Optional[str], Optional[List[ToolCall]]]:
        """Apply the thinking/tool-call parsing in effect for this model.

        Returns:
            (content, reasoning_content, tool_calls)
        """
        content = decoded_text
        reasoning_content = None
        tool_calls = None

        tokenizer = self._get_tokenizer(model)
        if tokenizer is None:
            return content, reasoning_content, tool_calls

        parse_thinking, parse_tool_call = self._effective_output_parsing(
            tokenizer
        )

        if parse_thinking:
            try:
                reasoning_content, content = tokenizer.parse_thinking(content)
            except NotImplementedError:
                pass

        if parse_tool_call:
            try:
                raw_calls, content = tokenizer.parse_tool_calls(content)
                if raw_calls:
                    tool_calls = [
                        ToolCall(
                            id=c["id"],
                            type=c["type"],
                            function=ToolCallFunction(
                                name=c["function"]["name"],
                                arguments=c["function"]["arguments"],
                            ),
                        )
                        for c in raw_calls
                    ]
            except NotImplementedError:
                pass

        return content, reasoning_content, tool_calls

    def _effective_output_parsing(self, tokenizer: Any) -> tuple[bool, bool]:
        """(parse_thinking, parse_tool_call) for responses of this tokenizer.

        An explicit server flag (``--[no-]parse-thinking``,
        ``--[no-]parse-tool-call``) wins; an unset one (None) takes the
        model's declared default (``BaseTokenizer.parse_thinking_default`` /
        ``parse_tool_call_default``).
        """
        parse_thinking = self.server_args.parse_thinking
        if parse_thinking is None:
            parse_thinking = tokenizer.parse_thinking_default
        parse_tool_call = self.server_args.parse_tool_call
        if parse_tool_call is None:
            parse_tool_call = tokenizer.parse_tool_call_default
        return bool(parse_thinking), bool(parse_tool_call)

    def _get_tokenizer(self, model: str) -> Optional[Any]:
        """Load tokenizer for the given model.

        Uses BatchGen's tokenizer abstraction which removes the dependency
        on transformers.AutoTokenizer for supported models.

        The model name is used for pattern matching to select the appropriate
        tokenizer. Tokenizer files are loaded from the BatchGen package directory.
        """
        if self._tokenizer_model == model and self._tokenizer is not None:
            return self._tokenizer

        from batchgen.config.tokenizer_registry import load_tokenizer

        try:
            # Model name used for pattern matching; tokenizer loads from package dir
            tokenizer = load_tokenizer(model)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load tokenizer for {model}: {exc}"
            ) from exc

        self._tokenizer = tokenizer
        self._tokenizer_model = model
        parse_thinking, parse_tool_call = self._effective_output_parsing(
            tokenizer
        )
        logger.info(
            "Chat output parsing for %s: parse_thinking=%s (%s), "
            "parse_tool_call=%s (%s)",
            model,
            parse_thinking,
            "model default" if self.server_args.parse_thinking is None
            else "server flag",
            parse_tool_call,
            "model default" if self.server_args.parse_tool_call is None
            else "server flag",
        )
        return tokenizer

    # ============ Per-turn path (POST /v1/turns) ============

    def submit_turn(
        self,
        turn_id: str,
        body: Any,
        received_at: float,
        on_routed: Optional[Any] = None,
    ) -> _TurnWaiter:
        """Build one turn's prompt ids as the batch path does and submit it to the IntakePool.

        ``body`` is a validated TurnRequest. The turn becomes a one-entry intake
        batch keyed by ``turn_id``; the returned waiter's future resolves with
        the worker's completion item, and ``on_routed()`` (if given) runs
        synchronously just before it does. Raises TurnError for a request that
        cannot run (400), a full intake pool (429), or a worker pool that is
        not serving or has failed and not yet restarted (503). Runs on the
        scheduler loop: the gate check and the waiter registration below have
        no await between them, so a fatal's loop callback either sees this
        waiter or has already closed the gate.
        """
        pool_state = self.worker.state
        if pool_state != "serving":
            raise TurnError(
                503, "worker_not_serving",
                f"worker pool is not serving (state={pool_state}); retry later",
            )
        if self._turn_gate_closed is not None:
            raise TurnError(
                503, "worker_fatal",
                f"worker_fatal: {self._turn_gate_closed}; turns are refused "
                "until the worker pool restarts",
            )
        if body.n not in (None, 1):
            raise TurnError(
                400, "unsupported_n",
                f"a turn returns exactly one choice; n={body.n} is not supported",
            )
        if self.max_model_len is None:
            raise TurnError(503, "workers_not_ready", "deployment capacity is not ready")
        mismatch = tokenizer_family_mismatch(body.model, self.server_args.model)
        if mismatch is not None:
            raise TurnError(400, "model_mismatch", mismatch)
        item = BatchRequestItem.model_construct(
            custom_id=turn_id,
            method="POST",
            url=BatchEndpoint.CHAT_COMPLETIONS,
            body=body,
        )
        try:
            tokenizer = self._get_tokenizer(body.model)
            prompts, max_tokens, sampling_params, rejections = (
                self._convert_requests_to_worker_inputs(
                    [item], [self._build_prompt(item, tokenizer)]
                )
            )
        except Exception as exc:
            raise TurnError(
                400, "invalid_request",
                f"prompt construction failed: {type(exc).__name__}: {exc}",
            ) from exc
        if rejections:
            raise TurnError(
                400, "invalid_request",
                f"prompt construction failed: {rejections[0]}",
            )
        session = body.session
        entry = IntakeEntry(
            request_id=turn_id,
            batch_id=turn_id,
            raw_request={
                **_prompt_fields(prompts[0]),
                "max_tokens": max_tokens[0],
                "priority": 0,
                "sampling_params": sampling_params[0],
                "ignore_eos": bool(body.ignore_eos),
                "traj_id": session.traj_id,
                "session_id": session.session_id,
                "parent_session_id": session.parent_session_id,
            },
            priority=Priority.NORMAL,
        )
        waiter = _TurnWaiter(
            turn_id,
            body.model,
            session,
            asyncio.get_running_loop().create_future(),
            received_at,
            on_routed,
        )
        # Registered before the submit: the drain discards an intake entry that
        # belongs to neither a live batch nor a live turn.
        self._turn_waiters[turn_id] = waiter
        if not self._intake_pool.submit_batch(turn_id, [entry], Priority.NORMAL):
            del self._turn_waiters[turn_id]
            raise TurnError(
                429, "capacity_exceeded",
                f"Server at capacity ({self._intake_pool.size()}/"
                f"{self._intake_pool.max_capacity} requests in queue). Retry later.",
            )
        waiter.timing["intake_submitted_at"] = time.time()
        self._pool_max_output_len = max(
            getattr(self, "_pool_max_output_len", 0), max_tokens[0]
        )
        self._intake_wakeup.set()
        return waiter

    def cancel_turn(self, turn_id: str, reason: str) -> Optional[str]:
        """Cancel a submitted turn; its waiter fails with 409 turn_aborted.

        Returns "dequeued" when the turn was still in the IntakePool (it never
        reaches a worker), "detached" when it was already admitted, or None
        for a turn that is not pending. A detached turn runs to completion on
        the worker -- the worker has no per-request cancel, the same as
        /v1/batches/{id}/cancel -- and its completion is discarded. Runs on the
        scheduler loop.
        """
        waiter = self._turn_waiters.pop(turn_id, None)
        if waiter is None:
            return None
        removed = self._intake_pool.remove_batch_entries(turn_id)
        self._intake_pool.remove_batch_info(turn_id)
        outcome = "dequeued" if removed else "detached"
        if not removed:
            self._detached_turns.add(turn_id)
        if not waiter.future.done():
            waiter.future.set_exception(TurnError(
                409, "turn_aborted", f"turn {turn_id} was aborted: {reason}",
            ))
        logger.info("[TURN] %s cancelled (%s): %s", turn_id, outcome, reason)
        return outcome

    def _resolve_turn(self, turn_id: str, result: dict) -> None:
        """Hand a turn's completion item to its waiter. Runs on the loop."""
        routed_at = time.time()
        self._intake_pool.remove_batch_info(turn_id)
        if turn_id in self._detached_turns:
            self._detached_turns.discard(turn_id)
            logger.info("[TURN] %s: discarding the completion of an aborted turn", turn_id)
            return
        waiter = self._turn_waiters.pop(turn_id)
        waiter.timing["worker_admitted_at"] = result.get("admitted_at")
        waiter.timing["worker_completed_at"] = result.get("completed_at")
        waiter.timing["completion_routed_at"] = routed_at
        if waiter.on_routed is not None:
            # Same loop step as the resolution below: no abort can observe the
            # turn as routed-but-still-abortable.
            waiter.on_routed()
        if not waiter.future.done():
            waiter.future.set_result(result)

    def _fail_pending_turns(self, error_msg: str) -> None:
        """Fail every pending turn after a fatal worker error; refuse new ones.

        Callable from any thread (a restart's fail_in_flight runs off the
        loop), but every read, removal and resolution of _turn_waiters happens
        in one callback on the scheduler loop. That callback closes the turn
        gate and fails all waiters that exist when it runs, so a turn
        submitted after this call but before the callback is failed too, and
        one submitted after the callback is refused until resume().
        """
        self._call_on_loop(
            lambda: self._close_turn_gate(error_msg), "fail pending turns"
        )

    def _close_turn_gate(self, error_msg: str) -> None:
        """Refuse new turns and fail all pending ones. Runs on the loop."""
        self._turn_gate_closed = error_msg
        waiters = list(self._turn_waiters.values())
        self._turn_waiters.clear()
        for waiter in waiters:
            self._intake_pool.remove_batch_entries(waiter.turn_id)
            self._intake_pool.remove_batch_info(waiter.turn_id)
            if not waiter.future.done():
                waiter.future.set_exception(TurnError(
                    503, "worker_fatal", f"worker_fatal: {error_msg}",
                ))
        # A detached turn's worker generation is gone with its completion.
        self._detached_turns.clear()
        if waiters:
            logger.error(
                "[TURN] Failed %d pending turn(s): %s", len(waiters), error_msg
            )

    def _open_turn_gate(self) -> None:
        """Accept turns again after a restart resumed. Runs on the loop."""
        if self._turn_gate_closed is not None:
            logger.info(
                "[TURN] Turn submission reopened (closed by: %s)",
                self._turn_gate_closed,
            )
        self._turn_gate_closed = None

    def _call_on_loop(self, fn, what: str) -> None:
        """Run ``fn`` on the scheduler loop: now if already on it, else queued.

        Never runs ``fn`` on another thread. A stopped (not closed) loop keeps
        the callback queued; a closed loop has no turn left to serve, so the
        call is dropped with a log line.
        """
        loop = self._loop
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is not None and (loop is None or running is loop):
            fn()
            return
        if loop is None or loop.is_closed():
            logger.warning(
                "[TURN] Cannot %s: the scheduler loop is %s",
                what, "not started" if loop is None else "closed",
            )
            return
        try:
            loop.call_soon_threadsafe(fn)
        except RuntimeError:
            logger.warning(
                "[TURN] Cannot %s: the scheduler loop closed", what
            )

    def build_turn_response(self, waiter: _TurnWaiter, result: dict) -> dict:
        """The chat.completion body for a resolved turn, with BatchGen metadata.

        A worker per-request error raises TurnError: 400 when it describes the
        request (e.g. context_length_exceeded), 500 otherwise.
        """
        error = result.get("error")
        if error:
            code = error.get("code", "worker_error")
            status = 400 if code in _TURN_REQUEST_ERROR_CODES else 500
            logger.warning(
                "[TURN] %s failed on the worker: session=%s code=%s message=%s",
                waiter.turn_id, waiter.session.session_id, code,
                error.get("message", ""),
            )
            raise TurnError(status, code, error.get("message", ""))
        body = self._chat_completion_body(waiter.model, result, int(time.time()))
        cached = result.get("cached_tokens")
        body["usage"]["prompt_tokens_details"] = {"cached_tokens": cached}
        waiter.timing["http_responded_at"] = time.time()
        timing = turn_timing_summary(waiter.timing)
        session = waiter.session
        body["batchgen"] = {
            "turn_id": waiter.turn_id,
            "session": {
                "traj_id": session.traj_id,
                "session_id": session.session_id,
                "parent_session_id": session.parent_session_id,
            },
            "cached_tokens": cached,
            "computed_tokens": result.get("computed_tokens"),
            "timing": timing,
        }
        logger.info(
            "[TURN] %s done traj=%s session=%s parent=%s prompt=%s cached=%s "
            "computed=%s decoded=%s finish=%s receipt_to_submit_ms=%s "
            "submit_to_worker_admit_ms=%s worker_ms=%s "
            "worker_complete_to_response_ms=%s overhead_ms=%s",
            waiter.turn_id, session.traj_id, session.session_id,
            session.parent_session_id, result.get("prompt_length"), cached,
            result.get("computed_tokens"), result.get("decoded_length"),
            result.get("finish_reason"), timing["receipt_to_submit_ms"],
            timing["submit_to_worker_admit_ms"],
            timing["worker_admit_to_complete_ms"],
            timing["worker_complete_to_response_ms"], timing["overhead_ms"],
        )
        return body

    # ============ Pool Mode ============

    async def _process_batch_pool_mode(
        self,
        batch_id: str,
        batch: Any,
        requests: List[BatchRequestItem],
        prompts: List[Optional[np.ndarray | _MultimodalPrompt]],
        per_request_max_tokens: List[Optional[int]],
        sampling_params: List[Dict[str, Any]],
        rejections: Optional[Dict[int, str]] = None,
    ) -> None:
        """Process a batch in pool mode: push to IntakePool for async processing.

        All batches (including the first) go through IntakePool → drain task → worker.
        The drain task sends an "init" message on first drain, then admission messages.
        A request in ``rejections`` (index -> reason) never reaches the pool:
        it completes at once as a Batch API error item, and the rest of the
        batch is served.
        """
        rejections = dict(rejections or {})
        admitted = [i for i in range(len(requests)) if i not in rejections]
        max_tokens = max(
            (per_request_max_tokens[i] for i in admitted), default=0
        )

        # Register batch for completion tracking
        self._scheduling_pool.register_batch(
            batch_id=batch_id,
            total_requests=len(requests),
            output_path=str(
                self.storage.output_dir / f"{batch_id}_output.jsonl"
            ) if hasattr(self.storage, 'output_dir') else None,
        )
        # The validated request total is persisted once, at registration:
        # startup recovery of a batch this process leaves active rebuilds
        # completed/failed from its output items, but only this record keeps
        # the total.
        self.storage.update_request_counts(
            batch_id, BatchRequestCounts(total=len(requests))
        )

        # custom_id is unique only within one Batch, but the scheduling pool,
        # the worker's sequence uuids and completion routing span all batches:
        # scope the internal request id by batch (custom_id first keeps the
        # worker's truncated uuid logs readable).
        custom_ids = [
            req.custom_id or f"{batch_id}_req_{idx}"
            for idx, req in enumerate(requests)
        ]
        request_ids = [f"{custom_id}@{batch_id}" for custom_id in custom_ids]

        # Build IntakeEntry objects and push to IntakePool
        entries = []
        for idx in admitted:
            req = requests[idx]
            entries.append(IntakeEntry(
                request_id=request_ids[idx],
                batch_id=batch_id,
                raw_request={
                    **_prompt_fields(prompts[idx]),
                    "max_tokens": per_request_max_tokens[idx],
                    "priority": 0,  # TODO: support per-batch priority from API
                    "sampling_params": sampling_params[idx] if sampling_params else {},
                    # Per-request vendor extension, as in vLLM/SGLang.
                    "ignore_eos": bool(getattr(req.body, "ignore_eos", False)),
                },
                priority=Priority.NORMAL,
            ))
        accepted = (
            self._intake_pool.submit_batch(batch_id, entries, Priority.NORMAL)
            if entries else True
        )
        if not accepted:
            current = self._intake_pool.size()
            cap = self._intake_pool.max_capacity
            error_msg = (
                f"Server at capacity: intake pool has {current}/{cap} requests. "
                f"Batch with {len(entries)} requests rejected. Retry later."
            )
            logger.warning(f"[POOL] Batch {batch_id} rejected: {error_msg}")
            # The batch is already registered with the scheduling pool (and
            # its total persisted), so it fails through the single exit,
            # which releases that registration; the rejection added nothing
            # to the intake pool (submit_batch is all-or-nothing).
            self._discard_failed_batch(
                batch_id, f"capacity_exceeded: {error_msg}"
            )
            return
        # Store max_tokens for init message
        if not hasattr(self, '_pool_max_output_len'):
            self._pool_max_output_len = max_tokens
        else:
            self._pool_max_output_len = max(self._pool_max_output_len, max_tokens)

        # Store per-request metadata for output JSONL building
        self._pool_request_meta[batch_id] = {}
        for idx, req in enumerate(requests):
            self._pool_request_meta[batch_id][request_ids[idx]] = {
                "custom_id": custom_ids[idx],
                "url": req.url.value,
                "model": req.body.model,
            }
            if sampling_params and "logprobs_k" in sampling_params[idx]:
                self._pool_request_meta[batch_id][request_ids[idx]]["logprobs_k"] = (
                    sampling_params[idx]["logprobs_k"]
                )

        # Ensure the batch output items directory exists
        from pathlib import Path
        Path(self.server_args.incremental_output_dir).mkdir(
            parents=True, exist_ok=True
        )

        # A request whose prompt could not be constructed fails alone, as the
        # Batch API error item a worker-side rejection also produces.
        for idx, reason in sorted(rejections.items()):
            self._record_pool_result(
                batch_id,
                request_ids[idx],
                {"error": {"code": "invalid_prompt", "message": reason, "status_code": 400}},
            )

        logger.info(
            f"[POOL] Batch {batch_id}: {len(entries)} requests pushed to IntakePool "
            f"(total in pool: {self._intake_pool.size()})"
        )

        # Launch background task to wait for completion and finalize output.
        # Return immediately so the scheduler can process the next batch.
        asyncio.ensure_future(
            self._wait_and_finalize_batch(batch_id, requests)
        )

    @property
    def _result_lock(self):
        if "_io_lock" not in self.__dict__:
            self.__dict__.setdefault("_io_lock", threading.RLock())
        return self._io_lock

    async def _wait_and_finalize_batch(
        self,
        batch_id: str,
        requests: List[BatchRequestItem],
    ) -> None:
        """Background task: wait for a batch to complete, then finalize output.

        A batch whose tracker is gone was discarded by another failure path,
        which already persisted its status; this task then just ends.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._batch_timeout
        event = asyncio.Event()
        with self._result_lock:
            self.__dict__.setdefault("_result_events", {})[batch_id] = (loop, event)
        try:
            while True:
                with self._result_lock:
                    event.clear()
                    tracker = self._scheduling_pool.get_batch_tracker(batch_id)
                    if tracker is None:
                        return
                    if tracker.error:
                        self._discard_failed_batch(batch_id, str(tracker.error))
                        return
                    if tracker.is_complete:
                        try:
                            self._finalize_batch_output(batch_id, requests)
                        except Exception as exc:
                            logger.exception("[POOL] Could not publish batch %s", batch_id)
                            self._discard_failed_batch(batch_id, f"output: {exc}")
                        return
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        self._discard_failed_batch(
                            batch_id,
                            f"timeout: batch did not complete within {self._batch_timeout}s",
                        )
                        return
                try:
                    await asyncio.wait_for(event.wait(), remaining)
                except asyncio.TimeoutError:
                    # Recheck the tracker under lock for a racing completion.
                    continue
        finally:
            with self._result_lock:
                self._result_events.pop(batch_id, None)
                self._close_result_writer(batch_id)

    def _wake_result_waiter(self, batch_id: str) -> None:
        waiter = getattr(self, "_result_events", {}).get(batch_id)
        if waiter:
            loop, event = waiter
            loop.call_soon_threadsafe(event.set)

    def _close_result_writer(self, batch_id: str) -> None:
        writer = getattr(self, "_result_writers", {}).pop(batch_id, None)
        if writer is not None:
            try:
                writer.flush()
            finally:
                writer.close()

    def _discard_failed_batch(self, batch_id: str, error: str) -> None:
        """Persist a batch as FAILED and release the scheduler state it holds.

        The one place a registered batch is failed: the worker-fatal path
        (_fail_all_active_batches), the failed or timed-out wait in
        _wait_and_finalize_batch, an intake-capacity rejection in
        _process_batch_pool_mode, and an exception after IN_PROGRESS in
        _process_batch. It removes the queued intake entries and intake batch
        info, the batch tracker (with its completion dedup keys) and the
        per-request output metadata; absent state is skipped, so it is safe
        before the batch was registered and when called twice.

        The removed tracker's request_counts are persisted with the status:
        results that arrive later are dropped by the listener, so these are
        final. Without a tracker the persisted counts are kept.

        Scheduling slots are not freed here. A slot mirrors a sequence the
        worker still holds; it returns when the worker reports that request
        (the listener frees the slot and drops the late completion), or all at
        once in clear_active_slots after a worker fatal.
        """
        import threading
        with self.__dict__.setdefault("_io_lock", threading.RLock()):
            if getattr(self, "_result_events", None):
                self._wake_result_waiter(batch_id)
            try:
                if getattr(self, "_result_writers", None):
                    self._close_result_writer(batch_id)
            except Exception as exc:
                logger.exception("[POOL] Closing output for failed batch %s", batch_id)
                error = f"{error}, output close: {exc}"
            tracker = self._scheduling_pool.remove_batch_tracker(batch_id)
        purged = self._intake_pool.remove_batch_entries(batch_id)
        self._intake_pool.remove_batch_info(batch_id)
        self._pool_request_meta.pop(batch_id, None)
        counts = (
            {} if tracker is None
            else {"request_counts": tracker_request_counts(tracker)}
        )
        self.storage.update_batch_status(
            batch_id, BatchStatus.FAILED, error=error, **counts
        )
        logger.error(
            "[POOL] Batch %s marked FAILED: %s (%d queued requests discarded)",
            batch_id, error, purged,
        )

    async def _drain_intake_to_worker(self) -> None:
        """Background task: run the intake drain; any failure is fatal.

        Without a drain every queued and later request stays in_progress
        forever, and entries already popped from the IntakePool or holding a
        slot cannot be recovered: fail the active batches, then stop the server.
        """
        try:
            await self._drain_intake_loop()
        except Exception as exc:
            reason = f"Server intake drain failed: {type(exc).__name__}: {exc}"
            logger.exception("[POOL] %s", reason)
            try:
                self._fail_all_active_batches(reason)
            finally:
                self.worker.report_worker_fatal(reason)

    async def _drain_intake_loop(self) -> None:
        """Drain IntakePool → send admission messages to worker.

        On first drain, sends an "init" message to trigger worker initialization.
        Subsequent drains send "admit" messages with sequences.
        """
        logger.info("[POOL] Intake drain task started")
        while not self._stopped.is_set():
            if self._quiesced.is_set():
                self._quiesce_ack.set()
                await asyncio.sleep(0.05)
                continue
            if not self._deployment_ready.is_set():
                await asyncio.sleep(0.05)
                continue
            if self._intake_pool.is_empty():
                self._intake_wakeup.clear()
                try:
                    await asyncio.wait_for(self._intake_wakeup.wait(), timeout=0.1)
                except asyncio.TimeoutError:
                    pass
                continue

            # First drain: send init message to worker
            if not self._pool_initialized:
                init_msg = {"type": "init", **self.pool_init_params()}
                self.worker.request_queue.put(init_msg)
                self._pool_initialized = True
                logger.info("[POOL] Init message sent to worker")
                # Brief wait for worker to initialize before sending sequences
                await asyncio.sleep(1.0)

            # Drain from IntakePool (up to scheduling pool free slots)
            free_slots = self._scheduling_pool.num_free_slots()
            if free_slots <= 0:
                # DIAG: Log when drain is blocked by full scheduling pool
                if not hasattr(self, '_drain_blocked_logged'):
                    self._drain_blocked_logged = False
                if not self._drain_blocked_logged:
                    logger.warning(
                        f"[POOL] Drain blocked: scheduling pool full "
                        f"(active={self._scheduling_pool.num_active_slots()}, "
                        f"capacity={self._scheduling_pool._capacity}, "
                        f"intake={self._intake_pool.size()})"
                    )
                    self._drain_blocked_logged = True
                await asyncio.sleep(0.2)
                continue
            self._drain_blocked_logged = False

            drained = self._scheduling_pool.select_from_intake(
                self._intake_pool, max_n=free_slots
            )
            if not drained:
                await asyncio.sleep(0.1)
                continue
            drained = self._drop_stale_intake_entries(drained)
            if not drained:
                await asyncio.sleep(0)
                continue

            # Reserve the complete routing plan before publishing any admit.
            # An enqueue failure is fatal and clears the generation's ledger.
            if self._island_router is None:
                plan = [(0, entry) for entry in drained]
                queues = [self.worker.request_queue]
            else:
                plan = self._island_router.route(
                    drained, *self._scheduling_pool.island_loads()
                )
                queues = self.worker.request_queues
            admissions: Dict[int, list] = {}
            for island_id, entry in plan:
                if self._island_router is None:
                    self._scheduling_pool.allocate_slot(entry.request_id)
                else:
                    self._scheduling_pool.allocate_slot(
                        entry.request_id, island_id=island_id,
                        prompt_tokens=len(entry.raw_request["input_ids"]),
                    )
                admit_entries = admissions.setdefault(island_id, [])
                admit_entries.append({
                    "request_id": entry.request_id,
                    "input_ids": entry.raw_request["input_ids"],
                    "max_tokens": entry.raw_request["max_tokens"],
                    "batch_id": entry.batch_id,
                    "priority": entry.priority.value,
                    "sampling_params": entry.raw_request.get("sampling_params", {}),
                    "ignore_eos": entry.raw_request.get("ignore_eos", False),
                    # Agent-session identity; None for batch requests.
                    "traj_id": entry.raw_request.get("traj_id"),
                    "session_id": entry.raw_request.get("session_id"),
                    "parent_session_id": entry.raw_request.get("parent_session_id"),
                })
                if "multimodal_inputs" in entry.raw_request or "token_types" in entry.raw_request:
                    admit_entries[-1].update(
                        multimodal_inputs=entry.raw_request.get("multimodal_inputs"),
                        media_digest=entry.raw_request.get("media_digest"),
                        token_types=entry.raw_request.get("token_types"),
                    )

                    # Opaque model media has no portable content key. Give all
                    # ranks the same private namespace for this admission.
                    if (
                        entry.raw_request.get("media_digest") is None
                        and entry.raw_request.get("multimodal_inputs") is not None
                        and entry.raw_request["input_ids"].dtype == np.int32
                    ):
                        admit_entries[-1]["media_namespace"] = uuid.uuid4().bytes
            if self._quiesced.is_set():
                for entry in reversed(drained):
                    self._scheduling_pool.free_slot(entry.request_id)
                    self._intake_pool.requeue(entry)
                del admissions, admit_entries, drained, entry
                await asyncio.sleep(0)
                continue
            for island_id, entries in admissions.items():
                queues[island_id].put({"type": "admit", "entries": entries})
            if self._island_router is not None:
                for island_id, entry in plan:
                    self._island_router.record(entry, island_id)
            if self._turn_waiters:
                sent_at = time.time()
                for entry in drained:
                    waiter = self._turn_waiters.get(entry.batch_id)
                    if waiter is not None:
                        waiter.timing["admit_sent_at"] = sent_at
            logger.info(
                f"[POOL] Drained {len(drained)} entries to worker "
                f"(intake remaining: {self._intake_pool.size()}, "
                f"scheduling active: {self._scheduling_pool.num_active_slots()}, "
                f"free={self._scheduling_pool.num_free_slots()})"
            )
            # The drain coroutine can idle indefinitely after this message.
            del admissions, entries, admit_entries, plan, drained, entry

        logger.info("[POOL] Intake drain task stopped")

    def _drop_stale_intake_entries(
        self, drained: List[IntakeEntry]
    ) -> List[IntakeEntry]:
        """Keep only entries whose batch can still accept results.

        _fail_all_active_batches purges a failed batch's queued entries, but an
        entry selected before the failure can be requeued after it.  An entry
        whose batch tracker is gone, complete, or failed is discarded here,
        before any slot is allocated for it, and is never sent to a worker.
        """
        live: List[IntakeEntry] = []
        dropped: Dict[str, int] = {}
        for entry in drained:
            if entry.batch_id in self._turn_waiters:
                live.append(entry)
                continue
            tracker = self._scheduling_pool.get_batch_tracker(entry.batch_id)
            if (
                tracker is None
                or tracker.is_complete
                or getattr(tracker, "is_failed", False)
            ):
                dropped[entry.batch_id] = dropped.get(entry.batch_id, 0) + 1
                continue
            live.append(entry)
        for batch_id, count in dropped.items():
            if batch_id in self._stale_intake_batches:
                continue
            self._stale_intake_batches.add(batch_id)
            logger.warning(
                "[POOL] Discarding %d queued requests of batch %s: the batch "
                "is no longer active (failed, complete, or finalized)",
                count,
                batch_id,
            )
        return live

    def _fail_all_active_batches(self, error_msg: str) -> int:
        """Mark all in-progress batches as failed. Called on fatal listener error."""
        failed = 0
        for batch_id, tracker in list(self._scheduling_pool._batch_trackers.items()):
            if not tracker.is_complete and not getattr(tracker, 'is_failed', False):
                tracker.error = error_msg
                # A failed batch must send nothing more to any worker (its
                # queued intake entries would otherwise be admitted to the
                # next worker generation) and must hold no scheduler state.
                self._discard_failed_batch(
                    batch_id, f"worker_fatal: {error_msg}"
                )
                failed += 1
        self._fail_pending_turns(error_msg)
        clear_slots = getattr(self._scheduling_pool, "clear_active_slots", None)
        if clear_slots is not None:
            clear_slots()
        return failed

    async def _pool_completion_listener(self) -> None:
        """Background task: route per-request completions from the pump inbox.

        Routes each completion to the correct batch tracker and writes
        incremental output.  The blocking read of the worker response queue
        belongs to the generation's pump thread, never to this task: a read
        that can never return must not sit in the default executor, whose
        threads are not daemons and would keep the process from exiting.

        One listener serves every worker generation and never exits on a
        terminal item: a listener that ended with its generation could exit
        after the next generation's re-arm check saw it still running, leaving
        that generation with no consumer.  It ends only when the scheduler
        stops.  Each inbox item carries the generation of the pump that read
        it; an item of a superseded generation is dropped before it acts, so a
        stale terminal item can never fail or report the live generation.
        """
        logger.info("[POOL] Completion listener started")
        inbox = self._completion_inbox
        if inbox is None:
            raise RuntimeError(
                "completion listener started before the completion inbox "
                "existed; BatchScheduler.start() creates it"
            )
        while not self._stopped.is_set():
            try:
                generation, result = await asyncio.wait_for(
                    inbox.get(), timeout=1.0
                )
            except asyncio.TimeoutError:
                continue

            if generation != self._pump_generation:
                logger.info(
                    "[POOL] Dropping a queued item of superseded worker "
                    "generation %d (live generation is %d): %s",
                    generation,
                    self._pump_generation,
                    result.get("type") if isinstance(result, dict) else result,
                )
                continue

            if result is None:
                logger.info(
                    "[POOL] Worker generation %d sent its end-of-stream "
                    "sentinel",
                    generation,
                )
                continue

            # One malformed item must not end delivery for every later item:
            # routing failures are logged with their traceback and skipped.
            try:
                if isinstance(result, dict):
                    msg_type = result.get("type")
                    if msg_type == "completion":
                        request_id = result.get("request_id")
                        batch_id = result.get("batch_id")
                        if not request_id:
                            # A completion that names no request cannot be
                            # routed or counted against any batch.
                            self._fail_on_unknown_item(generation, result)
                            continue
                        # A completion carrying ``error`` is that one request's
                        # result (e.g. context_length_exceeded); it is routed
                        # like any other and written as an error item.
                        try:
                            if self._num_islands > 1:
                                self._scheduling_pool.free_slot(
                                    request_id, island_id=result["island_id"]
                                )
                            else:
                                self._scheduling_pool.free_slot(request_id)
                        except ValueError:
                            if self._num_islands == 1:
                                raise
                            self._fail_on_unknown_item(generation, result)
                            continue
                        except KeyError:
                            if self._num_islands > 1:
                                logger.warning("[POOL] Dropping uncommitted completion %s", request_id)
                                continue
                        # DIAG: Periodic slot status after completions
                        if not hasattr(self, '_completion_count'):
                            self._completion_count = 0
                        self._completion_count += 1
                        if self._completion_count % 500 == 0:
                            logger.warning(
                                f"[POOL] Completion #{self._completion_count}: "
                                f"active={self._scheduling_pool.num_active_slots()}, "
                                f"free={self._scheduling_pool.num_free_slots()}, "
                                f"intake={self._intake_pool.size()}"
                            )
                        if (
                            request_id in self._turn_waiters
                            or request_id in self._detached_turns
                        ):
                            # A turn: resolve its HTTP waiter; no batch tracker
                            # and no output file.
                            self._resolve_turn(request_id, result)
                            continue
                        if batch_id:
                            tracker = self._scheduling_pool.get_batch_tracker(
                                batch_id
                            )
                            if tracker is None or getattr(tracker, "is_failed", False):
                                # The batch failed or was discarded while the
                                # worker still ran this request. Its slot is
                                # freed above; its result must not reach the
                                # output file of a FAILED batch, nor recreate
                                # completion state for a removed tracker.
                                logger.warning(
                                    "[POOL] Dropping late completion of %s: "
                                    "batch %s is failed or discarded",
                                    request_id, batch_id,
                                )
                                continue
                        if batch_id:
                            batch_done = self._record_pool_result(
                                batch_id, request_id, result
                            )
                            if batch_done:
                                logger.info(f"[POOL] Batch {batch_id} completed")
                    elif msg_type == "channel_error":
                        # The generation's pump could not read its response queue.
                        # Same handling as the in-task read failure this replaced:
                        # the active batches are persisted as failed.  The pump
                        # has ended; the listener stays for the next generation.
                        error = result.get("error")
                        logger.error(
                            "[POOL] Completion listener fatal error: %s", error
                        )
                        self._fail_all_active_batches(f"Worker error: {error}")
                        if self._num_islands > 1:
                            self.worker.report_worker_fatal(f"Worker error: {error}", persisted=True)
                        continue
                    elif msg_type == "pool_shutdown":
                        error = result.get("error")
                        if error:
                            logger.error("[POOL] Worker fatal received: %s", error)
                            self._fail_all_active_batches(error)
                            # The scheduler has already persisted this fatal before
                            # notifying WorkerManager; persisted=True keeps monitor
                            # reconciliation from persisting it a second time.
                            self.worker.report_worker_fatal(error, persisted=True)
                        else:
                            logger.info("[POOL] Worker shutdown signal received")
                        continue
                    elif msg_type == "deployment_capacity":
                        if self._num_islands > 1:
                            self._accept_island_snapshot(generation, result)
                            continue
                        self._publish_deployment(result)
                    elif msg_type == "trajectory_pool_capacity":
                        if (
                            result.get("capacity_semantics_version") != 1
                            or "total_capacity" not in result
                        ):
                            reason = (
                                "Incompatible trajectory-pool capacity snapshot: "
                                "worker must publish capacity_semantics_version=1 "
                                "and total_capacity; refusing the legacy ambiguous "
                                "capacity field"
                            )
                            logger.error("[POOL] %s", reason)
                            self._fail_all_active_batches(reason)
                            self.worker.report_worker_fatal(reason)
                            continue
                        if self._num_islands > 1:
                            self._accept_island_snapshot(generation, result)
                            continue
                        total_capacity = int(result["total_capacity"])
                        if (self._trajectory_pool_info is None
                                and total_capacity != self._scheduling_pool.capacity):
                            self._scheduling_pool.set_capacity(total_capacity)
                        self._trajectory_pool_info = dict(result)
                        self._trajectory_pool_info["total_capacity"] = self._scheduling_pool.capacity
                    else:
                        self._fail_on_unknown_item(generation, result)
                else:
                    self._fail_on_unknown_item(generation, result)
            except Exception:
                logger.exception(
                    "[POOL] Completion listener failed to route an item of "
                    "generation %d; skipping it: %r",
                    generation,
                    result.get("type") if isinstance(result, dict) else result,
                )

        logger.info("[POOL] Completion listener stopped")

    def _accept_island_snapshot(self, generation: int, result: dict) -> None:
        try:
            self._record_island_snapshot(result)
        except (KeyError, TypeError, ValueError) as error:
            logger.error("[POOL] Invalid island publication: %s", error)
            self._fail_on_unknown_item(generation, result)

    def _record_island_snapshot(self, result: dict) -> None:
        """Collect both leader reports in either order. Only the first sizes slots."""
        island_id = result["island_id"]
        if not 0 <= island_id < self._num_islands or result["local_rank"] != 0:
            raise ValueError("capacity publication from unknown island or non-leader")
        if result["type"] == "deployment_capacity":
            self._deployments[island_id] = result
        else:
            if type(result["total_capacity"]) is not int or result["total_capacity"] <= 0:
                raise ValueError("invalid island trajectory pool capacity")
            previous = self._capacities.get(island_id)
            if previous and previous["total_capacity"] != result["total_capacity"]:
                logger.warning("[POOL] Ignoring changed total capacity for island %s", island_id)
                return
            self._capacities[island_id] = result
        if len(self._capacities) != self._num_islands:
            return
        snapshots = [self._capacities[i] for i in range(self._num_islands)]
        capacities = tuple(int(item["total_capacity"]) for item in snapshots)
        self._trajectory_pool_info = {
            "capacity_semantics_version": 1,
            "total_capacity": sum(capacities),
            "islands": snapshots,
        }
        if self._deployment_ready.is_set() or len(self._deployments) != self._num_islands:
            return
        leader = self._deployments[0]
        leader_transient = startup_transient_contract(leader["startup_transient"])
        for report in self._deployments.values():
            for key in ("max_model_len", "code_identity", "cohort"):
                if report[key] != leader[key]:
                    raise ValueError(f"inconsistent island deployment field {key}")
            if startup_transient_contract(report["startup_transient"]) != leader_transient:
                raise ValueError("inconsistent island deployment field startup_transient")
        self._scheduling_pool.set_island_capacities(capacities)
        self._publish_deployment(leader)

    def _publish_deployment(self, result: dict) -> None:
        transients = result["startup_transient"]
        if not isinstance(transients, list) or not transients:
            raise ValueError("worker published invalid startup_transient")
        transients = [
            StartupTransientObject.model_validate(item)
            for item in transients
        ]
        max_model_len = int(result["max_model_len"])
        if max_model_len < 2:
            raise ValueError("worker published invalid max_model_len")
        # What the generation runs is recorded (and logged)
        # before the deployment is ready, so it precedes every
        # request the generation serves.
        self.worker.record_code_identity(
            int(result["cohort"]), result["code_identity"]
        )
        # In multi-island mode the readiness consumer has already logged
        # each island leader with its own island_id.
        if self._num_islands == 1:
            self.worker.record_server_config(
                int(result["cohort"]), result["server_config"]
            )
        self.max_model_len = max_model_len
        self.startup_transient = transients
        self._deployment_ready.set()

    def _fail_on_unknown_item(self, generation: int, item: Any) -> None:
        """Fail the live generation on a response item outside the protocol.

        A worker generation sends completions (each naming its request), the
        trajectory-pool capacity snapshot and pool_shutdown; the pump adds
        channel_error and the end-of-stream ``None``.  Any other item means
        the server and the worker disagree on the protocol, so the in-flight
        requests can no longer be accounted for: the active batches are
        persisted as failed and the generation is reported down, the same
        handling as an incompatible capacity snapshot.  Ignoring the item
        would leave those batches in_progress with nothing to finish them.
        """
        reason = (
            f"Worker generation {generation} sent a response item of unknown "
            f"shape: {item!r:.500}"
        )
        logger.error("[POOL] %s", reason)
        self._fail_all_active_batches(reason)
        # Persisted above; persisted=True keeps monitor reconciliation from
        # persisting the same failure a second time.
        self.worker.report_worker_fatal(reason, persisted=True)

    def _record_pool_result(
        self, batch_id: str, request_id: str, result: dict
    ) -> bool:
        """Count one batch request's result and write its output item.

        The one place a batch request's outcome is decided, for worker
        completions and for requests rejected before admission alike: a
        result carrying ``error`` is a failure, and _write_pool_completion
        writes it as the Batch API error item; any other is a completion.
        The count comes first, and a result that is not counted (its batch is
        not tracked, or the request was already counted) writes nothing, so
        the output file holds exactly one item per counted request and
        request_counts never drift from it.

        Returns whether this was the last request of the batch.
        """
        batch_meta = self._pool_request_meta.get(batch_id)
        meta = batch_meta and batch_meta.get(request_id)
        if meta and "logprobs_k" in meta and not result.get("error"):
            try:
                rendered = _render_batch_logprobs(
                    self._get_tokenizer(meta["model"]), result.get("token_logprobs"),
                    result["decoded_length"], meta["logprobs_k"],
                    chat=meta["url"] == BatchEndpoint.CHAT_COMPLETIONS,
                    text=result.get("text", ""),
                )
                result = {**result, "logprobs": rendered}
            except (KeyError, ValueError, TypeError, RuntimeError) as exc:
                result = {"error": {
                    "code": "invalid_worker_logprobs", "status_code": 500,
                    "message": f"Cannot build requested logprobs: {exc}",
                }}
        # Cover both counting and appending so the last count cannot wake
        # publication while another request still has unwritten bytes.
        with self._result_lock:
            recorded = self._scheduling_pool.record_request_result(
                request_id, batch_id, failed=bool(result.get("error"))
            )
            if recorded is None:
                return False
            try:
                self._write_pool_completion(batch_id, request_id, result)
                if recorded:
                    self._close_result_writer(batch_id)
                    self._wake_result_waiter(batch_id)
            except Exception as exc:
                logger.exception("[POOL] Writing request %s failed", request_id)
                self._discard_failed_batch(batch_id, f"output: {exc}")
                return False
            return recorded

    def with_live_request_counts(self, batch: BatchObject) -> BatchObject:
        """``batch`` as a client sees it.

        While this process tracks the batch, its request_counts are the live
        counts of the tracker; once the batch leaves the tracker (finalized
        or failed) the counts persisted with its status are final.
        """
        tracker = self._scheduling_pool.get_batch_tracker(batch.id)
        if tracker is None:
            return batch
        return batch.model_copy(
            update={"request_counts": tracker_request_counts(tracker)}
        )

    def _write_pool_completion(
        self, batch_id: str, request_id: str, result: dict
    ) -> None:
        """Write a single completion to the batch output JSONL file.

        Builds an OpenAI-compatible BatchResultItem and appends it to
        {incremental_output_dir}/{batch_id}.jsonl.

        A worker that failed ONE request publishes an ``error`` on the
        completion instead of text (an over-context prompt, a reservation no
        Host pool can ever hold). Such a request gets the Batch API's error
        item -- ``response: null`` plus the worker's code and message -- not a
        200 with empty text, which is indistinguishable from a generation that
        legitimately produced nothing.
        """
        meta = self._pool_request_meta.get(batch_id, {}).get(request_id)
        if not meta:
            raise KeyError(f"No metadata for {request_id} in batch {batch_id}")

        error = result.get("error")
        if error:
            logger.error(
                "[POOL] Request %s of batch %s failed: %s",
                request_id, batch_id, error,
            )
            self._append_pool_result_item(
                batch_id,
                request_id,
                {
                    "id": f"batch_req_{uuid.uuid4().hex[:24]}",
                    "custom_id": meta["custom_id"],
                    "response": None,
                    "error": {
                        "code": error.get("code", "worker_error"),
                        "message": error.get("message", ""),
                        **({"status_code": error["status_code"]} if "status_code" in error else {}),
                    },
                },
            )
            return

        decoded_text = result.get("text", "")
        prompt_length = result.get("prompt_length", 0)
        decoded_length = result.get("decoded_length", 0)
        finish_reason = result.get("finish_reason", "stop")
        model = meta["model"]
        custom_id = meta["custom_id"]
        url = meta["url"]
        created_at = int(time.time())
        logprobs = result["logprobs"] if "logprobs_k" in meta else None

        # Build response body based on endpoint type
        if url == "/v1/chat/completions":
            body = self._chat_completion_body(model, result, created_at, logprobs=logprobs)
        else:
            body = {
                "id": f"cmpl-{uuid.uuid4().hex}",
                "object": "text_completion",
                "created": created_at,
                "model": model,
                "choices": [{
                    "index": 0,
                    "text": decoded_text,
                    "logprobs": logprobs,
                    "finish_reason": finish_reason,
                }],
                "usage": {
                    "prompt_tokens": prompt_length,
                    "completion_tokens": decoded_length,
                    "total_tokens": prompt_length + decoded_length,
                },
            }

        self._append_pool_result_item(batch_id, request_id, {
            "id": f"batch_req_{uuid.uuid4().hex[:24]}",
            "custom_id": custom_id,
            "response": {
                "status_code": 200,
                "request_id": f"req_{uuid.uuid4().hex}",
                "body": body,
            },
            "error": None,
        })

    def _chat_completion_body(
        self, model: str, result: dict, created_at: int, *, logprobs=None
    ) -> dict:
        """The chat.completion body for one worker completion item.

        ``finish_reason`` is the worker's (``stop``, ``length`` or
        ``repetition``) except that a generation which stopped on its own
        with parsed tool calls reports ``tool_calls``, as OpenAI-compatible
        clients expect. A truncated (``length``) or repetition-ended
        generation keeps its reason: it did not end at a completed call,
        and the model parsers already return an unterminated call as
        content rather than as a tool call.
        """
        decoded_text = result.get("text", "")
        prompt_length = result.get("prompt_length", 0)
        decoded_length = result.get("decoded_length", 0)
        finish_reason = result.get("finish_reason", "stop")
        content, reasoning_content, tool_calls = self._parse_output(
            model, decoded_text
        )
        message = {
            "role": "assistant",
            "content": content,
        }
        if reasoning_content is not None:
            message["reasoning_content"] = reasoning_content
        if tool_calls:
            message["tool_calls"] = [
                call.dict(exclude_none=True) for call in tool_calls
            ]
            if finish_reason == "stop":
                finish_reason = "tool_calls"
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": created_at,
            "model": model,
            "choices": [{
                "index": 0,
                "message": message,
                "logprobs": logprobs,
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": prompt_length,
                "completion_tokens": decoded_length,
                "total_tokens": prompt_length + decoded_length,
            },
        }

    def _append_pool_result_item(
        self, batch_id: str, request_id: str, result_item: dict
    ) -> None:
        """Append one BatchResultItem to the batch's incremental JSONL."""
        import threading
        from pathlib import Path

        line = json.dumps(result_item, ensure_ascii=False) + "\n"
        if "_io_lock" not in self.__dict__:
            self.__dict__.setdefault("_io_lock", threading.RLock())
        with self._io_lock:
            writers = self.__dict__.setdefault("_result_writers", {})
            writer = writers.get(batch_id)
            first = writer is None
            if writer is None:
                path = Path(self.server_args.incremental_output_dir) / f"{batch_id}.jsonl"
                writer = path.open("a", encoding="utf-8")
                writers[batch_id] = writer
            if writer.write(line) != len(line):
                raise OSError(f"Short write for request {request_id}")
            # Make the first item visible to incremental readers immediately.
            if first:
                writer.flush()

    @staticmethod
    def _publish_result(source: Path, target: Path) -> None:
        try:
            os.link(source, target)
            return
        except FileExistsError:
            raise
        except OSError as exc:
            logger.warning("[POOL] Hardlink to %s failed, copying: %s", target, exc)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
            temp_path = Path(tmp.name)
        try:
            shutil.copy2(source, temp_path)
            os.replace(temp_path, target)
        finally:
            temp_path.unlink(missing_ok=True)

    def _finalize_batch_output(
        self,
        batch_id: str,
        requests: List[BatchRequestItem],
    ) -> None:
        """Finalize batch output after all requests complete.

        Per-request output is written by _write_pool_completion as each request
        completes, into {incremental_output_dir}/{batch_id}.jsonl -- the only
        record of the batch's results, which this method publishes as the
        batch output file.
        This method writes the batch status, its final request_counts and
        the output file metadata.
        """
        tracker = self._scheduling_pool.get_batch_tracker(batch_id)
        output_file_id = f"file-{uuid.uuid4().hex}"

        self._close_result_writer(batch_id)
        source = Path(self.server_args.incremental_output_dir) / f"{batch_id}.jsonl"
        size = source.stat().st_size
        if not size and tracker.total_requests:
            raise ValueError(f"Empty output for batch {batch_id}")
        api_path = self.storage.files_dir / output_file_id
        output_path = self.storage.output_dir / f"{output_file_id}.jsonl"
        # POSIX cannot atomically publish two directory entries together.
        # Roll back each successful step until the batch status is durable.
        with ExitStack() as rollback:
            for target in (api_path, output_path):
                self._publish_result(source, target)
                rollback.callback(target.unlink, missing_ok=True)
            output_meta = FileObject(
                id=output_file_id,
                bytes=size,
                created_at=int(time.time()),
                filename=output_path.name,
                purpose=FilePurpose.BATCH_OUTPUT.value,
                status=FileStatus.PROCESSED.value,
                status_details=None,
                checksum=None,
            )
            rollback.callback(self.storage.delete_file_metadata, output_file_id)
            self.storage.save_metadata(output_file_id, output_meta.model_dump())
            updated = self.storage.update_batch_status(
                batch_id,
                BatchStatus.COMPLETED,
                completed_at=int(time.time()),
                output_file_id=output_file_id,
                request_counts=tracker_request_counts(tracker),
            )
            if updated is None:
                raise LookupError(f"Missing batch {batch_id} during publication")
            rollback.pop_all()

        # Clean up batch tracker, intake info, and request metadata
        self._scheduling_pool.remove_batch_tracker(batch_id)
        self._intake_pool.remove_batch_info(batch_id)
        self._pool_request_meta.pop(batch_id, None)
        logger.info(f"[POOL] Batch {batch_id} finalized")
