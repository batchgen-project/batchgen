"""Chat request validation and prompt metadata lifetime."""

import asyncio
import base64
import multiprocessing
import pickle
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch
from pydantic import ValidationError

from batchgen.sequence import SequenceBatch, SequenceEntry, SequenceStatus
from batchgen.server.io_struct import ChatCompletionRequest, ChatMessage


def test_text_and_multimodal_messages():
    parts = [
        {"type": "text", "text": "Describe this"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}},
    ]
    assert ChatMessage(role="user", content="Hello").content == "Hello"
    assert ChatMessage(role="user", content=parts).content == parts


@pytest.mark.parametrize("effort", [None, "low", "medium", "high", "max", 1, 75, 100])
def test_reasoning_effort(effort):
    request = ChatCompletionRequest(model="example", messages=[], reasoning_effort=effort)
    assert request.reasoning_effort == effort


@pytest.mark.parametrize("effort", [0, 101, True, False, "bogus", "75", 75.0])
def test_invalid_reasoning_effort(effort):
    with pytest.raises(ValidationError, match="reasoning_effort"):
        ChatCompletionRequest(model="example", messages=[], reasoning_effort=effort)


def test_sequence_prompt_metadata():
    text = SequenceEntry("text", 0, 2, 1)
    assert text.multimodal_inputs is None
    assert text.token_types is None

    payload = {"images": [torch.ones(1)]}
    mask = torch.tensor([-1, 0])
    seq = SequenceEntry("image", 1, 2, 1, multimodal_inputs=payload, token_types=mask)
    seq.reset_gpu_allocation()
    assert seq.multimodal_inputs is payload
    assert seq.token_types is mask
    seq.status_transition(SequenceStatus.IN_PREFILL)
    assert seq.multimodal_inputs is payload
    seq.status_transition(SequenceStatus.PREFILLED)
    assert seq.multimodal_inputs is payload
    seq.status_transition(SequenceStatus.COMPLETED)
    assert seq.multimodal_inputs is seq.token_types is None


def test_text_and_unsupported_media():
    from batchgen.server.batch_scheduler import BatchScheduler
    from batchgen.worker.prefill_engine import PrefillEngine, _prefill_media

    scheduler = object.__new__(BatchScheduler)
    tokenizer = SimpleNamespace(apply_chat_template=lambda messages, **kwargs: [5])
    for kind in ("image_url", "audio"):
        with pytest.raises(ValueError, match="multimodal"):
            scheduler._chat_prompt_ids([{"content": [{"type": kind}]}], "test", tokenizer)
    assert scheduler._chat_prompt_ids(
        [{"content": [{"type": "text", "text": "hi"}]}], "test", tokenizer
    ) == ([5], None, None)
    text = SequenceEntry("text", 0, 1, 1)
    assert _prefill_media([text], [1]) == {}
    legacy = SimpleNamespace(run_prefill_model_pass=lambda ids, tails, layer_probe: ids)
    engine = SimpleNamespace(_model=legacy)
    ids = torch.tensor([5])
    kwargs = dict(lmhead_fp32=False, trace=None, layer_probe=None)
    assert PrefillEngine._run_prefill_model_pass(engine, ids, None, **kwargs) is ids
    with pytest.raises(TypeError, match="multimodal_inputs"):
        PrefillEngine._run_prefill_model_pass(engine, ids, None, multimodal_inputs=[1], **kwargs)


from dataclasses import dataclass


@dataclass
class _StubImageInput:
    tile_count: int
    patches: torch.Tensor
    rows: int
    cols: int
    types: torch.Tensor


def test_batch_intake_queue_and_dp8_prefill(tmp_path, monkeypatch):
    # Some suites reload io_struct. Build requests with the scheduler's classes.
    from batchgen.server.batch_scheduler import (
        BatchEndpoint, BatchRequestItem, BatchScheduler, ChatCompletionRequest,
    )
    from batchgen.worker.admission.intake import (
        IntakePolicy,
        assign_admitted_sequences_to_ranks,
    )
    from batchgen.worker.prefill_engine import PrefillEngine, _prefill_media

    class Tokenizer:
        def prepare_chat_inputs(self, messages, *, add_generation_prompt, **kwargs):
            assert add_generation_prompt
            url = messages[0]["content"][0]["image_url"]["url"]
            value = base64.b64decode(url.split(",")[1])[0]
            patches = torch.full((1, 3, 14, 14), value, dtype=torch.bfloat16)
            image = _StubImageInput(1, patches, 1, 1, torch.arange(4))
            return [7, 9, 9, 9, 9], torch.tensor([-1, 0, 1, 2, 3]), [image]

    async def dispatch(queue):
        args = SimpleNamespace(model="test", incremental_output_dir=str(tmp_path))
        storage = SimpleNamespace(update_request_counts=lambda batch_id, counts: None)
        scheduler = BatchScheduler(storage, SimpleNamespace(request_queue=queue), args)
        scheduler.max_model_len = 10
        scheduler._pool_initialized = True
        scheduler._deployment_ready.set()
        scheduler._scheduling_pool.set_capacity(8)
        scheduler._wait_and_finalize_batch = AsyncMock()
        requests = []
        for i in range(8):
            url = "data:image/png;base64," + base64.b64encode(bytes([i])).decode()
            body = ChatCompletionRequest(model="test", max_tokens=9, messages=[
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}
            ])
            requests.append(BatchRequestItem.model_construct(
                custom_id=str(i), method="POST", url=BatchEndpoint.CHAT_COMPLETIONS, body=body,
            ))
        built = [scheduler._build_prompt(req, Tokenizer()) for req in requests]
        prompts, budgets, sampling, rejected = scheduler._convert_requests_to_worker_inputs(requests, built)
        assert not rejected and budgets == [5] * 8
        await scheduler._process_batch_pool_mode(
            "b", SimpleNamespace(batchgen_debug=None), requests, prompts, budgets, sampling,
        )
        drain = asyncio.create_task(scheduler._drain_intake_loop())
        try:
            return await asyncio.to_thread(queue.get, True, 10)
        finally:
            scheduler._stopped.set()
            await drain

    queue = multiprocessing.get_context("spawn").Queue()
    try:
        message = asyncio.run(dispatch(queue))
    finally:
        queue.close()
        queue.join_thread()
    assert message["type"] == "admit"
    # Simulate the object broadcast with independent unpickles on each CPU rank.
    wire = pickle.dumps(message)
    monkeypatch.setenv("BATCHGEN_L2_BALANCE", "1")
    for rank in range(8):
        pool = SequenceBatch()
        ctx = SimpleNamespace(rank=rank, world_size=8)

        def bind(uuids, prompts, *, _pool=pool, _ctx=ctx):
            for uuid, prompt in zip(uuids, prompts, strict=True):
                _pool.get_sequence(uuid).bind_admitted_prompt(len(prompt))
            assign_admitted_sequences_to_ranks(uuids, _pool, rank_ctx=_ctx)

        IntakePolicy.admit_sequences_from_message(
            None, pickle.loads(wire), rank_ctx=ctx, pool=pool, bind_prompts=bind,
        )
        seq, = [s for s in pool if s.assigned_rank == rank]
        image, = seq.multimodal_inputs
        assert seq.uuid == f"{rank}@b"
        assert image.patches.dtype == torch.bfloat16 and (image.patches == rank).all()
        assert torch.equal(image.types, torch.arange(4))
        text = SequenceEntry("text", 8, 2, 1)
        rows = [text, seq, text]
        media = _prefill_media(rows, [2, 5, 2])
        assert _prefill_media(rows, [2, 5, 2], padded_width=5)["token_types"].tolist() == [
            [-1] * 5, [-1, 0, 1, 2, 3], [-1] * 5,
        ]
        with pytest.raises(ValueError, match="complete"):
            _prefill_media([seq], [4])

        def model_pass(ids, tails, *, layer_probe, multimodal_inputs, token_types, _seq=seq):
            assert tails.tolist() == [1, 8]
            assert multimodal_inputs == [None, _seq.multimodal_inputs, None]
            assert token_types.shape == ids.shape
            assert token_types.tolist() == [-1, -1, -1, 0, 1, 2, 3, -1, -1]
            return ids[tails]

        engine = SimpleNamespace(_model=SimpleNamespace(run_prefill_model_pass=model_pass))
        result = PrefillEngine._run_prefill_model_pass(
            engine, torch.tensor([1, 2, 7, 9, 9, 9, 9, 3, 4]), torch.tensor([1, 8]),
            lmhead_fp32=False, trace=None, layer_probe=None, **media,
        )
        assert result.tolist() == [2, 4]
        for replica in pool:
            replica.status_transition(SequenceStatus.IN_PREFILL)
            replica.status_transition(SequenceStatus.PREFILLED)
            assert replica.media_digest is not None
            replica.status_transition(SequenceStatus.COMPLETED)
            assert replica.token_types is replica.multimodal_inputs is None


@pytest.mark.parametrize("part", [
    {"type": "image", "data": "YQ=="},
    {"type": "image", "image": "data:image/png;base64,YQ=="},
    {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,YQ==", "fps": 2}},
    {"type": "video", "video": b"inline", "max_frames": 3},
])
def test_inline_media_parts(part):
    assert ChatMessage(role="user", content=[part]).content == [part]


@pytest.mark.parametrize("part", [
    {"type": "sound"},
    {"type": "video", "video": b"inline", "fps": 0},
    {"type": "image_url", "image_url": {"url": "https://example.org/image.png"}},
    {"type": "image", "source": {"url": "/local/file"}},
    {"type": "image", "data": "YQ==", "url": "/local/file"},
    {"type": "video_url", "video_url": {"url": "http://example.org/video.mp4"}},
    {"type": "tool_result", "content": [{"type": "video", "video": "local.mp4"}]},
])
def test_invalid_content_parts(part):
    with pytest.raises(ValidationError):
        ChatMessage(role="user", content=[part])


@pytest.mark.parametrize("hook", ["prepare_chat_inputs", "process_multimodal"])
def test_video_prompt_preparation(hook):
    from PIL import Image

    from batchgen.sequence.multimodal import media_identity
    from batchgen.server.batch_scheduler import BatchRequestItem, BatchScheduler, _prompt_fields

    scheduler = object.__new__(BatchScheduler)
    frames = [Image.new("L", (2, 2), i) for i in range(2)]
    parts = [{"type": "image", "data": "YQ=="},
             {"type": "video", "video": frames, "fps": 2, "max_frames": 1}]
    request = BatchRequestItem(
        custom_id="media", method="POST", url="/v1/chat/completions",
        body={"model": "fixture", "messages": [{"role": "user", "content": parts}]},
    )
    pixels = torch.ones(2, 3, 2, 2)

    def process(messages, *, add_generation_prompt, **kwargs):
        video = messages[0]["content"][1]
        assert add_generation_prompt and len(video["video"]) == 1
        assert video["video"][0].mode == "RGB"
        assert video["video_metadata"].total_frames == 2
        ids, types = torch.tensor([3, 5, 7]), torch.tensor([-1, 0, 1])
        inputs = dict(pixel_values=pixels, grid_thw=torch.ones(2, 3, dtype=torch.long))
        if hook == "prepare_chat_inputs":
            return ids.tolist(), types, inputs
        return dict(inputs, input_ids=ids, token_types=types)

    tokenizer = SimpleNamespace(**{hook: process})
    prompt = scheduler._construct_prompt(request, tokenizer)
    assert prompt.input_ids.tolist() == [3, 5, 7]
    inputs = prompt.multimodal_inputs
    assert inputs["media_types"] == [0, 1]
    assert inputs["video_digests"] == inputs["source_digests"]
    assert len(inputs["frame_indices"][0]) == len(inputs["timestamps_sec"][0]) == 1
    assert inputs["sample_fps"][0] > 0
    assert _prompt_fields(prompt)["media_digest"] == media_identity(inputs, prompt.token_types)
    pixels = pixels.to("meta")
    with pytest.raises(ValueError, match="CPU"):
        scheduler._construct_prompt(request, tokenizer)
