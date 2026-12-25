"""CPU tests for the scheduler's optional batched chat tokenizer."""

import asyncio
import threading

import numpy as np
import torch
import pytest

from tests.test_prompt_token_id_seam import _real_scheduler, bs, io_struct


def _request(i, *, completion=False, content=None, **kwargs):
    body = {"model": "example", "max_tokens": 3, **kwargs}
    if completion:
        body["prompt"] = str(i)
    else:
        body["messages"] = [
            {"role": "user", "content": str(i) if content is None else content}
        ]
    return io_struct.BatchRequestItem(
        custom_id=f"item-{i}", method="POST", body=body,
        url="/v1/completions" if completion else "/v1/chat/completions",
    )


class _Tokenizer:
    def __init__(self):
        self.groups = []
        self.singles = []
        self.thread = threading.get_ident()

    def __call__(self, texts, **kwargs):
        return {"input_ids": [[int(texts[0])]]}

    def prepare_chat_inputs(self, messages, **kwargs):
        text = messages[0]["content"]
        self.singles.append((text, kwargs))
        if text == "bad":
            raise ValueError("invalid conversation")
        return [int(text)], None, None

    def prepare_chat_inputs_batch(self, messages_list, **kwargs):
        assert threading.get_ident() != self.thread
        texts = [messages[0]["content"] for messages in messages_list]
        self.groups.append((texts, kwargs))
        if "bad" in texts:
            raise ValueError("one of the conversations is invalid")
        return [([int(text)], None, None) for text in texts]


def _build(requests, tokenizer):
    scheduler = _real_scheduler()
    scheduler.max_model_len = 32
    try:
        built = asyncio.run(scheduler._build_prompts(requests, tokenizer))
        return scheduler._convert_requests_to_worker_inputs(requests, built)
    finally:
        scheduler._prompt_build_executor().shutdown()


def test_group_effective_chat_options_and_scatter_back_to_request_order():
    tokenizer = _Tokenizer()
    options = dict(
        tools=[{"type": "function", "function": {"name": "sum"}}],
        response_format={"type": "json_object"},
        reasoning_effort="high", clear_thinking=True, preserve_thinking=False,
    )
    requests = [
        _request(0, thinking=True, **options),
        _request(1, completion=True),
        _request(2, **options),
        _request(3, enable_thinking=True, temperature=0.1, **options),
        _request(4, **{**options, "reasoning_effort": 80}),
        _request(5, **{**options, "response_format": {"type": "text"}}),
        _request(6, **{**options, "tools": []}),
        _request(7, **{**options, "preserve_thinking": True}),
    ]
    prompts, _, sampling, rejections = _build(requests, tokenizer)
    assert not rejections and not tokenizer.singles
    assert [ids.tolist() for ids in prompts] == [[i] for i in range(8)]
    assert all(ids.dtype == np.int32 for ids in prompts)
    assert sampling[3]["temperature"] == 0.1
    assert len(tokenizer.groups) == 6
    assert tokenizer.groups[0] == (
        ["0", "3"],
        dict(add_generation_prompt=True, enable_thinking=True, thinking=True, **options),
    )


def test_schema_key_order_is_part_of_the_rendered_prompt():
    tokenizer = _Tokenizer()
    requests = [
        _request(0, response_format={"schema": {"x": 1, "y": 2}}),
        _request(1, response_format={"schema": {"y": 2, "x": 1}}),
    ]
    _build(requests, tokenizer)
    assert [texts for texts, _ in tokenizer.groups] == [["0"], ["1"]]


def test_template_only_tokenizer_keeps_its_previous_arguments():
    class TemplateOnly:
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            assert tokenize and add_generation_prompt
            return [int(messages[0]["content"])]

    prompts, _, _, rejected = _build(
        [_request(7, response_format={"type": "text"}, reasoning_effort="low")], TemplateOnly(),
    )
    assert not rejected and prompts[0].tolist() == [7]


def test_only_bad_chunk_retries_and_rejections_match_single_requests(caplog):
    size = bs._CHAT_BATCH_SIZE
    requests = [
        _request(i, content="bad" if i in (size, size + 3) else None, thinking=False,
                 tools=[{"type": "function", "function": {"name": "sum"}}],
                 response_format={"type": "json_object"}, reasoning_effort="low")
        for i in range(2 * size + 1)
    ]
    tokenizer = _Tokenizer()
    prompts, limits, params, rejected = _build(requests, tokenizer)
    single = _Tokenizer()
    single.prepare_chat_inputs_batch = None
    expected, expected_limits, expected_params, expected_rejections = _build(requests, single)
    assert (limits, params, rejected) == (expected_limits, expected_params, expected_rejections)
    assert rejected.keys() == {size, size + 3}
    assert f"item-{size}" in rejected[size]
    for actual, reference in zip(prompts, expected, strict=True):
        np.testing.assert_equal(actual, reference)
    assert [len(rows) for rows, _ in tokenizer.groups] == [size, size, 1]
    assert tokenizer.singles == single.singles[size:2 * size]
    assert "retrying" in caplog.text


def test_retry_preserves_original_kwargs_even_if_batch_hook_mutates_them():
    tokenizer = _Tokenizer()

    def mutating_hook(_messages, **kwargs):
        kwargs["tools"][0]["function"]["name"] = "changed"
        raise ValueError("retry")

    tokenizer.prepare_chat_inputs_batch = mutating_hook
    requests = [_request(i, tools=[{"function": {"name": "sum"}}]) for i in range(2)]
    _build(requests, tokenizer)
    assert [opts["tools"][0]["function"]["name"] for _, opts in tokenizer.singles] == ["sum", "sum"]


def test_failed_chunk_requires_a_single_request_hook():
    tokenizer = _Tokenizer()
    tokenizer.prepare_chat_inputs = None
    tokenizer.apply_chat_template = lambda *_a, **_kw: [42]
    with pytest.raises(TypeError, match="requires prepare_chat_inputs"):
        _build([_request(0, content="bad")], tokenizer)


def test_batch_output_preserves_media_and_per_request_validation():
    parts = [{"type": "tool_result", "content": [{"type": "image", "data": "YQ=="}]}]
    tokenizer = _Tokenizer()
    media = (torch.ones(1),)
    types = torch.tensor([-1, 0])
    tokenizer.prepare_chat_inputs_batch = lambda *_args, **_kwargs: [
        ([8, 9], types, media), ([3], None, None), ([2], types, media),
    ]
    prompts, _, _, rejected = _build([_request(i, content=parts) for i in range(3)], tokenizer)
    assert prompts[0].input_ids.tolist() == [8, 9]
    assert prompts[0].token_types is types and prompts[0].multimodal_inputs is media
    assert "item-1" in rejected[1] and "multimodal" in rejected[1]
    assert rejected[2] == "ValueError: Expected one token type per prompt token"
    assert not tokenizer.singles


@pytest.mark.parametrize("output,error", [
    ([], RuntimeError), ([None], TypeError), ([([[1]], None, None)], TypeError),
    (RuntimeError("internal failure"), RuntimeError),
])
def test_broken_batch_contract_fails_without_retry(output, error):
    tokenizer = _Tokenizer()

    def broken(*args, **kwargs):
        if isinstance(output, Exception):
            raise output
        return output

    tokenizer.prepare_chat_inputs_batch = broken
    with pytest.raises(error):
        _build([_request(0)], tokenizer)
    assert not tokenizer.singles


def test_batch_video_digest_matches_single_and_isolates_distinct_sources():
    from PIL import Image

    requests = [
        _request(i, content=[{"type": "video", "video": [Image.new("L", (2, 2), i)]}])
        for i in range(2)
    ]

    def prepare(messages, **kwargs):
        part = messages[0]["content"][0]
        assert part["video"][0].mode == "RGB"
        assert part["video_metadata"].total_frames == 1
        # Identical processor tensors and tokens leave only source metadata to distinguish rows.
        return [8], torch.tensor([0]), {
            "pixel_values": torch.ones(1, 3, 2, 2),
            "grid_thw": torch.ones(1, 3, dtype=torch.long),
        }

    tokenizer = _Tokenizer()
    tokenizer.prepare_chat_inputs_batch = lambda rows, **kw: [prepare(row) for row in rows]
    batched, _, _, rejected = _build(requests, tokenizer)
    assert not rejected and not tokenizer.singles
    tokenizer.prepare_chat_inputs_batch = None
    tokenizer.prepare_chat_inputs = prepare
    single, _, _, rejected = _build(requests, tokenizer)
    assert not rejected
    assert batched[0].media_digest != batched[1].media_digest
    assert [p.media_digest for p in batched] == [p.media_digest for p in single]
