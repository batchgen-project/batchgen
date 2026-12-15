"""Chat request validation and prompt metadata lifetime."""

import pytest
import torch
from pydantic import ValidationError

from batchgen.sequence import SequenceEntry
from batchgen.server.io_struct import ChatCompletionRequest, ChatMessage


def test_text_and_multimodal_messages():
    parts = [
        {"type": "text", "text": "Describe this"},
        {"type": "image_url", "image_url": {"url": "https://example.org/image.png"}},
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

    payload = {"images": [object()]}
    mask = torch.tensor([-1, 0])
    seq = SequenceEntry("image", 1, 2, 1, multimodal_inputs=payload, token_types=mask)
    seq.reset_gpu_allocation()
    assert seq.multimodal_inputs is payload
    assert seq.token_types is mask
    seq.multimodal_inputs = seq.token_types = None
    assert seq.multimodal_inputs is seq.token_types is None
