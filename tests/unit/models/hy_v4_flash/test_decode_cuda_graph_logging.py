"""CPU checks for the HY4 Flash decode graph activation marker."""
import logging
from unittest.mock import Mock

import pytest
import torch

from batchgen.models.hy.hy_v4_flash import decode_cuda_graph as graphs


@pytest.mark.parametrize("rank", [None, 0, 1])
def test_capture_logs_once_on_rank_zero(monkeypatch, caplog, rank):
    manager = Mock()
    manager.has_graph.return_value = True
    manager.replay.return_value = {"logits": object()}
    monkeypatch.setattr(graphs, "CUDAGraphManager", Mock(return_value=manager))
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: rank is not None)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
    examples = {}
    for size in (4, 1):
        ids = Mock(shape=(size,), ndim=1, dtype=torch.long, device=torch.device("cuda"))
        ids.numel.return_value = size
        examples[size] = {"input_ids": ids}

    caplog.set_level(logging.INFO, logger=graphs.__name__)
    ladder = graphs.FlashDecodeGraphs()
    ladder.capture(examples, Mock())
    marker = "[HY4_FLASH_DECODE_GRAPH]"
    messages = [message for message in caplog.messages if marker in message]
    if rank in (None, 0):
        assert len(messages) == 1
        assert messages[0].startswith(
            f"{marker} rank=0 captured whole-model decode ladder "
            "(buckets=[1, 4] regimes=dense+sparse) in "
        )
    else:
        assert not messages

    caplog.clear()
    ladder.replay(regime="dense", **examples[4])
    assert marker not in caplog.text
