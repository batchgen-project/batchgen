"""Pooled physical selections become request-local host target history."""
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from batchgen.contracts.spec_algorithm import CapturedHiddenStates
from batchgen.worker.spec_tap_store import SpecHiddenTapStore


@pytest.mark.parametrize("starts", [(0, 0), (2, 3)])
@pytest.mark.parametrize("reverse_rows", [False, True])
def test_shared_prefix_candidates_survive_for_both_pooled_requests(starts, reverse_rows):
    store = SpecHiddenTapStore((7,))
    # Noncontiguous physical slots; only the first two keys are shared.
    requests = [("a", [9, 5, 7, 40], starts[0]),
                ("b", [9, 5, 19, 21, 22], starts[1])]
    if reverse_rows:
        requests.reverse()
    rows, key_slots, causal_starts, selections, expected = [], [], [], [], {}
    offset = 0
    for uuid, slots, start in requests:
        if start:
            store.capture(uuid, {7: torch.ones(start, 3)}, torch.arange(start), start - 1)
        count = len(slots) - start
        rows.append((uuid, offset, offset + count, start))
        causal_starts.extend([len(key_slots)] * count)
        key_slots.extend(slots)
        own = []
        foreign = 19 if uuid == "a" else 7
        for position in range(start, len(slots)):
            # Include a future key, another request's key, and invalid sentinels.
            selections.append([9, 5, slots[-1], foreign, -1, 100])
            own.append([0, 1 if position >= 1 else -1,
                        len(slots) - 1 if position == len(slots) - 1 else -1,
                        -1, -1, -1, -1, -1])
        expected[uuid] = torch.tensor(own, dtype=torch.int32)
        offset += count
    taps = CapturedHiddenStates({7: torch.ones(offset, 3)}, capture_spec=store.capture_spec)
    taps.selections = {77: (torch.tensor(selections, dtype=torch.int32),
                            torch.tensor(key_slots, dtype=torch.int64),
                            torch.tensor(causal_starts, dtype=torch.int32))}

    @contextmanager
    def capture(*args):
        yield taps

    with store.prefill_capture(SimpleNamespace(config=SimpleNamespace(index_topk=8)),
                               capture, rows, torch.arange(offset)):
        pass

    for uuid, slots, start in requests:
        actual = store.entries[uuid].selections[77]
        assert actual.shape == (len(slots), 8)
        torch.testing.assert_close(actual[start:], expected[uuid])
        # Every causally available shared-prefix candidate survives in BOTH rows.
        torch.testing.assert_close(actual[max(start, 1):, :2],
                                   torch.tensor([0, 1], dtype=torch.int32).expand(len(slots) - max(start, 1), 2))
        if start:
            prefix = torch.arange(8, dtype=torch.int32).expand(start, 8)
            torch.testing.assert_close(actual[:start],
                                       torch.where(prefix <= torch.arange(start)[:, None], prefix, -1))
