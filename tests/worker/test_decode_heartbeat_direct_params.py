import logging
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from batchgen.eventlog.counters import STEP_COUNTERS_INTERVAL_S
from batchgen.sequence import SequenceStatus
from batchgen.worker import decode_engine
from batchgen.worker.decode_engine import record_decode_step_heartbeat
from batchgen.worker.step_timing import new_decode_step_split
from tests.worker.test_decode_round_deps import make_deps


def _profile_log_suffix():
    return ""


@pytest.fixture
def heartbeat_inputs():
    return dict(
        deps=make_deps(
            rank_ctx=SimpleNamespace(rank=0),
            decode_state=SimpleNamespace(cumulative_decode_iterations=42),
            global_batch=SimpleNamespace(
                get_sequences_by_status=Mock(return_value=["finished-1"]),
            ),
            obs=SimpleNamespace(_warn_sampling_bad_rows=Mock()),
        ),
        decode_uuids=["active-1", "active-2"],
        step_counters=Mock(),
        heartbeat_last_time=100.0,
        heartbeat_tokens=23,
        step_split=new_decode_step_split(),
        forward_event_ring=SimpleNamespace(take_summary=Mock(return_value="")),
        pending_step=None,
        bad_rows_drain_due=False,
        sampling_residency=object(),
        profile_log_suffix=_profile_log_suffix,
        device_memory_query=None,
    )


@pytest.mark.parametrize("rank, now", [(0, 129.0), (1, 130.0)])
@pytest.mark.parametrize("drain_due", [False, True])
def test_step_without_a_heartbeat(
    monkeypatch, caplog, heartbeat_inputs, rank, now, drain_due,
):
    clock = Mock(return_value=now)
    monkeypatch.setattr(decode_engine, "time", SimpleNamespace(perf_counter=clock))
    heartbeat_inputs["deps"].rank_ctx.rank = rank
    heartbeat_inputs["bad_rows_drain_due"] = drain_due

    with caplog.at_level(logging.INFO):
        outcome = record_decode_step_heartbeat(**heartbeat_inputs)

    assert caplog.messages == []
    assert outcome.heartbeat_last_time == 100.0
    assert outcome.heartbeat_tokens == 25
    assert outcome.step_split is heartbeat_inputs["step_split"]
    assert outcome.bad_rows_drain_due is drain_due
    heartbeat_inputs["deps"].obs._warn_sampling_bad_rows.assert_not_called()
    heartbeat_inputs["forward_event_ring"].take_summary.assert_not_called()
    clock.assert_called_once_with()
    assert heartbeat_inputs["step_counters"].mock_calls == [
        call.add_step(now, 2),
        call.maybe_emit(now, STEP_COUNTERS_INTERVAL_S),
    ]


@pytest.mark.parametrize(
    "with_split, pending_step, drain_due, with_device",
    [
        (True, None, True, False),
        (False, object(), False, True),
        (False, None, False, True),
    ],
)
def test_elapsed_heartbeat(
    monkeypatch, caplog, heartbeat_inputs, with_split, pending_step, drain_due, with_device,
):
    clock = Mock(side_effect=[130.0, 131.25, 132.0])
    monkeypatch.setattr(decode_engine, "time", SimpleNamespace(perf_counter=clock))
    split = heartbeat_inputs["step_split"]
    split_text = ""
    if with_split:
        split[:] = [2.0, 52.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0,
                    2.0, 2.0, 2.0, 2.0, 2.0]
        split_text = (
            " step_ms=26.0 (setup 1.0, fwd_launch 2.0, kv_launch 3.0, "
            "readback 4.0, kv_drain 5.0, bookkeeping 6.0, control 1.0, "
            "scheduler 1.0, completion 1.0, boundary 1.0, loop 1.0)"
        )

    # mem_get_info reports free and total bytes.
    gib = 1024 ** 3
    device_query = Mock(return_value=(39 * gib, 191 * gib)) if with_device else None
    heartbeat_inputs.update(
        pending_step=pending_step,
        bad_rows_drain_due=drain_due,
        device_memory_query=device_query,
    )

    with caplog.at_level(logging.INFO):
        outcome = record_decode_step_heartbeat(**heartbeat_inputs)

    device_text = (
        " dev_mem_used_gib=152.00 dev_mem_total_gib=191.00"
        if with_device else " dev_mem_used_gib=nodevice dev_mem_total_gib=nodevice"
    )
    assert caplog.messages == [
        f"[DECODE] step=42 active=2 finished=1 tok/s=0.80{split_text}{device_text}"
    ]
    assert outcome.heartbeat_last_time == 132.0
    assert outcome.heartbeat_tokens == 0
    assert outcome.step_split == new_decode_step_split()
    if with_split:
        assert outcome.step_split is not split
    else:
        assert outcome.step_split is split
    heartbeat_inputs["deps"].global_batch.get_sequences_by_status.assert_called_once_with(
        SequenceStatus.COMPLETED
    )
    heartbeat_inputs["forward_event_ring"].take_summary.assert_called_once_with()
    assert heartbeat_inputs["step_counters"].mock_calls == [
        call.add_step(130.0, 2),
        call.maybe_emit(130.0, STEP_COUNTERS_INTERVAL_S),
    ]
    if device_query is not None:
        device_query.assert_called_once_with()

    warn = heartbeat_inputs["deps"].obs._warn_sampling_bad_rows
    if pending_step is None:
        warn.assert_called_once_with(heartbeat_inputs["sampling_residency"])
        assert outcome.bad_rows_drain_due is drain_due
    else:
        warn.assert_not_called()
        assert outcome.bad_rows_drain_due is True
