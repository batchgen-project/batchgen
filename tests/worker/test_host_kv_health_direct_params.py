from dataclasses import FrozenInstanceError, fields
from inspect import Parameter, signature
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from batchgen.worker import decode_engine
from batchgen.worker.decode_engine import (
    HostKVHealthLogOutcome,
    record_host_kv_health,
)
from tests.worker.test_decode_round_deps import make_deps


def test_host_kv_health_direct_params_contract():
    parameters = signature(record_host_kv_health).parameters
    assert tuple(parameters) == ("deps", "hkv_last_time")
    assert parameters["hkv_last_time"].kind is Parameter.KEYWORD_ONLY
    assert all(param.default is Parameter.empty for param in parameters.values())

    outcome = HostKVHealthLogOutcome(hkv_last_time=100.0)
    assert tuple(field.name for field in fields(outcome)) == ("hkv_last_time",)
    with pytest.raises(FrozenInstanceError):
        outcome.hkv_last_time = 130.0


def test_elapsed_host_kv_health(monkeypatch):
    actions = Mock()
    actions.perf_counter.side_effect = [130.0, 131.25]
    monkeypatch.setattr(
        decode_engine, "time", SimpleNamespace(perf_counter=actions.perf_counter)
    )

    outcome = record_host_kv_health(
        make_deps(rank_ctx=SimpleNamespace(local_rank=0, node_id=3), kv_engine=actions),
        hkv_last_time=100.0,
    )

    assert outcome == HostKVHealthLogOutcome(hkv_last_time=131.25)
    assert actions.mock_calls == [
        call.perf_counter(),
        call._log_host_kv_health(node_id=3),
        call.perf_counter(),
    ]


@pytest.mark.parametrize("local_rank, now, clock_reads", [(0, 129.0, 1), (1, 130.0, 0)])
def test_step_without_host_kv_health(monkeypatch, local_rank, now, clock_reads):
    clock = Mock(return_value=now)
    kv_engine = Mock()
    monkeypatch.setattr(decode_engine, "time", SimpleNamespace(perf_counter=clock))

    outcome = record_host_kv_health(
        make_deps(rank_ctx=SimpleNamespace(local_rank=local_rank, node_id=3), kv_engine=kv_engine),
        hkv_last_time=100.0,
    )

    assert outcome == HostKVHealthLogOutcome(hkv_last_time=100.0)
    kv_engine._log_host_kv_health.assert_not_called()
    assert clock.mock_calls == [call()] * clock_reads
