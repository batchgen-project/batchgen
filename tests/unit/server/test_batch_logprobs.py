import importlib
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from batchgen.worker.token_logprobs import TokenLogprobHistory


@pytest.fixture(scope="module")
def scheduler_module():
    # Import the real scheduler and request schemas without starting the HTTP
    # package or loading the worker manager's CUDA-only dependencies.
    package = ModuleType("batchgen.server")
    package.__path__ = [str(Path(__file__).resolve().parents[3] / "batchgen/server")]
    modules = {
        package.__name__: package,
        "batchgen.server.worker_manager": SimpleNamespace(WorkerManager=object),
        "batchgen.server.server_args": SimpleNamespace(ServerArgs=object),
    }
    with patch.dict(sys.modules, modules):
        return importlib.import_module("batchgen.server.batch_scheduler")


def batch_line(endpoint, fields):
    prompt = {"prompt": "hi"} if endpoint == "completions" else {
        "messages": [{"role": "user", "content": "hi"}],
    }
    return json.dumps({
        "url": "/v1/" + endpoint, "method": "POST", "custom_id": "row",
        "body": {"model": "model", **prompt, **fields},
    }).encode()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("k", [0, 1, 8])
def test_sample_logprobs_match_fp32_reference(dtype, k):
    logits = torch.randn(5, 97, generator=torch.Generator().manual_seed(41)).to(dtype)
    reference = torch.log_softmax(logits.float(), -1)
    values, ids = torch.topk(reference, k)
    selected = logits.argmin(dim=-1)  # The chosen token can be outside the top k.
    history = TokenLogprobHistory(k)
    for i, row in enumerate(logits):
        history.stage(i, row, selected[i])
        history.commit(i, int(selected[i]))
        token, chosen, alternatives, scores = history.records[i]
        assert token == selected[i].item()
        assert chosen == reference[i, token].item()
        assert alternatives == ids[i].tolist()
        assert scores == values[i].tolist()


def test_only_committed_positions_survive_readback_and_owner_change():
    first, second = TokenLogprobHistory(1), TokenLogprobHistory(1)
    row = torch.tensor([0.5, 1.0])
    token = row.argmax()
    first.stage(0, row, token)
    first.stage(1, row, token)
    first.commit(0, 1)
    assert set(first.records) == {0}
    second.stage(1, row, token)
    second.commit(1, 1)
    second.merge(first.records)
    assert second.records[0] == second.records[1]
    second.commit(2, 1)  # Consecutive identical IDs cannot hide a missing step.
    second.stage(3, row, token)
    second.commit(3, 0)
    assert second.records[2] is None and second.records[3] is None


@pytest.mark.parametrize(("endpoint", "fields", "error"), [
    ("completions", {"logprobs": 9}, "8"),
    ("chat/completions", {"logprobs": True, "top_logprobs": 9}, "8"),
    ("completions", {"logprobs": 1, "echo": True}, "echo"),
    ("chat/completions", {"logprobs": True, "echo": True}, "echo"),
])
def test_parse_refuses_invalid_logprobs(scheduler_module, endpoint, fields, error):
    ok, reason, requests = scheduler_module.parse_batch_file(batch_line(endpoint, fields))
    assert not ok and not requests
    assert "logprobs" in reason and error in reason


@pytest.mark.parametrize("endpoint", ["completions", "chat/completions"])
def test_unavailable_worker_refused_at_intake(scheduler_module, monkeypatch, endpoint):
    monkeypatch.setattr(scheduler_module, "_WORKER_RETURNS_BATCH_LOGPROBS", False)
    value = True if endpoint == "chat/completions" else 1
    ok, reason, _ = scheduler_module.parse_batch_file(batch_line(endpoint, {"logprobs": value}))
    assert not ok and "logprobs are unavailable" in reason


@pytest.mark.parametrize(("endpoint", "value"), [("completions", 0), ("chat/completions", False)])
def test_disabled_request_keeps_sampling_params(scheduler_module, endpoint, value):
    ok, reason, requests = scheduler_module.parse_batch_file(batch_line(endpoint, {"logprobs": value}))
    assert ok, reason
    scheduler = scheduler_module.BatchScheduler.__new__(scheduler_module.BatchScheduler)
    scheduler.max_model_len = 32
    batch = SimpleNamespace(temperature=None, top_p=None, top_k=None, max_decoding_length=2)
    _, _, params, _ = scheduler._convert_requests_to_worker_inputs(requests, [([1], None)], batch)
    assert set(params[0]) == {"temperature", "top_p", "top_k"}


@pytest.mark.parametrize(("endpoint", "fields", "k"), [
    ("completions", {"logprobs": 8}, 8),
    ("chat/completions", {"logprobs": True, "top_logprobs": 8}, 8),
    ("chat/completions", {"logprobs": True}, 0),
])
def test_request_routes_requested_k(scheduler_module, endpoint, fields, k):
    ok, reason, requests = scheduler_module.parse_batch_file(batch_line(endpoint, fields))
    assert ok, reason
    scheduler = scheduler_module.BatchScheduler.__new__(scheduler_module.BatchScheduler)
    scheduler.max_model_len = 32
    batch = SimpleNamespace(temperature=None, top_p=None, top_k=None, max_decoding_length=2)
    _, _, params, _ = scheduler._convert_requests_to_worker_inputs(requests, [([1], None)], batch)
    assert params[0]["logprobs_k"] == k


def finalize(module, endpoint, entries, *, requested_k=1):
    scheduler = module.BatchScheduler.__new__(module.BatchScheduler)
    meta = {"model": "model", "custom_id": "row", "url": endpoint}
    if requested_k is not None:
        meta["logprobs_k"] = requested_k
    scheduler._pool_request_meta = {"batch": {"request": meta}}
    scheduler._scheduling_pool = Mock()
    scheduler._scheduling_pool.record_request_result.return_value = True
    scheduler._get_tokenizer = Mock(return_value=SimpleNamespace(
        decode=lambda ids, **_: {1: "你", 2: "好", 3: "!"}[ids[0]],
    ))
    scheduler._parse_output = lambda model, text: (text, None, None)
    scheduler._append_pool_result_item = Mock()
    result = {"text": "你好", "decoded_length": 2}
    if entries is not None:
        result["token_logprobs"] = entries
    assert scheduler._record_pool_result("batch", "request", result)
    return scheduler, scheduler._append_pool_result_item.call_args.args[2]


STEPS = [(1, -2.0, [3], [-0.5]), (2, -0.25, [2], [-0.25])]


def test_completions_result(scheduler_module):
    _, item = finalize(scheduler_module, "/v1/completions", STEPS)
    assert item["response"]["body"]["choices"][0]["logprobs"] == {
        "tokens": ["你", "好"], "token_logprobs": [-2.0, -0.25],
        "top_logprobs": [{"!": -0.5}, {"好": -0.25}], "text_offset": [0, 1],
    }


def test_offsets_follow_returned_characters_for_split_bytes(scheduler_module):
    pieces = [b"a", b"\xe4", b"\xbd\xa0", b"b"]
    tokenizer = SimpleNamespace(decode=lambda ids, **_: b"".join(pieces[i] for i in ids).decode(
        errors="replace",
    ))
    entries = [(i, -0.25, [], []) for i in range(4)]
    result = scheduler_module._render_batch_logprobs(
        tokenizer, entries, 4, 0, chat=False, text="a你b",
    )
    assert result["text_offset"] == [0, 1, 1, 2]


def test_chat_result(scheduler_module):
    _, item = finalize(scheduler_module, "/v1/chat/completions", STEPS)
    assert item["response"]["body"]["choices"][0]["logprobs"] == {"content": [
        {"token": "你", "logprob": -2.0, "top_logprobs": [{"token": "!", "logprob": -0.5}]},
        {"token": "好", "logprob": -0.25, "top_logprobs": [{"token": "好", "logprob": -0.25}]},
    ]}


@pytest.mark.parametrize("entries", [None, STEPS[:1], [None, STEPS[1]], [(*STEPS[0][:2], [], []), STEPS[1]]])
def test_incomplete_result_is_counted_and_written_as_failure(scheduler_module, entries):
    scheduler, item = finalize(scheduler_module, "/v1/completions", entries)
    assert item["response"] is None
    assert item["error"]["code"] == "invalid_worker_logprobs"
    scheduler._scheduling_pool.record_request_result.assert_called_once_with(
        "request", "batch", failed=True,
    )


def test_default_result(scheduler_module):
    scheduler, item = finalize(scheduler_module, "/v1/completions", None, requested_k=None)
    assert item["response"]["body"]["choices"][0]["logprobs"] is None
    scheduler._get_tokenizer.assert_not_called()


def test_completion_outlet_gathers_merges_and_emits_token_logprobs():
    from batchgen.worker.completion import CompletionContext, CompletionOutlet

    h0 = TokenLogprobHistory(1)
    row0 = torch.tensor([0.5, 1.0])
    h0.stage(0, row0, row0.argmax())
    h0.commit(0, 1)

    h1 = TokenLogprobHistory(1)
    row1 = torch.tensor([2.0, 0.2])
    h1.stage(1, row1, row1.argmax())
    h1.commit(1, 0)

    seq = SimpleNamespace(
        completion_delivered=False,
        uuid="req-1",
        global_idx=7,
        batch_id="batch-1",
        original_prompt_length=10,
        prompt_length=10,
        decoded_length=2,
        max_decode_length=2,
        current_context_length=12,
        eos_reached=False,
        _rep_detected=False,
        _lifespan_log=[],
        prefix_cached_tokens=0,
        session_id=None,
        assigned_rank=1,
        admitted_at=1.0,
        log_event=lambda *a, **k: None,
    )
    pool = SimpleNamespace(get_sequence=lambda u: seq if u == "req-1" else None)
    traj = SimpleNamespace(
        trajectory_book=None,
        publish_pool_capacity=lambda **k: None,
    )
    decode_ctx = SimpleNamespace(
        sched=SimpleNamespace(
            pool=pool,
            seq_table=SimpleNamespace(uuid_to_local={}),
            trajectories=traj,
            prefix=SimpleNamespace(prefix_sequence_states={}),
        ),
        facts=SimpleNamespace(
            rank=0,
            world_size=2,
            rank_ctx=SimpleNamespace(owns_host_kv=lambda s: False),
        ),
    )
    response_queue = Mock()
    batch_logprobs = {"req-1": h0}
    outlet = CompletionOutlet(
        decode_ctx=decode_ctx,
        completion_ctx=CompletionContext(eos_token_ids=frozenset(), model_context_length=64, rank=0),
        query_book={},
        tokenizer=None,
        pad_token_id=0,
        detokenization_include_special_tokens=False,
        response_queue=response_queue,
        kv_capacity_engine=SimpleNamespace(
            _release_completed_trajectory_slot=lambda *a, **k: None,
            _release_completed_slot_index=lambda *a, **k: None,
        ),
        step_observability_engine=SimpleNamespace(
            _maybe_emit_prefix_drain_metric=lambda *a, **k: None,
        ),
        batch_logprobs=batch_logprobs,
    )

    def fake_all_gather(out, local_obj):
        out[0] = dict(local_obj)
        out[1] = {"req-1": ("ok", 0), None: {"req-1": dict(h1.records)}}

    with patch("torch.distributed.all_gather_object", side_effect=fake_all_gather):
        gathered = outlet.gather_completed_tokens(["req-1"])
    assert gathered == {"req-1": "ok"}

    outlet.report_completion("req-1", gathered_text=gathered["req-1"])
    assert "req-1" not in batch_logprobs
    payload = response_queue.put.call_args.args[0]
    assert payload["token_logprobs"] == [h0.records[0], h1.records[1]]


def test_completion_outlet_pops_logprobs_on_non_zero_rank():
    from batchgen.worker.completion import CompletionContext, CompletionOutlet

    seq = SimpleNamespace(
        completion_delivered=False,
        uuid="req-2",
        global_idx=8,
        batch_id="batch-1",
        original_prompt_length=10,
        prompt_length=10,
        decoded_length=1,
        max_decode_length=1,
        current_context_length=11,
        eos_reached=False,
        _rep_detected=False,
        _lifespan_log=[],
        prefix_cached_tokens=0,
        session_id=None,
        assigned_rank=1,
        admitted_at=1.0,
        log_event=lambda *a, **k: None,
    )
    decode_ctx = SimpleNamespace(
        sched=SimpleNamespace(
            pool=SimpleNamespace(get_sequence=lambda u: seq),
            trajectories=SimpleNamespace(trajectory_book=None, publish_pool_capacity=lambda **k: None),
        ),
    )
    batch_logprobs = {"req-2": TokenLogprobHistory(1)}
    response_queue = Mock()
    outlet = CompletionOutlet(
        decode_ctx=decode_ctx,
        completion_ctx=CompletionContext(eos_token_ids=frozenset(), model_context_length=64, rank=1),
        query_book={},
        tokenizer=None,
        pad_token_id=0,
        detokenization_include_special_tokens=False,
        response_queue=response_queue,
        kv_capacity_engine=SimpleNamespace(
            _release_completed_trajectory_slot=lambda *a, **k: None,
            _release_completed_slot_index=lambda *a, **k: None,
        ),
        step_observability_engine=SimpleNamespace(
            _maybe_emit_prefix_drain_metric=lambda *a, **k: None,
        ),
        batch_logprobs=batch_logprobs,
    )
    outlet.report_completion("req-2", gathered_text="x")
    assert "req-2" not in batch_logprobs
    response_queue.put.assert_not_called()
