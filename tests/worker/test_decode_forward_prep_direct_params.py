"""Direct-parameter unit tests for D8 Slot 10 decode forward preparation helpers."""

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest

from batchgen.worker.decode_engine import (
    DecodeStepForwardMetadataOutcome,
    DecodeStepKvAndProfilingOutcome,
    DecodeStepReplayMetadataOutcome,
    prepare_decode_step_forward_metadata,
    prepare_decode_step_kv_and_profiling,
    prepare_decode_step_replay_metadata,
)

_WORKER_PATH = (
    Path(__file__).resolve().parents[2] / "batchgen" / "batchgen_worker.py"
)


class _FakeSeq:
    def __init__(
        self,
        uuid: str,
        global_idx: int,
        prompt_length: int,
        decoded_length: int,
        current_context_length: int,
        gpu_pages_allocated: int = 1,
    ):
        self.uuid = uuid
        self.global_idx = global_idx
        self.original_prompt_length = prompt_length
        self.prompt_length = prompt_length
        self.decoded_length = decoded_length
        self.current_context_length = current_context_length
        self.gpu_pages_allocated = gpu_pages_allocated
        self.reentry_decoded_baseline = 0
        self.status = "IN_DECODE"
        self._lifespan_log = []
        self.events = []
        self.repaired = False

    def log_event(self, event, rank, detail):
        self.events.append((event, rank, detail))

    def repair_context_identity(self):
        self.repaired = True
        self.current_context_length = self.original_prompt_length + self.decoded_length
        return self.current_context_length


def test_slot10_helpers_take_keyword_only_params_and_no_worker():
    for fn in (
        prepare_decode_step_forward_metadata,
        prepare_decode_step_replay_metadata,
        prepare_decode_step_kv_and_profiling,
    ):
        sig = inspect.signature(fn)
        assert "worker" not in sig.parameters
        assert "self" not in sig.parameters
        for param in sig.parameters.values():
            assert param.kind is inspect.Parameter.KEYWORD_ONLY
            if param.name not in {"page_size", "max_step_tokens"}:
                assert param.default is inspect.Parameter.empty


def test_prepare_decode_step_forward_metadata_resolves_sequences_and_asserts():
    seq_a = _FakeSeq("aaaa1111bbbb", 1, 10, 2, 12)
    seq_b = _FakeSeq("cccc2222dddd", 2, 8, 1, 9)
    global_batch = SimpleNamespace(
        get_sequence=lambda uid: {"aaaa1111bbbb": seq_a, "cccc2222dddd": seq_b}[uid]
    )
    calls = []

    def _read_meta(global_seqs, batch, adapter, req, mismatch_logged):
        calls.append((global_seqs, batch, adapter, req, mismatch_logged))
        return True

    outcome = prepare_decode_step_forward_metadata(
        rank=0,
        batch=[3, 7],
        decode_uuids=["aaaa1111bbbb", "cccc2222dddd"],
        global_batch=global_batch,
        local_to_uuid_map={3: "aaaa1111bbbb", 7: "cccc2222dddd"},
        debug_sequences_for_decode_uuids=lambda uuids: [seq_a, seq_b],
        read_decode_step_model_metadata=_read_meta,
        probe_adapter="adapter",
        probe_round_request="req",
        probe_mismatch_logged=False,
        decode_assert_enabled=True,
    )
    assert isinstance(outcome, DecodeStepForwardMetadataOutcome)
    assert outcome.batch_sequences == [seq_a, seq_b]
    assert outcome.global_decode_sequences == [seq_a, seq_b]
    assert outcome.probe_mismatch_logged is True
    assert len(calls) == 1


def test_prepare_decode_step_forward_metadata_raises_on_invalid_decode_assert():
    bad_seq = _FakeSeq("aaaa1111bbbb", 1, 10, 2, 999999, gpu_pages_allocated=1)
    global_batch = SimpleNamespace(get_sequence=lambda _uid: bad_seq)
    with pytest.raises(RuntimeError, match="cache_seqlens overrun"):
        prepare_decode_step_forward_metadata(
            rank=1,
            batch=[0],
            decode_uuids=["aaaa1111bbbb"],
            global_batch=global_batch,
            local_to_uuid_map={0: "aaaa1111bbbb"},
            debug_sequences_for_decode_uuids=lambda _uuids: [bad_seq],
            read_decode_step_model_metadata=lambda *_args: False,
            probe_adapter=None,
            probe_round_request=None,
            probe_mismatch_logged=False,
            decode_assert_enabled=True,
        )


def test_prepare_decode_step_replay_metadata_repairs_ctx_and_rebinds():
    seq_bad = _FakeSeq("aaaa1111bbbb", 1, 10, 3, 99)
    calls = []

    def _rebind(batch_seqs, cache_seqlens, max_ctx, batch, new_tokens, verified, gpu_mgr):
        calls.append((batch_seqs, list(cache_seqlens), max_ctx, list(batch), verified))
        return "rebound_tokens", True

    outcome = prepare_decode_step_replay_metadata(
        rank=0,
        decode_group_idx=2,
        local_iteration=1,
        batch=[4],
        batch_sequences=[seq_bad],
        new_tokens="orig_tokens",
        page_table_verified_this_batch=False,
        gpu_manager="gpu_mgr",
        multi_batch_diag=True,
        rebind_decode_replay_model_metadata=_rebind,
    )
    assert isinstance(outcome, DecodeStepReplayMetadataOutcome)
    assert seq_bad.repaired is True
    assert calls == [([seq_bad], [13], 13, [4], False)]
    assert outcome.new_tokens == "rebound_tokens"
    assert outcome.page_table_verified_this_batch is True


def test_prepare_decode_step_replay_metadata_handles_empty_rank():
    calls = []

    def _rebind(batch_seqs, cache_seqlens, max_ctx, batch, new_tokens, verified, gpu_mgr):
        calls.append((batch_seqs, list(cache_seqlens), max_ctx, list(batch)))
        return new_tokens, verified

    outcome = prepare_decode_step_replay_metadata(
        rank=3,
        decode_group_idx=0,
        local_iteration=5,
        batch=[],
        batch_sequences=[],
        new_tokens="empty_tokens",
        page_table_verified_this_batch=True,
        gpu_manager="gpu_mgr",
        multi_batch_diag=False,
        rebind_decode_replay_model_metadata=_rebind,
    )
    assert calls == [([], [], 0, [])]
    assert outcome.new_tokens == "empty_tokens"
    assert outcome.page_table_verified_this_batch is True


def test_prepare_decode_step_kv_and_profiling_order_and_adapter_pre_forward():
    events = []
    adapter = SimpleNamespace(
        on_decode_step_pre_forward=lambda **kw: events.append(("pre_forward", kw))
    )
    graph_state = SimpleNamespace(
        cuda_graph_adapter=adapter,
        cuda_graph_manager="mgr",
    )

    outcome = prepare_decode_step_kv_and_profiling(
        rank=0,
        local_iteration=4,
        cumulative_decode_iterations=12,
        batch=[0, 1],
        batch_sequences=["s0", "s1"],
        gpu_manager="gpu_mgr",
        graph_state=graph_state,
        live_max_rank_bsz=4,
        live_rank_counts=[2, 4],
        whole_model_graph_requested=True,
        speculative=False,
        install_decode_kv_append_callbacks=lambda b, seqs: events.append(
            ("install_kv", list(b), list(seqs))
        ),
        nsys_decode_profile_begin_forward=lambda **kw: (
            events.append(("nsys_begin", kw)) or 99
        ),
    )

    assert isinstance(outcome, DecodeStepKvAndProfilingOutcome)
    assert outcome.nsys_forward_idx == 99
    assert [e[0] for e in events] == [
        "install_kv",
        "pre_forward",
        "nsys_begin",
    ]
    assert events[1][1]["manager"] == "mgr"
    assert events[1][1]["max_rank_bsz"] == 4
    assert events[1][1]["rank_counts"] == [2, 4]
    assert events[1][1]["decode_iter"] == 12
    assert events[1][1]["graph_required"] is True
    assert events[2][1]["max_rank_bsz"] == 4


def test_slot10_helpers_called_inside_inference_mode_in_decode_engine():
    tree = ast.parse(_WORKER_PATH.read_text())
    run_fn = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "BatchGenWorker":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "_run_decoupled_gpu_decode":
                    run_fn = item
                    break
    assert run_fn is not None

    with_nodes = [
        node
        for node in ast.walk(run_fn)
        if isinstance(node, ast.With)
        and any(
            isinstance(item.context_expr, ast.Call)
            and ast.unparse(item.context_expr.func) == "torch.inference_mode"
            for item in node.items
        )
    ]
    assert len(with_nodes) == 1
    in_scope_calls = [
        ast.unparse(node.func)
        for node in ast.walk(with_nodes[0])
        if isinstance(node, ast.Call)
    ]
    assert "prepare_decode_step_replay_metadata" in in_scope_calls
    assert "prepare_decode_step_kv_and_profiling" in in_scope_calls
