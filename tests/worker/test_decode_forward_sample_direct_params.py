"""Direct-parameter unit tests for D8 Slot 11 decode forward, sampling, and KV staging."""

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from batchgen.worker.decode_engine import (
    DecodeStepForwardOutcome,
    execute_decode_step_forward_and_sample,
)

_WORKER_PATH = (
    Path(__file__).resolve().parents[2] / "batchgen" / "batchgen_worker.py"
)


def _base_kwargs(**overrides):
    graph_state = SimpleNamespace(
        whole_model_graph=False,
        glm5_whole_model_graph=False,
        k25_whole_model_graph=False,
        cuda_graph_manager=None,
        cuda_graph_adapter=None,
        whole_model_bucketing=SimpleNamespace(get_padded_size=lambda n: n),
        whole_model_segment=SimpleNamespace(max_seqlen=4096, max_pages_per_seq=4),
        glm5_whole_model_all_short=False,
        glm5_whole_model_index_topk=0,
        glm5_whole_model_graph_failed_buckets=set(),
        glm5_whole_model_graph_signature="sig",
    )
    defaults = dict(
        rank=0,
        batch=[0, 1],
        batch_sequences=["s0", "s1"],
        new_tokens=torch.tensor([[1], [2]], dtype=torch.long),
        max_bs=2,
        all_rank_counts=[2],
        local_iteration=3,
        nsys_forward_idx=7,
        torch_device=torch.device("cpu"),
        gpu_manager=SimpleNamespace(),
        graph_state=graph_state,
        core_engine=SimpleNamespace(),
        model=SimpleNamespace(),
        weight_passes=SimpleNamespace(begin=lambda **kw: None, end=lambda: None),
        decode_step_graph=None,
        sampling_residency=None,
        probe=None,
        whole_graph_eager_servable_reasons=("span_exceeded",),
        assert_decode_step_within_graph_buckets=lambda _n: None,
        read_decode_max_seqlen=lambda: 128,
        read_decode_cache_seqlens=lambda: torch.tensor([128, 128]),
        read_decode_position_ids=lambda: torch.tensor([[127], [127]]),
        read_decode_cur_batch=lambda: [0, 1],
        read_decode_attention_mask=lambda: None,
        read_decode_kv_append_callbacks=lambda: (None, None),
        whole_graph_capture_signature=lambda _b: "sig",
        whole_graph_requested_for_current_batch=lambda: False,
        whole_graph_path_state=lambda _n: (False, 2, "missing_bucket"),
        warn_decode_graph_span_exceeded=lambda _cur, _cap: None,
        whole_graph_compare_requested_for_current_batch=lambda: False,
        whole_graph_timing_requested_for_current_batch=lambda: False,
        decode_whole_model_segment_name=lambda: "whole_model",
        prepare_layer_graph_inputs=lambda **kw: {},
        whole_model_replay_page_inputs=lambda **kw: (None, None),
        force_segmented_graph_eager=lambda: None,
        compare_whole_model_graph_logits=lambda **kw: {"ok": True},
        whole_graph_compare_fail_on_mismatch=lambda: False,
        select_tokens=lambda logits, seqs, **kw: torch.argmax(logits, dim=-1, keepdim=True),
        decode_model_forward=lambda inp: SimpleNamespace(logits=torch.zeros(2, 1, 8)),
        nsys_decode_profile_end_forward=lambda _idx: None,
    )
    defaults.update(overrides)
    return defaults


def test_execute_decode_step_forward_and_sample_signature_takes_no_worker():
    sig = inspect.signature(execute_decode_step_forward_and_sample)
    assert "worker" not in sig.parameters
    assert "self" not in sig.parameters
    for param in sig.parameters.values():
        assert param.kind is inspect.Parameter.KEYWORD_ONLY
        assert param.default is inspect.Parameter.empty


def test_eager_path_runs_weight_pass_and_step_policy_disarm_on_error():
    events = []

    class _StepGraph:
        def begin_decode_step(self, inp):
            events.append("begin_step")
            return True

        def replay_whole_model_step(self, inp):
            events.append("replay_step")
            raise ValueError("boom")

        def end_decode_step(self):
            events.append("end_step")

    wp = SimpleNamespace(
        begin=lambda carry=False: events.append(("wp_begin", carry)),
        end=lambda: events.append("wp_end"),
    )
    with pytest.raises(ValueError, match="boom"):
        execute_decode_step_forward_and_sample(
            **_base_kwargs(weight_passes=wp, decode_step_graph=_StepGraph())
        )
    assert events == [("wp_begin", True), "begin_step", "replay_step", "end_step"]


def test_eager_path_returns_selected_tokens_and_ends_nsys():
    events = []
    logits = torch.zeros(2, 1, 5)
    logits[0, 0, 3] = 10.0
    logits[1, 0, 4] = 10.0
    wp = SimpleNamespace(
        begin=lambda carry=False: events.append(("wp_begin", carry)),
        end=lambda: events.append("wp_end"),
    )
    out = execute_decode_step_forward_and_sample(
        **_base_kwargs(
            weight_passes=wp,
            decode_model_forward=lambda _inp: (
                events.append("eager_fwd") or SimpleNamespace(logits=logits)
            ),
            nsys_decode_profile_end_forward=lambda idx: events.append(("nsys_end", idx)),
        )
    )
    assert isinstance(out, DecodeStepForwardOutcome)
    assert out.probe_tag is None
    assert out.new_tokens.reshape(-1).tolist() == [3, 4]
    assert events == [("wp_begin", True), "eager_fwd", "wp_end", ("nsys_end", 7)]


def test_required_graph_raises_when_not_eager_servable():
    with pytest.raises(RuntimeError, match="no replayable whole-model graph"):
        execute_decode_step_forward_and_sample(
            **_base_kwargs(
                whole_graph_requested_for_current_batch=lambda: True,
                whole_graph_path_state=lambda _n: (False, 4, "missing_bucket"),
            )
        )


def test_required_graph_warns_and_runs_eager_when_span_exceeded():
    warns = []
    out = execute_decode_step_forward_and_sample(
        **_base_kwargs(
            whole_graph_requested_for_current_batch=lambda: True,
            whole_graph_path_state=lambda _n: (False, 4, "span_exceeded"),
            read_decode_max_seqlen=lambda: 8192,
            warn_decode_graph_span_exceeded=lambda cur, cap: warns.append((cur, cap)),
        )
    )
    assert warns == [(8192, 4096)]
    assert out.new_tokens.shape == (2, 1)


def test_adapter_graph_replay_stages_kv_and_returns_probe_tag():
    events = []
    fake_logits = torch.zeros(4, 6)
    fake_logits[0, 2] = 5.0
    fake_logits[1, 5] = 5.0

    decision = SimpleNamespace(mode=SimpleNamespace(value="whole_model"), reason="ok", bucket=4)
    adapter = SimpleNamespace(
        eligibility=lambda bs: (events.append("eligibility") or decision),
        prepare_replay_inputs=lambda **kw: (events.append("prepare_replay") or {"x": 1}),
        stage_post_graph_kv=lambda **kw: events.append("stage_kv"),
    )
    manager = SimpleNamespace(
        has_bucket_for_all_segments=lambda _n: True,
        replay=lambda seg, max_bs, **kw: (
            events.append(("replay", seg, max_bs)) or {"logits": fake_logits}
        ),
    )
    graph_state = SimpleNamespace(
        whole_model_graph=True,
        glm5_whole_model_graph=True,
        k25_whole_model_graph=False,
        cuda_graph_manager=manager,
        cuda_graph_adapter=adapter,
        whole_model_bucketing=SimpleNamespace(get_padded_size=lambda n: 4),
        whole_model_segment=SimpleNamespace(max_seqlen=4096),
        glm5_whole_model_all_short=False,
        glm5_whole_model_index_topk=0,
        glm5_whole_model_graph_failed_buckets=set(),
        glm5_whole_model_graph_signature="sig",
        make_batch_state=lambda **kw: SimpleNamespace(**kw),
    )
    probe = SimpleNamespace(before_replay=lambda it: f"lvl_{it}")

    out = execute_decode_step_forward_and_sample(
        **_base_kwargs(
            graph_state=graph_state,
            probe=probe,
            decode_whole_model_segment_name=lambda: "glm5_whole_model",
        )
    )
    assert out.probe_tag == "lvl_3"
    assert out.new_tokens.reshape(-1).tolist() == [2, 5]
    assert events == [
        "eligibility",
        "prepare_replay",
        ("replay", "glm5_whole_model", 2),
        "stage_kv",
    ]


def test_execute_decode_step_forward_and_sample_called_inside_inference_mode():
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
    assert "execute_decode_step_forward_and_sample" in in_scope_calls
