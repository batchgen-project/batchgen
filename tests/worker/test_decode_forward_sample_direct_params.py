"""Direct-parameter unit tests for D8 Slot 11 decode forward, sampling, and KV staging."""

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from batchgen.cuda_graph.adapter import DebugOpts, GraphDecision, GraphMode
from batchgen.worker.decode_engine import (
    DecodeStepForwardOutcome,
    execute_decode_step_forward_and_sample,
)
from batchgen.worker.decode_state import DecodeRuntimeState
from tests.worker.test_decode_round_deps import make_deps

_WORKER_PATH = (
    Path(__file__).resolve().parents[2] / "batchgen" / "worker" / "engine" / "batchgen_worker.py"
)


def _base_kwargs(
    *, graph_state=None, weight_passes=None, model=None,
    nsys_decode_profile_end_forward=None, max_seqlen=128, warn=None,
    segment_name="whole_model", **overrides,
):
    graph_state = graph_state or SimpleNamespace(
        whole_model_graph=False,
        cuda_graph_manager=None,
        cuda_graph_adapter=None,
    )
    graph_state.whole_model_bucketing = None
    graph_state.whole_model_segment_name_or_default = lambda: segment_name
    state = SimpleNamespace(
        max_seqlen=max_seqlen,
        cache_seqlens=torch.tensor([128, 128]),
        position_ids=torch.tensor([[127], [127]]),
        attention_mask=None,
        cur_batch=[0, 1],
    )
    obs = SimpleNamespace(
        _warn_decode_graph_span_exceeded=warn,
        _nsys_decode_profile_end_forward=nsys_decode_profile_end_forward or (lambda idx, **kw: None),
    )
    deps = make_deps(
        rank_ctx=SimpleNamespace(rank=0, owns_host_kv=lambda seq: True),
        decode_state=DecodeRuntimeState(),
        global_batch=SimpleNamespace(composition_epoch=7),
        seq_table=SimpleNamespace(row_epoch=11),
        phase_runtime=SimpleNamespace(
            server_layout=SimpleNamespace(decode=SimpleNamespace(attention=SimpleNamespace(group_size=1)))
        ),
        torch_device=torch.device("cpu"),
        graph_runtime=graph_state,
        whole_model_graphs_requested=overrides.get("whole_model_graph_requested", False),
        attn_wrapper_base=SimpleNamespace(current_phase_state=lambda: state),
        obs=obs,
        weight_passes=weight_passes or SimpleNamespace(begin=lambda **kw: None, end=lambda: None),
        model=model or (lambda inp, **kw: SimpleNamespace(logits=torch.zeros(2, 1, 8))),
    )
    defaults = dict(
        deps=deps,
        batch=[0, 1],
        batch_sequences=["s0", "s1"],
        new_tokens=torch.tensor([[1], [2]], dtype=torch.long),
        max_bs=2,
        all_rank_counts=[2],
        local_iteration=3,
        nsys_forward_idx=7,
        gpu_manager=SimpleNamespace(),
        decode_step_graph=None,
        sampling_residency=None,
        probe=None,
        whole_model_graph_requested=False,
    )
    defaults.update(overrides)
    return defaults


def test_execute_decode_step_forward_and_sample_signature_takes_no_worker():
    sig = inspect.signature(execute_decode_step_forward_and_sample)
    assert "worker" not in sig.parameters
    assert "self" not in sig.parameters
    assert next(iter(sig.parameters)) == "deps"
    for param in list(sig.parameters.values())[1:]:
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
            model=lambda _inp, **kw: (
                events.append("eager_fwd") or SimpleNamespace(logits=logits)
            ),
            nsys_decode_profile_end_forward=lambda idx, **kw: events.append(("nsys_end", idx)),
        )
    )
    assert isinstance(out, DecodeStepForwardOutcome)
    assert out.probe_tag is None
    assert out.new_tokens.reshape(-1).tolist() == [3, 4]
    assert events == [("wp_begin", True), "eager_fwd", "wp_end", ("nsys_end", 7)]


def test_required_graph_raises_when_not_eager_servable():
    adapter = SimpleNamespace(
        eligibility=lambda _bs: GraphDecision(
            mode=GraphMode.EAGER,
            bucket=4,
            reason="missing_bucket",
            fail_on_eager=True,
        ),
    )
    graph_state = SimpleNamespace(
        whole_model_graph=False,
        cuda_graph_manager=None,
        cuda_graph_adapter=adapter,
        make_batch_state=lambda **kw: SimpleNamespace(**kw),
    )
    with pytest.raises(RuntimeError, match="no replayable whole-model graph"):
        execute_decode_step_forward_and_sample(
            **_base_kwargs(
                graph_state=graph_state,
                whole_model_graph_requested=True,
            )
        )


def test_required_graph_warns_and_runs_eager_when_span_exceeded():
    warns = []
    adapter = SimpleNamespace(
        eligibility=lambda _bs: GraphDecision(
            mode=GraphMode.EAGER,
            bucket=4,
            reason="max_seqlen_exceeds_capture",
            span_exceeded=(8192, 4096),
        ),
        decode_eager_forward=lambda model, tokens, **kw: model(tokens, use_cache=False, **kw),
    )
    graph_state = SimpleNamespace(
        whole_model_graph=True,
        cuda_graph_manager=SimpleNamespace(),
        cuda_graph_adapter=adapter,
        make_batch_state=lambda **kw: SimpleNamespace(**kw),
    )
    out = execute_decode_step_forward_and_sample(
        **_base_kwargs(
            graph_state=graph_state,
            whole_model_graph_requested=True,
            max_seqlen=8192,
            warn=lambda ctx, cur, cap, **kw: warns.append((cur, cap)),
        )
    )
    assert warns == [(8192, 4096)]
    assert out.new_tokens.shape == (2, 1)


def test_adapter_graph_replay_stages_kv_and_returns_probe_tag():
    events = []
    fake_logits = torch.zeros(4, 6)
    fake_logits[0, 2] = 5.0
    fake_logits[1, 5] = 5.0

    decision = GraphDecision(mode=GraphMode.WHOLE_MODEL, reason="ok", bucket=4)
    adapter = SimpleNamespace(
        eligibility=lambda bs: (events.append("eligibility") or decision),
        debug_options=lambda bs: DebugOpts(),
        prepare_replay_inputs=lambda **kw: (events.append("prepare_replay") or {"x": 1}),
        stage_post_graph_kv=lambda **kw: events.append("stage_kv"),
    )
    manager = SimpleNamespace(
        replay=lambda seg, bucket, **kw: (
            events.append(("replay", seg, bucket)) or {"logits": fake_logits}
        ),
    )
    graph_state = SimpleNamespace(
        whole_model_graph=True,
        cuda_graph_manager=manager,
        cuda_graph_adapter=adapter,
        make_batch_state=lambda **kw: SimpleNamespace(**kw),
    )
    probe = SimpleNamespace(before_replay=lambda it: f"lvl_{it}")

    def plan(sequences, *, logits, membership_epoch, row_epoch, batch_rows, verify):
        assert sequences == ["s0", "s1"]
        assert logits.shape == (2, 6)
        assert batch_rows == [0, 1]
        assert verify is False
        events.append(("sample", membership_epoch, row_epoch))
        return SimpleNamespace(has_params=False)

    out = execute_decode_step_forward_and_sample(
        **_base_kwargs(
            graph_state=graph_state,
            sampling_residency=SimpleNamespace(plan=plan),
            probe=probe,
            segment_name="glm5_whole_model",
        )
    )
    assert out.probe_tag == "lvl_3"
    assert out.new_tokens.reshape(-1).tolist() == [2, 5]
    assert events == [
        "eligibility",
        "prepare_replay",
        ("replay", "glm5_whole_model", 4),
        ("sample", 7, 11),
        "stage_kv",
    ]


def test_execute_decode_step_forward_and_sample_called_inside_inference_mode():
    engine_path = _WORKER_PATH.parents[1] / "decode_engine.py"
    tree = ast.parse(engine_path.read_text())
    run_fn = next(
        (item for item in tree.body
         if isinstance(item, ast.FunctionDef) and item.name == "run_decoupled_gpu_decode"),
        None,
    )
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
    assert "step_control.execute" in in_scope_calls
    factories = [node for node in ast.walk(run_fn) if isinstance(node, ast.Call)
                 and ast.unparse(node.func) == "deps.create_stepper"]
    assert len(factories) == 1
    assert {kw.arg: ast.unparse(kw.value) for kw in factories[0].keywords} == {
        "boundary_transport": "deps.decode_state.boundary_transport",
        "forward_inputs": "_forward_inputs", "gpu_manager": "gpu_manager", "async_dma": "async_dma",
    }
