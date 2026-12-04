"""Unit tests for Phase E2-c unified decode replay through ModelCudaGraphAdapter."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from batchgen.cuda_graph.adapter import (
    BatchState,
    DebugOpts,
    GraphDecision,
    GraphMode,
    ModelCudaGraphAdapter,
)
from batchgen.cuda_graph.graph_manager import BatchSizeBucketing
from batchgen.models.glm.glm5.cuda_graph_adapter import (
    Glm5CudaGraphAdapter,
    SEGMENT_NAME_WHOLE_MODEL,
)
from batchgen.models.wrappers import AttnWrapperBase
from batchgen.worker.decode_engine import execute_decode_step_forward_and_sample
from batchgen.worker.graph_runtime import GraphRuntime


def _make_glm5_adapter(*, max_seqlen_cap: int = 8192, buckets=(1, 2, 4)) -> Glm5CudaGraphAdapter:
    adapter = Glm5CudaGraphAdapter(
        model_config=SimpleNamespace(max_position_embeddings=max_seqlen_cap),
        engine_config=SimpleNamespace(),
        world_size=1,
        rank=0,
    )
    primary = SimpleNamespace(
        ensure_cuda_graph_page_table=lambda seqs: None,
        page_table_slot_index_tensor=torch.arange(8, dtype=torch.int32),
        get_cuda_graph_page_table_storage=lambda: torch.empty(4, 8, dtype=torch.int32),
    )
    aux = SimpleNamespace(
        ensure_cuda_graph_page_table=lambda seqs: None,
        page_table_slot_index_tensor=torch.arange(8, dtype=torch.int32),
        get_cuda_graph_page_table_storage=lambda: torch.empty(4, 8, dtype=torch.int32),
    )
    gpu_kv = SimpleNamespace(primary=primary, auxiliary=aux)
    adapter._ctx = SimpleNamespace(
        bucketing=BatchSizeBucketing(list(buckets)),
        max_seqlen_cap=max_seqlen_cap,
        gpu_kv_manager=gpu_kv,
        device=torch.device("cpu"),
        world_size=1,
        rank=0,
        num_heads=64,
        index_topk=2048,
        whole_model_segment=None,
    )
    adapter._whole_model_active = True
    return adapter


def test_glm5_prepare_replay_inputs_reuses_num_valid_tokens_buffer():
    adapter = _make_glm5_adapter()
    decision = GraphDecision(mode=GraphMode.WHOLE_MODEL, bucket=4, reason="captured")

    def _state(bsz: int) -> BatchState:
        return BatchState(
            local_bsz=bsz,
            max_rank_bsz=bsz,
            rank_token_counts=torch.tensor([bsz], dtype=torch.int64),
            cache_seqlens=torch.full((bsz,), 10, dtype=torch.int32),
            position_ids=torch.full((bsz, 1), 10, dtype=torch.int64),
            max_seqlen=10,
            cur_batch_sequence_ids=tuple(range(bsz)),
            gpu_kv_manager=adapter._ctx.gpu_kv_manager,
            decode_iter=0,
            input_ids=torch.zeros((bsz, 1), dtype=torch.int64),
        )

    out1 = adapter.prepare_replay_inputs(
        decision=decision, batch_state=_state(2), segment_name=SEGMENT_NAME_WHOLE_MODEL
    )
    out2 = adapter.prepare_replay_inputs(
        decision=decision, batch_state=_state(2), segment_name=SEGMENT_NAME_WHOLE_MODEL
    )
    assert out1["num_valid_tokens"] is out2["num_valid_tokens"]
    assert out1["num_valid_tokens"].tolist() == [2]

    out3 = adapter.prepare_replay_inputs(
        decision=decision, batch_state=_state(3), segment_name=SEGMENT_NAME_WHOLE_MODEL
    )
    assert out3["num_valid_tokens"] is out1["num_valid_tokens"]
    assert out3["num_valid_tokens"].tolist() == [3]


def test_glm5_validate_decode_batch_admission_rejects_over_budget_when_all_short():
    adapter = _make_glm5_adapter()
    adapter._all_short = True
    adapter._index_topk = 2048
    global_batch = SimpleNamespace(
        get_sequence=lambda uuid: SimpleNamespace(
            kv_token_budget=1024 if uuid == 1 else 4096
        )
    )
    adapter.validate_decode_batch_admission([1], global_batch)
    with pytest.raises(RuntimeError, match="all_short"):
        adapter.validate_decode_batch_admission([1, 2], global_batch)


def test_glm5_eligibility_sets_span_exceeded_vs_fail_on_eager(monkeypatch):
    adapter = _make_glm5_adapter(max_seqlen_cap=4096)
    adapter._captured_signatures[(SEGMENT_NAME_WHOLE_MODEL, 2)] = ("sig",)
    monkeypatch.setattr(adapter, "capture_signature", lambda **kw: ("sig",))
    ps = AttnWrapperBase.current_phase_state()

    # Span exceeded: graph_required=True still allows eager with span_exceeded tuple.
    monkeypatch.setattr(ps, "max_seqlen", 5000, raising=False)
    d_span = adapter.eligibility(
        BatchState(
            local_bsz=2, max_rank_bsz=2, rank_token_counts=None,
            cache_seqlens=None, position_ids=None, max_seqlen=5000,
            cur_batch_sequence_ids=(1, 2), gpu_kv_manager=None,
            decode_iter=0, graph_required=True,
        )
    )
    assert d_span.mode is GraphMode.EAGER
    assert d_span.span_exceeded == (5000, 4096)
    assert d_span.fail_on_eager is False

    # Missing bucket when graph_required=True: fail-loud K5 (fail_on_eager=True).
    monkeypatch.setattr(ps, "max_seqlen", 100, raising=False)
    d_miss = adapter.eligibility(
        BatchState(
            local_bsz=4, max_rank_bsz=4, rank_token_counts=None,
            cache_seqlens=None, position_ids=None, max_seqlen=100,
            cur_batch_sequence_ids=(1, 2, 3, 4), gpu_kv_manager=None,
            decode_iter=0, graph_required=True,
        )
    )
    assert d_miss.mode is GraphMode.EAGER
    assert d_miss.reason == "bucket_not_captured"
    assert d_miss.span_exceeded is None
    assert d_miss.fail_on_eager is True


def test_glm5_debug_options_caches_and_validates_tolerances():
    adapter = _make_glm5_adapter()
    dbg = {
        "glm5_whole_model_graph_compare": True,
        "glm5_whole_model_graph_compare_atol": "0.05",
        "glm5_whole_model_graph_compare_rtol": 0.02,
    }
    state = BatchState(
        local_bsz=1, max_rank_bsz=1, rank_token_counts=None,
        cache_seqlens=None, position_ids=None, max_seqlen=16,
        cur_batch_sequence_ids=(1,), gpu_kv_manager=None,
        decode_iter=0, debug_values=dbg,
    )
    opts1 = adapter.debug_options(state)
    opts2 = adapter.debug_options(state)
    assert opts1 is opts2
    assert opts1.compare_against_eager is True
    assert opts1.timing is True
    assert opts1.compare_atol == pytest.approx(0.05)
    assert opts1.compare_rtol == pytest.approx(0.02)

    bad_state = BatchState(
        local_bsz=1, max_rank_bsz=1, rank_token_counts=None,
        cache_seqlens=None, position_ids=None, max_seqlen=16,
        cur_batch_sequence_ids=(1,), gpu_kv_manager=None,
        decode_iter=0, debug_values={"glm5_whole_model_graph_compare_atol": True},
    )
    with pytest.raises(ValueError, match="must be a number"):
        adapter.debug_options(bad_state)


class _StubReplayAdapter(ModelCudaGraphAdapter):
    def __init__(self, decision: GraphDecision, *, debug_opts: DebugOpts | None = None):
        self._decision = decision
        self._debug_opts = debug_opts or DebugOpts()
        self.staged = []
        self.pre_forward_calls = []

    def is_supported(self, engine_config):
        return True

    def select_buckets(self, engine_config):
        return [1, 2]

    def advertised_modes(self):
        return [GraphMode.WHOLE_MODEL]

    def build_segments(self, **kwargs):
        raise NotImplementedError

    def capture_signature(self, **kwargs):
        return ("sig",)

    def capture_inputs_for(self, **kwargs):
        return {}

    def on_decode_step_pre_forward(self, **kwargs):
        self.pre_forward_calls.append(kwargs)

    def eligibility(self, batch_state: BatchState) -> GraphDecision:
        return self._decision

    def prepare_replay_inputs(self, *, decision, batch_state, segment_name):
        return {"input_ids": batch_state.input_ids}

    def stage_post_graph_kv(self, *, decision, batch_state, graph_outputs):
        self.staged.append((decision.bucket, batch_state.local_bsz))

    def run_eager_reference(self, *, batch_state, debug_opts):
        raise NotImplementedError

    def debug_options(self, batch_state):
        return self._debug_opts


def _run_forward_and_sample(adapter, *, graph_required=True, manager=None):
    graph_state = GraphRuntime()
    graph_state.cuda_graph_adapter = adapter
    graph_state.cuda_graph_manager = manager
    graph_state.whole_model_graph = manager is not None
    graph_state.whole_model_segment = SimpleNamespace()
    graph_state.whole_model_segment_name = "stub_whole_model"
    events = []
    logits = torch.tensor([[[0.1, 2.5, 0.2]]])
    ps = AttnWrapperBase.current_phase_state()
    ps.batchgen_debug = None
    ps.max_seqlen = 16
    ps.cache_seqlens = torch.tensor([16], dtype=torch.int32)
    ps.position_ids = torch.tensor([[16]], dtype=torch.int64)
    ps.attention_mask = None
    ps.cur_batch = [101]

    sampling = SimpleNamespace(
        sample_batch_tokens=lambda logits_2d, seqs, ctx=None: (
            events.append(("sample", tuple(logits_2d.shape))) or torch.tensor([1])
        )
    )
    from contextlib import nullcontext

    out = execute_decode_step_forward_and_sample(
        rank=0,
        batch=[101],
        batch_sequences=[SimpleNamespace(uuid=101)],
        new_tokens=torch.tensor([[5]], dtype=torch.int64),
        max_bs=1,
        all_rank_counts=torch.tensor([1], dtype=torch.int64),
        local_iteration=0,
        nsys_forward_idx=None,
        torch_device=torch.device("cpu"),
        gpu_manager=SimpleNamespace(),
        graph_state=graph_state,
        weight_passes=SimpleNamespace(begin=lambda **kw: None, end=lambda: None),
        decode_step_graph=None,
        sampling_residency=None,
        probe=None,
        whole_model_graph_requested=graph_required,
        assert_decode_step_within_graph_buckets=lambda max_bs: events.append(("bucket_ok", max_bs)),
        read_decode_max_seqlen=lambda: 16,
        read_decode_cache_seqlens=lambda: ps.cache_seqlens,
        read_decode_position_ids=lambda: ps.position_ids,
        read_decode_cur_batch=lambda: ps.cur_batch,
        warn_decode_graph_span_exceeded=lambda cur, cap: events.append(("span_warn", cur, cap)),
        decode_whole_model_segment_name=lambda: "stub_whole_model",
        select_tokens=lambda logits_2d, seqs, **kw: (
            events.append(("sample", tuple(logits_2d.shape))) or torch.tensor([[1]])
        ),
        decode_model_forward=lambda tokens: (
            events.append("eager_forward") or SimpleNamespace(logits=logits)
        ),
        nsys_decode_profile_end_forward=lambda idx: None,
    )
    return out.new_tokens, events


def test_decode_engine_unified_replay_and_post_graph_kv_staging():
    replayed = []
    manager = SimpleNamespace(
        replay=lambda seg_name, bucket_size, **kw: (
            replayed.append((seg_name, bucket_size))
            or {"logits": torch.tensor([[0.1, 2.5, 0.2]])}
        )
    )
    adapter = _StubReplayAdapter(
        GraphDecision(mode=GraphMode.WHOLE_MODEL, bucket=2, reason="captured")
    )
    tokens, events = _run_forward_and_sample(adapter, graph_required=True, manager=manager)
    assert tokens.reshape(-1).tolist() == [1]
    assert replayed == [("stub_whole_model", 2)]
    assert adapter.staged == [(2, 1)]
    assert "eager_forward" not in events


def test_decode_engine_unified_span_exceeded_warns_and_runs_eager():
    manager = SimpleNamespace(replay=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no replay")))
    adapter = _StubReplayAdapter(
        GraphDecision(
            mode=GraphMode.EAGER,
            bucket=2,
            reason="max_seqlen_exceeds_capture",
            fail_on_eager=False,
            span_exceeded=(9000, 8192),
        )
    )
    tokens, events = _run_forward_and_sample(adapter, graph_required=True, manager=manager)
    assert tokens.reshape(-1).tolist() == [1]
    assert ("span_warn", 9000, 8192) in events
    assert "eager_forward" in events


def test_decode_engine_unified_fail_on_eager_raises_loud():
    manager = SimpleNamespace(replay=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no replay")))
    adapter = _StubReplayAdapter(
        GraphDecision(
            mode=GraphMode.EAGER,
            bucket=2,
            reason="bucket_not_captured",
            fail_on_eager=True,
        )
    )
    with pytest.raises(RuntimeError, match="bucket_not_captured"):
        _run_forward_and_sample(adapter, graph_required=True, manager=manager)
