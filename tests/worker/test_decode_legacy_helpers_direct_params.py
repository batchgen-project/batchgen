"""Direct-parameter unit tests for D8 Slots 17-18 legacy decode helpers."""

import inspect
from types import SimpleNamespace

import torch

from batchgen.sequence import SequenceStatus
from batchgen.worker.decode_engine import (
    LegacyDecodeBoundaryOutcome,
    run_legacy_cpu_attn_decode_step,
    run_legacy_decode_page_boundary,
    run_legacy_microbatch_gpu_decode_step,
)
from batchgen.worker.gpu_residency import GpuResidencySet


def test_slots17_18_helpers_take_keyword_only_params_and_no_worker():
    for fn in (
        run_legacy_decode_page_boundary,
        run_legacy_cpu_attn_decode_step,
        run_legacy_microbatch_gpu_decode_step,
    ):
        sig = inspect.signature(fn)
        assert "worker" not in sig.parameters
        assert "self" not in sig.parameters
        for param in sig.parameters.values():
            assert param.kind is inspect.Parameter.KEYWORD_ONLY
            assert param.default is inspect.Parameter.empty


def test_run_legacy_decode_page_boundary_releases_kv_before_report():
    events = []

    residency = GpuResidencySet()
    residency.mark_resident("u_done")

    out = run_legacy_decode_page_boundary(
        decode_uuids=["u_done", "u_live"],
        batch=[0, 1],
        new_token_idx=16,
        uuid_to_local_map={"u_done": 0, "u_live": 1},
        sequences_with_gpu_kv=residency,
        completion_edge="COMPLETION",
        barrier=lambda: events.append("barrier"),
        check_and_handle_completions=lambda d, b, idx: (["u_live"], [1], ["u_done"]),
        update_batch_status=lambda uuids, st, edge: events.append(("status", uuids, st, edge)),
        gather_completed_tokens=lambda uuids: {"u_done": "ok"},
        get_local_indices_for_uuids=lambda uuids: [0],
        release_gpu_kv_pages=lambda idxs: events.append(("rel_gpu", idxs)),
        release_host_kv_pages_for_batch=lambda uuids, remaining_decode_uuids: events.append(
            ("rel_host", uuids, remaining_decode_uuids)
        ),
        report_completion=lambda u, gathered_text: events.append(("report", u, gathered_text)),
        try_load_new_sequences=lambda d, b: (events.append(("reload", d, b)) or (d, b)),
    )
    assert out == LegacyDecodeBoundaryOutcome(
        decode_uuids=["u_live"],
        batch=[1],
        should_break=False,
    )
    assert events == [
        "barrier",
        ("status", ["u_done"], SequenceStatus.COMPLETED, "COMPLETION"),
        ("rel_gpu", [0]),
        ("rel_host", ["u_done"], ["u_live"]),
        ("report", "u_done", "ok"),
        ("reload", ["u_live"], [1]),
        "barrier",
    ]


def test_run_legacy_cpu_attn_decode_step_updates_sequence_and_eos():
    events = []

    class _Seq:
        def __init__(self):
            self.uuid = "u1"
            self.global_idx = 1
            self.current_context_length = 4
            self.decoded_length = 0
            self.max_decode_length = 8
            self.eos_reached = False
            self._rep_detected = False
            self._rep_last_token = -1
            self._rep_count = 0
            self._lifespan_log = []

        def advance_one_token(self):
            self.decoded_length += 1
            self.current_context_length += 1

    seq = _Seq()
    gb = SimpleNamespace(get_sequence=lambda u: seq)
    wp = SimpleNamespace(
        begin=lambda carry=False: events.append(("wp_begin", carry)),
        end=lambda: events.append("wp_end"),
    )

    def _model(tokens, attention_mask, use_cache):
        events.append(("model", tuple(tokens.shape), tuple(attention_mask.shape), use_cache))
        return SimpleNamespace(logits=torch.zeros(1, 1, 16))

    out = run_legacy_cpu_attn_decode_step(
        new_tokens=torch.tensor([[5]]),
        batch=[0],
        new_token_idx=1,
        rank=0,
        torch_device="cpu",
        use_mask_position_ids=False,
        model=_model,
        global_batch=gb,
        local_to_uuid_map={0: "u1"},
        weight_passes=wp,
        attn_wrapper_base="AWB",
        rep_detection=False,
        bind_step=lambda base, **kw: events.append(("bind_step", sorted(kw.keys()))),
        create_position_ids_from_attention_mask=lambda m: m,
        select_tokens=lambda logits, seqs: torch.tensor([9]),
        update_new_token=lambda tok, b, idx: (events.append(("upd_tok", tok.tolist(), b, idx)) or tok.tolist()),
        should_stop_at_eos=lambda tok_id, s: tok_id == 9,
        repetition_check_enabled=lambda s: False,
    )
    assert out.tolist() == [9]
    assert seq.decoded_length == 1
    assert seq.eos_reached is True
    assert ("wp_begin", True) in events
    assert "wp_end" in events
    assert ("upd_tok", [9], [0], 1) in events
