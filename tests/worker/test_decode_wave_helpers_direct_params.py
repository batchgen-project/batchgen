"""Direct-parameter unit tests for D8 Slots 13-16 decode wave helpers."""

import inspect
from types import SimpleNamespace

from batchgen.sequence import SequenceStatus
from batchgen.worker import decode_engine
from batchgen.worker.decode_engine import (
    DecodeWaveConfigOutcome,
    DecodeWaveExitOutcome,
    configure_decode_wave_local_rows_and_graphs,
    finalize_decode_wave_interval,
    prepare_decode_wave_model_and_kv,
    select_and_sync_decode_wave_batch,
)
from batchgen.worker.gpu_residency import GpuResidencySet


def test_slots13_to_16_helpers_take_keyword_only_params_and_no_worker():
    for fn in (
        prepare_decode_wave_model_and_kv,
        select_and_sync_decode_wave_batch,
        configure_decode_wave_local_rows_and_graphs,
        finalize_decode_wave_interval,
    ):
        sig = inspect.signature(fn)
        assert "worker" not in sig.parameters
        assert "self" not in sig.parameters
        for param in sig.parameters.values():
            assert param.kind is inspect.Parameter.KEYWORD_ONLY
            if fn is finalize_decode_wave_interval and param.name in {
                "torch_device", "deadline_check", "shutdown_probe", "disable_decode_watchdog",
            }:
                assert param.default is None
            else:
                assert param.default is inspect.Parameter.empty


def test_prepare_decode_wave_model_and_kv_order(monkeypatch):
    monkeypatch.setattr(decode_engine.torch.cuda, "is_available", lambda: False)
    events = []
    prepare_decode_wave_model_and_kv(
        rank=0,
        local_rank=0,
        comm="comm_obj",
        max_decode_rank_bsz=lambda: (events.append("width") or 16),
        load_decode_model=lambda c: events.append(("load", c)),
        init_gpu_kv_with_actual_size=lambda: events.append("init_kv"),
    )
    assert events == ["width", ("load", "comm_obj"), "init_kv"]


def test_select_and_sync_decode_wave_batch_releases_kv_before_report():
    events = []

    class _Seq:
        def __init__(self, gid, status, had_res=False):
            self.global_idx = gid
            self.status = status
            self.had_initial_gpu_reservation = had_res

        def finish_and_release(self):
            events.append(("finish", self.global_idx))
            self.status = SequenceStatus.COMPLETED

        def log_event(self, ev, rank, detail):
            events.append(("log", self.global_idx, detail))

    s_done = _Seq(1, SequenceStatus.IN_DECODE)
    s_live = _Seq(2, SequenceStatus.PREFILLED, had_res=True)
    seqs = {"u_done": s_done, "u_live": s_live}
    gb = SimpleNamespace(
        get_sequences_by_status=lambda st: ["u_done"] if st == SequenceStatus.IN_DECODE else [],
        get_sequence=lambda u: seqs.get(u),
    )
    residency = GpuResidencySet()
    residency.mark_resident("u_done")

    active = select_and_sync_decode_wave_batch(
        rank=0,
        global_batch=gb,
        uuid_to_local_map={"u_done": 0, "u_live": 1},
        sequences_with_gpu_kv=residency,
        prepare_decode_batch=lambda: ["u_live"],
        sync_decode_uuids_tensor=lambda uuids: list(uuids),
        sync_completion_status_tensor=lambda uuids: ({"u_done"}, ["u_live"]),
        sync_sequence_metadata=lambda uuids: events.append(("sync_meta", uuids)),
        gather_completed_tokens=lambda uuids: {"u_done": "hello"},
        get_local_indices_for_uuids=lambda uuids: [0],
        release_gpu_kv_pages=lambda idxs: events.append(("rel_gpu", idxs)),
        release_host_kv_pages_for_batch=lambda uuids, remaining_decode_uuids: events.append(
            ("rel_host", uuids, remaining_decode_uuids)
        ),
        report_completion=lambda u, gathered_text: events.append(("report", u, gathered_text)),
    )
    assert active == ["u_live"]
    assert "u_done" not in residency
    assert events == [
        ("sync_meta", ["u_done"]),
        ("rel_gpu", [0]),
        ("rel_host", ["u_done"], []),
        ("finish", 1),
        ("report", "u_done", "hello"),
        ("log", 2, "from=ON_HOLD"),
    ]


def test_configure_decode_wave_local_rows_and_graphs_order():
    events = []
    gb = SimpleNamespace(has_queueing=lambda: False)
    out = configure_decode_wave_local_rows_and_graphs(
        rank=0,
        decode_uuids=["u1"],
        global_batch=gb,
        decode_entry_edge="DECODE_ENTRY",
        attn_wrapper_base="AWB",
        bind_phase_debug=lambda base, batchgen_debug: events.append(("bind_dbg", base, batchgen_debug)),
        sync_sequence_metadata=lambda uuids: events.append(("sync_meta", list(uuids))),
        assign_decode_dp_groups=lambda uuids: events.append("assign_dp"),
        check_local_binding_matches_group=lambda uuids, ctx: events.append(("check_bind", ctx)),
        restore_kda_states_for_decode=lambda uuids: events.append("restore_kda"),
        get_local_indices_for_uuids=lambda uuids: (events.append("get_local") or [3]),
        debug_sequences_for_decode_uuids=lambda uuids: ["seq1"],
        adopt_debug_state=lambda phase: events.append(("adopt_dbg", phase)),
        debug_values=lambda: {"k": 1},
        configure_dispatch_trace=lambda seqs: events.append("trace"),
        config_decoding_for_batch=lambda uuids, idxs: events.append(("cfg_decode", idxs)),
        sync_decode_moe_rank_counts=lambda idxs, reason: events.append(("sync_moe", reason)),
        bind_decode_attention_metadata_for_graph_config=lambda idxs: events.append("bind_attn"),
        update_batch_status=lambda uuids, st, edge: events.append(("upd_status", st, edge)),
        prewarm_decode_jit=lambda: events.append("prewarm"),
        configure_criticality_probe=lambda dbg: events.append("probe"),
        decode_graph_capture_needed_at_configure=lambda q: True,
        warmup_cuda_graphs=lambda: events.append("warmup_graphs"),
    )
    assert isinstance(out, DecodeWaveConfigOutcome)
    assert out.local_decode_indices == [3]
    assert events.index(("check_bind", "decode entry")) < events.index("get_local")
    assert events[-3:] == ["prewarm", "probe", "warmup_graphs"]


def test_finalize_decode_wave_interval_breaks_and_holds_on_watermark(monkeypatch):
    events = []
    monkeypatch.setattr(decode_engine.dist, "barrier", lambda: events.append("barrier"))
    seq = SimpleNamespace(status=SequenceStatus.IN_DECODE)
    class _FakeGlobalBatch:
        def has_queueing(self):
            return True

        def has_evicted(self):
            return False

        def get_sequences_by_status(self, st):
            return ["q1"] if st == SequenceStatus.QUEUEING else []

        def get_sequence(self, u):
            return seq

        def __len__(self):
            return 2

    gb = _FakeGlobalBatch()
    out = finalize_decode_wave_interval(
        rank=0,
        decode_uuids=["u1"],
        decode_group_idx=1,
        global_batch=gb,
        admission_queue=object(),
        enable_host_kv_eviction=False,
        multi_batch_diag=False,
        finish_decode_interval=lambda: events.append("finish_interval"),
        poll_admissions=lambda: (events.append("poll") or True),
        check_host_kv_watermark_trigger=lambda: True,
        put_sequences_on_hold=lambda uuids: events.append(("hold", uuids)),
    )
    assert isinstance(out, DecodeWaveExitOutcome)
    assert out.break_for_prefill is True
    assert events == ["finish_interval", "barrier", "poll", ("hold", ["u1"])]
