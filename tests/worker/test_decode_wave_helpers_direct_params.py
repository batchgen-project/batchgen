"""Direct-parameter unit tests for D8 Slots 13-16 decode wave helpers."""

import inspect
from types import SimpleNamespace
from unittest.mock import Mock

from tests.worker.test_decode_round_deps import make_deps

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
        sequences_with_gpu_kv=residency,
        prepare_decode_batch=lambda: ["u_live"],
        sync_ctx=object(),
        rank_sync=SimpleNamespace(
            _sync_decode_uuids_tensor=lambda ctx, decode_uuids: list(decode_uuids),
            _sync_completion_status_tensor=lambda ctx, decode_uuids: ({"u_done"}, ["u_live"]),
        ),
        sync_sequence_metadata=lambda uuids: events.append(("sync_meta", uuids)),
        gather_completed_tokens=lambda uuids: {"u_done": "hello"},
        index_req=decode_engine.IndexLookupRequest(0, {0: "u_done", 1: "u_live"}, {"u_done": 0, "u_live": 1}, gb),
        decode_ctx=object(),
        kv_engine=SimpleNamespace(
            _release_gpu_kv_pages=lambda ctx, idxs: events.append(("rel_gpu", idxs)),
            _release_host_kv_pages_for_batch=lambda ctx, uuids, remaining_decode_uuids: events.append(
                ("rel_host", uuids, remaining_decode_uuids)
            ),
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


def test_configure_decode_wave_local_rows_and_graphs_order(monkeypatch):
    events = []
    gb = SimpleNamespace(has_queueing=lambda: False, get_sequence=lambda uuid: "seq1")
    restore = Mock(side_effect=lambda *a, **kw: events.append("restore_kda"))
    monkeypatch.setattr(decode_engine.kda_lifecycle, "restore_wave_decode_states", restore)
    status = Mock(side_effect=lambda *a: events.append("upd_status"))
    monkeypatch.setattr(decode_engine, "update_batch_status", status)
    indices = decode_engine.IndexLookupRequest(0, {3: "u1"}, {"u1": 3}, gb)
    lookup = Mock(side_effect=lambda req, uuids: events.append("get_local") or [3])
    monkeypatch.setattr(decode_engine.IndexManager, "get_local_indices_for_uuids", lookup)
    deps = make_deps(
        rank_ctx=SimpleNamespace(rank=0, world_size=1),
        global_batch=gb,
        seq_table=Mock(check_binding_matches_group=Mock(
            side_effect=lambda uuids, where, **kw: events.append(("check_bind", where))
        )),
        phase_state_mod=Mock(bind_debug=Mock(side_effect=lambda *a, **kw: events.append("bind_dbg"))),
        attn_wrapper_base=Mock(),
        parallel_manager=Mock(configure_decode_dispatch_trace=Mock(side_effect=lambda *a: events.append("trace"))),
        phase_runtime=Mock(), kv_state=Mock(),
        kv_engine=Mock(config_decoding_for_batch=Mock(side_effect=lambda *a, **kw: events.append("cfg_decode"))),
        rank_sync=Mock(sync_decode_moe_rank_counts=Mock(side_effect=lambda *a, **kw: events.append("sync_moe"))),
        graph_runtime=Mock(configure_criticality_probe=Mock(side_effect=lambda *a, **kw: events.append("probe"))),
    )
    out = configure_decode_wave_local_rows_and_graphs(
        deps=deps, index_req=indices, args=object(), model_context_length=1024,
        decode_uuids=["u1"],
        sync_sequence_metadata=lambda uuids: events.append(("sync_meta", list(uuids))),
        assign_decode_dp_groups=lambda uuids: events.append("assign_dp"),
        adopt_debug_state=lambda phase: events.append(("adopt_dbg", phase)),
        debug_values=lambda: {"k": 1},
        bind_decode_attention_metadata_for_graph_config=lambda idxs: events.append("bind_attn"),
        prewarm_decode_jit=lambda: events.append("prewarm"),
        decode_graph_capture_needed_at_configure=lambda q: True,
        warmup_cuda_graphs=lambda: events.append("warmup_graphs"),
    )
    assert isinstance(out, DecodeWaveConfigOutcome)
    assert out.local_decode_indices == [3]
    lookup.assert_called_once_with(indices, ["u1"])
    assert deps.kv_engine.config_decoding_for_batch.call_args.kwargs["ctx"] is deps.phase_ctx
    status.assert_called_once_with(gb, 0, ["u1"], SequenceStatus.IN_DECODE, decode_engine.StatusEdge.DECODE_ENTRY)
    assert events == [
        ("sync_meta", ["u1"]), "assign_dp", ("check_bind", "decode entry"), "restore_kda",
        "get_local", ("adopt_dbg", "decode"), "bind_dbg", "trace", "cfg_decode",
        "sync_moe", "bind_attn", "upd_status", ("sync_meta", ["u1"]), "prewarm", "probe", "warmup_graphs",
    ]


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
        decode_ctx=object(), sync_sequence_metadata=Mock(),
        kv_engine=SimpleNamespace(
            _put_sequences_on_hold=lambda ctx, uuids, *, _sync_sequence_metadata: events.append(("hold", uuids))
        ),
    )
    assert isinstance(out, DecodeWaveExitOutcome)
    assert out.break_for_prefill is True
    assert events == ["finish_interval", "barrier", "poll", ("hold", ["u1"])]
