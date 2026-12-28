"""Context-built CPU tests for ``PrefillPolicy`` (zero stand-in worker).

Exercises ``PrefillPolicy.guard_state``, ``plan_unsatisfiable_rejections``,
``apply_unsatisfiable_rejections``, ``reject_unsatisfiable_requests``, and
``reserve_host_kv`` directly from a ``PrefillPhaseContext`` with pure fakes.
"""

from __future__ import annotations

from types import SimpleNamespace
import pytest


def _load_prefill_policy():
    from batchgen.worker.admission.prefill_selection import PrefillPolicy

    return PrefillPolicy


class _FakeSequence:
    PAGE_SIZE = 64

    def __init__(self, uuid: str, global_idx: int, prompt_length: int = 128):
        self.uuid = uuid
        self.global_idx = global_idx
        self.prompt_length = prompt_length
        self.batch_id = "b0"
        self.host_pages_allocated = 0
        self.host_token_capacity = 0
        self.host_owned_pages = 0
        self.kda_record_pages = 0
        self.buffer_slot_released = False
        self.shared_calls = []

    def release_buffer_slot(self) -> None:
        self.buffer_slot_released = True

    def commit_host_reservation(
        self, pages: int, tokens: int, owned: int, *, kda_record_pages=None
    ) -> None:
        self.host_pages_allocated = pages
        self.host_token_capacity = tokens
        self.host_owned_pages = owned
        if kda_record_pages is not None:
            self.kda_record_pages = int(kda_record_pages)

    def share_owned_pages(self, shared_pages: int, *, where: str) -> None:
        self.shared_calls.append((shared_pages, where))


class _FakePool:
    def __init__(self, seqs):
        self._seqs = {s.uuid: s for s in seqs}
        self.removed = []

    def get_sequence(self, uuid: str):
        return self._seqs.get(uuid)

    def remove_sequence(self, uuid: str) -> None:
        self.removed.append(uuid)
        self._seqs.pop(uuid, None)


class _FakeHostView:
    def __init__(self, *, fail_allocate: bool = False):
        self.fail_allocate = fail_allocate
        self.registered = []
        self.allocated = []
        self.released = []
        self.unregistered = []

    def register_sequences(self, ids) -> None:
        self.registered.extend(ids)

    def allocate_pages_for_sequences(self, reqs) -> None:
        if self.fail_allocate:
            raise RuntimeError("boom allocate")
        self.allocated.extend(reqs)

    def release_sequence_pages(self, ids) -> None:
        self.released.extend(ids)

    def unregister_sequences(self, ids) -> None:
        self.unregistered.extend(ids)


def _make_ctx(pool, *, rank: int = 0, enable_prefix_cache: bool = False):
    resumed = []
    prefix = SimpleNamespace(
        prefix_sequence_states={},
        drop_wave_refs=lambda gids, sids: [],
        resume_shared_prefix_credit=lambda: resumed.append(1),
        _resumed=resumed,
    )
    seq_table = SimpleNamespace(
        pop_by_uuid=lambda u: None,
        uuid_to_local={},
        local_to_uuid={},
    )
    traj = SimpleNamespace(trajectory_book=None)
    return SimpleNamespace(
        facts=SimpleNamespace(
            rank=rank,
            world_size=1,
            device="cpu",
            enable_prefix_cache=enable_prefix_cache,
        ),
        sched=SimpleNamespace(
            pool=pool,
            seq_table=seq_table,
            trajectories=traj,
        ),
        prefix=prefix,
    )


def test_guard_state_appends_reservation_outcome_and_preserves_none():
    PrefillPolicy = _load_prefill_policy()
    assert PrefillPolicy.guard_state(None, "committed") is None
    assert PrefillPolicy.guard_state(("s", 1), "rejected_by_capacity_snapshot") == (
        "s",
        1,
        "rejected_by_capacity_snapshot",
    )


def test_plan_and_apply_unsatisfiable_rejections_skips_evicted_and_reports_errors():
    PrefillPolicy = _load_prefill_policy()
    seq_big = _FakeSequence("u-big", 1)
    seq_ok = _FakeSequence("u-ok", 2)
    seq_evicted = _FakeSequence("u-evicted", 3)
    pool = _FakePool([seq_big, seq_ok, seq_evicted])
    ctx = _make_ctx(pool, rank=0)
    queue_msgs = []
    publishes = []

    selection = SimpleNamespace(
        candidates=(
            SimpleNamespace(uuid="u-big", node_id=0, is_evicted=False),
            SimpleNamespace(uuid="u-ok", node_id=0, is_evicted=False),
            SimpleNamespace(uuid="u-evicted", node_id=0, is_evicted=True),
        )
    )
    required = {"u-big": 20, "u-ok": 10, "u-evicted": 50}
    plan = PrefillPolicy.plan_unsatisfiable_rejections(selection, [10], required)
    assert [item.uuid for item in plan] == ["u-big"]

    released_slots = []
    rejected = PrefillPolicy.apply_unsatisfiable_rejections(
        ctx,
        plan,
        query_book={},
        response_queue=SimpleNamespace(put=queue_msgs.append),
        publish_capacity=lambda: publishes.append(1),
        release_slot=lambda u, *, query_book, table: released_slots.append(u),
    )
    assert rejected == ["u-big"]
    assert released_slots == ["u-big"]
    assert pool.removed == ["u-big"]
    assert len(publishes) == 1
    assert len(queue_msgs) == 1
    assert queue_msgs[0]["error"]["code"] == "host_kv_capacity_exceeded"


def test_reserve_host_kv_commits_and_rolls_back_cleanly():
    PrefillPolicy = _load_prefill_policy()

    # Happy commit path
    seq = _FakeSequence("u1", 10)
    pool = _FakePool([seq])
    ctx = _make_ctx(pool, enable_prefix_cache=False)
    host_view = _FakeHostView()
    reserved_kda = []
    outcome = PrefillPolicy.reserve_host_kv(
        ctx,
        ["u1"],
        host_view=host_view,
        pool_wave_getter=lambda: None,
        prefix_cache_coordinator=None,
        attach_prefix_cache=lambda _u: None,
        build_reservation_plan=lambda _u: ({"u1": (2, 128)}, [("u1", 128)]),
        collective_capacity_ok=lambda _reqs, local_error=False: (not local_error, []),
        retry_capacity_after_reclaim=lambda _reqs, _rows: False,
        suspend_shared_prefix_credit=lambda _r: None,
        release_prefix_attachments=lambda _ids: None,
        host_views_by_group=lambda: {0: host_view},
        allocate_pool_host_pages=lambda _v, _s: None,
        reserve_kda_records=reserved_kda.extend,
        rollback_kda_record_reservations=lambda _ids: None,
        kda_record_pages_per_sequence=lambda: 3,
    )
    assert outcome.committed is True
    assert outcome.reservation_outcome == "committed"
    assert outcome.clear_pool_wave is False
    assert seq.host_pages_allocated == 2
    assert seq.host_token_capacity == 128
    assert seq.kda_record_pages == 3
    assert reserved_kda == ["u1"]
    assert ctx.prefix._resumed == [1]

    # Allocator failure rollback path
    seq2 = _FakeSequence("u2", 20)
    pool2 = _FakePool([seq2])
    ctx2 = _make_ctx(pool2, enable_prefix_cache=False)
    failing_view = _FakeHostView(fail_allocate=True)
    suspended = []
    rolled_back_kda = []
    released_att = []
    outcome2 = PrefillPolicy.reserve_host_kv(
        ctx2,
        ["u2"],
        host_view=failing_view,
        pool_wave_getter=lambda: None,
        prefix_cache_coordinator=None,
        attach_prefix_cache=lambda _u: None,
        build_reservation_plan=lambda _u: ({"u2": (2, 128)}, [("u2", 128)]),
        collective_capacity_ok=lambda _reqs, local_error=False: (not local_error, []),
        retry_capacity_after_reclaim=lambda _reqs, _rows: False,
        suspend_shared_prefix_credit=suspended.append,
        release_prefix_attachments=released_att.extend,
        host_views_by_group=lambda: {0: failing_view},
        allocate_pool_host_pages=lambda _v, _s: None,
        reserve_kda_records=lambda _u: None,
        rollback_kda_record_reservations=rolled_back_kda.extend,
        kda_record_pages_per_sequence=lambda: 0,
    )
    assert outcome2.committed is False
    assert outcome2.reservation_outcome == "rolled_back_after_allocator_failure"
    assert outcome2.clear_pool_wave is True
    assert failing_view.released == [20]
    assert failing_view.unregistered == [20]
    assert rolled_back_kda == [20]
    assert released_att == [20]
    assert suspended == ["rolled_back_after_allocator_failure"]
    assert seq2.host_pages_allocated == 0


def test_reserve_host_kv_retries_reclaim_once_and_rejects_on_second_shortfall():
    PrefillPolicy = _load_prefill_policy()
    seq = _FakeSequence("u3", 30)
    pool = _FakePool([seq])
    ctx = _make_ctx(pool, enable_prefix_cache=True)
    host_view = _FakeHostView()
    retries = []
    suspended = []
    released_att = []

    outcome = PrefillPolicy.reserve_host_kv(
        ctx,
        ["u3"],
        host_view=host_view,
        pool_wave_getter=lambda: None,
        prefix_cache_coordinator=None,
        attach_prefix_cache=lambda _u: None,
        build_reservation_plan=lambda _u: ({"u3": (2, 128)}, [("u3", 128)]),
        collective_capacity_ok=lambda _reqs, local_error=False: (False, [(0, 1, 2)]),
        retry_capacity_after_reclaim=lambda reqs, rows: (retries.append((reqs, rows)) or False),
        suspend_shared_prefix_credit=suspended.append,
        release_prefix_attachments=released_att.extend,
        host_views_by_group=lambda: {0: host_view},
        allocate_pool_host_pages=lambda _v, _s: None,
        reserve_kda_records=lambda _u: None,
        rollback_kda_record_reservations=lambda _ids: None,
        kda_record_pages_per_sequence=lambda: 0,
    )
    assert len(retries) == 1
    assert outcome.committed is False
    assert outcome.reservation_outcome == "rejected_by_capacity_snapshot"
    assert outcome.clear_pool_wave is True
    assert suspended == ["rejected_by_capacity_snapshot"]
    assert released_att == [30]


def test_reserve_host_kv_plan_error_still_reaches_collective_and_raises():
    PrefillPolicy = _load_prefill_policy()
    seq = _FakeSequence("u4", 40)
    pool = _FakePool([seq])
    ctx = _make_ctx(pool, enable_prefix_cache=False)
    host_view = _FakeHostView()
    collective_calls = []
    released_att = []

    with pytest.raises(RuntimeError, match="host-KV prefill plan failed"):
        PrefillPolicy.reserve_host_kv(
            ctx,
            ["u4"],
            host_view=host_view,
            pool_wave_getter=lambda: None,
            prefix_cache_coordinator=None,
            attach_prefix_cache=lambda _u: None,
            build_reservation_plan=lambda _u: (_ for _ in ()).throw(ValueError("bad plan")),
            collective_capacity_ok=lambda reqs, local_error=False: (
                collective_calls.append(local_error) or (False, None)
            ),
            retry_capacity_after_reclaim=lambda _reqs, _rows: False,
            suspend_shared_prefix_credit=lambda _r: None,
            release_prefix_attachments=released_att.extend,
            host_views_by_group=lambda: {0: host_view},
            allocate_pool_host_pages=lambda _v, _s: None,
            reserve_kda_records=lambda _u: None,
            rollback_kda_record_reservations=lambda _ids: None,
            kda_record_pages_per_sequence=lambda: 0,
        )
    assert collective_calls == [True]
    assert released_att == [40]


def test_reserve_host_kv_direct_owners_commit_and_rollback():
    from batchgen.worker.decode_state import DecodeRuntimeState
    from batchgen.worker.kv_capacity_state import KVCapacityState
    from batchgen.worker.prefill_state import PrefillRuntimeState
    from batchgen.worker.prefix_reuse_state import PrefixReuseState
    from batchgen.worker.rank_context import RankContext
    from batchgen.worker.state.trajectory_store import TrajectoryStore

    PrefillPolicy = _load_prefill_policy()
    seq = _FakeSequence("u-dir", 55)
    pool = _FakePool([seq])
    host_view = _FakeHostView()
    kv_state = KVCapacityState()
    kv_state.update_host_kv_views(worker_view=host_view)
    prefill_state = PrefillRuntimeState()
    prefix = PrefixReuseState()
    prefix.note_wave_credit(True)
    reserved_ids = []
    rolled_ids = []
    traj = TrajectoryStore()
    traj.kda_record_store = SimpleNamespace(
        record_pages=4,
        reserve=reserved_ids.append,
        rollback_reserved=rolled_ids.extend,
    )
    rank_ctx = RankContext(
        rank=0, world_size=1, local_rank=0, local_world_size=1, decode_group_size=1
    )
    released_attachments = []
    kv_engine = SimpleNamespace(
        _prefill_host_reservation_plan=lambda ctx, uuids, _owns_host_kv: (
            {"u-dir": (2, 128)},
            [("u-dir", 128)],
        ),
        _collective_prefill_host_capacity_ok=lambda ctx, reqs, err, **kw: (
            not err and kw["kda_record_pages_per_sequence"] == 4,
            [],
        ),
        _retry_prefill_host_capacity_after_reclaim=lambda *a, **kw: False,
        _release_prefix_cache_attachments=lambda ctx, gids: released_attachments.extend(gids),
        _host_views_by_group=lambda ctx: {0: host_view},
    )
    ctx = _make_ctx(pool, enable_prefix_cache=False)
    ctx.facts.rank_ctx = rank_ctx

    outcome = PrefillPolicy.reserve_host_kv(
        ctx,
        ["u-dir"],
        prefill_state=prefill_state,
        kv_state=kv_state,
        prefix_reuse=prefix,
        traj_store=traj,
        kv_engine=kv_engine,
        rank_ctx=rank_ctx,
    )
    assert outcome.committed is True
    assert prefill_state.reservation_outcome == "committed"
    assert seq.kda_record_pages == 4
    assert reserved_ids == [55]

    # Failure rollback clears prefill_state.pool_wave and rolls back KDA records directly.
    seq_fail = _FakeSequence("u-fail", 66)
    pool_fail = _FakePool([seq_fail])
    failing_view = _FakeHostView(fail_allocate=True)
    kv_state_fail = KVCapacityState()
    kv_state_fail.update_host_kv_views(worker_view=failing_view)
    prefill_state_fail = PrefillRuntimeState()
    prefill_state_fail.pool_wave = SimpleNamespace(global_ids=[66], segment_sids={})
    prefix_fail = PrefixReuseState()
    prefix_fail.note_wave_credit(True)
    ctx_fail = _make_ctx(pool_fail, enable_prefix_cache=False)
    ctx_fail.facts.rank_ctx = rank_ctx
    kv_engine_fail = SimpleNamespace(
        _prefill_host_reservation_plan=lambda ctx, uuids, _owns_host_kv: (
            {"u-fail": (2, 128)},
            [("u-fail", 128)],
        ),
        _collective_prefill_host_capacity_ok=lambda ctx, reqs, err, **kw: (not err, []),
        _retry_prefill_host_capacity_after_reclaim=lambda *a, **kw: False,
        _release_prefix_cache_attachments=lambda ctx, gids: released_attachments.extend(gids),
        _host_views_by_group=lambda ctx: {0: failing_view},
    )
    outcome_fail = PrefillPolicy.reserve_host_kv(
        ctx_fail,
        ["u-fail"],
        prefill_state=prefill_state_fail,
        kv_state=kv_state_fail,
        prefix_reuse=prefix_fail,
        traj_store=traj,
        kv_engine=kv_engine_fail,
        rank_ctx=rank_ctx,
    )
    assert outcome_fail.committed is False
    assert prefill_state_fail.pool_wave is None
    assert prefill_state_fail.reservation_outcome == "rolled_back_after_allocator_failure"
    assert rolled_ids == [66]
    assert released_attachments == [66]
    assert prefix_fail.shared_prefix_credit_suspended is True

    # apply_unsatisfiable_rejections drops decode_state.batch_logprobs directly.
    from batchgen.worker.state.sequence_table import SequenceTable

    decode_state = DecodeRuntimeState()
    decode_state.batch_logprobs = {"u-fail": object()}
    selection = SimpleNamespace(
        candidates=(SimpleNamespace(uuid="u-fail", node_id=0, is_evicted=False),)
    )
    rejected = PrefillPolicy.reject_unsatisfiable_requests(
        ctx_fail,
        selection,
        [1],
        {"u-fail": 5},
        query_book={},
        response_queue=None,
        rank_ctx=rank_ctx,
        pool=pool_fail,
        seq_table=SequenceTable(),
        traj_store=traj,
        decode_state=decode_state,
        model_context_length=128,
    )
    assert rejected == ["u-fail"]
    assert "u-fail" not in decode_state.batch_logprobs


def test_run_prefill_wave_reserve_passes_string_model_name_not_kv_profile_source():
    import ast
    from pathlib import Path

    worker_path = (
        Path(__file__).resolve().parents[2]
        / "batchgen"
        / "worker"
        / "engine"
        / "batchgen_worker.py"
    )
    tree = ast.parse(worker_path.read_text(encoding="utf-8"))
    method = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_run_prefill_wave_reserve"
    )
    reserve_calls = [
        n
        for n in ast.walk(method)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "reserve_host_kv"
    ]
    assert len(reserve_calls) == 1
    kw = {k.arg: k.value for k in reserve_calls[0].keywords}
    assert "huggingface_ckpt_name" in kw
    # PrefillPolicy.reserve_host_kv forwards huggingface_ckpt_name to
    # require_prefix_cache_model_support(), which requires a str model id,
    # never a KVProfileSource wrapper.
    assert ast.unparse(kw["huggingface_ckpt_name"]) == "self.huggingface_ckpt_name"

