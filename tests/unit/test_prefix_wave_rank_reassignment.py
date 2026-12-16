"""A selected wave may change owners after admission bound local query slots."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from batchgen.worker.state.query_slots import bind_query_book_slot, release_query_book_slot
from batchgen.sequence import SequenceStatus
from batchgen.worker.admission.intake import IntakePolicy
from batchgen.worker.prefill_engine import PrefillDeploymentConfig, PrefillEngine
from batchgen.worker.prefix_reuse_state import PrefixReuseState
from batchgen.worker.rank_context import RankContext
from tests.worker.worker_fakes import attach_identity


WORKER = Path(__file__).resolve().parents[2] / "batchgen" / "worker" / "engine" / "batchgen_worker.py"


def _default_dist():
    return SimpleNamespace(
        all_gather=lambda out, value: [item.copy_(value) for item in out]
    )


def _attach_prefill_engine(worker_state, *, rank, world_size, model_name="", cached_profiles=None):
    prefix_reuse = PrefixReuseState(rank=rank, world_size=world_size)
    if cached_profiles is not None:
        prefix_reuse.update_prefix_cache_state(rank_cost_profiles=cached_profiles)
    engine = PrefillEngine(
        config=PrefillDeploymentConfig(model_name=model_name),
        prefix_reuse=prefix_reuse,
        rank_ctx=RankContext(
            rank=rank,
            world_size=world_size,
            local_rank=rank,
            local_world_size=world_size,
            decode_group_size=1,
        ),
    )
    worker_state._prefill_engine = engine
    worker_state._prefix_rank_packing_mode = (
        lambda seqs: engine._prefix_rank_packing_mode(
            seqs, mode=worker_state.args.prefix_rank_assignment_mode
        )
    )
    worker_state._prefix_rank_cost_profile_disabled = (
        lambda seqs: engine._prefix_rank_cost_profile_disabled(
            seqs, value=worker_state.args.prefix_rank_cost_profile
        )
    )
    worker_state._cached_prefix_rank_cost_profile = (
        lambda disabled=False: engine._cached_prefix_rank_cost_profile(
            disabled, attn_group_size=1
        )
    )
    return engine


def _assignment_method():
    dist_holder = {"dist": _default_dist()}

    def _assign(worker_state, uuids, *, current_wave=False):
        engine = worker_state._prefill_engine
        rt_cfg = worker_state.prefix_cache_runtime_config
        chunk_tokens = int(
            getattr(
                getattr(
                    getattr(worker_state, "engine_config", None),
                    "Module_Batching_Config",
                    None,
                ),
                "prefill_micro_batch_token_cap",
                64,
            )
        )
        return IntakePolicy.assign_ranks_for_prefix_sharing(
            None,
            uuids,
            current_wave=current_wave,
            query_book=worker_state.query_book,
            packing_mode_enabled=worker_state._prefix_rank_packing_mode,
            get_cost_profile=lambda seqs: engine._cached_prefix_rank_cost_profile(
                worker_state._prefix_rank_cost_profile_disabled(seqs),
                attn_group_size=1,
            ),
            page_tokens=int(rt_cfg.group_specs[0].raw_page_tokens),
            chunk_tokens=chunk_tokens,
            rank_ctx=worker_state.rank_ctx,
            device=getattr(worker_state, "torch_device", torch.device("cpu")),
            pool=worker_state.global_batch,
            seq_table=worker_state.seq_table,
            trajectory_tokens=worker_state._trajectory_tokens,
            release_slot=release_query_book_slot,
            dist_module=dist_holder["dist"],
        )

    _assign._dist_holder = dist_holder
    return _assign


def test_selected_wave_releases_old_owner_slots_before_prefill(monkeypatch):
    # Admission bound one sequence to each rank. The selected wave swaps them.
    monkeypatch.setitem(sys.modules, "batchgen.prefix_reuse.wave_plan",
                        SimpleNamespace(assign_ranks_for_sharing=lambda *a, **k: (1, 0)))
    assign = _assignment_method()
    for rank in (0, 1):
        seqs = {
            "a": SimpleNamespace(uuid="a", assigned_rank=0, prompt_length=3,
                                 input_ids=None, text="a",
                                 decoded_tokens=None, kv_token_budget=4),
            "b": SimpleNamespace(uuid="b", assigned_rank=1, prompt_length=3,
                                 input_ids=None, text="b",
                                 decoded_tokens=None, kv_token_budget=4),
        }
        prompts = {"a": torch.tensor([1, 2, 3]), "b": torch.tensor([4, 5, 6])}
        batch = SimpleNamespace(
            get_sequence=seqs.get,
            assign_rank=lambda uuid, owner: setattr(seqs[uuid], "assigned_rank", owner),
        )
        old = "a" if rank == 0 else "b"
        new = "b" if rank == 0 else "a"
        worker_state = SimpleNamespace(
            global_batch=batch,
            prefix_cache_runtime_config=SimpleNamespace(
                group_specs=[SimpleNamespace(raw_page_tokens=2)]),
            query_book={0: object()},
        )
        attach_identity(worker_state, rank=rank, world_size=2,
                        local_world_size=2, bound={old: 0})
        # Prompts live in the trajectory book after admission.
        worker_state._trajectory_tokens = (
            lambda seq, length=None, **_: prompts[seq.uuid][:length]
        )
        worker_state.args = SimpleNamespace(
            prefix_rank_assignment_mode="global_idx", prefix_rank_cost_profile="on"
        )
        _attach_prefill_engine(worker_state, rank=rank, world_size=2)
        assign(worker_state, ["a", "b"], current_wave=True)
        assert worker_state._uuid_to_local_map == {}
        assert worker_state._local_to_uuid_map == {}
        assert worker_state.query_book == {}
        assert worker_state._free_local_indices == {0}
        assert seqs[new].assigned_rank == rank

        # Config prefill binds the new owner into the released local slot.
        # The freed slot must be reused, so the never-used counter must not
        # advance -- the same pair the raw-container helper used to return.
        counter_before = worker_state.seq_table.next_local_idx
        idx = bind_query_book_slot(
            new, seqs[new], query_book=worker_state.query_book,
            table=worker_state.seq_table,
        )
        assert idx == 0
        assert worker_state.seq_table.next_local_idx == counter_before
        assert worker_state._local_to_uuid_map == {0: new}


def _legacy_must_not_run(*a, **k):
    raise AssertionError("packing mode must not call the legacy assigner")


def _install_packer(monkeypatch, ranks, recorder):
    """Stub the prefix modules: record the call and return ``ranks``.

    ``prompt_score_from_length`` is the pinned-load helper, stubbed as the
    prompt's length so a pinned entry names the length the worker scored.
    """

    def pack_wave_ranks(prompts, *, world_size, block_tokens, chunk_tokens,
                        profile, fixed=()):
        recorder["prompts"] = [list(prompt) for prompt in prompts]
        recorder["fixed"] = list(fixed)
        recorder["block_tokens"] = block_tokens
        recorder["chunk_tokens"] = chunk_tokens
        return SimpleNamespace(
            ranks=tuple(ranks), predicted=(0.0,) * world_size, round_used=3
        )

    monkeypatch.setitem(
        sys.modules, "batchgen.prefix_reuse.rank_packing",
        SimpleNamespace(
            pack_wave_ranks=pack_wave_ranks,
            prompt_score=lambda tokens, **kwargs: float(len(tokens)),
            prompt_score_from_length=lambda length, **kwargs: float(length),
        ),
    )
    monkeypatch.setitem(
        sys.modules, "batchgen.prefix_reuse.executor_cost",
        SimpleNamespace(find_executor_cost_profile=lambda *a: None),
    )
    monkeypatch.setitem(
        sys.modules, "batchgen.prefix_reuse.wave_plan",
        SimpleNamespace(assign_ranks_for_sharing=_legacy_must_not_run),
    )


def _packing_worker(rank, seqs, slots, *, world_size=2):
    batch = SimpleNamespace(
        get_sequence=seqs.get,
        assign_rank=lambda uuid, owner: setattr(seqs[uuid], "assigned_rank", owner),
    )
    worker_state = SimpleNamespace(
        global_batch=batch,
        model_name="gpt-oss-120b", torch_device=torch.device("cpu"),
        # A cached profile keeps the CUDA device-name lookup out of this test.
        # Pre-seeded cache (keyed by the A/B arm, False = profile arm),
        # so no fake needs a CUDA device query.
        _prefix_rank_cost_profiles={False: None},
        prefix_cache_runtime_config=SimpleNamespace(
            group_specs=[SimpleNamespace(raw_page_tokens=2)]),
        engine_config=SimpleNamespace(
            Module_Batching_Config=SimpleNamespace(prefill_micro_batch_token_cap=64)),
        # Startup resolved the server prefill mode: every wave is streamed.
        _server_prefill_moe_mode_resolved=("streamed",),
        args=SimpleNamespace(
            prefix_rank_assignment_mode="packing_v2", prefix_rank_cost_profile="on"
        ),
        query_book={index: object() for index in slots.values()},
    )
    attach_identity(worker_state, rank=rank, world_size=world_size,
                    local_world_size=world_size, local_rank=rank,
                    bound=dict(slots))
    worker_state._prefill_attn_tp_size = lambda: 1
    _attach_prefill_engine(
        worker_state,
        rank=rank,
        world_size=world_size,
        model_name="gpt-oss-120b",
        cached_profiles={False: None},
    )
    # Prompts live in the trajectory book after admission; these stubs keep
    # the tokens on input_ids and serve them through the book contract.
    worker_state._trajectory_tokens = (
        lambda seq, length=None, **_: seq.input_ids[0, :length]
    )
    return worker_state


def _mixed_wave(rank):
    """One re-entering member on rank 1 plus one queued member per rank.

    The reconstructed prompt lives in the node-shared trajectory book, so
    every rank reads the same tokens for the pinned load.
    """
    evicted = SimpleNamespace(
        uuid="e", assigned_rank=1, prompt_length=4, status=SequenceStatus.EVICTED,
        input_ids=torch.tensor([[1, 2, 3, 9]]),
        evicted_token_ids=torch.tensor([1, 2, 3, 9]) if rank == 1 else None,
    )
    return {
        "e": evicted,
        "q0": SimpleNamespace(uuid="q0", assigned_rank=0, prompt_length=3,
                              status=SequenceStatus.QUEUEING,
                              input_ids=torch.tensor([[4, 5, 6]]),
                              evicted_token_ids=None),
        "q1": SimpleNamespace(uuid="q1", assigned_rank=1, prompt_length=2,
                              status=SequenceStatus.QUEUEING,
                              input_ids=torch.tensor([[7, 8]]),
                              evicted_token_ids=None),
    }


def test_packing_mode_pins_the_evicted_member_and_repacks_only_queued(monkeypatch):
    assign = _assignment_method()
    for rank in (0, 1):
        seqs = _mixed_wave(rank)
        # q0 and q1 swap ranks; the evicted member keeps rank 1.
        recorder = {}
        _install_packer(monkeypatch, (1, 0), recorder)
        moved_away = "q0" if rank == 0 else "q1"
        worker_state = _packing_worker(rank, seqs, {moved_away: 4})
        free_before = set(worker_state._free_local_indices)
        assign(worker_state, ["e", "q0", "q1"], current_wave=True)

        assert recorder["prompts"] == [[4, 5, 6], [7, 8]]
        assert recorder["fixed"] == [(1, 4.0)]
        assert recorder["block_tokens"] == 2 and recorder["chunk_tokens"] == 64
        assert seqs["e"].assigned_rank == 1
        assert (seqs["q0"].assigned_rank, seqs["q1"].assigned_rank) == (1, 0)
        # Only the queued member that left this rank gives its slot back.
        assert worker_state._uuid_to_local_map == {}
        assert worker_state._local_to_uuid_map == {}
        assert worker_state.query_book == {}
        assert worker_state._free_local_indices == free_before | {4}


def test_packing_mode_keeps_the_evicted_members_slot(monkeypatch):
    # The evicted member owns rank 1's slot and is never reassigned, so the
    # slot must survive a wave in which a queued member also stays put.
    recorder = {}
    _install_packer(monkeypatch, (1, 1), recorder)
    seqs = _mixed_wave(1)
    worker_state = _packing_worker(1, seqs, {"e": 6, "q1": 7})
    free_before = set(worker_state._free_local_indices)
    _assignment_method()(worker_state, ["e", "q0", "q1"], current_wave=True)
    assert seqs["e"].assigned_rank == 1 and seqs["q1"].assigned_rank == 1
    assert worker_state._uuid_to_local_map == {"e": 6, "q1": 7}
    # No slot is returned (the set is the fixture's, unchanged).
    assert worker_state._free_local_indices == free_before


def test_packing_mode_raises_when_ranks_disagree(monkeypatch):
    recorder = {}
    _install_packer(monkeypatch, (1, 0), recorder)
    seqs = _mixed_wave(0)
    worker_state = _packing_worker(0, seqs, {"q0": 4})
    assign = _assignment_method()

    def diverging_all_gather(out, value):
        out[0].copy_(value)
        out[1].fill_(7)  # one peer reports a different digest for this wave

    assign._dist_holder["dist"] = SimpleNamespace(all_gather=diverging_all_gather)
    with pytest.raises(RuntimeError, match="diverged across ranks.*inputs differ"):
        assign(worker_state, ["e", "q0", "q1"], current_wave=True)


def test_packing_mode_names_packer_non_determinism(monkeypatch):
    # Same inputs everywhere but a peer computed another layout: the error must
    # blame the packer, not the synced metadata.
    _install_packer(monkeypatch, (1, 0), {})
    seqs = _mixed_wave(0)
    worker_state = _packing_worker(0, seqs, {"q0": 4})
    assign = _assignment_method()

    def digest_only_all_gather(out, value):
        out[0].copy_(value)
        out[1].copy_(value)
        out[1][1] += 1  # identical input fingerprint, different digest

    assign._dist_holder["dist"] = SimpleNamespace(all_gather=digest_only_all_gather)
    with pytest.raises(RuntimeError, match="identical inputs: packer non-determinism"):
        assign(worker_state, ["e", "q0", "q1"], current_wave=True)


def test_receipt_packing_pins_only_sequences_that_owe_a_prefill(monkeypatch):
    # An earlier batch left a completed sequence on rank 0 and a queued one on
    # rank 1. Only the queued one still owes rank 1 a prefill.
    recorder = {}
    _install_packer(monkeypatch, (0,), recorder)
    seqs = {
        "done": SimpleNamespace(uuid="done", assigned_rank=0, prompt_length=5,
                                status=SequenceStatus.COMPLETED,
                                input_ids=torch.tensor([[1, 2, 3, 4, 5]]),
                                evicted_token_ids=None),
        "wait": SimpleNamespace(uuid="wait", assigned_rank=1, prompt_length=2,
                                status=SequenceStatus.QUEUEING,
                                input_ids=torch.tensor([[6, 7]]),
                                evicted_token_ids=None),
        "new": SimpleNamespace(uuid="new", assigned_rank=None, prompt_length=3,
                               status=SequenceStatus.QUEUEING,
                               input_ids=torch.tensor([[8, 9, 10]]),
                               evicted_token_ids=None),
    }
    worker_state = _packing_worker(0, seqs, {})
    iterable = type("Batch", (SimpleNamespace,), {"__iter__": lambda self: iter(seqs.values())})
    worker_state.global_batch = iterable(**vars(worker_state.global_batch))
    _assignment_method()(worker_state, ["new"])
    assert recorder["fixed"] == [(1, 2.0)]
    assert recorder["prompts"] == [[8, 9, 10]]


def test_opt_out_mode_still_uses_the_legacy_assigner(monkeypatch):
    calls = []

    def assign_ranks_for_sharing(prompts, **kwargs):
        calls.append((list(prompts), kwargs))
        return (0, 1)

    recorder = {}
    _install_packer(monkeypatch, (1, 1), recorder)
    monkeypatch.setitem(sys.modules, "batchgen.prefix_reuse.wave_plan",
                        SimpleNamespace(assign_ranks_for_sharing=assign_ranks_for_sharing))
    seqs = _mixed_wave(0)
    worker_state = _packing_worker(0, seqs, {"q0": 4})
    worker_state.args.prefix_rank_assignment_mode = "global_idx"
    _assignment_method()(worker_state, ["q0", "q1"], current_wave=True)
    assert len(calls) == 1 and calls[0][0] == [[4, 5, 6], [7, 8]]
    assert calls[0][1]["initial_loads"] == [0, 0]
    assert recorder == {}  # the packer was never consulted
    assert (seqs["q0"].assigned_rank, seqs["q1"].assigned_rank) == (0, 1)


def test_rejected_wave_rebinds_reassigned_slots_for_next_iteration(monkeypatch):
    """When _run_prefill_wave_reserve rejects a wave after current_wave reassignment,
    re-binding local query-book slots restores the invariant so a subsequent
    reassignment does not raise 'missing local slot for reassigned'.
    """
    source = WORKER.read_text()
    idx = source.index("if prefill_uuids and not self._run_prefill_wave_reserve(prefill_uuids):")
    rejection_block = source[idx:idx + 800]
    assert "if reassigned_wave:" in rejection_block
    assert "bind_local_query_book_for_admitted" in rejection_block

    # Exercise two consecutive reassignments separated by the rejection rebind helper,
    # including a sequence ("c") whose owner does NOT change (must not hit SequenceSlotCollisionError).
    layouts = iter([(1, 0, 0), (0, 1, 1)])
    monkeypatch.setitem(
        sys.modules,
        "batchgen.prefix_reuse.wave_plan",
        SimpleNamespace(assign_ranks_for_sharing=lambda *a, **k: next(layouts)),
    )
    assign = _assignment_method()
    for rank in (0, 1):
        layouts = iter([(1, 0, 0), (0, 1, 1)])
        seqs = {
            "a": SimpleNamespace(uuid="a", assigned_rank=0, prompt_length=3,
                                 status=SequenceStatus.QUEUEING, input_ids=None, text="a",
                                 decoded_tokens=None, kv_token_budget=4),
            "b": SimpleNamespace(uuid="b", assigned_rank=1, prompt_length=3,
                                 status=SequenceStatus.QUEUEING, input_ids=None, text="b",
                                 decoded_tokens=None, kv_token_budget=4),
            "c": SimpleNamespace(uuid="c", assigned_rank=0, prompt_length=3,
                                 status=SequenceStatus.QUEUEING, input_ids=None, text="c",
                                 decoded_tokens=None, kv_token_budget=4),
        }
        prompts = {
            "a": torch.tensor([1, 2, 3]),
            "b": torch.tensor([4, 5, 6]),
            "c": torch.tensor([7, 8, 9]),
        }
        batch = SimpleNamespace(
            get_sequence=seqs.get,
            assign_rank=lambda uuid, owner, _seqs=seqs: setattr(_seqs[uuid], "assigned_rank", owner),
        )
        bound = {"a": 0, "c": 1} if rank == 0 else {"b": 0}
        worker_state = SimpleNamespace(
            global_batch=batch,
            prefix_cache_runtime_config=SimpleNamespace(
                group_specs=[SimpleNamespace(raw_page_tokens=2)]),
            query_book={idx: object() for idx in bound.values()},
        )
        attach_identity(worker_state, rank=rank, world_size=2,
                        local_world_size=2, bound=bound)
        worker_state._trajectory_tokens = lambda seq, length=None, _prompts=prompts, **_: _prompts[seq.uuid][:length]
        worker_state.args = SimpleNamespace(
            prefix_rank_assignment_mode="global_idx", prefix_rank_cost_profile="on"
        )
        _attach_prefill_engine(worker_state, rank=rank, world_size=2)
        # Wave 1 reassigns a: 0->1, b: 1->0, c stays on 0; capacity rejection rebinds only unbound slots.
        assign(worker_state, ["a", "b", "c"], current_wave=True)
        unbound = [u for u in ["a", "b", "c"] if u not in worker_state._uuid_to_local_map]
        IntakePolicy.bind_local_query_book_for_admitted(
            unbound,
            pool=worker_state.global_batch,
            rank_ctx=worker_state.rank_ctx,
            query_book=worker_state.query_book,
            seq_table=worker_state.seq_table,
        )
        # Wave 2 reassigns a: 1->0, b: 0->1, c: 0->1 — must release all rebound slots without error.
        assign(worker_state, ["a", "b", "c"], current_wave=True)
        assert (seqs["a"].assigned_rank, seqs["b"].assigned_rank, seqs["c"].assigned_rank) == (0, 1, 1)
        assert worker_state._uuid_to_local_map == {}


@pytest.mark.parametrize("decode_group_size", [2, 4])
def test_selected_wave_preserves_tp_group_slots_when_assigned_rank_changes(
    monkeypatch, decode_group_size
):
    """Under resident TP (G > 1), QueryBook slots follow decode_dp_group, not assigned_rank.

    Reassigning assigned_rank in a wave must neither crash on a non-owning rank
    (where assigned_rank matched rank but decode_dp_group did not) nor spuriously
    release a live slot on a rank that still owns the sequence via decode_dp_group.
    """
    world_size = 8
    monkeypatch.setitem(
        sys.modules,
        "batchgen.prefix_reuse.wave_plan",
        SimpleNamespace(assign_ranks_for_sharing=lambda *a, **k: (2, 7)),
    )
    assign = _assignment_method()
    for rank in range(world_size):
        # seq "a" belongs to decode_dp_group=0 (ranks 0..G-1) but starts with assigned_rank=5 (outside group 0)
        # seq "b" belongs to decode_dp_group=1 (ranks G..2G-1) and starts with assigned_rank=G (inside group 1)
        seqs = {
            "a": SimpleNamespace(
                uuid="a", assigned_rank=5, decode_dp_group=0, prompt_length=3,
                status=SequenceStatus.QUEUEING, input_ids=None, text="a",
                decoded_tokens=None, kv_token_budget=4,
            ),
            "b": SimpleNamespace(
                uuid="b", assigned_rank=decode_group_size, decode_dp_group=1, prompt_length=3,
                status=SequenceStatus.QUEUEING, input_ids=None, text="b",
                decoded_tokens=None, kv_token_budget=4,
            ),
        }
        prompts = {"a": torch.tensor([1, 2, 3]), "b": torch.tensor([4, 5, 6])}
        batch = SimpleNamespace(
            get_sequence=seqs.get,
            assign_rank=lambda uuid, owner, _seqs=seqs: setattr(_seqs[uuid], "assigned_rank", owner),
        )
        bound = {}
        if rank < decode_group_size:
            bound["a"] = 0
        elif rank < 2 * decode_group_size:
            bound["b"] = 0
        worker_state = SimpleNamespace(
            global_batch=batch,
            prefix_cache_runtime_config=SimpleNamespace(
                group_specs=[SimpleNamespace(raw_page_tokens=2)]
            ),
            query_book={idx: object() for idx in bound.values()},
        )
        attach_identity(
            worker_state,
            rank=rank,
            world_size=world_size,
            local_world_size=world_size,
            decode_group_size=decode_group_size,
            bound=bound,
        )
        worker_state._trajectory_tokens = (
            lambda seq, length=None, _prompts=prompts, **_: _prompts[seq.uuid][:length]
        )
        worker_state.args = SimpleNamespace(
            prefix_rank_assignment_mode="global_idx", prefix_rank_cost_profile="on"
        )
        _attach_prefill_engine(worker_state, rank=rank, world_size=world_size)
        assign(worker_state, ["a", "b"], current_wave=True)
        # Both groups keep their exact QueryBook bindings; non-owning rank 5 did not raise.
        assert worker_state._uuid_to_local_map == bound
        assert set(worker_state.query_book.keys()) == set(bound.values())

