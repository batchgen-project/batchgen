"""Balanced per-wave single-node DP8 prefill admission and rank packing.

Single-node DP prefill whose eight ranks form one decode group: a QUEUEING
prompt's admission-time rank is only a placeholder. Selection admits it
against the wave's aggregate token budget and sequence slots, and the wave is
then packed onto ranks with per-rank item caps (each rank's free recurrent
state slots, less the re-entering members pinned to it).

Covered here, CPU only:
  * ``pack_wave_ranks(max_items_per_rank=...)``: caps are honoured in every
    round, an oversized prefix family is split in prefix-order chunks, and
    count ties go to the emptier rank.
  * ``PrefillScheduler`` under ``free_rank_placement``: aggregate token
    budget and slot budget for free candidates, per-rank limits for pinned
    ones, and the standalone Host charge of a free row.
  * A multi-wave mixed long+short simulation on 8 ranks with 47 slots per
    rank: the admission-time-rank baseline reproduces the 0-vs-47 starvation,
    free placement never leaves a rank empty while another is full.
  * Worker integration seams via ``IntakePolicy`` and ``BatchGenWorker``.
"""

from __future__ import annotations

import ast
import random
from pathlib import Path

import pytest

from batchgen.prefix_reuse.executor_cost import (
    ExecutorCostProfile,
    PROFILES,
)
from batchgen.prefix_reuse.rank_packing import pack_wave_ranks
from batchgen.worker.admission.intake import (
    IntakePolicy,
    assign_admitted_sequences_to_ranks,
)
from batchgen.worker.prefill import (
    PREFILL_CAP_SEQUENCE_SLOTS,
    PREFILL_CAP_TOKEN_BUDGET,
    PrefillCandidate,
    PrefillScheduler,
    PrefillSelectionRequest,
    free_placement_rank_caps,
)


GIB = 1 << 30
BLOCK = 16
CHUNK = 4096
WORLD = 8
SLOTS = 47  # free per-rank recurrent-state slots of one DP8 prefill rank
REPO_ROOT = Path(__file__).resolve().parents[2]


def _synthetic_profile() -> ExecutorCostProfile:
    return ExecutorCostProfile(
        model="test/synthetic-dp8",
        machine="sm10x",
        compute_capability=(10, None),
        memory_gib=(160.0, 320.0),
        group_size=1,
        world_size=WORLD,
        fitted_world_size=WORLD,
        intercept=0.0,
        per_1e5_computed_tokens=1.0,
        per_1e9_attention_pairs=0.02,
        per_100_item_rows=0.512,
        per_chunk=0.08192,
        fitted=False,
    )


# --------------------------------------------------------------------------- #
#  pack_wave_ranks item caps                                                  #
# --------------------------------------------------------------------------- #


def _family(tag: int, members: int, *, prefix_blocks: int = 8, tail: int = 5):
    """``members`` prompts sharing ``prefix_blocks`` blocks, distinct tails."""
    prefix = [tag * 1_000_000 + i for i in range(prefix_blocks * BLOCK)]
    return [prefix + [tag * 1_000_000 + 900_000 + m * 100 + t for t in range(tail)]
            for m in range(members)]


def _pack(prompts, **kwargs):
    kwargs.setdefault("world_size", WORLD)
    kwargs.setdefault("block_tokens", BLOCK)
    kwargs.setdefault("chunk_tokens", CHUNK)
    kwargs.setdefault("profile", None)
    return pack_wave_ranks(prompts, **kwargs)


def _counts(ranks, world=WORLD):
    return [list(ranks).count(rank) for rank in range(world)]


@pytest.mark.parametrize("cap", [1, 3, 7, 47])
def test_uniform_cap_is_honoured_and_every_prompt_is_placed(cap):
    prompts = _family(1, 20) + _family(2, 9) + _family(3, 1)
    random.Random(cap).shuffle(prompts)
    total_cap = cap * WORLD
    prompts = prompts[:total_cap]
    packed = _pack(prompts, max_items_per_rank=cap)
    assert len(packed.ranks) == len(prompts)
    assert all(0 <= rank < WORLD for rank in packed.ranks)
    assert max(_counts(packed.ranks)) <= cap


def test_per_rank_caps_vector_keeps_a_full_rank_empty():
    prompts = _family(1, 12) + _family(2, 12)
    caps = (0, 5, 5, 5, 0, 5, 5, 5)
    packed = _pack(prompts, max_items_per_rank=caps)
    counts = _counts(packed.ranks)
    assert counts[0] == 0 and counts[4] == 0
    assert all(count <= cap for count, cap in zip(counts, caps, strict=True))
    assert sum(counts) == len(prompts)


def test_oversized_family_is_split_in_prefix_order_chunks():
    # One root family holding two sub-families of five. Two ranks of five
    # slots: the family cannot stay whole, so the placement cuts it along
    # prefix order -- each sub-family stays together on one rank -- rather
    # than along the shuffled input order.
    root = list(range(4 * BLOCK))
    sub_a = [root + [500_000] * BLOCK + [600_000 + i] for i in range(5)]
    sub_b = [root + [700_000] * BLOCK + [800_000 + i] for i in range(5)]
    prompts = sub_a + sub_b
    order = list(range(10))
    random.Random(7).shuffle(order)
    shuffled = [prompts[i] for i in order]
    packed = _pack(shuffled, world_size=2, max_items_per_rank=5)
    rank_of = {order[position]: rank for position, rank in enumerate(packed.ranks)}
    assert _counts(packed.ranks, 2) == [5, 5]
    assert len({rank_of[i] for i in range(5)}) == 1  # sub-family A together
    assert len({rank_of[i] for i in range(5, 10)}) == 1  # sub-family B together
    assert rank_of[0] != rank_of[5]


def test_family_larger_than_cap_spans_the_fewest_ranks_allowed():
    prompts = _family(1, 100)
    packed = _pack(prompts, max_items_per_rank=SLOTS)
    counts = _counts(packed.ranks)
    assert max(counts) <= SLOTS
    assert sum(counts) == 100


def test_caps_change_nothing_when_they_do_not_bind():
    prompts = _family(1, 9) + _family(2, 4) + _family(3, 6)
    free = _pack(prompts)
    capped = _pack(prompts, max_items_per_rank=len(prompts))
    assert free.ranks == capped.ranks
    assert free.predicted == capped.predicted


def test_equal_scores_go_to_the_emptier_rank():
    # Sixteen unrelated prompts of one length: every placement ties on tokens,
    # so the item tie-break spreads them two per rank.
    prompts = [[1000 * i + t for t in range(64)] for i in range(16)]
    packed = _pack(prompts)
    assert _counts(packed.ranks) == [2] * WORLD


def test_caps_are_validated():
    prompts = _family(1, 10)
    with pytest.raises(ValueError, match="cannot hold"):
        _pack(prompts, max_items_per_rank=1)
    with pytest.raises(ValueError, match="values for world_size"):
        _pack(prompts, max_items_per_rank=(5, 5))
    with pytest.raises(ValueError, match=">= 0"):
        _pack(prompts, max_items_per_rank=(-1,) + (5,) * (WORLD - 1))
    # An empty wave fits any caps, including all-zero ones.
    assert _pack([], max_items_per_rank=0).ranks == ()


def test_pinned_load_and_caps_compose():
    prompts = _family(1, 16)
    packed = _pack(prompts, max_items_per_rank=(4,) * WORLD,
                   fixed=((0, 1e9),))
    counts = _counts(packed.ranks)
    assert counts[0] == 0  # the pinned rank is never the cheapest
    assert max(counts) <= 4


def test_profile_packing_respects_caps():
    profile = _synthetic_profile()
    prompts = [list(range(i * 10_000, i * 10_000 + 6000)) for i in range(4)]
    prompts += _family(9, 60, prefix_blocks=2, tail=40)
    packed = _pack(prompts, profile=profile, max_items_per_rank=SLOTS)
    assert max(_counts(packed.ranks)) <= SLOTS
    assert min(_counts(packed.ranks)) >= 1


# --------------------------------------------------------------------------- #
#  Selection under free_rank_placement                                        #
# --------------------------------------------------------------------------- #

PAGE = 64


def _cand(uuid, *, rank=0, gidx=0, length=512, evicted=False, pinned=None,
          segments=()):
    return PrefillCandidate(
        uuid=uuid,
        assigned_rank=rank,
        node_id=0,
        is_evicted=evicted,
        global_idx=gidx,
        total_decoded_before_eviction=0,
        prompt_length=length,
        kv_token_budget=1 << 20,
        page_size=PAGE,
        shared_prefix_segments=tuple(segments),
        rank_pinned=evicted if pinned is None else pinned,
    )


def _request(candidates, *, free=True, slots=(SLOTS,) * WORLD, budget=None,
             host_pages=1 << 30, **kwargs):
    return PrefillSelectionRequest(
        candidates=tuple(candidates),
        per_node_host_free=(host_pages,),
        chunk_size=PAGE,
        num_nodes=1,
        gpus_per_node=WORLD,
        per_rank_sequence_free=slots,
        group_compute_token_budget=budget,
        prefill_attn_group_size=1,
        decode_attn_group_size=WORLD,
        free_rank_placement=free,
        **kwargs,
    )


def test_free_candidates_fill_the_wave_slots_not_their_stamped_rank():
    # Admission stamped every prompt onto rank 0. Rank-scoped selection takes
    # rank 0's 47; free placement takes the whole wave's 8 x 47.
    candidates = [_cand(f"q{i}", gidx=i) for i in range(500)]
    pinned_view = PrefillScheduler.select_prefill_wave(
        _request(candidates, free=False))
    assert len(pinned_view.admitted_uuids) == SLOTS
    free_view = PrefillScheduler.select_prefill_wave(_request(candidates))
    assert len(free_view.admitted_uuids) == SLOTS * WORLD
    assert free_view.cap_record.cap == PREFILL_CAP_SEQUENCE_SLOTS


def test_free_candidates_share_the_aggregate_token_budget():
    # Budget 4096 per rank: a rank-scoped wave of rank-0 prompts takes 4 x
    # 1024. The free wave spends the eight ranks' budget together.
    candidates = [_cand(f"q{i}", gidx=i, length=1024) for i in range(64)]
    rank_scoped = PrefillScheduler.select_prefill_batch(
        _request(candidates, free=False, budget=4096))
    assert len(rank_scoped) == 4
    free = PrefillScheduler.select_prefill_wave(_request(candidates, budget=4096))
    assert len(free.admitted_uuids) == 32
    assert free.cap_record.cap == PREFILL_CAP_TOKEN_BUDGET
    assert free.cap_record.first_blocked_available == 0


def test_pinned_members_keep_their_rank_slots_and_reserve_wave_slots():
    slots = (2, 1, 0, 0, 0, 0, 0, 0)
    candidates = [
        _cand("e0", rank=0, gidx=0, evicted=True),
        _cand("e1", rank=0, gidx=1, evicted=True),
        _cand("e2", rank=0, gidx=2, evicted=True),  # rank 0 is full
        _cand("e3", rank=2, gidx=3, evicted=True),  # rank 2 has no slot
    ] + [_cand(f"q{i}", rank=5, gidx=10 + i) for i in range(5)]
    admitted = PrefillScheduler.select_prefill_batch(_request(candidates, slots=slots))
    # e0, e1 take rank 0; one wave slot remains (rank 1) for one free member.
    assert admitted == ["e0", "e1", "q0"]
    caps = free_placement_rank_caps(slots, [0, 0])
    assert caps == (0, 1, 0, 0, 0, 0, 0, 0)
    assert sum(caps) == 1


def test_a_free_queueing_row_still_pinned_by_its_state_keeps_its_rank():
    slots = (1,) + (0,) * (WORLD - 1)
    candidates = [
        _cand("a", rank=3, gidx=0, pinned=True),  # rank 3 has no slot
        _cand("b", rank=3, gidx=1),  # free: may use rank 0's slot
    ]
    assert PrefillScheduler.select_prefill_batch(
        _request(candidates, slots=slots)) == ["b"]


def test_free_rows_pay_their_standalone_host_reservation():
    # Two rows sharing a 4-page prefix. Rank-scoped on one rank, the second
    # row pays only its tail; a free row may be placed apart from its family,
    # so it pays in full and two such rows do not fit three rows' pages.
    shared = ((11, 4),)
    rows = [_cand(f"s{i}", gidx=i, length=8 * PAGE, segments=shared)
            for i in range(2)]
    single = PrefillScheduler.required_host_pages(rows[0], _request(rows))
    pinned = PrefillScheduler.select_prefill_batch(
        _request(rows, free=False, host_pages=2 * single - 2))
    assert pinned == ["s0", "s1"]
    free = PrefillScheduler.select_prefill_batch(
        _request(rows, host_pages=2 * single - 2))
    assert free == ["s0"]


def test_free_rank_placement_rejects_layouts_it_cannot_place():
    candidates = [_cand("q")]
    with pytest.raises(ValueError, match="single node"):
        PrefillScheduler.select_prefill_batch(PrefillSelectionRequest(
            candidates=tuple(candidates), per_node_host_free=(100, 100),
            chunk_size=PAGE, num_nodes=2, gpus_per_node=8,
            free_rank_placement=True))
    with pytest.raises(ValueError, match="group size 1"):
        PrefillScheduler.select_prefill_batch(
            _request(candidates, slots=None).__class__(
                **{**_request(candidates, slots=None).__dict__,
                   "prefill_attn_group_size": 2}))
    with pytest.raises(ValueError, match="rank-scoped"):
        PrefillScheduler.select_prefill_batch(
            _request(candidates, slots=None, per_node_sequence_free=(5,)))


def test_free_placement_caps_reject_over_pinned_ranks():
    with pytest.raises(ValueError, match="exceed"):
        free_placement_rank_caps((1, 1), [0, 0])
    with pytest.raises(ValueError, match="outside"):
        free_placement_rank_caps((1, 1), [2])
    assert free_placement_rank_caps(None, [0]) is None


# --------------------------------------------------------------------------- #
#  Multi-wave mixed long + short simulation, 8 ranks x 47 slots               #
# --------------------------------------------------------------------------- #

_TOKEN_BUDGET = 8 * CHUNK  # per prefill rank per wave


def _mixed_workload(seed: int):
    """Long documents plus short prompts in shared-system-prompt families."""
    rng = random.Random(seed)
    prompts = []
    # Four long documents (~36K..48K tokens each): admission-time packing gives
    # each its own rank, while the remaining four ranks carry the short prompt
    # families. Wave 1 drains the long-document ranks, leaving them at 0 while
    # the short-prompt ranks stay saturated at all 47 slots.
    for doc in range(4):
        length = rng.randrange(36_000, 48_000)
        prompts.append([10_000_000 + doc * 100_000 + t for t in range(length)])
    for family in range(8):
        system = [20_000_000 + family * 10_000 + t for t in range(rng.choice((128, 256)))]
        for member in range(rng.randrange(55, 85)):
            tail = rng.randrange(32, 200)
            prompts.append(system + [30_000_000 + family * 1_000_000 + member * 2000 + t
                                     for t in range(tail)])
    order = list(range(len(prompts)))
    rng.shuffle(order)
    return [prompts[i] for i in order]


def _simulate(prompts, *, free: bool, profile):
    """Run waves until the queue drains; return per-wave per-rank counts.

    Admission stamps every prompt with a rank once (the whole admission
    packed by the same packer, as ``_assign_ranks_for_prefix_sharing`` does
    at admission). Each wave frees every slot again: a DP8 prefill rank
    hands its finished sequences to the decode group.
    """
    stamped = pack_wave_ranks(
        prompts, world_size=WORLD, block_tokens=BLOCK, chunk_tokens=CHUNK,
        profile=profile,
    ).ranks
    queue = list(range(len(prompts)))
    waves = []
    while queue:
        candidates = [
            PrefillCandidate(
                uuid=str(i), assigned_rank=stamped[i], node_id=0,
                is_evicted=False, global_idx=i,
                total_decoded_before_eviction=0,
                prompt_length=len(prompts[i]), kv_token_budget=1 << 20,
                page_size=PAGE,
            )
            for i in queue
        ]
        admitted = [int(uuid) for uuid in PrefillScheduler.select_prefill_batch(
            _request(candidates, free=free, budget=_TOKEN_BUDGET))]
        assert admitted, "a wave must make progress"
        if free:
            caps = free_placement_rank_caps((SLOTS,) * WORLD, [])
            ranks = pack_wave_ranks(
                [prompts[i] for i in admitted], world_size=WORLD,
                block_tokens=BLOCK, chunk_tokens=CHUNK, profile=profile,
                max_items_per_rank=caps,
            ).ranks
        else:
            ranks = [stamped[i] for i in admitted]
        counts = _counts(ranks)
        tokens = [0] * WORLD
        for i, rank in zip(admitted, ranks, strict=True):
            tokens[rank] += len(prompts[i])
        waves.append((counts, tokens))
        done = set(admitted)
        queue = [i for i in queue if i not in done]
    return waves


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("use_profile", [False, True])
def test_free_placement_removes_zero_vs_full_starvation(seed, use_profile):
    profile = _synthetic_profile() if use_profile else None
    prompts = _mixed_workload(seed)

    baseline = _simulate(prompts, free=False, profile=profile)
    balanced = _simulate(prompts, free=True, profile=profile)

    # The admission-time ranks reproduce the reported imbalance: some wave
    # leaves a rank with nothing to prefill while another fills all 47 slots.
    assert any(min(counts) == 0 and max(counts) == SLOTS
               for counts, _ in baseline), [c for c, _ in baseline]

    for counts, _tokens in balanced:
        assert max(counts) <= SLOTS
        if sum(counts) >= WORLD:
            # No rank idles while the wave has a prompt for it.
            assert min(counts) >= 1, counts
        assert not (min(counts) == 0 and max(counts) == SLOTS)
    # Free placement never needs more waves than the rank-scoped walk.
    assert len(balanced) <= len(baseline)
    # The wave's busiest rank is bounded by an even share plus one prompt.
    longest = max(len(prompt) for prompt in prompts)
    for _counts, tokens in balanced:
        assert max(tokens) <= sum(tokens) / WORLD + longest, tokens


def test_fitted_profiles_keep_exact_capabilities():
    fitted = [profile for profile in PROFILES if profile.fitted]
    assert all(profile.compute_capability[1] is not None for profile in fitted)
    assert all(not profile.matches_capability((10, 0)) for profile in fitted)


def test_bool_max_items_per_rank_is_rejected():
    with pytest.raises(TypeError, match="not bool"):
        _pack(_family(1, 2), max_items_per_rank=True)


# --------------------------------------------------------------------------- #
#  Worker integration seams (_free_queueing_rank_placement,                   #
#  _place_free_prefill_wave, single-owner slot release, owes_prefill filters) #
# --------------------------------------------------------------------------- #


def _load_worker_fns(*names):
    from typing import List

    from batchgen.sequence import SequenceStatus

    path = REPO_ROOT / "batchgen" / "worker" / "engine" / "batchgen_worker.py"
    tree = ast.parse(path.read_text())
    cls = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "BatchGenWorker"
    )
    wanted = set(names)
    selected = [
        node for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    assert len(selected) == len(wanted), wanted - {n.name for n in selected}
    scope = {
        "__name__": __name__,
        "List": List,
        "SequenceStatus": SequenceStatus,
    }
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), scope)
    return {name: scope[name] for name in names}


def test_free_queueing_rank_placement_gate():
    from types import SimpleNamespace

    gate = _load_worker_fns("_free_queueing_rank_placement")[
        "_free_queueing_rank_placement"
    ]

    def worker(**overrides):
        base = dict(
            world_size=8,
            rank_ctx=SimpleNamespace(num_nodes=1, prefill_group_size=1, decode_group_size=8),
            _prefill_engine=SimpleNamespace(
                _prefill_prefix_pool_enabled=lambda: True,
                _prefix_rank_packing_mode=lambda seqs: True,
            ),
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    assert gate(worker()) is True
    assert gate(worker(world_size=1)) is False
    assert gate(worker(rank_ctx=None)) is False
    assert gate(worker(rank_ctx=SimpleNamespace(num_nodes=2, prefill_group_size=1, decode_group_size=8))) is False
    assert gate(worker(rank_ctx=SimpleNamespace(num_nodes=1, prefill_group_size=2, decode_group_size=8))) is False
    assert gate(worker(rank_ctx=SimpleNamespace(num_nodes=1, prefill_group_size=1, decode_group_size=4))) is False
    assert gate(worker(_prefill_engine=SimpleNamespace(
        _prefill_prefix_pool_enabled=lambda: False,
        _prefix_rank_packing_mode=lambda seqs: True,
    ))) is False
    assert gate(worker(_prefill_engine=SimpleNamespace(
        _prefill_prefix_pool_enabled=lambda: True,
        _prefix_rank_packing_mode=lambda seqs: False,
    ))) is False


def test_place_free_prefill_wave_subtracts_pinned_and_keeps_tp_group_slots():
    from types import SimpleNamespace

    import torch

    from batchgen.sequence import SequenceStatus
    from batchgen.worker.rank_context import RankContext
    from tests.worker.worker_fakes import attach_identity

    fns = _load_worker_fns("_place_free_prefill_wave")
    seqs = {
        "ev": SimpleNamespace(
            uuid="ev", status=SequenceStatus.EVICTED, assigned_rank=0,
            prompt_length=4, evicted_token_ids=torch.tensor([1, 2, 3, 4]),
            multimodal_inputs=None,
        ),
        "q0": SimpleNamespace(
            uuid="q0", status=SequenceStatus.QUEUEING, assigned_rank=0,
            prompt_length=4, evicted_token_ids=None,
            multimodal_inputs=None,
        ),
        "q1": SimpleNamespace(
            uuid="q1", status=SequenceStatus.QUEUEING, assigned_rank=0,
            prompt_length=4, evicted_token_ids=None,
            multimodal_inputs=None,
        ),
    }
    prompts = {
        "ev": torch.tensor([1, 2, 3, 4]),
        "q0": torch.tensor([10, 11, 12, 13]),
        "q1": torch.tensor([20, 21, 22, 23]),
    }
    batch = SimpleNamespace(
        get_sequence=seqs.get,
        assign_rank=lambda u, r: setattr(seqs[u], "assigned_rank", r),
    )
    worker = SimpleNamespace(
        global_batch=batch,
        torch_device=torch.device("cpu"),
        query_book={0: object(), 1: object(), 2: object()},
        _prefill_state=SimpleNamespace(
            admission_selection=SimpleNamespace(per_rank_sequence_free=(1, 2))
        ),
    )
    attach_identity(
        worker, rank=0, world_size=2, local_world_size=2,
        decode_group_size=2, bound={"ev": 0, "q0": 1, "q1": 2},
    )
    worker.rank_ctx = RankContext(0, 2, 0, 2, decode_group_size=2, prefill_group_size=1)
    fake_dist = SimpleNamespace(
        all_gather=lambda out, val: [item.copy_(val) for item in out]
    )
    worker._assign_admitted_sequences_to_ranks = (
        lambda uuids, *, current_wave=False, max_items_per_rank=None: (
            IntakePolicy.assign_ranks_for_prefix_sharing(
                None,
                uuids,
                current_wave=current_wave,
                query_book=worker.query_book,
                packing_mode_enabled=lambda s: True,
                get_cost_profile=lambda s: None,
                page_tokens=2,
                chunk_tokens=64,
                rank_ctx=worker.rank_ctx,
                device=worker.torch_device,
                pool=worker.global_batch,
                seq_table=worker.seq_table,
                trajectory_tokens=lambda seq, length=None: prompts[seq.uuid][:length],
                dist_module=fake_dist,
                max_items_per_rank=max_items_per_rank,
            )
        )
    )
    fns["_place_free_prefill_wave"](worker, ["ev", "q0", "q1"])
    # Rank 0 had 1 slot, consumed by pinned "ev" -> caps=(0, 2), so both
    # free prompts move to rank 1 while "ev" stays on rank 0.
    assert seqs["ev"].assigned_rank == 0
    assert (seqs["q0"].assigned_rank, seqs["q1"].assigned_rank) == (1, 1)
    # Single decode group (decode_group_size=2): rank 0 keeps all QueryBook slots.
    assert set(worker.query_book) == {0, 1, 2}


def test_l2_and_legacy_prefix_assigners_ignore_completed_sequences(monkeypatch):
    from types import SimpleNamespace

    import torch

    from batchgen.sequence import SequenceStatus
    from batchgen.worker.rank_context import RankContext

    monkeypatch.setenv("BATCHGEN_L2_BALANCE", "1")
    seqs = {
        "done": SimpleNamespace(
            uuid="done", status=SequenceStatus.COMPLETED, assigned_rank=0,
            prompt_length=10000, multimodal_inputs=None,
        ),
        "new": SimpleNamespace(
            uuid="new", status=SequenceStatus.QUEUEING, assigned_rank=None,
            prompt_length=100, multimodal_inputs=None,
        ),
    }
    batch_cls = type(
        "Batch",
        (SimpleNamespace,),
        {"__iter__": lambda self: iter(seqs.values())},
    )
    batch = batch_cls(
        get_sequence=seqs.get,
        assign_rank=lambda u, r: setattr(seqs[u], "assigned_rank", r),
    )
    rank_ctx = RankContext(0, 2, 0, 2, decode_group_size=1, prefill_group_size=1)
    assign_admitted_sequences_to_ranks(["new"], batch, rank_ctx=rank_ctx)
    # COMPLETED sequence on rank 0 must not push "new" away from rank 0.
    assert seqs["new"].assigned_rank == 0

    # Same check for the global_idx branch of assign_ranks_for_prefix_sharing.
    seqs["new"].assigned_rank = None
    IntakePolicy.assign_ranks_for_prefix_sharing(
        None,
        ["new"],
        current_wave=False,
        query_book={},
        packing_mode_enabled=lambda s: False,
        get_cost_profile=lambda s: None,
        page_tokens=2,
        chunk_tokens=64,
        rank_ctx=rank_ctx,
        device=torch.device("cpu"),
        pool=batch,
        seq_table=SimpleNamespace(),
        trajectory_tokens=lambda seq, length=None: torch.tensor([1, 2, 3, 4]),
    )
    assert seqs["new"].assigned_rank == 0
