"""Exercise Level 1 routing without loading worker or GPU libraries."""

from pathlib import Path
from runpy import run_path

import pytest

SERVER = Path(__file__).resolve().parents[1] / "batchgen/server"
IslandRouter = run_path(str(SERVER / "island_router.py"))["IslandRouter"]
intake = run_path(str(SERVER / "intake_pool.py"))
Priority = intake["Priority"]


def drain(*requests):
    pool = intake["IntakePool"](prefix_block_size=1)
    entries = [
        intake["IntakeEntry"](
            str(i), "b", {"input_ids": [key] * size}, priority
        )
        for i, (key, size, priority) in enumerate(requests)
    ]
    assert pool.submit_batch("b", entries)
    return pool.drain(len(entries))


def test_affinity_cap_inclusive_then_spill_to_idle():
    router = IslandRouter(imbalance_ratio=1.5, min_wave_tokens=4)
    a, b = drain((1, 4, Priority.NORMAL), (1, 4, Priority.NORMAL))
    router.record(a, 1)
    assert router.route([a, b], [2, 2], [0, 4]) == [(1, a), (0, b)]
    assert router.route([b], [2, 2], [2, 7]) == [(1, b)]
    assert router.route([b], [2, 2], [2, 8]) == [(0, b)]
    assert router.route([b], [2, 0], [2, 0]) == [(0, b)]


def test_lpt_by_group_cost_with_priority_and_local_commitments():
    router = IslandRouter()
    entries = drain(
        (1, 5, Priority.NORMAL),
        (2, 3, Priority.NORMAL),
        (2, 3, Priority.NORMAL),
        (3, 2, Priority.HIGH),
    )
    high, small, first, second = entries
    slots, tokens = [2, 2], [0, 1]
    assert router.route(entries, slots, tokens) == [
        (0, high),
        (1, first),
        (1, second),
        (0, small),
    ]
    assert slots == [2, 2] and tokens == [0, 1]
    with pytest.raises(ValueError, match="slots"):
        router.route(entries, [1, 2], tokens)


def test_lru_refresh_and_eviction():
    router = IslandRouter(max_hints=2)
    a, b, c = drain(*[(key, 3, Priority.NORMAL) for key in range(3)])
    for item in (a, b, a, c):
        router.record(item, 1)
    assert router.route([a], [1, 1], [0, 1]) == [(1, a)]
    assert router.route([b], [1, 1], [0, 1]) == [(0, b)]


def test_ungrouped_entries_balance_strictly_50_50_without_stickiness():
    router = IslandRouter(imbalance_ratio=1.25, min_wave_tokens=4096)
    entries = [
        intake["IntakeEntry"](str(i), "b", {"input_ids": [i] * 100}, Priority.NORMAL)
        for i in range(16)
    ]
    assert all(e.prefix_block_hash is None for e in entries)
    plan = router.route(entries, [16, 16], [0, 0])
    counts = [sum(1 for isl, _ in plan if isl == k) for k in (0, 1)]
    assert counts == [8, 8]
