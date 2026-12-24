"""CPU-only intake tests without importing the native HTTP server dependencies."""

from pathlib import Path
from runpy import run_path

intake = run_path(
    str(Path(__file__).resolve().parents[1] / "batchgen/server/intake_pool.py")
)
IntakePool = intake["IntakePool"]
IntakeEntry = intake["IntakeEntry"]
Priority = intake["Priority"]


def entry(name, prefix, batch="a", priority=Priority.NORMAL):
    return IntakeEntry(
        name, batch, {"input_ids": [1, prefix, ord(name)]}, priority
    )


def test_grouped_at_receipt_across_batches_before_partial_drain():
    pool = IntakePool(prefix_block_size=2)
    a, b, c = entry("a", 2), entry("b", 3), entry("c", 2, "b")
    assert pool.submit_batch("a", [a, b])
    assert pool.submit_batch("b", [c])
    assert a.prefix_block_hash == c.prefix_block_hash != b.prefix_block_hash
    assert pool.export_snapshot().normal_queue_request_ids == ("a", "c", "b")
    high = entry("h", 3, "h", Priority.HIGH)
    assert pool.submit_batch("h", [high], Priority.HIGH)
    assert pool.drain(3) == [high, a, c]
    assert pool.batch_remaining("a") == 1
    assert pool.batch_remaining("b") == 0
    assert pool.drain(3) == [b]


def test_requeue_and_batch_cleanup_preserve_index():
    pool = IntakePool(max_capacity=3, prefix_block_size=2)
    a, b, c = entry("a", 1), entry("b", 2), entry("c", 1, "b")
    assert pool.submit_batch("a", [a, b])
    assert pool.submit_batch("b", [c])
    assert not pool.submit_batch("d", [entry("d", 1, "d")])
    drained = pool.drain(2)
    for item in reversed(drained):
        assert pool.requeue(item)
    assert pool.export_snapshot().normal_queue_request_ids == ("a", "c", "b")
    assert pool.remove_batch_entries("a") == 2
    pool.remove_batch_info("a")
    assert not pool.requeue(a)
    assert pool.drain(3) == [c]
    assert pool.is_empty()


def test_legacy_fifo_unchanged():
    pool = IntakePool()
    entries = [entry("a", 1), entry("b", 2), entry("c", 1)]
    assert pool.submit_batch("a", entries)
    assert pool.drain(3) == entries
    assert all(e.prefix_block_hash is None for e in entries)


def test_short_prompts_below_prefix_block_size_stay_ungrouped():
    pool = IntakePool(prefix_block_size=8)
    short = IntakeEntry("s", "b", {"input_ids": [1, 2, 3]}, Priority.NORMAL)
    long_a = IntakeEntry("a", "b", {"input_ids": [1] * 8 + [9]}, Priority.NORMAL)
    long_b = IntakeEntry("b", "b", {"input_ids": [1] * 8 + [10]}, Priority.NORMAL)
    assert pool.submit_batch("b", [short, long_a, long_b])
    assert short.prefix_block_hash is None
    assert long_a.prefix_block_hash == long_b.prefix_block_hash is not None
    assert pool.drain(3) == [short, long_a, long_b]
