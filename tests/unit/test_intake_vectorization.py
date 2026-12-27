"""Runtime Feature (S11-H4): Pre-Wave-1 CPU intake speedup & bit-identity tests.

Verifies:
1. ``PrefixReuseState.prefix_page_digests`` produces 100% bit-identical digests
   to the legacy ``list(tokens) + block.tobytes()`` implementation across
   ``torch.Tensor``, ``np.ndarray``, Python lists, boundary lengths, and signed
   int64 extremes, with >10x measured CPU speedup on 64K-token tensors.
2. ``prompt_lexicographic_sort_key`` and ``BatchGenWorker._stamp_prefix_prefill_order``
   produce 100% bit-identical deterministic ordering to ``.tolist()`` sorting
   across positive uint32, negative/extreme int64, mixed positive+negative
   batches, prefix-length ties, and ``global_idx`` tie-breakers, with >10x
   measured CPU speedup on 64K-token prompts.
3. Compressed radix ``_build_tree``, ``pack_wave_ranks``, and
   ``plan_wave_prefix_sharing`` match the reference tuple trie bit-for-bit
   across randomized trees and mixed input types (``torch.Tensor``,
   ``np.ndarray``, ``list[int]``), with >10x speedup on 64K prompts.
4. ``lookup_prefix_cache_for_prefill`` and
   ``estimate_prefix_cached_pages_for_prefill`` pass contiguous CPU int32/int64
   tensors straight through to the coordinator without Python-int boxing.
"""

from __future__ import annotations

import hashlib
import random
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from batchgen.prefix_reuse.prefill import (
    estimate_prefix_cached_pages_for_prefill,
    lookup_prefix_cache_for_prefill,
)
from batchgen.prefix_reuse.rank_packing import pack_wave_ranks
from batchgen.prefix_reuse.wave_plan import (
    MaterializedPrefix,
    _build_tree,
    _build_tree_tuple_fallback,
    group_materialized_prefixes,
    plan_wave_prefix_sharing,
    pool_chain_coverage,
    validate_wave_prefix_plan,
)
from batchgen.worker.prefix_reuse_state import (
    PrefixReuseState,
    all_prompts_fit_u32,
    prompt_lexicographic_sort_key,
)

def _legacy_prefix_page_digests(tokens, prompt_length: int, page_size: int) -> tuple[int, ...]:
    shareable = (int(prompt_length) - 1) // int(page_size)
    if shareable <= 0:
        return ()
    token_array = np.ascontiguousarray(np.asarray(list(tokens), dtype=np.int64))
    digests = []
    running = b"\x00" * 16
    for page in range(shareable):
        block = token_array[page * int(page_size) : (page + 1) * int(page_size)]
        running = hashlib.blake2b(running + block.tobytes(), digest_size=16).digest()
        digests.append(int.from_bytes(running[:8], "big", signed=False))
    return tuple(digests)


def _make_stamping_worker(seqs, *, cached=None):
    prefix_state = PrefixReuseState(rank=0, world_size=1)
    worker_state = SimpleNamespace(
        rank=0,
        global_batch=SimpleNamespace(get_sequence=seqs.get),
        _admitted_prompt_tokens_cache=cached,
    )
    traj_store = SimpleNamespace(
        tokens=lambda seq, length=None, **_: worker_state._trajectory_tokens(seq, length=length)
    )
    worker_state._trajectory_tokens = lambda seq, length=None, **_: seq.tokens[:length]
    worker_state._stamp_prefix_prefill_order = lambda uuids: prefix_state.stamp_prefix_prefill_order(
        uuids,
        global_batch=worker_state.global_batch,
        traj_store=traj_store,
        packing_mode_enabled=lambda _seqs: True,
        cached_prompts=worker_state._admitted_prompt_tokens_cache,
    )
    return worker_state


# ---------------------------------------------------------------------------
# 1. prefix_page_digests bit-identity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("page_size", [4, 64])
@pytest.mark.parametrize("length", [0, 1, 3, 4, 5, 63, 64, 65, 192, 257])
def test_prefix_page_digests_bit_identical_across_types(page_size: int, length: int):
    rng = np.random.default_rng(1000 + page_size * 31 + length)
    values = rng.integers(0, 163840, size=length, dtype=np.int32)
    expected = _legacy_prefix_page_digests(values.tolist(), length, page_size)

    variants = [
        values.tolist(),
        tuple(values.tolist()),
        values,
        values.astype(np.int64),
        torch.from_numpy(values.copy()),
        torch.from_numpy(values.astype(np.int64)),
        (int(x) for x in values.tolist()),
    ]
    for idx, variant in enumerate(variants):
        store = PrefixReuseState()
        got = store.prefix_page_digests(
            global_id=idx,
            prompt_length=length,
            page_size=page_size,
            tokens_for=lambda v=variant: v,
        )
        assert got == expected


def test_prefix_page_digests_bit_identical_signed_int64_extremes():
    i64_min = -(1 << 63)
    i64_max = (1 << 63) - 1
    raw = [i64_min, -1, 0, 1, (1 << 31) - 1, 1 << 31, (1 << 32) - 1, 1 << 32, i64_max]
    expected = _legacy_prefix_page_digests(raw, len(raw), page_size=4)
    for variant in (
        raw,
        np.asarray(raw, dtype=np.int64),
        torch.tensor(raw, dtype=torch.int64),
    ):
        store = PrefixReuseState()
        got = store.prefix_page_digests(
            global_id=0,
            prompt_length=len(raw),
            page_size=4,
            tokens_for=lambda v=variant: v,
        )
        assert got == expected


# ---------------------------------------------------------------------------
# 2. _stamp_prefix_prefill_order & prompt_lexicographic_sort_key bit-identity
# ---------------------------------------------------------------------------


def test_sort_key_bit_identical_for_positive_edge_and_negative_int64():
    i64_min = -(1 << 63)
    i64_max = (1 << 63) - 1
    candidates = [
        [],
        [i64_min],
        [i64_min, i64_min],
        [i64_min, 0],
        [-100, 5],
        [-1],
        [-1, -1],
        [-1, 0],
        [0],
        [0, 0],
        [0, 1],
        [1],
        [1, 0],
        [1, 1, 7],
        [1, 1, 8],
        [(1 << 31) - 1],
        [1 << 31],
        [(1 << 32) - 1],
        [1 << 32],
        [i64_max],
        [i64_max, i64_min],
    ]
    rng = random.Random(2026)
    shuffled = list(enumerate(candidates))
    rng.shuffle(shuffled)

    expected = [idx for idx, _ in sorted(shuffled, key=lambda item: (item[1], item[0]))]
    got_i64 = [
        idx
        for idx, _ in sorted(
            shuffled,
            key=lambda item: (
                prompt_lexicographic_sort_key(
                    torch.tensor(item[1], dtype=torch.int64), use_u32=False
                ),
                item[0],
            ),
        )
    ]
    assert got_i64 == expected

    # All-u32 subset must also match identically with use_u32=True.
    u32_candidates = [c for c in candidates if all(0 <= x < (1 << 32) for x in c)]
    u32_shuffled = list(enumerate(u32_candidates))
    rng.shuffle(u32_shuffled)
    assert all_prompts_fit_u32(
        [torch.tensor(c, dtype=torch.int64) for _, c in u32_shuffled]
    )
    expected_u32 = [
        idx for idx, _ in sorted(u32_shuffled, key=lambda item: (item[1], item[0]))
    ]
    got_u32 = [
        idx
        for idx, _ in sorted(
            u32_shuffled,
            key=lambda item: (
                prompt_lexicographic_sort_key(
                    torch.tensor(item[1], dtype=torch.int64), use_u32=True
                ),
                item[0],
            ),
        )
    ]
    assert got_u32 == expected_u32


def test_stamp_prefix_prefill_order_mixed_signed_int64_matches_tolist():
    i64_min = -(1 << 63)
    i64_max = (1 << 63) - 1
    prompts = {
        "pos_big": (10, torch.tensor([1, 2, 3], dtype=torch.int64)),
        "neg": (11, torch.tensor([-1, 2, 3], dtype=torch.int64)),
        "min64": (12, torch.tensor([i64_min, 0], dtype=torch.int64)),
        "max64": (13, torch.tensor([i64_max], dtype=torch.int64)),
        "u32_hi": (14, torch.tensor([(1 << 32) - 1, 0], dtype=torch.int64)),
        "u32_over": (15, torch.tensor([1 << 32, 0], dtype=torch.int64)),
        "prefix_short": (16, torch.tensor([1, 2], dtype=torch.int64)),
        "tie_a": (17, torch.tensor([1, 2, 3], dtype=torch.int64)),
        "tie_b": (9, torch.tensor([1, 2, 3], dtype=torch.int64)),
    }
    seqs = {
        uuid: SimpleNamespace(uuid=uuid, global_idx=gidx, prompt_length=len(tok), tokens=tok)
        for uuid, (gidx, tok) in prompts.items()
    }
    worker = _make_stamping_worker(seqs)
    worker._stamp_prefix_prefill_order(list(seqs))

    expected_uuids = [
        seq.uuid
        for seq in sorted(
            seqs.values(),
            key=lambda s: (s.tokens.tolist(), s.global_idx),
        )
    ]
    got_uuids = [
        seq.uuid for seq in sorted(seqs.values(), key=lambda s: s.prefill_order)
    ]
    assert got_uuids == expected_uuids
    assert [seqs[u].prefill_order for u in got_uuids] == list(
        range(9, 9 + len(seqs))
    )


def test_stamp_prefix_prefill_order_uses_admitted_cache_without_book_reads():
    prompts = {
        "a": (5, torch.tensor([10, 20, 30], dtype=torch.int32)),
        "b": (6, torch.tensor([10, 15], dtype=torch.int32)),
        "c": (7, torch.tensor([10, 20, 25], dtype=torch.int32)),
    }
    seqs = {
        uuid: SimpleNamespace(uuid=uuid, global_idx=gidx, prompt_length=len(tok), tokens=tok)
        for uuid, (gidx, tok) in prompts.items()
    }
    cache = {uuid: tok for uuid, (_, tok) in prompts.items()}
    worker = _make_stamping_worker(seqs, cached=cache)
    book_reads = []
    worker._trajectory_tokens = lambda seq, length=None, **_: (
        book_reads.append(seq.uuid) or seq.tokens[:length]
    )
    worker._stamp_prefix_prefill_order(list(seqs))
    assert book_reads == []
    assert [
        seq.uuid for seq in sorted(seqs.values(), key=lambda s: s.prefill_order)
    ] == ["b", "c", "a"]


# ---------------------------------------------------------------------------
# 3. _build_tree & pack_wave_ranks bit-identity
# ---------------------------------------------------------------------------


def test_build_tree_bit_identical_to_reference_across_random_trees():
    for seed in range(100):
        rng = random.Random(seed)
        block_tokens = rng.choice([1, 2, 3, 4])
        num_prompts = rng.randint(0, 20)
        vocab = rng.choice([2, 4, 8])
        bases = [
            [rng.randint(-4, vocab) for _ in range(rng.randint(1, 16))]
            for _ in range(4)
        ]
        list_prompts = []
        mixed_prompts = []
        for idx in range(num_prompts):
            base = rng.choice(bases)
            cut = rng.randint(0, len(base))
            tail = [rng.randint(-4, vocab) for _ in range(rng.randint(0, 10))]
            p = base[:cut] + tail or [0]
            list_prompts.append(p)
            if idx % 3 == 0:
                mixed_prompts.append(torch.tensor(p, dtype=torch.int32))
            elif idx % 3 == 1:
                mixed_prompts.append(np.asarray(p, dtype=np.int64))
            else:
                mixed_prompts.append(p)
        skip = frozenset(i for i in range(num_prompts) if rng.random() < 0.2)

        ref = _build_tree_tuple_fallback(list_prompts, block_tokens, skip)
        assert _build_tree(list_prompts, block_tokens, skip) == ref
        assert _build_tree(mixed_prompts, block_tokens, skip) == ref


def test_pack_wave_ranks_and_plan_identical_on_tensors_and_lists():
    rng = np.random.default_rng(77)
    block = 16
    prefixes = [rng.integers(0, 50000, size=128, dtype=np.int32) for _ in range(4)]
    tensors = [
        torch.from_numpy(
            np.concatenate(
                [prefixes[i % 4], rng.integers(0, 50000, size=40 + (i % 5) * 7, dtype=np.int32)]
            )
        )
        for i in range(16)
    ]
    lists = [t.tolist() for t in tensors]

    pack_list = pack_wave_ranks(
        lists, world_size=4, block_tokens=block, chunk_tokens=512, profile=None
    )
    pack_tensor = pack_wave_ranks(
        tensors, world_size=4, block_tokens=block, chunk_tokens=512, profile=None
    )
    assert pack_tensor == pack_list

    hits = [MaterializedPrefix(index=0, tokens=64), MaterializedPrefix(index=4, tokens=64)]
    assert group_materialized_prefixes(tensors, hits, block_tokens=block) == (
        group_materialized_prefixes(lists, hits, block_tokens=block)
    )
    assert pool_chain_coverage(tensors, [0, 4], block_tokens=block) == (
        pool_chain_coverage(lists, [0, 4], block_tokens=block)
    )

    plan_list = plan_wave_prefix_sharing(
        lists,
        block_tokens=block,
        pool_pages=128,
        chunk_tokens=512,
        same_chunk_ancestors=True,
        materialized=hits,
    )
    plan_tensor = plan_wave_prefix_sharing(
        tensors,
        block_tokens=block,
        pool_pages=128,
        chunk_tokens=512,
        same_chunk_ancestors=True,
        materialized=hits,
    )
    assert plan_tensor == plan_list
    validate_wave_prefix_plan(plan_tensor, tensors)


# ---------------------------------------------------------------------------
# 4. lookup_prefix_cache_for_prefill zero-copy CPU tensor passthrough
# ---------------------------------------------------------------------------


def test_prefix_lookup_passes_cpu_int_tensor_without_boxing():
    seen = []

    class _TensorCoordinator:
        def lookup_and_attach(self, digest, token_ids):
            seen.append(token_ids)
            return SimpleNamespace(
                common_cached_tokens=0,
                attachment_handle=0,
                materialization_spans=[],
            )

        def estimate_lookup(self, digest, token_ids):
            seen.append(token_ids)
            return SimpleNamespace(common_cached_tokens=64)

    coord = _TensorCoordinator()
    t32 = torch.arange(128, dtype=torch.int32)
    t64 = torch.arange(128, dtype=torch.int64)
    lookup = lookup_prefix_cache_for_prefill(
        coordinator=coord,
        namespace_digest=(1, 2, 3, 4),
        prompt_token_ids=[t32, t64],
        page_size_tokens=64,
    )
    assert lookup.attached_tokens == (0, 0)
    assert seen[0] is t32
    assert seen[1] is t64

    pages = estimate_prefix_cached_pages_for_prefill(
        coordinator=coord,
        namespace_digest=(1, 2, 3, 4),
        prompt_token_ids=t32,
        page_size_tokens=64,
    )
    assert pages == 1
    assert seen[2] is t32


# ---------------------------------------------------------------------------
# 5. Measured >10x local CPU speedup on 64K prompts
# ---------------------------------------------------------------------------


def test_measured_gt_10x_cpu_speedup_on_64k_prompts():
    n_prompts = 16
    prompt_len = 65536
    page_size = 64
    rng = np.random.default_rng(114)
    prefixes = [rng.integers(0, 160000, size=49152, dtype=np.int32) for _ in range(4)]
    tensors = [
        torch.from_numpy(
            np.concatenate(
                [prefixes[i % 4], rng.integers(0, 160000, size=prompt_len - 49152, dtype=np.int32)]
            )
        )
        for i in range(n_prompts)
    ]

    # 1. prefix_page_digests on a 64K torch.Tensor (old list(tensor) vs fast numpy+memoryview)
    t0 = time.perf_counter()
    old_digest = _legacy_prefix_page_digests(tensors[0], prompt_len, page_size)
    old_digest_s = time.perf_counter() - t0

    store = PrefixReuseState()
    t0 = time.perf_counter()
    new_digest = store.prefix_page_digests(
        global_id=0,
        prompt_length=prompt_len,
        page_size=page_size,
        tokens_for=lambda: tensors[0],
    )
    new_digest_s = time.perf_counter() - t0
    assert new_digest == old_digest
    digest_speedup = old_digest_s / max(new_digest_s, 1e-9)
    assert digest_speedup > 10.0, (
        f"Expected >10x speedup on 64K prefix_page_digests, got {digest_speedup:.2f}x "
        f"(old={old_digest_s*1e3:.2f}ms, new={new_digest_s*1e3:.2f}ms)"
    )

    # 2. _stamp_prefix_prefill_order on 16 x 64K prompts (old .tolist() sort vs >u4 bytes sort)
    seqs = {
        f"u{i}": SimpleNamespace(
            uuid=f"u{i}", global_idx=i, prompt_length=prompt_len, tokens=tensors[i]
        )
        for i in range(n_prompts)
    }
    t0 = time.perf_counter()
    old_ordered = [
        seq.uuid
        for seq in sorted(
            seqs.values(), key=lambda s: (s.tokens.tolist(), s.global_idx)
        )
    ]
    old_order_s = time.perf_counter() - t0

    worker = _make_stamping_worker(seqs)
    t0 = time.perf_counter()
    worker._stamp_prefix_prefill_order(list(seqs))
    new_order_s = time.perf_counter() - t0
    new_ordered = [
        seq.uuid for seq in sorted(seqs.values(), key=lambda s: s.prefill_order)
    ]
    assert new_ordered == old_ordered
    order_speedup = old_order_s / max(new_order_s, 1e-9)
    assert order_speedup > 10.0, (
        f"Expected >10x speedup on 64K _stamp_prefix_prefill_order, got {order_speedup:.2f}x "
        f"(old={old_order_s*1e3:.2f}ms, new={new_order_s*1e3:.2f}ms)"
    )

    # 3. _build_tree on 16 x 64K prompts (old .tolist() + tuple trie vs radix bytes tree)
    t0 = time.perf_counter()
    old_tree = _build_tree_tuple_fallback([t.tolist() for t in tensors], page_size)
    old_tree_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    new_tree = _build_tree(tensors, page_size)
    new_tree_s = time.perf_counter() - t0
    assert new_tree == old_tree
    tree_speedup = old_tree_s / max(new_tree_s, 1e-9)
    assert tree_speedup > 10.0, (
        f"Expected >10x speedup on 64K _build_tree, got {tree_speedup:.2f}x "
        f"(old={old_tree_s*1e3:.2f}ms, new={new_tree_s*1e3:.2f}ms)"
    )


def test_query_book_uses_single_threaded_numpy_copy_without_torch_copy_(monkeypatch):
    """QueryBook CPU span writes/reads avoid torch.Tensor.copy_ OpenMP contention."""
    from batchgen.worker.state.query_book import QueryBook

    book = QueryBook(capacity_bytes=8 * 1024 * 1024, page_tokens=64)
    slot = book.bind("seq-omp", max_tokens=65536)

    def _forbid_copy_(self, *args, **kwargs):
        raise AssertionError("QueryBook CPU span path must not invoke torch.Tensor.copy_")

    monkeypatch.setattr(torch.Tensor, "copy_", _forbid_copy_)

    prompt_i64 = torch.arange(1, 64129, dtype=torch.int64)
    book.write_prompt(slot, prompt_i64)

    out_i32 = torch.empty(64128, dtype=torch.int32)
    book.copy_span_to(slot, out_i32, start=0, length=64128)
    assert torch.equal(out_i32, prompt_i64.to(torch.int32))

    # Non-contiguous slice input and CPU copy_to(dtype=int64/int32) also stay copy_-free.
    slot2 = book.bind("seq-slice", max_tokens=4096)
    strided = torch.arange(0, 4000, dtype=torch.int32)[::2]
    assert not strided.is_contiguous()
    book.write_prompt(slot2, strided)
    copied_i64 = book.copy_to(slot2, device="cpu", dtype=torch.int64)
    assert copied_i64.dtype == torch.int64
    assert torch.equal(copied_i64, strided.to(torch.int64))
    out_buf = torch.empty(len(strided), dtype=torch.int32)
    copied_out = book.copy_to(slot2, device="cpu", dtype=torch.int32, out=out_buf)
    assert torch.equal(copied_out, strided)
