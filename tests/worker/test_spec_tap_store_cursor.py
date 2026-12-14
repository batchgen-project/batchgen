"""Host history cursor writes, including provenance and snapshot ownership."""
from dataclasses import replace

import pytest
import torch

from batchgen.contracts.spec_algorithm import CaptureSpec, CapturedHiddenStates
from batchgen.worker.spec_tap_store import SpecHiddenTapStore, SpecTapEntry


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32,
                                 torch.int32, torch.int64, torch.bool, torch.uint8])
@pytest.mark.parametrize("tail", [(), (3,), (2, 3)])
def test_append_host_bytes_preserves_strided_values_and_growth(dtype, tail, monkeypatch):
    shape = (3, *tail)
    prefix = torch.arange(torch.Size(shape).numel()).reshape(shape).to(dtype)
    # Stride both the token axis and (when present) the innermost axis.
    shape = (6, *tail)
    storage_shape = (*shape[:-1], shape[-1] * 2)
    storage = torch.arange(torch.Size(storage_shape).numel()).reshape(storage_shape).to(dtype)
    suffix = storage[..., ::2][::2]
    expected = torch.cat((prefix, suffix))
    before = prefix.clone()
    entry = SpecTapEntry({}, torch.empty(0, dtype=torch.int64), 0)
    def forbidden(*args, **kwargs):
        pytest.fail("CPU append entered a PyTorch copy kernel")
    monkeypatch.setattr(torch.Tensor, "copy_", forbidden)
    monkeypatch.setattr(torch.Tensor, "contiguous", forbidden)
    result = entry.append("history", prefix, suffix)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    torch.testing.assert_close(prefix, before, rtol=0, atol=0)
    assert result.shape[0] == 6
    assert entry._buffers["history"].shape[0] == 6
    old_result = result
    result = entry.append("history", result, suffix)
    assert entry._buffers["history"].shape[0] == 12
    assert result.shape[0] == 9
    assert result.data_ptr() != old_result.data_ptr()
    torch.testing.assert_close(old_result, expected, rtol=0, atol=0)
    pointer = result.data_ptr()
    result = entry.append("history", result, suffix[:1])
    assert result.data_ptr() == pointer
    torch.testing.assert_close(result[:6], expected, rtol=0, atol=0)
    assert entry.append("history", result, suffix[:0]).data_ptr() == pointer


@pytest.mark.parametrize("tail", [(), (3,), (2, 3)])
def test_append_empty_host_histories(tail, monkeypatch):
    entry = SpecTapEntry({}, torch.empty(0, dtype=torch.int64), 0)
    empty = torch.empty((0, *tail), dtype=torch.bfloat16)
    suffix = torch.ones((2, *tail), dtype=torch.bfloat16)
    monkeypatch.setattr(torch.Tensor, "copy_", lambda *a, **kw: pytest.fail("CPU copy_"))
    result = entry.append("history", empty, empty)
    assert result.shape == empty.shape
    assert entry._buffers["history"].shape[0] == 1
    result = entry.append("history", result, suffix)
    assert torch.equal(result, suffix)


def test_append_rejects_dtype_and_shape_changes():
    entry = SpecTapEntry({}, torch.empty(0, dtype=torch.int64), 0)
    with pytest.raises(ValueError, match="dtype and shape"):
        entry.append("history", torch.ones(2, 3), torch.ones(1, 3, dtype=torch.int32))
    with pytest.raises(ValueError, match="dtype and shape"):
        entry.append("history", torch.ones(2, 3), torch.ones(1, 4))


def test_cpu_staging_and_retirement_do_not_call_tensor_copy(monkeypatch):
    store = make_store(3)
    monkeypatch.setattr(torch.Tensor, "copy_", lambda *a, **kw: pytest.fail("CPU copy_"))
    append(store, 3, 3)
    assert store.entries["row"].input_ids.tolist() == list(range(6))
    assert store.entries["row"].selections[77][-1].tolist() == [5, 5]


def make_store(length=32768):
    spec = CaptureSpec((7, 23, 51, 67, 83, 91), hidden_width=4)
    store = SpecHiddenTapStore(capture_spec=spec)
    taps = CapturedHiddenStates(
        {layer: torch.full((length, 4), float(layer)) for layer in spec.target_layer_ids},
        capture_spec=spec,
    )
    store.capture("row", taps, torch.arange(length), length)
    store.entries["row"].selections[77] = torch.zeros(length, 2, dtype=torch.int32)
    store.reserve_staging(
        max_rows=1, max_width=5,
        tap_shapes={layer: ((4,), torch.float32) for layer in spec.target_layer_ids},
        selection_widths={77: 2}, pin_memory=False,
    )
    return store


def append(store, start, count=3):
    ids = torch.arange(start, start + 5)[None]
    taps = CapturedHiddenStates(
        {layer: ids[..., None].expand(1, 5, 4).float() + layer
         for layer in store.capture_layer_indices}, capture_spec=store.capture_spec,
    )
    staged = store.stage(taps, ids, {77: ids[..., None].expand(1, 5, 2).int()})
    store.retire(("row",), staged, [list(range(start + 1, start + 6))], [count])


def pointers(entry):
    return [v.untyped_storage().data_ptr() for v in
            (entry.input_ids, *entry.hidden_history.values(), *entry.selections.values())]


def test_long_six_tap_history_appends_without_cat_or_steady_reallocation(monkeypatch):
    store = make_store()
    monkeypatch.setattr(torch, "cat", lambda *a, **kw: pytest.fail("history concatenation"))
    append(store, 32768)
    ptrs = pointers(store.entries["row"])
    for start in range(32771, 32831, 3):
        append(store, start)
        assert pointers(store.entries["row"]) == ptrs
    entry = store.entries["row"]
    assert entry.input_ids.tolist() == list(range(32831))
    for layer, values in entry.hidden_history.items():
        torch.testing.assert_close(values[:32768], torch.full((32768, 4), float(layer)))
        expected = torch.arange(32768, 32831)[:, None].expand(-1, 4).float() + layer
        torch.testing.assert_close(values[32768:], expected)
    assert entry.last_token == 32831
    restored, ids = store.restore(("row",), device="cpu")
    assert restored.capture_spec == store.capture_spec
    torch.testing.assert_close(ids[0], entry.input_ids)
    for layer, values in restored.items():
        torch.testing.assert_close(values[0], entry.hidden_history[layer])


def test_growth_prefix_snapshot_mirror_and_zero_accept():
    store = make_store(3)
    append(store, 3, 2)
    store.remember_prefix("row")
    snapshot, charged = next(iter(store.prefixes.values()))
    snapshot_ids = snapshot.input_ids.clone()
    assert charged == sum(v.untyped_storage().nbytes() for v in
                          (snapshot.input_ids, *snapshot.hidden_history.values(), *snapshot.selections.values()))
    ptrs = pointers(store.entries["row"])
    append(store, 5, 0)
    assert pointers(store.entries["row"]) == ptrs
    append(store, 5, 3)  # Grow through the old capacity.
    assert pointers(store.entries["row"]) != ptrs
    torch.testing.assert_close(snapshot.input_ids, snapshot_ids)
    assert store.seed_prefix("resumed", list(range(6))) == 6
    mirror = SpecHiddenTapStore(capture_spec=store.capture_spec)
    mirror.adopt_mirror(store.mirror_payload(("row",)))
    assert mirror.restore(("row",), device="cpu")[1].tolist() == [list(range(8))]
    store.on_sequences_evicted(("row",))
    assert store.entries["row"].input_ids.numel() == 8
    store.on_sequences_finished(("row",))
    assert "row" not in store.entries


def test_provenance_failure_does_not_move_cursor():
    store = make_store(3)
    taps = CapturedHiddenStates(
        {layer: torch.ones(1, 1, 4) for layer in store.capture_layer_indices},
        capture_spec=replace(store.capture_spec, hidden_width=5),
    )
    with pytest.raises(ValueError, match="capture spec mismatch"):
        store.stage(taps, torch.ones(1, 1, dtype=torch.int64))
    assert store.entries["row"].input_ids.numel() == 3
    assert not store._staging_busy


def test_inference_created_history_can_retire_outside_inference_mode():
    store = make_store(3)
    with torch.inference_mode():
        append(store, 3, 2)
    append(store, 5, 1)
    assert store.entries["row"].input_ids.tolist() == list(range(6))


def test_retire_synthesizes_dense_selection_prefix_when_prefill_was_dense():
    spec = CaptureSpec((7,), hidden_width=4)
    store = SpecHiddenTapStore(capture_spec=spec)
    taps = CapturedHiddenStates({7: torch.zeros(4, 4)}, capture_spec=spec)
    store.capture("row", taps, torch.arange(4), 4)
    # Dense short prefill leaves selections empty; first decode retire supplies topk=8.
    assert 77 not in store.entries["row"].selections
    store.reserve_staging(
        max_rows=1, max_width=5,
        tap_shapes={7: ((4,), torch.float32)},
        selection_widths={77: 8}, pin_memory=False,
    )
    ids = torch.arange(4, 9)[None]
    staged = store.stage(
        CapturedHiddenStates({7: torch.ones(1, 5, 4)}, capture_spec=spec),
        ids,
        {77: torch.full((1, 5, 8), 99, dtype=torch.int32)},
    )
    store.retire(("row",), staged, [list(range(5, 10))], [3])
    sel = store.entries["row"].selections[77]
    assert sel.shape == (7, 8)
    assert sel[0].tolist() == [0, -1, -1, -1, -1, -1, -1, -1]
    assert sel[3].tolist() == [0, 1, 2, 3, -1, -1, -1, -1]
    assert sel[4].tolist() == [99] * 8
    assert sel[6].tolist() == [99] * 8


def test_retire_rejects_missing_sparse_selection_prefix_exceeding_topk():
    spec = CaptureSpec((7,), hidden_width=4)
    store = SpecHiddenTapStore(capture_spec=spec)
    taps = CapturedHiddenStates({7: torch.zeros(10, 4)}, capture_spec=spec)
    store.capture("row", taps, torch.arange(10), 10)
    store.reserve_staging(
        max_rows=1, max_width=5,
        tap_shapes={7: ((4,), torch.float32)},
        selection_widths={77: 8}, pin_memory=False,
    )
    ids = torch.arange(10, 15)[None]
    staged = store.stage(
        CapturedHiddenStates({7: torch.ones(1, 5, 4)}, capture_spec=spec),
        ids,
        {77: torch.zeros((1, 5, 8), dtype=torch.int32)},
    )
    with pytest.raises(ValueError, match="missing sparse prefix"):
        store.retire(("row",), staged, [list(range(11, 16))], [2])


def test_latest_only_selection_store_overwrites_in_place_without_growth(monkeypatch):
    spec = CaptureSpec((7,), hidden_width=4)
    store = SpecHiddenTapStore(capture_spec=spec, retain_selection_history=False)
    taps = CapturedHiddenStates({7: torch.zeros(10, 4)}, capture_spec=spec)
    store.capture("row", taps, torch.arange(10), 10)
    store.entries["row"].selections[77] = torch.full((1, 8), 3, dtype=torch.int32)
    store.reserve_staging(
        max_rows=1, max_width=5,
        tap_shapes={7: ((4,), torch.float32)},
        selection_widths={77: 8}, pin_memory=False,
    )
    ptr = store.entries["row"].selections[77].untyped_storage().data_ptr()
    monkeypatch.setattr(torch.Tensor, "copy_", lambda *a, **kw: pytest.fail("CPU copy_"))
    ids = torch.arange(10, 15)[None]
    staged = store.stage(
        CapturedHiddenStates({7: torch.ones(1, 5, 4)}, capture_spec=spec),
        ids,
        {77: torch.full((1, 1, 8), 42, dtype=torch.int32)},
    )
    store.retire(("row",), staged, [list(range(11, 16))], [3])
    sel = store.entries["row"].selections[77]
    assert sel.shape == (1, 8)
    assert sel.untyped_storage().data_ptr() == ptr
    assert sel[0].tolist() == [42] * 8


def test_consume_deferred_spec_clamps_already_completed_row_to_zero(monkeypatch):
    from types import SimpleNamespace

    from batchgen.worker import decode_engine

    harvested_calls = []
    retired_calls = []

    class DummyControl:
        executor = SimpleNamespace(
            retire_tokens=lambda it, tok, acc, raw_counts=None: retired_calls.append((it, acc, raw_counts)),
        )

        def harvested(self, it, accepted, flags):
            harvested_calls.append((it, list(accepted), list(flags)))

    class FakeCompletionHandler:
        @staticmethod
        def clamp_accepted_tokens_for_sequence(ctx, seq, tokens, raw):
            return (0 if seq.done else raw, False, None)

    FakeCompletionHandler.is_sequence_completed = staticmethod(lambda ctx, seq: seq.done)
    monkeypatch.setattr(decode_engine, "CompletionHandler", FakeCompletionHandler)
    monkeypatch.setattr(decode_engine, "append_decode_trajectory_tokens", lambda *args: None)
    monkeypatch.setattr(decode_engine, "apply_decode_row_token", lambda *args: None)
    consume = decode_engine.consume_deferred_decode_tokens
    worker = SimpleNamespace(
        decode_state=SimpleNamespace(step_scheduler=DummyControl(), batch_logprobs=None),
        completion_ctx=None,
    )
    seq_done = SimpleNamespace(
        done=True, decoded_length=10, max_decode_length=4096,
        eos_reached=False, _rep_detected=True, ignore_eos=False,
        advance_tokens=lambda n: pytest.fail("already-done row must not advance"),
    )
    seq_live = SimpleNamespace(
        done=False, decoded_length=10, max_decode_length=4096,
        eos_reached=False, _rep_detected=False, ignore_eos=False,
        advance_tokens=lambda n: None,
    )
    step = SimpleNamespace(
        slot=0, bs=2, batch=[0, 1], batch_sequences=[seq_done, seq_live],
        row_active=[True, True], local_iteration=7, advanced=False,
        accepted_counts=None,
    )
    consume(worker, step, [[11, 12, 13], [21, 22, 23]], [3, 2])
    assert step.accepted_counts == (0, 2)
    assert retired_calls == [(7, [0, 2], [3, 2])]
    assert harvested_calls == [(7, [0, 2], [True, False])]


def test_staging_views_stay_contiguous_when_width_is_smaller_than_reserved():
    spec = CaptureSpec((7,), hidden_width=4)
    store = SpecHiddenTapStore(capture_spec=spec, retain_selection_history=False)
    for uuid in ("r0", "r1"):
        store.capture(uuid, CapturedHiddenStates({7: torch.zeros(3, 4)}, capture_spec=spec), torch.arange(3), 3)
    store.reserve_staging(
        max_rows=4, max_width=7,
        tap_shapes={7: ((4,), torch.float32)},
        selection_widths={77: 8}, pin_memory=False,
    )
    assert store.staging[0][2][77].shape == (4, 1, 8)
    taps = CapturedHiddenStates({7: torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)}, capture_spec=spec)
    ids = torch.tensor([[10, 11, 12], [20, 21, 22]], dtype=torch.int64)
    sel = {77: torch.arange(16, dtype=torch.int32).reshape(2, 1, 8)}
    staged = store.stage(taps, ids, sel)
    assert staged[0][7].is_contiguous()
    assert staged[1].is_contiguous()
    assert staged[2][77].is_contiguous()
    store.retire(("r0", "r1"), staged, [[11, 12, 13], [21, 22, 23]], [2, 3])
    assert store.entries["r0"].input_ids[-2:].tolist() == [10, 11]
    assert store.entries["r1"].input_ids[-3:].tolist() == [20, 21, 22]
    assert store.entries["r1"].selections[77][0].tolist() == list(range(8, 16))


@pytest.mark.parametrize("count,raw", [(2, 4), (0, 4), (4, 4), (2, None)])
def test_latest_selection_truncation_cannot_leak_through_prefix_or_mirror(count, raw):
    spec = CaptureSpec((7,), hidden_width=4)
    store = SpecHiddenTapStore(capture_spec=spec, retain_selection_history=False)
    store.capture("row", CapturedHiddenStates({7: torch.zeros(3, 4)}, capture_spec=spec), torch.arange(3), 3)
    store.entries["row"].selections[77] = torch.full((1, 8), 7, dtype=torch.int32)
    store.reserve_staging(max_rows=1, max_width=4, tap_shapes={7: ((4,), torch.float32)},
                          selection_widths={77: 8}, pin_memory=False)
    staged = store.stage(CapturedHiddenStates({7: torch.ones(1, 4, 4)}, capture_spec=spec),
                         torch.arange(3, 7)[None], {77: torch.full((1, 1, 8), 42, dtype=torch.int32)})
    store.retire(("row",), staged, [[4, 5, 6, 7]], [count], raw_counts=None if raw is None else [raw])
    shortened = raw is not None and count < raw
    assert bool(store.entries["row"].selections) is not shortened
    if not shortened:
        assert store.entries["row"].selections[77].tolist() == [[42] * 8]
    assert store.entries["row"].input_ids.tolist() == list(range(3 + count))
    mirror = SpecHiddenTapStore(capture_spec=spec, retain_selection_history=False)
    mirror.adopt_mirror(store.mirror_payload(("row",)))
    assert bool(mirror.entries["row"].selections) is not shortened
    store.on_sequences_finished(("row",))
    assert store.seed_prefix("reused", list(range(3 + count))) == 3 + count
    assert bool(store.entries["reused"].selections) is not shortened
    _, ids = store.restore(("reused",), device="cpu")
    assert ids.tolist() == [list(range(3 + count))]
    assert not store._staging_busy


def test_full_selection_history_retains_cpu_committed_prefix():
    spec = CaptureSpec((7,), hidden_width=4)
    store = SpecHiddenTapStore(capture_spec=spec)
    store.capture("row", CapturedHiddenStates({7: torch.zeros(3, 4)}, capture_spec=spec), torch.arange(3), 3)
    store.reserve_staging(max_rows=1, max_width=4, tap_shapes={7: ((4,), torch.float32)},
                          selection_widths={77: 8}, pin_memory=False)
    selections = torch.arange(32, dtype=torch.int32).reshape(1, 4, 8)
    staged = store.stage(CapturedHiddenStates({7: torch.ones(1, 4, 4)}, capture_spec=spec),
                         torch.arange(3, 7)[None], {77: selections})
    store.retire(("row",), staged, [[4, 5, 6, 7]], [2], raw_counts=[4])
    assert store.entries["row"].selections[77].shape == (5, 8)
    torch.testing.assert_close(store.entries["row"].selections[77][-2:], selections[0, :2])


def test_anchor_capture_continuation_prefix_eligibility_and_retention_lock():
    store = SpecHiddenTapStore((7,))
    policy = dict(retain_hidden_history=False, retain_selection_history=False)
    store.configure_retention(**policy)
    features = torch.arange(24).reshape(3, 4, 2)
    with pytest.raises(ValueError, match="matching nonempty"):
        store.capture("a", {7: features[-1:]}, torch.arange(3), 3)
    with pytest.raises(ValueError, match="matching nonempty"):
        store.capture("a", {7: features[:0]}, torch.arange(0), 0)
    store.capture("a", {7: features}, torch.arange(3), 3)
    anchor = store.entries["a"].hidden_history[7]
    assert torch.equal(anchor, features[-1:])
    assert anchor.untyped_storage().nbytes() == anchor.numel() * anchor.element_size()
    store.configure_retention(**policy)
    with pytest.raises(RuntimeError, match="cannot change retention"):
        store.configure_retention(retain_hidden_history=True, retain_selection_history=False)
    with pytest.raises(RuntimeError, match="anchor taps only"):
        store.restore(["a"], device="cpu")
    with pytest.raises(ValueError, match="gap"):
        store.capture("a", {7: features}, torch.arange(3), 3, start=4)
    store.capture("a", {7: features[:2]}, torch.tensor([5, 6]), 7, start=2)
    assert store.entries["a"].input_ids.tolist() == [0, 1, 5, 6]
    assert torch.equal(store.entries["a"].hidden_history[7], features[1:2])
    assert not store.seed_prefix("short", [0, 1, 5])
    assert "short" not in store.entries
    store.on_sequences_finished(["a"])
    with pytest.raises(RuntimeError, match="cannot change retention"):
        store.configure_retention(retain_hidden_history=False, retain_selection_history=True)
    assert not store.seed_prefix("diverged", [0, 1, 5, 9])
    assert store.seed_prefix("hit", [0, 1, 5, 6, 7]) == 4
    assert torch.equal(store.entries["hit"].hidden_history[7], features[1:2])
    store.adopt_mirror({"full": SpecTapEntry({7: features}, torch.arange(3), 3)})
    assert store.seed_prefix("partial", [0, 1]) == 2
    assert torch.equal(store.entries["partial"].hidden_history[7], features[1:2])


@pytest.mark.parametrize("retain", [True, False])
def test_mirrored_entry_requires_valid_tap_and_id_lengths(retain):
    store = SpecHiddenTapStore((7,), retain_hidden_history=retain)
    for ids in (torch.arange(0), torch.arange(3)[None]):
        with pytest.raises(ValueError, match="nonempty vector"):
            store.adopt_mirror({"row": SpecTapEntry({7: torch.ones(3, 2)}, ids, 0)})
    shapes = [(), (3,), (0, 2), (2, 2), (4, 2)]
    if retain:
        shapes.append((1, 2))
    for shape in shapes:
        with pytest.raises(ValueError, match="stored hidden"):
            store.adopt_mirror({"row": SpecTapEntry({7: torch.ones(shape)}, torch.arange(3), 3)})
    assert not store.entries


@pytest.mark.parametrize("count", [0, 2, 4])
@pytest.mark.parametrize("initial_rows", [1, 3])
def test_anchor_retire_uses_committed_count_and_owns_its_storage(count, initial_rows):
    store = SpecHiddenTapStore((7,), retain_hidden_history=False, retain_selection_history=False)
    original = torch.zeros(initial_rows, 2)
    entry = SpecTapEntry({7: original}, torch.arange(3), 3, {77: torch.ones(1, 4)})
    store.adopt_mirror({"row": entry})
    store.reserve_staging(max_rows=1, max_width=4, tap_shapes={7: ((2,), torch.float32)},
                          selection_widths={77: 4}, pin_memory=False)
    features = torch.arange(8, dtype=torch.float32).reshape(1, 4, 2)
    staged = store.stage({7: features}, torch.arange(3, 7)[None], {77: torch.zeros(1, 1, 4, dtype=torch.int32)})
    store.retire(["row"], staged, [[4, 5, 6, 7]], [count], raw_counts=[4])
    staged[0][7].fill_(-1)
    assert entry.input_ids.tolist() == list(range(3 + count))
    assert entry.last_token == 3 + count
    assert bool(entry.selections) == (count == 4)
    assert (entry.hidden_history[7] is original) == (initial_rows == 1 or count == 0)
    expected = features[0, count - 1:count] if count else torch.zeros_like(original)
    assert torch.equal(entry.hidden_history[7], expected)


@pytest.mark.parametrize("include_ids", [True, False])
def test_restore_zero_pads_strided_bfloat16_and_skips_unused_ids(monkeypatch, include_ids):
    from batchgen.worker import spec_tap_store

    store = SpecHiddenTapStore((7,))
    features = torch.arange(48).reshape(4, 3, 4).to(torch.bfloat16)[..., ::2]
    ids = torch.arange(8)[::2]
    store.adopt_mirror({str(n): SpecTapEntry({7: features[:n]}, ids[:n], n) for n in (2, 4)})
    empty = torch.empty
    copy_bytes = spec_tap_store._copy_host_bytes
    copies = []

    def poison(*args, **kwargs):
        if not include_ids:
            assert kwargs.get("dtype") != torch.int64
        return empty(*args, **kwargs).fill_(-1)

    def record_copy(dst, src):
        copies.append(src.dtype)
        copy_bytes(dst, src)

    with monkeypatch.context() as m:
        m.setattr(torch, "empty", poison)
        m.setattr(torch, "zeros", lambda *a, **kw: pytest.fail("whole buffer zeroed"))
        m.setattr(spec_tap_store, "_copy_host_bytes", record_copy)
        taps, restored_ids = store.restore(["2", "4"], device="cpu", include_ids=include_ids)
    assert copies.count(torch.bfloat16) == 2
    assert copies.count(torch.int64) == (2 if include_ids else 0)
    assert torch.equal(taps[7][1], features)
    assert torch.equal(taps[7][0, :2], features[:2])
    assert torch.all(taps[7][0, 2:] == 0)
    if include_ids:
        assert restored_ids.tolist() == [[0, 2, 0, 0], [0, 2, 4, 6]]
    else:
        assert restored_ids is None
        assert store.restore([], device="cpu", include_ids=False) == ({}, None)


def test_full_history_validate_entry_rejects_short_and_malformed_selections():
    store = SpecHiddenTapStore(
        (7,),
        retain_hidden_history=True,
        retain_selection_history=True,
    )
    anchor_only_mirror = SpecTapEntry(
        hidden_history={7: torch.ones((6, 4), dtype=torch.bfloat16)},
        input_ids=torch.arange(6, dtype=torch.int64),
        last_token=5,
        selections={77: torch.arange(8, dtype=torch.int32).unsqueeze(0)},
    )
    with pytest.raises(ValueError, match="selection history length disagrees"):
        store.adopt_mirror({"s1": anchor_only_mirror})

    bad_ndim = SpecTapEntry(
        hidden_history={7: torch.ones((6, 4), dtype=torch.bfloat16)},
        input_ids=torch.arange(6, dtype=torch.int64),
        last_token=5,
        selections={77: torch.arange(8, dtype=torch.int32)},
    )
    with pytest.raises(ValueError, match="nonempty 2D"):
        store.adopt_mirror({"s2": bad_ndim})


def test_configure_retention_locks_after_staging_reservation():
    store = SpecHiddenTapStore(
        (7,),
        retain_hidden_history=False,
        retain_selection_history=False,
    )
    store.reserve_staging(
        max_rows=2,
        max_width=4,
        tap_shapes={7: ((4,), torch.bfloat16)},
        selection_widths={77: 8},
        pin_memory=False,
    )
    with pytest.raises(RuntimeError, match="reserved staging"):
        store.configure_retention(
            retain_hidden_history=True,
            retain_selection_history=True,
        )
