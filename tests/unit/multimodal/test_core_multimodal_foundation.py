"""CPU coverage of image admission, prefix identity and prefill re-entry."""
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from batchgen.prefix_reuse.commit import build_prefix_commit_request
from batchgen.prefix_reuse.wave_plan import plan_wave_prefix_sharing
from batchgen.sequence import SequenceBatch, SequenceEntry, SequenceStatus as Status
from batchgen.sequence.multimodal import planning_tokens, prefix_namespace
from batchgen.server.batch_scheduler import BatchScheduler, _prompt_fields
from batchgen.server.io_struct import BatchRequestItem
from batchgen.worker.admission.intake import IntakePolicy
from batchgen.worker.prefill import compute_prefill_host_reservation
from batchgen.worker.prefill_engine import PrefillEngine, _multimodal_kwargs
from batchgen.worker.prefix_reuse_state import PrefixReuseState
from batchgen.worker.spec_tap_store import SpecHiddenTapStore


def request(content):
    body = dict(
        model="fixture", messages=[dict(role="user", content=content)], max_tokens=32,
    )
    return BatchRequestItem(body=body, custom_id="row", method="POST", url="/v1/chat/completions")


def scheduler():
    scheduler = BatchScheduler.__new__(BatchScheduler)
    scheduler.max_model_len = 1030
    return scheduler


def processed(dtype=torch.bfloat16, value=1):
    return dict(
        input_ids=torch.tensor([7] + [120120] * 1024 + [9]),
        token_types=torch.tensor([-1] + [0] * 1024 + [-1]),
        grid_thw=torch.tensor([[1, 32, 32]]),
        pixel_values=torch.full((1024, 3 * 16 * 16), value, dtype=dtype),
        mrope_delta=torch.tensor([-992]),
    )


def test_text_keeps_template_and_legacy_signature():
    def template(messages, *, tokenize, add_generation_prompt):
        assert tokenize and add_generation_prompt and messages[0]["content"] == "hello"
        return [1, 2]

    prompt = scheduler()._construct_prompt(request("hello"), NS(apply_chat_template=template))
    assert prompt.dtype == np.int32 and prompt.tolist() == [1, 2]
    assert list(_prompt_fields(prompt)) == ["input_ids"]
    kwargs = _multimodal_kwargs([SequenceEntry("t", 0, 2, 1)], [0], [2], "cpu")
    assert kwargs == {}
    engine = PrefillEngine.__new__(PrefillEngine)
    engine._model = NS(run_prefill_model_pass=lambda ids, tails, *, layer_probe: ids)
    ids = torch.tensor([1, 2])
    assert engine._prefill_model_pass(ids, [1], lmhead_fp32=False, **kwargs) is ids


@pytest.mark.parametrize("part", [
    dict(type="image_url", image_url=dict(url="data:image/png;base64,YQ==")),
    dict(type="image", image="a"),
])
def test_no_silent_image_drop(part):
    with pytest.raises(ValueError, match="fixture.*image"):
        scheduler()._construct_prompt(request([part]), NS())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_expanded_admission_and_forward(dtype):
    parts = [dict(type="text", text="describe"), dict(type="image", image="a")]
    item = request(parts)
    data = processed(dtype)

    def process(messages, *, add_generation_prompt):
        assert messages[0]["content"] == parts and add_generation_prompt
        return data

    server = scheduler()
    prompt = server._construct_prompt(item, NS(process_multimodal=process))
    prompts, limits, _, errors = server._convert_requests_to_worker_inputs([item], [(prompt, None)])
    assert not errors and limits == [4] and len(prompts[0]) == 1026
    entry = dict(request_id="a", max_tokens=limits[0], **_prompt_fields(prompt))
    pool = SequenceBatch()
    stored = {}
    book = NS(bind_batch=lambda ids, lengths: [0], write_prompt=stored.__setitem__)
    IntakePolicy.admit_sequences_from_message(
        msg={"entries": [entry]}, rank_ctx=NS(rank=0), pool=pool,
        model_context_length=1030, traj_store=NS(trajectory_book=book),
    )
    seq = pool.get_sequence("a")
    assert (seq.prompt_length, seq.kv_token_budget) == (1026, 1030)
    assert compute_prefill_host_reservation(
        prompt_length=seq.prompt_length, kv_token_budget=seq.kv_token_budget,
        page_size=64, chunk_size=0,
    ) == (17, 1088)
    assert stored[0].dtype == torch.int64 and torch.equal(stored[0], data["input_ids"])

    def copy_history(slot, out, *, start, length):
        assert start == 1026 and length == 1
        out.fill_(42)

    trajectory = NS(trajectory_book=book, slot_for=lambda uuid: 0,
                    metadata=lambda slot: NS(token_length=1027), copy_span_to=copy_history)
    reader = NS(_require_traj_store=lambda: trajectory)
    ids = PrefillEngine._trajectory_tokens(reader, seq, start=1024, dtype=torch.int64)
    assert ids.dtype == torch.int64 and ids.tolist() == [120120, 9, 42]

    def forward(ids, tails, *, multimodal_inputs, token_types):
        image, = multimodal_inputs
        assert image["pixel_values"].dtype == dtype
        assert torch.equal(image["pixel_values"], data["pixel_values"])
        assert torch.equal(image["grid_thw"], data["grid_thw"])
        assert torch.equal(token_types, data["token_types"])
        return ids[tails]

    engine = PrefillEngine.__new__(PrefillEngine)
    engine._model = NS(forward_packed=forward)
    kwargs = _multimodal_kwargs([seq], [0], [1026], "cpu")
    assert engine._prefill_model_pass(stored[0], [1025], lmhead_fp32=False, **kwargs).item() == 9
    assert "multimodal_inputs" not in entry and "token_types" not in entry
    pool.remove_sequence("a")
    assert seq.multimodal_input_ids is None


def sequence(value, index):
    data = processed(value=value)
    ids = data.pop("input_ids")
    types = data.pop("token_types")
    return SequenceEntry(str(index), index, len(ids), 4, multimodal_inputs=data, token_types=types)


def test_cache_namespace_and_wave_sharing():
    first, same, other = [sequence(v, i) for i, v in enumerate([1, 1, 2])]
    base = (1, 2, 3, 4)
    tokens = processed()["input_ids"].tolist()
    commit = build_prefix_commit_request(
        namespace_digest=prefix_namespace(first, base), token_ids=tokens,
        publish_boundary_tokens=64, pages_by_group={0: range(16)},
    )

    def lookup(namespace, ids):
        hit = tuple(namespace) == commit.namespace_digest and ids[:1024] == commit.token_ids[:1024]
        span = NS(group_id=0, raw_end_token=1024, pages=range(16))
        return NS(common_cached_tokens=1024 if hit else 0, attachment_handle=int(hit),
                  materialization_spans=[span] if hit else [])

    state = PrefixReuseState()
    batch = SequenceBatch()
    batch.add_sequence(same)
    batch.add_sequence(other)
    state.attach_for_prefill(
        [same.uuid, other.uuid], global_batch=batch, coordinator=NS(lookup_and_attach=lookup),
        runtime=NS(namespace_digest=base, group_specs=[NS(raw_page_tokens=64)]),
        owns_local_sequence=lambda seq: True, owns_host_kv=lambda seq: True,
        trajectory_tokens=lambda seq, length: torch.tensor(tokens[:length]),
    )
    assert state.pop_state(same.global_idx).attached_tokens == 1024
    assert state.pop_state(other.global_idx).attached_tokens == 0
    for peer, share in [(same, True), (other, False)]:
        plan = plan_wave_prefix_sharing(
            [planning_tokens(seq, tokens) for seq in (first, peer)],
            block_tokens=64, pool_pages=64, chunk_tokens=4096,
        )
        assert (plan.saved_tokens > 0) == share
        pool = {seq.uuid: seq for seq in (first, peer)}
        segments = state.admission_shared_prefix_segments(
            list(pool), sequence_for=pool.get, tokens_for=lambda seq: tokens, credit_enabled=True,
        )
        assert bool(segments) == share
    assert tokens[0] == 7


def test_eviction_and_terminal_release():
    seq = sequence(1, 0)
    identity = seq.image_digest
    for status in (Status.IN_PREFILL, Status.PREFILLED, Status.IN_DECODE, Status.EVICTED, Status.IN_PREFILL):
        seq.status_transition(status)
    assert seq.image_digest == identity and seq.multimodal_inputs["mrope_delta"].item() == -992
    kwargs = _multimodal_kwargs([seq, NS()], [1024, 0], [3, 2], "cpu", padded_width=3)
    assert kwargs["token_types"].tolist() == [[0, -1, -1], [-1, -1, -1]]
    assert kwargs["multimodal_inputs"][0]["token_start"] == 1024
    seq.status_transition(Status.PREFILLED)
    seq.status_transition(Status.COMPLETED)
    assert seq.multimodal_inputs is seq.token_types is seq.image_digest is None
    pool = SequenceBatch()
    pending = sequence(1, 1)
    pool.add_sequence(pending)
    pool.remove_sequence(pending.uuid)
    assert pending.multimodal_inputs is pending.token_types is pending.image_digest is None


def test_speculative_features_are_image_scoped():
    store = SpecHiddenTapStore([0])
    store.capture("a", {0: torch.ones(2, 3)}, torch.tensor([7, 120120]), 120120)
    store.entries["a"].image_digest = sequence(1, 0).image_digest
    store.on_sequences_finished(["a"])
    ids = [7, 120120]
    assert store.seed_prefix("text", ids) == 0
    assert store.seed_prefix("other", ids, image_digest=sequence(2, 1).image_digest) == 0
    assert store.seed_prefix("same", ids, image_digest=sequence(1, 2).image_digest) == 2


@pytest.mark.parametrize("field", ["pixel_values", "input_ids", "token_types", "grid_thw"])
def test_reject_lossy_processor_output(field):
    data = processed()
    data[field] = data[field].half()
    item = request([dict(type="image_url", image_url=dict(url="data:image/png;base64,YQ=="))])
    with pytest.raises(ValueError, match=field):
        scheduler()._construct_prompt(item, NS(process_multimodal=lambda *args, **kwargs: data))


def test_ordered_image_content_and_grid_are_both_hashed():
    def identity(pixels, grids):
        return SequenceEntry(
            "row", 0, 2, 1, multimodal_inputs=dict(pixel_values=pixels, grid_thw=grids),
            token_types=torch.tensor([0, 1]),
        ).image_digest

    pixels = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    grids = torch.tensor([[1, 1, 2], [1, 1, 2]])
    original = identity(pixels, grids)
    assert identity(pixels.roll(2, 0), grids) != original
    assert identity(pixels, grids.flip(1)) != original
    pixels.view(torch.int32)[-1, -1] += 1
    assert identity(pixels, grids) != original


def test_model_owned_media_keeps_private_namespace_after_prefill():
    base = (1, 2, 3, 4)
    keys = []
    for nonce in (b"a", b"b"):
        seq = SequenceEntry("row", 0, 2, 1, multimodal_inputs=["opaque"],
                            token_types=torch.tensor([-1, 0]), media_namespace=nonce)
        key = prefix_namespace(seq, base)
        seq.status_transition(Status.IN_PREFILL)
        seq.status_transition(Status.PREFILLED)
        assert seq.multimodal_inputs is None
        assert prefix_namespace(seq, base) == key
        keys.append(key)
    assert len({base, *keys}) == 3
