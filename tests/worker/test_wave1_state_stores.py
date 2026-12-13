"""Direct CPU tests for Stage 3 Wave 1 Slice 2 state stores and completion outlet.

Verifies:
1. K15 4-element MODULE_CONTRACT on sequence_table, trajectory_store, completion.
2. SequenceTable single-writer row_epoch monotonicity across bind/unbind/reset.
3. TrajectoryStore.decoded_tokens_for_sequence fail-loud semantics.
4. CompletionOutlet duty ordering (read -> trajectory release -> capacity publish
   -> slot/index release -> prefix drain metric -> send) without BatchGenWorker.
"""

from __future__ import annotations

from queue import SimpleQueue
from types import SimpleNamespace

import pytest
import torch

from batchgen.sequence import SequenceEntry, SequenceStatus
from batchgen.worker import completion
from batchgen.worker.state import sequence_table, trajectory_store
from batchgen.worker.completion import CompletionContext, CompletionOutlet
from batchgen.worker.rank_context import RankContext
from batchgen.worker.state.sequence_table import SequenceTable
from batchgen.worker.state.trajectory_store import TrajectoryStore


@pytest.mark.parametrize("mod", [sequence_table, trajectory_store, completion])
def test_wave1_state_store_modules_declare_k15_contract(mod):
    contract = mod.MODULE_CONTRACT
    assert isinstance(contract["purpose"], str) and contract["purpose"].strip()
    assert contract["state_lifetime"] in {"process", "batch", "phase", "round", "stateless"}
    assert isinstance(contract["owned_mutable_state"], (tuple, list))
    assert isinstance(contract["allowed_collaborators"], (tuple, list))


def test_sequence_table_owns_monotonic_row_epoch():
    table = SequenceTable()
    assert table.row_epoch == 0
    assert table.bump_row_epoch() == 1
    assert table.row_epoch == 1
    table.bind("u1")
    table.reset()
    # reset() drops bindings but keeps row_epoch monotonic so cached row-order
    # state from a previous batch can never collide with epoch 0.
    assert table.row_epoch == 1
    assert table.bump_row_epoch() == 2
    assert table.row_epoch == 2


def test_worker_row_epoch_delegates_to_public_seq_table():
    import ast
    from pathlib import Path

    worker_path = Path(__file__).resolve().parents[2] / "batchgen" / "worker" / "engine" / "batchgen_worker.py"
    source = worker_path.read_text()
    tree = ast.parse(source)
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BatchGenWorker"
    )
    init_fn = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )
    init_assigns = {
        n.attr
        for n in ast.walk(init_fn)
        if isinstance(n, ast.Attribute)
        and isinstance(n.ctx, ast.Store)
        and isinstance(n.value, ast.Name)
        and n.value.id == "self"
    }
    assert "seq_table" in init_assigns
    bad_reads = [
        n.lineno
        for n in ast.walk(cls)
        if isinstance(n, ast.Attribute)
        and isinstance(n.value, ast.Name)
        and n.value.id == "self"
        and n.attr == "_seq_table"
    ]
    assert bad_reads == [], f"BatchGenWorker still references self._seq_table at {bad_reads}"

    # Wave 3/4 stripped the thin _decode_row_epoch / _bump_decode_row_epoch
    # shells from BatchGenWorker: worker and decode_engine access the public
    # SequenceTable owner directly.
    method_names = {
        n.name for n in cls.body if isinstance(n, ast.FunctionDef)
    }
    assert "_decode_row_epoch" not in method_names
    assert "_bump_decode_row_epoch" not in method_names
    assert "self.seq_table.bump_row_epoch" in source
    decode_engine_src = (
        Path(__file__).resolve().parents[2] / "batchgen" / "worker" / "decode_engine.py"
    ).read_text()
    assert "deps.seq_table.bump_row_epoch()" in decode_engine_src

    table = SequenceTable()
    assert table.row_epoch == 0
    assert table.bump_row_epoch() == 1
    assert table.row_epoch == 1


def test_trajectory_store_decoded_tokens_for_sequence_fails_loud():
    store = TrajectoryStore()
    with pytest.raises(RuntimeError, match="no active trajectory slot"):
        store.decoded_tokens_for_sequence("missing")

    class _Book:
        def slot_for(self, uuid):
            if uuid != "present":
                raise KeyError(uuid)
            return 3

        def generated_tokens(self, slot):
            assert slot == 3
            return torch.tensor([7, 8], dtype=torch.int32)

    store.trajectory_book = _Book()
    with pytest.raises(RuntimeError, match="no active trajectory reservation"):
        store.decoded_tokens_for_sequence("other")
    assert torch.equal(
        store.decoded_tokens_for_sequence("present"),
        torch.tensor([7, 8], dtype=torch.int32),
    )


def test_completion_outlet_executes_duties_in_strict_order():
    events = []
    seq = SequenceEntry("u1", global_idx=5, prompt_length=8, max_decode_length=16)
    seq.decoded_length = 2
    seq.eos_reached = True
    seq.status = SequenceStatus.COMPLETED

    class _Book:
        def has_sequence(self, uuid):
            return uuid == "u1"

        def slot_for(self, uuid):
            return 4

        def generated_tokens(self, slot):
            events.append(("read_tokens", slot))
            return torch.tensor([11, 2], dtype=torch.int32)

    traj = TrajectoryStore()
    traj.trajectory_book = _Book()
    traj.publish_pool_capacity = lambda **_: events.append(("publish_capacity",))

    class _Queue(SimpleQueue):
        def put(self, item, *a, **k):
            events.append(("put_completion", item["request_id"], item["text"]))
            return super().put(item, *a, **k)

    class _Tokenizer:
        def decode(self, ids, *, skip_special_tokens=True):
            return "decoded"

    kv_engine = SimpleNamespace(
        _release_completed_trajectory_slot=lambda ctx, slot: events.append(
            ("release_trajectory_slot", slot)
        ),
        _release_completed_slot_index=lambda ctx, s, u, query_book: events.append(
            ("release_slot_index", u)
        ),
    )
    obs_engine = SimpleNamespace(
        _maybe_emit_prefix_drain_metric=lambda ctx: events.append(("emit_drain_metric",))
    )
    decode_ctx = SimpleNamespace(
        facts=SimpleNamespace(
            rank=0,
            world_size=1,
            rank_ctx=RankContext(
                rank=0, world_size=1, local_rank=0, local_world_size=1, decode_group_size=1
            ),
        ),
        sched=SimpleNamespace(
            pool=SimpleNamespace(get_sequence=lambda u: seq if u == "u1" else None),
            seq_table=SequenceTable(),
            trajectories=traj,
            prefix=SimpleNamespace(prefix_sequence_states={}),
        ),
    )
    outlet = CompletionOutlet(
        decode_ctx=decode_ctx,
        completion_ctx=CompletionContext(
            eos_token_ids=frozenset({2}),
            model_context_length=128,
            rank=0,
        ),
        query_book={},
        tokenizer=_Tokenizer(),
        pad_token_id=0,
        detokenization_include_special_tokens=False,
        response_queue=_Queue(),
        kv_capacity_engine=kv_engine,
        step_observability_engine=obs_engine,
    )
    outlet.report_completion("u1")
    assert events == [
        ("read_tokens", 4),
        ("release_trajectory_slot", 4),
        ("publish_capacity",),
        ("release_slot_index", "u1"),
        ("emit_drain_metric",),
        ("put_completion", "u1", "decoded"),
    ]
