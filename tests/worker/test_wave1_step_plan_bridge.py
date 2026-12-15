"""Replay worker store snapshots against independently specified step rows."""

import ast
import json
import subprocess
import sys
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from batchgen.contracts import (
    DmaTransferPlan,
    EvictionPlan,
    PhaseKey,
    PhaseKind,
    StepCompletionEvents,
    StepPlan,
)
from batchgen.worker import kv_plan, shared_prefix_charge, step_plan_bridge
from batchgen.worker.state import sequence_table
from batchgen.worker.state.sequence_table import SequenceTable
from batchgen.worker.shared_prefix_charge import SharedPrefixLedger, SharedSegment
from batchgen.worker.step_plan_bridge import (
    build_step_plan,
    project_csr_page_table,
    validate_csr_page_table,
    verify_step_plan_page_tables,
    verify_step_plan_prefix_columns,
)

PHASE = PhaseKey(PhaseKind.DECODE, None)


def _empty_plan(**changes):
    args = dict(
        step_id=0,
        phase=PHASE,
        active_rows=((), ()),
        prefix_columns=((), (), ()),
        page_tables={},
    )
    return build_step_plan(**(args | changes))


def test_empty_table_and_ledger():
    table = SequenceTable()
    ledger = SharedPrefixLedger()
    rows = table.export_active_rows({})
    prefixes = ledger.export_prefix_columns({})
    assert rows == ((), ())
    assert prefixes == ((), (), ())
    plan = _empty_plan(active_rows=rows, prefix_columns=prefixes)
    assert plan.kv_page_table_flat == ()
    assert plan.kv_page_offsets == (0,)
    table.verify_step_plan(plan, {})


def test_slot_reuse_and_identity_mapping():
    table = SequenceTable()
    ids = {"first": 57, "next": 9}
    slot = table.bind("first")
    rows = table.export_active_rows(ids)
    plan = _empty_plan(active_rows=rows, page_tables={57: ()})
    table.verify_step_plan(plan, ids)
    assert table.unbind("first") == slot
    assert table.bind("next") == slot
    assert table.export_active_rows(ids) == ((9,), (slot,))
    with pytest.raises(ValueError):
        table.verify_step_plan(plan, ids)
    ids["first"] = 1
    assert rows == ((57,), (slot,))


@pytest.mark.parametrize(
    "rows",
    [
        ((8, 99), (0, 4)),  # unknown sequence
        ((8, 9), (1, 4)),  # wrong slot
        ((8,), (0,)),  # missing sequence
        ((9, 8), (4, 0)),  # correct bindings in a different row order
    ],
)
def test_verify_rejects_different_live_rows(rows):
    table = SequenceTable()
    table.bind("b", 4)
    table.bind("a", 0)
    ids = {"b": 9, "a": 8}
    assert table.export_active_rows(ids) == ((8, 9), (0, 4))
    # A wire plan can encode arbitrary row order even if the store uses slot order.
    active, slots = rows
    plan = replace(
        _empty_plan(),
        active_seq_ids=active,
        slot_ids=slots,
        kv_page_offsets=(0,) * (len(active) + 1),
    )
    with pytest.raises(ValueError):
        table.verify_step_plan(plan, ids)


@pytest.mark.parametrize(
    "ids", [{}, {"a": 1, "b": 1}, {"a": True}, {"a": "1"}, {"a": -1}]
)
def test_export_rejects_missing_or_ambiguous_id_assignment(ids):
    table = SequenceTable()
    table.bind("a")
    with pytest.raises(ValueError):
        table.export_active_rows(ids)


def test_export_rejects_inconsistent_adopted_indices():
    table = SequenceTable.adopting(
        local_to_uuid={0: "a"}, uuid_to_local={"a": 1},
        free_local_indices=set(), next_local_idx=2,
    )
    with pytest.raises(ValueError):
        table.export_active_rows({"a": 1})


def test_prefix_readers_across_rollback_and_release():
    resident = SharedSegment(8, 3)
    shared = SharedSegment(2, 1)
    temporary = SharedSegment(5, 2)
    ledger = SharedPrefixLedger(resident={8: 3})
    assert ledger.export_prefix_columns({}) == ((), (), ())
    ledger.charge(total_pages=6, segments=(resident, shared))
    ledger.charge(total_pages=3, segments=(shared,))
    keys = {43: [8, 2], 17: [2]}
    columns = ledger.export_prefix_columns(keys)
    assert columns == ((17, 43, 43), (2, 2, 8), (1, 1, 3))
    assert columns == ledger.export_prefix_columns({17: [2], 43: [2, 8]})
    _, prefix_keys, pages = columns
    assert prefix_keys.count(2) == ledger.refcount(2)
    assert prefix_keys.count(8) + 1 == ledger.refcount(8)
    assert sum(dict(zip(prefix_keys, pages)).values()) == ledger.charged_pages()

    point = ledger.savepoint()
    ledger.charge(total_pages=5, segments=(shared, temporary))
    keys[29] = [5, 2]
    assert ledger.export_prefix_columns(keys) == (
        (17, 29, 29, 43, 43), (2, 2, 5, 2, 8), (1, 1, 2, 1, 3)
    )
    ledger.rollback(point)
    with pytest.raises(ValueError):
        ledger.export_prefix_columns(keys)
    del keys[29]
    assert ledger.export_prefix_columns(keys) == columns

    assert ledger.release((resident, shared)) == 0
    del keys[43]
    assert ledger.export_prefix_columns(keys) == ((17,), (2,), (1,))
    assert ledger.release((shared,)) == 1
    assert ledger.export_prefix_columns({}) == ((), (), ())
    assert ledger.charged_pages() == resident.pages
    assert columns == ((17, 43, 43), (2, 2, 8), (1, 1, 3))


@pytest.mark.parametrize(
    "keys",
    [
        {}, {2: (7,), 3: (7,)}, {2: (7, 7)}, {2: (9,)},
        {False: (7,)}, {2: (True,)}, {-1: (7,)},
    ],
)
def test_prefix_export_rejects_invalid_reader_accounting(keys):
    ledger = SharedPrefixLedger()
    ledger.charge(total_pages=3, segments=(SharedSegment(7, 2),))
    with pytest.raises(ValueError):
        ledger.export_prefix_columns(keys)
    assert ledger.export_prefix_columns({2: (7,)}) == ((2,), (7,), (2,))


def test_csr_follows_explicit_row_order_and_preserves_page_order():
    tables = {5: [8, 6], 1: [], 3: [8, 7]}
    flat, offsets = project_csr_page_table((3, 1, 5), tables)
    assert flat == (8, 7, 8, 6)
    assert offsets == (0, 2, 2, 4)
    tables[3].clear()
    assert flat[:2] == (8, 7)


@pytest.mark.parametrize(
    ("active", "tables"),
    [
        ((1,), {}),
        ((1,), {1: (), 2: ()}),
        ((1, 1), {1: ()}),
        ((True,), {1: ()}),
        ((1,), {True: ()}),
        ((-1,), {-1: ()}),
        ([1], {1: ()}),
        ((1,), {1: (False,)}),
        ((1,), {1: (-1,)}),
        ((1,), {1: (1.5,)}),
        ((1,), {1: {1, 2}}),
        ((1,), {1: "12"}),
    ],
)
def test_csr_rejects_bad_ids_or_ambiguous_page_rows(active, tables):
    with pytest.raises((TypeError, ValueError)):
        project_csr_page_table(active, tables)


def test_step_plan_wire_golden():
    table = SequenceTable()
    table.bind("middle", 4)
    table.bind("last", 7)
    table.bind("first", 1)
    ids = {"first": 31, "middle": 5, "last": 22}
    ledger = SharedPrefixLedger()
    segment = SharedSegment(6, 1)
    for _ in (31, 22):
        ledger.charge(total_pages=2, segments=(segment,))
    page_tables = {22: [6, 11], 31: [6, 8], 5: []}
    plan = build_step_plan(
        step_id=18,
        phase=PHASE,
        active_rows=table.export_active_rows(ids),
        page_tables=page_tables,
        prefix_columns=ledger.export_prefix_columns({31: (6,), 22: (6,)}),
        admitted_seq_ids=(31, 22),
        rejected_seq_ids=(13,),
        deferred_seq_ids=(19,),
        kv_token_budgets=(96, 64),
        eviction=EvictionPlan((40,), (88,), (88,), (21,)),
        dma=DmaTransferPlan((14,), (11,), (88,), (21,)),
        completions=StepCompletionEvents((55,), (60,), ("stop", "aborted"), (4, 3)),
    )
    expected = {
        "step_id": 18,
        "phase": {"phase": "decode", "prefill_moe_mode": None, "profile_overrides": []},
        "active_seq_ids": [31, 5, 22],
        "slot_ids": [1, 4, 7],
        "kv_page_table_flat": [6, 8, 6, 11],
        "kv_page_offsets": [0, 2, 2, 4],
        "admission": {
            "admitted_seq_ids": [31, 22], "rejected_seq_ids": [13], "deferred_seq_ids": [19],
            "kv_token_budgets": [96, 64], "prefix_seq_ids": [22, 31],
            "prefix_keys": [6, 6], "prefix_pages": [1, 1],
        },
        "eviction": {
            "evicted_seq_ids": [40], "freed_kv_page_ids": [88],
            "offload_device_page_ids": [88], "offload_host_page_ids": [21],
        },
        "dma": {
            "h2d_host_page_ids": [14], "h2d_device_page_ids": [11],
            "d2h_device_page_ids": [88], "d2h_host_page_ids": [21],
        },
        "completions": {
            "completed_seq_ids": [55], "aborted_seq_ids": [60],
            "stop_reasons": ["stop", "aborted"], "final_token_counts": [4, 3],
        },
    }
    assert plan.to_dict() == expected
    wire = json.loads(json.dumps(plan.to_dict()))
    replay = StepPlan.from_dict(wire)
    table.verify_step_plan(replay, ids)
    assert replay == plan
    with pytest.raises(FrozenInstanceError):
        plan.step_id = 2
    wire["admission"]["prefix_keys"].clear()
    page_tables[31].clear()
    table.reset()
    ledger.release((segment,))
    assert plan.to_dict() == replay.to_dict() == expected


@pytest.mark.parametrize(
    "changes",
    [
        {"active_rows": ((1,), ()), "page_tables": {1: ()}},
        {"prefix_columns": ((1,), (2,), (1,))},
        {"admitted_seq_ids": (1,)},
        {"kv_token_budgets": [0]},
        {"eviction": EvictionPlan((7,), (8,), (8,), (9,))},
        {"eviction": {}},
        {"dma": {}},
        {"completions": {}},
    ],
)
def test_builder_rejects_invalid_snapshots_and_subplans(changes):
    with pytest.raises((TypeError, ValueError)):
        _empty_plan(**changes)


def test_bridge_imports_without_torch():
    script = """
import sys
class BlockTorch:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'torch':
            raise AssertionError('unexpected import: ' + fullname)
sys.meta_path.insert(0, BlockTorch())
sys.path.insert(0, sys.argv[1])
from batchgen.worker import kv_plan, shared_prefix_charge, step_plan_bridge
from batchgen.worker.state import sequence_table
assert 'torch' not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-I", "-S", "-c", script, str(Path(__file__).resolve().parents[2])],
        check=True,
    )


def test_validate_csr_page_table_boundaries():
    validate_csr_page_table(0, (), (0,))
    validate_csr_page_table(3, (8, 7, 8, 6), (0, 2, 2, 4))
    for args, exc in (
        ((-1, (), (0,)), ValueError),
        ((True, (), (0,)), TypeError),
        ((0, [], (0,)), TypeError),
        ((0, (), [0]), TypeError),
        ((1, (True,), (0, 1)), TypeError),
        ((1, (-1,), (0, 1)), ValueError),
        ((1, (0,), (0, True)), TypeError),
        ((1, (0,), (0, -1)), ValueError),
        ((2, (1,), (0, 1)), ValueError),
        ((1, (1,), (1, 1)), ValueError),
        ((1, (1,), (0, 2)), ValueError),
        ((2, (1, 2), (0, 2, 1)), ValueError),
    ):
        with pytest.raises(exc):
            validate_csr_page_table(*args)


def test_verify_step_plan_page_tables_and_prefix_columns():
    table = SequenceTable()
    table.bind("a", 0)
    table.bind("b", 2)
    ids = {"a": 10, "b": 20}
    ledger = SharedPrefixLedger()
    seg = SharedSegment(4, 2)
    ledger.charge(total_pages=3, segments=(seg,))
    page_tables = {10: [4, 9], 20: [12]}
    prefix_cols = ledger.export_prefix_columns({10: (4,), 20: ()})
    plan = build_step_plan(
        step_id=3,
        phase=PhaseKey(
            PhaseKind.PREFILL, "streamed", (("chunked", True), ("spec", False))
        ),
        active_rows=table.export_active_rows(ids),
        page_tables=page_tables,
        prefix_columns=prefix_cols,
        admitted_seq_ids=(10, 20),
        kv_token_budgets=(128, 64),
    )
    replay = StepPlan.from_dict(json.loads(json.dumps(plan.to_dict())))
    table.verify_step_plan(replay, ids)
    verify_step_plan_page_tables(replay, page_tables)
    verify_step_plan_prefix_columns(replay, prefix_cols)

    with pytest.raises(TypeError):
        verify_step_plan_page_tables({}, page_tables)
    with pytest.raises(ValueError):
        verify_step_plan_page_tables(replay, {10: [9, 4], 20: [12]})
    with pytest.raises(ValueError):
        verify_step_plan_page_tables(replay, {10: [4], 20: [9, 12]})
    with pytest.raises(TypeError):
        verify_step_plan_prefix_columns({}, prefix_cols)
    with pytest.raises(TypeError):
        verify_step_plan_prefix_columns(replay, ((), ()))
    with pytest.raises(ValueError):
        verify_step_plan_prefix_columns(replay, ((10,), (4,), (1,)))
    with pytest.raises(ValueError):
        verify_step_plan_prefix_columns(replay, ((), (), ()))


def test_non_mapping_and_invalid_type_guards():
    table = SequenceTable()
    ledger = SharedPrefixLedger()
    with pytest.raises(TypeError):
        table.export_active_rows([])
    with pytest.raises(TypeError):
        table.verify_step_plan({}, {})
    with pytest.raises(TypeError):
        ledger.export_prefix_columns([])
    with pytest.raises(TypeError):
        ledger.export_prefix_columns({1: "7"})
    with pytest.raises(TypeError):
        project_csr_page_table((), [])
    with pytest.raises(TypeError):
        _empty_plan(active_rows=[(), ()])
    with pytest.raises(TypeError):
        _empty_plan(prefix_columns=((), ()))


def test_bridge_and_store_k15_contracts_and_isolation():
    expected_lifetimes = {
        sequence_table: "batch",
        shared_prefix_charge: "phase",
        kv_plan: "stateless",
        step_plan_bridge: "stateless",
    }
    forbidden_roots = {
        "batchgen",
        "batchgen.worker",
        "batchgen.worker.engine.batchgen_worker",
    }
    for mod, lifetime in expected_lifetimes.items():
        contract = mod.MODULE_CONTRACT
        assert isinstance(contract["purpose"], str) and contract["purpose"].strip()
        assert contract["state_lifetime"] == lifetime
        assert isinstance(contract["owned_mutable_state"], (tuple, list))
        assert isinstance(contract["allowed_collaborators"], (tuple, list))
        for collab in contract["allowed_collaborators"]:
            assert collab not in forbidden_roots
        tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] != "torch"
                    assert alias.name != "batchgen.worker.engine.batchgen_worker"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] != "torch"
                assert node.module != "batchgen.worker.engine.batchgen_worker"
    assert step_plan_bridge.project_csr_page_table is kv_plan.project_csr_page_table
    assert step_plan_bridge.MODULE_CONTRACT["owned_mutable_state"] == ()
    assert set(step_plan_bridge.MODULE_CONTRACT["allowed_collaborators"]) == {
        "batchgen.contracts.step_plan",
        "batchgen.worker.kv_plan",
    }
