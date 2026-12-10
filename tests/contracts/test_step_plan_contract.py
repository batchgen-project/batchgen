"""Exercise the public step-planning schema without loading the execution stack."""

import ast
import json
import subprocess
import sys
from dataclasses import FrozenInstanceError, fields, replace
from importlib.util import resolve_name
from pathlib import Path
from types import MappingProxyType

import pytest

from batchgen.contracts import (
    AdmissionDecision,
    DmaTransferPlan,
    EvictionPlan,
    PhaseKey,
    PhaseKind,
    StepCompletionEvents,
    StepPlan,
)

ROOT = Path(__file__).resolve().parents[2]
EMPTY = StepPlan(
    step_id=0,
    phase=PhaseKey(PhaseKind.PREFILL, None),
    active_seq_ids=(),
    slot_ids=(),
    kv_page_table_flat=(),
    kv_page_offsets=(0,),
    admission=AdmissionDecision(),
    eviction=EvictionPlan(),
    dma=DmaTransferPlan(),
    completions=StepCompletionEvents(),
)
SINGLE = replace(
    EMPTY,
    active_seq_ids=(9,),
    slot_ids=(0,),
    kv_page_table_flat=(7,),
    kv_page_offsets=(0, 1),
)
JAGGED = StepPlan(
    step_id=8,
    phase=PhaseKey(PhaseKind.DECODE, "streamed", (("profile", False),)),
    active_seq_ids=(4, 9, 3),
    slot_ids=(1, 0, 7),
    kv_page_table_flat=(5, 7, 5),
    kv_page_offsets=(0, 2, 2, 3),
    admission=AdmissionDecision(
        admitted_seq_ids=(4, 3),
        kv_token_budgets=(128, 96),
        rejected_seq_ids=(5,),
        deferred_seq_ids=(6,),
        prefix_seq_ids=(4, 4, 3),
        prefix_keys=(12, 13, 12),
        prefix_pages=(1, 1, 1),
    ),
    eviction=EvictionPlan(
        evicted_seq_ids=(8,),
        freed_kv_page_ids=(17, 18),
        offload_device_page_ids=(17,),
        offload_host_page_ids=(40,),
    ),
    dma=DmaTransferPlan(
        h2d_host_page_ids=(39,),
        h2d_device_page_ids=(7,),
        d2h_device_page_ids=(17,),
        d2h_host_page_ids=(40,),
    ),
    completions=StepCompletionEvents(
        completed_seq_ids=(20, 21, 22),
        aborted_seq_ids=(23,),
        stop_reasons=("stop", "length", "repetition", "aborted"),
        final_token_counts=(1, 3, 2, 0),
    ),
)
RECORDS = (
    JAGGED.phase,
    JAGGED.admission,
    JAGGED.eviction,
    JAGGED.dma,
    JAGGED.completions,
    JAGGED,
)


@pytest.mark.parametrize("file", ["step_plan.py", "__init__.py"])
def test_layer_imports(file):
    tree = ast.parse((ROOT / "batchgen" / "contracts" / file).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name(
                "." * node.level + (node.module or ""), "batchgen.contracts"
            )
            modules = [module]
        else:
            continue
        for module in modules:
            assert (
                module.split(".")[0] in sys.stdlib_module_names
                or module == "batchgen.contracts"
                or module.startswith("batchgen.contracts.")
            ), module


def test_isolated_import():
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            """
import sys
sys.path.insert(0, sys.argv[1])
import batchgen.contracts.step_plan
assert not {"torch", "batchgen.worker", "batchgen.models"}.intersection(sys.modules)
""",
            str(ROOT),
        ],
        check=True,
    )


@pytest.mark.parametrize(
    ("plan", "pages"),
    [
        (EMPTY, []),
        (SINGLE, [(7,)]),
        (JAGGED, [(5, 7), (), (5,)]),
    ],
)
def test_page_rows_and_json_roundtrip(plan, pages):
    offsets = plan.kv_page_offsets
    assert [
        plan.kv_page_table_flat[a:b] for a, b in zip(offsets, offsets[1:])
    ] == pages
    data = plan.to_dict()
    assert data["phase"]["phase"] == plan.phase.phase.value
    assert type(data["phase"]["phase"]) is str
    assert json.loads(json.dumps(data)) == data
    assert StepPlan.from_dict(MappingProxyType(data)) == plan
    assert StepPlan.from_dict(json.loads(json.dumps(data))) == plan


@pytest.mark.parametrize("record", RECORDS, ids=lambda r: type(r).__name__)
def test_frozen_slots_and_strict_wire_keys(record):
    cls = type(record)
    assert not hasattr(record, "__dict__")
    with pytest.raises(FrozenInstanceError):
        setattr(record, fields(record)[0].name, None)
    data = record.to_dict()
    assert cls.from_dict(data) == record
    with pytest.raises(TypeError):
        cls.from_dict(list(data.items()))
    with pytest.raises(ValueError):
        cls.from_dict(dict(data, surplus=0))
    for name in data:
        with pytest.raises(ValueError):
            cls.from_dict({k: v for k, v in data.items() if k != name})


@pytest.mark.parametrize("record", RECORDS, ids=lambda r: type(r).__name__)
def test_column_types_and_numeric_domain(record):
    for field in fields(record):
        value = getattr(record, field.name)
        if type(value) is not tuple:
            continue
        for mutable in (list(value), {}, set(), bytearray()):
            with pytest.raises(TypeError):
                replace(record, **{field.name: mutable})
        for non_array in (None, {}, set(), bytearray(), "0", value):
            with pytest.raises(TypeError):
                type(record).from_dict(
                    {**record.to_dict(), field.name: non_array}
                )
        if type(value[0]) is int:
            for bad, error in (
                (True, TypeError),
                (2.5, TypeError),
                ("2", TypeError),
                (-1, ValueError),
            ):
                with pytest.raises(error):
                    replace(record, **{field.name: (bad, *value[1:])})
                with pytest.raises(error):
                    type(record).from_dict(
                        {**record.to_dict(), field.name: [bad, *value[1:]]}
                    )


def test_wire_arrays_are_detached():
    data = JAGGED.to_dict()
    result = StepPlan.from_dict(data)
    data["kv_page_offsets"].clear()
    data["phase"]["profile_overrides"][0][1] = True
    data["admission"]["prefix_pages"].clear()
    assert result == JAGGED
    assert JAGGED.kv_page_offsets == (0, 2, 2, 3)
    assert JAGGED.phase.profile_overrides == (("profile", False),)


@pytest.mark.parametrize(
    "changes",
    [
        {"slot_ids": (1,)},
        {"active_seq_ids": (1, 1, 2)},
        {"slot_ids": (1, 2, 1)},
        {"kv_page_offsets": ()},
        {"kv_page_offsets": (0, 3)},
        {"kv_page_offsets": (1, 2, 2, 3)},
        {"kv_page_offsets": (0, 2, 1, 3)},
        {"kv_page_offsets": (0, 2, 2, 4)},
        {"dma": DmaTransferPlan()},
    ],
)
def test_invalid_step(changes):
    with pytest.raises(ValueError):
        replace(JAGGED, **changes)


def test_invalid_scalar_and_nested_records():
    for bad, error in (
        (-1, ValueError),
        (True, TypeError),
        (1.5, TypeError),
        ("0", TypeError),
        (None, TypeError),
    ):
        with pytest.raises(error):
            replace(EMPTY, step_id=bad)
        with pytest.raises(error):
            StepPlan.from_dict({**EMPTY.to_dict(), "step_id": bad})
    for name in ("phase", "admission", "eviction", "dma", "completions"):
        with pytest.raises(TypeError):
            replace(EMPTY, **{name: getattr(EMPTY, name).to_dict()})
        for bad, error in ((None, TypeError), ({}, ValueError)):
            with pytest.raises(error):
                StepPlan.from_dict({**EMPTY.to_dict(), name: bad})
    data = JAGGED.to_dict()
    data["kv_page_offsets"][2] = 0
    with pytest.raises(ValueError):
        StepPlan.from_dict(data)


def test_phase_fields_and_wire_tags():
    with pytest.raises(TypeError):
        PhaseKey("prefill", None)
    for field, bad, error in (
        ("phase", "mixed", ValueError),
        ("phase", False, TypeError),
        ("prefill_moe_mode", "", ValueError),
        ("prefill_moe_mode", False, TypeError),
        ("profile_overrides", [["", False]], ValueError),
        ("profile_overrides", [["x", False], ["x", True]], ValueError),
        ("profile_overrides", [["z", True], ["a", True]], ValueError),
        ("profile_overrides", [["x"]], ValueError),
        ("profile_overrides", [[0, True]], TypeError),
        ("profile_overrides", [["x", 1]], TypeError),
        ("profile_overrides", [["x", {}]], TypeError),
    ):
        with pytest.raises(error):
            PhaseKey.from_dict({**JAGGED.phase.to_dict(), field: bad})
    with pytest.raises(TypeError):
        replace(JAGGED.phase, profile_overrides=(["x", True],))


@pytest.mark.parametrize(
    ("record", "changes"),
    [
        (JAGGED.admission, {"admitted_seq_ids": (4, 4)}),
        (JAGGED.admission, {"rejected_seq_ids": (4,)}),
        (JAGGED.admission, {"deferred_seq_ids": (5,)}),
        (JAGGED.admission, {"kv_token_budgets": ()}),
        (JAGGED.admission, {"prefix_keys": ()}),
        (JAGGED.admission, {"prefix_seq_ids": (5, 4, 3)}),
        (JAGGED.admission, {"prefix_keys": (12, 12, 12)}),
        (JAGGED.admission, {"prefix_pages": (0, 1, 1)}),
        (JAGGED.admission, {"prefix_pages": (1, 1, 2)}),
        (JAGGED.eviction, {"evicted_seq_ids": (8, 8)}),
        (JAGGED.eviction, {"freed_kv_page_ids": (17, 17)}),
        (JAGGED.eviction, {"offload_host_page_ids": ()}),
        (JAGGED.eviction, {"offload_device_page_ids": (10,)}),
        (JAGGED.dma, {"h2d_host_page_ids": ()}),
        (JAGGED.dma, {"d2h_device_page_ids": ()}),
        (JAGGED.completions, {"completed_seq_ids": (20, 20, 22)}),
        (JAGGED.completions, {"aborted_seq_ids": (21,)}),
        (JAGGED.completions, {"final_token_counts": ()}),
        (JAGGED.completions, {"stop_reasons": ()}),
        (
            JAGGED.completions,
            {"stop_reasons": ("", "length", "stop", "aborted")},
        ),
        (
            JAGGED.completions,
            {"stop_reasons": ("unknown", "length", "stop", "aborted")},
        ),
        (
            JAGGED.completions,
            {"stop_reasons": ("aborted", "length", "stop", "stop")},
        ),
    ],
)
def test_invalid_subplans(record, changes):
    with pytest.raises(ValueError):
        replace(record, **changes)
    with pytest.raises(ValueError):
        type(record).from_dict(
            {**record.to_dict(), **{k: list(v) for k, v in changes.items()}}
        )


def test_non_string_stop_reason():
    with pytest.raises(TypeError):
        StepCompletionEvents((1,), (), (True,), (0,))
