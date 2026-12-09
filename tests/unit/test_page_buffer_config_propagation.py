"""Exact decode width and page-crossing reserve reach every prefill consumer.

Legacy fixed-buffer arguments are compatibility no-ops. Both admission and
host allocation must use the deployment's current step width and crossing
reserve, including when the old configure_page_buffers API was called first.
CPU only: compile the shipping worker seams against explicit fakes.
"""

import ast
import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import pytest

from tests.worker.worker_fakes import attach_identity, attach_prefix_state

import batchgen.sequence as sequence_module
from batchgen.sequence import SequenceEntry, configure_page_buffers
from batchgen.worker.prefill import (
    PrefillCandidate,
    PrefillSelectionRequest,
    compute_prefill_host_reservation,
)


REPO = Path(__file__).resolve().parents[2]
PACKAGE = REPO / "batchgen"
WORKER = PACKAGE / "batchgen_worker.py"
PAGE_BUFFER_NAMES = frozenset({
    "INITIAL_GPU_PAGE_BUFFER",
    "EXTENSION_GPU_PAGE_BUFFER",
    "DECISION_FREQUENCY_PAGES",
})
DEFAULTS = dict(
    initial_gpu_page_buffer=32,
    extension_gpu_page_buffer=4,
    decision_frequency_pages=2,
)
CONFIGURED_INITIAL = 7  # any value != the default 32
CHUNK_TOKENS = 64


@pytest.fixture(autouse=True)
def _default_page_buffers():
    """Start from the import-time defaults and leave them that way."""
    configure_page_buffers(**DEFAULTS)
    yield
    configure_page_buffers(**DEFAULTS)


def _imported_module(node: ast.ImportFrom, path: Path) -> str:
    if node.level == 0:
        return node.module or ""
    package = list(path.relative_to(REPO).parent.parts)
    package = package[: len(package) - (node.level - 1)]
    return ".".join(package + ([node.module] if node.module else []))


def test_no_module_imports_the_page_buffer_globals_by_value():
    offenders = []
    for path in sorted(PACKAGE.rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            if _imported_module(node, path) != "batchgen.sequence":
                continue
            for alias in node.names:
                if alias.name in PAGE_BUFFER_NAMES:
                    offenders.append(
                        f"{path.relative_to(REPO)}:{node.lineno} {alias.name}"
                    )
    assert not offenders, (
        "page-buffer sizes are rebound by configure_page_buffers(); importing "
        "them by value freezes the import-time default: " + ", ".join(offenders)
    )


def _worker_sequence_imports() -> dict:
    """Run the worker module's own top-level ``batchgen.sequence`` imports."""
    tree = ast.parse(WORKER.read_text(), filename=str(WORKER))
    nodes = [
        copy.deepcopy(node) for node in tree.body
        if (isinstance(node, ast.ImportFrom)
            and _imported_module(node, WORKER) == "batchgen.sequence")
        or (isinstance(node, ast.Import)
            and any(a.name == "batchgen.sequence" for a in node.names))
    ]
    assert nodes, "batchgen_worker.py no longer imports batchgen.sequence"
    namespace: dict = {}
    module = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(module, str(WORKER), "exec"), namespace)
    return namespace


def _worker_method(name: str, namespace: dict):
    # A delegated method compiles from the body that actually runs (its
    # engine/admission-module source, in the worker's shape); every other
    # name compiles from the worker class as before.
    from tests.worker_method_source import (
        delegated_method_names,
        worker_shaped_method_node,
    )

    if name in delegated_method_names():
        method = worker_shaped_method_node(name)
    else:
        tree = ast.parse(WORKER.read_text(), filename=str(WORKER))
        worker = next(
            node for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "BatchGenWorker"
        )
        method = next(
            node for node in worker.body
            if isinstance(node, ast.FunctionDef) and node.name == name
        )
    module = ast.fix_missing_locations(
        ast.Module(body=[copy.deepcopy(method)], type_ignores=[])
    )
    namespace.update(Dict=Dict, List=List, Optional=Optional, Tuple=Tuple)
    exec(compile(module, str(WORKER), "exec"), namespace)
    return namespace[name]


def _sequence() -> SequenceEntry:
    seq = SequenceEntry("a", global_idx=0, prompt_length=100,
                        max_decode_length=8192)
    seq.assigned_rank = 0
    return seq


@pytest.mark.parametrize("width,reserve,expected_pages", [(1, 0, 3), (65, 1, 4)])
def test_prefill_host_reservation_uses_exact_step_budget(width, reserve, expected_pages):
    namespace = _worker_sequence_imports()  # module import precedes __init__
    configure_page_buffers(
        initial_gpu_page_buffer=CONFIGURED_INITIAL,
        extension_gpu_page_buffer=4,
        decision_frequency_pages=2,
    )
    seen = []

    def recording_reservation(**kwargs):
        seen.append((kwargs["max_step_tokens"], kwargs["crossing_reserve_pages"]))
        assert "initial_gpu_page_buffer" not in kwargs
        return compute_prefill_host_reservation(**kwargs)

    namespace["compute_prefill_host_reservation"] = recording_reservation
    plan = _worker_method("_prefill_host_reservation_plan", namespace)
    seq = _sequence()
    worker = SimpleNamespace(
        rank=0, max_step_tokens=width, crossing_reserve_pages=reserve,
        enable_prefix_cache=False,
        _get_effective_chunk_size=lambda: CHUNK_TOKENS,
        _owns_host_kv=lambda s: True,
        global_batch=SimpleNamespace(get_sequence=lambda uuid: seq),
    )
    attach_prefix_state(worker, prefix_sequence_states={})

    reservations, owner_requests = plan(worker, ["a"])

    assert seen == [(width, reserve)]
    assert reservations["a"][0] == expected_pages
    pages, tokens = reservations["a"]
    # Host reservation and decode admission use the same deployment inputs.
    assert pages == seq.get_host_pages_for_initial_chunk(
        CHUNK_TOKENS, max_step_tokens=width, crossing_reserve_pages=reserve)
    # ... and cover the first GPU load after prefill (prompt + 1 token).
    seq.current_context_length = seq.prompt_length + 1
    assert pages >= seq.get_gpu_pages_for_initial_load(
        max_step_tokens=width, crossing_reserve_pages=reserve)
    assert owner_requests == [("a", tokens)]


@pytest.mark.parametrize("width,reserve", [(1, 0), (65, 1)])
def test_prefill_selection_request_uses_exact_step_budget(width, reserve):
    namespace = _worker_sequence_imports()
    configure_page_buffers(
        initial_gpu_page_buffer=CONFIGURED_INITIAL,
        extension_gpu_page_buffer=4,
        decision_frequency_pages=2,
    )
    namespace.update(
        PrefillCandidate=PrefillCandidate,
        PrefillSelectionRequest=PrefillSelectionRequest,
    )
    make_request = _worker_method("_make_prefill_selection_request", namespace)
    seq = _sequence()
    worker = SimpleNamespace(
        max_step_tokens=width, crossing_reserve_pages=reserve,
        _decode_attn_tp_size=lambda: 1,
        global_batch=SimpleNamespace(get_sequence=lambda uuid: seq),
        # This test is about the exact step budget reaching the snapshot,
        # not about shared-prefix credit: report no shared segment so every
        # candidate keeps its standalone reservation.
        _admission_shared_prefix_segments=lambda uuids: {},
        # 方案甲: the delegator also resolves the per-sequence KDA record
        # page constant; this fake models a stateless deployment.
        _recurrent_record_pages_per_sequence=lambda: 0,
    )
    attach_identity(worker, rank=0, world_size=8, local_world_size=8)
    attach_prefix_state(worker, prefix_sequence_states={}, shared_prefix_credit_applied=False)

    request = make_request(worker, ["a"], [1 << 20], num_nodes=1,
                           chunk_size=CHUNK_TOKENS)

    assert request.initial_gpu_page_buffer == 0
    assert request.max_step_tokens == width
    assert request.crossing_reserve_pages == reserve
    assert not any(hasattr(sequence_module, name) for name in PAGE_BUFFER_NAMES)
