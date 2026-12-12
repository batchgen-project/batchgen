"""Exact decode width and page-crossing reserve reach every prefill consumer.

Both admission and host allocation must use the deployment's current step
width and crossing reserve.
CPU only, using the admission and capacity owners directly.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

import batchgen.sequence as sequence_module
from batchgen.sequence import SequenceEntry
from batchgen.worker import kv_capacity_engine
from batchgen.worker.admission.prefill_selection import (
    _make_prefill_selection_request,
)
from batchgen.worker.prefill import compute_prefill_host_reservation
from batchgen.worker.prefix_reuse_state import PrefixReuseState
from tests.worker.worker_fakes import make_rank_context

REPO = Path(__file__).resolve().parents[2]
PACKAGE = REPO / "batchgen"
PAGE_BUFFER_NAMES = frozenset({
    "INITIAL_GPU_PAGE_BUFFER",
    "EXTENSION_GPU_PAGE_BUFFER",
    "DECISION_FREQUENCY_PAGES",
})
CHUNK_TOKENS = 64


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
        "removed page-buffer globals must have no importers: " + ", ".join(offenders)
    )


def _context(seq, width, reserve):
    return SimpleNamespace(
        facts=SimpleNamespace(
            rank=0, rank_ctx=make_rank_context(rank=0, world_size=8, local_world_size=8),
            max_step_tokens=width, crossing_reserve_pages=reserve, enable_prefix_cache=False,
            host_kv_chunk_size=CHUNK_TOKENS, page_size=seq.PAGE_SIZE, attn_tp_size=1,
            local_world_size=8,
        ),
        sched=SimpleNamespace(pool=SimpleNamespace(get_sequence=lambda uuid: seq), trajectories=None),
        prefix=PrefixReuseState(rank=0, world_size=8),
        chunk_sizer=None,
    )


def _sequence() -> SequenceEntry:
    seq = SequenceEntry("a", global_idx=0, prompt_length=100,
                        max_decode_length=8192)
    seq.assigned_rank = 0
    return seq


@pytest.mark.parametrize("width,reserve,expected_pages", [(1, 0, 3), (65, 1, 4)])
def test_prefill_host_reservation_uses_exact_step_budget(width, reserve, expected_pages, monkeypatch):
    seen = []

    def recording_reservation(**kwargs):
        seen.append((kwargs["max_step_tokens"], kwargs["crossing_reserve_pages"]))
        assert "initial_gpu_page_buffer" not in kwargs
        return compute_prefill_host_reservation(**kwargs)

    monkeypatch.setattr(kv_capacity_engine, "compute_prefill_host_reservation", recording_reservation)
    seq = _sequence()
    ctx = _context(seq, width, reserve)
    # Hold the effective chunk fixed to isolate the exact write endpoint.
    engine = kv_capacity_engine.KVCapacityEngine()
    monkeypatch.setattr(engine, "_get_effective_chunk_size", lambda ctx: CHUNK_TOKENS)
    reservations, owner_requests = engine._prefill_host_reservation_plan(
        ctx, ["a"], _owns_host_kv=lambda s: True,
    )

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
    ctx = _context(_sequence(), width, reserve)
    request = _make_prefill_selection_request(
        ctx, ["a"], {}, [1 << 20], num_nodes=1, chunk_size=CHUNK_TOKENS, kda_record_pages=0,
    )

    assert not hasattr(request, "initial_gpu_page_buffer")
    assert request.max_step_tokens == width
    assert request.crossing_reserve_pages == reserve
    assert not any(hasattr(sequence_module, name) for name in PAGE_BUFFER_NAMES)
