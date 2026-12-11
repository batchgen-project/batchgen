"""Reconfigured page-buffer sizes reach every consumer at use time.

``batchgen.sequence`` keeps INITIAL_GPU_PAGE_BUFFER, EXTENSION_GPU_PAGE_BUFFER
and DECISION_FREQUENCY_PAGES as module globals that ``configure_page_buffers``
rebinds from the worker args when ``BatchGenWorker`` is constructed. A
``from batchgen.sequence import INITIAL_GPU_PAGE_BUFFER`` executed at import
time binds the import-time default instead, so with a non-default
``--initial-gpu-page-buffer`` the prefill host reservation and the sequence's
own GPU-load formula would disagree.

The two consumers are exercised through their real owners —
``KVCapacityEngine._prefill_host_reservation_plan`` and
``admission.prefill_selection._make_prefill_selection_request`` — imported at
module scope, exactly as module import precedes worker construction on a live
server; the buffers are reconfigured only afterwards, inside each test.
Nothing here needs CUDA.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import batchgen.sequence as sequence_module
from batchgen.sequence import SequenceEntry, configure_page_buffers
from batchgen.worker.admission import prefill_selection
from batchgen.worker.admission.context import (
    DecodePhaseContext,
    RankFacts,
    SchedulingState,
)
from batchgen.worker.kv_capacity_engine import KVCapacityEngine
from batchgen.worker.kv_capacity_state import KVCapacityState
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


def _sequence() -> SequenceEntry:
    seq = SequenceEntry("a", global_idx=0, prompt_length=100,
                        max_decode_length=8192)
    seq.assigned_rank = 0
    return seq


def _decode_ctx(pool) -> DecodePhaseContext:
    return DecodePhaseContext(
        facts=RankFacts(
            rank=0,
            world_size=8,
            local_rank=0,
            local_world_size=8,
            rank_ctx=None,
            attn_tp_size=1,
            device=torch.device("cpu"),
            page_size=SequenceEntry.PAGE_SIZE,
            decision_interval=2,
            enable_prefix_cache=False,
            enable_host_kv_eviction=False,
            host_kv_chunk_size=CHUNK_TOKENS,
        ),
        sched=SchedulingState(
            pool=pool, seq_table=None, trajectories=None, prefix=None
        ),
        gpu_kv=None,
        host_view=None,
        core_engine=None,
        gpu_resident=None,
        prefix_coordinator=None,
        prefix_runtime=None,
        chunk_sizer=None,
    )


def test_prefill_host_reservation_uses_the_configured_initial_buffer():
    # The engine module was imported at module scope, BEFORE this
    # reconfiguration — exactly as module import precedes worker construction.
    configure_page_buffers(
        initial_gpu_page_buffer=CONFIGURED_INITIAL,
        extension_gpu_page_buffer=4,
        decision_frequency_pages=2,
    )
    seq = _sequence()
    engine = KVCapacityEngine(KVCapacityState())
    ctx = _decode_ctx(SimpleNamespace(get_sequence=lambda uuid: seq))

    reservations, owner_requests = engine._prefill_host_reservation_plan(
        ctx, ["a"], _owns_host_kv=lambda s: True
    )

    pages, tokens = reservations["a"]
    configured = compute_prefill_host_reservation(
        prompt_length=seq.prompt_length,
        kv_token_budget=seq.kv_token_budget,
        page_size=seq.PAGE_SIZE,
        chunk_size=CHUNK_TOKENS,
        initial_gpu_page_buffer=CONFIGURED_INITIAL,
    )
    stale = compute_prefill_host_reservation(
        prompt_length=seq.prompt_length,
        kv_token_budget=seq.kv_token_budget,
        page_size=seq.PAGE_SIZE,
        chunk_size=CHUNK_TOKENS,
        initial_gpu_page_buffer=DEFAULTS["initial_gpu_page_buffer"],
    )
    # The two buffer sizes are distinguishable on this sequence, and the
    # engine computed with the CONFIGURED one, read at use time.
    assert configured != stale
    assert (pages, tokens) == configured
    # The host reservation must equal the sequence's own initial-chunk formula,
    # which reads the reconfigured global ...
    assert pages == seq.get_host_pages_for_initial_chunk(CHUNK_TOKENS)
    # ... and cover the first GPU load after prefill (prompt + 1 token).
    seq.current_context_length = seq.prompt_length + 1
    assert pages >= seq.get_gpu_pages_for_initial_load()
    assert owner_requests == [("a", tokens)]


def test_prefill_selection_request_uses_the_configured_initial_buffer():
    # prefill_selection was imported at module scope, before this
    # reconfiguration; the request must still carry the configured value.
    configure_page_buffers(
        initial_gpu_page_buffer=CONFIGURED_INITIAL,
        extension_gpu_page_buffer=4,
        decision_frequency_pages=2,
    )
    seq = _sequence()

    request = prefill_selection._make_prefill_selection_request(
        None,  # ctx: every read is resolved from the owners passed below
        ["a"],
        # This test is about the page-buffer constant reaching the snapshot,
        # not about shared-prefix credit: report no shared segment so every
        # candidate keeps its standalone reservation.
        {},
        [1 << 20],
        num_nodes=1,
        chunk_size=CHUNK_TOKENS,
        # 方案甲: a stateless deployment has no per-sequence KDA record pages.
        kda_record_pages=0,
        rank_ctx=make_rank_context(rank=0, world_size=8, local_world_size=8),
        pool=SimpleNamespace(get_sequence=lambda uuid: seq),
        prefix_reuse=PrefixReuseState(rank=0, world_size=8),
    )

    assert request.initial_gpu_page_buffer == CONFIGURED_INITIAL
    assert sequence_module.INITIAL_GPU_PAGE_BUFFER == CONFIGURED_INITIAL
