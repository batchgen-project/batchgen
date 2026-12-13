"""Pooled members release their cross-wave hits; declined waves keep theirs.

A pooled member's chain is recomputed in-wave, so its lookup hit is released
and its state restarts at the chain end. A wave the pool declines (no budget
yet, pool under the scratch bound, nothing shared) keeps every lookup hit:
the merged attach-and-suffix path materializes hits natively.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

from batchgen.prefix_reuse.prefill import PrefixCacheSequenceState
from batchgen.worker.prefill_engine import PrefillEngine
from batchgen.worker.prefix_reuse_state import PrefixReuseState
from batchgen.worker.rank_context import RankContext

WORKER = Path(__file__).resolve().parents[2] / "batchgen" / "worker" / "engine" / "batchgen_worker.py"
ENGINE = Path(__file__).resolve().parents[2] / "batchgen" / "worker" / "prefill_engine.py"


def _method(name):
    source = ENGINE if name in {"_replace_prefix_lookup_hits", "_plan_prefill_pool_wave"} else WORKER
    tree = ast.parse(source.read_text())
    class_name = "PrefillEngine" if source == ENGINE else "BatchGenWorker"
    return next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _calls(node, name):
    """Every call of ``name``, under either spelling.

    D7.4 made the wave planner take its collaborators as keyword-only
    callables, so the release it used to reach as ``self._replace_prefix
    _lookup_hits(...)`` is now the bare parameter of that name. Both spellings
    are the same call to the worker's method of that name, so both count --
    which keeps this test's claim (the pooled return releases hits exactly
    once, the three declines release nothing) intact rather than weakening it.
    """
    return [
        call for call in ast.walk(node)
        if isinstance(call, ast.Call)
        and (
            (isinstance(call.func, ast.Attribute) and call.func.attr == name)
            or (isinstance(call.func, ast.Name) and call.func.id == name)
        )
    ]


def test_hits_are_released_and_prompts_start_at_their_chain_end():
    released = []
    prefix_reuse = PrefixReuseState()
    prefix_reuse.update_prefix_cache_state(
        coordinator=SimpleNamespace(release_attachment=released.append)
    )
    engine = PrefillEngine(
        prefix_reuse=prefix_reuse,
        rank_ctx=RankContext(
            rank=0, world_size=1, local_rank=0, local_world_size=1, decode_group_size=1
        ),
    )
    seqs = [SimpleNamespace(global_idx=3), SimpleNamespace(global_idx=5)]
    states = {
        3: PrefixCacheSequenceState(
            lookup_result=SimpleNamespace(attachment_handle=7),
            attached_tokens=128,
            compute_cached_tokens=128,
        ),
        5: PrefixCacheSequenceState(
            lookup_result=None, attached_tokens=0, compute_cached_tokens=0
        ),
    }
    engine._replace_prefix_lookup_hits(seqs, states, [0, 64])
    assert released == [7]
    assert states[3].lookup_result is None
    assert states[3].compute_cached_tokens == 0 and states[3].shared_page_ids == ()
    assert states[5].attached_tokens == 64 and states[5].compute_cached_tokens == 64
    assert prefix_reuse.prefix_sequence_states == states


def test_declined_waves_keep_their_hits_and_pooled_waves_release_them():
    plan = _method("_plan_prefill_pool_wave")
    declines = 0
    for block in ast.walk(plan):
        body = getattr(block, "body", None)
        if not isinstance(body, list):
            continue
        for index, stmt in enumerate(body):
            if isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Constant) \
                    and stmt.value.value is None:
                declines += 1
                assert not any(
                    _calls(prior, "_replace_prefix_lookup_hits") for prior in body[:index]
                ), f"return None at line {stmt.lineno} must keep its lookup hits"
    # no budget yet / pool under scratch bound / nothing shared or no
    # state slots
    assert declines == 3
    # The pooled return releases hits exactly once, per chain end.
    assert len(_calls(plan, "_replace_prefix_lookup_hits")) == 1
    # Planning is CPU-only: the GPU pool is built in the prefill phase.
    assert not any(
        isinstance(node, ast.Attribute) and node.attr in
        ("mem_get_info", "empty_cache", "synchronize")
        for node in ast.walk(plan)
    )
    # Re-entries after eviction are planned, not sent to the existing path.
    assert not any(
        isinstance(node, ast.Attribute) and node.attr == "total_decoded_before_eviction"
        for node in ast.walk(plan)
    )
