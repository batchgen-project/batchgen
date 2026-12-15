"""``debug_state.glm5_lmhead_fp32``: a batch flag, never an env guard.

The FP32 cast of the unpooled prefill lm_head matmul used to be opted into
with ``BATCHGEN_GLM5_LMHEAD_FP32=1``. An env var is fixed for the server's
lifetime, so toggling the cast cost a cold restart; the behavior now rides the
batch-level ``batchgen_debug`` seam, like ``k3_prefill_profile`` beside it.

The branch sits inside ``prefill_prepacked``'s micro-batch loop and cannot be
compiled in isolation, so it is pinned structurally against the module's own
AST -- the technique ``test_pool_probe_debug_seam.py`` uses for the call sites
inside the two prefill loops.
"""

from __future__ import annotations

import ast
from pathlib import Path

WORKER = Path(__file__).resolve().parents[2] / "batchgen" / "worker" / "engine" / "batchgen_worker.py"
SOURCE = WORKER.read_text()
TREE = ast.parse(SOURCE)
ENGINE = (
    Path(__file__).resolve().parents[2] / "batchgen" / "worker" / "prefill_engine.py"
)
ENGINE_SOURCE = ENGINE.read_text()
ENGINE_TREE = ast.parse(ENGINE_SOURCE)

FLAG = "glm5_lmhead_fp32"
LOCAL = "_lmhead_fp32"


def _method(name: str) -> ast.FunctionDef:
    return next(
        node for node in ast.walk(ENGINE_TREE)
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def test_the_flag_is_read_once_per_prefill_from_the_batch_debug_dict():
    """One read, in the function body -- not once per micro-batch."""

    body_assigns = [
        node for node in _method("prefill_prepacked").body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == LOCAL
    ]
    assert len(body_assigns) == 1, body_assigns
    # Phase E2-a: the flag key comes from the active model's parallel manager
    # via ``_prefill_lmhead_fp32_debug_key`` instead of a GLM-5 literal on the
    # worker. The invariant -- ONE read, in the function body, before the
    # micro-batch loop -- is unchanged.
    key_reads = [
        node for node in _method("prefill_prepacked").body
        if isinstance(node, ast.Assign)
        and ast.unparse(node) == "_lmhead_fp32_key = self._prefill_lmhead_fp32_debug_key()"
    ]
    assert len(key_reads) == 1
    assert key_reads[0].lineno < body_assigns[0].lineno
    assert "self._debug_flag_enabled(prefill_debug.get(_lmhead_fp32_key))" in ast.unparse(
        body_assigns[0].value
    )
    glm5_psm = (
        Path(__file__).resolve().parents[2]
        / "batchgen"
        / "models"
        / "glm"
        / "glm5"
        / "Parallel_Strategy_Manager.py"
    )
    glm5_tree = ast.parse(glm5_psm.read_text())
    helper = next(
        node for node in ast.walk(glm5_tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "prefill_lmhead_fp32_debug_key"
    )
    assert ast.unparse(helper.body[-1]) == f"return '{FLAG}'"

    all_assigns = [
        node for node in ast.walk(_method("prefill_prepacked"))
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == LOCAL
            for target in node.targets
        )
    ]
    assert len(all_assigns) == 1, all_assigns


def test_the_fp32_cast_branches_on_the_passed_flag_in_the_one_model_pass():
    """The lm_head epilogue lives once, in ``_run_prefill_model_pass``;
    the cast branches on its ``lmhead_fp32`` parameter."""

    wrapper = _method("_prefill_model_pass")
    assert "lmhead_fp32" in {arg.arg for arg in wrapper.args.kwonlyargs}
    calls = [
        node for node in ast.walk(wrapper)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "self._run_prefill_model_pass"
    ]
    assert len(calls) == 1
    assert {kw.arg: ast.unparse(kw.value) for kw in calls[0].keywords}["lmhead_fp32"] == "lmhead_fp32"
    model_pass = _method("_run_prefill_model_pass")
    params = [arg.arg for arg in (
        model_pass.args.args + model_pass.args.kwonlyargs
    )]
    assert "lmhead_fp32" in params
    branches = [
        node for node in ast.walk(model_pass)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "lmhead_fp32"
    ]
    assert len(branches) == 1, branches
    # The branch it guards is the FP32-cast matmul, not something else.
    assert ".float()" in ast.unparse(branches[0].body[0])
    # No second lm_head epilogue survives in either driver.
    for driver in ("prefill_prepacked", "_prefill_prepacked_pool"):
        assert not [
            node for node in ast.walk(_method(driver))
            if isinstance(node, ast.Attribute) and node.attr == "lm_head"
        ], driver


def test_the_unpooled_driver_hands_its_read_to_the_pass_and_the_pool_keeps_false():
    """Behaviour-preserving step 4: the unpooled driver passes its one read
    of the flag into the pass; the pooled wave has never honored the key and
    keeps passing False (kept, reported -- not resolved here)."""

    expected = {"prefill_prepacked": LOCAL, "_prefill_prepacked_pool": "False"}
    for driver, value in expected.items():
        # D7.5 converted the pass and the pooled driver, D7.6 the unpooled
        # one, so both now reach it as a keyword-only collaborator -- a bare
        # ``Name`` callee. The flag each hands over is the claim here, not the
        # route, so the match still accepts either spelling.
        calls = [
            node for node in ast.walk(_method(driver))
            if isinstance(node, ast.Call)
            and (
                (isinstance(node.func, ast.Attribute)
                 and node.func.attr == "_prefill_model_pass")
                or (isinstance(node.func, ast.Name)
                    and node.func.id == "_prefill_model_pass")
            )
        ]
        assert len(calls) == 1, driver
        kwargs = {kw.arg: ast.unparse(kw.value) for kw in calls[0].keywords}
        assert kwargs.get("lmhead_fp32") == value, (driver, kwargs)


def test_no_lmhead_env_guard_survives_in_the_worker():
    """§1.3: debug behavior expressible as a batch flag carries no env var."""

    assert "BATCHGEN_GLM5_LMHEAD_FP32" not in SOURCE
    assert "BATCHGEN_GLM5_LMHEAD_FP32" not in ENGINE_SOURCE


def test_the_flag_key_is_spelled_once_and_only_in_that_read():
    # Phase E2-a: the GLM-5 debug key string lives on GLM5ParallelStrategyManager,
    # never as a literal in batchgen_worker.py or prefill_engine.py.
    assert not [
        node for node in ast.walk(TREE)
        if isinstance(node, ast.Constant) and node.value == FLAG
    ]
    assert not [
        node for node in ast.walk(ENGINE_TREE)
        if isinstance(node, ast.Constant) and node.value == FLAG
    ]
