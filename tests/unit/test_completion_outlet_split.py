"""CompletionOutlet owns text, notifications and output ordering.

KVCapacityEngine owns trajectory and local slot/index release. Check the
real methods to keep queue and tokenizer access out of the engine.
"""

import ast
import pathlib

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_WORKER = _ROOT / "batchgen" / "worker" / "engine" / "batchgen_worker.py"
_COMPLETION = _ROOT / "batchgen" / "worker" / "completion.py"
_ENGINE = _ROOT / "batchgen" / "worker" / "kv_capacity_engine.py"

# The engine methods this split introduced.
_ENGINE_METHODS = (
    "_release_completed_trajectory_slot",
    "_release_completed_slot_index",
)


def _class_method(path: pathlib.Path, class_name: str, name: str) -> ast.FunctionDef:
    tree = ast.parse(path.read_text(), filename=str(path))
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    return next(
        node
        for node in cls.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == name
    )


def test_engine_release_methods_never_touch_the_output_path():
    """The output path (queue, tokenizer) must not leak into the engine.

    The engine owns pure resource release; reading tokens, decoding text and
    putting the result belong to the completion outlet. Checked over the
    engine methods this split introduced: no reference to `_response_queue`,
    `tokenizer`, `_decode_tokens_to_string`, and no `.put(...)` call.
    """
    banned_attrs = {"_response_queue", "tokenizer", "_decode_tokens_to_string"}
    for name in _ENGINE_METHODS:
        method = _class_method(_ENGINE, "KVCapacityEngine", name)
        for node in ast.walk(method):
            if isinstance(node, ast.Attribute):
                assert node.attr not in banned_attrs, (name, node.attr)
            if isinstance(node, ast.Name):
                assert node.id not in banned_attrs, (name, node.id)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr != "put", name


def test_report_completion_runs_its_duties_in_the_original_order():
    """read -> notify tap store -> trajectory slot release -> capacity publish -> slot/index
    release -> prefix drain metric -> send, derived from the real source."""
    factory = _class_method(_WORKER, "BatchGenWorker", "_completion_outlet")
    (outlet,) = [
        node for node in ast.walk(factory)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "CompletionOutlet"
    ]
    (tap_store,) = [kw.value for kw in outlet.keywords if kw.arg == "tap_store"]
    assert ast.unparse(tap_store) == "self.spec_tap_store if self._spec_settings is not None else None"

    method = _class_method(_COMPLETION, "CompletionOutlet", "report_completion")
    ordered_calls = [
        node.func.attr
        for node in sorted(
            (
                node
                for node in ast.walk(method)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            ),
            key=lambda node: (node.lineno, node.col_offset),
        )
        if node.func.attr in {
            "get_sequence",
            "on_sequences_finished",
            "_release_completed_trajectory_slot",
            "publish_pool_capacity",
            "_release_completed_slot_index",
            "_maybe_emit_prefix_drain_metric",
            "put",
        }
    ]
    assert ordered_calls == [
        "get_sequence",
        "on_sequences_finished",
        "_release_completed_trajectory_slot",
        "publish_pool_capacity",
        "_release_completed_slot_index",
        "_maybe_emit_prefix_drain_metric",
        "put",
    ]
    # The unknown-uuid early return sits between the read and the releases,
    # so a missing row releases nothing and sends nothing.
    body = method.body[1:] if isinstance(method.body[0], ast.Expr) else method.body
    guard_index = next(
        index
        for index, statement in enumerate(body)
        if isinstance(statement, ast.If)
        and any(isinstance(node, ast.Return) for node in ast.walk(statement))
    )
    read_index = next(
        index
        for index, statement in enumerate(body)
        if any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get_sequence"
            for node in ast.walk(statement)
        )
    )
    release_index = next(
        index
        for index, statement in enumerate(body)
        if any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "_release_completed_trajectory_slot"
            for node in ast.walk(statement)
        )
    )
    assert read_index < guard_index < release_index
