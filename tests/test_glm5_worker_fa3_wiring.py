"""CPU contract tests for the worker side of the GLM-5 direct-index FA3 graph.

The worker cannot be imported on a CPU dev box (Triton/FA3/DeepGEMM), so these
tests parse ``batchgen_worker.py`` instead. They pin:

* the budget-based ``all_short`` graph-lifetime decision and its wiring into
  both DSA segment constructors;
* the ``all_short_exceeded`` eager return in ``_glm5_whole_graph_path_state``;
* the removal of the dead FlashMLA scheduler metadata from the whole graph
  chain (worker, whole-model / decoder-layer segments, adapter, reuse
  segment, and the full-DSA segment class).

``_glm5_dsa_graph_required_tokens`` is additionally exercised as a unit by
compiling its AST against stub globals and calling it with a stub ``self``.
"""

import ast
import pathlib
import types

import pytest

from batchgen.sequence import SequenceStatus


_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_WORKER_SRC = _REPO_ROOT / "batchgen/batchgen_worker.py"
# The decode loop (and its inline whole-graph replay gate) lives in the
# decode engine since the S4b extraction.
_DECODE_ENGINE_SRC = _REPO_ROOT / "batchgen/worker/decode_engine.py"
_GLM5_DIR = _REPO_ROOT / "batchgen/models/glm/glm5"
_SEGMENTS_SRC = _GLM5_DIR / "cuda_graph_segments.py"

# Files in which the FlashMLA graph metadata must be gone entirely.
_FLASHMLA_FREE_FILES = (
    _WORKER_SRC,
    _GLM5_DIR / "whole_model_cuda_graph_segments.py",
    _GLM5_DIR / "layer_cuda_graph_segments.py",
    _GLM5_DIR / "cuda_graph_adapter.py",
    _GLM5_DIR / "reuse_topk_segment.py",
)


def _tree(path: pathlib.Path) -> ast.Module:
    return ast.parse(path.read_text())


def _class(tree: ast.Module, name: str) -> ast.ClassDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"no top-level class `{name}`")


def _method(cls: ast.ClassDef, name: str) -> ast.FunctionDef:
    for stmt in cls.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == name:
            return stmt
    raise AssertionError(f"no `{cls.name}.{name}`")


def _calls_to(node: ast.AST, callee: str) -> list[ast.Call]:
    return [
        sub
        for sub in ast.walk(node)
        if isinstance(sub, ast.Call) and ast.unparse(sub.func) == callee
    ]


def _kwargs(call: ast.Call) -> dict[str, str]:
    return {kw.arg: ast.unparse(kw.value) for kw in call.keywords if kw.arg}


def _functions_calling_attr(path: pathlib.Path, attr: str) -> list:
    """Every function in ``path`` that calls ``<something>.<attr>(...)``.

    The attribute's own def (the callee) is excluded, so the result is the
    set of call-site owners, wherever the decode round currently lives.
    """
    owners = []
    for fn in ast.walk(_tree(path)):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if fn.name == attr:
            continue
        if any(
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr == attr
            for sub in ast.walk(fn)
        ):
            owners.append(fn)
    return owners


# --------------------------------------------------------------------------- #
# all_short decision + constructor wiring
# --------------------------------------------------------------------------- #

def test_required_tokens_helper_signature():
    fn = next(n for n in ast.walk(ast.parse((pathlib.Path(__file__).resolve().parents[1] / "batchgen/models/glm/glm5/triton_prewarm.py").read_text())) if isinstance(n, ast.FunctionDef) and n.name == "glm5_dsa_graph_required_tokens")
    assert [a.arg for a in fn.args.args] == ["worker", "active_sequence_ids"]
    assert [a.arg for a in fn.args.kwonlyargs] == ["page_size"]


def _glm5_adapter_prepare_capture() -> ast.FunctionDef:
    adapter_path = _REPO_ROOT / "batchgen/models/glm/glm5/cuda_graph_adapter.py"
    return _method(_class(_tree(adapter_path), "Glm5CudaGraphAdapter"), "prepare_capture")


def test_build_block_derives_all_short_from_required_tokens():
    build = _glm5_adapter_prepare_capture()
    src = ast.unparse(build)

    (required_call,) = _calls_to(build, "setup_ctx.required_tokens_fn")
    assert [ast.unparse(a) for a in required_call.args] == [
        "active_sequence_ids",
        "primary_page_size",
    ]

    assert "required_seqlen =" in src
    # index_topk must come from the live indexer module (the value the
    # scoring kernels use), never from model_config: a local-checkpoint
    # config may not carry the field.
    assert "index_topk_cfg = int(getattr(first_indexer, 'index_topk', 0) or 0)" in src
    assert "self._index_topk = index_topk_cfg" in src
    assert "model_config, 'index_topk'" not in src
    # ONE general graph lifetime (POIS 2026-10-13): the lifetime is no longer
    # derived per batch from required_seqlen vs index_topk. That derivation
    # made the decode graphs length-dependent, so a batch that outgrew
    # index_topk forced a recapture or an eager fallback — which is why the
    # default path recaptured every bucket on each phase switch. required_seqlen
    # and index_topk are still computed, for the capacity check and the log.
    assert "all_short = False" in src
    assert (
        "all_short = bool(index_topk_cfg) and required_seqlen <= index_topk_cfg"
        not in src
    )
    assert "self._all_short = all_short" in src
    # graph_max_seqlen keeps the capacity-based sizing.
    assert "graph_max_seqlen = int(capacity_seqlen)" in src


@pytest.mark.parametrize("ctor", ["Glm5FullDsaAttnSegment", "Glm5ReuseTopkAttnSegment"])
def test_both_segment_constructors_receive_all_short(ctor):
    build = _glm5_adapter_prepare_capture()
    calls = _calls_to(build, ctor)
    assert len(calls) == 1, ctor
    assert _kwargs(calls[0]).get("all_short") == "all_short"


def test_all_short_flag_is_reset_with_the_whole_model_segment():
    # Phase E2-c: _all_short is owned by Glm5CudaGraphAdapter and reset in
    # on_capture_oom, release_all, and release_context — which are called from
    # capture-OOM rollback, stale-graph release, and model unload.
    adapter_src = (
        _REPO_ROOT / "batchgen/models/glm/glm5/cuda_graph_adapter.py"
    ).read_text()
    adapter_tree = ast.parse(adapter_src)
    cls = _class(adapter_tree, "Glm5CudaGraphAdapter")
    for method_name in ("on_capture_oom", "release_all", "release_context"):
        fn = next(
            n for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name == method_name
        )
        fn_src = ast.unparse(fn)
        assert "self._all_short = False" in fn_src, method_name
        assert "self._index_topk = 0" in fn_src, method_name


# --------------------------------------------------------------------------- #
# Path state: an all_short graph must not serve rows past index_topk
# --------------------------------------------------------------------------- #

def test_whole_graph_path_state_has_all_short_exceeded_eager_return():
    adapter_tree = ast.parse(
        (_REPO_ROOT / "batchgen/models/glm/glm5/cuda_graph_adapter.py").read_text()
    )
    cls = _class(adapter_tree, "Glm5CudaGraphAdapter")
    fn = next(
        n for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "eligibility"
    )
    returns = [ast.unparse(node.value) for node in ast.walk(fn) if isinstance(node, ast.Return)]
    assert any("all_short_exceeded" in r for r in returns), returns
    guard = next(
        node
        for node in ast.walk(fn)
        if isinstance(node, ast.If)
        and any(
            isinstance(s, ast.Return) and "all_short_exceeded" in ast.unparse(s)
            for s in node.body
        )
    )
    test_src = ast.unparse(guard.test)
    assert "self._all_short" in test_src
    assert "current_max_seqlen > index_topk_cfg" in test_src
    # The check runs after the captured-max_seqlen guard.
    order = [r for r in returns if "max_seqlen_exceeds_capture" in r or "all_short_exceeded" in r]
    assert len(order) == 2
    assert "max_seqlen_exceeds_capture" in order[0]
    assert "all_short_exceeded" in order[1]


# --------------------------------------------------------------------------- #
# Dead FlashMLA metadata is gone from the whole graph chain
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("path", _FLASHMLA_FREE_FILES, ids=lambda p: p.name)
def test_no_flashmla_token_in_graph_chain_file(path):
    hits = [
        f"{lineno}: {line.strip()}"
        for lineno, line in enumerate(path.read_text().splitlines(), start=1)
        if "flashmla" in line
    ]
    assert hits == []


def test_full_dsa_segment_class_has_no_flashmla():
    src = _SEGMENTS_SRC.read_text()
    cls = _class(ast.parse(src), "Glm5FullDsaAttnSegment")
    assert "flashmla" not in ast.get_source_segment(src, cls).lower()


def test_worker_replay_and_capture_inputs_carry_no_scheduler_metadata():
    adapter_tree = ast.parse(
        (_REPO_ROOT / "batchgen/models/glm/glm5/cuda_graph_adapter.py").read_text()
    )
    cls = _class(adapter_tree, "Glm5CudaGraphAdapter")
    for name in ("prepare_replay_inputs", "capture_inputs_for"):
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
        assert not _calls_to(fn, "prepare_sparse_flash_mla_decode_tensor_metadata"), name
        returned = [n.value for n in ast.walk(fn) if isinstance(n, ast.Return)]
        keys = {
            k.value
            for r in returned
            if isinstance(r, ast.Dict)
            for k in r.keys
            if isinstance(k, ast.Constant)
        }
        assert "num_valid_tokens" in keys, name
        assert not {k for k in keys if "flashmla" in k}, (name, keys)


# --------------------------------------------------------------------------- #
# _glm5_dsa_graph_required_tokens as a unit (AST-compiled against stubs)
# --------------------------------------------------------------------------- #

class _StubAttnWrapperBase:
    max_seqlen = 0


def _required_tokens_fn():
    from batchgen.models.glm.glm5.triton_prewarm import glm5_dsa_graph_required_tokens
    return glm5_dsa_graph_required_tokens


def _seq(gid: int, budget: int, status=SequenceStatus.IN_DECODE):
    return types.SimpleNamespace(global_idx=gid, kv_token_budget=budget, status=status)


def _stub_worker(global_batch, *, max_input=0, max_decoding=0, deployment_len=0):
    # max_input/max_decoding stand for the worker-wide Init values, i.e. the
    # first pool batch's; the deployment length is the bound admission clamps to.
    return types.SimpleNamespace(
        global_batch=global_batch,
        max_input_length=max_input,
        max_decoding_length=max_decoding,
        _deployment_context_bound_tokens=lambda: deployment_len,
    )


@pytest.fixture
def required_tokens(monkeypatch):
    monkeypatch.setattr(_StubAttnWrapperBase, "max_seqlen", 0)
    return _required_tokens_fn()


def test_required_tokens_is_page_aligned_max_budget(required_tokens):
    worker = _stub_worker([_seq(0, 1000), _seq(1, 3000)])
    assert required_tokens(worker, [0, 1], page_size=64) == 3008


def test_required_tokens_ignores_completed_sequences(required_tokens):
    worker = _stub_worker(
        [_seq(0, 1000), _seq(1, 9000, status=SequenceStatus.COMPLETED)]
    )
    assert required_tokens(worker, [0], page_size=64) == 1024


def test_required_tokens_falls_back_to_active_ids_when_all_completed(required_tokens):
    # Every sequence is COMPLETED (empty non-completed budget list): the
    # active-id lookup decides, ignoring ids that are not in the batch.
    worker = _stub_worker(
        [
            _seq(3, 500, status=SequenceStatus.COMPLETED),
            _seq(4, 2100, status=SequenceStatus.COMPLETED),
            _seq(5, 7000, status=SequenceStatus.COMPLETED),
        ]
    )
    assert required_tokens(worker, [3, 4, 99], page_size=64) == 2112


@pytest.mark.parametrize("first_batch", [(100, 200), (60000, 60000)])
def test_required_tokens_empty_batch_covers_the_deployment_bound(
    required_tokens, monkeypatch, first_batch
):
    # No live row: the graph must cover any row admission can still produce,
    # whatever the first pool batch's input/decode lengths were.
    monkeypatch.setattr(_StubAttnWrapperBase, "max_seqlen", 1500)
    max_input, max_decoding = first_batch
    worker = _stub_worker(
        [], max_input=max_input, max_decoding=max_decoding, deployment_len=8000
    )
    assert required_tokens(worker, [7, 8], page_size=64) == 8000


def test_required_tokens_no_batch_uses_the_deployment_bound(required_tokens):
    worker = _stub_worker(None, max_input=1000, max_decoding=1100, deployment_len=4097)
    assert required_tokens(worker, [], page_size=64) == 4160


def test_required_tokens_without_deployment_bound_raises(required_tokens):
    worker = _stub_worker(None, max_input=1000, max_decoding=1100)
    with pytest.raises(RuntimeError, match="deployment max_model_len"):
        required_tokens(worker, [], page_size=64)


def test_required_tokens_floor_is_one_page(required_tokens):
    worker = _stub_worker(None, deployment_len=1)
    assert required_tokens(worker, [], page_size=64) == 64


def test_inline_replay_gate_blocks_an_exceeded_all_short_graph():
    """Glm5CudaGraphAdapter.eligibility (the sole replay gate after E2-c) must
    refuse to replay an all_short capture once the longest context passes
    index_topk; under a required graph that surfaces as reason=all_short_exceeded."""
    adapter_src = (
        _REPO_ROOT / "batchgen/models/glm/glm5/cuda_graph_adapter.py"
    ).read_text()
    gate = adapter_src[adapter_src.index("def eligibility("):]
    gate = gate[: gate.index("def prepare_replay_inputs(")]
    assert "all_short_exceeded" in gate
    assert "self._all_short" in gate
    assert "self._index_topk" in gate


def test_admission_refuses_over_budget_rows_in_an_all_short_lifetime():
    """The decode-batch admission must reject budgets beyond index_topk while
    an all_short capture is live, identically on every rank, so no rank can
    diverge from the collective mid-replay."""
    # Location-agnostic: wherever the decode round's batch selection lives
    # (worker orchestrator or decode engine), the model-specific admission
    # guard must run in that same function, AFTER the selection.
    guard = "validate_decode_batch_admission"
    paths = [_WORKER_SRC] + sorted(
        (_REPO_ROOT / "batchgen/worker").rglob("*.py")
    )
    owners = [fn for path in paths for fn in _functions_calling_attr(path, guard)]
    assert len(owners) == 1, [fn.name for fn in owners]
    owner_src = ast.unparse(owners[0])
    assert owner_src.index("DecodeEntry().select(") < owner_src.index(
        f".{guard}("
    )
    adapter_src = (
        _REPO_ROOT / "batchgen/models/glm/glm5/cuda_graph_adapter.py"
    ).read_text()
    admit = adapter_src[adapter_src.index("def validate_decode_batch_admission("):]
    admit = admit[: admit.index("def needs_capture_for_batch(")]
    assert "self._all_short" in admit
    assert "kv_token_budget" in admit
    assert "raise RuntimeError" in admit


def test_guards_read_the_stored_index_topk():
    # Phase E2-c: _index_topk is owned by Glm5CudaGraphAdapter and read by
    # both validate_decode_batch_admission and eligibility.
    adapter_source = (
        _REPO_ROOT / "batchgen/models/glm/glm5/cuda_graph_adapter.py"
    ).read_text()
    assert adapter_source.count("self._index_topk") >= 5
    admit = adapter_source[adapter_source.index("def validate_decode_batch_admission("):]
    admit = admit[: admit.index("def needs_capture_for_batch(")]
    assert "self._index_topk" in admit
    elig = adapter_source[adapter_source.index("def eligibility("):]
    elig = elig[: elig.index("def prepare_replay_inputs(")]
    assert "self._index_topk" in elig
