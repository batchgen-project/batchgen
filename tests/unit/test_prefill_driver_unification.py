"""Step 4 of the three-step extraction: one prefill model loop.

The prepacked driver (``PrefillEngine.prefill_prepacked``) and the pooled
driver (``PrefillEngine._prefill_prepacked_pool``) drive the one
``PrefillEngine._prefill_model_pass`` directly on ``self``; the drivers keep
batch assembly, model-state binding, token selection, trace emission and
metrics.

CPU-only: the REAL ``batchgen.worker.prefill_engine.PrefillEngine`` is
imported directly (the tests/unit conftest stubs Triton and the native
loader); no AST compilation, no native call ever runs.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from batchgen.worker.prefill_engine import PrefillEngine
from batchgen.worker.rank_context import RankContext

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "batchgen" / "worker" / "prefill_engine.py"
ENGINE_SOURCE = ENGINE.read_text()
ENGINE_TREE = ast.parse(ENGINE_SOURCE)
KIMI_MODEL = (
    ROOT / "batchgen" / "models" / "moonshotai" / "kimi_linear" / "model.py"
)


def _engine_functions():
    klass = next(
        node
        for node in ENGINE_TREE.body
        if isinstance(node, ast.ClassDef) and node.name == "PrefillEngine"
    )
    return {
        node.name: node
        for node in klass.body
        if isinstance(node, ast.FunctionDef)
    }


def _calls_of(node, attr):
    return [
        n
        for n in ast.walk(node)
        if isinstance(n, ast.Call)
        and (
            (isinstance(n.func, ast.Attribute) and n.func.attr == attr)
            or (isinstance(n.func, ast.Name) and n.func.id == attr)
        )
    ]


# --------------------------------------------------------------------------- #
#  (1) the pass is the only prefill model loop; each driver drives it once
# --------------------------------------------------------------------------- #


def test_the_model_pass_is_the_only_decoder_layer_driver():
    drivers = {
        name: [
            n
            for n in ast.walk(fn)
            if isinstance(n, ast.Call) and ast.unparse(n.func) == "decoder_layer"
        ]
        for name, fn in _engine_functions().items()
    }
    with_layers = sorted(name for name, calls in drivers.items() if calls)
    assert with_layers == ["_run_prefill_model_pass"]
    assert len(_calls_of(_engine_functions()["_prefill_model_pass"], "_run_prefill_model_pass")) == 1
    assert len(drivers["_run_prefill_model_pass"]) == 2


@pytest.mark.parametrize("driver", ["prefill_prepacked", "_prefill_prepacked_pool"])
def test_each_driver_calls_the_pass_exactly_once_and_keeps_no_epilogue(driver):
    fn = _engine_functions()[driver]
    assert len(_calls_of(fn, "_prefill_model_pass")) == 1
    assert not _calls_of(fn, "embed_tokens")
    assert not _calls_of(fn, "norm")
    assert not _calls_of(fn, "_apply_output_attn_res")
    assert not [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Attribute) and n.attr == "lm_head"
    ]
    assert _calls_of(fn, "_select_prefill_tokens")
    assert _calls_of(_engine_functions()["_select_prefill_tokens"], "_select_tokens")


def test_the_drivers_hand_the_pass_their_own_seams():
    functions = _engine_functions()
    prepacked = _calls_of(functions["prefill_prepacked"], "_prefill_model_pass")[0]
    pool = _calls_of(functions["_prefill_prepacked_pool"], "_prefill_model_pass")[0]
    prepacked_kwargs = {kw.arg: ast.unparse(kw.value) for kw in prepacked.keywords}
    pool_kwargs = {kw.arg: ast.unparse(kw.value) for kw in pool.keywords}

    assert prepacked_kwargs == {
        None: "capture_kwargs",
        "lmhead_fp32": "_lmhead_fp32",
        "trace": "unpooled_trace",
        "layer_probe": "_memprof_probe",
    }
    assert pool_kwargs == {
        None: "capture_kwargs",
        "lmhead_fp32": "False",
        "trace": "epilogue_trace",
    }
    assert isinstance(pool.func, ast.Attribute) and ast.unparse(pool.func) == "self._prefill_model_pass"
    assert [ast.unparse(arg) for arg in pool.args] == [
        "rows.input_ids",
        "rows.tail_rows if rows.tail_wave_indices else None",
    ]
    assert isinstance(prepacked.func, ast.Attribute) and ast.unparse(prepacked.func) == "self._prefill_model_pass"
    assert [ast.unparse(arg) for arg in prepacked.args] == [
        "batch_input_ids_flat.to(device, dtype=torch.int64)",
        "last_token_indices",
    ]
    for fn in (functions["prefill_prepacked"], functions["_prefill_prepacked_pool"]):
        assert not [
            n
            for n in ast.walk(fn)
            if isinstance(n, ast.Name) and n.id == "PrefillModelPassContext"
        ]


# --------------------------------------------------------------------------- #
#  (2) runtime oracles on the real pass (real PrefillEngine import, CPU)
# --------------------------------------------------------------------------- #


class _Layer:
    """A decoder layer fake that records its calls and shifts the hidden."""

    def __init__(self, delta, events, name, attn_res=False):
        self.delta = delta
        self.events = events
        self.name = name
        self.attn_res = attn_res

    def __call__(self, hidden_states, **kwargs):
        self.events.append((self.name, dict(kwargs)))
        out = hidden_states + self.delta
        if self.attn_res:
            return out, kwargs["block_residual"]
        return (out,)


def _fake_engine(
    *,
    events,
    num_tokens=6,
    hidden=8,
    vocab=16,
    attn_res=False,
    gather=None,
):
    torch.manual_seed(0)
    embedding = nn.Embedding(vocab, hidden)
    lm_weight = torch.randn(vocab, hidden)

    inner = SimpleNamespace(
        embed_tokens=lambda ids: (
            events.append(("embed", ids)),
            embedding(ids),
        )[1],
        layers=[
            _Layer(1.0, events, "layer0", attn_res),
            _Layer(2.0, events, "layer1", attn_res),
        ],
        norm=lambda x: (events.append(("norm", x.shape)), x * 0.5)[1],
    )
    if attn_res:
        inner.use_attn_residuals = True
        residual = object()
        inner._new_block_residual = lambda hidden_states: (
            events.append(("seed", hidden_states.shape)),
            residual,
        )[1]
        inner._apply_output_attn_res = lambda flat, block_residual: (
            events.append(("mix", block_residual)),
            flat * 2.0,
        )[1]
        inner._release_block_residual = lambda: events.append(("release",))

    manager = SimpleNamespace()
    if gather is not None:
        manager.gather_prefill_last_token_hidden = gather

    engine = PrefillEngine(
        model=SimpleNamespace(model=inner, lm_head=SimpleNamespace(weight=lm_weight)),
        parallel_manager=manager,
        rank_ctx=RankContext(
            rank=0, world_size=1, local_rank=0, local_world_size=1, decode_group_size=1
        ),
    )
    engine._record_unsharded_epilogue_gather = (
        lambda trace, selected, *, num_global_rows: events.append(
            ("unsharded_record", trace, selected, num_global_rows)
        )
    )
    engine._embedding = embedding
    engine._lm_weight = lm_weight
    engine._ids = torch.arange(num_tokens, dtype=torch.int64) % vocab
    return engine


def test_the_pass_reproduces_the_pre_change_plain_epilogue():
    events = []
    engine = _fake_engine(events=events)
    tail_rows = torch.tensor([2, 5])
    logits = engine._prefill_model_pass(engine._ids, tail_rows, lmhead_fp32=False)

    hidden = engine._embedding(engine._ids).unsqueeze(0) + 3.0
    expected = torch.nn.functional.linear(
        (hidden[:, tail_rows, :] * 0.5)[0], engine._lm_weight, None
    ).float()
    assert torch.equal(logits, expected)
    assert [event[0] for event in events] == ["embed", "layer0", "layer1", "norm"]
    for name, kwargs in [event for event in events if event[0].startswith("layer")]:
        assert kwargs == {
            "attention_mask": None,
            "position_ids": None,
            "past_key_value": None,
            "output_attentions": False,
            "use_cache": False,
        }
    assert events[-1] == ("norm", torch.Size([1, 2, 8]))


def test_the_pass_keeps_the_depth_mix_then_norm_order_and_releases_once():
    events = []
    engine = _fake_engine(events=events, attn_res=True)
    tail_rows = torch.tensor([0, 4])
    logits = engine._prefill_model_pass(engine._ids, tail_rows, lmhead_fp32=False)
    assert logits is not None

    names = [event[0] for event in events]
    assert names == [
        "embed",
        "seed",
        "layer0",
        "layer1",
        "mix",
        "release",
        "norm",
    ]
    mix = next(event for event in events if event[0] == "mix")
    layer_kwargs = [event[1] for event in events if event[0] == "layer0"]
    assert layer_kwargs[0]["block_residual"] is mix[1]


def test_a_segments_only_chunk_runs_every_layer_and_returns_none():
    events = []
    engine = _fake_engine(events=events, attn_res=True)
    out = engine._prefill_model_pass(engine._ids, None, lmhead_fp32=False)

    assert out is None
    names = [event[0] for event in events]
    assert names == ["embed", "seed", "layer0", "layer1", "release"]


def test_the_sharded_manager_gets_the_normed_full_hidden_and_the_trace():
    gather_calls = []

    def gather(hidden_states, tail_rows, num_global_rows, **kwargs):
        gather_calls.append((hidden_states, tail_rows, num_global_rows, kwargs))
        return hidden_states[0, tail_rows, :]

    events = []
    engine = _fake_engine(events=events, gather=gather)
    tail_rows = torch.tensor([1, 3])
    trace = object()
    engine._prefill_model_pass(engine._ids, tail_rows, lmhead_fp32=False, trace=trace)

    (hidden_states, rows, num_global_rows, kwargs), = gather_calls
    assert ("norm", torch.Size([1, 6, 8])) in events
    assert hidden_states.shape == (1, 6, 8)
    assert rows is tail_rows and num_global_rows == 6
    assert kwargs == {"trace": trace}
    assert not [event for event in events if event[0] == "unsharded_record"]

    gather_calls.clear()
    engine._prefill_model_pass(engine._ids, tail_rows, lmhead_fp32=False, trace=None)
    assert gather_calls[0][3] == {}


def test_the_unsharded_record_goes_through_the_asserted_helper_only():
    events = []
    engine = _fake_engine(events=events)
    tail_rows = torch.tensor([2, 5])
    trace = object()
    logits = engine._prefill_model_pass(
        engine._ids, tail_rows, lmhead_fp32=False, trace=trace
    )
    assert logits is not None
    records = [event for event in events if event[0] == "unsharded_record"]
    assert len(records) == 1
    _, seen_trace, selected, num_global_rows = records[0]
    assert seen_trace is trace
    assert selected.shape == (2, 8)
    assert num_global_rows == 6

    events.clear()
    engine._prefill_model_pass(engine._ids, tail_rows, lmhead_fp32=False, trace=None)
    assert not [event for event in events if event[0] == "unsharded_record"]


def test_the_fp32_debug_arm_matches_the_retired_unpooled_branch():
    events = []
    engine = _fake_engine(events=events)
    tail_rows = torch.tensor([0])
    fp32 = engine._prefill_model_pass(engine._ids, tail_rows, lmhead_fp32=True)
    default = engine._prefill_model_pass(engine._ids, tail_rows, lmhead_fp32=False)

    hidden = engine._embedding(engine._ids).unsqueeze(0) + 3.0
    last = (hidden[:, tail_rows, :] * 0.5)[0]
    assert torch.equal(
        fp32,
        torch.nn.functional.linear(last.float(), engine._lm_weight.float(), None),
    )
    assert torch.equal(
        default,
        torch.nn.functional.linear(last, engine._lm_weight, None).float(),
    )


def test_the_vocab_parallel_head_is_driven_through_its_forward():
    events = []
    engine = _fake_engine(events=events)
    head_calls = []
    gathered = torch.randn(2, 16, dtype=torch.float64)
    engine._model.lm_head = SimpleNamespace(
        tp_size=8,
        forward=lambda last: (head_calls.append(last), gathered)[1],
    )
    logits = engine._prefill_model_pass(
        engine._ids, torch.tensor([2, 5]), lmhead_fp32=False
    )
    assert len(head_calls) == 1
    assert torch.equal(logits, gathered.float())


def test_the_layer_probe_observes_every_layer_in_order():
    events = []
    engine = _fake_engine(events=events, attn_res=True)
    seen = []
    engine._prefill_model_pass(
        engine._ids,
        torch.tensor([1]),
        lmhead_fp32=False,
        layer_probe=lambda layer_idx, decoder_layer, block_residual: seen.append(
            (layer_idx, decoder_layer.name)
        ),
    )
    assert seen == [(0, "layer0"), (1, "layer1")]


# --------------------------------------------------------------------------- #
#  (3) the one respelling has a bitwise oracle: RMSNorm is row-independent
# --------------------------------------------------------------------------- #


def _lift_kimi_rmsnorm():
    tree = ast.parse(KIMI_MODEL.read_text())
    node = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "KimiRMSNorm"
    )
    module = ast.Module(body=[node], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {"torch": torch, "nn": nn}
    exec(compile(module, str(KIMI_MODEL), "exec"), namespace)  # noqa: S102
    return namespace["KimiRMSNorm"]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_norming_the_gathered_rows_equals_gathering_the_normed_rows(dtype):
    norm = _lift_kimi_rmsnorm()(hidden_size=32).to(dtype)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(32))
    torch.manual_seed(7)
    full = torch.randn(1, 64, 32).to(dtype)
    rows = torch.tensor([0, 3, 17, 63])
    with torch.no_grad():
        assert torch.equal(norm(full)[:, rows, :], norm(full[:, rows, :]))


# --------------------------------------------------------------------------- #
#  (4) PrefillEngine._prefill_model_pass takes direct args (no ferry context)
# --------------------------------------------------------------------------- #


def test_the_engine_model_pass_takes_direct_inputs_without_context_or_worker():
    fn = _engine_functions()["_prefill_model_pass"]
    assert [a.arg for a in fn.args.args] == ["self", "input_ids", "tail_rows"]
    assert [a.arg for a in fn.args.kwonlyargs] == [
        "capture_spec_prefill", "lmhead_fp32", "trace", "layer_probe", "capture_rows",
    ]
    assert _calls_of(_engine_functions()["_run_prefill_model_pass"], "_record_unsharded_epilogue_gather")
