"""CPU correctness and lifecycle tests for decoupled speculative algorithms."""

from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import nn

from batchgen.worker.engine.composition_root import (
    create_decode_step_executor,
    create_spec_algorithm,
    list_spec_algorithms,
)
from batchgen.contracts.decode_step import DecodeStepPlan
from batchgen.contracts.spec_algorithm import (
    SpecAlgorithm,
    SpecVerifyResult,
    UnsupportedSpecModelError,
)
from batchgen.speculative.algorithms.common import DecoderLayer, attend
from batchgen.speculative.algorithms.dflash import (
    DFlashBlockDrafter,
    DFlashConfig,
)
from batchgen.speculative.algorithms.draft_kv import DraftKVCacheStore
from batchgen.speculative.algorithms.eagle3 import Eagle3Config, Eagle3DraftHead
from batchgen.speculative.algorithms.mtp import (
    DflyTargetKV,
    HyV4DflyConfig,
    HyV4DflyHead,
    NativeMtpConfig,
    NativeMtpHead,
)
from batchgen.speculative.vanilla_adapter import (
    DecodeTensorState,
    StepEvents,
    StepView,
)

NAMES = ("eagle3", "dflash", "mtp", "dfly")
DEPTH = {"eagle3": 3, "dflash": 15, "mtp": 1, "dfly": 4}


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("GPU execution is forbidden in this suite")

    monkeypatch.setattr(torch.cuda, "init", forbidden)
    monkeypatch.setattr(torch.cuda, "synchronize", forbidden)
    monkeypatch.setattr(torch.Tensor, "cuda", forbidden)
    # Small correctness matrices, not a timing measurement.
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def config_for(name, **changes):
    args = dict(
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=23,
    )
    cls = {
        "eagle3": Eagle3Config,
        "dflash": DFlashConfig,
        "mtp": NativeMtpConfig,
        "dfly": HyV4DflyConfig,
    }[name]
    if name == "dfly":
        args.update(
            q_lora_rank=4,
            kv_lora_rank=4,
            qk_nope_head_dim=2,
            qk_rope_head_dim=2,
            v_head_dim=4,
            hidden_correction_intermediate_size=12,
        )
    args.update(changes)
    return cls(**args)


class EmbeddingCallable:
    """No .weight attribute: imitates a TP-aware global-ID embedding handle."""

    def __init__(self, cfg, dtype):
        self.table = torch.randn(cfg.vocab_size, cfg.hidden_size, dtype=dtype)
        self.calls = 0

    @property
    def weight(self):
        raise AttributeError("embedding weight access is forbidden")

    def __call__(self, ids):
        self.calls += 1
        return F.embedding(ids, self.table)


class HeadCallable:
    def __init__(self, cfg, dtype):
        self.matrix = torch.randn(cfg.vocab_size, cfg.hidden_size, dtype=dtype)
        self.calls = 0

    @property
    def weight(self):
        raise AttributeError("lm_head weight access is forbidden")

    def __call__(self, hidden):
        self.calls += 1
        return F.linear(hidden.float(), self.matrix.float())


class NativeDecoder(DecoderLayer):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.metadata_seen = []

    def forward(self, hidden, positions, *, context=None, metadata=None):
        self.metadata_seen.append(metadata)
        return super().forward(
            hidden, positions, context=context, metadata=metadata
        )


def build(
    name,
    *,
    cfg=None,
    dtype=torch.float32,
    sampling="greedy",
    state_transform=None,
):
    torch.manual_seed(314)
    cfg = config_for(name) if cfg is None else cfg
    engine = SimpleNamespace(
        model_name="test/target",
        has_linear_attention_state=False,
        dtype=dtype,
        device=torch.device("cpu"),
        target_embed_tokens=EmbeddingCallable(cfg, dtype),
        target_lm_head=HeadCallable(cfg, dtype),
    )
    if name == "eagle3":
        head = Eagle3DraftHead(cfg)
    elif name == "dflash":
        head = DFlashBlockDrafter(cfg)
    elif name == "mtp":
        engine.mtp_decoder = NativeDecoder(cfg).to(dtype=dtype)
        head = NativeMtpHead(cfg, engine.mtp_decoder)
    else:
        head = HyV4DflyHead(cfg)
        engine.context_calls = []
        # Read-only target context after target sparse selection.
        latent = torch.randn(3, cfg.kv_lora_rank, dtype=dtype)
        rope = torch.randn(3, cfg.qk_rope_head_dim, dtype=dtype)

        def target_kv(view, *, kv_layer, index_layer, query_positions):
            engine.context_calls.append((kv_layer, index_layer))
            b, width = query_positions.shape
            return DflyTargetKV(
                latent.expand(b, -1, -1),
                rope.expand(b, -1, -1),
                torch.ones(b, width, 3, dtype=torch.bool),
            )

        engine.target_kv_provider = target_kv
        # A non-uniform learned channel projection; averaging would fail tests.
        engine.target_hidden_reduce = lambda x: (
            (x.float() * torch.arange(1, cfg.hc_mult + 1)[None, :, None])
            .sum(1)
            .to(dtype)
        )
    head = head.to(dtype=dtype)
    if name == "dfly":
        for layer in head.layers:
            layer.self_attn.learnable_sink_param.data = (
                layer.self_attn.learnable_sink_param.data.float()
            )
    state = {k: v.clone() for k, v in head.state_dict().items()}
    if state_transform is not None:
        state = state_transform(state)
    algorithm = create_spec_algorithm(
        name, cfg=cfg, max_cache_tokens=64, sampling=sampling
    )
    algorithm.load(engine, None, {"state_dict": state})
    return algorithm, engine


def make_state(cfg, *, b=3, ctx=3, dtype=torch.float32, ids=None, epochs=None):
    ids = tuple(range(b)) if ids is None else ids
    epochs = tuple(range(100, 100 + b)) if epochs is None else epochs
    taps = {
        l: torch.arange(b * ctx * cfg.hidden_size, dtype=torch.float32)
        .reshape(b, ctx, cfg.hidden_size)
        .sin()
        .to(dtype)
        for l in cfg.hidden_state_layers
    }
    if getattr(cfg, "dfly_enable_ihc", False):
        taps = {
            l: x[:, :, None].expand(-1, -1, cfg.hc_mult, -1).clone()
            for l, x in taps.items()
        }
    return DecodeTensorState(
        ids,
        epochs,
        torch.full((b,), ctx, dtype=torch.int32),
        torch.full((b,), 40, dtype=torch.int32),
        torch.zeros(b, dtype=torch.bool),
        torch.full((b,), 2, dtype=torch.int64),
        taps,
    )


def make_view(state, k, step=0):
    b = len(state.batch_key)
    plan = DecodeStepPlan(
        step,
        k,
        k + 1,
        k + 1,
        state.batch_key,
        state.row_epochs,
        (40,) * b,
        (80,) * b,
        (80,) * b,
    )
    widths = torch.minimum(
        state.remaining_budget.to(torch.int64), torch.full((b,), k + 1)
    )
    widths = torch.where(state.row_finished_mask, 0, widths)
    return StepView(
        state, plan, widths, torch.arange(k + 1)[None] < widths[:, None]
    )


def prime(algorithm, state):
    width = next(iter(state.hidden_taps.values())).shape[1]
    view = SimpleNamespace(
        state=state,
        input_ids=torch.arange(width).expand(len(state.batch_key), -1),
    )
    algorithm.on_prefill(view, state.hidden_taps, state.last_tokens)
    return view


def verified(cfg, proposal, *, reject_at=None, dtype=torch.float32):
    b, k = proposal.tokens.shape
    targets = torch.cat(
        (proposal.tokens.clone(), torch.full((b, 1), 7, dtype=torch.int64)),
        dim=1,
    )
    if reject_at is not None:
        for row, index in enumerate(reject_at):
            if index < k:
                targets[row, index] = (targets[row, index] + 1) % cfg.vocab_size
    logits = F.one_hot(targets, cfg.vocab_size).float() * 10
    taps = {
        l: torch.arange(b * (k + 1) * cfg.hidden_size, dtype=torch.float32)
        .reshape(b, k + 1, cfg.hidden_size)
        .cos()
        .to(dtype)
        for l in cfg.hidden_state_layers
    }
    if getattr(cfg, "dfly_enable_ihc", False):
        taps = {
            l: x[:, :, None].expand(-1, -1, cfg.hc_mult, -1).clone()
            for l, x in taps.items()
        }
    return SpecVerifyResult(logits, taps)


class Event:
    def query(self):
        return True


def events(acc, flags):
    return StepEvents(
        Event(),
        Event(),
        lambda: (tuple(acc.counts.tolist()), tuple(flags.tolist())),
    )


def compact(state, permutation, *, batch_key, row_epochs):
    return replace(
        state,
        batch_key=batch_key,
        row_epochs=row_epochs,
        **{
            name: getattr(state, name)[permutation]
            for name in (
                "cache_seqlens",
                "remaining_budget",
                "row_finished_mask",
                "last_tokens",
            )
        },
        hidden_taps={l: x[permutation] for l, x in state.hidden_taps.items()},
    )


@pytest.mark.parametrize("name", NAMES)
def test_composition_executor_full_lifecycle_and_tp_callables(
    name, monkeypatch
):
    algorithm, engine = build(name)
    cfg, k = algorithm.cfg, DEPTH[name]
    assert isinstance(algorithm, SpecAlgorithm)
    assert name in list_spec_algorithms()
    state = make_state(cfg)
    original = state.cache_seqlens.clone()
    prime(algorithm, state)
    seen = []

    def verify(view, proposal):
        seen.append(proposal)
        assert proposal.tokens.shape == (3, k)
        return verified(cfg, proposal, reject_at=(0, k // 2, k))

    executor = create_decode_step_executor(
        algorithm=algorithm,
        state=state,
        verify_forward_fn=verify,
        compact_fn=compact,
        event_factory=events,
        model_name="test/target",
        has_linear_attention_state=False,
    )
    plan = make_view(state, k).plan
    prepared = executor.prepare_step(plan)

    def forbidden(*args, **kwargs):
        raise AssertionError("algorithm attempted host tensor readback")

    with monkeypatch.context() as guard:
        for attr in (
            "item",
            "tolist",
            "cpu",
            "numpy",
            "__bool__",
            "__int__",
            "__float__",
            "__index__",
        ):
            guard.setattr(torch.Tensor, attr, forbidden)
        outcome = executor.launch_step(plan, prepared)
    expected = torch.tensor([1, k // 2 + 1, k + 1])
    assert torch.equal(outcome.device_token_counts, expected)
    assert torch.equal(executor.state.cache_seqlens, original + expected)
    assert torch.equal(state.cache_seqlens, original)
    retired = executor.harvest_retired_step(outcome)
    assert retired.retired_token_counts == tuple(expected.tolist())
    if algorithm.capability.has_draft_kv:
        offset = 1 if name in ("eagle3", "mtp") else 0
        assert torch.equal(
            algorithm.cache.lengths(state.batch_key),
            original + expected - offset,
        )
    assert engine.target_embed_tokens.calls > 0
    assert engine.target_lm_head.calls > 0
    if name == "mtp":
        assert all(
            meta["mtp_layer_idx"] == 78
            and meta["index_share_for_mtp_iteration"]
            for meta in engine.mtp_decoder.metadata_seen
        )
        assert algorithm.head.decoder is engine.mtp_decoder
    if name == "dfly":
        assert engine.context_calls == list(
            zip(cfg.dfly_target_kv_layers, cfg.dfly_target_index_layer)
        )
        assert algorithm.stats()["confidence"].shape == (3, k)
    algorithm.on_sequences_evicted(state.batch_key)
    assert algorithm.stats()["active_sequences"] == 0
    resumed = make_state(cfg, epochs=(103, 104, 105))
    prefill = SimpleNamespace(
        state=resumed, input_ids=torch.arange(3).expand(3, -1)
    )
    algorithm.on_sequences_resumed(prefill, resumed.hidden_taps)
    assert algorithm.stats()["active_sequences"] == 3
    algorithm.on_sequences_finished(resumed.batch_key)
    assert algorithm.stats()["active_sequences"] == 0
    assert algorithm.cache.stats()["num_sequences"] == 0


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("k_mode", ["zero", "one", "max"])
@pytest.mark.parametrize("b", [0, 1, 3])
def test_depth_empty_rank_determinism_and_no_stale_features(name, k_mode, b):
    left, _ = build(name)
    right, _ = build(name)
    k = {"zero": 0, "one": 1, "max": DEPTH[name]}[k_mode]
    state = make_state(left.cfg, b=b)
    for algorithm in (left, right):
        prime(algorithm, state)
    view = make_view(state, k)
    a = left.propose(view, state.hidden_taps, state.last_tokens)
    z = right.propose(view, state.hidden_taps, state.last_tokens)
    assert a.tokens.shape == (b, k)
    assert torch.equal(a.tokens, z.tokens)
    verify = verified(left.cfg, a)
    for algorithm in (left, right):
        result = algorithm.accept(a, verify, view)
        algorithm.on_commit(view, result, verify)
    # A later proposal must use the selected committed tap, not the old prompt.
    next_state = replace(
        state,
        cache_seqlens=state.cache_seqlens + k + 1,
        last_tokens=torch.full((b,), 7, dtype=torch.int64),
        hidden_taps=verify.hidden_taps,
    )
    next_view = make_view(next_state, k, step=1)
    assert torch.equal(
        left.propose(next_view, {}, next_state.last_tokens).tokens,
        right.propose(next_view, {}, next_state.last_tokens).tokens,
    )


@pytest.mark.parametrize("name", NAMES)
def test_bf16_and_stochastic_normalization(name, monkeypatch):
    algorithm, _ = build(name, dtype=torch.bfloat16, sampling="stochastic")
    state = make_state(algorithm.cfg, b=2, dtype=torch.bfloat16)
    prime(algorithm, state)
    view = make_view(state, DEPTH[name])

    def forbidden(*args, **kwargs):
        raise AssertionError("host readback")

    with monkeypatch.context() as guard:
        for attr in (
            "item",
            "tolist",
            "cpu",
            "numpy",
            "__bool__",
            "__int__",
            "__index__",
        ):
            guard.setattr(torch.Tensor, attr, forbidden)
        proposal = algorithm.propose(view, state.hidden_taps, state.last_tokens)
        verify = verified(algorithm.cfg, proposal, dtype=torch.bfloat16)
        acc = algorithm.accept(proposal, verify, view)
        algorithm.on_commit(view, acc, verify)
    assert proposal.draft_probs.dtype == torch.float32
    torch.testing.assert_close(
        proposal.draft_probs.sum(-1), torch.ones(2, DEPTH[name])
    )
    assert torch.all(
        proposal.draft_probs.gather(-1, proposal.tokens[..., None]) > 0
    )


def test_eagle_hot_vocabulary_maps_and_probabilities():
    cfg = config_for("eagle3", draft_vocab_size=5)
    mapping = torch.tensor([3, 17, 2, 8, 22])

    def maps(state):
        state["d2t"] = mapping
        state["t2d"] = torch.full(
            (cfg.vocab_size,), -1, dtype=torch.int64
        ).scatter(0, mapping, torch.arange(5))
        return state

    algorithm, engine = build(
        "eagle3", cfg=cfg, sampling="stochastic", state_transform=maps
    )
    assert not algorithm.capability.requires_target_lm_head_ref
    state = make_state(cfg)
    prime(algorithm, state)
    proposal = algorithm.propose(
        make_view(state, 3), state.hidden_taps, state.last_tokens
    )
    assert torch.isin(proposal.tokens, mapping).all()
    assert engine.target_lm_head.calls == 0
    outside = torch.ones(cfg.vocab_size, dtype=torch.bool)
    outside[mapping] = False
    assert (proposal.draft_probs[..., outside] == 0).all()

    def duplicate(state):
        state = maps(state)
        state["d2t"] = torch.tensor([3, 3, 2, 8, 22])
        return state

    with pytest.raises(RuntimeError, match="one-to-one"):
        build("eagle3", cfg=cfg, state_transform=duplicate)

    def bad_inverse(state):
        state = maps(state)
        state["t2d"][17] = 4
        return state

    with pytest.raises(RuntimeError, match="inverse"):
        build("eagle3", cfg=cfg, state_transform=bad_inverse)


@pytest.mark.parametrize("width", [1, 3])
def test_dfly_ihc_carrier_uses_learned_target_reduction(width):
    cfg = config_for("dfly", dfly_enable_ihc=True)
    algorithm, engine = build("dfly", cfg=cfg)
    state = make_state(cfg, b=2, ctx=width)
    if width == 1:
        state = replace(
            state,
            hidden_taps={l: x[:, 0] for l, x in state.hidden_taps.items()},
        )
        algorithm.on_prefill(
            SimpleNamespace(state=state), state.hidden_taps, state.last_tokens
        )
    else:
        prime(algorithm, state)
    tap = cfg.hidden_state_layers[0]
    full = state.hidden_taps[tap]
    carrier = full if width == 1 else full[:, -1]
    expected = engine.target_hidden_reduce(carrier)
    torch.testing.assert_close(
        algorithm._last_taps(state.batch_key)[tap][:, 0], expected
    )
    view = make_view(state, 4)
    proposal = algorithm.propose(view, state.hidden_taps, state.last_tokens)
    verify = verified(cfg, proposal)
    algorithm.on_commit(view, algorithm.accept(proposal, verify, view), verify)
    assert proposal.tokens.shape == (2, 4)


def test_draft_cache_ragged_rollback_reorder_and_capacity(monkeypatch):
    cache = DraftKVCacheStore(max_tokens=6)
    cache.allocate((10, 20), 2, 1, 2, torch.float32, "cpu")
    k = torch.arange(12, dtype=torch.float32).reshape(2, 3, 1, 2)
    for layer in range(2):
        cache.append((10, 20), layer, k, -k)
    cache.rollback((20, 10), torch.tensor([1, 2]))
    for layer in range(2):
        cache.append(
            (20, 10), layer, k + 100, k + 200, counts=torch.tensor([2, 0])
        )
        result = cache.slice_active((10, 20), layer)
        assert torch.equal(result.lengths, torch.tensor([2, 3]))
        assert torch.equal(result.k[0, :2], k[0, :2])
        assert torch.equal(result.k[1, 1:3], k[0, :2] + 100)
        assert (result.k[~result.mask] == 0).all()
    before = cache.slice_active((10, 20)).k.clone()
    with pytest.raises(RuntimeError, match="overflow"):
        cache.append(
            (10, 20), 0, torch.ones(2, 6, 1, 2), torch.ones(2, 6, 1, 2)
        )
    assert torch.equal(cache.slice_active((10, 20)).k, before)
    with pytest.raises(RuntimeError, match="exceeds"):
        cache.rollback((10, 20), torch.tensor([2, 4]))
    with pytest.raises(ValueError, match="duplicate"):
        cache.evict((10, 10))
    with pytest.raises(KeyError, match="unknown"):
        cache.finish((99,))
    cache.evict((10,))
    cache.finish((20,))
    assert cache.stats()["allocated_bytes"] == 0
    assert cache.slice_active(()).k.shape == (0, 6, 1, 2)


@pytest.mark.parametrize("name", NAMES)
def test_strict_state_dict_and_safetensors_loading(name, tmp_path):
    original, engine = build(name)
    state = original.head.state_dict()
    for suffix in (".pt", ".safetensors"):
        path = tmp_path / (name + suffix)
        if suffix == ".pt":
            torch.save({"state_dict": state}, path)
        else:
            save_file(state, path)
        loaded = create_spec_algorithm(name, cfg=original.cfg)
        loaded.load(engine, str(path), {})
        for key in state:
            assert torch.equal(state[key], loaded.head.state_dict()[key])
    missing = dict(state)
    missing.pop(next(iter(state)))
    loaded = create_spec_algorithm(name, cfg=original.cfg)
    with pytest.raises(ValueError, match="keys mismatch"):
        loaded.load(engine, None, {"state_dict": missing})
    extra = {**state, "unrecognized": torch.ones(1)}
    with pytest.raises(ValueError, match="keys mismatch"):
        loaded.load(engine, None, {"state_dict": extra})
    bad_dtype = dict(state)
    key = next(k for k, v in state.items() if v.is_floating_point())
    bad_dtype[key] = state[key].double()
    with pytest.raises(ValueError, match="shape/dtype"):
        loaded.load(engine, None, {"state_dict": bad_dtype})


@pytest.mark.parametrize("name", NAMES)
def test_kimi_linear_state_rejected_at_load_and_composition(name):
    algorithm, engine = build(name)
    with pytest.raises(
        UnsupportedSpecModelError, match="checkpoint and rollback"
    ):
        algorithm.capability.validate_model(
            "moonshotai/Kimi-K3.1-Pro", has_linear_attention_state=True
        )
    replace(
        algorithm.capability, supports_linear_attention_state=True
    ).validate_model(
        "moonshotai/Kimi-K3.1-Pro", has_linear_attention_state=True
    )
    engine.model_name = "moonshotai/Kimi-K3.1-Pro"
    engine.has_linear_attention_state = True
    unloaded = create_spec_algorithm(name, cfg=algorithm.cfg)
    with pytest.raises(UnsupportedSpecModelError):
        unloaded.load(engine, None, {"state_dict": algorithm.head.state_dict()})
    with pytest.raises(UnsupportedSpecModelError):
        create_decode_step_executor(
            algorithm=algorithm,
            state=make_state(algorithm.cfg),
            verify_forward_fn=lambda *a: None,
            compact_fn=compact,
            event_factory=events,
            model_name=engine.model_name,
            has_linear_attention_state=True,
        )


def test_module_contracts_and_no_sync_or_target_weight_access():
    package = (
        Path(__file__).resolve().parents[2] / "batchgen/speculative/algorithms"
    )
    for path in package.glob("*.py"):
        tree = ast.parse(path.read_text())
        contracts = [
            n.value
            for n in tree.body
            if isinstance(n, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "MODULE_CONTRACT"
                for t in n.targets
            )
        ]
        assert len(contracts) == 1, path
        assert set(ast.literal_eval(contracts[0])) == {
            "purpose",
            "state_lifetime",
            "owned_mutable_state",
            "allowed_collaborators",
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(
                node.func, ast.Attribute
            ):
                assert node.func.attr not in {
                    "item",
                    "tolist",
                    "cpu",
                    "numpy",
                    "synchronize",
                }, (path, node.lineno)
            if isinstance(node, ast.Attribute) and node.attr == "weight":
                assert "target_" not in ast.unparse(node), (path, node.lineno)
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith(
                    ("batchgen.worker", "batchgen.scheduler", "batchgen.server")
                )


def test_attention_fp32_softmax_and_sink_reference():
    q = torch.tensor([[[[1.0, 2.0]]]])
    k = torch.tensor([[[[2.0, -1.0]], [[1.0, 1.0]]]])
    v = torch.tensor([[[[3.0, 5.0]], [[7.0, 11.0]]]])
    sink = torch.tensor([0.7])
    mask = torch.tensor([[[True, False]]])
    result = attend(q, k, v, mask, sink=sink)
    weight = torch.exp(torch.tensor(0.0)) / (
        torch.exp(torch.tensor(0.0)) + torch.exp(sink)
    )
    torch.testing.assert_close(result, v[:, :1] * weight)


def test_pinned_config_shapes_without_allocating_full_models():
    eagle = Eagle3Config(
        hidden_size=2880,
        intermediate_size=17280,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=64,
        vocab_size=201088,
        hidden_state_layers=(1, 17, 32),
    )
    assert eagle.max_draft_k == 3
    dflash = DFlashConfig(
        hidden_size=2880,
        intermediate_size=17280,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=64,
    )
    assert (dflash.num_layers, dflash.block_size, dflash.vocab_size) == (
        5,
        16,
        201088,
    )
    mtp = NativeMtpConfig(
        hidden_size=6144,
        intermediate_size=18432,
        num_attention_heads=64,
        num_key_value_heads=1,
        head_dim=576,
        vocab_size=154880,
    )
    assert mtp.mtp_layer_idx == 78 and mtp.max_draft_k == 1
    dfly = HyV4DflyConfig(
        hidden_size=6144,
        intermediate_size=18432,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=64,
        vocab_size=120832,
        dfly_enable_ihc=True,
    )
    assert dfly.hc_mult == 4 and dfly.dfly_num_hidden_layers == 5
    with pytest.raises(FrozenInstanceError):
        eagle.hidden_size = 8
    with pytest.raises(KeyError, match="unknown speculative"):
        create_spec_algorithm("missing")


@pytest.mark.parametrize("name", NAMES)
def test_partial_acceptance_selects_committed_taps_and_reordered_rows(name):
    algorithm, _ = build(name)
    state = make_state(algorithm.cfg)
    prime(algorithm, state)
    k = DEPTH[name]
    view = make_view(state, k)
    draft = algorithm.propose(view, state.hidden_taps, state.last_tokens)
    verify = verified(algorithm.cfg, draft, reject_at=(0, k, 0))
    acc = algorithm.accept(draft, verify, view)
    algorithm.on_commit(view, acc, verify)
    layer = algorithm.cfg.hidden_state_layers[0]
    expected = torch.stack(
        (verify.hidden_taps[layer][2, 0], verify.hidden_taps[layer][0, 0])
    )
    torch.testing.assert_close(
        algorithm._last_taps((2, 0))[layer][:, 0], expected
    )
    next_state = compact(
        replace(
            state,
            cache_seqlens=state.cache_seqlens + acc.counts.to(torch.int32),
            last_tokens=acc.tokens.gather(1, (acc.counts - 1)[:, None]).squeeze(
                1
            ),
        ),
        torch.tensor([2, 0]),
        batch_key=(2, 0),
        row_epochs=(102, 100),
    )
    algorithm.on_sequences_finished((1,))
    proposal = algorithm.propose(
        make_view(next_state, k, 1), {}, next_state.last_tokens
    )
    assert proposal.tokens.shape == (2, k)
    stale = replace(next_state, row_epochs=(999, 100))
    with pytest.raises(ValueError, match="epoch"):
        algorithm.propose(make_view(stale, k, 2), {}, stale.last_tokens)


@pytest.mark.parametrize("name", ["eagle3", "mtp"])
def test_replayed_committed_kv_matches_fresh_full_context_prefill(name):
    algorithm, _ = build(name)
    reference, _ = build(name)
    state = make_state(algorithm.cfg, b=2)
    prime(algorithm, state)
    k = DEPTH[name]
    view = make_view(state, k)
    proposal = algorithm.propose(view, state.hidden_taps, state.last_tokens)
    verify = verified(algorithm.cfg, proposal, reject_at=(0, k))
    accepted = algorithm.accept(proposal, verify, view)
    algorithm.on_commit(view, accepted, verify)
    # Build the independently aligned sequence: prompt + anchor + accepted drafts.
    prompt = torch.arange(3).expand(2, -1)
    inputs = torch.cat(
        (prompt, state.last_tokens[:, None], proposal.tokens), dim=1
    )
    full_taps = {
        l: torch.cat((state.hidden_taps[l], verify.hidden_taps[l]), dim=1)
        for l in algorithm.cfg.hidden_state_layers
    }
    full_state = replace(
        state,
        cache_seqlens=state.cache_seqlens + accepted.counts.to(torch.int32),
        hidden_taps=full_taps,
    )
    reference.on_prefill(
        SimpleNamespace(state=full_state, input_ids=inputs),
        full_taps,
        state.last_tokens,
    )
    actual, expected = (
        algorithm.cache.slice_active(state.batch_key),
        reference.cache.slice_active(state.batch_key),
    )
    assert torch.equal(actual.lengths, expected.lengths)
    torch.testing.assert_close(actual.k, expected.k, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(actual.v, expected.v, rtol=2e-5, atol=2e-6)


def test_dflash_one_forward_bidirectional_mask_and_anchor_selection():
    cfg = config_for("dflash")
    algorithm, _ = build("dflash", cfg=cfg)
    state = make_state(cfg, b=1)
    prime(algorithm, state)
    calls = []
    handle = algorithm.head.register_forward_hook(
        lambda module, args, output: calls.append(output)
    )
    before = algorithm.cache.lengths((0,)).clone()
    proposal = algorithm.propose(
        make_view(state, 3), state.hidden_taps, state.last_tokens
    )
    handle.remove()
    assert len(calls) == 1
    assert calls[0].shape == (1, 16, cfg.vocab_size)
    assert torch.equal(proposal.tokens, calls[0][:, :3].argmax(-1))
    assert torch.equal(before, algorithm.cache.lengths((0,)))
    layer = algorithm.head.layers[0]
    hidden = torch.randn(1, 16, cfg.hidden_size)
    positions = torch.arange(16)[None]
    context = algorithm.cache.slice_active((0,), 0)
    base = layer(hidden, positions, context)
    changed = hidden.clone()
    changed[:, -1] += 3
    # Non-causal block attention lets the last mask slot affect slot zero.
    assert not torch.allclose(
        base[:, 0], layer(changed, positions, context)[:, 0]
    )
    causal0 = layer.self_attn(hidden, positions, context=context, causal=True)[
        0
    ]
    causal1 = layer.self_attn(changed, positions, context=context, causal=True)[
        0
    ]
    torch.testing.assert_close(causal0[:, 0], causal1[:, 0])
    other, _ = build("dflash", cfg=replace(cfg, sample_from_anchor=False))
    prime(other, state)
    calls.clear()
    handle = other.head.register_forward_hook(
        lambda module, args, output: calls.append(output)
    )
    proposal = other.propose(
        make_view(state, 3), state.hidden_taps, state.last_tokens
    )
    handle.remove()
    assert torch.equal(proposal.tokens, calls[0][:, 1:4].argmax(-1))


def test_native_fusion_order_and_shared_norm_reference():
    cfg = config_for("mtp")

    class IdentityDecoder(nn.Module):
        def forward(self, x, positions, *, context=None, metadata=None):
            return x, None, None

    torch.manual_seed(17)
    head = NativeMtpHead(cfg, IdentityDecoder())
    embedded, hidden = torch.randn(2, 1, 8), torch.randn(2, 1, 8) + 7

    def normalize(x):
        return x / (x.square().mean(-1, keepdim=True) + cfg.rms_norm_eps).sqrt()

    expected = F.linear(
        torch.cat((normalize(embedded), normalize(hidden)), dim=-1),
        head.eh_proj.weight,
    )
    result, _, _ = head.step(
        hidden, embedded, torch.zeros(2, 1, dtype=torch.int64)
    )
    torch.testing.assert_close(result, expected)
    projection = torch.randn(23, 8)
    torch.testing.assert_close(
        head.project(result, lambda h: F.linear(h, projection)),
        F.linear(normalize(expected), projection),
    )


def test_dfly_checkpoint_names_and_fusion_correction_reference():
    from batchgen.models.hy.hy_v4.weight_map import _DFLY_FIXED, _DFLY_PER_LAYER

    algorithm, engine = build("dfly")
    head, cfg = algorithm.head, algorithm.cfg
    checkpoint = {}
    for key, value in head.state_dict().items():
        canonical = key.removeprefix("layers.")
        checkpoint["model.dfly_layers." + canonical] = value
    expected = set(_DFLY_FIXED)
    for layer in range(cfg.dfly_num_hidden_layers):
        expected.update(
            f"model.dfly_layers.{layer}.{suffix}" for suffix in _DFLY_PER_LAYER
        )
    assert set(checkpoint) == expected
    loaded = create_spec_algorithm("dfly", cfg=cfg)
    loaded.load(engine, None, {"state_dict": checkpoint})
    embed, hidden = torch.randn(2, 8), torch.randn(2, 8)
    fusion = head.mtp_fusion
    with torch.no_grad():
        fusion.gate.fill_(2.5)
    expected = embed + 2.5 * F.linear(
        torch.cat((fusion.enorm(embed), fusion.hnorm(hidden)), -1),
        fusion.eh_proj.weight,
    )
    torch.testing.assert_close(fusion(embed, hidden), expected)
    correction = head.hidden_correction
    combined = torch.cat(
        (correction.hidden_norm(hidden), correction.embed_norm(embed)), -1
    )
    expected = hidden + F.linear(
        F.silu(F.linear(combined, correction.gate_proj.weight))
        * F.linear(combined, correction.up_proj.weight),
        correction.down_proj.weight,
    )
    torch.testing.assert_close(correction(hidden, embed), expected)


@pytest.mark.parametrize("name", NAMES)
def test_zero_count_rows_eos_budget_and_pending_proposal(name):
    algorithm, _ = build(name)
    state = make_state(algorithm.cfg)
    state = replace(
        state,
        remaining_budget=torch.tensor([0, 1, 40], dtype=torch.int32),
        row_finished_mask=torch.tensor([True, False, False]),
        eos_token_ids=(7,),
    )
    prime(algorithm, state)
    previous = {
        l: x.clone() for l, x in algorithm._last_taps(state.batch_key).items()
    }
    k = DEPTH[name]
    view = make_view(state, k)
    proposal = algorithm.propose(view, state.hidden_taps, state.last_tokens)
    with pytest.raises(RuntimeError, match="pending"):
        algorithm.propose(view, state.hidden_taps, state.last_tokens)
    verify = verified(algorithm.cfg, proposal)
    result = algorithm.accept(proposal, verify, view)
    algorithm.on_commit(view, result, verify)
    assert result.counts[0] == 0 and result.counts[1] == 1
    assert (result.tokens[0] == -1).all()
    for layer, value in algorithm._last_taps(state.batch_key).items():
        assert torch.equal(value[0], previous[layer][0])
    if algorithm.capability.has_draft_kv:
        assert algorithm.cache.lengths(state.batch_key)[0] == (
            2 if name in ("mtp", "eagle3") else 3
        )
    with pytest.raises(RuntimeError, match="pending"):
        algorithm.on_commit(view, result, verify)


def test_native_mtp_without_private_kv_and_native_prefix_loading():
    cfg = config_for("mtp", has_draft_kv=False, draft_kv_layers=0)
    algorithm, engine = build("mtp", cfg=cfg)
    checkpoint = {
        "model.layers.78." + key.removeprefix("decoder."): value
        for key, value in algorithm.head.state_dict().items()
    }
    engine.mtp_state_dict = checkpoint
    loaded = create_spec_algorithm("mtp", cfg=cfg)
    loaded.load(engine)
    state = make_state(cfg, b=1)
    prime(loaded, state)
    view = make_view(state, 1)
    proposal = loaded.propose(view, state.hidden_taps, state.last_tokens)
    verify = verified(cfg, proposal)
    loaded.on_commit(view, loaded.accept(proposal, verify, view), verify)
    loaded.on_sequences_finished((0,))
    assert loaded.cache.stats()["num_sequences"] == 0


def test_eagle_feature_fusion_and_double_hidden_projection_dimensions():
    cfg = config_for("eagle3", hidden_state_layers=(1, 7, 9, 13))
    head = Eagle3DraftHead(cfg)
    taps = {
        layer: torch.full((2, 1, 8), float(i + 1))
        for i, layer in enumerate(cfg.hidden_state_layers)
    }
    with torch.no_grad():
        head.fc.weight.copy_(torch.eye(8).repeat(1, 4))
    torch.testing.assert_close(head.fuse(taps), torch.full((2, 1, 8), 10.0))
    assert head.layers[0].self_attn.q_proj.in_features == 2 * cfg.hidden_size
    assert head.layers[0].self_attn.k_proj.in_features == 2 * cfg.hidden_size
    assert head.layers[0].self_attn.v_proj.in_features == 2 * cfg.hidden_size


def test_rotary_preserves_fp32_frequencies_after_bf16_conversion():
    from batchgen.speculative.algorithms.common import Rotary

    rope = Rotary(8, theta=500000, factor=8, rope_type="llama3").to(
        dtype=torch.bfloat16
    )
    x = torch.ones(1, 2, 1, 8, dtype=torch.bfloat16)
    positions = torch.tensor([[10000, 20000]])
    result = rope(x, positions)
    frequency = 1.0 / (500000 ** (torch.arange(0, 8, 2).float() / 8))
    expected_freq = []
    for f in frequency:
        wavelength = 2 * torch.pi / f
        if wavelength < 2048:
            expected_freq.append(f)
        elif wavelength > 8192:
            expected_freq.append(f / 8)
        else:
            smooth = (8192 / wavelength - 1) / 3
            expected_freq.append((1 - smooth) * f / 8 + smooth * f)
    angle = positions.float()[..., None, None] * torch.stack(expected_freq)
    expected = torch.cat(
        (angle.cos() - angle.sin(), angle.cos() + angle.sin()), -1
    ).to(torch.bfloat16)
    assert torch.equal(result, expected)


@pytest.mark.parametrize("name", NAMES)
def test_resume_rebuilds_identical_proposal_and_requires_full_context(name):
    algorithm, _ = build(name)
    state = make_state(algorithm.cfg)
    prefill = prime(algorithm, state)
    first = algorithm.propose(
        make_view(state, DEPTH[name]), state.hidden_taps, state.last_tokens
    )
    algorithm.on_sequences_evicted(state.batch_key)
    algorithm.on_sequences_resumed(prefill, state.hidden_taps)
    again = algorithm.propose(
        make_view(state, DEPTH[name]), state.hidden_taps, state.last_tokens
    )
    assert torch.equal(first.tokens, again.tokens)
    algorithm.on_sequences_evicted(state.batch_key)
    bad = {layer: value[:, :1] for layer, value in state.hidden_taps.items()}
    with pytest.raises(RuntimeError, match="complete context"):
        algorithm.on_sequences_resumed(prefill, bad)


def test_dfly_missing_native_references_fail_at_load():
    algorithm, engine = build("dfly")
    engine.target_kv_provider = None
    with pytest.raises(TypeError, match="target_kv_provider"):
        create_spec_algorithm("dfly", cfg=algorithm.cfg).load(
            engine, cfg={"state_dict": algorithm.head.state_dict()}
        )
    algorithm, engine = build(
        "dfly", cfg=config_for("dfly", dfly_enable_ihc=True)
    )
    engine.target_hidden_reduce = None
    with pytest.raises(TypeError, match="learned"):
        create_spec_algorithm("dfly", cfg=algorithm.cfg).load(
            engine, cfg={"state_dict": algorithm.head.state_dict()}
        )


def test_prefill_history_capability_contract():
    from batchgen.contracts.spec_algorithm import SpecCapability

    assert SpecCapability(1).prefill_history_mode == "hidden_and_token_history"
    with pytest.raises(ValueError, match="prefill_history_mode"):
        SpecCapability(1, prefill_history_mode="unknown")
    with pytest.raises(ValueError, match="draft KV"):
        SpecCapability(1, has_draft_kv=True, draft_kv_layers=1, prefill_history_mode="anchor_only")
    for name, mode in (("dfly", "anchor_only"), ("dflash", "hidden_history"),
                       ("eagle3", "hidden_and_token_history"), ("mtp", "hidden_and_token_history")):
        cap = create_spec_algorithm(name, cfg=config_for(name)).capability
        assert cap.prefill_history_mode == mode
        assert cap.retains_hidden_history == cap.retains_selection_history == (name != "dfly")
        assert cap.retains_token_history == (name in ("eagle3", "mtp"))
    native = create_spec_algorithm("mtp", cfg=config_for("mtp", has_draft_kv=False, draft_kv_layers=0))
    assert native.capability.retains_selection_history and native.capability.retains_token_history


def test_prime_distinguishes_logical_width_from_supplied_tap_width():
    alg, _ = build("eagle3")
    state = make_state(alg.cfg, b=1, ctx=3)
    taps = state.hidden_taps
    anchors = {layer: value[:, -1:] for layer, value in taps.items()}
    view = SimpleNamespace(state=state, history_width=3, anchor_only_taps=True)
    with pytest.raises(ValueError, match="one tap"):
        alg._prime(view, taps)
    view.history_width = 2
    with pytest.raises(RuntimeError, match="complete context"):
        alg._prime(view, anchors)
    view.history_width = 3
    state.cache_seqlens.zero_()
    with pytest.raises(RuntimeError, match="complete context"):
        alg._prime(view, anchors)
    state.cache_seqlens.fill_(3)
    alg._prime(view, anchors)
    for layer in taps:
        torch.testing.assert_close(alg._rows[0][1][layer], taps[layer][0, -1])

    alg, _ = build("eagle3")
    view = SimpleNamespace(state=state, history_width=9, host_hidden_taps=taps, anchor_only_taps=False)
    with pytest.raises(RuntimeError, match="complete context"):
        alg._prime(view, anchors)
    alg._prime(view, taps)
    for layer in taps:
        torch.testing.assert_close(alg._rows[0][1][layer], taps[layer][0, -1])
