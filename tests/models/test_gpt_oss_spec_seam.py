"""CPU contracts for GPT-OSS target verification and decoder residual taps.

Real model/wrapper/segment forwards run with CPU substitutes only at GPU kernel
boundaries. FlashAttention's adapter and FP32 sink correction remain real.
"""

from contextlib import contextmanager
import importlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from transformers.modeling_outputs import CausalLMOutputWithPast

from batchgen.models.openai.gpt_oss_120b import model as modeling
from batchgen.models.openai.gpt_oss_120b.config import GptOss120BConfig
from batchgen.models.openai.gpt_oss_120b.cuda_graph_adapter import (
    GptOssCudaGraphAdapter,
)
from batchgen.models.openai.gpt_oss_120b.cuda_graph_segments import (
    WholeModelSegment,
)
from batchgen.models.openai.gpt_oss_120b.speculative import (
    GptOssCapturedOutput,
    validate_capture_layer_indices,
)
from batchgen.models.openai.gpt_oss_120b.wrappers import GptOssAttnWrapper
from batchgen.models.wrappers.attention import AttnWrapperBase

EAGLE_LAYERS = (1, 17, 32)
DFLASH_LAYERS = (1, 9, 17, 25, 33)


def released_taps(name):
    fixtures = Path(__file__).resolve().parents[1] / "speculative/fixtures"
    values = json.loads((fixtures / f"gpt_oss_{name}_config.json").read_text())
    if name == "eagle3":
        return tuple(values["eagle_config"]["eagle_aux_hidden_state_layer_ids"])
    return tuple(values["dflash_config"]["target_layer_ids"])


@contextmanager
def no_host_sync(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Host synchronization in model forward")

    with monkeypatch.context() as guard:
        guard.setattr(torch.Tensor, "item", forbidden)
        guard.setattr(torch.Tensor, "tolist", forbidden)
        guard.setattr(torch.cuda, "synchronize", forbidden)
        yield


@pytest.fixture
def cpu_ops(monkeypatch):
    fused = importlib.import_module("batchgen.ops.attention.fused_kernels")
    fa = importlib.import_module("batchgen.ops.attention.gqa.fa_extend")
    sink = importlib.import_module("batchgen.ops.attention.gqa.sink_correction")
    decode = importlib.import_module(
        "batchgen.ops.attention.gqa.batchgen_gqa_decode_bf16"
    )
    wrappers = importlib.import_module(
        "batchgen.models.openai.gpt_oss_120b.wrappers"
    )
    calls = SimpleNamespace(writes=[], flash=[], rope=[], wgmma=[], decode=[])

    def norm(x, weight, eps):
        y = x.float() * torch.rsqrt(
            x.float().square().mean(-1, keepdim=True) + eps
        )
        return (y * weight.float()).to(x.dtype)

    def add_norm(x, y, weight, eps):
        residual = x + y
        return norm(residual, weight, eps), residual

    def split(qkv, q_size, kv_size):
        return tuple(
            x.contiguous() for x in qkv.split((q_size, kv_size, kv_size), -1)
        )

    def rope(q, k, cos, sin):
        calls.rope.append((cos.clone(), sin.clone()))
        # This mock preserves shape and dtype and makes position selection observable.
        return q + cos.unsqueeze(-2), k + sin.unsqueeze(-2)

    def wgmma(x, weight, bias, q_size, kv_size, valid, cos, sin, head_dim):
        calls.wgmma.append(x.shape)
        q, k, v = split(
            torch.nn.functional.linear(x, weight, bias), q_size, kv_size
        )
        q, k = rope(
            q.view(x.shape[0], 1, -1, head_dim),
            k.view(x.shape[0], 1, -1, head_dim),
            cos.unsqueeze(1),
            sin.unsqueeze(1),
        )
        return q, k, v

    def flash(q, k_cache, v_cache, **kwargs):
        calls.flash.append(
            dict(q=q, k_cache=k_cache, v_cache=v_cache, **kwargs)
        )
        return torch.ones_like(q), torch.zeros(
            (q.shape[1], q.shape[0]), dtype=torch.float32
        )

    def single_decode(**kwargs):
        calls.decode.append(kwargs)
        return torch.zeros_like(kwargs["q"]), None

    def write(**kwargs):
        calls.writes.append(
            {
                k: v.clone() if isinstance(v, torch.Tensor) else v
                for k, v in kwargs.items()
            }
        )

    monkeypatch.setattr(fused, "is_qkv_wgmma_available", lambda: False)
    monkeypatch.setattr(fused, "cuda_rmsnorm", norm)
    monkeypatch.setattr(fused, "cuda_add_rmsnorm", add_norm)
    monkeypatch.setattr(fused, "cuda_qkv_split", split)
    monkeypatch.setattr(fused, "cuda_rope", rope)
    monkeypatch.setattr(fused, "cuda_qkv_wgmma", wgmma)
    monkeypatch.setattr(fa, "_flash_with_kvcache", flash)
    monkeypatch.setattr(fa, "_USE_FA3", True)
    calls.sink = Mock(wraps=sink.apply_sink_correction)
    monkeypatch.setattr(sink, "apply_sink_correction", calls.sink)
    monkeypatch.setattr(decode, "batchgen_gqa_decode_bf16", single_decode)
    monkeypatch.setattr(wrappers, "batchgen_gqa_decode_bf16", single_decode)
    kv_module = ModuleType("batchgen.kv_cache.gpu_kv_kernels")
    kv_module.run_paged_kv_token_update_fused = write
    monkeypatch.setitem(sys.modules, kv_module.__name__, kv_module)
    return calls


class Rotary(nn.Module):
    def __init__(self, head_dim):
        super().__init__()
        self.max_seq_len_cached = 512
        values = torch.arange(512, dtype=torch.bfloat16)[:, None]
        self.cos_cached = values.expand(512, head_dim)
        self.sin_cached = -self.cos_cached

    def forward(self, value, seq_len):
        return self.cos_cached[:seq_len], self.sin_cached[:seq_len]


def wrapper(layer_idx=0, *, hidden_size=16, heads=4, kv_heads=2, head_dim=4):
    obj = GptOssAttnWrapper.__new__(GptOssAttnWrapper)
    nn.Module.__init__(obj)
    obj.layer_idx = layer_idx
    obj.num_heads, obj.num_kv_heads, obj.head_dim = heads, kv_heads, head_dim
    obj.q_size, obj.kv_size = heads * head_dim, kv_heads * head_dim
    obj.scale = head_dim**-0.5
    obj.sliding_window = 128 if layer_idx % 2 == 0 else None
    obj.is_sliding = layer_idx % 2 == 0
    obj.sinks = torch.linspace(-1, 1, heads, dtype=torch.float32)
    obj.persistent = True
    obj._use_wgmma = False
    obj.module = nn.Module()
    obj.module.qkv_proj = nn.Linear(
        hidden_size, obj.q_size + 2 * obj.kv_size
    ).bfloat16()
    obj.module.o_proj = nn.Linear(obj.q_size, hidden_size).bfloat16()
    obj.module.rotary_emb = Rotary(head_dim)
    obj.get_rank_safe = lambda: 0
    return obj


def phase(monkeypatch, batch, seq_len, *, kv_heads=2, head_dim=4):
    # Nonidentity slots catch accidental slicing/repetition in the KV write path.
    slots = torch.arange(batch - 1, -1, -1, dtype=torch.int32)
    pages = torch.arange(batch * 4, dtype=torch.int32).view(batch, 4)
    k = torch.zeros(
        max(batch * 4, 1), 64, kv_heads, head_dim, dtype=torch.bfloat16
    )
    v = torch.zeros_like(k)
    def write_tokens(key, value, layer, slots, starts=None, *, token_indices=None, valid_token_widths=None):
        from batchgen.kv_cache.gpu_kv_kernels import run_paged_kv_token_update_fused
        width = key.shape[1]
        assert torch.equal(valid_token_widths, torch.full((key.shape[0],), width, dtype=torch.int32))
        run_paged_kv_token_update_fused(
            k_tokens=key.flatten(0, 1).flatten(1), v_tokens=value.flatten(0, 1).flatten(1),
            slot_indices=slots.repeat_interleave(width), token_indices=token_indices,
            page_table=pages, page_size_tokens=64,
        )
    manager = SimpleNamespace(
        update_layer_decode_tokens=write_tokens,
        config=SimpleNamespace(page_size_tokens=64),
        page_table_slot_index_tensor=slots,
        get_layer_kv_with_page_table=lambda idx: (k, v, pages),
        get_layer_kv_cache=lambda idx: (k, v),
    )
    state = SimpleNamespace(
        phase="decode",
        flashinfer_plans=None,
        gpu_paged_kv_manager=manager,
        cache_seqlens=torch.arange(batch, dtype=torch.int32) + 63 + seq_len,
        max_seqlen=512,
        kv_append_callback=Mock(),
    )
    monkeypatch.setattr(
        AttnWrapperBase, "current_phase_state", classmethod(lambda cls: state)
    )
    monkeypatch.setattr(
        AttnWrapperBase, "phase_state", property(lambda self: state)
    )
    return state, pages


class IncrementLayer(nn.Module):
    def __init__(self, idx):
        super().__init__()
        self.idx = idx
        self.seen_verify = []

    def forward(self, x, **kwargs):
        self.seen_verify.append(kwargs.get("verify", False))
        # In-place mutation deliberately tests that taps own stable snapshots.
        return x.add_(1), None, None


class TimesTwo(nn.Module):
    def forward(self, x):
        return x * 2


def target(*, layers=36, hidden=16, vocab=29):
    obj = modeling.GptOss.__new__(modeling.GptOss)
    nn.Module.__init__(obj)
    obj.config = SimpleNamespace(
        hidden_size=hidden, num_hidden_layers=layers, vocab_size=vocab
    )
    obj.vocab_size = vocab
    obj.model = modeling.GptOssModel.__new__(modeling.GptOssModel)
    nn.Module.__init__(obj.model)
    obj.model.config = obj.config
    obj.model.embed_tokens = nn.Embedding(7, hidden, dtype=torch.bfloat16)
    nn.init.zeros_(obj.model.embed_tokens.weight)
    obj.model.layers = nn.ModuleList(
        IncrementLayer(idx) for idx in range(layers)
    )
    obj.model.norm = TimesTwo()
    obj.lm_head = nn.Linear(hidden, vocab, bias=False, dtype=torch.bfloat16)
    return obj


@pytest.mark.parametrize("taps", [EAGLE_LAYERS, DFLASH_LAYERS, (4, 0, 2, 1, 3)])
@pytest.mark.parametrize("seq_len", [1, 2, 4, 10, 16])
def test_layer_outputs_are_stable_pre_norm_residuals(
    monkeypatch, taps, seq_len
):
    model = target(layers=5 if max(taps) == 4 else 36)
    with torch.no_grad(), no_host_sync(monkeypatch):
        outputs = model.model(
            torch.zeros((2, seq_len), dtype=torch.long),
            capture_layer_indices=taps,
        )
    assert len(outputs) == 5
    assert set(outputs[4]) == set(taps)
    for idx, hidden in outputs[4].items():
        assert hidden.shape == (2, seq_len, 16)
        torch.testing.assert_close(hidden, torch.full_like(hidden, idx + 1))
    torch.testing.assert_close(
        outputs[0], torch.full_like(outputs[0], len(model.model.layers) * 2)
    )


@pytest.mark.parametrize("name", ["eagle3", "dflash"])
@pytest.mark.parametrize("k", [3, 9])
def test_released_taps_mean_decoder_outputs_not_hf_tuple_indices(monkeypatch, name, k):
    # ModelOpt 0.35.0 HFEagleModel registers forward hooks on model.layers[id].
    # DFlash's released utils.extract_context_feature selects hidden_states[id+1].
    # Both therefore name the decoder output, not the embedding-inclusive index.
    from batchgen.models.openai.gpt_oss_120b.configuration_gpt_oss import GptOssConfig
    assert GptOssConfig().num_hidden_layers == GptOss120BConfig().num_hidden_layers == 36
    model = target(hidden=2880, vocab=1)
    taps = released_taps(name)
    with no_host_sync(monkeypatch):
        _, captured = model.verify_forward(torch.zeros(2, k + 1, dtype=torch.int64),
                                          capture_layer_indices=taps)
    for layer in taps:
        assert captured[layer].shape == (2, k + 1, 2880)
        torch.testing.assert_close(captured[layer], torch.full_like(captured[layer], layer + 1))


@pytest.mark.parametrize("rank", [0, 3, 7])
def test_strategy_manager_borrows_replicated_embedding_and_global_head(rank):
    from batchgen.models.openai.gpt_oss_120b.Parallel_Strategy_Manager import GptOssParallelStrategyManager
    model = target(layers=1, hidden=16, vocab=31)
    manager = object.__new__(GptOssParallelStrategyManager)
    manager.model = model
    manager.rank, manager.world_size = rank, 8
    manager.engine_config = SimpleNamespace(Basic_Config=SimpleNamespace(device_torch="cpu"))
    manager.state_dict_name_map = {}
    manager._skeleton_uploaded_keys = set()
    manager.skeleton_state_dict = {key: torch.randn_like(value) for key, value in model.named_parameters()}
    manager._load_model_skeleton()
    interface = model.get_spec_target_interface()
    for key, module in (("model.embed_tokens.weight", interface["embed_tokens"]),
                        ("lm_head.weight", interface["lm_head"])):
        assert module.weight.data_ptr() == manager.skeleton_state_dict[key].data_ptr()
    assert interface["lm_head"].weight.shape == (31, 16)
    hidden = torch.randn(2, 10, 16, dtype=torch.bfloat16)
    expected = torch.nn.functional.linear(hidden, manager.skeleton_state_dict["lm_head.weight"])
    torch.testing.assert_close(interface["lm_head"](hidden), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "bad", [(-1,), (36,), (1, 1), (True,), (1.0,), ("1",), [1]]
)
def test_invalid_taps_fail_before_embedding_or_layers(bad):
    model = target()
    model.model.embed_tokens.forward = Mock(
        side_effect=AssertionError("embedding must not run")
    )
    with pytest.raises(ValueError, match="capture_layer_indices"):
        model(torch.zeros((1, 1), dtype=torch.long), capture_layer_indices=bad)
    assert not model.model.layers[0].seen_verify
    with pytest.raises(ValueError, match="capture_layer_indices"):
        validate_capture_layer_indices(bad, 36)


@pytest.mark.parametrize("return_dict", [False, True])
@pytest.mark.parametrize("capture", [(), EAGLE_LAYERS])
def test_default_return_contract_and_optional_capture(return_dict, capture):
    model = target()
    ids = torch.zeros((1, 1), dtype=torch.long)
    outputs = model(
        ids,
        return_dict=return_dict,
        capture_layer_indices=capture,
        output_hidden_states=True,
        output_attentions=True,
        use_cache=True,
    )
    if return_dict:
        assert type(outputs) is (
            GptOssCapturedOutput if capture else CausalLMOutputWithPast
        )
        assert ("captured_hidden_states" in outputs) == bool(capture)
        assert len(outputs.hidden_states) == 37
    else:
        assert len(outputs) == (5 if capture else 4)
        assert len(outputs[1]) == 36
        assert len(outputs[2]) == 37
        assert len(outputs[3]) == 36
    assert len(model.model(ids, capture_layer_indices=())) == 4


@pytest.mark.parametrize("batch", [1, 8, 32])
@pytest.mark.parametrize("k", [1, 3, 9, 15])
@pytest.mark.parametrize("layer_idx", [0, 1])
def test_verify_attention_contract(monkeypatch, cpu_ops, batch, k, layer_idx):
    seq_len = k + 1
    obj = wrapper(
        layer_idx, hidden_size=2880, heads=64, kv_heads=8, head_dim=64
    )
    state, pages = phase(monkeypatch, batch, seq_len, kv_heads=8, head_dim=64)
    hidden = torch.zeros(batch, seq_len, 2880, dtype=torch.bfloat16)
    with no_host_sync(monkeypatch):
        output, weights, cache = obj(hidden, verify=True)
    assert output.shape == hidden.shape
    assert output.dtype == torch.bfloat16
    assert weights is cache is None
    assert len(cpu_ops.flash) == len(cpu_ops.writes) == 1
    fa = cpu_ops.flash[0]
    assert fa["q"].shape == (batch * seq_len, 64, 64)
    torch.testing.assert_close(
        fa["cu_seqlens_q"], torch.arange(batch * seq_len + 1, dtype=torch.int32)
    )
    assert fa["max_seqlen_q"] == 1
    assert fa["causal"] is True
    assert fa["window_size"] == ((127, 0) if layer_idx % 2 == 0 else (-1, -1))
    assert fa["return_softmax_lse"] is True
    torch.testing.assert_close(fa["cache_seqlens"],
        (state.cache_seqlens[:, None] - seq_len + torch.arange(1, seq_len + 1, dtype=torch.int32)).flatten())
    slots = state.gpu_paged_kv_manager.page_table_slot_index_tensor
    torch.testing.assert_close(fa["page_table"], pages[slots.long()].repeat_interleave(seq_len, 0))
    write = cpu_ops.writes[0]
    assert write["k_tokens"].shape == (batch * seq_len, 8 * 64)
    assert write["v_tokens"].shape == (batch * seq_len, 8 * 64)
    positions = (
        state.cache_seqlens[:, None]
        - seq_len
        + torch.arange(seq_len, dtype=torch.int32)
    )
    torch.testing.assert_close(write["token_indices"], positions.flatten())
    torch.testing.assert_close(
        write["slot_indices"], slots.repeat_interleave(seq_len)
    )
    torch.testing.assert_close(write["page_table"], pages)
    cos, sin = cpu_ops.rope[0]
    torch.testing.assert_close(
        cos, obj.module.rotary_emb.cos_cached[positions.long()]
    )
    torch.testing.assert_close(
        sin, obj.module.rotary_emb.sin_cached[positions.long()]
    )
    cpu_ops.sink.assert_called_once()
    assert cpu_ops.sink.call_args.args[2].dtype == torch.float32
    corrected = torch.sigmoid(-obj.sinks).bfloat16().expand(batch * seq_len, -1)
    expected = obj.module.o_proj(
        corrected[:, :, None].expand(-1, -1, 64).reshape(batch, seq_len, -1)
    )
    torch.testing.assert_close(output, expected)
    state.kv_append_callback.assert_not_called()


@pytest.mark.parametrize("verify", [False, True])
def test_single_token_decode_still_uses_decode_backend(
    monkeypatch, cpu_ops, verify
):
    obj = wrapper()
    state, _ = phase(monkeypatch, 8, 1)
    with no_host_sync(monkeypatch):
        output = obj(torch.zeros(8, 1, 16, dtype=torch.bfloat16), verify=verify)
    assert output[0].shape == (8, 1, 16)
    assert len(cpu_ops.decode) == 1
    assert not cpu_ops.flash
    assert state.kv_append_callback.call_count == (0 if verify else 1)
    torch.testing.assert_close(
        cpu_ops.writes[0]["token_indices"], state.cache_seqlens - 1
    )


@pytest.mark.parametrize("seq_len", [1, 2, 4, 10, 16])
def test_fused_qkv_uses_flat_token_count(monkeypatch, cpu_ops, seq_len):
    obj = wrapper()
    obj._use_wgmma = True
    phase(monkeypatch, 8, seq_len)
    with no_host_sync(monkeypatch):
        result = obj(
            torch.zeros(8, seq_len, 16, dtype=torch.bfloat16), verify=True
        )
    assert result[0].shape == (8, seq_len, 16)
    assert cpu_ops.wgmma == [torch.Size((8 * seq_len, 16))]


def test_implicit_verify_rejects_streamed_attention(monkeypatch, cpu_ops):
    obj = wrapper()
    state, _ = phase(monkeypatch, 1, 4)
    obj.persistent = False
    with pytest.raises(ValueError, match="resident"):
        obj(torch.zeros(1, 4, 16, dtype=torch.bfloat16))
    assert not cpu_ops.writes
    obj.persistent = True
    state.phase = "prefill"
    with pytest.raises(ValueError, match="decode phase"):
        obj(torch.zeros(1, 4, 16, dtype=torch.bfloat16), verify=True)


def test_verify_requires_metadata_and_lse(monkeypatch, cpu_ops):
    obj = wrapper()
    state, _ = phase(monkeypatch, 1, 2)
    hidden = torch.zeros(1, 2, 16, dtype=torch.bfloat16)
    state.cache_seqlens = None
    with pytest.raises(ValueError, match="Verify requires"):
        obj(hidden, verify=True)
    state.cache_seqlens = torch.tensor([65], dtype=torch.int32)
    fa = importlib.import_module("batchgen.ops.attention.gqa.fa_extend")
    monkeypatch.setattr(fa, "_flash_with_kvcache", lambda q, *args, **kwargs: q)
    with pytest.raises(RuntimeError, match="LSE"):
        obj(hidden, verify=True)


def test_microbatch_slots_and_empty_verify(monkeypatch, cpu_ops):
    obj = wrapper()
    state, pages = phase(monkeypatch, 8, 4)
    obj._forward_decode(
        torch.zeros(2, 4, 16, dtype=torch.bfloat16), batch_slice=(3, 5)
    )
    slots = state.gpu_paged_kv_manager.page_table_slot_index_tensor[3:5]
    torch.testing.assert_close(
        cpu_ops.writes[0]["slot_indices"], slots.repeat_interleave(4)
    )
    torch.testing.assert_close(
        cpu_ops.flash[0]["page_table"], pages[slots.long()].repeat_interleave(4, 0)
    )
    empty = torch.empty(0, 4, 16, dtype=torch.bfloat16)
    assert obj._forward_decode(empty, verify=True)[0] is empty
    assert len(cpu_ops.writes) == 1


@pytest.mark.parametrize("batch", [1, 8, 32])
@pytest.mark.parametrize("k", [1, 3, 9, 15])
def test_full_verify_output_dimensions(monkeypatch, batch, k):
    # Expanded BF16 head output avoids allocating the released weight matrix.
    class ShapeHead(nn.Module):
        def forward(self, x):
            return x[..., :1].expand(*x.shape[:2], 201088)

    model = target(hidden=2880, vocab=1)
    model.lm_head = ShapeHead()
    model.config.vocab_size = model.vocab_size = 201088
    with torch.no_grad(), no_host_sync(monkeypatch):
        logits, captures = model.verify_forward(
            torch.zeros(batch, k + 1, dtype=torch.long),
            capture_layer_indices=EAGLE_LAYERS,
        )
    assert logits.shape == (batch, k + 1, 201088)
    assert logits.dtype == torch.float32
    for idx in EAGLE_LAYERS:
        assert captures[idx].shape == (batch, k + 1, 2880)
        assert captures[idx].dtype == torch.bfloat16
    assert all(layer.seen_verify == [True] for layer in model.model.layers)


def test_real_decoder_and_moe_flatten_verify(monkeypatch, cpu_ops):
    model = target(layers=2)
    phase(monkeypatch, 8, 4)
    seen = []
    layers = []
    for idx in range(2):
        layer = modeling.GptOssDecoderLayer.__new__(modeling.GptOssDecoderLayer)
        nn.Module.__init__(layer)
        layer.layer_idx = idx
        layer.input_layernorm = modeling.RMSNorm(16)
        layer.post_attention_layernorm = modeling.RMSNorm(16)
        layer.self_attn = wrapper(idx)
        layer.cuda_graph_manager = Mock()
        layer._full_attn_segment_name = "single_token_attention"
        layer._moe_segment_name = "single_token_moe"
        layer.mlp = modeling.GptOssMoEDecode.__new__(modeling.GptOssMoEDecode)
        nn.Module.__init__(layer.mlp)
        layer.mlp.ep_enabled = False

        def route(x):
            seen.append(tuple(x.shape))
            return torch.zeros_like(x)

        layer.mlp._forward_local = route
        layers.append(layer)
    model.model.layers = nn.ModuleList(layers)
    with torch.no_grad(), no_host_sync(monkeypatch):
        logits, captures = model.verify_forward(
            torch.zeros(8, 4, dtype=torch.long), capture_layer_indices=(0, 1)
        )
    assert logits.shape == (8, 4, 29)
    assert seen == [(32, 16), (32, 16)]
    assert captures[0].shape == (8, 4, 16)
    for layer in layers:
        layer.cuda_graph_manager.replay.assert_not_called()


def test_target_interface_and_k_zero(monkeypatch):
    model = target(hidden=2880, vocab=1)
    model.config.vocab_size = 201088
    interface = model.get_spec_target_interface()
    assert interface["embed_tokens"] is model.model.embed_tokens
    assert interface["lm_head"] is model.lm_head
    assert all(
        callable(interface[name])
        for name in ("embed_tokens", "lm_head", "verify_forward")
    )
    assert (
        interface["hidden_size"],
        interface["num_layers"],
        interface["vocab_size"],
    ) == (2880, 36, 201088)
    assert interface["has_linear_attention_state"] is False
    with torch.no_grad(), no_host_sync(monkeypatch):
        logits, captures = interface["verify_forward"](
            torch.zeros(1, 1, dtype=torch.long)
        )
    assert captures == {}
    assert logits.dtype == torch.float32
    with pytest.raises(ValueError, match="shape"):
        model.verify_forward(torch.zeros(2, dtype=torch.long))


def graph_target(layers=36):
    model = target(layers=layers)
    replacements = []
    for idx in range(layers):
        layer = nn.Module()
        layer.self_attn = wrapper(idx)
        layer.input_layernorm = modeling.RMSNorm(16)
        layer.post_attention_layernorm = modeling.RMSNorm(16)
        layer.mlp = TimesTwo()
        replacements.append(layer)
    model.model.layers = nn.ModuleList(replacements)
    return model


@pytest.mark.parametrize("taps", [(), released_taps("eagle3"), released_taps("dflash")])
def test_graph_specs_and_static_residual_copies(monkeypatch, cpu_ops, taps):
    model = graph_target()
    phase(monkeypatch, 8, 1)
    segment = WholeModelSegment(
        model,
        None,
        None,
        torch.device("cpu"),
        4,
        29,
        16,
        max_bucket_size=8,
        capture_layer_indices=taps,
    )
    specs = segment.get_static_output_specs(8)
    keys = {f"capture_layer_{idx:03d}_hidden" for idx in taps}
    assert set(specs) == {"logits"} | keys
    for key in keys:
        assert specs[key].shape == ("batch_size", 1, 16)
        assert specs[key].dtype == torch.bfloat16
    segment.setup_static_buffers(8)
    ptrs = {
        idx: buf.data_ptr() for idx, buf in segment._capture_buffers.items()
    }
    segment.setup_static_buffers(1)
    assert ptrs == {
        idx: buf.data_ptr() for idx, buf in segment._capture_buffers.items()
    }
    observed = {}
    final_inputs = []
    model.model.norm.register_forward_pre_hook(
        lambda module, args: final_inputs.append(args[0].clone())
    )
    inputs = dict(
        input_ids=torch.zeros(8, 1, dtype=torch.long),
        cache_seqlens=torch.full((8,), 64, dtype=torch.int32),
        page_table=torch.arange(32, dtype=torch.int32).view(8, 4),
        slot_indices=torch.arange(8, dtype=torch.int32),
    )
    # Capture residual + MLP output at each layer using the mocked fused norm.
    fused = importlib.import_module("batchgen.ops.attention.fused_kernels")
    add_norm = fused.cuda_add_rmsnorm
    layer_counter = []

    def observe(x, y, weight, eps):
        normed, residual = add_norm(x, y, weight, eps)
        idx = len(layer_counter)
        layer_counter.append(idx)
        observed[idx] = residual + normed * 2
        return normed, residual

    monkeypatch.setattr(fused, "cuda_add_rmsnorm", observe)
    with torch.no_grad(), no_host_sync(monkeypatch):
        outputs = segment.forward(**inputs)
    assert set(outputs) == {"logits"} | keys
    assert outputs["logits"].shape == (8, 29)
    assert outputs["logits"].dtype == torch.bfloat16
    for idx in taps:
        captured = outputs[f"capture_layer_{idx:03d}_hidden"]
        assert captured.data_ptr() == ptrs[idx]
        torch.testing.assert_close(captured, observed[idx])
    if 35 in taps:
        torch.testing.assert_close(
            outputs["capture_layer_035_hidden"], final_inputs[0]
        )
    if taps:
        saved = {idx: segment._capture_buffers[idx].clone() for idx in taps}
        layer_counter.clear()
        with torch.no_grad():
            segment.forward(
                **{name: value[:1] for name, value in inputs.items()}
            )
        for idx in taps:
            torch.testing.assert_close(
                segment._capture_buffers[idx][1:], saved[idx][1:]
            )


def test_graph_rejects_invalid_taps(cpu_ops):
    with pytest.raises(ValueError, match="capture_layer_indices"):
        WholeModelSegment(
            graph_target(5),
            None,
            None,
            torch.device("cpu"),
            4,
            29,
            16,
            capture_layer_indices=EAGLE_LAYERS,
        )


def test_adapter_threads_capture_configuration(cpu_ops):
    from batchgen.cuda_graph.graph_manager import BatchSizeBucketing

    config = GptOss120BConfig()
    adapter = GptOssCudaGraphAdapter(
        model_config=config,
        engine_config=None,
        world_size=1,
        rank=0,
        capture_layer_indices=EAGLE_LAYERS,
    )
    manager = SimpleNamespace(config=SimpleNamespace(page_size_tokens=64))
    bundle = adapter.build_segments(
        model=graph_target(),
        bucketing=BatchSizeBucketing([1, 8]),
        gpu_kv_manager=manager,
        world_size=1,
        rank=0,
        device=torch.device("cpu"),
        max_seqlen_cap=512,
    )
    assert bundle.whole_model.capture_layer_indices == EAGLE_LAYERS
    assert (
        adapter.capture_signature(
            bucket=8, gpu_kv_manager=manager, max_seqlen=512
        )[-1]
        == EAGLE_LAYERS
    )
    with pytest.raises(ValueError, match="whole-model"):
        GptOssCudaGraphAdapter(
            model_config=config,
            engine_config=None,
            world_size=1,
            rank=0,
            capture_layer_indices=EAGLE_LAYERS,
            use_whole_model=False,
        )


def test_released_shape_and_precision_contract():
    cfg = GptOss120BConfig()
    assert (cfg.num_hidden_layers, cfg.hidden_size, cfg.vocab_size) == (
        36,
        2880,
        201088,
    )
    assert (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim) == (
        64,
        8,
        64,
    )
    assert (
        cfg.num_local_experts,
        cfg.num_experts_per_tok,
        cfg.sliding_window,
    ) == (128, 4, 128)
    assert cfg.quantization == "mxfp4"
    assert cfg.pre_dequantize_weights is False


@pytest.mark.parametrize("width", [4, 10])
def test_blackwell_verify_wrapper_consumes_prepared_plan(monkeypatch, cpu_ops, width):
    from batchgen.ops.attention.gqa import flashinfer_gqa as fi

    class PagedWrapper:
        def __init__(self, workspace, **kwargs):
            self.plan_calls = 0
            self.run_calls = 0
        def plan(self, *args, **kwargs):
            assert all(v.device.type == 'cpu' for v in args if isinstance(v, torch.Tensor))
            self.plan_calls += 1
        def run(self, q, kv, *, return_lse):
            assert return_lse
            self.run_calls += 1
            return torch.ones_like(q), torch.zeros(q.shape[:2], dtype=torch.float32)

    monkeypatch.setitem(sys.modules, 'flashinfer', SimpleNamespace(
        __version__='0.7.1', BatchPrefillWithPagedKVCacheWrapper=PagedWrapper,
    ))
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda: (10, 3))
    obj = wrapper()
    state, pages = phase(monkeypatch, 2, width)
    table = pages.flip(0).repeat_interleave(width, 0)
    lengths = (state.cache_seqlens[:, None] - width + torch.arange(1, width + 1)).flatten()
    plan = fi.prepare_paged(torch.arange(2 * width + 1, dtype=torch.int32), table, lengths,
        page_size=64, num_q_heads=4, num_kv_heads=2, head_dim=4,
        dtype=torch.bfloat16, device='cpu', softmax_scale=obj.scale, sliding_window=128)
    state.flashinfer_plans = {128: plan}
    with no_host_sync(monkeypatch):
        output, _, _ = obj(torch.zeros(2, width, 16, dtype=torch.bfloat16), verify=True)
    assert output.shape == (2, width, 16)
    assert plan.wrapper.plan_calls == plan.wrapper.run_calls == 1
    assert not cpu_ops.flash  # The Hopper callable is never reached.


@pytest.mark.parametrize("width", [4, 10])
@pytest.mark.parametrize("layer_idx", [0, 1])
@pytest.mark.parametrize("bounded", [False, True])
def test_blackwell_verify_omits_layer_metadata_preserving_output_and_kv(
    monkeypatch, cpu_ops, width, layer_idx, bounded,
):
    from contextlib import nullcontext

    from batchgen.ops.attention.gqa import fa_extend, flashinfer_gqa as fi
    from batchgen.models.spec_verify_contexts import (
        BoundedVerifyWriter, bind_gpt_verify_context,
    )

    batch = 3
    obj = wrapper(layer_idx)
    state, pages = phase(monkeypatch, batch, width)
    manager = state.gpu_paged_kv_manager
    slots = manager.page_table_slot_index_tensor
    prefix = torch.tensor([63, 64, 127], dtype=torch.int32)
    widths = torch.tensor([width, 2, 0] if bounded else [width] * batch, dtype=torch.int32)
    state.cache_seqlens = prefix + width
    positions = prefix[:, None] + torch.arange(width, dtype=torch.int32)
    lengths = torch.minimum(positions + 1, (prefix + widths)[:, None])
    lengths = torch.where(widths[:, None] > 0, lengths, 0)
    k_cache, v_cache, _ = manager.get_layer_kv_with_page_table(layer_idx)
    writes = []

    def write(key, value, layer, row_slots, starts=None, *, token_indices=None,
              valid_token_widths=None, scale_tensor=None):
        pos = (starts[:, None] + torch.arange(width, dtype=torch.int32) if token_indices is None
               else token_indices.reshape(batch, width))
        writes.append(tuple(t.clone() for t in (key, value, row_slots, pos, valid_token_widths)))
        valid = torch.arange(width)[None] < valid_token_widths[:, None]
        physical = pages[row_slots.long()].gather(1, pos.long() // 64)
        k_cache[physical[valid], pos[valid] % 64] = key[valid]
        v_cache[physical[valid], pos[valid] % 64] = value[valid]

    manager.update_layer_decode_tokens = write
    view = SimpleNamespace(
        draft_k=width - 1, write_widths=widths,
        state=SimpleNamespace(cache_seqlens=prefix),
        plan=SimpleNamespace(batch_key=tuple(range(batch)), ctx_upper=(64, 65, 128)),
    )
    context = BoundedVerifyWriter(view, manager, None, Mock())
    hidden = torch.arange(batch * width * 16).reshape(batch, width, 16).bfloat16() / 128

    class PagedWrapper:
        def __init__(self, workspace, **kwargs):
            pass

        def plan(self, *args, **kwargs):
            pass

        def run(self, q, kv, *, return_lse):
            return torch.ones_like(q), torch.zeros(q.shape[:2], dtype=torch.float32)

    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(
        __version__="0.7.1", BatchPrefillWithPagedKVCacheWrapper=PagedWrapper))
    monkeypatch.setattr(fi, "workspace", lambda device: torch.empty(1, dtype=torch.uint8))
    plan = fi.prepare_paged(
        torch.arange(batch * width + 1, dtype=torch.int32),
        pages[slots.long()].repeat_interleave(width, 0), lengths.flatten(),
        page_size=64, num_q_heads=4, num_kv_heads=2, head_dim=4,
        dtype=torch.bfloat16, device="cpu", softmax_scale=obj.scale,
        sliding_window=obj.sliding_window,
    )
    extend = fa_extend.gqa_extend_fa

    def attend(**kwargs):
        if kwargs["flashinfer_plan"] is not None:
            assert kwargs["page_table"] is None
            assert kwargs["cu_seqlens_q"] is None
            assert kwargs["cache_seqlens"] is None
        output, lse = extend(**kwargs)
        # Exercise the wrapper's mask even if a backend emits NaN for empty rows.
        return output.masked_fill(lengths.flatten()[:, None, None] == 0, torch.nan), lse

    monkeypatch.setattr(fa_extend, "gqa_extend_fa", attend)
    index_select, repeat = torch.Tensor.index_select, torch.Tensor.repeat_interleave
    arange = torch.arange

    def select(tensor, *args, **kwargs):
        assert not (tensor.ndim == 2 and tensor.dtype == torch.int32), "per-layer page selection"
        return index_select(tensor, *args, **kwargs)

    def repeat_rows(tensor, *args, **kwargs):
        assert not (tensor.ndim == 2 and tensor.dtype == torch.int32), "per-layer page repetition"
        return repeat(tensor, *args, **kwargs)

    def query_offsets(*args, **kwargs):
        assert args != (batch * width + 1,), "per-layer cu_seqlens_q"
        return arange(*args, **kwargs)

    results = []
    for blackwell in (False, True):
        monkeypatch.setattr(fi, "is_blackwell", lambda blackwell=blackwell: blackwell)
        state.flashinfer_plans = {obj.sliding_window: plan} if blackwell else None
        k_cache.fill_(-42)
        v_cache.fill_(-42)
        with monkeypatch.context() as guard:
            if blackwell:
                guard.setattr(torch.Tensor, "index_select", select)
                guard.setattr(torch.Tensor, "repeat_interleave", repeat_rows)
                guard.setattr(torch, "arange", query_offsets)
            with torch.no_grad(), no_host_sync(monkeypatch), (
                bind_gpt_verify_context(context) if bounded else nullcontext()
            ):
                output, _, _ = obj(hidden, verify=True)
        results.append((output, k_cache.clone(), v_cache.clone()))
    for actual, expected in zip(results[1], results[0]):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual, expected in zip(writes[1], writes[0]):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(writes[1][2], slots)
    torch.testing.assert_close(writes[1][3], positions)
    torch.testing.assert_close(writes[1][4], widths)
    if bounded:
        torch.testing.assert_close(results[1][0][-1], obj.module.o_proj.bias.expand(width, -1), rtol=0, atol=0)
        untouched = pages[slots[-1].long()].long()
        assert torch.all(results[1][1][untouched] == -42)
        assert torch.all(results[1][2][untouched] == -42)
    state.kv_append_callback.assert_not_called()


@pytest.mark.parametrize("k", [3, 9])
@pytest.mark.parametrize("rank", range(8))
@pytest.mark.parametrize("fused_qkv", [False, True])
def test_verify_rope_uses_launch_bound_with_unretired_page_crossing(
    monkeypatch, cpu_ops, k, rank, fused_qkv,
):
    from batchgen.models.spec_verify_contexts import (
        BoundedVerifyWriter, bind_gpt_verify_context,
    )

    batch, width = 4, k + 1
    obj = wrapper()
    obj._use_wgmma = fused_qkv
    state, _ = phase(monkeypatch, batch, width)
    # All 32 prompt lengths, including both endpoints, are exercised in
    # rank-local groups. Each rank crosses 64-token boundaries during the run.
    starts = torch.linspace(1036, 1348, 32).long()[rank * batch:(rank + 1) * batch]
    rotary = obj.module.rotary_emb
    rotary.cos_cached = torch.arange(4096, dtype=torch.bfloat16)[:, None].expand(4096, 4)
    rotary.sin_cached = -rotary.cos_cached
    rotary.max_seq_len_cached = 4096
    pool = state.gpu_paged_kv_manager
    pages = torch.arange(batch * 32, dtype=torch.int32).reshape(batch, 32)
    cache = torch.zeros(batch * 32, 64, 2, 4, dtype=torch.bfloat16)
    pool.get_layer_kv_with_page_table = lambda _: (cache, cache, pages)
    writes = []
    pool.update_layer_decode_tokens = lambda *a, **kw: writes.append((a, kw))
    crossed = torch.zeros(batch, dtype=torch.bool)
    for iteration in range(1, 13):
        prefix = starts + (iteration - 1) * width
        # CPU counters normally retire promptly; iteration 9 leaves the
        # preceding result pending. Launch bounds include that pending step.
        retired = prefix - (width if iteration == 9 else 0)
        state.max_seqlen = int(retired.max()) + 1
        view = SimpleNamespace(
            draft_k=k,
            plan=SimpleNamespace(batch_key=tuple(range(batch)), ctx_upper=tuple(int(x) + 1 for x in prefix)),
            state=SimpleNamespace(cache_seqlens=prefix.to(torch.int32)),
            write_widths=torch.full((batch,), width, dtype=torch.int32),
        )
        context = BoundedVerifyWriter(view, pool, None, lambda *a, **kw: None)
        with no_host_sync(monkeypatch), bind_gpt_verify_context(context):
            output, _, _ = obj(torch.zeros(batch, width, 16, dtype=torch.bfloat16), verify=True)
        positions = prefix[:, None] + torch.arange(width)
        assert output.shape == (batch, width, 16)
        cos, sin = cpu_ops.rope[-1]
        torch.testing.assert_close(cos.reshape(batch, width, -1), rotary.cos_cached[positions].bfloat16())
        torch.testing.assert_close(sin.reshape(batch, width, -1), rotary.sin_cached[positions].bfloat16())
        torch.testing.assert_close(cpu_ops.flash[-1]["cache_seqlens"], (positions + 1).flatten().int())
        table = cpu_ops.flash[-1]["page_table"]
        physical = table.gather(1, (positions.flatten() // 64)[:, None])
        expected = pages[pool.page_table_slot_index_tensor.long()].gather(1, positions // 64)
        torch.testing.assert_close(physical.flatten(), expected.flatten())
        assert bool(((physical >= 0) & (physical < cache.shape[0])).all())
        crossed |= (prefix + width) // 64 > starts // 64
    assert bool(crossed.any())


@pytest.mark.parametrize("k", [3, 9])
def test_verify_twelve_steps_share_two_plans_across_all_layers(monkeypatch, cpu_ops, k):
    from batchgen.models import attention_plans
    from batchgen.models.wrappers import phase_state
    from batchgen.ops.attention.gqa import flashinfer_gqa as fi
    from batchgen.ops.attention import flashinfer_plan as fi_plan
    from batchgen.models.spec_verify_contexts import BoundedVerifyWriter

    wrappers = []
    class PagedWrapper:
        def __init__(self, workspace, **kwargs):
            self.plans = self.runs = 0
            wrappers.append(self)
        def plan(self, *args, **kwargs):
            assert all(value.device.type == "cpu" for value in args if isinstance(value, torch.Tensor))
            self.plans += 1
        def run(self, q, kv, *, return_lse):
            self.runs += 1
            return torch.ones_like(q), torch.zeros(q.shape[:2], dtype=torch.float32)

    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(
        __version__="0.7.1", BatchPrefillWithPagedKVCacheWrapper=PagedWrapper))
    monkeypatch.setattr(fi_plan, "is_blackwell", lambda: True)
    monkeypatch.setattr(fi_plan, "workspace", lambda device: torch.empty(1, dtype=torch.uint8))
    state, _ = phase(monkeypatch, 4, k + 1)
    table = torch.arange(4 * 32, dtype=torch.int32).reshape(4, 32)
    manager = state.gpu_paged_kv_manager
    manager.export_cpu_page_table = lambda ids: table
    manager.get_active_page_table = lambda ids: table
    model = SimpleNamespace(layers=[SimpleNamespace(self_attn=wrapper(layer)) for layer in range(36)])
    monkeypatch.setattr(phase_state, "bind_step", lambda owner, **kw: vars(state).update(kw))
    starts = torch.tensor([1036, 1060, 1276, 1348], dtype=torch.int32)
    cache = torch.zeros(128, 64, 2, 4, dtype=torch.bfloat16)
    q = torch.zeros(4 * (k + 1), 4, 4, dtype=torch.bfloat16)
    for iteration in range(12):
        prefix = starts + iteration * (k + 1)
        view = SimpleNamespace(
            plan=SimpleNamespace(batch_key=(0, 1, 2, 3), ctx_upper=tuple(int(x) + 1 for x in prefix),
                                 kv_token_budgets=(1536,) * 4),
            state=SimpleNamespace(cache_seqlens=prefix),
            write_widths=torch.full((4,), k + 1, dtype=torch.int32),
        )
        attention_plans.prepare_gqa(model, device="cpu", dtype=torch.bfloat16, batch=4,
            query_length=k + 1, verify_context=BoundedVerifyWriter(view, manager, None, Mock()))
        with no_host_sync(monkeypatch):
            for layer in model.layers:
                plan = state.flashinfer_plans[layer.self_attn.sliding_window]
                output, _ = fi.paged(q, cache, cache, flashinfer_plan=plan,
                    sliding_window=layer.self_attn.sliding_window, sinks=layer.self_attn.sinks)
                assert output.shape == q.shape
        assert len(wrappers) == 2
        assert sum(w.plans for w in wrappers) == 2
    assert sum(w.runs for w in wrappers) == 12 * 36
