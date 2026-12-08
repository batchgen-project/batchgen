"""Released BF16 inventories, real safetensors parsing and CPU target integration.

The full-size tests use sparse zero payloads and FakeTensor CPU execution after
the real safetensors reader: they prove geometry and wiring, not trained-weight
quality. Numerical checks use ordinary CPU tensors and independent HF modules.
"""

from dataclasses import replace
import json
import math
from pathlib import Path
import struct
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode, unset_fake_temporarily
from safetensors import safe_open
from safetensors import torch as safetensors_torch
from transformers.modeling_rope_utils import (
    _compute_llama3_parameters, _compute_yarn_parameters,
)
from transformers.models.llama.modeling_llama import LlamaRMSNorm
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

from tests.triton_cpu_stub import install_triton_cpu_stub
install_triton_cpu_stub()
from tests.models.test_gpt_oss_spec_seam import target, no_host_sync
from tests.speculative.test_stage5_algorithms import make_view
from batchgen.contracts.spec_algorithm import SpecVerifyResult
from batchgen.speculative.algorithms.common import RMSNorm, Rotary, project_target_logits
from batchgen.speculative.algorithms.eagle3 import Eagle3Algorithm
from batchgen.speculative.algorithms.dflash import DFlashAlgorithm
from batchgen.speculative.composition import target_engine
from batchgen.speculative.serving import resolve_serving_spec_settings
from batchgen.speculative.vanilla_adapter import DecodeTensorState


FIXTURES = Path(__file__).with_name("fixtures")
ALGORITHMS = {"eagle3": Eagle3Algorithm, "dflash": DFlashAlgorithm}


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("CUDA execution is forbidden in released checkpoint tests")
    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    monkeypatch.setattr(torch.cuda, "init", forbidden)
    monkeypatch.setattr(torch.cuda, "synchronize", forbidden)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def inventory(name):
    return json.loads((FIXTURES / f"gpt_oss_{name}_tensors.json").read_text())


def config(name):
    return json.loads((FIXTURES / f"gpt_oss_{name}_config.json").read_text())


def checkpoint(path, name, *, values=None, tensors=None):
    """Write valid safetensors offsets and sparse BF16 payloads, with no GB writes."""
    tensors = inventory(name) if tensors is None else tensors
    (path / "config.json").write_text(json.dumps(config(name) if values is None else values))
    header, offset = {}, 0
    for key, spec in tensors.items():
        size = math.prod(spec["shape"]) * {"BF16": 2, "F32": 4}[spec["dtype"]]
        header[key] = dict(spec, data_offsets=[offset, offset + size])
        offset += size
    data = json.dumps(header).encode()
    data += b" " * (-len(data) % 8)
    with (path / "model.safetensors").open("wb") as file:
        file.write(struct.pack("<Q", len(data)))
        file.write(data)
        file.truncate(8 + len(data) + offset)


def settings(path, name, k):
    return resolve_serving_spec_settings(model_name="openai/gpt-oss-120b", algorithm=name,
        draft_path=str(path), num_tokens=k)


def fake_payloads(monkeypatch, mode):
    """Keep real file/key/dtype/shape validation; replace only tensor computation."""
    reader = safetensors_torch.load_file
    loaded = []
    def read(*args, **kwargs):
        with unset_fake_temporarily():
            state = reader(*args, **kwargs)
        loaded.append({key: (tuple(value.shape), value.dtype) for key, value in state.items()})
        return {key: mode.from_tensor(value) for key, value in state.items()}
    monkeypatch.setattr(safetensors_torch, "load_file", read)
    return loaded


@pytest.mark.parametrize("name", ALGORITHMS)
@pytest.mark.parametrize("k", [3, 9])
def test_exact_headers_load_draft_capture_verify_and_commit(tmp_path, monkeypatch, name, k):
    checkpoint(tmp_path, name)
    declared = inventory(name)
    with safe_open(str(tmp_path / "model.safetensors"), framework="pt", device="cpu") as file:
        assert set(file.keys()) == set(declared)
        for key, spec in declared.items():
            assert file.get_slice(key).get_shape() == spec["shape"]
            assert file.get_slice(key).get_dtype() == spec["dtype"] == "BF16"
    resolved = settings(tmp_path, name, k)
    cfg = resolved.config
    assert cfg.hidden_size == 2880 and cfg.vocab_size == 201088
    assert cfg.rms_norm_eps == 1e-5
    assert cfg.hidden_state_layers == resolved.capture_layer_indices
    assert len(declared) == (12 if name == "eagle3" else 123)
    if name == "eagle3":
        assert cfg.intermediate_size == 17280
        assert cfg.draft_vocab_size == 0 and not cfg.attention_bias
        assert cfg.use_aux_hidden_state and cfg.use_input_layernorm_in_first_layer
        assert cfg.use_last_layernorm and not cfg.use_mtp_layernorm
    else:
        assert cfg.num_layers == 8 and cfg.block_size == 10
        assert cfg.mask_token_id == 200000 and cfg.use_qk_norm and cfg.attention_bias
        assert cfg.fused_context and not cfg.sample_from_anchor
    with FakeTensorMode() as mode:
        loaded = fake_payloads(monkeypatch, mode)
        model = target(hidden=2880, vocab=201088)
        model.model.embed_tokens = nn.Embedding(201088, 2880, dtype=torch.bfloat16)
        interface = model.get_spec_target_interface()
        assert interface["num_layers"] == 36
        algorithm = ALGORITHMS[name](cfg, max_cache_tokens=32)
        engine = target_engine(interface, model_name="openai/gpt-oss-120b",
                               device="cpu", dtype=torch.bfloat16, bindings={})
        algorithm.load(engine, str(tmp_path))
        assert loaded == [{key: (tuple(spec["shape"]), torch.bfloat16)
                           for key, spec in declared.items()}]
        expected = {key.replace("midlayer.", "layers.0."): spec for key, spec in declared.items()}
        actual = algorithm.head.state_dict()
        assert set(actual) == set(expected)
        for key, value in actual.items():
            assert list(value.shape) == expected[key]["shape"]
            assert value.dtype == torch.bfloat16
        assert algorithm.target_embed_tokens is model.model.embed_tokens
        assert algorithm.target_lm_head is model.lm_head
        assert not any("embed_tokens" in key or "lm_head" in key or key in ("d2t", "t2d") for key in actual)
        blocks = []
        algorithm.head.register_forward_pre_hook(lambda module, args: blocks.append(args[0].shape))
        ids = torch.zeros(2, 3, dtype=torch.int64)
        with torch.no_grad(), no_host_sync(monkeypatch):
            _, taps = model.verify_forward(ids, capture_layer_indices=resolved.capture_layer_indices)
            state = DecodeTensorState((7, 9), (1, 1), torch.full((2,), 3, dtype=torch.int32),
                torch.full((2,), 24, dtype=torch.int32), torch.zeros(2, dtype=torch.bool),
                torch.ones(2, dtype=torch.int64), taps)
            algorithm.on_prefill(NS(state=state, input_ids=ids), taps, state.last_tokens)
            for _ in range(2):
                view = make_view(state, k)
                proposal = algorithm.propose(view, state.hidden_taps, state.last_tokens)
                assert proposal.tokens.shape == (2, k) and proposal.tokens.dtype == torch.int64
                verify_ids = torch.cat((state.last_tokens[:, None], proposal.tokens), 1)
                logits, captures = interface["verify_forward"](
                    verify_ids, capture_layer_indices=resolved.capture_layer_indices)
                assert logits.shape == (2, k + 1, 201088) and logits.dtype == torch.float32
                for hidden in captures.values():
                    assert hidden.shape == (2, k + 1, 2880) and hidden.dtype == torch.bfloat16
                verified = SpecVerifyResult(logits=logits, hidden_taps=captures)
                accepted = algorithm.accept(proposal, verified, view)
                algorithm.on_commit(view, accepted, verified)
                last = accepted.tokens.gather(1, (accepted.counts.long() - 1).clamp_min(0)[:, None])[:, 0]
                state = replace(state, cache_seqlens=state.cache_seqlens + accepted.counts.to(torch.int32),
                                remaining_budget=state.remaining_budget - accepted.counts.to(torch.int32),
                                last_tokens=torch.where(accepted.counts > 0, last, state.last_tokens),
                                hidden_taps=algorithm._last_taps(state.batch_key))
        assert all(layer.seen_verify == [True, True, True] for layer in model.model.layers)
        if name == "dflash":
            assert blocks == [(2, 10), (2, 10)]


@pytest.mark.parametrize("name,key", [
    ("eagle3", "midlayer.hidden_norm.weight"),
    ("eagle3", "midlayer.input_layernorm.weight"),
    ("eagle3", "norm.weight"),
    ("dflash", "layers.7.self_attn.o_proj.bias"),
    ("dflash", "layers.0.self_attn.q_norm.weight"),
    ("dflash", "layers.3.self_attn.k_norm.weight"),
])
@pytest.mark.parametrize("mutation", ["missing", "shape", "dtype"])
def test_exact_inventory_rejects_corruption(tmp_path, monkeypatch, name, key, mutation):
    tensors = inventory(name)
    if mutation == "missing":
        del tensors[key]
    elif mutation == "shape":
        tensors[key]["shape"] = [1]
    else:
        tensors[key]["dtype"] = "F32"
    checkpoint(tmp_path, name, tensors=tensors)
    cfg = settings(tmp_path, name, 3).config
    with FakeTensorMode() as mode:
        fake_payloads(monkeypatch, mode)
        engine = NS(model_name="gpt-oss-120b", has_linear_attention_state=False,
                    device="cpu", dtype=torch.bfloat16,
                    target_embed_tokens=lambda x: x, target_lm_head=lambda x: x)
        with pytest.raises(ValueError, match="checkpoint"):
            ALGORITHMS[name](cfg).load(engine, str(tmp_path))


@pytest.mark.parametrize("flag,value", [
    ("use_aux_hidden_state", False), ("use_input_layernorm_in_first_layer", False),
    ("use_last_layernorm", False), ("use_mtp_layernorm", True),
    ("use_last_layernorm", 1),
])
def test_eagle_never_silently_ignores_architecture_flags(tmp_path, flag, value):
    values = config("eagle3")
    values["eagle_config"][flag] = value
    checkpoint(tmp_path, "eagle3", values=values)
    with pytest.raises(ValueError, match=flag):
        settings(tmp_path, "eagle3", 3)


@pytest.mark.parametrize("name", ALGORITHMS)
def test_conflicting_checkpoint_fields_and_wrong_architecture_fail(tmp_path, name):
    for changes, error in [({"rope_scaling_factor": 2}, "conflicting"),
                           ({"hidden_state_layers": [0, 1, 2]}, "conflicting"),
                           ({"architectures": ["UnsupportedDraft"]}, "architecture")]:
        checkpoint(tmp_path, name, values=dict(config(name), **changes))
        with pytest.raises(ValueError, match=error):
            settings(tmp_path, name, 3)


@pytest.mark.parametrize("reference", [LlamaRMSNorm, Qwen3RMSNorm])
def test_bf16_norm_matches_released_rounding(reference):
    torch.manual_seed(541)
    actual = RMSNorm(64, 1e-5).bfloat16()
    expected = reference(64, eps=1e-5).bfloat16()
    with torch.no_grad():
        actual.weight.copy_(torch.randn(64, dtype=torch.bfloat16))
        expected.weight.copy_(actual.weight)
    x = torch.randn(2, 10, 64, dtype=torch.bfloat16)
    torch.testing.assert_close(actual(x), expected(x), rtol=0, atol=0)


@pytest.mark.parametrize("name", ALGORITHMS)
def test_exact_rope_parameters_match_hf_frequencies(name):
    torch.manual_seed(735)
    values = config(name)
    rope = values["rope_scaling"]
    hf = NS(**values, max_position_embeddings=int(rope["factor"] * rope["original_max_position_embeddings"]))
    method = _compute_llama3_parameters if name == "eagle3" else _compute_yarn_parameters
    frequency, scale = method(hf, torch.device("cpu"))
    rotary = Rotary(64, values["rope_theta"], rope["factor"], rope_type=rope["rope_type"],
        original_context=rope["original_max_position_embeddings"],
        low_freq_factor=rope.get("low_freq_factor", 1), high_freq_factor=rope.get("high_freq_factor", 4),
        beta_fast=rope.get("beta_fast", 32), beta_slow=rope.get("beta_slow", 1),
        truncate=rope.get("truncate", True)).bfloat16()
    x = torch.randn(1, 5, 8, 64, dtype=torch.bfloat16)
    positions = torch.tensor([[0, 4096, 8192, 65536, 131071]])
    angles = positions.float()[..., None, None] * frequency
    a, b = x.float().chunk(2, -1)
    cos, sin = angles.cos() * scale, angles.sin() * scale
    expected = torch.cat((a * cos - b * sin, b * cos + a * sin), -1).bfloat16()
    torch.testing.assert_close(rotary(x, positions), expected, rtol=0, atol=0)


def test_borrowed_head_preserves_positions_and_rejects_local_vocab():
    hidden = torch.randn(2, 10, 16, dtype=torch.bfloat16)
    weight = torch.randn(31, 16, dtype=torch.bfloat16)
    # Some target heads select their final position; singleton position views
    # preserve the full block without inspecting or copying target weights.
    head = lambda x: torch.nn.functional.linear(x[:, -1:], weight)
    expected = torch.nn.functional.linear(hidden, weight)
    torch.testing.assert_close(project_target_logits(hidden, head, 31), expected)
    for wrong in (lambda x: head(x)[..., :16], lambda x: head(x).transpose(0, 1)):
        with pytest.raises(ValueError, match="complete global vocabulary"):
            project_target_logits(hidden, wrong, 31)
