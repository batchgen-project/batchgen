# Copyright (c) 2025-2026 BatchGen Team
# Licensed under the Apache License, Version 2.0

"""Exercise both worker prefill layouts, a real decoder layer and phase changes on CPU."""

import sys
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from PIL import Image

from batchgen.models.moonshotai.kimi_k3.tokenizer import KimiK3Tokenizer
from batchgen.models.moonshotai.kimi_linear import Parallel_Strategy_Manager as psm
from batchgen.models.moonshotai.kimi_linear.block_residual import BlockResidualBuffer
from batchgen.models.moonshotai.kimi_linear.config import KimiLinearConfig
from batchgen.models.moonshotai.kimi_linear.k3.vision import KimiK3VisionTower, MoonViTV2Config
from batchgen.models.moonshotai.kimi_linear.vocab_parallel import (
    VocabParallelEmbedding,
    VocabParallelLMHead,
)
from batchgen.worker.prefill_engine import PrefillEngine, _prefill_media
from tests.kimi_k3_oracle_assets import fla_cpu_shim


VISION = MoonViTV2Config(
    vt_num_hidden_layers=1, vt_hidden_size=8, vt_intermediate_size=12,
    vt_num_attention_heads=2, qkv_hidden_size=16,
    init_pos_emb_height=4, init_pos_emb_width=4, mm_hidden_size=8, text_hidden_size=8,
)


@pytest.fixture(scope="module")
def prompt():
    images = [Image.new("RGB", (56, 28), "red"), Image.new("RGB", (28, 28), "blue")]
    ids, types, payload = KimiK3Tokenizer().prepare_chat_inputs([{
        "role": "user", "content": [
            {"type": "image", "image": images[0]},
            {"type": "text", "text": "Compare with"},
            {"type": "image", "image": images[1]},
        ],
    }])
    return torch.tensor(ids), types, payload


@pytest.fixture
def model():
    # The dense MLA layer below doesn't invoke FLA. Use the existing CPU
    # shim for the import of the optional KDA kernels only.
    with patch.dict(sys.modules):
        fla_cpu_shim.install()
        from batchgen.models.moonshotai.kimi_linear.model import KimiLinearForCausalLM

    cfg = KimiLinearConfig(
        model_type="kimi_k3", hidden_size=8, vocab_size=163840, intermediate_size=16,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        kv_lora_rank=4, qk_nope_head_dim=4, qk_rope_head_dim=2, v_head_dim=4,
        attn_res_block_size=2, first_k_dense_replace=1,
    )
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.random.default_generator.manual_seed(801)
        model = KimiLinearForCausalLM(cfg).bfloat16()
        model.lm_head = torch.nn.Linear(8, 12, bias=False, dtype=torch.bfloat16)
        model.vision_tower = KimiK3VisionTower(VISION)
        yield model.eval()


def _expected(model, ids, payload):
    out = model.model.embed_tokens(ids)
    out[payload["image_token_indices"]] = model.vision_tower(
        payload["pixel_values"], payload["grid_thw"]
    )
    return out


def _watch_layer_zero(model):
    inputs = []
    model.model.layers[0].register_forward_pre_hook(
        lambda layer, args: inputs.append(args[0].clone())
    )
    return inputs


@pytest.mark.parametrize("vocab_parallel", [False, True])
def test_worker_padded_and_packed_scatter_before_layer_zero(model, prompt, monkeypatch, vocab_parallel):
    ids, types, payload = prompt
    text = torch.tensor([1, 2, 3])
    lengths = [len(text), len(ids)]
    sequences = [SimpleNamespace(), SimpleNamespace(
        prompt_length=len(ids), multimodal_inputs=payload, token_types=types,
    )]
    expected = _expected(model, ids, payload)
    padded = torch.stack((torch.nn.functional.pad(text, (0, len(ids) - len(text))), ids))
    padded_embeds = torch.stack((model.model.embed_tokens(padded[0]), expected))
    logits = model(inputs_embeds=padded_embeds)
    if vocab_parallel:
        # Emulate the other rank's contribution to the TP embedding lookup,
        # including all high vocabulary IDs such as the image placeholder.
        weight = model.model.embed_tokens.weight
        model.model.embed_tokens = VocabParallelEmbedding(weight[:81920], 0, "tp")
        model.lm_head = VocabParallelLMHead(model.lm_head.weight, 12, 1, "tp")
        monkeypatch.setattr(torch.distributed, "all_gather_into_tensor",
                            lambda out, local, group: out[0].copy_(local))

        def reduce_shard(out, group):
            assert group == "tp"
            token_ids = padded if out.ndim == 3 else torch.cat((text, ids))
            out[token_ids >= 81920] = weight[token_ids[token_ids >= 81920]]

        monkeypatch.setattr(torch.distributed, "all_reduce", reduce_shard)

    inputs = _watch_layer_zero(model)
    media = _prefill_media(sequences, lengths, padded_width=len(ids))
    assert torch.equal(model(input_ids=padded, **media), logits)
    assert torch.equal(inputs.pop(), padded_embeds)

    monkeypatch.setattr(psm.AttnWrapperBase.current_phase_state(), "prepack_seq_lengths", lengths)
    media = _prefill_media(sequences, lengths)
    flat = torch.cat((text, ids))
    tails = torch.tensor([len(text) - 1, len(flat) - 1])
    probes = []
    gathers = []

    def gather(hidden, rows, count):
        gathers.append(count)
        return hidden[0, rows]

    model.gather_prefill_last_token_hidden = gather
    model.lm_head.register_forward_pre_hook(lambda module, args: pytest.fail("padded LM head hook"))
    actual = PrefillEngine._run_prefill_model_pass(
        SimpleNamespace(_model=model), flat, tails, lmhead_fp32=False, trace=None,
        layer_probe=lambda i, layer, residual: probes.append((i, residual is not None)), **media,
    )
    assert actual.shape == (2, 12) and actual.dtype == torch.float32
    assert torch.equal(inputs.pop()[0], torch.cat((padded_embeds[0, :len(text)], expected)))
    assert gathers == [len(flat)] and probes == [(0, True)]
    assert BlockResidualBuffer._buf is None


def test_partial_image_then_reused_prefix_and_no_logits(model, prompt, monkeypatch):
    ids, types, payload = prompt
    monkeypatch.setattr(psm.AttnWrapperBase.current_phase_state(), "prepack_seq_lengths", None)
    expected = _expected(model, ids, payload)
    actual = model(input_ids=ids, multimodal_inputs=[payload], token_types=types)
    assert torch.equal(actual, model(inputs_embeds=expected.unsqueeze(0)))
    inputs = _watch_layer_zero(model)
    calls = []
    model.vision_tower.register_forward_pre_hook(lambda module, args: calls.append(len(args[0])))
    _, second_patch, last = payload["image_token_indices"].tolist()
    for start, end in [(0, second_patch), (second_patch, last + 1), (last + 1, len(ids))]:
        chunk = dict(payload, token_start=start, token_end=end)
        result = model.run_prefill_model_pass(
            ids[start:end], None, multimodal_inputs=[chunk], token_types=types[start:end]
        )
        assert result is None and BlockResidualBuffer._buf is None
        assert torch.equal(inputs.pop()[0], expected[start:end])
    # Each partial image uses all of its patches, a fully cached image uses none.
    assert calls == [8, 8, 4]


def test_text_only_and_invalid_media(model, prompt, monkeypatch):
    ids, types, payload = prompt
    monkeypatch.setattr(psm.AttnWrapperBase.current_phase_state(), "prepack_seq_lengths", None)
    with pytest.raises(ValueError, match="lengths"):
        model.run_prefill_model_pass(ids, None, multimodal_inputs=[None, payload], token_types=types)
    with pytest.raises(ValueError, match="inputs_embeds"):
        model(inputs_embeds=torch.empty(1, 1, 8), token_types=types, multimodal_inputs=[payload])
    with pytest.raises(ValueError, match="both"):
        model.run_prefill_model_pass(ids, None, multimodal_inputs=[payload])
    with pytest.raises(RuntimeError, match="media_pad"):
        model.run_prefill_model_pass(ids, None)
    with pytest.raises(RuntimeError, match="media_pad"):
        model(input_ids=ids[None])
    model.vision_tower = None
    with pytest.raises(ValueError, match="vision tower"):
        model.run_prefill_model_pass(ids, None, multimodal_inputs=[payload], token_types=types)
    text = torch.tensor([10, 11, 12])
    assert model.run_prefill_model_pass(text, torch.tensor([2])).shape == (1, 12)

    def fail_probe(*args):
        raise RuntimeError("probe")

    with pytest.raises(RuntimeError, match="probe"):
        model.run_prefill_model_pass(text, None, layer_probe=fail_probe)
    assert BlockResidualBuffer._buf is None


@pytest.mark.parametrize("use_residuals", [False, True])
def test_packed_text_logits_match_worker_loop(model, use_residuals):
    model.model.use_attn_residuals = use_residuals
    model.model.layers[0].use_attn_residuals = use_residuals
    text = torch.tensor([20, 10, 30, 7, 3])
    tails = torch.tensor([2, 4])
    # Omit the custom entry point on the reference to run the worker's
    # generic text path against the same embedding, layers and output head.
    generic = SimpleNamespace(model=model.model, lm_head=model.lm_head)
    expected = PrefillEngine._run_prefill_model_pass(
        SimpleNamespace(_model=generic, _parallel_manager=None), text, tails,
        lmhead_fp32=False, trace=None, layer_probe=None,
    )
    assert torch.equal(model.run_prefill_model_pass(text, tails), expected)
    assert BlockResidualBuffer._buf is None


@pytest.fixture
def manager(model, monkeypatch):
    cls = psm.KimiLinearParallelStrategyManager
    manager = cls.__new__(cls)
    manager.loaded_model_config = SimpleNamespace(vision_config=VISION)
    manager.skeleton_state_dict = {**model.vision_tower.state_dict(), "language_model.x": torch.ones(1)}
    model.vision_tower = None
    manager.model = model
    manager.engine_config = SimpleNamespace(
        Basic_Config=SimpleNamespace(device_torch="cpu"),
        EP_Config=SimpleNamespace(decode_moe_mode="streamed"),
    )
    manager._prefill_moe_mode = "streamed"
    manager._build_weight_copy_task = dict
    manager._release_streamed_sp8_prefill = lambda: None
    manager._set_resident_ep_prefill_enabled = lambda enabled: None
    manager._retire_resident_ep_decode = lambda: None
    monkeypatch.setattr(psm.phase_state, "bind_phase", lambda *a, **kw: None)
    return manager


@pytest.mark.parametrize("mode", [psm.ExitMode.SUSPEND, psm.ExitMode.RETIRE, "decode"])
def test_vision_lifetime_and_reentry(manager, mode):
    model = manager.model
    manager._enter_prefill()
    tower = weakref.ref(model.vision_tower)
    assert not tower().training and not any(p.requires_grad for p in tower().parameters())
    weight = manager.skeleton_state_dict["mm_projector.post_norm.weight"]
    assert tower().mm_projector.post_norm.weight.data_ptr() == weight.data_ptr()
    manager._enter_prefill()
    assert model.vision_tower is tower()
    if mode == "decode":
        seen = []
        manager._init_decode_graph = lambda: seen.append(model.vision_tower)
        manager._enter_decoding()
        assert seen == [None]
    else:
        manager.phase_exit(SimpleNamespace(phase="prefill"), mode)
    assert model.vision_tower is None and tower() is None
    if mode != psm.ExitMode.RETIRE:
        manager._enter_prefill()
        assert model.vision_tower.mm_projector.post_norm.weight.data_ptr() == weight.data_ptr()


def test_missing_vision_weights_and_text_only_config(manager):
    del manager.skeleton_state_dict["mm_projector.post_norm.weight"]
    with pytest.raises(ValueError, match="mm_projector.post_norm.weight"):
        manager._enter_prefill()
    assert manager.model.vision_tower is None
    manager.loaded_model_config.vision_config = None
    manager._enter_prefill()
    assert manager.model.vision_tower is None


@pytest.mark.parametrize("rank", [0, 1, 2, 3])
def test_sharded_prefill_tail_gather_without_host_scalar_reads(manager, monkeypatch, rank):
    class DeviceRows(torch.Tensor):
        @property
        def is_cuda(self):
            return True

        def __bool__(self):
            raise AssertionError("host scalar read")

        def item(self):
            raise AssertionError("host scalar read")

    manager._prefill_moe_mode = "streamed_sp8"
    manager._attn_tp_rank = rank
    manager._attn_tp_size = 4
    manager._attn_tp_group = "tp"
    full = torch.arange(24, dtype=torch.bfloat16).reshape(3, 8)
    local = full[rank:rank + 1].unsqueeze(0).as_subclass(DeviceRows)
    tails = torch.tensor([0, 2], dtype=torch.int32).as_subclass(DeviceRows)

    def gather(rows, group):
        assert group == "tp"
        expected = torch.zeros(2, 8, dtype=torch.bfloat16)
        if rank in (0, 2):
            expected[rank // 2] = full[rank]
        assert torch.equal(rows, expected)
        rows.copy_(full[[0, 2]])

    monkeypatch.setattr(torch.distributed, "all_reduce", gather)
    result = manager.gather_prefill_last_token_hidden(local, tails, 3)
    assert torch.equal(result, full[[0, 2]])
