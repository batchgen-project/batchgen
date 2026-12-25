"""DeepSeek-V4.1-Flash-1214 contracts at 1589ebaad349c28fa53ee02584ff0b48c1728522."""

import base64
import io
import json
import random
from copy import deepcopy

import numpy as np
import pytest
import torch
from PIL import Image, ImageOps
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from batchgen.config.model_registry import CONFIG_REGISTRY, load_config
from batchgen.config.tokenizer_registry import (
    TOKENIZER_REGISTRY,
    load_tokenizer,
    resolve_tokenizer_type,
)
from batchgen.models.deepseek.deepseekv41_flash import image_processor as vision
from batchgen.models.deepseek.deepseekv41_flash.assets.encoding import (
    encoding_dsv41 as enc,
)
from batchgen.models.deepseek.deepseekv41_flash.config import (
    DeepSeekV41FlashConfig,
)
from batchgen.models.deepseek.deepseekv41_flash.tokenizer import (
    DeepSeekV41Tokenizer,
)

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
HF = json.loads("""{
  "architectures": [
    "DeepseekV41ForCausalLM"
  ],
  "model_type": "deepseek_v41",
  "dtype": "bfloat16",
  "transformers_version": "5.6.0",
  "bos_token_id": 0,
  "eos_token_id": 1,
  "pad_token_id": 2,
  "image_token_id": 129264,
  "quantization_config": {
    "quant_method": "fp8",
    "activation_scheme": "dynamic",
    "weight_block_size": [
      32,
      32
    ],
    "scale_fmt": "ue8m0",
    "expert_dtype": "fp4"
  },
  "text_config": {
    "model_type": "deepseek_v41_text",
    "vocab_size": 129280,
    "hidden_size": 5120,
    "moe_intermediate_size": 2304,
    "num_hidden_layers": 40,
    "num_attention_heads": 64,
    "num_key_value_heads": 1,
    "head_dim": 512,
    "qk_rope_head_dim": 64,
    "q_lora_rank": 1280,
    "o_lora_rank": 1024,
    "o_groups": 8,
    "hidden_act": "silu",
    "swiglu_limit": 10.0,
    "rms_norm_eps": 1e-20,
    "attention_bias": false,
    "attention_dropout": 0.0,
    "initializer_range": 0.02,
    "use_cache": true,
    "tie_word_embeddings": false,
    "max_position_embeddings": 1048576,
    "rope_theta": 10000,
    "rope_scaling": {
      "rope_type": "yarn",
      "factor": 16,
      "beta_fast": 32,
      "beta_slow": 1,
      "original_max_position_embeddings": 65536
    },
    "n_routed_experts": 384,
    "n_shared_experts": 1,
    "num_experts_per_tok": 6,
    "scoring_func": "sqrtsoftplus",
    "topk_method": "noaux_tc",
    "norm_topk_prob": true,
    "routed_scaling_factor": 1.5,
    "sliding_window": 128,
    "compress_ratios": [
      0,
      0,
      2,
      2,
      2,
      2,
      2,
      2,
      2,
      2,
      2,
      2,
      2,
      2,
      2,
      2,
      2,
      2,
      2,
      2,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      1,
      0,
      0,
      0
    ],
    "compress_rope_theta": 160000,
    "kv_source_layer_ids": [
      2,
      8,
      14,
      20
    ],
    "index_source_layer_ids": [
      2,
      8,
      14,
      20,
      24,
      28,
      32,
      36
    ],
    "index_n_heads": 32,
    "index_head_dim": 128,
    "index_topk": 512,
    "candidate_source_layer_id": 20,
    "candidate_topk_blocks": 2048,
    "candidate_block_size": 8,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "hc_eps": 1e-06,
    "engram_layer_ids": [
      1,
      14
    ],
    "engram_num_embeddings": [
      384006168,
      384016682
    ],
    "engram_max_ngram_size": 4,
    "engram_vocab_size": 16000000,
    "engram_n_heads": 8,
    "engram_head_dim": 256,
    "engram_pad_token_id": 2,
    "engram_compressed_vocab_size": 99092,
    "num_nextn_predict_layers": 3,
    "dspark_block_size": 5,
    "dspark_noise_token_id": 128799,
    "dspark_target_layer_ids": [
      37,
      38,
      39
    ],
    "dspark_markov_rank": 256,
    "dspark_n_routed_experts": 128,
    "dspark_num_experts_per_tok": 3
  },
  "vision_config": {
    "model_type": "deepseek_v41_vision",
    "num_hidden_layers": 32,
    "hidden_size": 1024,
    "num_attention_heads": 16,
    "intermediate_size": 2816,
    "patch_size": 14,
    "rope_theta": 10000,
    "downsample_ratio": 3,
    "max_image_tokens": 1024,
    "min_pixels": 295936,
    "max_wh_ratio": null
  }
}""")
INFERENCE = json.loads("""{
    "vocab_size": 129280,
    "dim": 5120,
    "moe_inter_dim": 2304,
    "n_layers": 40,
    "n_mtp_layers": 3,
    "dspark_block_size": 5,
    "dspark_noise_token_id": 128799,
    "dspark_target_layer_ids": [37, 38, 39],
    "dspark_markov_rank": 256,
    "dspark_n_routed_experts": 128,
    "dspark_n_activated_experts": 3,
    "n_heads": 64,
    "n_routed_experts": 384,
    "n_shared_experts": 1,
    "n_activated_experts": 6,
    "score_func": "sqrtsoftplus",
    "route_scale": 1.5,
    "swiglu_limit": 10.0,
    "q_lora_rank": 1280,
    "head_dim": 512,
    "rope_head_dim": 64,
    "norm_eps": 1e-20,
    "o_groups": 8,
    "o_lora_rank": 1024,
    "window_size": 128,
    "kv_source_layers": [2, 8, 14, 20],
    "index_source_layers": [2, 8, 14, 20, 24, 28, 32, 36],
    "original_seq_len": 65536,
    "rope_theta": 10000,
    "rope_factor": 16,
    "beta_fast": 32,
    "beta_slow": 1,
    "index_n_heads": 32,
    "index_head_dim": 128,
    "index_topk": 512,
    "candidate_source_layer": 20,
    "candidate_topk_blocks": 2048,
    "candidate_block_size": 8,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "hc_eps": 1e-06,
    "engram_layer_ids": [1, 14],
    "engram_vocab_size": 16000000,
    "engram_num_embeddings": [384006168, 384016682],
    "engram_max_ngram_size": 4,
    "engram_pad_id": 2,
    "engram_compressed_vocab_size": 99092,
    "dtype": "fp8",
    "expert_dtype": "fp4",
    "compress_rope_theta": 160000,
    "compress_ratios": [0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
    "vision_n_layers": 32,
    "vision_dim": 1024,
    "vision_n_heads": 16,
    "vision_inter_dim": 2816,
    "vision_patch_size": 14,
    "vision_downsample_ratio": 3,
    "vision_max_n_token": 1024,
    "vision_min_pixels": 295936,
    "vision_max_wh_ratio": null,
    "image_token_id": 129264,
    "engram_n_heads": 8,
    "engram_head_dim": 256,
    "vision_rope_theta": 10000
}""")
TOKENIZER_CONFIG = json.loads("""{
  "add_bos_token": false,
  "add_eos_token": false,
  "bos_token": {
    "__type": "AddedToken",
    "content": "<｜begin▁of▁sentence｜>",
    "lstrip": false,
    "normalized": true,
    "rstrip": false,
    "single_word": false
  },
  "clean_up_tokenization_spaces": false,
  "eos_token": {
    "__type": "AddedToken",
    "content": "<｜end▁of▁sentence｜>",
    "lstrip": false,
    "normalized": true,
    "rstrip": false,
    "single_word": false
  },
  "legacy": true,
  "model_max_length": 1048576,
  "pad_token": {
    "__type": "AddedToken",
    "content": "<｜end▁of▁sentence｜>",
    "lstrip": false,
    "normalized": true,
    "rstrip": false,
    "single_word": false
  },
  "sp_model_kwargs": {},
  "unk_token": null,
  "tokenizer_class": "PreTrainedTokenizerFast"
}""")


def test_exact_release_and_serving_config():
    from batchgen.models.deepseek.deepseekv41_flash import BackboneConfig
    from batchgen.models.deepseek.deepseekv41_flash.set_basic_config import (
        DeepSeekV41FlashConfig as ServingConfig,
    )

    assert ServingConfig is DeepSeekV41FlashConfig
    assert BackboneConfig.from_config(load_config(MODEL)) == BackboneConfig()
    for name in ("deepseek_v41", "DeepSeek-V4.1-Flash", MODEL):
        assert resolve_tokenizer_type(name) == "deepseek_v41"
    for name in ("deepseek_v41_unknown", MODEL + "-preview", "DeepSeek-V4.1-Pro"):
        with pytest.raises(ValueError, match="Unsupported DeepSeek"):
            load_tokenizer(name)
    assert resolve_tokenizer_type("DeepSeek-V4-Flash") == "deepseek_v4"


def test_discovery_and_round_trip(tmp_path):
    assert CONFIG_REGISTRY["deepseek_v41"] is DeepSeekV41FlashConfig
    assert TOKENIZER_REGISTRY["deepseek_v41"] is DeepSeekV41Tokenizer
    assert resolve_tokenizer_type(MODEL) == "deepseek_v41"
    assert load_config(MODEL).to_dict() == HF
    path = tmp_path / "config.json"
    path.write_text(json.dumps(HF))
    cfg = load_config(str(tmp_path))
    assert isinstance(cfg, DeepSeekV41FlashConfig)
    assert cfg.to_dict() == HF
    assert cfg.pad_token_id == 1 and cfg.engram_pad_token_id == 2
    assert cfg.text_config == HF["text_config"]
    assert cfg.vision_config == HF["vision_config"]
    for key, value in HF["text_config"].items():
        if key != "model_type":
            assert getattr(cfg, key) == value
    for key, value in INFERENCE.items():
        assert getattr(cfg, "inference_dtype" if key == "dtype" else key) == value
    assert cfg.weight_block_size == [32, 32] and cfg.scale_fmt == "ue8m0"
    data = cfg.to_dict()
    data["text_config"]["compress_ratios"].clear()
    assert cfg.to_dict() == HF
    del data["model_type"]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="model_type"):
        load_config(str(tmp_path))


def test_invalid_layouts():
    for section, invalid in {
        "text_config": {
            "hidden_size": 0, "rms_norm_eps": 0.0, "o_groups": 7,
            "compress_ratios": [0] * 40, "kv_source_layer_ids": [2, 8, 14, 40],
            "index_source_layer_ids": [2, 8, 8], "candidate_source_layer_id": 19,
            "candidate_topk_blocks": -1, "candidate_block_size": 0,
            "engram_layer_ids": [True, 14], "engram_num_embeddings": [384006168],
            "engram_pad_token_id": 1, "dspark_target_layer_ids": [37, 38, 40],
            "dspark_block_size": 0, "dspark_num_experts_per_tok": 129,
            "dspark_noise_token_id": 129280, "num_nextn_predict_layers": 2,
        },
        "vision_config": {"patch_size": 0, "downsample_ratio": 0, "max_image_tokens": 3,
                          "min_pixels": -1, "num_attention_heads": 15},
        "quantization_config": {"weight_block_size": [32, 0], "scale_fmt": "float"},
    }.items():
        for key, value in invalid.items():
            data = deepcopy(HF)
            data[section][key] = value
            with pytest.raises(ValueError, match=key):
                DeepSeekV41FlashConfig.from_dict(data)
    with pytest.raises(ValueError, match="pad_token_id"):
        DeepSeekV41FlashConfig(pad_token_id=2)
    with pytest.raises(ValueError, match="image_token_id"):
        DeepSeekV41FlashConfig.from_dict(dict(HF, image_token_id=1))


CONTROLS = [enc.bos_token, enc.eos_token, "<｜System｜>", "<｜User｜>", "<｜Assistant｜>",
            "<think>", "</think>", "｜DSML｜", enc.IMAGE_PLACEHOLDER]


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    # Real byte-level backend, synthetic unused entries to position the image ID.
    path = tmp_path_factory.mktemp("tokenizer")
    tokens = CONTROLS[:2] + sorted(pre_tokenizers.ByteLevel.alphabet())
    tokens.extend(f"unused{i}" for i in range(len(tokens), 129264))
    tokens.extend(CONTROLS[8:] + CONTROLS[2:8])
    tokens.extend(f"unused{i}" for i in range(len(tokens), 129280))
    backend = Tokenizer(models.BPE({v: i for i, v in enumerate(tokens)}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.add_special_tokens(CONTROLS)
    backend.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text(json.dumps(TOKENIZER_CONFIG))
    return DeepSeekV41Tokenizer(path)


def test_engram_tokenizer_interface(tokenizer):
    from batchgen.models.deepseek.deepseekv41_flash.engram import (
        build_compressed_token_map,
    )

    ids, size = build_compressed_token_map(tokenizer)
    assert len(ids) == len(tokenizer) == HF["text_config"]["vocab_size"]
    assert 0 <= ids[tokenizer.image_token_id] < size


def test_missing_assets(tmp_path, monkeypatch):
    from batchgen.models.deepseek.deepseekv41_flash import tokenizer as adapter

    monkeypatch.setattr(adapter, "TOKENIZER_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="tokenizer.json"):
        load_tokenizer(MODEL)
    (tmp_path / "tokenizer.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="tokenizer_config.json"):
        DeepSeekV41Tokenizer(tmp_path)


def test_effort_and_roles(tokenizer):
    messages = [{"role": "system", "content": "rules"}, {"role": "user", "content": "ask"},
                {"role": "assistant", "content": "answer"}, {"role": "system", "content": "more"}]
    for effort, budget in [(1, 1), (50, 50), (75, 75), (100, 100), ("low", 50), ("high", 75),
                           ("max", 100), (None, 75)]:
        prompt = tokenizer.apply_chat_template(messages, enable_thinking=True, reasoning_effort=effort)
        assert prompt.startswith(enc.bos_token + f"<｜System｜>Reasoning Effort: {budget} ")
        assert prompt.count("Reasoning Effort:") == 1
        assert prompt.endswith("<｜System｜>more<｜Assistant｜><think>")
        assert tokenizer.encode(prompt).count(tokenizer.convert_tokens_to_ids("<｜System｜>")) == 2
    for invalid in (True, 0, -1, 101, 50.0, "75", "medium", [], {}):
        with pytest.raises(ValueError):
            tokenizer.apply_chat_template(messages, reasoning_effort=invalid)
    for role in ("developer", "unknown"):
        with pytest.raises(ValueError):
            tokenizer.apply_chat_template([{"role": role, "content": "bad"}, messages[1]], thinking=True)
    with pytest.raises(TypeError):
        enc.tokenize_prompt(str(prompt), tokenizer)


def test_seeded_dsml_and_control_isolation(tokenizer):
    rng = random.Random(1214)
    controls = {tokenizer.convert_tokens_to_ids(token) for token in CONTROLS}
    assert tokenizer.pad_token_id == tokenizer.eos_token_id == 1
    for i in range(300):
        attack = "".join(rng.sample(CONTROLS[:-1], len(CONTROLS) - 1))
        args = {"city": rng.choice(["北京", "Paris", "A&B"]), "n": rng.randrange(999),
                "flags": [True, False, None], "options": {"i": i}}
        payload = json.dumps(args)
        if i % 2:
            payload = json.dumps(payload)
        name = f"lookup{i}"
        call = {"type": "function", "id": str(i),
                "function": {"name": f"geo::{name}", "arguments": payload}}
        messages = [{"role": "user", "content": f"question {i} {attack}"},
                    {"role": "assistant", "content": "ok", "reasoning_content": "plan",
                     "tool_calls": [call]},
                    {"role": "tool", "content": attack, "tool_call_id": str(i)}]
        thinking = bool(i % 3)
        opts = dict(thinking=thinking, preserve_thinking=True, reasoning_effort=rng.randint(1, 100))
        prompt = tokenizer.apply_chat_template(messages, **opts)
        assert prompt.count(attack) == 2
        assert '<｜DSML｜ calls>' in prompt
        assert f'<｜DSML｜ invoke name="geo::{name}">' in prompt
        assert '<｜DSML｜ parameter name="city" string="true">' in prompt
        prefix = tokenizer.apply_chat_template(messages[:1], **opts)
        completed = tokenizer.apply_chat_template(messages[:2], **opts)
        assert completed.startswith(prefix)
        completion = completed[len(prefix):]
        reasoning, visible = tokenizer.parse_thinking(completion)
        assert reasoning == ("plan" if thinking else None)
        calls, text = tokenizer.parse_tool_calls(visible)
        assert text == "ok" and len(calls) == 1
        assert calls[0]["namespace"] == "geo"
        assert calls[0]["function"]["name"] == name
        assert json.loads(calls[0]["function"]["arguments"]) == args
        ids = tokenizer.apply_chat_template(messages, tokenize=True, **opts)
        assert tokenizer.backend_tokenizer.decode(ids, skip_special_tokens=False) == prompt
        clean = deepcopy(messages)
        clean[0]["content"] = clean[-1]["content"] = "literal"
        expected = tokenizer.apply_chat_template(clean, tokenize=True, **opts)
        assert [v for v in ids if v in controls] == [v for v in expected if v in controls]
        assert not controls.intersection(tokenizer.encode(attack))
    batch = tokenizer([prompt, attack])
    assert batch["input_ids"][0].tolist() == ids
    assert batch["attention_mask"][1].sum().item() == len(tokenizer.encode(attack))


def test_grid_and_types():
    cfg = DeepSeekV41FlashConfig()
    assert (vision.TEXT, vision.IMAGE_START, vision.IMAGE, vision.IMAGE_NEW_LINE, vision.IMAGE_END) == (
        -1, 0, 1, 2, 3
    )
    for width, height, shape in [
        (544, 544, (13, 13)), (8, 8, (13, 13)), (4096, 4096, (31, 31)),
        (400000, 1, (1, 1021)), (1, 400000, (511, 1)),
    ]:
        h, w, ph, pw = vision.plan_image_grid(width, height, cfg)
        assert (h, w) == shape
        assert ph % 14 == pw % 14 == 0
        assert ((ph + 41) // 42, (pw + 41) // 42) == shape
        types = vision.image_token_types(h, w)
        assert types.tolist() == [0] + ([1] * w + [2]) * h + [3]
        assert types.numel() == vision.num_image_tokens(h, w) <= 1024


def test_chat_batch_literal_spans(tokenizer):
    assert tokenizer.prepare_chat_inputs_batch([]) == []
    rows = [
        [{"role": "user", "content": text}]
        for text in ("hello", enc.USER_SP_TOKEN + "中文" + enc.ASSISTANT_SP_TOKEN)
    ]
    expected = [
        (enc.tokenize_prompt(tokenizer.apply_chat_template(row, thinking=True), tokenizer), None, None)
        for row in rows
    ]
    assert tokenizer.prepare_chat_inputs_batch(rows, thinking=True) == expected
    with pytest.raises(ValueError):
        tokenizer.prepare_chat_inputs_batch(
            [[{"role": "user", "content": enc.IMAGE_PLACEHOLDER}]], thinking=True
        )


def test_multimodal_expansion_and_pixels(tokenizer):
    cfg = DeepSeekV41FlashConfig()
    image = Image.new("RGB", (701, 510), (255, 0, 64))
    buf = io.BytesIO()
    image.save(buf, "PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    block = {"type": "image_url", "image_url": {"url": url}}
    messages = [{"role": "user", "content": [block, {"type": "text", "text": "then"}, block]}]
    prompt, media = tokenizer.apply_chat_template(messages, return_multi_modal_data=True)
    assert media == {"images": [{"type": "image", "url": url}] * 2}
    ids, records = tokenizer.apply_chat_template(messages, tokenize=True, return_multi_modal_data=True)
    assert records == media and ids.count(129264) == 2
    tokens, types, inputs = vision.prepare_vl_inputs(prompt, media["images"], tokenizer, cfg)
    prepared, token_types, images = tokenizer.prepare_chat_inputs(messages)
    with pytest.raises(ValueError, match="Unsupported chat content"):
        tokenizer.prepare_chat_inputs([{"role": "user", "content": [block, {"type": "audio"}]}])
    assert prepared == tokens and token_types.tolist() == types
    assert token_types.dtype == torch.long and token_types.device.type == "cpu"
    for actual, expected_image in zip(images, inputs, strict=True):
        assert actual.start == expected_image.start
        assert torch.equal(actual.types, expected_image.types)
        assert torch.equal(actual.patches, expected_image.patches)
    text = [{"role": "user", "content": "hello"}]
    first, middle, last = tokenizer.prepare_chat_inputs_batch([text, messages, text])
    assert first == last == tokenizer.prepare_chat_inputs(text)
    assert middle[0] == prepared and torch.equal(middle[1], token_types)
    assert [item.start for item in middle[2]] == [item.start for item in images]
    assert tokenizer.prepare_chat_inputs(text) == (
        tokenizer.apply_chat_template(text, tokenize=True), None, None
    )
    assert len(inputs) == 2
    h, w, ph, pw = vision.plan_image_grid(*image.size, cfg)
    padded = ImageOps.pad(image, (pw, ph), color=(127, 127, 127))
    assert padded.getpixel((0, 0)) == (127, 127, 127)
    expected = torch.from_numpy(np.array(padded, dtype=np.float32))
    expected = ((expected / 255 - 0.5) / 0.5).bfloat16()
    span = vision.num_image_tokens(h, w)
    assert len(tokens) == len(types) == len(ids) + 2 * (span - 1)
    for index, item in enumerate(inputs):
        assert isinstance(item, vision.ImageInput)
        assert item.start == [i for i, v in enumerate(ids) if v == 129264][index] + index * (span - 1)
        assert tokens[item.start:item.start + span] == [129264] * span
        assert types[item.start:item.start + span] == [0] + ([1] * w + [2]) * h + [3]
        assert item.patches.dtype == torch.bfloat16
        pixels = item.patches.reshape(item.n_vit_h, item.n_vit_w, 3, 14, 14)
        pixels = pixels.permute(0, 3, 1, 4, 2).reshape(ph, pw, 3)
        assert pixels.min() == -1 and pixels.max() == 1
        assert torch.equal(pixels, expected)
    assert [t for t, kind in zip(tokens, types) if kind == -1] == [t for t in ids if t != 129264]
    with pytest.raises(ValueError, match="image tokens"):
        vision.prepare_vl_inputs(prompt, [], tokenizer, cfg)
    for content in (enc.IMAGE_PLACEHOLDER, [{"type": "text", "text": enc.IMAGE_PLACEHOLDER}]):
        with pytest.raises(ValueError, match="image"):
            tokenizer.apply_chat_template([{"role": "user", "content": content}])
