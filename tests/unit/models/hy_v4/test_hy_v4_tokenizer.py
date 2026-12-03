"""HY4 A49B tokenizer gates: construction pins, tamper refusals, HF oracle.

The oracle is transformers' PreTrainedTokenizerFast built from the SAME
vendored tokenizer.json — an independent wrapper over the same grammar, so a
bug in HyV4Tokenizer cannot make the comparison agree with itself.
"""

import json
import shutil

import pytest

import batchgen.models.hy.hy_v4.tokenizer as hy_tok_mod
from batchgen.models.hy.hy_v4.tokenizer import (
    HY4_BOS_TOKEN_ID,
    HY4_EOS_TOKEN_ID,
    HY4_PAD_TOKEN_ID,
    HY4_PINNED_TOKENS,
    HY4_VOCAB_SIZE,
    HyV4Tokenizer,
)

ASSETS = hy_tok_mod.TOKENIZER_DIR

SAMPLE_TEXTS = [
    "Hello, world!",
    "混元第四代模型的 tokenizer 必须与参照实现逐 token 一致。",
    "def f(x):\n    return x * 2  # comment\n",
    "What does [EOS] mean in a tokenizer? <think:opensource> is text here.",
    "", " ", "\n\n", "emoji 🙂 and ｜fullwidth bars｜",
]

SAMPLE_CHATS = [
    [{"role": "user", "content": "你好"}],
    [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "Explain MoE in one line."},
        {"role": "assistant", "content": "Experts route tokens."},
        {"role": "user", "content": "Shorter."},
    ],
]

SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Look up current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["C", "F"]},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_sql",
            "description": "Run a read-only SQL query.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
]

SAMPLE_TOOL_CHATS = [
    # tools offered, none called yet
    [{"role": "user", "content": "What's the weather in Paris?"}],
    # full round trip: call -> tool result -> final answer
    [
        {"role": "user", "content": "Weather in Paris in C?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_0001",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "Paris", "unit": "C"}',
                    },
                }
            ],
        },
        {"role": "tool", "content": '{"temp": 7, "unit": "C"}'},
        {"role": "assistant", "content": "7 degrees C in Paris."},
        {"role": "user", "content": "And in F?"},
    ],
]


@pytest.fixture(scope="module")
def tok():
    return HyV4Tokenizer()


@pytest.fixture()
def tampered_assets(tmp_path, monkeypatch):
    """Copy assets to tmp and point the module at them; yield the dir."""
    d = tmp_path / "assets"
    shutil.copytree(ASSETS, d)
    monkeypatch.setattr(HyV4Tokenizer, "ASSETS_DIR", d)
    return d


def _rehash(assets_dir, name):
    """Update the manifest md5 for a deliberately tampered file so the md5
    gate passes and the deeper semantic gate under test is reached."""
    import hashlib
    manifest = assets_dir / "UPSTREAM_SOURCE.json"
    m = json.loads(manifest.read_text())
    m["md5"][name] = hashlib.md5((assets_dir / name).read_bytes()).hexdigest()
    manifest.write_text(json.dumps(m))


class TestConstructionPins:
    def test_constants_resolve(self, tok):
        assert tok.vocab_size == HY4_VOCAB_SIZE
        assert tok.eos_token_id == HY4_EOS_TOKEN_ID == 120025
        assert tok.pad_token_id == HY4_PAD_TOKEN_ID == 120002
        assert tok.bos_token_id == HY4_BOS_TOKEN_ID == 120000
        assert tok.eos_token_ids == {120025}
        vocab = tok.tokenizer.get_vocab()
        for token_id, content in HY4_PINNED_TOKENS.items():
            assert vocab[content] == token_id

    def test_encode_adds_nothing(self, tok):
        """ByteLevel post-processor: add_special_tokens is a genuine no-op,
        so usage accounting equals what the worker encodes."""
        for text in SAMPLE_TEXTS:
            assert tok.encode(text, add_special_tokens=True) == tok.encode(
                text, add_special_tokens=False
            )

    def test_non_special_markers_survive_decode(self, tok):
        ids = tok.encode(
            "<think:opensource>x</think:opensource>", add_special_tokens=False
        )
        out = tok.decode(ids, skip_special_tokens=True)
        assert "<think:opensource>" in out and "</think:opensource>" in out

    def test_round_trip(self, tok):
        for text in SAMPLE_TEXTS:
            ids = tok.encode(text, add_special_tokens=False)
            assert tok.decode(ids, skip_special_tokens=False) == text


class TestTamperRefusals:
    def test_missing_template_raises(self, tampered_assets):
        (tampered_assets / "chat_template.jinja").unlink()
        with pytest.raises((FileNotFoundError, ValueError)):
            HyV4Tokenizer()

    def test_md5_drift_raises(self, tampered_assets):
        path = tampered_assets / "chat_template.jinja"
        path.write_text(path.read_text() + "\n{# drift #}")
        with pytest.raises(ValueError, match="md5"):
            HyV4Tokenizer()

    def test_renamed_pinned_id_raises(self, tampered_assets):
        path = tampered_assets / "tokenizer.json"
        tk = json.loads(path.read_text())
        for t in tk["added_tokens"]:
            if t["id"] == 120025:
                t["content"] = "<|im_end|>"
        path.write_text(json.dumps(tk, ensure_ascii=False))
        _rehash(tampered_assets, "tokenizer.json")
        with pytest.raises(ValueError, match="RENAMED"):
            HyV4Tokenizer()

    def test_marker_turned_special_raises(self, tampered_assets):
        path = tampered_assets / "tokenizer.json"
        tk = json.loads(path.read_text())
        for t in tk["added_tokens"]:
            if t["id"] == 120029:
                t["special"] = True
        path.write_text(json.dumps(tk, ensure_ascii=False))
        _rehash(tampered_assets, "tokenizer.json")
        with pytest.raises(ValueError, match="special"):
            HyV4Tokenizer()

    def test_eos_disagreement_raises(self, tampered_assets):
        path = tampered_assets / "generation_config.json"
        g = json.loads(path.read_text())
        g["eos_token_id"] = 120008
        path.write_text(json.dumps(g))
        _rehash(tampered_assets, "generation_config.json")
        with pytest.raises(ValueError, match="eos"):
            HyV4Tokenizer()


def _oracle_ids(result):
    """Normalize oracle apply_chat_template(tokenize=True) output across
    transformers versions: 4.x returns a bare id list, 5.x a BatchEncoding
    mapping with input_ids."""
    if isinstance(result, list):
        return result
    ids = result["input_ids"]
    return ids[0] if ids and isinstance(ids[0], list) else ids


class TestHFOracle:
    """Independent re-derivation: PreTrainedTokenizerFast over the same
    vendored tokenizer.json shares no code with HyV4Tokenizer."""

    @pytest.fixture(scope="class")
    def oracle(self):
        transformers = pytest.importorskip("transformers")
        o = transformers.PreTrainedTokenizerFast(
            tokenizer_file=str(ASSETS / "tokenizer.json"),
            bos_token="<｜hy_start:opensource｜>",
            eos_token="<｜hy_end:opensource｜>",
            pad_token="<｜hy_pad:opensource｜>",
        )
        o.chat_template = (ASSETS / "chat_template.jinja").read_text()
        return o

    def test_encode_matches(self, tok, oracle):
        compared = 0
        for text in SAMPLE_TEXTS:
            assert tok.encode(text, add_special_tokens=False) == oracle.encode(
                text, add_special_tokens=False
            )
            compared += 1
        assert compared == len(SAMPLE_TEXTS) > 0

    def test_decode_matches(self, tok, oracle):
        for text in SAMPLE_TEXTS:
            ids = tok.encode(text, add_special_tokens=False)
            assert tok.decode(ids, skip_special_tokens=True) == oracle.decode(
                ids, skip_special_tokens=True
            )

    def test_chat_template_matches(self, tok, oracle):
        compared = 0
        for msgs in SAMPLE_CHATS:
            for agp in (False, True):
                mine = tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=agp
                )
                ref = oracle.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=agp
                )
                assert mine == ref
                assert tok.apply_chat_template(
                    msgs, tokenize=True, add_generation_prompt=agp
                ) == _oracle_ids(oracle.apply_chat_template(
                    msgs, tokenize=True, add_generation_prompt=agp
                ))
                compared += 1
        assert compared == 2 * len(SAMPLE_CHATS) > 0

    def test_tool_template_matches(self, tok, oracle):
        """Tool branch of the template: offered tools, a tool_calls turn,
        and a tool-result turn all render identically to HF.

        Ours receives the OpenAI wire form (arguments as JSON string) and
        must normalize it; the oracle receives the already-parsed mapping
        form, because the template grammar itself requires mappings (HF
        raises on the wire form the same way plain jinja2 does)."""
        from batchgen.models.hy.hy_v4.tokenizer import (
            _normalize_tool_call_arguments,
        )
        compared = 0
        for msgs in SAMPLE_TOOL_CHATS:
            for agp in (False, True):
                mine = tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=agp,
                    tools=SAMPLE_TOOLS,
                )
                ref = oracle.apply_chat_template(
                    _normalize_tool_call_arguments(msgs),
                    tokenize=False, add_generation_prompt=agp,
                    tools=SAMPLE_TOOLS,
                )
                assert mine == ref
                assert tok.apply_chat_template(
                    msgs, tokenize=True, add_generation_prompt=agp,
                    tools=SAMPLE_TOOLS,
                ) == _oracle_ids(oracle.apply_chat_template(
                    _normalize_tool_call_arguments(msgs),
                    tokenize=True, add_generation_prompt=agp,
                    tools=SAMPLE_TOOLS,
                ))
                assert "<tools>" in mine
                compared += 1
        assert compared == 2 * len(SAMPLE_TOOL_CHATS) > 0

    def test_non_object_tool_arguments_refused(self, tok):
        msgs = [
            {"role": "user", "content": "x"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "f", "arguments": '["not", "obj"]'},
                }],
            },
        ]
        with pytest.raises(ValueError, match="JSON object"):
            tok.apply_chat_template(msgs, tokenize=False, tools=SAMPLE_TOOLS)


class TestRegistryInertness:
    """PR-split documentation: the class registers under type 'hy_v4', but the
    core-only TOKENIZER_NAME_PATTERNS has no HY4 entry yet (PR-B). Until it
    lands, name-based detection must NOT resolve to hy_v4 — this test flips
    when PR-B lands, reminding us to remove the inertness assertion."""

    def test_type_registered_but_name_not_routed(self):
        from batchgen.config.tokenizer_registry import (
            TOKENIZER_NAME_PATTERNS,
            TOKENIZER_REGISTRY,
        )
        assert TOKENIZER_REGISTRY.get("hy_v4") is HyV4Tokenizer
        assert not any(
            v == "hy_v4" for v in TOKENIZER_NAME_PATTERNS.values()
        ), "PR-B landed: delete this inertness assertion and add routing tests"
