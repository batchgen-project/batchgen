"""HY4 flash tokenizer gates: own-asset resolution, shared-logic reuse."""

import pytest

from batchgen.models.hy.hy_v4.tokenizer import HyV4Tokenizer
from batchgen.models.hy.hy_v4_flash.tokenizer import (
    TOKENIZER_DIR as FLASH_ASSETS,
    HyV4FlashTokenizer,
)


@pytest.fixture(scope="module")
def tok():
    return HyV4FlashTokenizer()


def test_resolves_own_assets_not_siblings(tok):
    assert HyV4FlashTokenizer.ASSETS_DIR == FLASH_ASSETS
    assert FLASH_ASSETS != HyV4Tokenizer.ASSETS_DIR
    assert tok.tokenizer_path == FLASH_ASSETS


def test_shared_token_identity(tok):
    assert tok.vocab_size == 120832
    assert tok.eos_token_id == 120025
    assert tok.pad_token_id == 120002
    assert tok.bos_token_id == 120000
    assert tok.eos_token_ids == {120025}


def test_registry_types_distinct():
    from batchgen.config.tokenizer_registry import TOKENIZER_REGISTRY
    assert TOKENIZER_REGISTRY.get("hy_v4_flash") is HyV4FlashTokenizer
    assert TOKENIZER_REGISTRY.get("hy_v4") is HyV4Tokenizer


def test_render_equals_a49b_for_plain_chat(tok):
    """Template bytes are identical, so plain-chat renders must agree with
    the A49B class (both through their own asset copies)."""
    a49b = HyV4Tokenizer()
    msgs = [{"role": "user", "content": "你好"}]
    for agp in (False, True):
        assert tok.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=agp
        ) == a49b.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=agp
        )


@pytest.mark.parametrize("name", [
    "tencent/Hy4-flash", "tencent/Hy4-Flash", "tencent/Hy4-flash-FP8",
    "hy4-a12b", "hy_v4_flash",
])
def test_flash_tokenizer_by_identifier(name):
    from batchgen.config.tokenizer_registry import load_tokenizer

    assert type(load_tokenizer(name)) is HyV4FlashTokenizer
