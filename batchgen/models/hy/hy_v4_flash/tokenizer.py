"""HY4 flash / A12B tokenizer.

The flash checkpoint's tokenizer.json and chat_template.jinja are
byte-identical to A49B's (md5-verified 2026-11-30); only processor_class in
tokenizer_config.json and transformers_version in generation_config.json
differ, neither tokenization-relevant. The class therefore reuses
HyV4Tokenizer's logic and gates wholesale, pointed at THIS package's own
vendored assets (never a sibling's directory).
"""

from pathlib import Path

from batchgen.config.tokenizer_registry import register_tokenizer
from batchgen.models.hy.hy_v4.tokenizer import HyV4Tokenizer

TOKENIZER_DIR = Path(__file__).parent / "assets"


@register_tokenizer("hy_v4_flash")
class HyV4FlashTokenizer(HyV4Tokenizer):
    """HY4 flash tokenizer: shared vocab/template, own vendored assets."""

    ASSETS_DIR = TOKENIZER_DIR
