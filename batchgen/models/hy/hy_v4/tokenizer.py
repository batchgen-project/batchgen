# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                            #
# ---------------------------------------------------------------------------- #

"""HY4 A49B tokenizer for BatchGen.

Asset facts (verified against the vendored upstream files, see
assets/UPSTREAM_SOURCE.json for provenance and md5):
- Vocabulary: 120,000 base BPE + 832 added tokens = 120,832 total.
- bos 120000, pad 120002, eos 120025; generation_config.json and
  tokenizer_config.json AGREE on all three (no arbitration needed).
- tokenizer_config.json has an EMPTY ``added_tokens_decoder`` and NO
  ``chat_template`` key: the special-token table lives ONLY in
  tokenizer.json ``added_tokens``, and the chat template is the standalone
  ``chat_template.jinja`` (template case A). Both are hard requirements at
  load; nothing falls back.
- The tokenizer.json post-processor is plain ByteLevel: encode() never adds
  bos/eos by itself, so ``add_special_tokens`` is a genuine no-op here (the
  parameter is accepted for the usage-accounting call sites and ignored).
- think / tool_call / tool_calls / arg_key / arg_value markers are
  NON-special added tokens (ids 120029-120043): ``skip_special_tokens=True``
  does NOT strip them. Output parsing must handle them as text; see
  ``parse_thinking`` / ``parse_tool_calls``.

Renderer policy (template case A): the grammar is the checkpoint's Jinja
file, compiled once; nothing of the rendering is re-implemented in Python.
"""

import hashlib
import json
import logging
import re
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Union

from batchgen.config.fast_tokenizer import FastTokenizer

logger = logging.getLogger(__name__)

# Production assets resolve from the package directory unconditionally.
# There is deliberately no path parameter (bug_log 2026-07-31: an optional
# model_path defaulting to None silently loaded a sibling model's assets).
TOKENIZER_DIR = Path(__file__).parent / "assets"

HY4_BOS_TOKEN_ID = 120000
HY4_PAD_TOKEN_ID = 120002
HY4_EOS_TOKEN_ID = 120025
HY4_VOCAB_SIZE = 120832
HY4_ADDED_TOKEN_COUNT = 832
HY4_ADDED_ID_MIN = 120000
HY4_ADDED_ID_MAX = 120831

# Semantically load-bearing added tokens, pinned id -> content. A renamed id
# (same set, different meaning) is the cross-load failure mode a bare count
# or set check cannot catch. The full 832-entry table is identity-checked by
# the md5 gate on tokenizer.json below; this table pins the ids the serving
# path depends on.
HY4_PINNED_TOKENS: Dict[int, str] = {
    120000: "<｜hy_start:opensource｜>",
    120001: "<｜hy_middle:opensource｜>",
    120002: "<｜hy_pad:opensource｜>",
    120008: "<｜hy_EOT｜>",
    120025: "<｜hy_end:opensource｜>",
    120029: "<think:opensource>",
    120030: "</think:opensource>",
    120033: "<tool_call:opensource>",
    120034: "</tool_call:opensource>",
    120035: "<tool_calls:opensource>",
    120036: "</tool_calls:opensource>",
    120040: "<arg_key:opensource>",
    120041: "</arg_key:opensource>",
    120042: "<arg_value:opensource>",
    120043: "</arg_value:opensource>",
    120118: "<｜hy_image▁start:opensource｜>",
    120119: "<｜hy_image▁end:opensource｜>",
    120120: "<｜hy_image▁pad:opensource｜>",
    120121: "<｜hy_image▁newline:opensource｜>",
    120122: "<｜hy_video▁start:opensource｜>",
    120123: "<｜hy_video▁end:opensource｜>",
    120124: "<｜hy_video▁pad:opensource｜>",
}

# Markers that are NON-special in the checkpoint (skip_special_tokens will
# NOT strip them); pinned so a re-vendor that flips their special flag fails
# loudly instead of silently changing decode output.
HY4_NON_SPECIAL_MARKER_IDS = frozenset(
    {120029, 120030, 120031, 120032, 120033, 120034,
     120035, 120036, 120040, 120041, 120042, 120043}
)

_ASSET_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "chat_template.jinja",
)


def _verify_assets(assets_dir: Path) -> None:
    """md5-gate every vendored asset against the provenance manifest.

    The manifest records the upstream checkpoint's hashes; a mismatch means
    the vendored copy drifted from the checkpoint and is a hard error
    (checkpoint assets are the source of truth).
    """
    manifest_file = assets_dir / "UPSTREAM_SOURCE.json"
    if not manifest_file.exists():
        raise FileNotFoundError(
            f"HY4 tokenizer provenance manifest missing: {manifest_file}. "
            "Re-vendor the assets with their UPSTREAM_SOURCE.json."
        )
    manifest = json.loads(manifest_file.read_text())
    expected = manifest.get("md5")
    if not isinstance(expected, dict):
        raise ValueError(
            f"HY4 tokenizer manifest {manifest_file} has no 'md5' table."
        )
    for name in _ASSET_FILES:
        path = assets_dir / name
        if not path.exists():
            raise FileNotFoundError(
                f"HY4 tokenizer asset missing: {path}. "
                "The checkpoint ships this file; a missing vendored copy is "
                "a packaging error, never substituted."
            )
        if name not in expected:
            raise ValueError(
                f"HY4 tokenizer manifest has no md5 for {name}; refusing to "
                "load an unpinned asset."
            )
        digest = hashlib.md5(path.read_bytes()).hexdigest()
        if digest != expected[name]:
            raise ValueError(
                f"HY4 tokenizer asset {name} md5 {digest} != manifest "
                f"{expected[name]}: the vendored copy drifted from the "
                "pinned upstream. Re-verify against the served checkpoint."
            )


def _verify_added_tokens(tokenizer_json: dict) -> None:
    """Pin the added-token table shape and the load-bearing ids."""
    added = tokenizer_json.get("added_tokens")
    if not isinstance(added, list):
        raise ValueError("HY4 tokenizer.json has no added_tokens list.")
    if len(added) != HY4_ADDED_TOKEN_COUNT:
        raise ValueError(
            f"HY4 added-token count {len(added)} != pinned "
            f"{HY4_ADDED_TOKEN_COUNT}."
        )
    table = {t["id"]: t for t in added}
    ids = sorted(table)
    if ids[0] != HY4_ADDED_ID_MIN or ids[-1] != HY4_ADDED_ID_MAX:
        raise ValueError(
            f"HY4 added-token id range [{ids[0]}, {ids[-1]}] != pinned "
            f"[{HY4_ADDED_ID_MIN}, {HY4_ADDED_ID_MAX}]."
        )
    for token_id, content in HY4_PINNED_TOKENS.items():
        if token_id not in table:
            raise ValueError(f"HY4 pinned token id {token_id} missing.")
        actual = table[token_id]["content"]
        if actual != content:
            raise ValueError(
                f"HY4 token id {token_id} is {actual!r}, pinned {content!r}: "
                "RENAMED id — wrong or drifted tokenizer.json."
            )
    for token_id in HY4_NON_SPECIAL_MARKER_IDS:
        if table[token_id].get("special"):
            raise ValueError(
                f"HY4 marker id {token_id} became special=True; decode "
                "stripping semantics would silently change. Refusing."
            )


def _verify_eos_agreement(assets_dir: Path, vocab: Dict[str, int]) -> None:
    """Assert the eos/bos/pad agreement between the two config files.

    HY4's sources agree today; this gate keeps that a checked fact instead
    of a stale comment, so a re-vendor that breaks the agreement fails here.
    """
    gen = json.loads((assets_dir / "generation_config.json").read_text())
    tok = json.loads((assets_dir / "tokenizer_config.json").read_text())
    pairs = (
        ("eos", gen.get("eos_token_id"), tok.get("eos_token"), HY4_EOS_TOKEN_ID),
        ("bos", gen.get("bos_token_id"), tok.get("bos_token"), HY4_BOS_TOKEN_ID),
        ("pad", gen.get("pad_token_id"), tok.get("pad_token"), HY4_PAD_TOKEN_ID),
    )
    for name, gen_id, tok_str, pinned in pairs:
        if gen_id != pinned:
            raise ValueError(
                f"HY4 generation_config {name}_token_id {gen_id} != pinned "
                f"{pinned}."
            )
        if tok_str not in vocab or vocab[tok_str] != pinned:
            raise ValueError(
                f"HY4 tokenizer_config {name}_token {tok_str!r} does not "
                f"resolve to pinned id {pinned}."
            )


def _normalize_tool_call_arguments(messages: List[Dict]) -> List[Dict]:
    """Parse OpenAI wire-form tool-call arguments (JSON strings) to mappings.

    The checkpoint's template iterates ``arguments.items()``, so a string is
    a render error (the same gap broke GLM-5.x tools, bug_log 2026-10-30).
    The wire form is normalized here; a non-object argument payload is
    refused by name instead of being rendered as something else.
    """
    out = []
    for msg in messages:
        calls = msg.get("tool_calls") if isinstance(msg, dict) else None
        if not calls:
            out.append(msg)
            continue
        new_calls = []
        for call in calls:
            fn = call.get("function", {})
            args = fn.get("arguments")
            if isinstance(args, str):
                parsed = json.loads(args)
                if not isinstance(parsed, dict):
                    raise ValueError(
                        f"HY4 tool call {fn.get('name')!r}: arguments must "
                        f"be a JSON object, got {type(parsed).__name__}."
                    )
                call = {**call, "function": {**fn, "arguments": parsed}}
            new_calls.append(call)
        out.append({**msg, "tool_calls": new_calls})
    return out


class HyV4Tokenizer(FastTokenizer):
    """HY4 A49B tokenizer.

    Loads every asset from this package's assets/ directory (never a user
    cache, never a sibling model) and refuses to construct unless the md5
    manifest, the pinned token table, and the eos agreement all hold.
    """

    CHAT_TEMPLATE_FILENAME = "chat_template.jinja"
    # Subclasses (hy_v4_flash shares the vocab and template byte-for-byte,
    # verified by md5 2026-11-30) override this to their OWN vendored assets
    # directory; every gate below then runs against that copy. Never a
    # cross-package path: each model vendors its own files.
    ASSETS_DIR = TOKENIZER_DIR

    def __init__(self):
        assets_dir = type(self).ASSETS_DIR
        _verify_assets(assets_dir)
        with open(assets_dir / "tokenizer.json", "r") as f:
            _verify_added_tokens(json.load(f))

        super().__init__(str(assets_dir))

        if self.vocab_size != HY4_VOCAB_SIZE:
            raise ValueError(
                f"HY4 vocab size {self.vocab_size} != pinned "
                f"{HY4_VOCAB_SIZE}."
            )
        _verify_eos_agreement(assets_dir, self.tokenizer.get_vocab())

        # Template case A: the standalone Jinja file is the only renderer.
        # FastTokenizer already read tokenizer_config.json, which has no
        # chat_template key, so self.chat_template is None here unless we
        # load the file — and a missing file is a hard error, not a
        # fall-through.
        template_file = assets_dir / self.CHAT_TEMPLATE_FILENAME
        if not template_file.exists():
            raise FileNotFoundError(
                f"HY4 chat template not found at {template_file}."
            )
        self.chat_template = template_file.read_text()

        self.bos_token_id = HY4_BOS_TOKEN_ID
        self.eos_token_id = HY4_EOS_TOKEN_ID
        self.pad_token_id = HY4_PAD_TOKEN_ID
        # batchgen_worker builds its stop set from `eos_token_ids`. The
        # released generation_config names exactly one eos (120025). Whether
        # <|hy_EOT|> (120008) also acts as a stop in practice is UNVERIFIED
        # until e13 traffic; do not widen the set on a guess.
        self.eos_token_ids = {HY4_EOS_TOKEN_ID}
        self.stop_token_ids = [HY4_EOS_TOKEN_ID]

        vocab = self.tokenizer.get_vocab()
        id_to_token = {v: k for k, v in vocab.items()}
        self.eos_token = id_to_token[self.eos_token_id]
        self.pad_token = id_to_token[self.pad_token_id]
        self.bos_token = id_to_token[self.bos_token_id]

        # Compile the Jinja template once (parse cost ~10 ms; render ~30 us).
        # The checkpoint's template calls tojson(ensure_ascii=False), an
        # HF-chat-template extension plain jinja2 lacks (bug_log 2026-10-30:
        # the same gap broke every GLM-5.x tools render). Register an
        # HF-compatible tojson so the vendored grammar runs unmodified.
        from jinja2 import Environment

        def _hf_tojson(value, ensure_ascii=False, indent=None,
                       separators=None, sort_keys=False):
            return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent,
                              separators=separators, sort_keys=sort_keys)

        env = Environment(
            extensions=["jinja2.ext.loopcontrols"],
            trim_blocks=True,
            lstrip_blocks=True,
        )
        env.filters["tojson"] = _hf_tojson
        self._jinja_template = env.from_string(self.chat_template)

        logger.info(
            "HY4 tokenizer initialized: vocab_size=%d, eos=%d, pad=%d",
            self.vocab_size, self.eos_token_id, self.pad_token_id,
        )

    def process_multimodal(self, messages, *, add_generation_prompt=True, **kwargs):
        """Expand inline images in the checkpoint template's placeholder order."""
        from .processor import HYV4Processor, message_images

        ids = self.apply_chat_template(
            messages, add_generation_prompt=add_generation_prompt, **kwargs,
        )
        return HYV4Processor().serving_inputs(ids, list(message_images(messages)))

    def apply_chat_template(
        self,
        messages: List[Dict[str, str]],
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        **kwargs,
    ) -> Union[str, List[int]]:
        """Render chat with the checkpoint's Jinja template.

        The flat rendered string is re-encoded by the worker with the same
        encode() used here, so render->encode equals the reference
        ``tokenize=True`` path by construction (the post-processor adds no
        tokens of its own; verified in the oracle test).
        """
        for message in messages:
            parts = message.get("content")
            if isinstance(parts, list) and any(
                isinstance(part, dict) and (
                    part.get("type") in ("video", "video_url")
                    or "video" in part or "video_url" in part
                )
                for part in parts
            ):
                raise ValueError("HY4 does not support video inputs")
        rendered = self._jinja_template.render(
            messages=_normalize_tool_call_arguments(messages),
            bos_token=self.bos_token,
            eos_token=self.eos_token,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )
        if tokenize:
            return self.encode(rendered, add_special_tokens=False)
        return rendered

    # ---- Output parsing (markers are NON-special tokens: they survive
    # skip_special_tokens=True and must be parsed as text) ----

    _THINK_RE = re.compile(
        r"<think:opensource>(.*?)</think:opensource>", re.DOTALL
    )
    _THINK_CLOSE = "</think:opensource>"
    _TOOL_CALL_RE = re.compile(
        r"<tool_call:opensource>(.*?)</tool_call:opensource>", re.DOTALL
    )
    _ARG_RE = re.compile(
        r"<arg_key:opensource>(.*?)</arg_key:opensource>"
        r"<arg_value:opensource>(.*?)</arg_value:opensource>",
        re.DOTALL,
    )

    def parse_thinking(self, text: str) -> tuple[Optional[str], str]:
        m = self._THINK_RE.search(text)
        if m:
            reasoning = m.group(1).strip()
            visible = self._THINK_RE.sub("", text, count=1).strip()
            return reasoning, visible
        close = text.find(self._THINK_CLOSE)
        if close >= 0:
            reasoning = text[:close].strip()
            visible = text[close + len(self._THINK_CLOSE):].strip()
            return reasoning or None, visible
        return None, text

    def parse_tool_calls(self, text: str) -> tuple[Optional[list], str]:
        matches = self._TOOL_CALL_RE.findall(text)
        if not matches:
            return None, text
        tool_calls = []
        for raw in matches:
            raw = raw.strip()
            arg_start = raw.find("<arg_key:opensource>")
            if arg_start == -1:
                name = raw
                arguments = {}
            else:
                name = raw[:arg_start].strip()
                arguments = {}
                for am in self._ARG_RE.finditer(raw):
                    key = am.group(1).strip()
                    val = am.group(2).strip()
                    try:
                        arguments[key] = json.loads(val)
                    except (ValueError, json.JSONDecodeError):
                        arguments[key] = val
            tool_calls.append({
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments),
                },
            })
        visible = self._TOOL_CALL_RE.sub("", text).strip()
        return tool_calls, visible


# Registry warm-up can load tokenizers derived from this class.
from batchgen.config.tokenizer_registry import register_tokenizer  # noqa: E402

register_tokenizer("hy_v4")(HyV4Tokenizer)
