# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                            #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
#  you may not use this file except in compliance with the license.             #
#                                                                               #
#  you may obtain a copy of the license at                                      #
#                                                                               #
#                  http://www.apache.org/licenses/license-2.0                   #
#                                                                               #
#  unless required by applicable law or agreed to in writing, software          #
#  distributed under the license is distributed on an "as is" basis,            #
#  without warranties or conditions of any kind, either express or implied.     #
#  see the license for the specific language governing permissions and          #
#  limitations under the license.                                               #
# ---------------------------------------------------------------------------- #

"""DeepSeek-V4.1 checkpoint tokenizer and BatchGen prompt adapter."""

import json
import uuid
from pathlib import Path

import torch

from batchgen.config import tokenizer_registry
from batchgen.config.fast_tokenizer import FastTokenizer

from .assets.encoding import encoding_dsv41 as encoding
from .config import DeepSeekV41FlashConfig

TOKENIZER_DIR = Path(__file__).parent / "assets"


@tokenizer_registry.register_tokenizer("deepseek_v41")
class DeepSeekV41Tokenizer(FastTokenizer):
    """Load V4.1 assets from an explicit checkpoint or the model package."""

    image_token_id = DeepSeekV41FlashConfig.image_token_id
    unk_token_id = None

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return self.tokenizer.token_to_id(token)

    def __init__(self, tokenizer_path: str | Path | None = None):
        path = TOKENIZER_DIR if tokenizer_path is None else Path(tokenizer_path)
        for filename in ("tokenizer.json", "tokenizer_config.json"):
            if not (path / filename).is_file():
                raise FileNotFoundError(f"Missing DeepSeek-V4.1 tokenizer asset: {path / filename}")
        super().__init__(str(path))
        # Checkpoint vocabulary is fixed for the lifetime of this adapter.
        self._plain, self._special_ids = encoding._literal_tokenizer(
            self.tokenizer,
            self.tokenizer.get_vocab_size(with_added_tokens=False),
            len(self.tokenizer.get_added_tokens_decoder()),
        )

    def _setup_special_tokens(self, config: dict) -> None:
        # FastTokenizer otherwise guesses EOS and uses it as padding when absent.
        added = {
            token.content: index
            for index, token in self.tokenizer.get_added_tokens_decoder().items()
        }
        for name, token, expected in (
            ("bos_token", encoding.bos_token, 0),
            ("eos_token", encoding.eos_token, 1),
            ("pad_token", encoding.eos_token, 1),
        ):
            if (
                self._extract_token_string(config.get(name)) != token
                or added.get(token) != expected
            ):
                raise ValueError(f"DeepSeek-V4.1 requires {name}={token!r} at ID {expected}")
            setattr(self, name, token)
            setattr(self, name + "_id", expected)
        if added.get(encoding.IMAGE_PLACEHOLDER) != self.image_token_id:
            raise ValueError(
                f"DeepSeek-V4.1 requires {encoding.IMAGE_PLACEHOLDER} at ID {self.image_token_id}"
            )
        for token in (
            encoding.SYSTEM_SP_TOKEN,
            encoding.USER_SP_TOKEN,
            encoding.ASSISTANT_SP_TOKEN,
            encoding.thinking_start_token,
            encoding.thinking_end_token,
            encoding.dsml_token,
        ):
            if token not in added:
                raise ValueError(f"Missing DeepSeek-V4.1 control token {token!r}")

    @property
    def backend_tokenizer(self):
        """The vendored tokenizer expects the HF fast tokenizer interface."""
        return self.tokenizer

    def __len__(self) -> int:
        """Engram builds one map entry per backend ID, including added tokens."""
        return self.tokenizer.get_vocab_size(with_added_tokens=True)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        # V4.1 never adds BOS/EOS automatically. Only the template marks
        # control spans. Plain input is always literal, even in batch mode.
        prompt = text if isinstance(text, encoding._Prompt) else encoding._Prompt(text)
        return self._encode_prompts([prompt])[0]

    def _encode_prompts(self, prompts):
        # Flatten only literal slices. Control IDs are inserted at the original
        # boundaries, so literal user text can never inject template markers.
        literals, layouts = [], []
        for prompt in prompts:
            layout = []
            cursor = 0
            for start, end in prompt.special_spans:
                if start > cursor:
                    literals.append(prompt[cursor:start])
                    layout.append(None)
                token = prompt[start:end]
                if token not in self._special_ids:
                    raise ValueError(f"Tokenizer does not define control token {token!r}")
                layout.append(self._special_ids[token])
                cursor = end
            if cursor < len(prompt):
                literals.append(prompt[cursor:])
                layout.append(None)
            layouts.append(layout)
        encoded = iter(
            self._plain.encode_batch(literals, add_special_tokens=False) if literals else ()
        )
        rows = []
        for layout in layouts:
            ids = []
            for token in layout:
                if token is None:
                    ids.extend(next(encoded).ids)
                else:
                    ids.append(token)
            rows.append(ids)
        return rows

    def prepare_chat_inputs(self, messages, **kwargs):
        """Return prompt IDs, optional CPU token types and prompt-relative images."""
        return self.prepare_chat_inputs_batch([messages], **kwargs)[0]

    def prepare_chat_inputs_batch(self, messages_batch, **kwargs):
        """Prepare conversations in input order with one Rayon batch for text."""
        rows, prompts, indices = [], [], []
        for messages in messages_batch:
            prompt, media = self._render_chat(messages, **kwargs)
            if media["images"]:
                rows.append(self._prepare_images(prompt, media["images"]))
            else:
                indices.append(len(rows))
                prompts.append(prompt)
                rows.append(None)
        for i, ids in zip(indices, self._encode_prompts(prompts)):
            if self.image_token_id in ids:
                raise ValueError("Image placeholder without an image")
            rows[i] = ids, None, None
        return rows

    def _render_chat(self, messages, **kwargs):
        def validate_parts(content):
            if isinstance(content, list):
                for part in content:
                    kind = part.get("type")
                    if kind == "tool_result":
                        validate_parts(part.get("content"))
                    elif kind not in ("text", "image", "image_url"):
                        raise ValueError(f"Unsupported chat content part: {kind}")

        for message in messages:
            validate_parts(message.get("content"))
        return self.apply_chat_template(
            messages, tokenize=False, return_multi_modal_data=True, **kwargs
        )

    def _prepare_images(self, prompt, images):
        from .image_processor import prepare_vl_inputs

        # The checkpoint config exposes both the tower geometry and resize limits.
        ids, types, inputs = prepare_vl_inputs(prompt, images, self, DeepSeekV41FlashConfig())
        return ids, torch.tensor(types, dtype=torch.long, device="cpu"), inputs

    def apply_chat_template(
        self,
        messages: list[dict],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        return_multi_modal_data: bool = False,
        **kwargs,
    ):
        """The V4.1 transition rules determine the generation header."""
        rendered = [dict(message) for message in messages]
        for field in ("tools", "response_format"):
            if kwargs.get(field) is not None and not any(field in m for m in rendered):
                if not rendered or rendered[0].get("role") != "system":
                    rendered.insert(0, {"role": "system", "content": ""})
                rendered[0][field] = kwargs[field]

        thinking = kwargs.get("enable_thinking", kwargs.get("thinking", False))
        prompt, media = encoding.encode_messages(
            rendered,
            thinking_mode="thinking" if thinking else "chat",
            drop_thinking=not kwargs.get("preserve_thinking", False),
            reasoning_effort=kwargs.get("reasoning_effort"),
            return_multi_modal_data=True,
        )
        result = self.encode(prompt) if tokenize else prompt
        return (result, media) if return_multi_modal_data else result

    def __call__(
        self,
        texts: str | list[str],
        return_tensors: str | None = "pt",
        padding: bool = True,
        truncation: bool = False,
        return_attention_mask: bool = True,
        max_length: int | None = None,
    ):
        # FastTokenizer.encode_batch would re-interpret literal control strings.
        if isinstance(texts, str):
            texts = [texts]
        rows = self._encode_prompts(
            text if isinstance(text, encoding._Prompt) else encoding._Prompt(text) for text in texts
        )
        if truncation and max_length is not None:
            rows = [row[:max_length] for row in rows]
        masks = [[1] * len(row) for row in rows]
        if padding and rows:
            width = max(map(len, rows))
            for row, mask in zip(rows, masks):
                pad = width - len(row)
                row.extend([self.pad_token_id] * pad)
                mask.extend([0] * pad)
        result = {"input_ids": rows}
        if return_attention_mask:
            result["attention_mask"] = masks
        if return_tensors == "pt":
            return {key: torch.tensor(value, dtype=torch.long) for key, value in result.items()}
        return result

    def parse_thinking(self, text: str) -> tuple[str | None, str]:
        reasoning, closed, visible = text.partition(encoding.thinking_end_token)
        if not closed or encoding.thinking_end_token in visible:
            return None, text
        return reasoning.strip() or None, visible

    def parse_tool_calls(self, text: str) -> tuple[list | None, str]:
        """Keep malformed completions as content under BaseTokenizer's contract."""
        mode = "thinking" if encoding.thinking_end_token in text else "chat"
        try:
            parsed = encoding.parse_message_from_completion_text(
                text if text.endswith(self.eos_token) else text + self.eos_token,
                thinking_mode=mode,
            )
            calls = parsed["tool_calls"]
            for call in calls:
                json.loads(call["function"]["arguments"])
                call["id"] = f"call_{uuid.uuid4().hex[:24]}"
        except (ValueError, AssertionError):
            return None, text
        if not calls:
            return None, text
        content = parsed["content"]
        if mode == "thinking":
            content = parsed["reasoning_content"] + encoding.thinking_end_token + content
        return calls, content.strip()
