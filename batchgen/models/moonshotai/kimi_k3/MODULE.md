# `batchgen/models/moonshotai/kimi_k3/`

Kimi-K3 tokenizer, image preprocessing and vendored, md5-verified checkpoint
assets. The serving model, including the prefill-only MoonViT-V2 encoder and
PatchMergerV2 projector, lives in `kimi_linear/` and `kimi_linear/k3/`.

## Why this package exists at all

K3 and Kimi-Linear-48B share a byte-identical `tiktoken.model`. They do **not**
share special tokens. The 256 reserved slots are *named* by
`tokenizer_config.json`, and six names differ:

| id | Kimi-K3 | Kimi-Linear-48B |
|----|---------|-----------------|
| 163586 | `<\|end_of_msg\|>` | `<\|im_end\|>` |
| 163587 | `<\|open\|>` | `<\|im_user\|>` |
| 163588 | `<\|close\|>` | `<\|im_assistant\|>` |
| 163589 | `<\|sep\|>` | *(unnamed)* |
| 163590 | `[start_header_id]` | `<\|start_header_id\|>` |
| 163591 | `[end_header_id]` | `<\|end_header_id\|>` |

Serving K3 with the 48B's config renders a 12-token K3 prompt fragment as 32
marker-free BPE tokens, and `decode()` round-trips identically either way. There
is no error and no warning. That is bug_log.md 2026-07-31, and everything in
`tokenizer.py` that looks paranoid is aimed at it.

K3 also has **no Jinja chat template and no `chat_template` key**. Its format is
XTML, implemented in Python in `assets/encoding_k3.py`. `tokenizer.py` imports
that renderer verbatim rather than porting it.

## Files

| Path | What it is |
|------|------------|
| `tokenizer.py` | `KimiK3Tokenizer` renders XTML and prepares image and text prompts |
| `processor.py` | `KimiK3ImageProcessor` decodes inline images, applies NaViT resizing and builds CPU patch tensors |
| `assets/` | byte-for-byte copies of the served checkpoint; **never edit** |
| `assets/__init__.py` | load-bearing: `find_packages()` is what ships `assets/*.py` into the wheel |

## Serving gates — decide these before running K3 in production

1. **`--parse-thinking` is effectively required.** K3 declares no parsing
   default (`parse_thinking_default=False`), so without the flag the API
   `content` field is raw XTML, e.g.
   `'thoughts<|close|>think<|sep|><|open|>response<|sep|>Hello!<|close|>response<|sep|>'`.
   That decode is *correct* — `<|open|>/<|close|>/<|sep|>` are `"special": false`
   so `skip_special_tokens=True` must not strip them — but no other model in the
   repo leaks structure this way.
2. **Thinking is on by default and costs 67 tokens per prompt.** HuggingFace
   parity is `thinking=True, thinking_effort="max"`, which injects a
   thinking-effort system message: a 1-message chat is 22 ids without it and 89
   with it. Decide explicitly whether BatchGen's OpenAI seam should default
   `enable_thinking=false`.
3. **`thinking_effort` is unreachable from the API today.** The scheduler
   forwards only `enable_thinking`/`thinking`/`tools`/`preserve_thinking`.
   `ChatCompletionRequest.reasoning_effort` is a different field and is injected
   for gpt-oss only, so a K3 client's `reasoning_effort` is dropped. Its
   `Literal` is also `low|medium|high` while K3 accepts `low|high|max`.
4. **Which stop id the model actually emits is unverified.** `{163585, 163586}`
   are both configured, with 163586 (`<|end_of_msg|>`) operative per
   `generation_config.json` and `config.json`. No generation has been run.
5. **Tool calling is round-trip tested against the vendored renderer, not
   against real model output.** The renderer defines the grammar the model was
   trained to emit, so it should hold; the first real tool-calling run is the
   proof.
6. **Images are supported in user messages.** Use `image` or `image_url` parts
   with an inline PIL image or a `data:image/...;base64,...` URI. File paths,
   remote URLs, multi-frame images, `video`, `video_url` and unknown parts are
   rejected. Only the processor may generate image prompts. A direct call to
   `apply_chat_template` still rejects images and caller-supplied `image_prompts`.
7. **`/v1/completions` bypasses every check in this module.** Raw prompts go
   straight to the worker and are encoded with the structural markers enabled,
   so a completions client can inject XTML structure. This is true for every
   model in the repo, not a K3 regression, but it is the one hole
   `apply_chat_template` cannot close.

## Image prompt contract

`prepare_chat_inputs` returns IDs, a flat CPU int64 token-type tensor and a
payload. Text-only prompts return IDs and two `None` values. The equivalent
`process_multimodal` mapping includes CPU int64 `input_ids` and `token_types`.
Text and media delimiters have type -1. Each `<|media_pad|>` (163605) has the
zero-based index of its image. Only trusted image segments expand to media
tokens. Control-token spellings in caller text stay literal.

The image processor scales to at most 512 patches per side with a 16384-patch
budget before padding. It pads the bottom and right to multiples of 28 pixels,
normalizes RGB with mean and standard deviation 0.5 and packs raster-ordered
14-by-14 patches into BF16 `pixel_values`. Each `grid_thw` row is
`[1, patch_height, patch_width]`. Every 2-by-2 group yields one embedding.
`image_token_indices` gives absolute positions in the full prompt so prefill
can select the rows inside a chunk.

`image_digests` contains an ordered SHA-256 digest per decoded RGB image,
including its dimensions. Matching token IDs alone cannot establish a shared
image prefix. The worker currently rejects token-only prefix sharing for
these prompts. Shared segments require a worker that accounts for image
identity when planning reuse.

During prefill, `kimi_linear/k3/vision.py` reads the BF16 tower and projector
weights from the host skeleton. MoonViT-V2 applies bidirectional attention
within each image. For a chunk that intersects part of an image, it encodes
the whole image and selects only the rows in `[token_start, token_end)`.
PatchMergerV2 projects the merged patches to the text hidden width. The model
replaces the corresponding token embeddings before decoder layer zero and
checks the pad IDs and token types on device. The phase manager releases the
tower on prefill exit and on entry to decode. Text positions are unchanged.

## The string seam (read before changing anything in `apply_chat_template`)

The scheduler sends token IDs to the worker. A direct caller that renders
chat to a string and re-encodes it loses K3's per-segment
`allow_special` split, and the re-encoded ids can differ from HuggingFace in two
ways — forged control markers in caller text, and BPE merges drifting across the
four-way segment split `_attr` makes around every attribute value (an argument
key of `'  spaced  '` is enough; no special token required).

So `apply_chat_template(tokenize=False)` renders the string and then re-encodes
it with this tokenizer's own `encode()` and requires the result to equal the
reference segment ids. Exact, no
marker heuristics, no blind spots. Measured: 400/400 realistic conversations
pass; verification costs ~58% of one encode (8 ms on an 88 KB prompt).

Two consequences worth remembering:

- `encode()` narrows tiktoken's allowlist to the four structural markers rather
  than `"all"`. Every structural position encodes identically to upstream; the
  settings diverge only where *caller* text holds a non-structural spelling, and
  there the narrow form is the HuggingFace-correct one. Without this, "What does
  `[EOS]` mean in a tokenizer?" silently injects stop token 163585 into the
  prompt body — or, under a marker-scanning design, gets rejected outright.
- The scheduler calls `prepare_chat_inputs` once per request, so rejected image
  sources fail during prompt construction before reaching a worker.

## Tests

`tests/test_kimi_k3_tokenizer.py` covers text rendering.
`tests/unit/models/kimi_k3/` covers image processing, checkpoint validation,
the encoder and projector, packed and padded prefill, and phase changes on CPU.

```bash
pytest tests/test_kimi_k3_tokenizer.py -q

# with the real checkpoint (<gpu-host>), oracle enabled and skips banned:
KIMI_K3_CHECKPOINT=/path/to/models/Kimi-K3 \
  KIMI_K3_STRICT=1 pytest tests/test_kimi_k3_tokenizer.py -q
```

`KIMI_K3_STRICT=1` turns every skip into a failure, so a CI image missing
`tokenizers` cannot report green with zero coverage.

## Re-vendoring procedure

1. Copy files wholesale from the served checkpoint; md5-verify each one.
2. Run the suite. The pinned tables (`KIMI_K3_ADDED_TOKENS`,
   `KIMI_K3_ADDITIONAL_SPECIAL_TOKENS`, `KIMI_K3_ALL_SPECIAL_IDS`,
   `KIMI_K3_STRUCTURAL_MARKERS`) fail loudly if the layout moved.
3. A failure is a decision point for a human, not something to "fix" by updating
   the constant reflexively. Special-token drift is silent prompt corruption.
4. If the renderer gained a fifth structural marker, guard G9 catches it — and
   `encode()`'s allowlist and the verification both need re-deriving.
