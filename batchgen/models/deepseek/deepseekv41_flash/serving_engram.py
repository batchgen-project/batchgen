"""V4.1 Flash Engram operators for packed tokens and caller-owned host tables."""

import torch

from batchgen_kernels.ue8m0 import decode_ue8m0

from .engram import DeepSeekV41EngramTokenizerMap, EngramLayout, NgramHashState
from .serving_kv import tail_page_for_length
from .serving_mxfp8 import mxfp8_linear

MODULE_CONTRACT = {
    "purpose": "Map Engram table shards and launch lookup and residual gating.",
    "state_lifetime": "phase",
    "owned_mutable_state": (
        "MappedFP8UE8M0EngramTable.weight",
        "MappedFP8UE8M0EngramTable.scale",
        "MappedFP8UE8M0EngramTable.weight_address",
        "MappedFP8UE8M0EngramTable.scale_address",
        "MappedFP8UE8M0EngramTable._in_use",
    ),
    "allowed_collaborators": (
        "batchgen.models.deepseek.deepseekv41_flash.engram",
        "batchgen.models.deepseek.deepseekv41_flash.serving_kv",
        "batchgen.models.deepseek.deepseekv41_flash.serving_mxfp8",
        "batchgen.models.deepseek.deepseekv41_flash.tokenizer",
        "batchgen_kernels.triton.dsv41_engram",
        "batchgen_kernels.ue8m0",
    ),
}

_HASH_COLS = 24
_HEAD_DIM = 256
_HC = 4
_DIM = 5120


def build_hash_state(c, device):
    """Keep only the immutable lookup tables on the worker device."""
    from .tokenizer import DeepSeekV41Tokenizer

    layout = EngramLayout.build(
        c.engram_layer_ids, c.engram_max_ngram_size, c.engram_n_heads,
        c.engram_head_dim, c.engram_vocab_size,
    )
    if layout.num_embeddings != c.engram_num_embeddings:
        raise ValueError("Engram prime buckets differ from published table sizes")
    mapping = DeepSeekV41EngramTokenizerMap.from_tokenizer(
        DeepSeekV41Tokenizer(), c.engram_compressed_vocab_size, c.engram_pad_token_id
    )
    return NgramHashState(mapping, layout, 1, 1).to(device)


def _packed_ngrams(batch, current, n):
    """Build causal windows without padding the chunk to the longest row."""
    prior = batch.prior_history
    if any(parent >= 0 for parent in batch.parents):
        # A shared segment ends at a full page, so its last three IDs
        # are in the segment itself, regardless of its own ancestry.
        parents = torch.tensor(batch.parents, device=current.device)
        ends = batch.cu_seqlens_q[parents + 1]
        indices = ends[:, None] + torch.arange(1 - n, 0, device=current.device)
        prior = torch.where((parents >= 0)[:, None], current[indices.clamp_min(0)], prior)
        batch.prior_history = prior
    rows = batch.row_of_tok.long()
    begin = batch.cu_seqlens_q[rows]
    lanes = torch.arange(len(current), device=current.device) - begin
    offsets = lanes[:, None] + torch.arange(1 - n, 1, device=current.device)
    tokens = torch.where(
        offsets < 0,
        prior[rows[:, None], (offsets + n - 1).clamp_max(n - 2)],
        current[(begin[:, None] + offsets).clamp_min(0)],
    )
    batch.history = tokens[:, 1:].contiguous()
    return tokens.flip(-1).unsqueeze(0)


def hash_interval(state, batch, ids, image_mask):
    """Stage compressed IDs with the interval, including DEAD at image boundaries."""
    current = state.token_map.index_select(0, ids.reshape(-1)).view_as(ids)
    if image_mask is not None:
        current = current.masked_fill(image_mask, state.DEAD)
    n = state.layout.max_ngram_size
    if batch.varlen_prefill:
        tokens = _packed_ngrams(batch, current.flatten(), n)
    else:
        pages = tail_page_for_length(batch.table, batch.starts, batch.pages.page_size)
        previous = batch.pages.history.index_select(0, pages.clamp_min(0))
        previous = previous.masked_fill(pages[:, None] < 0, state.DEAD)
        batch.history = torch.cat((previous, current), 1)
        tokens = batch.history.unfold(1, n, 1).flip(-1)
    blocked = (tokens == state.DEAD).cumsum(-1) > 0
    products = tokens.masked_fill(blocked, state.pad_id).unsqueeze(2) * state.multipliers
    rolling, hashes = products[..., 0], []
    for i in range(1, n):
        rolling = torch.bitwise_xor(rolling, products[..., i])
        hashes.append(rolling.unsqueeze(-1) % state.primes[:, i - 1])
    return (torch.cat(hashes, dim=-1) + state.offsets).flatten(0, 1)


class ServingEngram(torch.nn.Module):
    def __init__(self, weights, device, rows):
        super().__init__()
        if len(weights["embed.weight"]) != rows:
            raise ValueError("expected the complete mapped Engram table")
        self.table = MappedFP8UE8M0EngramTable(
            weights["embed.weight"], weights["embed.scale"], device
        )
        self.weight = weights["wkv.weight"].to(device, non_blocking=True)
        self.scale = weights["wkv.scale"].to(device, non_blocking=True)
        self.q_weight = weights["q_weight"].to(device, torch.float32, non_blocking=True)
        self.k_weight = weights["k_weight"].to(device, torch.float32, non_blocking=True)

    def forward(self, x, hashes, image_mask):
        values = self.table.lookup(hashes)
        kv = mxfp8_linear(values, self.weight, self.scale)
        key, value = kv.split((_HC * _DIM, _DIM), -1)
        return engram_gate_residual(
            x, key.view(-1, _HC, _DIM).contiguous(), value.contiguous(),
            self.q_weight, self.k_weight, image_mask,
        )


def _check_table(weight, scale, row_start):
    if (
        weight.device.type != "cpu"
        or scale.device.type != "cpu"
        or weight.ndim != 2
        or weight.shape[0] == 0
        or weight.shape[1] != _HEAD_DIM
        or weight.dtype != torch.float8_e4m3fn
        or scale.shape != (len(weight), _HEAD_DIM // 32)
        or scale.dtype not in (torch.float8_e8m0fnu, torch.uint8)
        or not weight.is_contiguous()
        or not scale.is_contiguous()
    ):
        raise ValueError(
            "Engram requires contiguous host E4M3FN [rows,256] "
            "and UE8M0 [rows,8]"
        )
    if not isinstance(row_start, int) or row_start < 0:
        raise ValueError("expected a nonnegative Engram shard row_start")


def _check_ids(hash_ids, device):
    if (
        hash_ids.device != device
        or hash_ids.ndim != 2
        or hash_ids.shape[1] != _HASH_COLS
        or hash_ids.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(
            f"expected integer Engram hashes [tokens,24] on {device}"
        )


def reference_engram_lookup(weight, scale, hash_ids, *, row_start=0):
    """CPU oracle. Gather the requested rows before decoding their scales."""
    _check_table(weight, scale, row_start)
    _check_ids(hash_ids, torch.device("cpu"))
    rows = hash_ids.flatten().long() - row_start
    live = (rows >= 0) & (rows < len(weight))
    rows = rows.masked_fill(~live, 0)
    values = weight.index_select(0, rows).float().unflatten(1, (-1, 32))
    raw = scale.view(torch.uint8).index_select(0, rows)
    scales = decode_ue8m0(raw.masked_fill(~live[:, None], 127))
    result = (values * scales[..., None]).masked_fill(~live[:, None, None], 0)
    return result.bfloat16().reshape(len(hash_ids), _HASH_COLS * _HEAD_DIM)


def _mapped_address(host):
    from cuda.bindings import runtime

    status, address = runtime.cudaHostGetDevicePointer(host.data_ptr(), 0)
    if int(status) or not address:
        raise RuntimeError(f"cudaHostGetDevicePointer failed with {status}")
    return int(address)


class MappedFP8UE8M0EngramTable:
    """Borrow a pinned table until close. Only device='cpu' permits unpinned tests.

    The owner must retain the mapping through the last CUDA graph replay.
    Registration belongs to the owner, so close never unregisters its tensors.
    """

    def __init__(self, weight, scale, device="cuda", *, row_start=0):
        _check_table(weight, scale, row_start)
        self.device = torch.device(device)
        self.weight_address = self.scale_address = None
        if self.device.type == "cuda":
            if not weight.is_pinned() or not scale.is_pinned():
                raise ValueError("Engram weight and scale must both be pinned")
            with torch.cuda.device(self.device):
                self.weight_address = _mapped_address(weight)
                self.scale_address = _mapped_address(scale)
                self.device = torch.device("cuda", torch.cuda.current_device())
        elif self.device.type != "cpu":
            raise ValueError(
                "Engram requires CUDA or an explicit CPU reference"
            )
        self.weight, self.scale = weight, scale
        self.row_start = row_start
        self._in_use = False

    @property
    def closed(self):
        return self.weight is None

    def _check_open(self):
        if self.closed:
            raise RuntimeError("Engram table is closed")

    def reference_lookup(self, hash_ids):
        self._check_open()
        return reference_engram_lookup(
            self.weight, self.scale, hash_ids, row_start=self.row_start
        )

    def lookup(self, hash_ids):
        """Return [tokens,6144] BF16. Sum shard contributions before WKV."""
        self._check_open()
        if self.device.type != "cuda":
            raise RuntimeError("Engram lookup requires a mapped CUDA table")
        _check_ids(hash_ids, self.device)
        from batchgen_kernels.triton.dsv41_engram import (
            dsv41_engram_lookup_fp8_ue8m0_kernel,
        )

        out = hash_ids.new_empty(
            (len(hash_ids), _HASH_COLS * _HEAD_DIM), dtype=torch.bfloat16
        )
        if hash_ids.numel():
            with torch.cuda.device(self.device):
                dsv41_engram_lookup_fp8_ue8m0_kernel[(hash_ids.numel(),)](
                    self.weight_address,
                    self.scale_address,
                    hash_ids,
                    out,
                    self.row_start,
                    len(self.weight),
                    *hash_ids.stride(),
                    _HASH_COLS,
                    _HEAD_DIM,
                    num_warps=1,
                )
                self._in_use = True
        return out

    def close(self):
        if self._in_use:
            # Teardown only. Raw host addresses are invisible to the allocator.
            torch.cuda.synchronize(self.device)
            self._in_use = False
        self.weight_address = self.scale_address = None
        self.weight = self.scale = None

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *exc):
        self.close()


def _check_gate(x, key, value, q_weight, k_weight, image_mask):
    if (
        x.ndim != 3
        or x.shape[1] != _HC
        or x.shape[2] == 0
        or key.shape != x.shape
        or value.shape != (len(x), x.shape[2])
        or q_weight.shape != x.shape[1:]
        or k_weight.shape != x.shape[1:]
        or any(
            t.device != x.device
            or t.dtype not in (torch.bfloat16, torch.float32)
            for t in (x, key, value, q_weight, k_weight)
        )
    ):
        raise ValueError(
            "expected colocated Engram streams, keys, value and weights"
        )
    if image_mask is not None and (
        image_mask.device != x.device
        or image_mask.shape != (len(x),)
        or image_mask.dtype != torch.bool
    ):
        raise ValueError("expected one boolean image mask per token")


def reference_engram_gate_residual(
    x, key, value, q_weight, k_weight, image_mask=None
):
    """CPU oracle. Normalize each HC stream separately in FP32."""
    _check_gate(x, key, value, q_weight, k_weight, image_mask)
    if x.device.type != "cpu":
        raise ValueError("Engram reference requires CPU tensors")
    h, key = x.float(), key.float()
    weight = q_weight.float() * k_weight.float()
    rstd = torch.rsqrt(h.square().mean(-1) + 1e-20) * torch.rsqrt(
        key.square().mean(-1) + 1e-20
    )
    dot = (h * weight * key).sum(-1) * rstd * x.shape[-1] ** -0.5
    gate = torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot).sigmoid()
    result = h + gate[..., None] * value.float()[:, None]
    if image_mask is not None:
        result = torch.where(image_mask[:, None, None], h, result)
    return result.to(x.dtype)


def engram_gate_residual(x, key, value, q_weight, k_weight, image_mask=None):
    """Gate the shared value into [tokens,4,5120]. True image slots retain x."""
    _check_gate(x, key, value, q_weight, k_weight, image_mask)
    if (
        not x.is_cuda
        or x.shape[-1] != _DIM
        or x.dtype != torch.bfloat16
        or x.stride(-1) != 1
        or key.stride()[1:] != (_DIM, 1)
        or value.stride(-1) != 1
        or not q_weight.is_contiguous()
        or not k_weight.is_contiguous()
        or (image_mask is not None and not image_mask.is_contiguous())
    ):
        raise ValueError(
            "expected CUDA BF16 Engram streams and packed WKV rows"
        )
    from batchgen_kernels.triton.dsv41_engram import (
        dsv41_engram_gate_residual_kernel,
    )

    out = x.new_empty(x.shape)
    if len(x):
        with torch.cuda.device(x.device):
            dsv41_engram_gate_residual_kernel[(len(x) * _HC,)](
                x,
                key,
                value,
                q_weight,
                k_weight,
                image_mask,
                out,
                x.stride(0),
                x.stride(1),
                key.stride(0),
                value.stride(0),
                _HC,
                _DIM,
                8192,
                image_mask is not None,
                num_warps=8,
            )
    return out
