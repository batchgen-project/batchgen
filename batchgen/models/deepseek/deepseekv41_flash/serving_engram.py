"""V4.1 Flash Engram operators for packed tokens and caller-owned host tables."""

import torch

from batchgen_kernels.ue8m0 import decode_ue8m0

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
        "batchgen_kernels.triton.dsv41_engram",
        "batchgen_kernels.ue8m0",
    ),
}

_HASH_COLS = 24
_HEAD_DIM = 256
_HC = 4
_DIM = 5120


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
