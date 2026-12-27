# Copyright (c) 2025-2026 BatchGen Team
# Licensed under the Apache License, Version 2.0
"""Blackwell KDA prefill and fused decode against the FP32 recurrent oracle."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="FlashInfer persistent KDA requires SM100 or SM103",
)


def _check(actual, expected, dtype):
    assert actual.dtype == dtype
    assert actual.shape == expected.shape
    delta = actual.float() - expected.float()
    assert delta.norm() <= 1e-2 * expected.float().norm()
    assert F.cosine_similarity(actual.float().flatten(), expected.float().flatten(), dim=0) >= 0.9999


@pytest.mark.parametrize("heads", [12, 96])
@pytest.mark.parametrize("segment_tokens", [None, 128])
@torch.inference_mode()
def test_persistent_prefill_to_decode(heads, segment_tokens):
    from flashinfer.kda_decode import fused_kda_decode

    from batchgen.models.moonshotai.kimi_k3.kda_reference import (
        l2norm_ref,
        naive_kda_lowerbound_gate,
        naive_recurrent_kda,
    )
    from batchgen.models.moonshotai.kimi_linear import serving_modules as serving

    torch.manual_seed(310)
    device = torch.device("cuda", torch.cuda.current_device())
    kernel = serving._flashinfer_kda_prefill_backend(device)
    assert kernel is not None
    dim = 128
    channels = heads * dim
    bf16 = torch.bfloat16

    def rand(*shape, dtype=bf16):
        return torch.randn(*shape, device=device, dtype=dtype)

    layer = SimpleNamespace(
        A_log=rand(heads, dtype=torch.float32) * 0.1,
        dt_bias=rand(channels, dtype=torch.float32) * 0.2 - 2,
        gate_lower_bound=-5.0,
    )

    def reference(q, k, v, g, beta, initial):
        gate = naive_kda_lowerbound_gate(g, layer.A_log, layer.dt_bias, -5.0)
        return naive_recurrent_kda(
            l2norm_ref(q), l2norm_ref(k), v.float(), gate, beta.float().sigmoid(),
            initial_state=initial, output_final_state=True,
        )

    # Cuts at 128, 255 and 383 leave a one-token tail after resuming
    # both sequences from partial states. Slot zero is the decode null row.
    bounds = (0, 191, 384)
    cu = torch.tensor(bounds, device=device, dtype=torch.int32)
    slots = torch.tensor([2, 1], device=device, dtype=torch.int32)
    batch = slots.numel()
    pool = rand(batch + 1, heads, dim, dim, dtype=torch.float32) * 0.05
    pool[0].zero_()
    inputs = [rand(1, bounds[-1], heads, dim) for _ in range(4)]
    inputs.append(rand(1, bounds[-1], heads))
    outputs, states = [], []
    for i, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
        initial = pool.index_select(0, slots[i:i + 1]).transpose(-1, -2)
        out, state = reference(*(x[:, lo:hi] for x in inputs), initial)
        outputs.append(out)
        states.append(state)
    expected_state = torch.cat(states)
    actual = serving._kda_chunk_segments(
        kernel, *inputs, cu, slots, pool, serving._kda_kernel_kwargs(layer, flashinfer=True),
        segment_tokens, recurrent_layout="vk",
    )
    _check(actual, torch.cat(outputs, dim=1), bf16)
    _check(pool.index_select(0, slots).transpose(-1, -2), expected_state, torch.float32)

    # A unit last tap makes the decode convolution exactly SiLU(x). Feed
    # the prefill pool directly to the real fused decoder in native VK order.
    weight = torch.zeros(3, 4, channels, device=device)
    weight[:, -1] = 1
    conv = torch.zeros(batch + 1, 3, 3 * channels, device=device, dtype=bf16).transpose(1, 2)
    norm = torch.ones(dim, device=device)
    for _ in range(4):
        x = rand(batch, 3 * channels)
        g, z = (rand(1, batch, heads, dim) for _ in range(2))
        beta = rand(1, batch, heads)
        output = torch.empty_like(g)
        fused_kda_decode(
            x=x, weight=weight, conv_state=conv, raw_gate=g, raw_beta=beta,
            A_log=layer.A_log, dt_bias=layer.dt_bias, state_indices=slots, state=pool,
            output_gate=z, norm_weight=norm, lower_bound=-5.0, norm_eps=1e-5,
            output=output, backend="auto", state_indices_mode="unique_or_null",
        )
        qkv = F.silu(x.float()).view(batch, 3, heads, dim).chunk(3, dim=1)
        out, expected_state = reference(
            *qkv, g.transpose(0, 1), beta.transpose(0, 1), expected_state,
        )
        out = out * torch.rsqrt(out.square().mean(-1, keepdim=True) + 1e-5)
        _check(output, out.transpose(0, 1) * z.float().sigmoid(), bf16)
        _check(pool.index_select(0, slots).transpose(-1, -2), expected_state, torch.float32)
    assert not torch.count_nonzero(pool[0])
