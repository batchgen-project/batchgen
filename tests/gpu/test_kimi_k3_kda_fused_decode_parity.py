"""Focused correctness gate for the AOT K3 KDA decode fusion.

The serving pool uses FLA's default recurrent-state layout ``[K, V]``.  The
test deliberately keeps the convolution weights to ``[0, 0, 0, 1]`` so the
reference can construct the post-convolution input without another extension;
the fused kernel still performs the real state shift and recurrence.
"""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn.functional as F

if os.environ.get("K3_GPU_STAGE") == "1" and not torch.cuda.is_available():
    raise RuntimeError(
        "K3_GPU_STAGE=1 but CUDA is unavailable — this staged run must not "
        "silently skip."
    )

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("heads", [3, 6, 12])
def test_fused_kda_matches_fla_and_preserves_padding(heads: int, version: int):
    from fla.ops.kda.fused_recurrent import fused_recurrent_kda_fwd

    from batchgen_kernels.attention.kda_fused_decode import kda_fused_decode

    torch.manual_seed(20260829 + heads)
    device = torch.device("cuda")
    head_dim = 128
    segment = heads * head_dim
    batch = 3
    slots = torch.tensor([0, -1, 2], dtype=torch.int32, device=device)

    mixed_qkv = torch.randn(
        batch, 3 * segment, dtype=torch.bfloat16, device=device
    )
    forget_gate = torch.randn(batch, segment, dtype=torch.bfloat16, device=device)
    beta = torch.randn(batch, heads, dtype=torch.bfloat16, device=device)
    onorm_gate = torch.randn(batch, segment, dtype=torch.bfloat16, device=device)
    a_log = torch.randn(heads, dtype=torch.float32, device=device)
    dt_bias = torch.randn(segment, dtype=torch.float32, device=device)
    onorm_weight = torch.randn(head_dim, dtype=torch.float32, device=device)

    # The last tap is exactly one and the history starts at zero.  The fused
    # convolution therefore consumes silu(mixed_qkv) while still exercising
    # the in-place three-tap shift for valid slots.
    conv_weights = []
    conv_biases = []
    conv_states = []
    for _ in range(3):
        weight = torch.zeros(segment, 4, dtype=torch.float32, device=device)
        weight[:, 3] = 1.0
        conv_weights.append(weight)
        conv_biases.append(torch.zeros(segment, dtype=torch.float32, device=device))
        conv_states.append(
            torch.zeros(3, segment, 3, dtype=torch.bfloat16, device=device)
        )

    state = torch.randn(
        3, heads, head_dim, head_dim, dtype=torch.float32, device=device
    )
    state_before = state.clone()
    conv_before = [pool.clone() for pool in conv_states]
    fused = kda_fused_decode(
        mixed_qkv,
        forget_gate,
        beta,
        conv_states[0],
        conv_states[1],
        conv_states[2],
        conv_weights[0],
        conv_weights[1],
        conv_weights[2],
        conv_biases[0],
        conv_biases[1],
        conv_biases[2],
        a_log,
        dt_bias,
        onorm_gate,
        onorm_weight,
        state,
        slots,
        scale=head_dim ** -0.5,
        onorm_eps=1e-5,
        lower_bound=-5.0,
        version=version,
    )

    valid = torch.tensor([0, 2], dtype=torch.long, device=device)
    # The fused kernel evaluates the convolution in fp32 after reading the
    # BF16 input.  Feeding the same fp32 SiLU values to FLA isolates the
    # recurrent layout/recurrence rather than a separate conv implementation.
    qkv = [
        mixed_qkv[:, i * segment : (i + 1) * segment].float()
        for i in range(3)
    ]
    conv_output = [F.silu(x[valid]) for x in qkv]
    q, k, v = [x.view(2, 1, heads, head_dim) for x in conv_output]
    state_ref = state_before[valid].clone()
    recurrent, _ = fused_recurrent_kda_fwd(
        q=q,
        k=k,
        v=v,
        g=forget_gate[valid].float().view(2, 1, heads, head_dim),
        beta=beta[valid].float().view(2, 1, heads),
        A_log=a_log,
        dt_bias=dt_bias,
        initial_state=state_ref,
        output_final_state=True,
        inplace_final_state=True,
        state_v_first=False,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        lower_bound=-5.0,
    )
    recurrent = recurrent[:, 0]
    ref = recurrent * torch.rsqrt(
        recurrent.square().mean(dim=-1, keepdim=True) + 1e-5
    )
    ref = ref * onorm_weight.view(1, 1, head_dim)
    ref = ref * torch.sigmoid(onorm_gate[valid].float().view(2, heads, head_dim))
    ref = ref.reshape(2, segment).to(torch.bfloat16)

    actual = fused[valid]
    delta = (actual.float() - ref.float()).abs()
    rel_l2 = torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(
        ref.float()
    ).clamp_min(1e-30)
    cosine = F.cosine_similarity(
        actual.float().reshape(1, -1), ref.float().reshape(1, -1)
    ).item()
    assert delta.max().item() <= 3e-2
    assert rel_l2.item() <= 1e-2
    assert cosine >= 0.999

    # Native pool is [slots, heads, K, V].  A valid update must match FLA's
    # default state convention, and the padding row must remain untouched.
    state_delta = (state[valid] - state_ref).abs()
    assert state_delta.max().item() <= 2e-2
    assert (
        torch.linalg.vector_norm(state_delta)
        / torch.linalg.vector_norm(state_ref).clamp_min(1e-30)
    ).item() <= 2e-3
    assert torch.equal(state[1], state_before[1])
    assert torch.equal(fused[1], torch.zeros_like(fused[1]))

    for pool, before, raw in zip(conv_states, conv_before, qkv):
        expected = before.clone()
        expected[valid, :, 0] = before[valid, :, 1]
        expected[valid, :, 1] = before[valid, :, 2]
        expected[valid, :, 2] = raw[valid].to(torch.bfloat16)
        assert torch.equal(pool, expected)
        assert torch.equal(pool[1], before[1])


def test_version_two_matches_version_one_at_the_decode_bucket():
    """Bucket 128, 12 local heads, real-looking conv taps and a permuted slot
    map with padding rows: version 2 differs from version 1 only by the fp32
    summation order over K."""
    from batchgen_kernels.attention.kda_fused_decode import kda_fused_decode

    torch.manual_seed(20261101)
    device = torch.device("cuda")
    heads, head_dim, batch, slots_total = 12, 128, 128, 160
    segment = heads * head_dim
    slots = torch.randperm(slots_total, device=device)[:batch].to(torch.int32)
    slots[torch.tensor([5, 77, 127], device=device)] = -1

    inputs = dict(
        mixed_qkv=torch.randn(batch, 3 * segment, dtype=torch.bfloat16,
                              device=device),
        forget_gate=torch.randn(batch, segment, dtype=torch.bfloat16,
                                device=device),
        beta=torch.randn(batch, heads, dtype=torch.bfloat16, device=device),
    )
    weights = [torch.randn(segment, 4, device=device) * 0.5 for _ in range(3)]
    biases = [torch.randn(segment, device=device) * 0.1 for _ in range(3)]
    a_log = torch.randn(heads, device=device)
    dt_bias = torch.randn(segment, device=device)
    onorm_gate = torch.randn(batch, segment, dtype=torch.bfloat16,
                             device=device)
    onorm_weight = torch.randn(head_dim, device=device)
    conv0 = [torch.randn(slots_total, segment, 3, dtype=torch.bfloat16,
                         device=device) for _ in range(3)]
    state0 = torch.randn(slots_total, heads, head_dim, head_dim,
                         device=device) * 0.1

    def run(version):
        conv = [pool.clone() for pool in conv0]
        state = state0.clone()
        out = kda_fused_decode(
            inputs["mixed_qkv"], inputs["forget_gate"], inputs["beta"],
            *conv, *weights, *biases, a_log, dt_bias, onorm_gate,
            onorm_weight, state, slots,
            scale=head_dim ** -0.5, onorm_eps=1e-5, lower_bound=-5.0,
            version=version,
        )
        return out, state, conv

    results = {}
    for version in (1, 2):
        results[version] = run(version)
        # Bit-identical across launches: a shared-scratch race between the
        # q and k norm reductions once made some warps scale q by k's norm.
        for _ in range(4):
            again = run(version)
            assert torch.equal(again[0], results[version][0]), version
            assert torch.equal(again[1], results[version][1]), version

    out1, state1, conv1 = results[1]
    out2, state2, conv2 = results[2]
    for a, b in zip(conv1, conv2):
        assert torch.equal(a, b)
    state_delta = (state2 - state1).abs()
    assert state_delta.max().item() <= 1e-5
    out_delta = (out2.float() - out1.float()).abs()
    # One BF16 ulp at the output's magnitude, from fp32 reordering upstream.
    assert out_delta.max().item() <= 2e-2
    assert (out_delta > 0).float().mean().item() <= 0.02
    padding = slots < 0
    assert torch.equal(out2[padding], torch.zeros_like(out2[padding]))
    untouched = torch.ones(slots_total, dtype=torch.bool, device=device)
    untouched[slots[slots >= 0].long()] = False
    assert torch.equal(state2[untouched], state0[untouched])


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (10, 0),
    reason="requires CUDA compute capability 10.0 or newer",
)
@pytest.mark.parametrize("lower_bound", [None, -5.0])
@pytest.mark.parametrize("batch", [1, 8, 16, 32, 64, 128, 256, 360, 512])
def test_flashinfer_decode_graph_against_aot(batch, lower_bound):
    api = pytest.importorskip("flashinfer.kda_decode")
    if not getattr(api, "_FUSED_KDA_DECODE_AVAILABLE", False):
        pytest.skip("FlashInfer fused KDA decode unavailable")
    from batchgen_kernels.attention.kda_fused_decode import kda_fused_decode

    torch.manual_seed(49)
    heads, dim = 12, 128
    channels = heads * dim

    def rand(*shape, dtype=torch.float32):
        return torch.randn(shape, device="cuda", dtype=dtype)

    bf16 = torch.bfloat16
    # QKV, output gate, and beta share the pitched projection output.
    slab = rand(batch, 4 * channels + dim + 16, dtype=bf16)
    x = slab[:, :3 * channels]
    z = slab[:, 3 * channels:4 * channels].view(batch, heads, dim)
    beta = slab[:, 4 * channels + dim:4 * channels + dim + heads]
    f = rand(batch, heads, dim, dtype=bf16)
    weights = [rand(channels, 4) for _ in range(3)]
    packed = torch.stack([w.T for w in weights])
    a_log, dt_bias, norm = rand(heads), rand(channels), rand(dim)
    # The final slot is a bystander on every replay.
    conv = rand(batch + 2, 3, 3 * channels, dtype=bf16).transpose(1, 2)
    assert conv.stride() == (9 * channels, 1, 3 * channels)
    conv[0].zero_()
    ref_conv = [part.contiguous() for part in conv[1:].chunk(3, dim=1)]
    ref_state = rand(batch + 1, heads, dim, dim)
    state = ref_state.new_zeros((batch + 2, heads, dim, dim))
    # Seed each implementation in its native physical order. A nonsymmetric
    # history detects a swapped key/value axis on the very first update.
    state[1:].copy_(ref_state.transpose(-1, -2))
    untouched = ref_state[-1].clone()
    indices = torch.zeros(batch, dtype=torch.int32, device="cuda")
    out = torch.empty_like(f).unsqueeze(0)

    def flashinfer_step():
        return api.fused_kda_decode(
            x=x, weight=packed, conv_state=conv, raw_gate=f.unsqueeze(0),
            raw_beta=beta.unsqueeze(0), A_log=a_log, dt_bias=dt_bias,
            state_indices=indices, state=state, output_gate=z.unsqueeze(0),
            norm_weight=norm, lower_bound=lower_bound, norm_eps=1e-5,
            output=out, backend="auto", state_indices_mode="unique_or_null",
        )

    # All-null warmup compiles without advancing either live pool.
    flashinfer_step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flashinfer_step()

    for step in range(2):
        slots = torch.randperm(batch, device="cuda", dtype=torch.int32)
        if batch > 1 or step == 1:
            slots[step % batch::4] = -1
        torch.add(slots, 1, out=indices)
        graph.replay()
        ref = kda_fused_decode(
            x, f.flatten(1), beta, *ref_conv, *weights, None, None, None,
            a_log, dt_bias, z.flatten(1), norm, ref_state, slots,
            scale=dim ** -0.5, onorm_eps=1e-5, lower_bound=lower_bound,
            version=2,
        )
        actual = out.view_as(ref).float()
        reference = ref.float()
        assert ((actual - reference).norm()
                <= 1e-2 * reference.norm().clamp_min(1e-30))
        delta = state[1:].transpose(-1, -2) - ref_state
        assert delta.norm() <= 2e-3 * ref_state.norm()
        assert not torch.count_nonzero(actual[slots < 0])
        assert not torch.count_nonzero(state[0])
        assert not torch.count_nonzero(conv[0])
        assert torch.equal(state[-1].transpose(-1, -2), untouched)
        for part, expected in zip(conv[1:].chunk(3, dim=1), ref_conv):
            assert torch.equal(part, expected)

@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (10, 0),
    reason="requires CUDA compute capability 10.0 or newer",
)
@torch.inference_mode()
def test_prefill_to_decode_matches_across_pool_layouts(monkeypatch):
    api = pytest.importorskip("flashinfer.kda_decode")
    if not getattr(api, "_FUSED_KDA_DECODE_AVAILABLE", False):
        pytest.skip("FlashInfer fused KDA decode unavailable")
    from fla.ops.kda import chunk_kda

    from batchgen.models.moonshotai.kimi_linear import (
        serving_modules as serving,
    )
    from tests.test_flashinfer_kda_layout import make_module, make_state

    torch.manual_seed(49)
    heads, dim = 12, 128
    module = make_module(heads, "cuda")
    serving.prepare_flashinfer_kda_conv_weight(module)
    cu = torch.tensor([0, 8, 19], device="cuda", dtype=torch.int32)
    slots = torch.tensor([2, 0], device="cuda", dtype=torch.int32)

    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    q, k, v, g = [rand(1, 19, heads, dim) for _ in range(4)]
    b = rand(1, 19, heads)
    hidden = rand(2, 1, module.q_proj.in_features)
    results = []
    for layout, backend in (("kv", "fused"), ("vk", "flashinfer-auto")):
        state = make_state(layout, heads, torch.device("cuda", torch.cuda.current_device()))
        prefill = serving._kda_chunk_segments(
            chunk_kda, q, k, v, g, b, cu, slots, state.recurrent_pool,
            serving._kda_kernel_kwargs(module), None, recurrent_layout=layout,
        )
        state.cur_decode_slots, state.cur_decode_slots_plus1 = slots, slots + 1
        monkeypatch.setattr(serving, "_KDA_FUSED_DECODE_STATUS", dict(outcome=None, reason=None))
        out = serving.kda_decode_serving(module, hidden, state, reduce_output=False)
        assert serving._KDA_FUSED_DECODE_STATUS["outcome"] == backend
        recurrent = state.recurrent_pool
        if layout == "vk":
            recurrent = recurrent.transpose(-1, -2)
        results.append((prefill, out.float(), recurrent, state.conv_qkv_pool))

    (p, y, h, conv), (p_vk, y_vk, h_vk, conv_vk) = results
    assert torch.equal(p_vk, p)
    assert torch.equal(conv_vk, conv)
    assert (y_vk - y).norm() <= 0.01 * y.norm()
    assert (h_vk - h).norm() <= 0.01 * h.norm()
