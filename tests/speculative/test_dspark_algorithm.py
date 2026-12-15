"""DSpark checkpoint, dense formula oracle and transaction tests."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from batchgen.contracts.spec_algorithm import (
    CaptureSpec,
    SpecCapability,
    SpecVerifyResult,
)
from batchgen.speculative.algorithms.draft_kv import MLADraftKVCacheStore
from batchgen.speculative.algorithms.dspark import (
    DSparkConfig,
    DSparkDraft,
    DSparkRing,
    attend,
    rotary,
)
from batchgen.speculative.composition import create_spec_algorithm
from batchgen_kernels.ue8m0 import BlockLinear


def test_capability():
    alg = create_spec_algorithm("dspark")
    layers = (37, 38, 39)
    assert alg.capability == SpecCapability(
        max_draft_k=5,
        requires_hidden_states=True,
        hidden_state_layers=layers,
        uses_target_embedded_weights=True,
        requires_target_embed_ref=True,
        requires_target_lm_head_ref=True,
        has_draft_kv=True,
        draft_kv_layers=3,
        capture_spec=CaptureSpec(
            layers, "pre_layer_hc_mean", 5120, "deepseek-v41-dspark"
        ),
        prefill_history_mode="hidden_history",
    )
    with torch.device("meta"):
        model = DSparkDraft(DSparkConfig())
    assert model.mtp[0].main_proj.weight.shape == (5120, 15360)
    assert model.mtp[-1].confidence_head.proj.weight.shape == (1, 5376)


def small():
    return DSparkConfig(
        hidden_size=32,
        vocab_size=40,
        noise_token_id=39,
        num_attention_heads=2,
        head_dim=32,
        qk_rope_head_dim=8,
        q_lora_rank=32,
        o_groups=2,
        o_lora_rank=16,
        n_routed_experts=4,
        moe_intermediate_size=32,
    )


def setup_draft(quant=False, dtype=torch.float32):
    torch.manual_seed(123)
    cfg = small()
    model = DSparkDraft(cfg)
    for name, p in model.named_parameters():
        if "hc_" in name:
            p.data.normal_(0, 0.2)
        if "attn_sink" in name:
            p.data.normal_()
        if ".ffn." in name and name.endswith(("w1.weight", "w3.weight")):
            p.data.mul_(18)
        if ".w2.weight" in name:
            p.data.mul_(0.01)
    state = model.state_dict()
    if quant:
        for name, module in model.named_modules():
            if not isinstance(module, nn.Linear) or name.endswith(
                ("gate", "head", "proj", "wo_a")
            ):
                continue
            w = state[name + ".weight"]
            r, d = w.shape
            if ".experts." in name:
                state[name + ".weight"] = torch.randint(
                    0, 256, (r, d // 2), dtype=torch.uint8
                ).view(torch.float4_e2m1fn_x2)
                state[name + ".scale"] = torch.full(
                    (r, d // 32), 122, dtype=torch.uint8
                )
            else:
                state[name + ".weight"] = w.to(torch.float8_e4m3fn)
                state[name + ".scale"] = torch.full(
                    ((r + 31) // 32, d // 32), 127, dtype=torch.uint8
                )
    engine = SimpleNamespace(
        model_name="V41",
        device="cpu",
        dtype=dtype,
        has_linear_attention_state=False,
        target_embed_tokens=nn.Embedding(40, 32, dtype=dtype),
        target_lm_head=nn.Linear(32, 40, False, dtype=dtype),
        mtp_state_dict=state,
    )
    alg = create_spec_algorithm("dspark", cfg=cfg)
    alg.load(engine)
    return alg


def norm(x, layer):
    return x * torch.rsqrt(x.square().mean(-1, True) + 1e-20) * layer.weight


def rotate(x, start, inverse=False):
    pos = torch.arange(start, start + x.size(1))
    # For eight rotary channels the 1214 correction interval is [2, 5].
    freq = 1.0 / 10000.0 ** (torch.arange(4) / 4)
    freq[-1] *= (2 + 1 / 16) / 3
    phase = torch.outer(pos.float(), freq)
    if inverse:
        phase = -phase
    if x.ndim == 4:
        phase = phase[:, None]
    a, b = x[..., -8::2], x[..., -7::2]
    pair = torch.stack(
        [a * phase.cos() - b * phase.sin(), a * phase.sin() + b * phase.cos()],
        -1,
    )
    return torch.cat([x[..., :-8], pair.flatten(-2)], -1)


def fp8(x):
    g = x.reshape(-1, 32)
    scale = 2 ** (g.abs().amax(1, True).clamp_min(0.0001) / 448).log2().ceil()
    return ((g / scale).to(torch.float8_e4m3fn).float() * scale).reshape_as(x)


def oracle(alg, taps, token):
    model = alg.head
    first, last = model.mtp[0], model.mtp[2]
    main = norm(
        first.main_proj(torch.cat([taps[i] for i in (37, 38, 39)], -1)),
        first.main_norm,
    )
    t = main.size(1)
    x = (
        alg.target_embed_tokens(torch.tensor([[token, 39, 39, 39, 39]]))
        .unsqueeze(2)
        .repeat(1, 1, 4, 1)
    )
    pre = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(1, 5, -1)

    def expert(e, h, scale):
        return e.w2(
            F.silu(e.w1(h).clamp_max(10)) * e.w3(h).clamp(-10, 10) * scale
        )

    for layer in model.mtp:
        for kind in ["attn", "ffn"]:

            def param(suffix):
                return getattr(layer, "hc_" + kind + "_" + suffix)

            flat = x.flatten(2)
            raw = F.linear(flat, param("fn")) * torch.rsqrt(
                flat.square().mean(-1, True) + 1e-20
            )
            scale = param("scale")
            mix = raw * torch.cat(
                [scale[0].expand(4), scale[1].expand(4), scale[2].expand(16)]
            ) + param("base")
            z = torch.einsum("bsn,bsnd->bsd", pre, x)
            pre = mix[..., :4].sigmoid() + 1e-6
            post = 2 * mix[..., 4:8].sigmoid()
            comb = mix[..., 8:].view(1, 5, 4, 4).softmax(-1) + 1e-6
            for axis in [-2] + [-1, -2] * 19:
                comb = comb / (comb.sum(axis, True) + 1e-6)
            if kind == "attn":
                a = layer.attn
                h = norm(z, layer.attn_norm)
                q = rotate(
                    a.wq_b(norm(a.wq_a(h), a.q_norm)).reshape(1, 5, 2, 32), t
                )
                history = fp8(rotate(norm(a.wkv(main), a.kv_norm), 0))
                kv = torch.cat(
                    [history, fp8(rotate(norm(a.wkv(h), a.kv_norm), t))], 1
                )
                score = torch.einsum("bshd,bkd->bshk", q, kv) / 32**0.5
                sink = a.attn_sink.view(1, 1, 2, 1).expand(1, 5, 2, 1)
                p = torch.cat([score, sink], -1).softmax(-1)[..., :-1]
                ctx = fp8(
                    rotate(torch.einsum("bshk,bkd->bshd", p, kv), t, True)
                )
                out = a.wo_b(
                    torch.cat(
                        [
                            F.linear(ctx[:, :, i], chunk)
                            for i, chunk in enumerate(a.wo_a.weight.chunk(2))
                        ],
                        -1,
                    )
                )
            else:
                f = layer.ffn
                h = norm(z, layer.ffn_norm)
                score = F.softplus(h @ f.gate.weight.T).sqrt()
                top = (score + f.gate.bias).topk(3).indices
                w = torch.zeros_like(score).scatter(
                    -1, top, score.gather(-1, top)
                )
                w = w / w.sum(-1, True) * 1.5
                out = sum(
                    expert(e, h, w[..., i : i + 1])
                    for i, e in enumerate(f.experts)
                ) + expert(f.shared_experts, h, 1)
            x = post[..., None] * out.unsqueeze(2) + comb.transpose(-1, -2) @ x
    hidden = (pre[..., None] * x).sum(2)
    scores = alg.target_lm_head(norm(hidden, last.norm))
    tokens, features = [token], []
    for i in range(5):
        vec = last.markov_head.embed.weight[tokens[-1]]
        features.append(vec)
        scores[0, i] += last.markov_head.head.weight @ vec
        tokens.append(scores[0, i].argmax().item())
    conf = (
        torch.cat([hidden, torch.stack(features)[None]], -1)
        @ last.confidence_head.proj.weight.T
    )
    return torch.tensor([tokens]), scores, conf[..., 0]


@torch.no_grad()
def test_three_stage_forward():
    alg = setup_draft()
    taps = {i: torch.randn(1, 7, 32) for i in (37, 38, 39)}
    main = alg.head.condition(taps, torch.arange(7)[None])
    ring = F.pad(main, (0, 0, 0, 121))
    outputs = alg.head(
        torch.tensor([13]),
        torch.tensor([7]),
        ring,
        alg.target_embed_tokens,
        alg.target_lm_head,
        alg._sample,
    )
    for got, want in zip(outputs[:3], oracle(alg, taps, 13)):
        torch.testing.assert_close(got, want, atol=1e-5, rtol=0)


@torch.no_grad()
def test_draft_yarn_at_nonzero_positions():
    from batchgen.models.deepseek.deepseekv41_flash import (
        BackboneConfig,
        csa2,
    )

    cfg = DSparkConfig()
    # CSA2 selects its YaRN branch and its base with a single flag. DSpark
    # uses the same ramp with the window base, not the compressor base.
    ref = replace(BackboneConfig(), compress_rope_theta=cfg.rope_theta)
    assert cfg.rope_theta == ref.rope_theta == 10000
    assert cfg.factor == ref.rope_factor == 16
    assert cfg.beta_fast == ref.beta_fast == 32
    assert cfg.beta_slow == ref.beta_slow == 1
    assert cfg.original_max_position_embeddings == ref.original_seq_len == 65536
    positions = torch.tensor([1, 7, 128, 65536, 1048575])
    x = torch.randn(1, len(positions), 2, 128)
    for inverse in (False, True):
        actual = rotary(x, positions[None], 64, inverse)
        expected = csa2.rotary(
            x, positions, ref, compressed=True, inverse=inverse
        )
        plain = csa2.rotary(x, positions, ref, compressed=False, inverse=inverse)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert not torch.allclose(actual, plain)

    alg = setup_draft()
    start = torch.tensor([65537])
    ring = torch.randn(1, 3, 128, 32)
    args = (
        torch.tensor([13]), start, ring, alg.target_embed_tokens,
        alg.target_lm_head, alg._sample,
    )
    yarn = alg.head(*args)[1]
    for layer in alg.head.mtp:
        assert layer.attn.softmax_scale == alg.cfg.head_dim**-0.5
    plain = DSparkDraft(replace(alg.cfg, factor=1))
    plain.load_state_dict(alg.head.state_dict())
    assert not torch.allclose(yarn, plain(*args)[1])


def test_draft_scale_matches_csa2_with_sink_and_across_tiles():
    from batchgen.models.deepseek.deepseekv41_flash.csa2 import sparse_attention

    c = DSparkConfig()
    assert (c.mscale, c.mscale_all_dim) == (0.0, 0.0)
    torch.manual_seed(8123)
    q = torch.randn(2, 5, 2, 512).bfloat16()
    values = torch.randn(2, 133, 512).bfloat16()
    starts = torch.tensor([1, 131])
    sink = torch.tensor([-1.0, 0.125])
    actual = attend(q, values, sink, starts, c.softmax_scale)
    idx = torch.arange(133).expand(2, 5, -1).clone()
    idx[0, :, 1:6] = torch.arange(128, 133)
    idx[0, :, 6:] = -1
    expected = sparse_attention(q, values, sink, idx)
    torch.testing.assert_close(actual.bfloat16(), expected, atol=0, rtol=0)
    scaled = replace(c, mscale=1.0, mscale_all_dim=1.0)
    assert scaled.make_rotary(64).attention_factor == 1.0
    assert scaled.softmax_scale == pytest.approx(
        (1 + 0.1 * torch.log(torch.tensor(16.0)).item()) ** 2 / 512**0.5
    )
    for override in (
        {"factor": 0}, {"rope_theta": 1}, {"beta_slow": 33},
        {"original_max_position_embeddings": 0}, {"mscale": -1},
        {"mscale_all_dim": float("nan")},
    ):
        with pytest.raises(ValueError):
            replace(c, **override)


def test_draft_device_ring_keeps_absolute_order_after_suffix_and_partial_commit():
    alg = setup_draft()
    alg.cache = MLADraftKVCacheStore(alg.cfg.sliding_window, rollback_tokens=1)
    ids = (11, 42)
    alg.cache.allocate(ids, 3, *alg.cache_geometry, torch.float32, torch.device("cpu"))
    starts = torch.tensor([0, 931])
    values = torch.randn(2, 3, 128, 32)
    counts = torch.tensor([7, 128])
    expected = DSparkRing(alg.cfg, torch.float32)
    expected.allocate(ids)
    for data, accepted in (
        (values, counts),
        (torch.randn(2, 3, 6, 32), torch.tensor([2, 0])),
        (torch.randn(2, 3, 6, 32), torch.tensor([6, 4])),
    ):
        alg._append(ids, starts, data, accepted)
        expected.stage(ids, starts, data)
        expected.commit_accepted(accepted)
        starts = starts + accepted
        assert torch.equal(
            alg._rings(ids, starts), torch.stack([expected.rows[i] for i in ids])
        )


def test_draft_keeps_fp32_router_and_norm_parameters():
    alg = setup_draft(True, torch.bfloat16)
    for layer in alg.head.mtp:
        assert layer.ffn.gate.weight.dtype == torch.float32
        assert layer.ffn.gate.bias.dtype == torch.float32
        assert layer.attn.q_norm.weight.dtype == torch.float32
        assert layer.ffn_norm.weight.dtype == torch.float32
        assert layer.attn.attn_sink.dtype == torch.float32


@torch.no_grad()
def test_host_prefill_uses_the_absolute_suffix_and_an_empty_ep_peer_participates():
    alg = setup_draft()
    alg.cache = MLADraftKVCacheStore(128, rollback_tokens=1)
    lengths = torch.tensor([7, 133], dtype=torch.int32)
    layers = alg.cfg.target_layer_ids
    history = {i: torch.randn(2, 133, 32) for i in layers}
    anchors = {i: t[torch.arange(2), lengths - 1][:, None] for i, t in history.items()}
    state = SimpleNamespace(batch_key=(9, 4), row_epochs=(0, 0), cache_seqlens=lengths)
    view = SimpleNamespace(
        state=state, anchor_only_taps=True, history_width=133,
        host_hidden_taps=history, host_lengths=(7, 133),
    )
    alg.on_prefill(view, anchors, torch.tensor([4, 5]))
    positions = torch.arange(128)[None] + torch.tensor([[0], [5]])
    indices = torch.minimum(positions, lengths[:, None] - 1)
    suffix = {i: t[torch.arange(2)[:, None], indices] for i, t in history.items()}
    conditioned = alg.head.condition(suffix, positions)
    rings = alg._rings(state.batch_key, lengths)
    assert torch.equal(rings[0, :, :7], conditioned[0, :, :7])
    assert not rings[0, :, 7:].any()
    assert torch.equal(rings[1], conditioned[1].roll(5, 1))
    alg.head.parallel_width = lambda: 2
    seen = []
    for layer in alg.head.mtp:
        layer.ffn.register_forward_hook(lambda module, args, out: seen.append(len(out)))
    empty = torch.empty(0, dtype=torch.long)
    peer = SimpleNamespace(
        state=SimpleNamespace(batch_key=(), row_epochs=(), cache_seqlens=empty), draft_k=5
    )
    proposal = alg.propose(peer, {}, empty)
    assert proposal.tokens.shape == (0, 5)
    assert seen == [2, 2, 2]


def test_ring_transaction():
    cache = DSparkRing(small(), torch.float32)
    cache.allocate((7, 9))
    base = torch.randn(2, 3, 255, 32)
    cache.stage((7, 9), torch.zeros(2, dtype=torch.long), base)
    cache.commit_accepted(255)
    old = torch.stack(list(cache.rows.values()))
    assert torch.equal(old, base[:, :, 127:].roll(127, 2))
    stage = torch.randn(2, 3, 6, 32)
    cache.stage((7, 9), torch.tensor([255, 255]), stage)
    cache.rollback()
    assert torch.equal(old, torch.stack(list(cache.rows.values())))
    cache.stage((7, 9), torch.tensor([255, 255]), stage)
    cache.commit_accepted([2, 0])
    old[0, :, [127, 0]] = stage[0, :, :2]
    assert torch.equal(old, torch.stack(list(cache.rows.values())))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_quantized_lifecycle(dtype):
    alg = setup_draft(True, dtype)
    state = SimpleNamespace(
        batch_key=(42,),
        row_epochs=(0,),
        cache_seqlens=torch.tensor([130], dtype=torch.int32),
        last_tokens=torch.tensor([8]),
        row_finished_mask=torch.tensor([False]),
        eos_token_ids=torch.tensor([39]),
    )
    view = SimpleNamespace(
        state=state,
        draft_k=5,
        write_widths=torch.tensor([6]),
        plan=SimpleNamespace(step_advance_cap=6),
    )
    history = {i: torch.randn(1, 130, 32, dtype=dtype) for i in (37, 38, 39)}
    alg.on_prefill(view, history, state.last_tokens)
    old = alg.cache.rows[42].clone()
    proposal = alg.propose(view, history, state.last_tokens)
    assert torch.equal(old, alg.cache.rows[42])
    logits = torch.zeros(1, 6, 40)
    logits[0, 0, (int(proposal.tokens[0, 0]) + 1) % 40] = 1
    verify = SpecVerifyResult(
        logits, {i: torch.randn(1, 6, 32, dtype=dtype) for i in history}
    )
    acc = alg.accept(proposal, verify, view)
    assert acc.counts.item() == 1
    expected = alg.head.condition(
        verify.hidden_taps, torch.arange(130, 136)[None]
    )
    for value in verify.hidden_taps.values():
        value[:, 1:] = torch.nan
    alg.on_commit(view, acc, verify)
    old[:, 2] = expected[0, :, 0]
    assert torch.equal(old, alg.cache.rows[42])
    alg.on_sequences_evicted([42])
    alg.on_sequences_resumed(view, history)
    assert alg.stats()["active_sequences"] == 1
    alg.on_sequences_finished([42])
    assert not alg.cache.rows


def test_fp4_nibbles():
    raw = torch.arange(16, dtype=torch.uint8) * 16 + torch.arange(
        15, -1, -1, dtype=torch.uint8
    )
    levels = [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]
    dense = (
        torch.tensor([[levels[15 - i], levels[i]] for i in range(16)]).flatten()
        * 2
    )
    got = BlockLinear(raw[None], torch.tensor([[128]], dtype=torch.uint8))(
        torch.eye(32)
    )
    assert torch.equal(got[:, 0], dense)
    with pytest.raises(ValueError):
        BlockLinear(raw[None])
