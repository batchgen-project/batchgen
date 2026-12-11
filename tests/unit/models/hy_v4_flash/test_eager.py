"""CPU release-inventory and numerical tests for the HY4 Flash reference path."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import pytest
import torch

from batchgen.models.hy.hy_v4_flash.compressed_indexer import (
    CompressedIndexer, fwht, select_tokens, transform,
)
from batchgen.models.hy.hy_v4_flash.config import HyV4FlashConfig
from batchgen.models.hy.hy_v4_flash.engram import EPS, hash_parameters, hash_tokens
from batchgen.models.hy.hy_v4_flash.model import HyV4FlashForCausalLM
from batchgen.models.hy.hy_v4_flash.weight_map import (
    DSA, GROUP_DFLY, GROUP_VIT, audit, classify, expected_tensor_names, refuse_deferred_key,
)
from batchgen.models.hy.hy_v4_flash.weights import (
    dequantize_block_fp8, load_eager_checkpoint, load_eager_state,
)


@pytest.fixture
def release():
    return HyV4FlashConfig.from_hf(json.loads(
        Path(__file__).with_name("hf_config_tencent_hy4_flash.json").read_text()))


@pytest.fixture
def tiny(release):
    engram = dict(release.engram, layer_ids=[2, 4], n_embed_per_ngram=16, pad_id=0,
                  lookup_table_size=27, layer_head_vocab_sizes={str(i): [[3]*8, [5]*8] for i in (2, 4)})
    return replace(release, hidden_size=16, num_hidden_layers=4, vocab_size=30, pad_token_id=0,
                   intermediate_size=24, moe_intermediate_size=12, routed_expert_hidden_size=8,
                   n_routed_experts=4, num_local_experts=4, num_experts_per_tok=2,
                   layer_types=[DSA, "sliding_attention"]*2, indexer_types=["full"]*4,
                   num_attention_heads=2, swa_num_attention_heads=3, index_n_heads=2,
                   index_head_dim=128, index_topk=8, sliding_window=5, window_size=[4, 0],
                   q_lora_rank=8, kv_lora_rank=8, qk_head_dim=68, swa_qk_head_dim=68,
                   compressed_kv_dim=72, qk_nope_head_dim=4, swa_qk_nope_head_dim=4,
                   v_head_dim=6, swa_v_head_dim=6, engram=engram,
                   compressed_indexer=dict(release.compressed_indexer, group_topk=2,
                                           candidate_topk=8, num_attention_heads=2))


@pytest.mark.parametrize("quant,count,digest", [
    ("bf16", 1964, "e75afd3b6684f67143f42355d777b1cd4d1f73a4ff50ad8aee88168df45e39d7"),
    ("fp8", 2199, "0d8b8edb6d86c44fa5c282bf57be6804963d4dee2e111cf7f2f3e2a268453d62"),
])
def test_release_inventory(release, quant, count, digest):
    # Independent SHA256 of the sorted newline-delimited expansion of spec §6.
    names = expected_tensor_names(release, quantization=quant)
    assert len(names) == count
    assert hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest() == digest
    assert audit(names, release, quantization=quant) == []


@pytest.mark.parametrize("key,group", [("vit.perceive.proj.2.weight", GROUP_VIT),
                                       ("model.dfly_layers.1.mlp.gate_proj.weight", GROUP_DFLY)])
def test_deferred(key, group):
    assert classify(key) == (group, True)
    for requested in (key, group):
        with pytest.raises(NotImplementedError):
            refuse_deferred_key(requested)


def test_inventory_rejects_corruption(release):
    names = list(expected_tensor_names(release))
    with pytest.raises(ValueError, match="MISSING.*UNEXPECTED.*DUPLICATE"):
        audit(names[1:] + [names[1], "vit.typo"], release)
    with pytest.raises(ValueError, match="Unknown"):
        classify("vit.typo")


def test_release_hash_vector(release):
    lookup = torch.zeros(120818, dtype=torch.int32)
    lookup[0], lookup[120002] = 92619, 91804
    table, m = hash_parameters(lookup, 120002, 120832, 0, 2)
    primes = torch.tensor(release.engram["layer_head_vocab_sizes"]["2"])
    assert table[120818:].tolist() == [91804]*14
    ids = torch.tensor([120818, 120831, -1, 120832, 120120, 120002, 1])
    def run(chunk, history):
        return hash_tokens(chunk, history, table, m, primes, 120002, (120120,))
    all_ids = run(ids, ids[:0])
    assert all_ids[0, [0, 8]].tolist() == [108546, 89020376]
    assert (all_ids[2:6] == -1).all()
    assert torch.equal(all_ids[2:], run(ids[2:], ids[:2]))
    assert m.tolist() == [81853575799317, 39690085502883, 24229915018165]
    # The visual ID is skipped only on its own row, and contributes to the trigram.
    assert torch.equal(all_ids[-1:], run(ids[-1:], ids[-3:-1]))
    assert all_ids[-1, 8] != run(ids[-1:], ids[:0])[0, 8]
    unknown = run(ids[-1:], torch.tensor([0, -1]))
    known_pad = run(ids[-1:], torch.tensor([0, 120002]))
    assert torch.equal(unknown, known_pad)
    invalid = run(torch.tensor([0, -1, 1]), ids[:0])
    assert torch.equal(invalid[-1:], run(ids[-1:], ids[:0]))


def _checkpoint(model, quant):
    gen = torch.Generator().manual_seed(42)
    params = model.state_dict()
    tensors = {}
    names = expected_tensor_names(model.config, quantization=quant)
    for n in sorted(names):
        if classify(n)[1] or n.endswith("_scale_inv"):
            continue
        target = n.replace(".hc_pre.", ".")
        if target.endswith(("hc_fn", "hc_head_fn")):
            target += ".weight"
        p = params[target]
        if n.endswith("lookup_table"):
            value = torch.arange(p.numel(), dtype=torch.int32)
        else:
            value = torch.randn(p.shape, generator=gen) * 0.1
            if "norm" in n or n.endswith("gamma"):
                value += 1
            value = value.to(p.dtype)
        if n + "_scale_inv" in names:
            shape = (*p.shape[:-2], (p.size(-2)+127)//128, (p.size(-1)+127)//128)
            tensors[n + "_scale_inv"] = torch.full(shape, 0.25, dtype=torch.bfloat16)
            value = (value * 4).to(torch.float8_e4m3fn)
        tensors[n] = value
    return tensors


def test_prefill_decode_and_cache(tiny):
    model = HyV4FlashForCausalLM(tiny)
    load_eager_state(model, _checkpoint(model, "bf16"))
    ids = torch.tensor([1, 27, 28, 3, 24, 12, 2, 6, 1, 0, 9, 5, 3])
    with torch.inference_mode():
        logits = model(ids)
        outputs, cache = [], None
        for chunk in ids.split([3, 6, 2, 1, 1]):
            result, cache = model(chunk, cache=cache, use_cache=True)
            outputs.append(result)
        assert logits.dtype == torch.float32
        torch.testing.assert_close(torch.cat(outputs), logits, atol=0.007, rtol=0.01)
        assert cache.layers[0].index.tail.shape == (1, 128)
        assert cache.layers[1].kv.shape == (5, 72)
        assert cache.history.tolist() == [5, 3]


def test_fp8_checkpoint_parity(tiny):
    quant, reference = HyV4FlashForCausalLM(tiny), HyV4FlashForCausalLM(tiny)
    tensors = _checkpoint(quant, "fp8")
    bf16 = {}
    for n, t in tensors.items():
        if not n.endswith("_scale_inv"):
            bf16[n] = (t.float() * 0.25).bfloat16() if n + "_scale_inv" in tensors else t
    load_eager_state(reference, bf16)
    load_eager_state(quant, tensors, quantization="fp8")
    ids = torch.tensor([2, 9, 6, 1, 22, 27, 8, 2, 3])
    torch.testing.assert_close(quant(ids), reference(ids), rtol=0, atol=0)


def test_scale_grid_partial_blocks_and_expert_axis():
    x = torch.ones(2, 129, 130).to(torch.float8_e4m3fn)
    scales = torch.arange(1, 9).reshape(2, 2, 2).bfloat16()
    y = dequantize_block_fp8(x, scales)
    assert torch.equal(y[:, ::128, ::128], scales)
    with pytest.raises(ValueError, match="scale grid"):
        dequantize_block_fp8(x, scales[:, :1])


def test_loader_rejects_before_write(tiny):
    model = HyV4FlashForCausalLM(tiny)
    tensors = _checkpoint(model, "fp8")
    before = model.lm_head.weight.clone()
    name = "model.layers.1.self_attn.q_b_proj.weight_scale_inv"
    tensors[name] = torch.ones(2)
    with pytest.raises(ValueError, match="scale grid"):
        load_eager_state(model, tensors, quantization="fp8")
    assert torch.equal(before, model.lm_head.weight)
    del tensors[name]
    with pytest.raises(ValueError, match="MISSING"):
        load_eager_state(model, tensors, quantization="fp8")


def test_indexer_transform_and_pool(tiny):
    torch.manual_seed(83)
    m = CompressedIndexer(tiny)
    # Dense Sylvester matrix is an independent oracle for the butterfly layout.
    hadamard = torch.ones(1, 1)
    for _ in range(7):
        hadamard = torch.cat((torch.cat((hadamard, hadamard), 1),
                              torch.cat((hadamard, -hadamard), 1)))
    hadamard /= 128**0.5
    raw = torch.randn(2, 1, 128).bfloat16()
    pos = torch.tensor([3, 17])
    angle = pos[:, None] * (1e7 ** (-torch.arange(0, 64, 2) / 64))
    real, imag = raw[:, 0, 64::2], raw[:, 0, 65::2]
    rotated = torch.cat((raw[:, 0, :64], (angle.cos()*real - angle.sin()*imag).bfloat16(),
                         (angle.sin()*real + angle.cos()*imag).bfloat16()), -1)
    y = rotated.float() @ hadamard
    torch.testing.assert_close(fwht(rotated), y)
    scale = (y.abs().amax(1, keepdim=True) / 448).log2().ceil().exp2()
    expected = (y / scale).to(torch.float8_e4m3fn).float() * scale
    packed, scales = transform(raw, pos, m.rope)
    torch.testing.assert_close((packed.float() * scales)[:, 0], expected)
    groups = torch.randn(2, 4, 128).bfloat16()
    v = groups.float() @ m.key_value_projection.weight.T
    gate = groups.float() @ m.key_gate_projection.weight.T + m.intra_group_ape
    pooled = (gate.softmax(1) * v).sum(1)
    expected = pooled * (pooled.square().mean(-1, keepdim=True) + 1e-5).rsqrt() * m.key_norm.weight
    assert torch.equal(m.pool(groups), expected.bfloat16())


def test_top511_causal_partial():
    scores = torch.arange(514).expand(2, -1)
    rows = select_tokens(scores, 2048, 512)
    assert rows.shape == (2, 2048) and rows.dtype == torch.int32
    for i, row in enumerate(rows):
        assert row[:2045+i].tolist() == list(range(4, 2049+i))
        assert (row[2045+i:] == -1).all()


def test_indexer_chunk_equivalence(tiny):
    torch.manual_seed(69)
    m = CompressedIndexer(tiny)
    x, qc = torch.randn(17, 16).bfloat16(), torch.randn(17, 8).bfloat16()
    rows, state = m(x, qc)
    partial, selected, start = None, [], 0
    for stop in (2, 5, 14, 15, 16, 17):
        indices, partial = m(x[start:stop], qc[start:stop], partial)
        selected.append(indices)
        start = stop
    assert torch.equal(rows, torch.cat(selected))
    assert state.keys.dtype == torch.float8_e4m3fn
    assert torch.equal(state.keys.float(), partial.keys.float())
    assert torch.equal(state.scales, partial.scales)
    assert torch.equal(state.tail, partial.tail)


def test_engram_residual_and_invalid_row(tiny):
    model = HyV4FlashForCausalLM(tiny)
    load_eager_state(model, _checkpoint(model, "bf16"))
    e = model.model.layers[1].engram_layer
    ids = torch.tensor([3, 0])
    r = torch.linspace(-1, 2, 128).reshape(2, 4, 16).bfloat16()
    buckets = hash_tokens(ids, ids[:0], e.mapped_vocab, e.multipliers, e.primes, 0)
    rows = e.multi_head_embedding.embedding.weight[buckets[0].long()]

    def norm(x, gamma):
        return x.float() * (x.float().square().mean(-1, keepdim=True) + EPS).rsqrt() * gamma

    gammas = torch.stack([head.weight for head in e.lookup_per_head_norms])
    features = norm(rows, gammas).bfloat16().flatten()
    value = e.value_proj(features)
    signal = norm(value, e.unified_pre_gamma)
    expected = r.clone()
    for c in range(4):
        key = norm(e.key_projs[c](features), e.norm_key[c].weight).bfloat16()
        query = norm(r[0, c], e.norm_query[c].weight).bfloat16()
        dot = ((key * query).sum().float() / 4).bfloat16()
        gate = (dot.sign() * dot.float().abs().clamp_min(1e-6).sqrt()).bfloat16().sigmoid()
        expected[0, c] += ((gate.float() + e.unified_per_hc_scales[c].float()) * signal).bfloat16()
    torch.testing.assert_close(e(r, ids, ids[:0]), expected, rtol=0, atol=0)


def test_latent_moe_router_clamp_and_shared(tiny):
    model = HyV4FlashForCausalLM(tiny)
    load_eager_state(model, _checkpoint(model, "bf16"))
    m = model.model.layers[1].mlp
    with torch.no_grad():
        m.experts.gate_up_proj.mul_(300)
        m.gate.e_score_correction_bias.copy_(torch.tensor([2, -2, -2, 2]))
    x = torch.linspace(-3, 5, 16).reshape(1, -1).bfloat16()
    latent = m.routed_expert_down_proj(x)
    scores = (x.float() @ m.gate.weight.float().T).sigmoid()[0, [0, 3]]
    weights = scores / scores.sum() * 3.998
    mixed = torch.zeros_like(latent, dtype=torch.float32)
    for idx, expert in enumerate([0, 3]):
        gate, up = (latent @ m.experts.gate_up_proj[expert].T).float().chunk(2, -1)
        assert up.abs().max() > 10
        act = (torch.nn.functional.silu(gate.clamp(max=10)) * up.clamp(-10, 10)).bfloat16()
        mixed += weights[idx] * (act @ m.experts.down_proj[expert].T).float()
    y = m.routed_expert_up_proj(mixed.bfloat16()) + m.shared_experts(x)
    torch.testing.assert_close(m(x), m.combine_output_norm(y), rtol=0, atol=0)


def test_swa_window_sink_and_gate(tiny):
    from batchgen.models.hy.hy_v4_flash.model import LayerCache

    tiny.sliding_window = 512
    tiny.window_size = [511, 0]
    model = HyV4FlashForCausalLM(tiny)
    load_eager_state(model, _checkpoint(model, "bf16"))
    attn = model.model.layers[1].self_attn
    pos = torch.tensor([512])
    x = torch.ones(1, 16, dtype=torch.bfloat16)
    torch.manual_seed(26)
    kv = torch.randn(512, 72).bfloat16()
    with torch.no_grad():
        attn.learnable_sink_param.fill_(7)
    result, state = attn(x, pos, 512, LayerCache(kv, None))
    cos, sin = attn.rotary_emb(pos)
    q = attn.project_query(x[None], cos, sin)
    # Non-absorbed dense MLA on just the legal 512 rows is an independent oracle.
    latent, rotary = state.kv.split((8, 64), -1)
    expected = attn.attend(x[None], q, latent[None], rotary[None], None)[0]
    torch.testing.assert_close(result.float(), attn.post_proj_norm(expected).float(), atol=0.004, rtol=0.03)
    kv[0].fill_(120)
    again, _ = attn(x, pos, 512, LayerCache(kv, None))
    assert torch.equal(again, result)


def test_signed_coarse_scores(tiny):
    torch.manual_seed(19)
    m = CompressedIndexer(tiny)
    x, qc = torch.randn(37, 16).bfloat16(), torch.randn(37, 8).bfloat16()
    rows, state = m(x, qc)
    pos = torch.arange(len(x))
    packed, scales = transform(m.query_projection(qc).reshape(-1, 2, 128), pos, m.rope)
    q = packed.float() * scales
    coef = m.head_weight_projection(x).float()
    for p in range(8, len(x)):
        hist = state.keys[:p//4].float() * state.scales[:p//4]
        dots = torch.einsum("hd,gd->hg", q[p], hist).relu()
        scores = (coef[p, :, None] * dots / 16).sum(0)
        top_row = rows[p, 0].item()
        assert top_row % 4 == 0
        # Ties at the maximum score (e.g. multiple 0.0 groups) may break differently across CPU architectures.
        assert scores[top_row // 4].item() == pytest.approx(scores.max().item(), abs=1e-6)


def test_real_decoder_metadata(release):
    # Instantiate the full model without allocating released weight payloads.
    with torch.device("meta"):
        model = HyV4FlashForCausalLM(release)
    shapes = model.state_dict()
    # Independent hashes of all text names, shapes and serialized dtypes in §6.
    for quant, digest in (
        ("bf16", "67e1ac68b54a961b4508f5d2ed89d86ae2d502ab9bdf7f92dfcd478dc9d46914"),
        ("fp8", "902e2c62aba183dac9481ee8c425e61f8c84dcf045e5a374a3a3d0bc9166e5cc"),
    ):
        names = expected_tensor_names(release, quantization=quant)
        inventory = {}
        for n in names:
            if classify(n)[1]:
                continue
            base = n.removesuffix("_scale_inv")
            dest = base.replace(".hc_pre.", ".")
            if dest.endswith(("hc_fn", "hc_head_fn")):
                dest += ".weight"
            param = shapes[dest]
            if base != n:
                shape = [*param.shape[:-2], (param.size(-2)+127)//128, (param.size(-1)+127)//128]
                inventory[n] = [shape, "BF16"]
            else:
                kind = {torch.bfloat16: "BF16", torch.float32: "F32", torch.int32: "I32"}[param.dtype]
                inventory[n] = [list(param.shape), "F8_E4M3" if n + "_scale_inv" in names else kind]
        assert hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest() == digest
    assert shapes["model.layers.1.mlp.experts.gate_up_proj"].shape == (512, 3072, 1536)
    assert shapes["model.layers.1.engram_layer.multi_head_embedding.embedding.weight"].shape == (164994380, 96)
    for kind, layer, heads in ((DSA, 0, 32), ("sliding_attention", 2, 64)):
        assert release.layer_types[layer] == kind
        sink = shapes[f"model.layers.{layer}.self_attn.learnable_sink_param"]
        assert sink.shape == (heads,) and sink.dtype == torch.float32


def test_indexed_checkpoint_load(tiny):
    import tempfile
    from safetensors.torch import save_file

    model = HyV4FlashForCausalLM(tiny)
    tensors = _checkpoint(model, "fp8")
    auxiliary = {n: torch.ones(1) for n in expected_tensor_names(tiny, quantization="fp8")
                 if classify(n)[1]}
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as work:
        directory = Path(work)
        save_file(auxiliary, directory / "aux.safetensors")
        save_file(tensors, directory / "text.safetensors")
        manifest = dict.fromkeys(tensors, "text.safetensors") | dict.fromkeys(auxiliary, "aux.safetensors")
        (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": manifest}))
        loaded, deferred = load_eager_checkpoint(model, directory, quantization="fp8")
        assert loaded == len(tensors) and deferred == sorted(auxiliary)
        assert torch.isfinite(model(torch.tensor([2, 27]))).all()
        save_file({"unknown": torch.ones(1)}, directory / "aux.safetensors")
        with pytest.raises(ValueError, match="disagrees"):
            load_eager_checkpoint(model, directory, quantization="fp8")
