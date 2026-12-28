# Copyright (c) 2025-2026 BatchGen Team
# Licensed under the Apache License, Version 2.0
"""Unit tests for Kimi-K3.1 DSA indexer, slab fusion, and CUDA ops."""

from __future__ import annotations

import ast
import importlib.util
import logging
import pathlib
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from batchgen.models.moonshotai.kimi_linear import (
    dp8_weights,
    dsa_prefill,
)
from batchgen.models.moonshotai.kimi_linear import (
    dsa_sparse_prefill as sp,
)
from batchgen.models.moonshotai.kimi_linear import (
    serving_modules as serving,
)
from batchgen.models.moonshotai.kimi_linear.config import KimiLinearConfig
from batchgen.models.moonshotai.kimi_linear.k3.tensor_map import (
    k3_module_shapes,
    k3_skeleton_declaration,
    k3_skeleton_key,
)
from batchgen_kernels.attention import strided_gated_rmsnorm as sgr_mod
from batchgen_kernels.common import situ_and_mul as situ_cuda_mod
from batchgen_kernels.conv1d import kda_qkv_conv1d as conv_cuda_mod

ROOT = pathlib.Path(__file__).resolve().parents[2]
KERNELS_ROOT = ROOT / "batchgen_kernels"


def _load_compute_head_gates():
    """Import compute_head_gates on CPU hosts where triton is absent."""
    try:
        from batchgen_kernels.attention.dsa.fused_indexer_score import (
            compute_head_gates,
        )

        return compute_head_gates
    except ImportError as exc:
        logging.warning("fused_indexer_score unavailable in unit test environment: %s", exc)
    src = (
        KERNELS_ROOT / "attention" / "dsa" / "fused_indexer_score.py"
    ).read_text()
    tree = ast.parse(src)
    ns = {"torch": torch}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if "_HEAD_GATES_CHUNK_ROWS" in targets:
                exec(compile(ast.Module(body=[node], type_ignores=[]), "fis", "exec"), ns)
        elif isinstance(node, ast.FunctionDef) and node.name == "compute_head_gates":
            exec(compile(ast.Module(body=[node], type_ignores=[]), "fis", "exec"), ns)
    return ns["compute_head_gates"]


# ============================================================================
#  1. Chunked zero-bloat compute_head_gates
# ============================================================================


@pytest.mark.parametrize("rows", [1, 17, 16384, 16385])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_compute_head_gates_chunked_parity_and_no_full_fp32_alloc(monkeypatch, rows, dtype):
    compute_head_gates = _load_compute_head_gates()
    gen = torch.Generator().manual_seed(101 + rows)
    n_heads, head_dim, hidden = 16, 128, 128
    x = torch.randn(rows, hidden, generator=gen, dtype=dtype)
    w = torch.randn(n_heads, hidden, generator=gen, dtype=torch.bfloat16)

    scale = (n_heads ** -0.5) * (head_dim ** -0.5)
    expected = (F.linear(x.float(), w.float()) * scale).to(torch.float32)

    max_float_rows = []
    orig_float = torch.Tensor.float

    def tracked_float(self, *args, **kwargs):
        if self.ndim == 2 and self.shape[1] == hidden and self.dtype == torch.bfloat16:
            max_float_rows.append(self.shape[0])
        return orig_float(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "float", tracked_float)
    got = compute_head_gates(x, w, n_heads, head_dim)

    assert got.dtype == torch.float32
    assert got.shape == (rows, n_heads)
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)
    if dtype == torch.bfloat16 and rows > 16384:
        assert max_float_rows, "expected chunked float casts on BF16 input"
        # Only weight [n_heads, hidden] and chunks <= 16384 rows should be cast.
        assert max(max_float_rows) <= 16384


def test_compute_head_gates_3d_shape():
    compute_head_gates = _load_compute_head_gates()
    gen = torch.Generator().manual_seed(77)
    x = torch.randn(3, 900, 64, generator=gen, dtype=torch.bfloat16)
    w = torch.randn(8, 64, generator=gen, dtype=torch.bfloat16)
    scale = (8 ** -0.5) * (128 ** -0.5)
    expected = (F.linear(x.float(), w.float()) * scale).to(torch.float32)
    got = compute_head_gates(x, w, 8, 128)
    assert got.shape == (3, 900, 8)
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)


# ============================================================================
#  2. DSA prefill slab fusion ([q_a|kv_a|g|wk] and [q_b|wq_b])
# ============================================================================


@pytest.mark.parametrize("use_output_gate", [True, False])
def test_dsa_prefill_slab_fusion_parity_and_call_count(monkeypatch, use_output_gate):
    from tests.kimi_k31_dsa_refs import (
        QUANT,
        head_gates_ref,
        install_fla_shim,
        install_sparse_attention_ref,
        prefill_topk_ref,
    )

    install_fla_shim()
    from batchgen.models.moonshotai.kimi_linear import dsa_index_rotation as rot
    from batchgen.models.moonshotai.kimi_linear.model import KimiMLAAttention

    monkeypatch.setattr(sp, "_prefill_index_topk", lambda: prefill_topk_ref)
    monkeypatch.setattr(sp, "_head_gates", lambda: head_gates_ref)
    install_sparse_attention_ref(monkeypatch)
    orig_sparse_ref = sp.sparse_mla_prefill
    monkeypatch.setattr(
        sp,
        "sparse_mla_prefill",
        lambda q_pe, q_latent, *args, **kwargs: orig_sparse_ref(
            q_pe, q_latent, *args, **kwargs
        ).to(q_latent.dtype),
    )
    monkeypatch.setattr(rot, "_hadamard_predicate", lambda: QUANT.indexer_applies_hadamard)

    cfg = KimiLinearConfig.from_hf_dict({
        "model_type": "kimi_k31",
        "text_config": {
            "vocab_size": 256, "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 2, "rms_norm_eps": 1e-5,
            "num_attention_heads": 4, "num_key_value_heads": 4,
            "q_lora_rank": 32, "kv_lora_rank": 48,
            "qk_nope_head_dim": 16, "qk_rope_head_dim": 8, "v_head_dim": 16,
            "mla_use_nope": True, "mla_use_output_gate": use_output_gate,
            "linear_attn_config": {
                "kda_layers": [1], "full_attn_layers": [2], "num_heads": 4,
                "head_dim": 16, "short_conv_kernel_size": 4,
                "use_full_rank_gate": True, "gate_lower_bound": -5.0,
            },
            "dsa_config": {
                "dsa_layers": [2], "index_topk": 8, "index_head_dim": 128,
                "index_num_heads": 4, "index_rope_dim": 0,
                "index_k_norm_type": "layernorm", "index_topk_freq": 1,
                "index_skip_topk_offset": 1,
            },
        },
    })
    attn = KimiMLAAttention(cfg, 1).to(torch.bfloat16).eval()
    g = torch.Generator().manual_seed(42)
    with torch.no_grad():
        for name, p in sorted(attn.named_parameters()):
            if name.endswith("layernorm.weight") or name.endswith("k_norm.weight"):
                p.fill_(1.0)
            elif name.endswith("k_norm.bias"):
                p.normal_(0.0, 0.05, generator=g)
            else:
                p.normal_(0.0, 0.1, generator=g)

    hidden = torch.randn(19, 64, generator=g, dtype=torch.bfloat16)
    cu = torch.tensor([0, 12, 19], dtype=torch.int32)
    with torch.no_grad():
        keys = dsa_prefill.prefill_index_keys(attn.indexer, hidden)
        ref_out, ref_kv = sp.dsa_sparse_prefill(attn, hidden, keys, cu, 12)

    assert sp.fuse_dsa_prefill_projections(attn)
    # Zero-copy views back into slabs
    front_slab = attn._dsa_prefill_front_weight
    qa_slab = attn._dsa_prefill_qa_weight
    assert attn.q_a_proj.weight.untyped_storage().data_ptr() == front_slab.data_ptr()
    assert attn.kv_a_proj_with_mqa.weight.untyped_storage().data_ptr() == front_slab.data_ptr()
    assert attn.indexer.wk.weight.untyped_storage().data_ptr() == front_slab.data_ptr()
    if use_output_gate:
        assert attn.g_proj.weight.untyped_storage().data_ptr() == front_slab.data_ptr()
    assert attn.q_b_proj.weight.untyped_storage().data_ptr() == qa_slab.data_ptr()
    assert attn.indexer.wq_b.weight.untyped_storage().data_ptr() == qa_slab.data_ptr()

    linear_calls = []
    orig_linear = F.linear

    def tracked_linear(inp, weight, bias=None):
        linear_calls.append((tuple(inp.shape), tuple(weight.shape), weight.untyped_storage().data_ptr()))
        return orig_linear(inp, weight, bias)

    monkeypatch.setattr(sp.F, "linear", tracked_linear)
    with torch.no_grad():
        got_out, got_kv = sp.dsa_sparse_prefill(attn, hidden, keys, cu, 12)

    # Exactly 1 front slab GEMM + 1 qa slab GEMM through sp.F.linear.
    slab_ptrs = [ptr for _, _, ptr in linear_calls]
    assert front_slab.data_ptr() in slab_ptrs
    assert qa_slab.data_ptr() in slab_ptrs
    assert slab_ptrs.count(front_slab.data_ptr()) == 1
    assert slab_ptrs.count(qa_slab.data_ptr()) == 1

    torch.testing.assert_close(got_kv, ref_kv, rtol=1e-2, atol=1e-3)
    torch.testing.assert_close(got_out, ref_out, rtol=1e-2, atol=1e-3)


# ============================================================================
#  3. DP8 MoE front_weight = [gate; down_proj] pre-caching
# ============================================================================


def test_dp8_weights_precaches_moe_front_weight(monkeypatch):
    from tests.unit.test_k31_dp8_weights import Arena, resident

    for name in list(sys.modules):
        if name.startswith("triton") and getattr(sys.modules[name], "__batchgen_cpu_stub__", False):
            monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setitem(sys.modules, "fla.modules", SimpleNamespace(
        ShortConvolution=lambda hidden_size, kernel_size, activation: nn.Conv1d(
            hidden_size, hidden_size, kernel_size, groups=hidden_size, bias=False),
        FusedRMSNormGated=lambda width, **kw: nn.LayerNorm(width, bias=False),
    ))
    monkeypatch.setitem(sys.modules, "fla.ops.kda", SimpleNamespace(
        chunk_kda=None, fused_recurrent_kda=None))
    mod_name = dp8_weights.__package__ + ".model"
    spec = importlib.util.spec_from_file_location(
        mod_name, dp8_weights.__file__.replace("dp8_weights.py", "model.py"))
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, mod_name, mod)
    spec.loader.exec_module(mod)

    cfg = KimiLinearConfig(
        model_type="kimi_k31", vocab_size=64, hidden_size=8, num_hidden_layers=2,
        num_attention_heads=96, num_key_value_heads=96, intermediate_size=32,
        mla_use_output_gate=True, q_lora_rank=8, kv_lora_rank=8, n_shared_experts=2,
        n_routed_experts=16, moe_intermediate_size=128, routed_expert_hidden_size=128,
        linear_attn_config=dict(num_heads=96, head_dim=128, kda_layers=[1],
                                full_attn_layers=[2], use_full_rank_gate=True),
        dsa_config=dict(dsa_layers=[2], index_topk=2048, index_num_heads=32,
                        index_head_dim=128, index_rope_dim=0, index_k_norm_type="layernorm",
                        index_topk_freq=1, index_skip_topk_offset=1),
    )
    skeleton = {k: torch.zeros(shape, dtype=dtype)
                for k, (shape, dtype) in k3_skeleton_declaration(cfg).items()}
    shapes, defaults, overrides = k3_module_shapes(cfg)
    host = {
        f"{kind}_{idx}": {
            k: torch.full(shape, i, dtype=overrides.get(kind, {}).get(k, defaults[kind]))
            for i, (k, shape) in enumerate(shapes[kind].items())
        }
        for kind, idx in (("kda_attn", 0), ("attn", 1), ("shared_expert", 1))
    }
    layers = [SimpleNamespace(self_attn=SimpleNamespace()),
              SimpleNamespace(self_attn=SimpleNamespace(), block_sparse_moe=SimpleNamespace())]
    psm = SimpleNamespace(
        loaded_model_config=cfg, engine_config=SimpleNamespace(Basic_Config=SimpleNamespace(device_torch="cpu")),
        model=SimpleNamespace(model=SimpleNamespace(layers=layers, embed_tokens=SimpleNamespace())),
        core_engine=SimpleNamespace(get_tensor=host.__getitem__), skeleton_state_dict=skeleton,
        _skeleton_ckpt_key=k3_skeleton_key, _latent_projections_sharded=lambda: True,
        _lm_head_forward_pre_hook=lambda _, args: args[0][:, -1:, :],
    )

    expected = resident(psm, monkeypatch, sharded=True, replicate_q=False)
    moe = psm.model.model.layers[1].block_sparse_moe
    gate_w = torch.randn(16, 8, dtype=torch.bfloat16)
    moe.gate = nn.Module()
    moe.gate.weight = nn.Parameter(gate_w, requires_grad=False)

    arena = Arena(cfg)
    size = dp8_weights.dp8_arena_bytes(psm, 63)
    bundle = dp8_weights.build_dp8_prefill_bundle(psm, arena)
    assert arena.offset == size

    scratch = torch.empty(max(dst.nbytes for dst, _, axis in bundle.transfers if axis == 1), dtype=torch.uint8)
    bundle.refill("tp8", scratch)

    down_binding = next(
        repl for owner, attr, repl in bundle.bindings
        if owner is moe and attr == "routed_expert_down_proj"
    )
    assert hasattr(down_binding, "front_weight")
    assert down_binding.front_weight.shape == (16 + 128, 8)
    assert down_binding.weight.untyped_storage().data_ptr() == down_binding.front_weight.data_ptr()
    expected_down = expected[id(moe), "routed_expert_down_proj", "weight"]
    torch.testing.assert_close(
        down_binding.front_weight,
        torch.cat([gate_w, expected_down], dim=0),
    )


# ============================================================================
#  4. KDA prefill single-GEMM slab fusion + decode invariance
# ============================================================================


@pytest.mark.parametrize("tokens", [1, 7, 137])
@torch.no_grad()
def test_kda_prefill_single_gemm_slab_and_decode_invariance(monkeypatch, tokens):
    layer = nn.Module()
    layer.num_heads, layer.head_dim = 12, 128
    channels = layer.num_heads * layer.head_dim
    layer.use_full_rank_gate = True
    for name in ("q", "k", "v", "g", "b", "f_a"):
        width = {"b": layer.num_heads, "f_a": 128}.get(name, channels)
        setattr(layer, name + "_proj", nn.Linear(32, width, bias=False, dtype=torch.bfloat16))
    layer.f_b_proj = nn.Linear(128, channels, bias=False, dtype=torch.bfloat16)

    x = torch.randn(tokens, 32, dtype=torch.bfloat16)
    ref_prefill = serving._kda_project(layer, x, decode=False)
    ref_decode = serving._kda_project(layer, x, decode=True)

    assert serving.fuse_kda_decode_projections(layer)

    prefill_linear_count = 0
    orig_linear = serving.F.linear

    def count_linear(inp, weight, bias=None):
        nonlocal prefill_linear_count
        prefill_linear_count += 1
        return orig_linear(inp, weight, bias)

    monkeypatch.setattr(serving.F, "linear", count_linear)
    got_prefill = serving._kda_project(layer, x, decode=False)
    assert prefill_linear_count >= 1
    for got, ref in zip(got_prefill, ref_prefill):
        torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-3)
    assert got_prefill[4].is_contiguous()  # beta contiguous for FLA/FlashInfer

    got_decode = serving._kda_project(layer, x, decode=True)
    for got, ref in zip(got_decode, ref_decode):
        torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-3)


# ============================================================================
#  5. High-occupancy logits chunking & in-place _offset_to_packed_global_
# ============================================================================


@pytest.mark.parametrize("seqlen", [1, 256, 2048, 8192, 16384, 32768, 64128, 65536, 131072])
def test_prefill_logits_chunk_rows_l2_bounds(seqlen):
    score_width = ((seqlen + 255) // 256) * 256
    rows = sp._prefill_logits_chunk_rows(score_width)
    assert 4 <= rows <= 8192
    assert rows % 4 == 0
    assert rows * score_width * 4 <= 2 * 1024 ** 3
    if seqlen == 64128:
        assert rows == 8192


@pytest.mark.parametrize("lengths", [[1], [17, 1, 513], [256, 257, 1024]])
def test_offset_to_packed_global_equivalence_edge_cases(lengths):
    total = sum(lengths)
    cu = torch.tensor([0] + list(torch.tensor(lengths).cumsum(0).tolist()), dtype=torch.int32)
    starts, ends = sp.packed_causal_ranges(cu, total)
    gen = torch.Generator().manual_seed(999 + total)
    rel = torch.randint(-1, 64, (total, 32), generator=gen, dtype=torch.int32)
    # Also include sentinel < -1 to ensure all negatives stay untouched.
    rel[0, 0] = -1
    if total > 1:
        rel[-1, -1] = -2
    expected = torch.where(rel >= 0, rel + starts.unsqueeze(-1), rel)
    got = sp._offset_to_packed_global_(rel.clone(), starts, rows_per_step=128)
    assert torch.equal(got, expected)


def test_score_and_select_prefill_uses_l2_chunks_and_offsets_in_place(monkeypatch):
    total = 600
    max_seqlen = 64128  # score_width=64256 -> chunk rows=8192 -> 1 high-occupancy chunk
    cu = torch.tensor([0, 200, 600], dtype=torch.int32)
    starts, ends = sp.packed_causal_ranges(cu, total)

    chunk_sizes = []

    def fake_act_quant(x, **kwargs):
        return x.to(torch.uint8), torch.ones((*x.shape[:-1], 1), dtype=torch.float32)

    def fake_fp8_mqa_logits(q_fp8, kv, weights, s, e, *, max_seqlen_k, clean_logits):
        chunk_sizes.append((q_fp8.shape[0], max_seqlen_k))
        return torch.zeros((q_fp8.shape[0], 1), dtype=torch.float32)

    def fake_topk_2048_out(logits, lengths, out):
        # Write row-relative indices [0, 1, -1, ...] into out.
        out.fill_(-1)
        out[:, 0] = 0
        out[:, 1] = 3

    monkeypatch.setitem(sys.modules, "deep_gemm", SimpleNamespace(fp8_mqa_logits=fake_fp8_mqa_logits))
    monkeypatch.setitem(sys.modules, "batchgen.ops.quantization.act_quant", SimpleNamespace(act_quant=fake_act_quant))
    monkeypatch.setitem(
        sys.modules, "batchgen_kernels.attention.dsa.fast_topk_cuda",
        SimpleNamespace(fast_topk_2048_out=fake_topk_2048_out),
    )

    out = sp._score_and_select_prefill(
        q_idx=torch.zeros((total, 4, 128), dtype=torch.bfloat16),
        index_keys=torch.zeros((total, 128), dtype=torch.bfloat16),
        head_gates=torch.ones((total, 4), dtype=torch.float32),
        causal_starts=starts,
        causal_ends=ends,
        max_seqlen=max_seqlen,
        topk=2048,
    )
    assert chunk_sizes == [(600, 64256)]
    assert torch.equal(out[:, 0], starts)
    assert torch.equal(out[:, 1], starts + 3)
    assert bool((out[:, 2:] == -1).all())


# ============================================================================
#  6. AOT registration, K15 boundary, CUDA source syntax & wrapper dispatch
# ============================================================================


_NEW_EXTENSIONS = {
    "batchgen_kernels.conv1d._C_kda_qkv_conv1d": (
        "src/conv1d/kda_qkv_conv1d.cu",
        "kda_qkv_conv1d_forward",
    ),
    "batchgen_kernels.attention._C_strided_gated_rmsnorm": (
        "src/attention/strided_gated_rmsnorm.cu",
        "strided_gated_rmsnorm_forward",
    ),
    "batchgen_kernels.common._C_situ_and_mul": (
        "src/common/situ_and_mul.cu",
        "situ_and_mul_forward",
    ),
}


def test_setup_py_and_jit_registry_register_new_cuda_extensions():
    setup_src = (KERNELS_ROOT / "setup.py").read_text()
    reg_src = (KERNELS_ROOT / "_jit_registry.py").read_text()
    setup_tree = ast.parse(setup_src)
    ast.parse(reg_src)

    sm80_list = next(
        node.value for node in setup_tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "_sm80_extensions"
    )
    sm80_exts = {}
    for call in sm80_list.elts:
        if isinstance(call, ast.Call):
            kws = {kw.arg: kw.value for kw in call.keywords}
            name = kws["name"].value
            sources = [e.value for e in kws["sources"].elts]
            sm80_exts[name] = (sources, ast.unparse(kws["extra_compile_args"]))

    reg_mod_spec = importlib.util.spec_from_file_location("_jit_reg", KERNELS_ROOT / "_jit_registry.py")
    reg_mod = importlib.util.module_from_spec(reg_mod_spec)
    reg_mod_spec.loader.exec_module(reg_mod)
    registry = reg_mod.get_registry()

    for ext_name, (rel_src, pybind_fn) in _NEW_EXTENSIONS.items():
        assert ext_name in sm80_exts, f"{ext_name} missing from setup.py _sm80_extensions"
        assert sm80_exts[ext_name][0] == [rel_src]
        assert "--use_fast_math" not in sm80_exts[ext_name][1]
        assert "-arch=" not in sm80_exts[ext_name][1]
        assert ext_name in registry, f"{ext_name} missing from _jit_registry.py"
        assert registry[ext_name]["sources"] == [rel_src]
        assert "--use_fast_math" not in registry[ext_name]["nvcc_flags"]

        cu_path = KERNELS_ROOT / rel_src
        assert cu_path.is_file()
        cu_text = cu_path.read_text()
        assert "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)" in cu_text
        assert f'"{pybind_fn}"' in cu_text
        assert "c10::cuda::CUDAGuard" in cu_text
        assert "C10_CUDA_KERNEL_LAUNCH_CHECK()" in cu_text
        # No unguarded SM100-only PTX instructions in universal SM80+ kernels.
        assert "tcgen05" not in cu_text
        assert "wgmma" not in cu_text
        # Balanced braces sanity check.
        assert cu_text.count("{") == cu_text.count("}")
        assert cu_text.count("(") == cu_text.count(")")


def test_k15_batchgen_kernels_zero_batchgen_imports():
    """K15 package boundary: batchgen_kernels MUST NOT import batchgen."""
    for path in KERNELS_ROOT.rglob("*.py"):
        if "3rd" in path.parts:
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "batchgen" and not alias.name.startswith("batchgen."), (
                        f"K15 violation in {path}: imports {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module != "batchgen" and not node.module.startswith("batchgen."), (
                    f"K15 violation in {path}: imports from {node.module}"
                )


def test_cuda_wrappers_dispatch_when_extension_present(monkeypatch):
    # 1. strided_gated_rmsnorm CUDA wrapper dispatch
    fake_sgr = Mock()
    monkeypatch.setattr(sgr_mod, "_get_ext", lambda: fake_sgr)
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    o = torch.randn(4, 12, 128, dtype=torch.bfloat16)
    z = torch.randn(4, 12 * 128 + 256, dtype=torch.bfloat16)[:, : 12 * 128].view_as(o)
    w = torch.randn(128, dtype=torch.float32)
    norm = SimpleNamespace(weight=w, eps=1e-5, activation="sigmoid", norm_before_gate=True)
    out = serving._strided_gated_rmsnorm(SimpleNamespace(o_norm=norm), o, z, out=o)
    assert out is o
    fake_sgr.strided_gated_rmsnorm_forward.assert_called_once()

    # 2. situ_and_mul CUDA wrapper dispatch
    fake_situ = Mock()
    monkeypatch.setattr(situ_cuda_mod, "_get_ext", lambda: fake_situ)
    from batchgen.models.moonshotai.kimi_linear import situ_triton
    x_situ = torch.randn(8, 256, dtype=torch.bfloat16)
    y_situ = situ_triton.situ_and_mul_triton(x_situ, beta=2.0, linear_beta=4.0)
    assert y_situ.shape == (8, 128)
    fake_situ.situ_and_mul_forward.assert_called_once()

    # 3. kda_qkv_conv1d CUDA wrapper dispatch
    fake_conv = Mock()
    monkeypatch.setattr(conv_cuda_mod, "_get_ext", lambda: fake_conv)
    slab = torch.randn(10, 4 * 64, dtype=torch.bfloat16)
    q, k, v = slab[:, : 3 * 64].chunk(3, dim=1)
    weights = tuple((torch.randn(64, 4, dtype=torch.bfloat16), None) for _ in range(3))
    states = tuple(torch.zeros(2, 64, 3, dtype=torch.bfloat16) for _ in range(3))
    cu = torch.tensor([0, 4, 10], dtype=torch.int32)
    slots = torch.tensor([0, 1], dtype=torch.int32)
    assert conv_cuda_mod.supports_kda_qkv_conv1d_cuda(
        (q, k, v), tuple(w for w, _ in weights), states
    )
    outs = tuple(q.new_empty(q.shape) for _ in range(3))
    ret = conv_cuda_mod.kda_qkv_conv1d_cuda(
        (q, k, v), outs, tuple(w for w, _ in weights), (None, None, None),
        states, cu, slots, None, pad_slot_id=-1,
    )
    assert len(ret) == 3
    fake_conv.kda_qkv_conv1d_forward.assert_called_once()
