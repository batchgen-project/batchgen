"""Unit, static CUDA, and GPU numerical parity tests for Kimi-K3.1 prefill fusion.

Covers all five K7-pure 513K prefill optimization levers:
  - Lever 1: Async normal-priority shared_stream overlap, persistent 3-slot
    send/unpack buffers, and 1-launch CUDA meta_wire unpack.
  - Lever 2: Ragged 128K/64K SM103 MoE tactic calibration + gate_sigmoid_topk
    uint64 bitonic/SMEM/streaming polish.
  - Lever 3: SM103a 256-bit streaming kda_qkv_conv1d_v2 CUDA kernel + dispatch.
  - Lever 4: Zero-copy strided q_idx quant+weights fusion, BF16-direct FP32
    head gates, and fused row_starts + L2::evict_first streaming fast_topk_2048.
  - Lever 5: Contiguous head-major q_absorb/out_absorb + pack_q_absorb_rope +
    fused transpose_sigmoid_mul_bf16 and 256-bit AOT fused_sigmoid_mul_bf16.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import logging
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn

from batchgen.models.moonshotai.kimi_linear import dsa_sparse_prefill as dsa_mod
from batchgen.models.moonshotai.kimi_linear import kv_layout as kv_mod
from batchgen.ops.moe.fused_moe_mxfp4_flashinfer import _calibrated_tactic_candidates
from batchgen.models.moonshotai.kimi_linear.k3.streamed_sp8_mxfp4 import (
    StreamedSP8LayerBuffer,
    StreamedSP8MXFP4MoELayer,
)
from batchgen_kernels.conv1d import kda_qkv_conv1d as kda_cuda_mod

REPO_ROOT = Path(__file__).resolve().parents[2]


def _ensure_triton_stub(monkeypatch) -> None:
    if "triton" in sys.modules:
        return
    try:
        importlib.import_module("triton")
        return
    except ImportError as exc:
        logging.warning("triton unavailable in CPU unit test environment: %s", exc)
    fake_triton = types.ModuleType("triton")
    fake_triton.jit = lambda *a, **kw: (lambda fn: fn)
    fake_triton.autotune = lambda *a, **kw: (lambda fn: fn)
    fake_triton.Config = lambda *a, **kw: SimpleNamespace(args=a, kwargs=kw)
    fake_triton.cdiv = lambda n, d: (n + d - 1) // d
    fake_tl = types.ModuleType("triton.language")
    fake_tl.constexpr = object
    fake_extra = types.ModuleType("triton.language.extra")
    fake_extra.libdevice = types.ModuleType("triton.language.extra.libdevice")
    monkeypatch.setitem(sys.modules, "triton", fake_triton)
    monkeypatch.setitem(sys.modules, "triton.language", fake_tl)
    monkeypatch.setitem(sys.modules, "triton.language.extra", fake_extra)
    monkeypatch.setitem(
        sys.modules, "triton.language.extra.libdevice", fake_extra.libdevice
    )


def _load_topk_mod(monkeypatch=None):
    try:
        return importlib.import_module("batchgen_kernels.attention.dsa.fast_topk_cuda")
    except ImportError as exc:
        logging.warning("fast_topk_cuda import failed before triton stub (%s); retrying with stub", exc)
        if monkeypatch is not None:
            _ensure_triton_stub(monkeypatch)
            return importlib.import_module(
                "batchgen_kernels.attention.dsa.fast_topk_cuda"
            )
        path = (
            REPO_ROOT / "batchgen_kernels" / "attention" / "dsa" / "fast_topk_cuda.py"
        )
        spec = importlib.util.spec_from_file_location("_fast_topk_cuda_direct", path)
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        return mod


# ============================================================================
# Lever 1: Streamed SP8 MXFP4 MoE overlap, persistent slots, meta_wire unpack
# ============================================================================


def test_lever1_unpack_meta_wire_matches_wire_views_exact():
    torch.manual_seed(0)
    tp, count, latent, k = 8, 64, 3584, 8
    w_ids = 4 * k
    w_weights = 4 * k
    w_sf = latent // 32
    row_bytes = w_ids + w_weights + w_sf
    meta_wire = torch.randint(
        0, 256, (tp * count, row_bytes), dtype=torch.uint8
    )

    ref_sf, ref_ids, ref_weights = StreamedSP8MXFP4MoELayer._meta_wire_views(
        meta_wire, count, latent, k
    )
    sf_out = torch.empty((tp * count, w_sf), dtype=torch.uint8)
    ids_out = torch.empty((tp * count, k), dtype=torch.int32)
    weights_out = torch.empty((tp * count, k), dtype=torch.float32)

    out_sf, out_ids, out_w = StreamedSP8MXFP4MoELayer._unpack_meta_wire_into(
        meta_wire, count, latent, k, sf_out, ids_out, weights_out
    )
    assert out_sf.data_ptr() == sf_out.data_ptr()
    assert out_ids.data_ptr() == ids_out.data_ptr()
    assert out_w.data_ptr() == weights_out.data_ptr()
    assert torch.equal(out_sf, ref_sf)
    assert torch.equal(out_ids, ref_ids)
    assert torch.equal(
        out_w.view(torch.int32), ref_weights.view(torch.int32)
    )


def _make_dummy_buffer():
    return StreamedSP8LayerBuffer(
        core_engine=None,
        device=torch.device("cpu"),
        arena=None,
        tp_group=None,
        tp_rank=0,
        tp_size=8,
        num_experts=16,
        intermediate_size=64,
        latent_size=64,
        acquire_batch_size=1,
        expert_weight_layout="marlin",
    )


def test_lever1_up_into_accumulate_exact():
    torch.manual_seed(1)
    T, L, H = 32, 64, 128
    y = torch.randn(T, L, dtype=torch.bfloat16)
    base = torch.randn(T, H, dtype=torch.bfloat16)

    with torch.no_grad():
        for bias in (False, True):
            up = nn.Linear(L, H, bias=bias, dtype=torch.bfloat16)
            layer = StreamedSP8MXFP4MoELayer(
                layer_idx=0,
                buffer=_make_dummy_buffer(),
                down_proj=None,
                norm=None,
                up_proj=up,
            )
            dest = base.clone()
            layer._up_into(y, dest, accumulate=True)
            expected = base + up(y)
            torch.testing.assert_close(dest, expected, rtol=1e-2, atol=1e-2)

            dest_overwrite = torch.empty_like(base)
            layer._up_into(y, dest_overwrite, accumulate=False)
            torch.testing.assert_close(dest_overwrite, up(y), rtol=0, atol=0)


def test_lever1_buffer_shared_stream_and_persistent_slot_release(monkeypatch):
    buf = _make_dummy_buffer()

    class FakeStream:
        def __init__(self, device=None, priority=0):
            self.device = device
            self.priority = priority
            self.synced = False

        def synchronize(self):
            self.synced = True

    monkeypatch.setattr(torch.cuda, "Stream", FakeStream)
    stream = buf.ensure_shared_stream(torch.device("cpu"))
    assert stream.priority == 0, "shared_stream MUST be normal priority (C8-safe)"
    assert buf.ensure_shared_stream(torch.device("cpu")) is stream

    # Populate persistent send/unpack slots and confirm release() frees all.
    send = buf.get_pack_send_slots(
        count=16, latent=64, k=8, device=torch.device("cpu")
    )
    assert len(send) == 3
    assert buf.get_pack_send_slots(
        count=16, latent=64, k=8, device=torch.device("cpu")
    ) is send

    unpack = buf.get_meta_unpack_slots(
        count=16, tp=2, latent=64, k=8, device=torch.device("cpu")
    )
    assert len(unpack) == 3
    assert buf.get_meta_unpack_slots(
        count=16, tp=2, latent=64, k=8, device=torch.device("cpu")
    ) is unpack

    buf.release()
    assert stream.synced is True
    assert buf.moe_shared_stream is None
    assert buf._pack_send_slots is None
    assert buf._meta_unpack_slots is None


# ============================================================================
# Lever 2: Ragged 128K/64K SM103 MoE Tactic Calibration + Gate Kernel Polish
# ============================================================================


@pytest.mark.parametrize("m_stripe", [128_280, 128_300, 128_312, 131_071])
def test_lever2_ragged_128k_stripes_route_to_256_1_with_128_0_fallback(m_stripe):
    cands = _calibrated_tactic_candidates(
        (10, 896, 112, 3072, 3584, m_stripe), (10, 3), 131_072
    )
    assert cands
    assert cands[0] == (256, 1), f"M={m_stripe} should route to (256, 1), got {cands}"
    assert (128, 0) in cands


@pytest.mark.parametrize("m_stripe", [64_144, 65_535])
def test_lever2_ragged_64k_stripes_route_to_256_1(m_stripe):
    cands = _calibrated_tactic_candidates(
        (10, 896, 112, 3072, 3584, m_stripe), (10, 3), 131_072
    )
    assert cands
    assert cands[0] == (256, 1), f"M={m_stripe} should route to (256, 1), got {cands}"


def test_lever2_exact_131072_and_decode_tactics_preserved():
    from batchgen.ops.moe.fused_moe_mxfp4_flashinfer import _CALIBRATED_TRTLLM_FP4_TACTICS

    cands_131k = _calibrated_tactic_candidates(
        (10, 896, 112, 3072, 3584, 131_072), (10, 3), 131_072
    )
    assert cands_131k == ((256, 1),)

    # C4 decode protection: every calibrated decode entry M <= 512 keeps its
    # exact winner, and uncalibrated small-M decode shapes return ().
    for shape, expected in _CALIBRATED_TRTLLM_FP4_TACTICS.items():
        if shape[-1] <= 512:
            assert _calibrated_tactic_candidates(shape, (10, 3), 131_072) == (expected,)
    for m_uncal in (3, 7, 17, 513):
        assert _calibrated_tactic_candidates(
            (10, 896, 112, 3072, 3584, m_uncal), (10, 3), 131_072
        ) == ()


# ============================================================================
# Lever 3: KDA QKV Conv1d v2 Dispatch & Single-Slab Output
# ============================================================================


def test_lever3_kda_v2_wrapper_prefers_v2_and_falls_back_to_v1(monkeypatch):
    fake_ext_v2 = SimpleNamespace(
        kda_qkv_conv1d_forward=MagicMock(),
        kda_qkv_conv1d_forward_v2=MagicMock(),
    )
    monkeypatch.setattr(kda_cuda_mod, "_get_ext", lambda: fake_ext_v2)

    q = torch.zeros(16, 32, dtype=torch.bfloat16)
    w = torch.zeros(32, 4, dtype=torch.bfloat16)
    s = torch.zeros(2, 32, 3, dtype=torch.bfloat16)
    cu = torch.tensor([0, 16], dtype=torch.int32)
    idx = torch.tensor([0], dtype=torch.int32)

    out = kda_cuda_mod.kda_qkv_conv1d_v2_cuda(
        (q,), (q.clone(),), (w,), (None,), (s,), cu, idx, None
    )
    assert len(out) == 1
    fake_ext_v2.kda_qkv_conv1d_forward_v2.assert_called_once()
    fake_ext_v2.kda_qkv_conv1d_forward.assert_not_called()

    fake_ext_v1 = SimpleNamespace(kda_qkv_conv1d_forward=MagicMock())
    monkeypatch.setattr(kda_cuda_mod, "_get_ext", lambda: fake_ext_v1)
    kda_cuda_mod.kda_qkv_conv1d_v2_cuda(
        (q,), (q.clone(),), (w,), (None,), (s,), cu, idx, None
    )
    fake_ext_v1.kda_qkv_conv1d_forward.assert_called_once()


def test_lever3_kda_conv_triton_dispatches_to_cuda_with_single_slab(monkeypatch):
    # Verify _launch_conv calls kda_qkv_conv1d_cuda when supports_kda_qkv_conv1d_cuda
    # returns True, and allocates a single contiguous [branches, T, C] slab.
    _ensure_triton_stub(monkeypatch)
    kda_mod = importlib.import_module("batchgen.models.moonshotai.kimi_linear.kda_conv_triton")

    captured = {}

    class FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    def fake_as_cuda(t):
        return t.as_subclass(FakeCudaTensor)

    monkeypatch.setattr(kda_mod, "supports_kda_conv_triton", lambda *a, **kw: True)
    monkeypatch.setattr(kda_cuda_mod, "supports_kda_qkv_conv1d_cuda", lambda *a, **kw: True)

    def fake_cuda_call(inputs, outputs, weights, biases, states, cu, idx, init, pad_slot_id=-1):
        captured["branches"] = len(outputs)
        captured["same_storage"] = (
            outputs[0].untyped_storage().data_ptr()
            == outputs[1].untyped_storage().data_ptr()
            == outputs[2].untyped_storage().data_ptr()
        )
        captured["contiguous"] = all(o.is_contiguous() for o in outputs)
        return outputs

    monkeypatch.setattr(kda_cuda_mod, "kda_qkv_conv1d_cuda", fake_cuda_call)

    slab = fake_as_cuda(torch.randn(16, 96, dtype=torch.bfloat16))
    q, k, v = slab[:, :32], slab[:, 32:64], slab[:, 64:96]
    w = fake_as_cuda(torch.randn(32, 4, dtype=torch.bfloat16))
    s = fake_as_cuda(torch.zeros(2, 32, 3, dtype=torch.bfloat16))
    cu = fake_as_cuda(torch.tensor([0, 16], dtype=torch.int32))
    idx = fake_as_cuda(torch.tensor([0], dtype=torch.int32))

    out = kda_mod.kda_qkv_conv1d_triton(
        q, k, v, ((w, None), (w, None), (w, None)), (s, s, s), cu, idx, None
    )
    assert len(out) == 3
    assert captured["branches"] == 3
    assert captured["same_storage"] is True
    assert captured["contiguous"] is True


# ============================================================================
# Lever 4 & 5: DSA Indexer Fusion, Fused TopK row_starts, Absorb, Sigmoid-Mul
# ============================================================================


def test_lever4_topk_accepts_row_starts_introspection(monkeypatch):
    topk_mod = _load_topk_mod(monkeypatch)
    assert dsa_mod._topk_accepts_row_starts(topk_mod.fast_topk_2048_out) is True
    assert dsa_mod._topk_accepts_row_starts(lambda s, l, i: i) is False


def test_lever4_fast_topk_wrapper_validates_row_starts(monkeypatch):
    topk_mod = _load_topk_mod(monkeypatch)
    score = torch.zeros(4, 2048, dtype=torch.float32)
    lengths = torch.full((4,), 16, dtype=torch.int32)
    indices = torch.zeros(4, 2048, dtype=torch.int32)

    with pytest.raises(TypeError, match="row_starts must be int32"):
        topk_mod.fast_topk_2048_out(
            score, lengths, indices, row_starts=torch.zeros(4, dtype=torch.int64)
        )
    with pytest.raises(ValueError, match="row_starts must have shape"):
        topk_mod.fast_topk_2048_out(
            score, lengths, indices, row_starts=torch.zeros(3, dtype=torch.int32)
        )


def test_lever4_compute_head_gates_ast_extract_cpu_intact():
    # Mirrors test_k31_attn_res_fused_path.py AST extraction invariant so CPU-only
    # environments without Triton continue to load compute_head_gates cleanly.
    src_path = (
        REPO_ROOT / "batchgen_kernels" / "attention" / "dsa" / "fused_indexer_score.py"
    )
    tree = ast.parse(src_path.read_text())
    selected = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "_HEAD_GATES_CHUNK_ROWS"
            for t in node.targets
        ):
            selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name == "compute_head_gates":
            selected.append(node)
    mod_ast = ast.Module(body=selected, type_ignores=[])
    ns = {"torch": torch}
    exec(compile(mod_ast, str(src_path), "exec"), ns)

    torch.manual_seed(2)
    x = torch.randn(32, 64, dtype=torch.bfloat16)
    w = torch.randn(8, 64, dtype=torch.bfloat16)
    got = ns["compute_head_gates"](x, w, 8, 128)
    expected = torch.nn.functional.linear(x.float(), w.float()) * (8 ** -0.5) * (128 ** -0.5)
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)


def test_lever5_kv_layout_fused_sigmoid_mul_dispatches_cuda(monkeypatch):
    topk_mod = _load_topk_mod(monkeypatch)
    called = {}

    class FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    monkeypatch.setattr(topk_mod, "has_fused_sigmoid_mul_bf16", lambda: True)

    def fake_cuda(x, gate, out):
        called["shapes"] = (tuple(x.shape), tuple(gate.shape), tuple(out.shape))
        out.copy_((x.float() * gate.float().sigmoid()).to(x.dtype))
        return out

    monkeypatch.setattr(topk_mod, "fused_sigmoid_mul_bf16_cuda", fake_cuda)

    x = torch.randn(8, 64, dtype=torch.bfloat16).as_subclass(FakeCudaTensor)
    gate_slab = torch.randn(8, 128, dtype=torch.bfloat16).as_subclass(FakeCudaTensor)
    gate = gate_slab[:, 32:96]
    out = kv_mod.fused_sigmoid_mul_triton(x, gate)
    assert called["shapes"] == ((8, 64), (8, 64), (8, 64))
    ref = (x.float() * gate.float().sigmoid()).to(torch.bfloat16)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


# ============================================================================
# Static CUDA / Packaging / K15 / PR Hygiene Contract Tests
# ============================================================================


@pytest.mark.parametrize(
    "rel_path,required_tokens",
    [
        (
            "batchgen_kernels/src/conv1d/kda_qkv_conv1d.cu",
            [
                "kda_qkv_conv1d_vec16_kernel",
                "kBlockTVec16",
                "ld.global.nc.L1::no_allocate.L2::evict_first.v4.b64",
                "__CUDA_ARCH__ >= 1000",
                "kda_qkv_conv1d_forward_v2",
                "CUDAGuard",
                "C10_CUDA_KERNEL_LAUNCH_CHECK()",
            ],
        ),
        (
            "batchgen_kernels/src/moe/routing/gate_sigmoid_topk.cu",
            [
                "gst_pack_key_u64",
                "gst_warp_bitonic_sort32_desc",
                "gst_warp_topk_bitonic_from_sorted4",
                "s_raw[MAX_EXPERTS_GST]",
                "fused_sigmoid_mul_pdl_vec8_kernel",
            ],
        ),
        (
            "batchgen_kernels/src/attention/dsa_fast_topk.cu",
            [
                "dsa_ld_256_evict_first",
                "ld.global.nc.L1::no_allocate.L2::evict_first.v4.b64",
                "__CUDA_ARCH__ >= 1000",
                "row_starts",
                "compute_head_gates_bf16",
                "quant_strided_q_and_weights",
                "unpack_meta_wire",
                "transpose_bf16_thd_to_htd",
                "transpose_bf16_htd_to_thd",
                "pack_q_absorb_rope",
                "transpose_sigmoid_mul_bf16",
                "fused_sigmoid_mul_bf16",
                "CUDAGuard",
                "C10_CUDA_KERNEL_LAUNCH_CHECK()",
            ],
        ),
    ],
)
def test_cuda_sources_symbols_guards_and_balanced_syntax(rel_path, required_tokens):
    src = (REPO_ROOT / rel_path).read_text()
    for tok in required_tokens:
        assert tok in src, f"Missing required symbol/guard {tok!r} in {rel_path}"

    # Verify balanced braces, parens, and preprocessor #if/#endif blocks.
    # Strip line and block comments and string literals before counting delimiters.
    cleaned = re.sub(r"//.*", "", src)
    cleaned = re.sub(r"/\*.*?\*/", "", cleaned, flags=re.S)
    cleaned = re.sub(r'"(?:\\.|[^"\\])*"', '""', cleaned)
    assert cleaned.count("{") == cleaned.count("}"), f"Unbalanced braces in {rel_path}"
    assert cleaned.count("(") == cleaned.count(")"), f"Unbalanced parens in {rel_path}"

    if_depth = 0
    for line in src.splitlines():
        s = line.strip()
        if re.match(r"^#\s*if(def|ndef)?\b", s):
            if_depth += 1
        elif re.match(r"^#\s*endif\b", s):
            if_depth -= 1
            assert if_depth >= 0, f"Extra #endif in {rel_path}"
    assert if_depth == 0, f"Unclosed #if block in {rel_path}"


def test_k15_batchgen_kernels_never_imports_batchgen():
    kernel_files = [
        "batchgen_kernels/conv1d/kda_qkv_conv1d.py",
        "batchgen_kernels/attention/dsa/fast_topk_cuda.py",
        "batchgen_kernels/attention/dsa/fused_indexer_score.py",
    ]
    for rel_path in kernel_files:
        tree = ast.parse((REPO_ROOT / rel_path).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "batchgen" and not alias.name.startswith("batchgen."), (
                        f"K15 violation: {rel_path} imports {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module != "batchgen" and not node.module.startswith("batchgen."), (
                    f"K15 violation: {rel_path} imports from {node.module}"
                )


# ============================================================================
# Real-GPU CUDA Numerical Parity Tests (auto-run on CUDA hardware)
# ============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("total,has_init,has_bias", [(130, False, False), (4200, True, True)])
def test_cuda_kda_qkv_conv1d_v2_parity(total, has_init, has_bias):
    if not kda_cuda_mod.kda_qkv_conv1d_cuda_available():
        pytest.skip("_C_kda_qkv_conv1d not built")
    torch.manual_seed(10)
    C = 12288
    stride_t = 49152
    slab = torch.randn(total, stride_t, dtype=torch.bfloat16, device="cuda")
    q, k, v = slab[:, :C], slab[:, C : 2 * C], slab[:, 2 * C : 3 * C]
    weights = tuple(torch.randn(C, 4, dtype=torch.bfloat16, device="cuda") * 0.25 for _ in range(3))
    biases = (
        tuple(torch.randn(C, dtype=torch.bfloat16, device="cuda") * 0.1 for _ in range(3))
        if has_bias
        else (None, None, None)
    )
    cu = torch.tensor([0, 3, total // 2, total], dtype=torch.int32, device="cuda")
    slots = torch.tensor([2, -1, 0], dtype=torch.int32, device="cuda")
    init = (
        torch.tensor([True, False, False], dtype=torch.bool, device="cuda")
        if has_init
        else None
    )
    states_cuda = tuple(torch.randn(4, C, 3, dtype=torch.bfloat16, device="cuda") for _ in range(3))
    states_ref = tuple(s.clone() for s in states_cuda)

    out_slab = torch.empty(3, total, C, dtype=torch.bfloat16, device="cuda")
    outs_cuda = kda_cuda_mod.kda_qkv_conv1d_v2_cuda(
        (q, k, v),
        (out_slab[0], out_slab[1], out_slab[2]),
        weights,
        biases,
        states_cuda,
        cu,
        slots,
        init,
        pad_slot_id=-1,
    )

    # Pure PyTorch FP32 reference for each sequence and branch.
    cu_list = cu.tolist()
    slots_list = slots.tolist()
    init_list = init.tolist() if init is not None else [False] * len(slots_list)
    for b_idx, (src, w, b, st_ref, out_got, st_got) in enumerate(
        zip((q, k, v), weights, biases, states_ref, outs_cuda, states_cuda)
    ):
        ref_out = torch.empty_like(out_got)
        wf = w.float()
        bf = b.float() if b is not None else torch.zeros(C, dtype=torch.float32, device="cuda")
        for seq_i, (s0, s1) in enumerate(zip(cu_list[:-1], cu_list[1:])):
            slot = slots_list[seq_i]
            x_seq = src[s0:s1]
            if slot == -1:
                ref_out[s0:s1] = x_seq
                continue
            if init_list[seq_i]:
                hist = st_ref[slot].transpose(0, 1)  # [3, C]
            else:
                hist = torch.zeros(3, C, dtype=torch.bfloat16, device="cuda")
            cat = torch.cat([hist, x_seq], dim=0).float()
            acc = (
                cat[:-3] * wf[:, 0]
                + cat[1:-2] * wf[:, 1]
                + cat[2:-1] * wf[:, 2]
                + cat[3:] * wf[:, 3]
                + bf
            )
            ref_out[s0:s1] = (acc * torch.sigmoid(acc)).to(torch.bfloat16)
            st_ref[slot] = cat[-3:].to(torch.bfloat16).transpose(0, 1)
        torch.testing.assert_close(out_got, ref_out, rtol=1e-2, atol=2e-2)
        torch.testing.assert_close(st_got, st_ref, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("T,H,G", [(129, 7168, 32), (17, 137, 13)])
def test_cuda_compute_head_gates_bf16_parity(T, H, G):
    topk_mod = _load_topk_mod()
    if not topk_mod.has_compute_head_gates_bf16():
        pytest.skip("compute_head_gates_bf16 not built")
    torch.manual_seed(11)
    x = torch.randn(T, H, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(G, H, dtype=torch.float32, device="cuda") * 0.05
    scale = (G ** -0.5) * (128 ** -0.5)
    got = topk_mod.compute_head_gates_bf16_cuda(x, w, scale)
    ref = torch.nn.functional.linear(x.float(), w) * scale
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_quant_strided_q_and_weights_parity():
    topk_mod = _load_topk_mod()
    if not topk_mod.has_quant_strided_q_and_weights():
        pytest.skip("quant_strided_q_and_weights not built")
    from batchgen.ops.quantization.act_quant import act_quant

    torch.manual_seed(12)
    T, H = 64, 32
    qa_slab = torch.randn(T, 18432 + H * 128, dtype=torch.bfloat16, device="cuda")
    q_strided = qa_slab[:, 18432:].unflatten(-1, (H, 128))
    gates = torch.randn(T, H, dtype=torch.float32, device="cuda")

    q_fp8_out = torch.empty(T, H, 128, dtype=torch.float8_e4m3fn, device="cuda")
    w_out = torch.empty(T, H, dtype=torch.float32, device="cuda")
    topk_mod.quant_strided_q_and_weights_cuda(q_strided, gates, q_fp8_out, w_out)

    ref_q, ref_scale = act_quant(q_strided.contiguous())
    ref_w = (gates.unsqueeze(-1) * ref_scale).squeeze(-1)
    torch.testing.assert_close(w_out, ref_w, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(
        q_fp8_out.float(), ref_q.float(), rtol=1e-2, atol=1e-2
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_fast_topk_2048_row_starts_parity():
    topk_mod = _load_topk_mod()
    if not topk_mod.has_quant_strided_q_and_weights():
        pytest.skip("rebuilt _C_dsa_fast_topk not installed")
    torch.manual_seed(13)
    B, N = 8, 8192
    scores = torch.randn(B, N, dtype=torch.float32, device="cuda")
    lengths = torch.tensor(
        [1, 64, 2048, 2049, 4096, 8191, 8192, 5000], dtype=torch.int32, device="cuda"
    )
    row_starts = torch.tensor(
        [0, 10, 500, 1000, 4096, 8192, 16384, 32768], dtype=torch.int32, device="cuda"
    )
    out_fused = torch.empty(B, 2048, dtype=torch.int32, device="cuda")
    out_base = torch.empty(B, 2048, dtype=torch.int32, device="cuda")
    topk_mod.fast_topk_2048_out(scores, lengths, out_fused, row_starts=row_starts)
    topk_mod.fast_topk_2048_out(scores, lengths, out_base)
    expected = torch.where(out_base >= 0, out_base + row_starts.unsqueeze(-1), out_base)
    for r in range(B):
        assert torch.equal(out_fused[r].sort().values, expected[r].sort().values)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_unpack_meta_wire_parity():
    topk_mod = _load_topk_mod()
    if not topk_mod.has_unpack_meta_wire():
        pytest.skip("unpack_meta_wire not built")
    torch.manual_seed(14)
    tp, count, latent, k = 8, 256, 3584, 8
    w_sf = latent // 32
    row_bytes = 8 * k + w_sf
    meta_wire = torch.randint(0, 256, (tp * count, row_bytes), dtype=torch.uint8, device="cuda")
    ref_sf, ref_ids, ref_w = StreamedSP8MXFP4MoELayer._meta_wire_views(
        meta_wire, count, latent, k
    )
    sf_out = torch.empty_like(ref_sf)
    ids_out = torch.empty_like(ref_ids)
    w_out = torch.empty_like(ref_w)
    topk_mod.unpack_meta_wire_cuda(meta_wire, count, sf_out, ids_out, w_out)
    assert torch.equal(sf_out, ref_sf)
    assert torch.equal(ids_out, ref_ids)
    assert torch.equal(w_out.view(torch.int32), ref_w.view(torch.int32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_prefill_absorb_and_sigmoid_mul_parity():
    topk_mod = _load_topk_mod()
    if not (
        topk_mod.has_prefill_absorb_helpers() and topk_mod.has_fused_sigmoid_mul_bf16()
    ):
        pytest.skip("prefill absorb / sigmoid_mul helpers not built")
    torch.manual_seed(15)
    T, H, H_pad, D, lora, rope = 64, 96, 128, 128, 512, 64

    qa_slab = torch.randn(T, H * (D + rope) + 4096, dtype=torch.bfloat16, device="cuda")
    q = qa_slab[:, : H * (D + rope)].unflatten(-1, (H, D + rope))
    q_nope, q_pe = q.split([D, rope], dim=-1)

    hm = torch.empty(H, T, D, dtype=torch.bfloat16, device="cuda")
    topk_mod.transpose_bf16_thd_to_htd_cuda(q_nope, hm)
    assert torch.equal(hm, q_nope.transpose(0, 1).contiguous())

    back = torch.empty(T, H, D, dtype=torch.bfloat16, device="cuda")
    topk_mod.transpose_bf16_htd_to_thd_cuda(hm, back)
    assert torch.equal(back, q_nope.contiguous())

    q_abs = torch.randn(H, T, lora, dtype=torch.bfloat16, device="cuda")
    q_tile = torch.zeros(T, H_pad, lora + rope, dtype=torch.bfloat16, device="cuda")
    topk_mod.pack_q_absorb_rope_cuda(q_abs, q_pe, q_tile)
    assert torch.equal(q_tile[:, :H, :lora], q_abs.transpose(0, 1).contiguous())
    assert torch.equal(q_tile[:, :H, lora:], q_pe.contiguous())
    assert torch.equal(q_tile[:, H:, :], torch.zeros_like(q_tile[:, H:, :]))

    front_slab = torch.randn(T, 2112 + H * D, dtype=torch.bfloat16, device="cuda")
    gate_2d = front_slab[:, 2112:]
    out_2d = torch.empty(T, H * D, dtype=torch.bfloat16, device="cuda")
    topk_mod.transpose_sigmoid_mul_bf16_cuda(hm, gate_2d, out_2d)
    ref = (
        hm.transpose(0, 1).reshape(T, H * D).float() * gate_2d.float().sigmoid()
    ).to(torch.bfloat16)
    torch.testing.assert_close(out_2d, ref, rtol=1e-2, atol=2e-2)

    x_in = hm.transpose(0, 1).reshape(T, H * D).contiguous()
    x_inplace = x_in.clone()
    topk_mod.fused_sigmoid_mul_bf16_cuda(x_inplace, gate_2d, x_inplace)
    torch.testing.assert_close(x_inplace, ref, rtol=1e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("k", [4, 8, 16])
def test_cuda_gate_sigmoid_topk_mxfp8_bf16_parity(k):
    from batchgen_kernels.moe import routing as routing_mod

    if not hasattr(routing_mod, "gate_sigmoid_topk_mxfp8_bf16_cuda"):
        pytest.skip("gate_sigmoid_topk_mxfp8_bf16_cuda not available")
    torch.manual_seed(16 + k)
    N, E, L = 64, 896, 3584
    slab = torch.randn(N, E + L, dtype=torch.bfloat16, device="cuda")
    router_logits = slab[:, :E]
    corr = torch.randn(E, dtype=torch.float32, device="cuda") * 0.05
    q_out = torch.empty(N, L, dtype=torch.float8_e4m3fn, device="cuda")
    sf_out = torch.empty(N, L // 32, dtype=torch.uint8, device="cuda")
    ids_out = torch.empty(N, k, dtype=torch.int32, device="cuda")
    w_out = torch.empty(N, k, dtype=torch.float32, device="cuda")

    routing_mod.gate_sigmoid_topk_mxfp8_bf16_cuda(
        router_logits, corr, k, 2.5, ids_out, w_out,
        torch.empty(0, dtype=torch.int32, device="cuda"),
        q_out, sf_out, E, torch.empty(0, dtype=torch.bfloat16, device="cuda"),
    )

    raw = torch.sigmoid(router_logits.float())
    biased = raw + corr.unsqueeze(0)
    _, ref_ids = torch.topk(biased, k, dim=-1, largest=True, sorted=True)
    ref_raw = raw.gather(-1, ref_ids)
    ref_w = ref_raw / (ref_raw.sum(dim=-1, keepdim=True) + 1e-20) * 2.5
    assert torch.equal(ids_out.long(), ref_ids)
    torch.testing.assert_close(w_out, ref_w, rtol=1e-4, atol=1e-4)
