"""CPU coverage of verify writes and accepted-only host append boundaries."""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": "CPU contract tests for multi-token GPU writes and variable-count host append.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.kv_cache.gpu_paged_kv_manager",
        "batchgen.kv_cache.dual_kv_cache_coordinator",
        "batchgen.kv_cache.dual_host_kv_coordinator",
    ),
}

import __future__
import ast
import inspect
import logging
import textwrap
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import Mock

import pytest
import torch

from tests.unit.test_dual_kv_shared_pages import KV

ROOT = Path(__file__).resolve().parents[2]
Manager = KV.GPUPagedKVCacheManager
# The isolated loader removes its import entries after returning the module.
GPU_GLOBALS = Manager.update_layer_decode_tokens.__globals__


def _load_host_api():
    source = (ROOT / "batchgen/kv_cache/dual_host_kv_coordinator.py").read_text()
    names = {
        "_prepare_variable_count_append",
        "async_append_decode_kv_to_host_variable_count_batched_kernel",
        "DualAsyncKVTask", "DualHostKVCoordinator",
    }
    tree = ast.parse(source)
    tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
    ns = dict(torch=torch, Any=Any, Optional=Optional, dataclass=dataclass,
              logger=logging.getLogger(__name__))
    exec(compile(tree, "host_api", "exec", flags=__future__.annotations.compiler_flag), ns)
    return SimpleNamespace(**ns)



HOST = _load_host_api()


@pytest.fixture(autouse=True)
def no_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "_lazy_init", Mock(side_effect=AssertionError("GPU execution forbidden")))


def _manager(layout, batch=2):
    heads, dim, v_heads, dtype = {
        "gqa": (8, 64, 8, torch.bfloat16),
        "mla": (1, 576, 0, torch.bfloat16),
        "fp8": (1, 132, 0, torch.float8_e4m3fn),
    }[layout]
    config = KV.GPUPagedKVConfig(
        num_layers=2, num_pages=max(4, batch * 2), page_size_tokens=64,
        num_k_heads=heads, k_head_dim=dim, num_v_heads=v_heads,
        v_head_dim=64 if v_heads else 0, kv_dtype=dtype,
        logical_to_physical_layer=[-1, 1, 0],
    )
    manager = Manager(config=config, device="cpu")
    manager.initialize()
    manager._gpu_page_table_manager.gpu_table = torch.arange(batch * 2, dtype=torch.int32).view(batch, 2)
    manager._gpu_page_table_manager._slot_index_tensor = torch.arange(batch, dtype=torch.int32)
    manager._k_cache.view(torch.uint8).fill_(0xAB)
    if manager._v_cache is not None:
        manager._v_cache.view(torch.uint8).fill_(0xAB)
    return manager


def _inputs(layout, batch, width):
    heads, dim = (8, 64) if layout == "gqa" else (1, 128 if layout == "fp8" else 576)
    shape = (batch, width, heads, dim)
    k = (torch.arange(batch * width * heads * dim).remainder(19).reshape(shape) / 4).to(torch.bfloat16)
    v = k + 1 if layout == "gqa" else None
    scales = None
    if layout == "fp8":
        k = k.to(torch.float8_e4m3fn)
        scales = (torch.arange(batch * width, dtype=torch.float32) + 0.5).view(batch, width)
    return k, v, scales


def _copy_captured(call):
    """CPU interpretation of the existing kernel's address formula."""
    for i, (slot, pos) in enumerate(zip(call["slot_indices"].tolist(), call["token_indices"].tolist())):
        if slot < 0:
            continue
        page = int(call["page_table"][slot, pos // 64])
        for name in ("k", "v"):
            cache, tokens = call[f"{name}_cache"], call[f"{name}_tokens"]
            if tokens is not None:
                cache[page, pos % 64].view(-1).copy_(tokens[i])


@pytest.mark.parametrize("layout", ["gqa", "mla", "fp8"])
@pytest.mark.parametrize("batch", [1, 8, 32, 128])
@pytest.mark.parametrize("width", [1, 2, 4, 16])
def test_flatten_mask_and_byte_exact_page_layout(monkeypatch, layout, batch, width):
    manager = _manager(layout, batch)
    k, v, scales = _inputs(layout, batch, width)
    slots = torch.arange(batch, dtype=torch.int64)
    if batch > 1:
        slots[-1] = -7
    starts = torch.full((batch,), 60 if width == 16 else 62, dtype=torch.int64)
    widths = torch.full((batch,), width, dtype=torch.int32)
    if batch > 1:
        widths[1] = max(0, width - 2)
        widths[2] = 0
    capture = Mock()
    monkeypatch.setitem(GPU_GLOBALS, "run_paged_kv_token_update_fused", capture)
    manager.update_layer_decode_tokens(k, v, 1, slots, starts, valid_token_widths=widths, scale_tensor=scales)
    capture.assert_called_once()
    call = capture.call_args.kwargs
    expected_slots = [int(slots[b]) if slots[b] >= 0 and s < widths[b] else -1
                      for b in range(batch) for s in range(width)]
    assert call["slot_indices"].tolist() == expected_slots
    assert call["token_indices"].tolist() == [int(start) + s for start in starts for s in range(width)]
    assert call["k_tokens"].shape == (batch * width, k.shape[2] * k.shape[3])
    assert call["page_table"] is manager._gpu_page_table_manager.gpu_table
    expected = manager._k_cache[1].view(torch.uint8).clone().reshape(-1)
    v_expected = None if v is None else manager._v_cache[1].view(torch.uint8).clone().reshape(-1)
    page_bytes = 64 * (132 if layout == "fp8" else k.shape[2] * k.shape[3] * 2)
    for b in range(batch):
        for s in range(width):
            if expected_slots[b * width + s] < 0:
                continue
            pos = int(starts[b]) + s
            page = b * 2 + pos // 64
            token_bytes = k[b, s].view(torch.uint8).reshape(-1)
            offset = page * page_bytes + pos % 64 * token_bytes.numel()
            expected[offset:offset + token_bytes.numel()] = token_bytes
            if scales is not None:
                offset = page * page_bytes + 64 * 128 + pos % 64 * 4
                expected[offset:offset + 4] = scales[b, s:s+1].view(torch.uint8)
            if v is not None:
                v_expected[offset:offset + token_bytes.numel()] = v[b, s].view(torch.uint8).reshape(-1)
    _copy_captured(call)
    assert torch.equal(manager._k_cache[1].view(torch.uint8).reshape(-1), expected)
    assert torch.all(manager._k_cache[0].view(torch.uint8) == 0xAB)
    if v is not None:
        assert torch.equal(manager._v_cache[1].view(torch.uint8).reshape(-1), v_expected)


@pytest.mark.parametrize("layout", ["gqa", "mla", "fp8"])
def test_preexpanded_indices_scalar_limit_and_no_host_sync(monkeypatch, layout):
    manager = _manager(layout)
    k, v, scales = _inputs(layout, 2, 4)
    slots = torch.tensor([0, 1], dtype=torch.int32)
    indices = torch.tensor([62, 63, 64, 65, 60, 61, 62, 63], dtype=torch.int64)
    capture = Mock()
    monkeypatch.setitem(GPU_GLOBALS, "run_paged_kv_token_update_fused", capture)
    forbidden = Mock(side_effect=AssertionError("host synchronization"))
    with monkeypatch.context() as patch:
        for name in ("item", "tolist", "cpu", "numpy", "__bool__", "__int__"):
            patch.setattr(torch.Tensor, name, forbidden)
        patch.setattr(torch.cuda, "synchronize", forbidden)
        manager.update_layer_decode_tokens(k, v, 1, slots, token_indices=indices,
                                          num_valid_tokens=torch.tensor(5), scale_tensor=scales)
    forbidden.assert_not_called()
    call = capture.call_args.kwargs
    assert call["slot_indices"].tolist() == [0, 0, 0, 0, 1, -1, -1, -1]
    assert torch.equal(call["token_indices"], indices)


@pytest.mark.parametrize("name", ["update_layer_decode_tokens", "_write_decode_tokens"])
def test_multi_token_source_has_no_host_sync(name):
    tree = ast.parse(textwrap.dedent(inspect.getsource(getattr(Manager, name))))
    calls = [ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)]
    assert not any(call.endswith((".item", ".tolist", ".synchronize", ".cpu", ".numpy")) for call in calls)
    assert not any(call in ("int", "bool", "float") for call in calls)
    assert not any("_write_token_range_to_cache_by_page_table" in call for call in calls)


@pytest.mark.parametrize("layout", ["gqa", "mla"])
@pytest.mark.parametrize("explicit_slots", [False, True])
def test_single_token_compatibility_and_microbatch(monkeypatch, layout, explicit_slots):
    manager = _manager(layout, 8)
    k, v, _ = _inputs(layout, 2, 1)
    capture = Mock()
    monkeypatch.setitem(GPU_GLOBALS, "run_paged_kv_token_update_fused", capture)
    lengths = torch.arange(8, dtype=torch.int32) + 60
    manager.update_layer_decode_new_token(k, v, lengths, 2, batch_slice=(2, 4),
                                         slot_indices=torch.tensor([5, 6]) if explicit_slots else None)
    call = capture.call_args.kwargs
    assert call["slot_indices"].tolist() == ([5, 6] if explicit_slots else [2, 3])
    assert call["token_indices"].tolist() == [62, 63]
    assert call["k_cache"].data_ptr() == manager._k_cache[0].data_ptr()
    assert torch.equal(call["k_tokens"], k.view(2, -1))
    with pytest.raises(ValueError, match="sequence dimension 1"):
        manager.update_layer_decode_new_token(k.expand(2, 4, *k.shape[2:]), v, lengths, 2)


@pytest.mark.parametrize("invalid,match", [
    ({"slot_indices": torch.tensor([0.0, 1.0])}, "int32/int64"),
    ({"slot_indices": torch.tensor([0])}, "shape"),
    ({"token_start_positions": None}, "exactly one"),
    ({"token_indices": torch.arange(8)}, "exactly one"),
    ({"valid_token_widths": torch.tensor([-1, 2])}, "valid_token_widths"),
    ({"valid_token_widths": torch.tensor([5, 2])}, "valid_token_widths"),
    ({"num_valid_tokens": torch.tensor(9)}, "num_valid_tokens"),
    ({"num_valid_tokens": torch.tensor(-1)}, "num_valid_tokens"),
    ({"num_valid_tokens": torch.tensor([1, 2])}, "one element"),
    ({"token_start_positions": torch.tensor([128, 60])}, "outside"),
    ({"slot_indices": torch.tensor([2, 1])}, "outside"),
])
def test_invalid_gpu_metadata_fails_before_dispatch(monkeypatch, invalid, match):
    manager = _manager("mla")
    k, v, _ = _inputs("mla", 2, 4)
    args = dict(k_tensor=k, v_tensor=v, layer_idx=1, slot_indices=torch.tensor([0, 1]),
                token_start_positions=torch.tensor([62, 62]))
    args.update(invalid)
    capture = Mock()
    monkeypatch.setitem(GPU_GLOBALS, "run_paged_kv_token_update_fused", capture)
    with pytest.raises((ValueError, RuntimeError), match=match):
        manager.update_layer_decode_tokens(**args)
    capture.assert_not_called()


@pytest.mark.parametrize("case", ["k_dtype", "v_dtype", "missing_v", "missing_scales", "scale_dtype", "scale_shape", "layer"])
def test_gpu_rejects_invalid_data_before_launch(monkeypatch, case):
    layout = "fp8" if "scale" in case else "gqa"
    manager = _manager(layout)
    k, v, scales = _inputs(layout, 2, 4)
    layer = 1
    if case == "k_dtype": k = k.to(torch.float16)
    if case == "v_dtype": v = v.to(torch.float16)
    if case == "missing_v": v = None
    if case == "missing_scales": scales = None
    if case == "scale_dtype": scales = scales.to(torch.bfloat16)
    if case == "scale_shape": scales = scales.reshape(-1)
    if case == "layer": layer = 0
    capture = Mock()
    monkeypatch.setitem(GPU_GLOBALS, "run_paged_kv_token_update_fused", capture)
    with pytest.raises((ValueError, RuntimeError, KeyError)):
        manager.update_layer_decode_tokens(k, v, layer, torch.tensor([0, 1]),
                                          torch.tensor([62, 62]), scale_tensor=scales)
    capture.assert_not_called()


def test_zero_width_masks_out_of_budget_indices(monkeypatch):
    manager = _manager("mla")
    k, v, _ = _inputs("mla", 2, 16)
    capture = Mock()
    monkeypatch.setitem(GPU_GLOBALS, "run_paged_kv_token_update_fused", capture)
    manager.update_layer_decode_tokens(k, v, 1, torch.tensor([0, -1]), torch.tensor([127, -99]),
                                      valid_token_widths=torch.tensor([1, 0]))
    assert capture.call_args.kwargs["slot_indices"].tolist() == [0] + [-1] * 31


def test_dual_dispatch_uses_independent_primary_and_aux_tables(monkeypatch):
    primary, aux = _manager("mla"), _manager("fp8")
    dual = KV.DualKVCacheCoordinator(primary, aux)
    capture = Mock()
    monkeypatch.setitem(GPU_GLOBALS, "run_paged_kv_token_update_fused", capture)
    args = dict(layer_idx=1, slot_indices=torch.tensor([0, -1]),
                token_start_positions=torch.tensor([62, 62]), valid_token_widths=torch.tensor([3, 4]))
    k, v, _ = _inputs("mla", 2, 4)
    dual.update_primary_decode_tokens(k, v, **args)
    k, _, scales = _inputs("fp8", 2, 4)
    dual.update_auxiliary_decode_tokens(k, scale_tensor=scales, **args)
    first, second = [call.kwargs for call in capture.call_args_list]
    assert first["page_table"] is primary._gpu_page_table_manager.gpu_table
    assert second["page_table"] is aux._gpu_page_table_manager.gpu_table
    assert second["v_tokens"].dtype == torch.uint8
    assert torch.equal(first["slot_indices"], second["slot_indices"])
    with pytest.raises(RuntimeError, match="explicit"):
        dual.update_layer_decode_tokens()


@pytest.mark.parametrize("layout", ["gqa", "mla", "fp8"])
@pytest.mark.parametrize("width", [1, 2, 4, 16])
def test_host_wrapper_passes_only_accepted_counts_and_scales(layout, width):
    k, v, scales = _inputs(layout, width + 1, width)
    entries = [(1, k, v)] if scales is None else [(1, k, v, scales)]
    view = Mock()
    counts = list(range(width + 1))
    starts = [62] * (width + 1)
    task = HOST.async_append_decode_kv_to_host_variable_count_batched_kernel(
        view, entries=entries, sequence_ids=list(range(width + 1)),
        raw_start_positions=starts, token_counts=counts,
    )
    view.async_append_decode_kv_to_host_variable_count_batched_kernel.assert_called_once_with(
        entries=entries, sequence_ids=list(range(width + 1)), raw_start_positions=starts, token_counts=counts,
    )
    assert task is view.async_append_decode_kv_to_host_variable_count_batched_kernel.return_value


def test_host_wrapper_allows_packed_mla_uint8_without_scales():
    view = Mock()
    k = torch.zeros((2, 6, 1, 656), dtype=torch.uint8)
    HOST.async_append_decode_kv_to_host_variable_count_batched_kernel(
        view, entries=[(0, k, None)], sequence_ids=[10, 11],
        raw_start_positions=[62, 64], token_counts=[4, 2],
    )
    view.async_append_decode_kv_to_host_variable_count_batched_kernel.assert_called_once()
    with pytest.raises(ValueError, match="primary K"):
        HOST.async_append_decode_kv_to_host_variable_count_batched_kernel(
            Mock(), entries=[(0, k, k)], sequence_ids=[10, 11],
            raw_start_positions=[62, 64], token_counts=[4, 2],
        )
    with pytest.raises(ValueError, match="primary K"):
        HOST.async_append_decode_kv_to_host_variable_count_batched_kernel(
            Mock(), entries=[(0, k.view(torch.float8_e4m3fn), None)], sequence_ids=[10, 11],
            raw_start_positions=[62, 64], token_counts=[4, 2],
        )


@pytest.mark.parametrize("counts,starts,match", [
    ([-1, 0], [62, 63], "non-negative"), ([5, 0], [62, 63], "in \\[0, S\\]"),
    ([0], [62, 63], "match"), ([1, 1], [62], "match"),
    ([1, 1], [-1, 62], "non-negative"), ([1.0, 1], [62, 63], "int64"),
    ([1, 1], [2**63 - 1, 62], "overflows"),
])
def test_host_wrapper_rejects_invalid_metadata(counts, starts, match):
    k, v, _ = _inputs("mla", 2, 4)
    view = Mock()
    with pytest.raises(ValueError, match=match):
        HOST.async_append_decode_kv_to_host_variable_count_batched_kernel(
            view, entries=[(1, k, v)], sequence_ids=[10, 11], raw_start_positions=starts, token_counts=counts,
        )
    view.async_append_decode_kv_to_host_variable_count_batched_kernel.assert_not_called()


def test_host_wrapper_rejects_device_metadata_and_missing_native_api():
    with pytest.raises(ValueError, match="CPU list"):
        HOST.async_append_decode_kv_to_host_variable_count_batched_kernel(
            Mock(), entries=[], sequence_ids=[], raw_start_positions=[], token_counts=torch.tensor([]),
        )
    with pytest.raises(AttributeError):
        HOST.async_append_decode_kv_to_host_variable_count_batched_kernel(
            object(), entries=[], sequence_ids=[], raw_start_positions=[], token_counts=[],
        )


def test_dual_host_validates_both_before_launch_and_drains_partial_failure():
    primary, aux = Mock(), Mock()
    dual = HOST.DualHostKVCoordinator(primary, aux)
    k, _, _ = _inputs("mla", 2, 4)
    q, _, scales = _inputs("fp8", 2, 4)
    args = dict(primary_entries=[(1, k, None)], auxiliary_entries=[(1, q, None, scales)],
                sequence_ids=[10, 11], raw_start_positions=[62, 60], token_counts=[0, 3])
    result = dual.async_append_decode_kv_to_host_variable_count_batched_kernel_dual(**args)
    assert result.primary_task is primary.async_append_decode_kv_to_host_variable_count_batched_kernel.return_value
    primary.reset_mock()
    with pytest.raises(ValueError, match="FP32"):
        dual.async_append_decode_kv_to_host_variable_count_batched_kernel_dual(
            **dict(args, auxiliary_entries=[(1, q, None, scales.to(torch.bfloat16))]))
    primary.async_append_decode_kv_to_host_variable_count_batched_kernel.assert_not_called()
    aux.async_append_decode_kv_to_host_variable_count_batched_kernel.side_effect = RuntimeError("aux launch failed")
    with pytest.raises(RuntimeError, match="partially applied"):
        dual.async_append_decode_kv_to_host_variable_count_batched_kernel_dual(**args)
    primary.async_append_decode_kv_to_host_variable_count_batched_kernel.return_value.wait.assert_called_once()
    with pytest.raises(RuntimeError, match="poisoned"):
        dual.async_append_decode_kv_to_host_variable_count_batched_kernel_dual(**args)


def test_native_batched_append_shares_descriptors_and_one_launch():
    source = (ROOT / "core/KV_Storage/host_paged_kv_worker_view.h").read_text()
    start = source.index("    KVAsyncTask AsyncAppendDecodeKVToHostBatchedKernel(")
    end = source.index("    // Direct host", start)
    body = source[start:end]
    assert body.count("return AsyncAppendDecodeKVToHostBatchedImpl(") == 2
    assert body.count("worker_detail::LaunchUvaPageCopyKernel(") == 1
    assert "ForEachPageChunk(geometry_.PageSizeTokens(), pages, start, count," in body
    assert body.index("if (count == 0)") < body.index("page_table_.Pages(sid)")
    assert "entries = std::move(entries)" in body
    assert "chunk.row * width + chunk.source_offset" in body
    assert "copy_sizes[index++]" in body
    assert "PrepareScaleTensor(" in body
    for header in ("swa_host_paged_kv_worker_view.h", "compressed_ratio_host_paged_kv_worker_view.h"):
        wrapper = (ROOT / "core/KV_Storage" / header).read_text()
        assert "AsyncAppendDecodeKVToHostVariableCountBatchedKernel(" in wrapper
        assert "variable-count batched append is not supported" in wrapper


def test_native_descriptor_emission_compiles_and_copies_accepted_bytes(tmp_path):
    """Execute the shipping C++ methods with CPU tensor/stream test doubles."""
    import shutil
    import subprocess

    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("C++ compiler required for native descriptor CPU harness")
    source = (ROOT / "core/KV_Storage/host_paged_kv_worker_view.h").read_text()
    start = source.index("    KVAsyncTask AsyncAppendDecodeKVToHostBatchedKernel(")
    end = source.index("    // Direct host", start)
    methods = source[start:end]
    start = source.index("    template <typename Fn>\n    static void ForEachPageChunk(")
    end = source.index("    template <typename Fn>\n    KVAsyncTask LaunchAsyncTask(", start)
    methods += source[start:end]
    harness = (Path(__file__).parent / "fixtures/multi_token_host_append.cpp").read_text()
    kernel = (ROOT / "core/KV_Storage/uva_copy_kernel.cu").read_text()
    kernel = kernel[kernel.index("__device__ void UvaPageCopyKernelImpl"):kernel.index("__global__ void UvaPageCopyKernel")]
    harness = harness.replace("// SOURCE_COPY_KERNEL", kernel.replace("__device__ ", ""))
    cpp = tmp_path / "native-append.cpp"
    cpp.write_text(harness.replace("    // SOURCE_METHODS", methods))
    binary = tmp_path / "native-append"
    build = subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", str(cpp), "-o", str(binary)],
                           capture_output=True, text=True, timeout=60)
    assert build.returncode == 0, build.stdout + build.stderr
    run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=10)
    assert run.returncode == 0, run.stdout + run.stderr


def test_finished_host_rows_need_no_unique_or_live_sequence_id():
    view = Mock()
    k, _, _ = _inputs("mla", 2, 4)
    HOST.async_append_decode_kv_to_host_variable_count_batched_kernel(
        view, entries=[(0, k, None)], sequence_ids=[-1, -1],
        raw_start_positions=[0, 0], token_counts=[0, 0],
    )
    view.async_append_decode_kv_to_host_variable_count_batched_kernel.assert_called_once()
    with pytest.raises(ValueError, match="unique"):
        HOST.async_append_decode_kv_to_host_variable_count_batched_kernel(
            view, entries=[(0, k, None)], sequence_ids=[11, 11],
            raw_start_positions=[0, 0], token_counts=[1, 1],
        )


def test_gpu_fp8_uint8_carrier_is_a_byte_view(monkeypatch):
    manager = _manager("fp8")
    k, _, scales = _inputs("fp8", 2, 4)
    carrier = k.view(torch.uint8)
    capture = Mock()
    monkeypatch.setitem(GPU_GLOBALS, "run_paged_kv_token_update_fused", capture)
    manager.update_layer_decode_tokens(carrier, None, 1, torch.tensor([0, 1]),
                                      torch.tensor([62, 62]), scale_tensor=scales)
    tokens = capture.call_args.kwargs["k_tokens"]
    assert tokens.data_ptr() == carrier.data_ptr()
    assert torch.equal(tokens, carrier.view(8, 128))


def test_legacy_single_token_rejects_page_split_without_scales(monkeypatch):
    manager = _manager("fp8")
    capture = Mock()
    monkeypatch.setitem(GPU_GLOBALS, "run_paged_kv_token_update_fused", capture)
    carrier = torch.empty((2, 1, 1, 132), dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="require scale_tensor"):
        manager.update_layer_decode_new_token(carrier, None, torch.tensor([62, 62]), 1)
    capture.assert_not_called()


def test_transformed_gpu_managers_reject_inherited_raw_ranges():
    source = (ROOT / "batchgen/kv_cache/position_mapped_gpu_paged_kv_manager.py").read_text()
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "update_layer_decode_tokens")
    ns = {}
    exec(compile(ast.Module(body=[method], type_ignores=[]), "position_mapped", "exec"), ns)
    for name in ("SWAGPUPagedKVCacheManager", "CompressedRatioGPUPagedKVCacheManager"):
        with pytest.raises(NotImplementedError, match="raw-to-storage"):
            ns["update_layer_decode_tokens"](SimpleNamespace(manager_name=name))
    for filename in ("swa_gpu_paged_kv_manager.py", "compressed_ratio_gpu_paged_kv_manager.py"):
        tree = ast.parse((ROOT / "batchgen/kv_cache" / filename).read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name.endswith("GPUPagedKVCacheManager"))
        assert [ast.unparse(base) for base in cls.bases] == ["PositionMappedGPUPagedKVCacheManager"]
        assert not any(isinstance(n, ast.FunctionDef) and n.name == "update_layer_decode_tokens" for n in cls.body)


@pytest.mark.parametrize("layout", ["gqa", "mla", "fp8"])
@pytest.mark.parametrize("expanded", [False, True])
@pytest.mark.parametrize("mask", ["widths", "count", "none"])
def test_prepared_write_plan_exact_dispatch(monkeypatch, layout, expanded, mask):
    manager = _manager(layout)
    k, v, scales = _inputs(layout, 2, 4)
    slots = torch.tensor([0, 1], dtype=torch.int32)
    starts = torch.tensor([62, 63], dtype=torch.int32)
    args = ({"token_indices": (starts[:, None] + torch.arange(4)).flatten()}
            if expanded else {"token_start_positions": starts})
    if mask == "widths":
        args["valid_token_widths"] = torch.tensor([0, 3], dtype=torch.int32)
    if mask == "count":
        args["num_valid_tokens"] = torch.tensor(5, dtype=torch.int64)
    kernel = Mock()
    monkeypatch.setitem(GPU_GLOBALS, "run_paged_kv_token_update_fused", kernel)
    manager.update_layer_decode_tokens(k, v, 1, slots, **args, scale_tensor=scales)
    original = kernel.call_args.kwargs
    plan = manager.prepare_decode_token_write_plan(slots, batch=2, width=4, **args)
    torch.testing.assert_close(plan.offsets, torch.arange(4), rtol=0, atol=0)
    manager.update_layer_decode_tokens(k, v, 1, slots, **args, scale_tensor=scales,
                                       prepared_write_plan=plan)
    for name, value in original.items():
        if isinstance(value, torch.Tensor):
            # Float8 equality is not implemented on CPU; compare carrier bytes.
            torch.testing.assert_close(kernel.call_args.kwargs[name].view(torch.uint8),
                                       value.view(torch.uint8), rtol=0, atol=0)
        else:
            assert kernel.call_args.kwargs[name] == value


@pytest.mark.parametrize("field", ["page_table", "slot_indices", "token_start_positions",
                                    "token_indices", "valid_token_widths", "num_valid_tokens"])
@pytest.mark.parametrize("mutation", ["inplace", "swap"])
def test_write_plan_cache_identity_and_version(monkeypatch, field, mutation):
    manager = _manager("mla")
    k, v, _ = _inputs("mla", 2, 4)
    args = {"slot_indices": torch.tensor([0, 1], dtype=torch.int32)}
    if field == "token_indices":
        args[field] = torch.arange(8, dtype=torch.int32)
    else:
        args["token_start_positions"] = torch.tensor([60, 62], dtype=torch.int32)
    if field == "num_valid_tokens":
        args[field] = torch.tensor(7, dtype=torch.int32)
    else:
        args["valid_token_widths"] = torch.tensor([4, 2], dtype=torch.int32)
    kernel = Mock()
    monkeypatch.setitem(GPU_GLOBALS, "run_paged_kv_token_update_fused", kernel)
    prepare = Mock(wraps=manager.prepare_decode_token_write_plan)
    monkeypatch.setattr(manager, "prepare_decode_token_write_plan", prepare)
    for layer in (1, 2, 1):
        manager.update_layer_decode_tokens(k, v, layer, **args)
    assert prepare.call_count == 1
    first = manager._cached_decode_write_plan
    tensor = manager._gpu_page_table_manager.gpu_table if field == "page_table" else args[field]
    if mutation == "inplace":
        tensor.add_(0)  # Same values still invalidate by _version.
    elif field == "page_table":
        manager._gpu_page_table_manager.gpu_table = tensor.clone()
    else:
        args[field] = tensor.clone()
    with pytest.raises(ValueError, match="prepared_write_plan"):
        manager.update_layer_decode_tokens(k, v, 1, **args, prepared_write_plan=first)
    manager.update_layer_decode_tokens(k, v, 1, **args)
    assert prepare.call_count == 2
    assert manager._cached_decode_write_plan is not first
    assert any(ref is tensor for ref in first.inputs)  # held references, never bare id()


def test_write_plan_capture_and_inference_guards(monkeypatch, caplog):
    manager = _manager("mla")
    k, v, _ = _inputs("mla", 2, 2)
    slots = torch.tensor([0, 1], dtype=torch.int32)
    starts = torch.tensor([1, 2], dtype=torch.int32)
    monkeypatch.setitem(GPU_GLOBALS, "run_paged_kv_token_update_fused", Mock())
    prepare = Mock(wraps=manager.prepare_decode_token_write_plan)
    monkeypatch.setattr(manager, "prepare_decode_token_write_plan", prepare)
    manager.update_layer_decode_tokens(k, v, 1, slots, starts)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    for _ in range(2):
        manager.update_layer_decode_tokens(k, v, 1, slots, starts)
        assert manager._cached_decode_write_plan is None
    assert prepare.call_count == 3
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    with torch.inference_mode():
        starts = starts.clone()
        manager.update_layer_decode_tokens(k, v, 1, slots, starts)
        starts.add_(1)
        manager.update_layer_decode_tokens(k, v, 1, slots, starts)
    assert prepare.call_count == 5 and manager._cached_decode_write_plan is None
    assert "without version counters" in caplog.text


@pytest.mark.parametrize("lifecycle", ["clear_page_table", "reset_allocations", "destroy", "free_pages"])
def test_write_plan_cache_dropped_on_lifecycle(monkeypatch, lifecycle):
    manager = _manager("mla")
    k, v, _ = _inputs("mla", 2, 2)
    monkeypatch.setitem(GPU_GLOBALS, "run_paged_kv_token_update_fused", Mock())
    manager.update_layer_decode_tokens(k, v, 1, torch.tensor([0, 1]), torch.tensor([0, 0]))
    assert manager._cached_decode_write_plan is not None
    if lifecycle == "free_pages":
        page = int(manager._free_pages.pop(1)[0])
        manager._gpu_page_refcounts[page] = 1
        manager._release_gpu_pages(torch.tensor([page]))
    else:
        getattr(manager, lifecycle)()
    assert manager._cached_decode_write_plan is None


@pytest.mark.parametrize("batch,width", [(-1, 2), (1, 0), (1, True)])
def test_prepare_write_plan_rejects_invalid_geometry(batch, width):
    with pytest.raises(ValueError, match="B >= 0 and S >= 1"):
        _manager("mla").prepare_decode_token_write_plan(torch.tensor([0]), torch.tensor([0]),
                                                       batch=batch, width=width)


def test_inference_mode_manager_metadata_still_cacheable(monkeypatch):
    manager = _manager("mla")
    monkeypatch.setitem(GPU_GLOBALS, "run_paged_kv_token_update_fused", Mock())
    with torch.inference_mode():
        # Exercise the actual page-table producer used during admission.
        state = SimpleNamespace(pages=torch.tensor([0, 1], dtype=torch.int32))
        table = manager._gpu_page_table_manager.rebuild([12], {12: state})
        slots = manager.page_table_slot_index_tensor
        assert not table.is_inference() and not slots.is_inference()
        with torch.inference_mode(False):
            starts = torch.tensor([2], dtype=torch.int32)
            widths = torch.tensor([2], dtype=torch.int32)
        k, v, _ = _inputs("mla", 1, 2)
        manager.update_layer_decode_tokens(k, v, 1, slots, starts, valid_token_widths=widths)
        first = manager._cached_decode_write_plan
        manager.update_layer_decode_tokens(k, v, 2, slots, starts, valid_token_widths=widths)
        assert first is not None and manager._cached_decode_write_plan is first


def test_unchanged_bounded_writer_reuses_primary_and_auxiliary_plans(monkeypatch):
    from batchgen.models.spec_verify_contexts import BoundedVerifyWriter
    primary, auxiliary = _manager("mla"), _manager("fp8")
    view = SimpleNamespace(
        plan=SimpleNamespace(batch_key=(0, 1)), draft_k=1,
        state=SimpleNamespace(cache_seqlens=torch.tensor([60, 62], dtype=torch.int32)),
        write_widths=torch.tensor([2, 1], dtype=torch.int32),
    )
    writer = BoundedVerifyWriter(view, primary, auxiliary, Mock())
    monkeypatch.setitem(GPU_GLOBALS, "run_paged_kv_token_update_fused", Mock())
    plans = []
    with torch.inference_mode():
        for manager, layout, count in ((primary, "mla", 78), (auxiliary, "fp8", 21)):
            prepare = Mock(wraps=manager.prepare_decode_token_write_plan)
            monkeypatch.setattr(manager, "prepare_decode_token_write_plan", prepare)
            k, _, scales = _inputs(layout, 2, 2)
            for _ in range(count):
                writer.write(1, k, scales=scales, auxiliary=layout == "fp8")
            assert prepare.call_count == 1
            plans.append(manager._cached_decode_write_plan)
    assert plans[0] is not None and plans[1] is not None and plans[0] is not plans[1]
