# ---------------------------------------------------------------------------- #
#  BatchGen — GLM-5                                                            #
#  Copyright (c) 2025-2026 BatchGen Team                                       #
#  Licensed under the Apache License, Version 2.0                              #
# ---------------------------------------------------------------------------- #
"""REMOTE-ONLY GPU gate for the production attention RMSNorm kernels.

Run on a GPU machine (a single device is enough), never on the dev box:

    pytest tests/gpu/test_attention_rmsnorm.py -q -rA

Set ``BATCHGEN_RMSNORM_GPU_STAGE=1`` to make the run fail closed instead of
skipping when no CUDA device is visible.

What the CPU contracts cannot see, and this file pins:

  A  The BF16 hidden-size-6144 vector specialization against an FP32 oracle
     across many row counts, including odd and non-warp-multiple ones.
  B  Specialization-versus-scalar-fallback agreement at the SAME width.  The
     two paths are selected by 16B pointer alignment, so cloning an unaligned
     tensor into fresh allocator storage is what flips the dispatch while the
     BF16 bits stay identical.  The residual writeback must be *bitwise*
     equal; the normalized output is gated numerically because the two paths
     reduce 6144 values in a different order (768-thread ``fmaf`` tree versus
     256-thread strided adds), so ``inv_rms`` may differ in its last bits.
  C  The fused add's rounding semantics: ``inv_rms`` comes from the unrounded
     FP32 ``residual + hidden`` sum, while the normalized numerator is that
     sum *after* rounding to BF16 -- the value stored back into ``residual``.
     This is the contract the specialization had to be corrected to preserve.
  D  Dispatch containment: a non-6144 width and a non-BF16 dtype must take the
     generic kernel.  Both axes of the dispatch condition are exercised so the
     specialization cannot leak onto other models' geometries.
  E  ``num_valid_tokens`` padding-row skipping and CUDA-graph capture/replay,
     including a device-resident valid-token count mutated between replays.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable

import pytest
import torch


STAGE_ENV = "BATCHGEN_RMSNORM_GPU_STAGE"
EPS = 1e-5
ATOL = 1e-5
RTOL = 1.6e-2
MAX_ABS = 0.03125
MIN_COSINE = 0.9999
MAX_GATE_FAIL_FRACTION = 1e-4
HIDDEN = 6144

if os.environ.get(STAGE_ENV) == "1" and not torch.cuda.is_available():
    raise RuntimeError(f"{STAGE_ENV}=1 requires a visible CUDA device")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="staged attention RMSNorm CUDA test"
)


@pytest.fixture(scope="module")
def ops() -> tuple[Callable, Callable]:
    pytest.importorskip("batchgen_kernels")
    from batchgen.ops.attention.fused_kernels import cuda_add_rmsnorm, cuda_rmsnorm
    from batchgen.ops.attention.fused_kernels.ops import (
        preload_fused_attention_kernels,
    )

    preload_fused_attention_kernels()
    return cuda_rmsnorm, cuda_add_rmsnorm


def _inputs(
    batch: int,
    hidden: int = HIDDEN,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 20260824,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed + batch + hidden)
    x = (torch.randn((batch, hidden), device="cuda", generator=generator) * 0.1).to(dtype)
    residual = (
        torch.randn((batch, hidden), device="cuda", generator=generator) * 0.1
    ).to(dtype)
    hidden_input = (
        torch.randn((batch, hidden), device="cuda", generator=generator) * 0.1
    ).to(dtype)
    weight = (
        1.0 + torch.randn((hidden,), device="cuda", generator=generator) * 0.02
    ).to(dtype)
    return x, residual, hidden_input, weight


def _fp32_rmsnorm(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    value_fp32 = value.float()
    inv_rms = torch.rsqrt(value_fp32.square().mean(dim=-1, keepdim=True) + EPS)
    return value_fp32 * inv_rms * weight.float()


def _add_rmsnorm_reference(
    residual: torch.Tensor,
    hidden_input: torch.Tensor,
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mixed-precision reference for the fused add + RMSNorm kernels.

    ``inv_rms`` is derived from the unrounded float ``residual + hidden`` sum,
    while the normalized numerator is that sum after rounding to the residual
    dtype -- the value the kernels store back into ``residual``.

    Returns ``(residual_reference, output_reference)``.
    """
    unrounded_sum = residual.float() + hidden_input.float()
    rounded_sum = unrounded_sum.to(residual.dtype)
    inv_rms = torch.rsqrt(unrounded_sum.square().mean(dim=-1, keepdim=True) + EPS)
    return rounded_sum, rounded_sum.float() * inv_rms * weight.float()


def _assert_numeric(actual: torch.Tensor, reference: torch.Tensor) -> None:
    actual_fp32 = actual.float()
    error = (actual_fp32 - reference).abs()
    max_abs = float(error.max().item())
    cosine = float(
        torch.nn.functional.cosine_similarity(
            actual_fp32.reshape(-1), reference.reshape(-1), dim=0
        ).item()
    )
    failed = error > (ATOL + RTOL * reference.abs())
    fail_count = int(failed.sum().item())
    fail_fraction = fail_count / reference.numel()
    assert max_abs <= MAX_ABS, f"max_abs={max_abs}"
    assert cosine >= MIN_COSINE, f"cosine={cosine}"
    assert fail_fraction < MAX_GATE_FAIL_FRACTION, (
        f"tolerance-gate failures={fail_count}/{reference.numel()} "
        f"({fail_fraction:.6e})"
    )


def _assert_add_result(
    output: torch.Tensor,
    returned_residual: torch.Tensor,
    residual_input: torch.Tensor,
    residual_reference: torch.Tensor,
    output_reference: torch.Tensor,
) -> None:
    _assert_numeric(output, output_reference)
    assert returned_residual.data_ptr() == residual_input.data_ptr()
    assert torch.equal(residual_input, residual_reference)
    assert torch.equal(returned_residual, residual_reference)


@pytest.mark.parametrize(
    "batch",
    [1, 2, 3, 4, 7, 8, 11, 16, 32, 48, 61, 64, 128, 256, 512, 1024],
)
def test_bf16_6144_matches_fp32_oracle(batch: int, ops: tuple[Callable, Callable]) -> None:
    rmsnorm, add_rmsnorm = ops
    x, residual, hidden_input, weight = _inputs(batch)

    output = rmsnorm(x, weight, EPS)
    _assert_numeric(output, _fp32_rmsnorm(x, weight))

    residual_input = residual.clone()
    residual_reference, output_reference = _add_rmsnorm_reference(
        residual, hidden_input, weight
    )
    add_output, returned_residual = add_rmsnorm(
        residual_input, hidden_input, weight, EPS
    )
    _assert_add_result(
        add_output,
        returned_residual,
        residual_input,
        residual_reference,
        output_reference,
    )


def test_num_valid_tokens_preserves_residual_padding(
    ops: tuple[Callable, Callable],
) -> None:
    rmsnorm, add_rmsnorm = ops
    batch, valid_rows = 7, 3
    x, residual, hidden_input, weight = _inputs(batch, seed=20260825)
    num_valid = torch.tensor([valid_rows], device="cuda", dtype=torch.int32)

    output = rmsnorm(x, weight, EPS, num_valid)
    _assert_numeric(output[:valid_rows], _fp32_rmsnorm(x[:valid_rows], weight))

    residual_input = residual.clone()
    residual_padding = residual_input[valid_rows:].clone()
    residual_reference, output_reference = _add_rmsnorm_reference(
        residual[:valid_rows], hidden_input[:valid_rows], weight
    )
    add_output, returned_residual = add_rmsnorm(
        residual_input, hidden_input, weight, EPS, num_valid
    )

    _assert_numeric(add_output[:valid_rows], output_reference)
    assert returned_residual.data_ptr() == residual_input.data_ptr()
    assert torch.equal(residual_input[:valid_rows], residual_reference)
    assert torch.equal(returned_residual[:valid_rows], residual_reference)
    assert torch.equal(residual_input[valid_rows:], residual_padding)
    assert torch.equal(returned_residual[valid_rows:], residual_padding)
    # Invalid output rows intentionally remain unchecked: empty_like leaves them unspecified.


def _capture(call: Callable[[], object]) -> tuple[torch.cuda.CUDAGraph, object]:
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    capture_stream = torch.cuda.Stream()
    with torch.cuda.graph(graph, stream=capture_stream):
        assert torch.cuda.is_current_stream_capturing()
        result = call()
    return graph, result


def test_cuda_graph_capture_and_replay(ops: tuple[Callable, Callable]) -> None:
    rmsnorm, add_rmsnorm = ops
    x, residual, hidden_input, weight = _inputs(7, seed=20260826)

    # Load the extension and populate allocator state before capture.
    rmsnorm(x, weight, EPS)
    add_rmsnorm(residual.clone(), hidden_input, weight, EPS)
    torch.cuda.synchronize()

    rms_graph, rms_output = _capture(lambda: rmsnorm(x, weight, EPS))
    rms_output.fill_(float("nan"))
    rms_graph.replay()
    torch.cuda.synchronize()
    _assert_numeric(rms_output, _fp32_rmsnorm(x, weight))

    residual_input = residual.clone()
    add_graph, add_result = _capture(
        lambda: add_rmsnorm(residual_input, hidden_input, weight, EPS)
    )
    add_output, returned_residual = add_result
    add_output.fill_(float("nan"))
    residual_input.copy_(residual)
    add_graph.replay()
    torch.cuda.synchronize()

    residual_reference, output_reference = _add_rmsnorm_reference(
        residual, hidden_input, weight
    )
    _assert_add_result(
        add_output,
        returned_residual,
        residual_input,
        residual_reference,
        output_reference,
    )


def test_cuda_graph_replay_honors_dynamic_num_valid_tokens(
    ops: tuple[Callable, Callable],
) -> None:
    rmsnorm, add_rmsnorm = ops
    batch, valid_rows = 7, 3
    x, residual, hidden_input, weight = _inputs(batch, seed=20260828)
    num_valid = torch.tensor([batch], device="cuda", dtype=torch.int32)

    # Warm extension and allocator state before capture.
    rmsnorm(x, weight, EPS, num_valid)
    add_rmsnorm(residual.clone(), hidden_input, weight, EPS, num_valid)
    torch.cuda.synchronize()

    rms_graph, rms_output = _capture(
        lambda: rmsnorm(x, weight, EPS, num_valid)
    )
    rms_output.fill_(float("nan"))
    num_valid.fill_(valid_rows)
    rms_graph.replay()
    torch.cuda.synchronize()
    _assert_numeric(
        rms_output[:valid_rows],
        _fp32_rmsnorm(x[:valid_rows], weight),
    )
    assert torch.isnan(rms_output[valid_rows:].float()).all()

    num_valid.fill_(batch)
    residual_input = residual.clone()
    add_graph, add_result = _capture(
        lambda: add_rmsnorm(
            residual_input,
            hidden_input,
            weight,
            EPS,
            num_valid,
        )
    )
    add_output, returned_residual = add_result
    residual_input.copy_(residual)
    residual_padding = residual_input[valid_rows:].clone()
    add_output.fill_(float("nan"))
    num_valid.fill_(valid_rows)
    add_graph.replay()
    torch.cuda.synchronize()

    residual_reference, output_reference = _add_rmsnorm_reference(
        residual[:valid_rows], hidden_input[:valid_rows], weight
    )
    _assert_numeric(add_output[:valid_rows], output_reference)
    assert returned_residual.data_ptr() == residual_input.data_ptr()
    assert torch.equal(residual_input[:valid_rows], residual_reference)
    assert torch.equal(residual_input[valid_rows:], residual_padding)
    assert torch.isnan(add_output[valid_rows:].float()).all()


@pytest.mark.parametrize(
    ("dtype", "hidden"),
    [
        # Non-6144 width: BF16 must still take the generic kernel.
        (torch.bfloat16, 4096),
        (torch.bfloat16, 5120),
        (torch.bfloat16, 8192),
        # Width 6144 but non-BF16 dtype: the other half of the dispatch guard.
        (torch.float16, HIDDEN),
        (torch.float32, HIDDEN),
    ],
)
def test_scalar_fallbacks_match_fp32_oracle(
    dtype: torch.dtype,
    hidden: int,
    ops: tuple[Callable, Callable],
) -> None:
    """Dispatch containment: only BF16 *and* width 6144 may specialize."""
    rmsnorm, add_rmsnorm = ops
    x, residual, hidden_input, weight = _inputs(3, hidden, dtype, seed=20260827)

    output = rmsnorm(x, weight, EPS)
    _assert_numeric(output, _fp32_rmsnorm(x, weight))

    residual_input = residual.clone()
    residual_reference, output_reference = _add_rmsnorm_reference(
        residual, hidden_input, weight
    )
    add_output, returned_residual = add_rmsnorm(
        residual_input, hidden_input, weight, EPS
    )
    _assert_add_result(
        add_output,
        returned_residual,
        residual_input,
        residual_reference,
        output_reference,
    )


def _unaligned_random(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    elements = math.prod(shape)
    storage = (torch.randn(elements + 1, device="cuda", generator=generator) * 0.1).to(
        torch.bfloat16
    )
    tensor = storage[1:].view(shape)
    assert tensor.is_contiguous()
    assert tensor.data_ptr() % 16 != 0
    return tensor


def test_unaligned_bf16_6144_falls_back_safely(
    ops: tuple[Callable, Callable],
) -> None:
    rmsnorm, add_rmsnorm = ops
    batch = 3
    x = _unaligned_random((batch, HIDDEN), 1)
    residual = _unaligned_random((batch, HIDDEN), 2)
    hidden_input = _unaligned_random((batch, HIDDEN), 3)
    weight = _unaligned_random((HIDDEN,), 4)
    weight.add_(1.0)
    assert weight.data_ptr() % 16 != 0

    output = rmsnorm(x, weight, EPS)
    _assert_numeric(output, _fp32_rmsnorm(x, weight))

    residual_reference, output_reference = _add_rmsnorm_reference(
        residual, hidden_input, weight
    )
    add_output, returned_residual = add_rmsnorm(
        residual, hidden_input, weight, EPS
    )
    _assert_add_result(
        add_output,
        returned_residual,
        residual,
        residual_reference,
        output_reference,
    )


@pytest.mark.parametrize("batch", [1, 3, 7, 11, 31, 61, 127])
def test_aligned_specialization_matches_unaligned_fallback(
    batch: int,
    ops: tuple[Callable, Callable],
) -> None:
    """Both BF16-6144 paths must agree on value-identical inputs.

    Odd / non-warp-multiple row counts are the interesting ones: the two paths
    use different block shapes (768 versus 256 threads), so a row-indexing or
    tail-handling mistake in the specialization shows up here.

    The fused residual writeback is compared bitwise -- that is the rounding
    contract the specialization must preserve.  The normalized outputs are
    compared through the numeric gate because the two paths sum 6144 values in
    a different order, so ``inv_rms`` is not required to be bit-identical.
    """
    rmsnorm, add_rmsnorm = ops
    unaligned_x = _unaligned_random((batch, HIDDEN), 11 + batch)
    unaligned_residual = _unaligned_random((batch, HIDDEN), 12 + batch)
    unaligned_hidden = _unaligned_random((batch, HIDDEN), 13 + batch)
    unaligned_weight = _unaligned_random((HIDDEN,), 14 + batch)
    unaligned_weight.add_(1.0)

    # Cloning into fresh allocator storage yields the 16B-aligned pointers that
    # select the vector specialization, with bitwise-identical BF16 values.
    aligned_x = unaligned_x.clone()
    aligned_residual = unaligned_residual.clone()
    aligned_hidden = unaligned_hidden.clone()
    aligned_weight = unaligned_weight.clone()
    for tensor in (aligned_x, aligned_residual, aligned_hidden, aligned_weight):
        assert tensor.data_ptr() % 16 == 0
    assert torch.equal(aligned_x, unaligned_x)
    assert torch.equal(aligned_residual, unaligned_residual)
    assert torch.equal(aligned_hidden, unaligned_hidden)
    assert torch.equal(aligned_weight, unaligned_weight)

    aligned_norm = rmsnorm(aligned_x, aligned_weight, EPS)
    unaligned_norm = rmsnorm(unaligned_x, unaligned_weight, EPS)
    _assert_numeric(aligned_norm, unaligned_norm.float())

    aligned_out, aligned_returned = add_rmsnorm(
        aligned_residual, aligned_hidden, aligned_weight, EPS
    )
    unaligned_out, unaligned_returned = add_rmsnorm(
        unaligned_residual, unaligned_hidden, unaligned_weight, EPS
    )
    # The residual writeback is a plain BF16-rounded sum on both paths.
    assert torch.equal(aligned_returned, unaligned_returned)
    _assert_numeric(aligned_out, unaligned_out.float())


def test_fused_add_uses_bf16_rounded_numerator(
    ops: tuple[Callable, Callable],
) -> None:
    """Pin the fused numerator rounding independently of broad numeric gates."""
    _, add_rmsnorm = ops

    # Both inputs are exactly representable in BF16, but their FP32 sum is the
    # midpoint between adjacent BF16 values around 1.0. Round-to-nearest-even
    # therefore stores 1.0 in the residual. Normalizing that rounded numerator
    # yields 0.99609375 in BF16; normalizing the unrounded 1.00390625 yields 1.0.
    residual = torch.full((1, HIDDEN), 1.0, device="cuda", dtype=torch.bfloat16)
    hidden_input = torch.full(
        (1, HIDDEN), 2.0**-8, device="cuda", dtype=torch.bfloat16
    )
    weight = torch.ones((HIDDEN,), device="cuda", dtype=torch.bfloat16)
    for tensor in (residual, hidden_input, weight):
        assert tensor.data_ptr() % 16 == 0

    unrounded_sum = torch.tensor(1.0 + 2.0**-8, device="cuda")
    inv_rms = torch.rsqrt(unrounded_sum.square() + EPS)
    rounded_reference = inv_rms.to(torch.bfloat16)
    unrounded_reference = (unrounded_sum * inv_rms).to(torch.bfloat16)
    assert rounded_reference.item() != unrounded_reference.item()

    output, returned_residual = add_rmsnorm(
        residual, hidden_input, weight, EPS
    )
    assert torch.equal(returned_residual, torch.ones_like(returned_residual))
    assert torch.equal(output, rounded_reference.expand_as(output))


def test_fused_add_rounding_contract_holds_on_the_fallback_path(
    ops: tuple[Callable, Callable],
) -> None:
    """The same rounding contract, forced onto the scalar fallback.

    Pairing this with ``test_fused_add_uses_bf16_rounded_numerator`` is what
    makes the semantics claim two-sided: the specialized and generic kernels
    must land on the same BF16 value for the same constructed midpoint input.
    """
    _, add_rmsnorm = ops

    residual = _unaligned_random((1, HIDDEN), 21)
    residual.fill_(1.0)
    hidden_input = _unaligned_random((1, HIDDEN), 22)
    hidden_input.fill_(2.0**-8)
    weight = _unaligned_random((HIDDEN,), 23)
    weight.fill_(1.0)
    for tensor in (residual, hidden_input, weight):
        assert tensor.data_ptr() % 16 != 0

    unrounded_sum = torch.tensor(1.0 + 2.0**-8, device="cuda")
    inv_rms = torch.rsqrt(unrounded_sum.square() + EPS)
    rounded_reference = inv_rms.to(torch.bfloat16)

    output, returned_residual = add_rmsnorm(
        residual, hidden_input, weight, EPS
    )
    assert torch.equal(returned_residual, torch.ones_like(returned_residual))
    assert torch.equal(output, rounded_reference.expand_as(output))
