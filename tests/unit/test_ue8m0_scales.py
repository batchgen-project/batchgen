"""CPU-only tests for the torch-only UE8M0 scale helpers.

An autouse fixture forbids CUDA lazy initialization: every path under test,
including ``uses_ue8m0`` with mocked capabilities, must stay off the GPU.
Expected values come from semantic oracles (``ldexp``, ``nextafter``, FP8
round-trips), not from re-running the implementation's bit arithmetic.
"""

import pytest

torch = pytest.importorskip("torch")

from batchgen_kernels.ue8m0 import (  # noqa: E402
    ceil_to_ue8m0,
    uses_ue8m0,
    validate_ue8m0_scales,
)

_INF = torch.tensor(float("inf"))


@pytest.fixture(autouse=True)
def _forbid_cuda_init(monkeypatch):
    def _refuse(*_args, **_kwargs):
        raise AssertionError("CUDA initialization is forbidden in this CPU-only module")

    monkeypatch.setattr(torch.cuda, "_lazy_init", _refuse)


def _normal_powers_of_two():
    """All finite normal FP32 powers of two: 2**-126 .. 2**127."""
    return torch.ldexp(torch.ones(254), torch.arange(-126, 128))


def test_every_normal_power_of_two_is_a_fixed_point():
    powers = _normal_powers_of_two()
    out = ceil_to_ue8m0(powers)
    assert out.dtype == torch.float32
    assert torch.equal(out, powers)
    assert torch.all((out.view(torch.int32).to(torch.int64) & 0x807FFFFF) == 0)
    assert validate_ue8m0_scales(out, "powers") is None


def test_nextafter_neighbors_round_to_the_correct_power():
    powers = _normal_powers_of_two()
    # Just above 2**e must round to 2**(e+1) (exclude 2**127: its upper
    # neighbor exceeds the UE8M0 range and is covered by the invalid test).
    above = torch.nextafter(powers[:-1], _INF)
    assert torch.equal(ceil_to_ue8m0(above), powers[1:])
    # Just below 2**e must round back up to 2**e; for 2**-126 the lower
    # neighbor is subnormal and clamps to 2**-126 itself.
    below = torch.nextafter(powers, torch.tensor(0.0))
    assert torch.equal(ceil_to_ue8m0(below), powers)


def test_zeros_and_positive_subnormals_clamp_to_min_normal():
    smallest_subnormal = torch.ldexp(torch.tensor(1.0), torch.tensor(-149))
    largest_subnormal = torch.nextafter(torch.ldexp(torch.tensor(1.0), torch.tensor(-126)), torch.tensor(0.0))
    assert smallest_subnormal > 0 and largest_subnormal > 0  # really subnormal, not flushed
    x = torch.stack(
        [torch.tensor(0.0), torch.tensor(-0.0), smallest_subnormal, largest_subnormal]
    )
    expected = torch.full((4,), 2.0 ** -126)
    assert torch.equal(ceil_to_ue8m0(x), expected)


def test_invalid_values_raise():
    above_max = torch.nextafter(torch.tensor(2.0 ** 127), _INF)
    bad_inputs = [
        torch.tensor([float("inf")]),
        torch.tensor([float("-inf")]),
        torch.tensor([float("nan")]),
        torch.tensor([-1.0]),
        torch.tensor([-2.0 ** -149]),  # negative subnormal is still negative nonzero
        above_max.reshape(1),
        torch.tensor([torch.finfo(torch.float32).max]),
    ]
    for bad in bad_inputs:
        with pytest.raises(RuntimeError):
            ceil_to_ue8m0(bad)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float16, torch.bfloat16, torch.int32])
def test_non_float32_dtype_is_rejected(dtype):
    with pytest.raises(TypeError):
        ceil_to_ue8m0(torch.ones(3, dtype=dtype))
    with pytest.raises(TypeError):
        validate_ue8m0_scales(torch.ones(3, dtype=dtype), "scales")


def test_shape_preserved_and_input_untouched_for_noncontiguous_views():
    exponents = torch.arange(24).reshape(4, 6) - 12
    base = torch.ldexp(torch.full((4, 6), 1.25), exponents)
    snapshot = base.clone()
    view = base.t()  # non-contiguous (6, 4)
    out = ceil_to_ue8m0(view)
    assert out.shape == view.shape
    # 1.25 * 2**e has a nonzero mantissa, so it must ceil to 2**(e+1).
    expected = torch.ldexp(torch.ones(4, 6), exponents + 1).t()
    assert torch.equal(out, expected)
    assert torch.equal(base, snapshot)


def test_validate_rejects_non_ue8m0_values():
    bad_inputs = [
        torch.tensor([3.0]),  # nonzero mantissa
        torch.tensor([0.75]),
        torch.tensor([-2.0]),  # power of two, wrong sign
        torch.tensor([0.0]),
        torch.ldexp(torch.tensor(1.0), torch.tensor(-130)),  # subnormal power
        torch.tensor([float("inf")]),
        torch.tensor([float("nan")]),
    ]
    for bad in bad_inputs:
        with pytest.raises(RuntimeError):
            validate_ue8m0_scales(bad.reshape(1), "scales")


def test_rounded_scale_requires_requantization_not_scale_substitution():
    """Rounding a scale to UE8M0 is only valid if the payload is re-quantized.

    Re-quantizing against the rounded scale reconstructs within the E4M3
    budget (3 mantissa bits -> half-ulp relative error 2**-4 for normal
    values); keeping codes quantized under the original scale and merely
    substituting the rounded scale does not. No exact recovery of the
    original values is claimed anywhere — only the quantization bound.
    """
    # Values chosen so x / scale stays inside the E4M3 normal range (max 448)
    # for BOTH scales, keeping the casts free of overflow behavior.
    x = torch.tensor([1.5, 3.25, 40.0, 100.0, 250.0, 400.0])
    original_scale = torch.tensor([0.9])  # arbitrary checkpoint-style scale
    rounded_scale = ceil_to_ue8m0(original_scale)
    assert torch.equal(rounded_scale, torch.tensor([1.0]))

    quant_budget = x.abs() * 2.0 ** -4

    q = (x / rounded_scale).to(torch.float8_e4m3fn)
    recon = q.to(torch.float32) * rounded_scale
    assert torch.all((recon - x).abs() <= quant_budget)

    q_old = (x / original_scale).to(torch.float8_e4m3fn)
    recon_wrong = q_old.to(torch.float32) * rounded_scale
    assert torch.any((recon_wrong - x).abs() > quant_budget)


def test_uses_ue8m0_cpu_returns_false_without_cuda():
    # The autouse fixture makes any CUDA initialization raise, so passing
    # here proves the CPU path never touches CUDA.
    assert uses_ue8m0(torch.device("cpu")) is False
    assert uses_ue8m0("cpu") is False


@pytest.mark.parametrize(
    "capability, expected",
    [
        ((8, 0), False),
        ((8, 9), False),
        ((9, 0), False),  # SM90: legacy FP32 scales
        ((10, 0), True),  # SM100
        ((10, 3), True),  # SM103
        ((12, 0), True),  # SM120
    ],
)
def test_uses_ue8m0_known_cuda_architectures(monkeypatch, capability, expected):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    assert uses_ue8m0("cuda") is expected


@pytest.mark.parametrize("capability", [(7, 0), (11, 0), (13, 0)])
def test_uses_ue8m0_unknown_cuda_architecture_raises(monkeypatch, capability):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    with pytest.raises(RuntimeError):
        uses_ue8m0("cuda")


def test_uses_ue8m0_non_cpu_non_cuda_device_raises():
    with pytest.raises(RuntimeError):
        uses_ue8m0("meta")
