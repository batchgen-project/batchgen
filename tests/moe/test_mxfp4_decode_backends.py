"""CPU ABI and numerical contract checks for the FlashInfer 0.7.3 decode adapters."""

from __future__ import annotations

import importlib
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from ._loader import load_moe_modules

load_moe_modules()
backends = importlib.import_module("batchgen.ops.moe.mxfp4_decode_backends")


@pytest.fixture
def fi(monkeypatch):
    package = ModuleType("flashinfer")
    package.__version__ = "0.7.3"
    module = ModuleType("flashinfer.fused_moe")
    enums = ModuleType("flashinfer.tllm_enums")
    enums.ActivationType = SimpleNamespace(Situ=SimpleNamespace(value=10))
    module.prims_ts_fp4_block_scale_routed_moe = Mock(
        side_effect=lambda **kw: [kw["output"].fill_(7)]
    )
    module.cute_dsl_fused_moe_mxfp8_mxfp4 = Mock()
    for mod in (package, module, enums):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    return module


@pytest.fixture
def blocks():
    return tuple(
        torch.zeros(shape, dtype=torch.uint8)
        for shape in (
            (2, 512, 64),
            (2, 512 * 4),
            (2, 128, 128),
            (2, 128 * 8),
        )
    )


@pytest.fixture
def inputs():
    return [
        torch.empty(3, 128, dtype=torch.float8_e4m3fn),
        torch.full((3, 4), 127, dtype=torch.uint8),
        torch.tensor([[1, 0], [2, -1], [-1, -1]], dtype=torch.int32),
        torch.tensor(
            [[0.25, 0.75], [1.0, 0.0], [0.0, 0.0]], dtype=torch.float32
        ),
        torch.empty(3, 128, dtype=torch.bfloat16),
    ]


@pytest.fixture
def make_runner(fi, blocks, monkeypatch):
    # Only bypass the hardware check for a mocked CPU launch.
    monkeypatch.setattr(backends, "_check_device", lambda device: None)

    def build(weights=blocks, **kwargs):
        return backends.PrimsTsFp4RoutedRunner(
            *weights, **(dict(num_experts=4, expert_start=1, top_k=2) | kwargs)
        )

    return build


@pytest.mark.parametrize("pdl", [None, False])
@pytest.mark.parametrize("scale_dtype", [torch.uint8, torch.float8_e4m3fn])
def test_dispatch(fi, make_runner, blocks, inputs, pdl, scale_dtype):
    runner = make_runner(**({} if pdl is None else {"enable_pdl": pdl}))
    q, sf, ids, scores, out = inputs
    assert runner(q, sf.view(scale_dtype), ids, scores, out) is out
    assert (out == 7).all()
    kw = dict(fi.prims_ts_fp4_block_scale_routed_moe.call_args.kwargs)
    assert kw.pop("hidden_states") is q
    scale = kw.pop("hidden_states_scale")
    assert (scale.shape, scale.dtype, scale.data_ptr()) == (
        sf.shape,
        torch.float8_e4m3fn,
        sf.data_ptr(),
    )
    actual_ids, actual_scores = kw.pop("topk_ids")
    assert actual_ids is ids and actual_scores is scores
    assert kw.pop("output") is out
    for n, weight, packed_scale, shape in (
        (1, *blocks[:2], (2, 512, 4)),
        (2, *blocks[2:], (2, 128, 8)),
    ):
        assert kw.pop(f"gemm{n}_weights") is weight
        scale = kw.pop(f"gemm{n}_weights_scale")
        assert (scale.data_ptr(), scale.shape, scale.dtype) == (
            packed_scale.data_ptr(),
            shape,
            torch.float8_e4m3fn,
        )
    for name, expected in (
        ("gemm1_alpha", 4.0),
        ("gemm1_beta", 25.0),
        ("output1_scale_scalar", 1.0),
        ("output1_scale_gate_scalar", 1.0),
        ("output2_scale_scalar", 1.0),
    ):
        torch.testing.assert_close(kw.pop(name), torch.full((2,), expected))
    assert kw == dict(
        activation_type=10,
        gemm1_clamp_limit=None,
        routing_bias=None,
        gemm1_bias=None,
        gemm2_bias=None,
        num_experts=4,
        top_k=2,
        n_group=None,
        topk_group=None,
        intermediate_size=256,
        local_expert_offset=1,
        local_num_experts=2,
        routed_scaling_factor=None,
        weight_layout=0,
        do_finalize=True,
        enable_pdl=pdl is None,
    )


@pytest.mark.parametrize(
    ("index", "name"), list(enumerate(("g1_w", "g1_s", "g2_w", "g2_s")))
)
def test_invalid_weight_shape(make_runner, blocks, index, name):
    bad = list(blocks)
    bad[index] = bad[index].flatten()
    with pytest.raises(ValueError, match=name):
        make_runner(bad)


@pytest.mark.parametrize(
    ("index", "name"),
    list(
        enumerate(("latent_q", "latent_sf", "topk_ids", "topk_weights", "out"))
    ),
)
@pytest.mark.parametrize("defect", ["shape", "dtype", "stride", "device"])
def test_invalid_inputs(make_runner, inputs, fi, index, name, defect):
    runner = make_runner()
    value = inputs[index]
    if defect == "shape":
        inputs[index] = value[:1]
    elif defect == "stride":
        inputs[index] = torch.empty_like(value.T).contiguous().T
    elif defect == "device":
        inputs[index] = value.to("meta")
    else:
        inputs[index] = value.double()
    # Changing the batch dimension of latent_q also changes the required scale shape.
    expected = "latent_sf" if (index, defect) == (0, "shape") else name
    with pytest.raises(ValueError, match=expected):
        runner(*inputs)
    fi.prims_ts_fp4_block_scale_routed_moe.assert_not_called()


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        ({"weight_layout": 1}, "MajorK"),
        ({"beta": 1}, "SiTU"),
        ({"linear_beta": 4}, "SiTU"),
        ({"expert_start": 3}, "expert range"),
        ({"top_k": 5}, "top_k"),
        ({"enable_pdl": None}, "enable_pdl"),
    ],
)
def test_config(make_runner, options, reason):
    with pytest.raises(ValueError, match=reason):
        make_runner(**options)


def test_invalid_weight_storage(make_runner, blocks):
    w1, s1, w2, s2 = blocks
    with pytest.raises(ValueError, match="g1_s"):
        make_runner((w1, s1.float(), w2, s2))
    with pytest.raises(ValueError, match="contiguous"):
        make_runner((w1, s1, w2.transpose(1, 2), s2))


def test_missing_symbol(make_runner, fi):
    del fi.prims_ts_fp4_block_scale_routed_moe
    with pytest.raises(
        ImportError, match="prims_ts_fp4_block_scale_routed_moe"
    ):
        make_runner()


def test_version(make_runner, monkeypatch):
    monkeypatch.setattr(sys.modules["flashinfer"], "__version__", "0.7.4")
    with pytest.raises(RuntimeError, match="Expected FlashInfer 0.7.3"):
        make_runner()


def test_requires_cuda_and_supported_capability(blocks, fi, monkeypatch):
    with pytest.raises(NotImplementedError, match="compute capability"):
        backends.PrimsTsFp4RoutedRunner(*blocks, num_experts=2, top_k=2)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device: (9, 0)
    )
    with pytest.raises(NotImplementedError, match="compute capability"):
        backends._check_device(torch.device("cuda"))


def test_cute_rejects_situ_and_layout_before_dispatch(blocks, fi):
    with pytest.raises(NotImplementedError, match="W4A8.*SiTU.*MMA-layout"):
        backends.CuteDslMxfp4RoutedRunner(*blocks, num_experts=2, top_k=2)
    fi.cute_dsl_fused_moe_mxfp8_mxfp4.assert_not_called()


def test_cpu_namespace_import(monkeypatch):
    from . import _loader

    for name in list(sys.modules):
        if name == "batchgen" or name.startswith("batchgen."):
            monkeypatch.delitem(sys.modules, name)
    real_import = importlib.import_module

    def missing_native_package(name):
        if name.startswith("batchgen.") and "batchgen" not in sys.modules:
            raise ModuleNotFoundError("No module named 'batchgen_kernels'")
        return real_import(name)

    with monkeypatch.context() as patch:
        patch.setattr(
            _loader.importlib, "import_module", missing_native_package
        )
        load_moe_modules()
        assert real_import(backends.__name__).__file__ == backends.__file__
    # Drop just the namespace modules created above before pytest restores the originals.
    for name in list(sys.modules):
        if name == "batchgen" or name.startswith("batchgen."):
            sys.modules.pop(name)


def test_prims_runtime_rejection_is_visible(make_runner, inputs, fi):
    reason = "Config not supported by Prims-TS MXFP4xMXFP8 kernel (no matching configuration)"
    fi.prims_ts_fp4_block_scale_routed_moe.side_effect = RuntimeError(reason)
    with pytest.raises(NotImplementedError) as err:
        make_runner()(*inputs)
    assert str(err.value) == reason
