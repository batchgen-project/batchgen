"""Source contracts, CUDA parity and graph replay for V4.1 micro-ops."""

import ast
from pathlib import Path

import pytest

try:
    import torch
except ImportError:
    torch = None

MODULE_CONTRACT = {
    "purpose": "Check V4.1 micro-op source contracts and CUDA parity.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.models.deepseek.deepseekv41_flash.csa2",
        "batchgen.models.deepseek.deepseekv41_flash.serving_csa2",
        "batchgen_kernels.triton.dsv41_microops",
        "batchgen_kernels.ue8m0",
    ),
}

_MODULE = Path(__file__).resolve().parents[2] / "batchgen_kernels/triton/dsv41_microops.py"
_CUDA = pytest.mark.skipif(torch is None or not torch.cuda.is_available(), reason="requires CUDA")
_EXPORTS = {
    "dsv41_rms_norm": ("x weight eps out", ""),
    "dsv41_rotary": ("x positions", "compressed base original_seq_len rope_factor "
                      "beta_fast beta_slow inverse rotary_dim pad_heads out"),
    "dsv41_round_fp8_groups": ("x out", ""),
    "dsv41_quantize_window_pack": ("x out", ""),
    "dsv41_quantize_fp4_pack": ("x", "compressed out"),
}


def test_contract_and_imports():
    tree = ast.parse(_MODULE.read_text())
    contract, = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 and ast.unparse(n.targets[0]) == "MODULE_CONTRACT"]
    assert contract["purpose"]
    assert contract == {
        "purpose": contract["purpose"],
        "state_lifetime": "process",
        "owned_mutable_state": ("_INV_FREQ_CACHE",),
        "allowed_collaborators": ("batchgen_kernels.triton.ue8m0",),
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(a.name in {"math", "torch", "triton", "triton.language"} for a in node.names)
        if isinstance(node, ast.ImportFrom):
            assert (node.level, node.module) == (1, "ue8m0")
        if isinstance(node, ast.Call):
            assert ast.unparse(node.func).split(".")[-1] not in {
                "item", "cpu", "tolist", "numpy", "nonzero", "synchronize", "print",
            }
            assert ast.unparse(node.func) not in {"torch.arange", "torch.polar", "torch.cat"}
    for path in (_MODULE, Path(__file__)):
        source = path.read_text().lower()
        for forbidden in ("hp" + "c", "/mn" + "t/", "co-" + "authored-by", "get" + "env("):
            assert forbidden not in source
        assert "BATCH" + "GEN_" not in path.read_text()


def test_jit_signatures_and_bodies():
    funcs = {n.name: n for n in ast.parse(_MODULE.read_text()).body if isinstance(n, ast.FunctionDef)}
    for name, (pos, kw) in _EXPORTS.items():
        args = funcs[name].args
        assert [a.arg for a in args.args] == pos.split()
        assert [a.arg for a in args.kwonlyargs] == kw.split()
        assert not (args.vararg or args.kwarg or args.posonlyargs)
        assert isinstance((args.kw_defaults or args.defaults)[-1], ast.Constant)
        assert (args.kw_defaults or args.defaults)[-1].value is None
    constants = {
        "dsv41_ep8_pack_kernel": "D K COLS BLOCK",
        "dsv41_ep8_local_kernel": "D K COLS E BLOCK",
        "dsv41_rms_norm_kernel": "D BLOCK",
        "dsv41_rotary_kernel": "Q H D R INVERSE OUT_H",
        "dsv41_rotary_round_kernel": "Q H D R INVERSE",
        "_fp8": "",
        "dsv41_fp8_kernel": "D PACK",
        "_e2m1": "",
        "_fp4_scale": "",
        "_round_fp4": "",
        "dsv41_round_fp4_uncompressed_kernel": "",
        "dsv41_decode_window_gather_kernel": "LAYERS WIDTH",
        "dsv41_window_commit_all_kernel": "WIDTH",
        "dsv41_quantize_fp4_pack_kernel": "D GROUP",
        "_decode_ue8m0_u8": "",
        "_v4_load": "KIND",
        "_v4_store": "",
        "_v4_row": "NCOLS RATIO",
        "dsv41_v4_publish_kernel": "Q KIND RATIO NCOLS",
        "dsv41_v4_restore_kernel": "KIND COLS",
        "dsv41_v4_indices_kernel": "NCOLS Q K RATIO WINDOW BLOCK",
    }
    assert {f.name for f in funcs.values() if f.decorator_list} == constants.keys()
    for name, suffix in constants.items():
        fn = funcs[name]
        assert [ast.unparse(d) for d in fn.decorator_list] == ["triton.jit"]
        args = fn.args
        assert not (args.vararg or args.kwarg or args.kwonlyargs or args.defaults or args.posonlyargs)
        cut = len(args.args) - len(suffix.split())
        assert all(a.annotation is None for a in args.args[:cut])
        assert [a.arg for a in args.args[cut:]] == suffix.split()
        assert all(ast.unparse(a.annotation) == "tl.constexpr" for a in args.args[cut:])
        for node in ast.walk(fn):
            assert not isinstance(node, (ast.Try, ast.With, ast.Lambda, ast.comprehension,
                                         ast.Import, ast.ImportFrom, ast.Yield, ast.YieldFrom, ast.Await))
            if isinstance(node, ast.Slice):
                assert node.step is None
            if isinstance(node, ast.Call):
                assert not ast.unparse(node.func).startswith(("torch.", "math."))


@pytest.fixture
def kernels():
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    from batchgen_kernels.triton import dsv41_microops

    return dsv41_microops


def test_exports_and_errors(kernels):
    rms, rope, rounded, window, fp4 = [getattr(kernels, name) for name in _EXPORTS]
    x = torch.zeros(2, 3, 128)
    p = torch.zeros(2, 3, dtype=torch.long)
    for call in (lambda: rms(x, torch.ones(128)), lambda: rope(x, p, compressed=True),
                 lambda: rounded(x), lambda: window(x), lambda: fp4(x, compressed=False)):
        with pytest.raises(ValueError, match="CUDA"):
            call()
    with pytest.raises(ValueError, match="packed FP4 requires an even head width"):
        fp4(torch.zeros(33), compressed=False)
    for w in (torch.ones(64), torch.ones(128, device="meta"), torch.ones(256)[::2]):
        with pytest.raises(ValueError, match="weight"):
            rms(x, w)
    for pos in (p.float(), p.T, p.to("meta")):
        with pytest.raises(ValueError, match="positions"):
            rope(x, pos, compressed=False)
    for dim in (0, 63, 130):
        with pytest.raises(ValueError, match="rotary_dim"):
            rope(x, p, compressed=True, rotary_dim=dim)
    for bad in (x[0], x.half(), x.to("meta"), torch.empty(2, 128, 3).transpose(1, 2)):
        with pytest.raises(ValueError, match="out"):
            rounded(x, out=bad)
    with pytest.raises(ValueError, match="out"):
        window(x, out=x)
    for bad in (x.transpose(1, 2), x.long(), torch.empty(0), torch.empty(())):
        with pytest.raises(ValueError, match="width"):
            rounded(bad)


def _rand(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


def _reference_rms(x, w):
    h = x.float()
    return (h * torch.rsqrt(h.square().mean(-1, True) + 1e-20) * w.float()).to(x.dtype)


def _reuse(fn, expected, *args, **kwargs):
    out = torch.empty_like(expected, memory_format=torch.contiguous_format)
    assert fn(*args, **kwargs, out=out) is out
    return out


@_CUDA
@pytest.mark.parametrize("shape", [(1, 128), (128, 6, 512), (4, 2, 3, 1280), (8, 5, 5120),
                                   (2, 4, 8193), (3, 3, 37), (512,)])
def test_rms(kernels, shape):
    x, w = _rand(*shape), _rand(shape[-1])
    if x.ndim > 1:
        x.reshape(-1, shape[-1])[0].zero_()
    expected = _reference_rms(x, w)
    actual = _reuse(kernels.dsv41_rms_norm, expected, x, w)
    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-2)


@_CUDA
@pytest.mark.parametrize("heads", [None, 64])
@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("inverse", [False, True])
def test_rotary(kernels, heads, compressed, inverse):
    from batchgen.models.deepseek.deepseekv41_flash import csa2

    x = _rand(2, 3, 512) if heads is None else _rand(2, 3, heads, 512)
    x[..., 0] = -0.
    pos = torch.tensor([[1, 11, 65535], [65536, 131071, 1048575]], device="cuda",
                       dtype=torch.int32 if inverse else torch.long)
    opts = dict(compressed=compressed, inverse=inverse)
    expected = csa2.rotary(x, pos, csa2.BackboneConfig(), **opts)
    actual = _reuse(kernels.dsv41_rotary, expected, x, pos, **opts)
    assert torch.equal(actual[..., :-64].view(torch.int16), x[..., :-64].view(torch.int16))
    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=0)


@_CUDA
def test_rotary_cache_and_strided_positions(kernels):
    from dataclasses import replace

    from batchgen.models.deepseek.deepseekv41_flash import csa2

    x = _rand(1, 97, 128)
    pos = torch.arange(10000, 10194, device="cuda")[None, ::2]
    config = replace(csa2.BackboneConfig(), qk_rope_head_dim=48,
                     compress_rope_theta=32000., rope_factor=8.)
    opts = dict(compressed=True, base=32000., rotary_dim=48, rope_factor=8.)
    expected = csa2.rotary(x, pos, config, compressed=True)
    first = kernels.dsv41_rotary(x, pos, **opts)
    key = ("cuda", x.device.index, True, 32000., 65536, 8., 32., 1., 48)
    cached = kernels._INV_FREQ_CACHE[key]
    second = kernels.dsv41_rotary(x, pos, **opts)
    assert kernels._INV_FREQ_CACHE[key] is cached
    assert torch.equal(first, second)
    torch.testing.assert_close(first, expected, atol=1e-3, rtol=0)


@_CUDA
@pytest.mark.parametrize("width", [1, 35, 512, 4096])
@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32"])
def test_fp8(kernels, width, dtype):
    from batchgen.models.deepseek.deepseekv41_flash import csa2, serving_csa2
    from batchgen_kernels.ue8m0 import round_fp8_groups

    x = torch.randn(3, 6, width, device="cuda", dtype=getattr(torch, dtype))
    x[0].zero_()
    x[1, 0] *= 1e-6
    expected = round_fp8_groups(x)
    actual = _reuse(kernels.dsv41_round_fp8_groups, expected, x)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    packed = serving_csa2.pack(csa2.QuantizedKV.window(x))
    assert torch.equal(_reuse(kernels.dsv41_quantize_window_pack, packed, x), packed)


@_CUDA
@pytest.mark.parametrize("compressed,shape", [
    (True, (4, 6, 512)), (False, (2, 3, 128)), (False, (2, 6, 32, 128)),
    (True, (3, 34)), (False, (34,)),
])
def test_fp4(kernels, compressed, shape):
    from batchgen.models.deepseek.deepseekv41_flash import csa2, serving_csa2

    x = _rand(*shape)
    x.reshape(-1, shape[-1])[0].zero_()
    expected = serving_csa2.pack(csa2.QuantizedKV.fp4(x, compressed=compressed))
    actual = _reuse(kernels.dsv41_quantize_fp4_pack, expected, x, compressed=compressed)
    assert torch.equal(actual, expected)


@_CUDA
@pytest.mark.parametrize("compressed", [True, False])
def test_fp4_ties(kernels, compressed):
    from batchgen.models.deepseek.deepseekv41_flash import csa2, serving_csa2

    # The final 6 fixes scale at one for both encodings.
    x = torch.tensor([-0., .25, .75, 1.25, 1.75, 2.5, 3.5, 5.,
                      -.25, -.75, -1.25, -1.75, -2.5, -3.5, -5., 6.], device="cuda")
    actual = kernels.dsv41_quantize_fp4_pack(x, compressed=compressed)
    expected = serving_csa2.pack(csa2.QuantizedKV.fp4(x, compressed=compressed))
    assert torch.equal(actual, expected)
    codes = torch.tensor([0x08, 0x22, 0x44, 0x66, 0xA8, 0xCA, 0xEC, 0x7E],
                         device="cuda", dtype=torch.uint8)
    assert torch.equal(actual[:8], codes)


def _run(k, x, w, pos, idx, outputs=(None,) * 6):
    return (
        k.dsv41_rms_norm(x, w, out=outputs[0]),
        k.dsv41_rotary(x, pos, compressed=True, out=outputs[1]),
        k.dsv41_round_fp8_groups(x, out=outputs[2]),
        k.dsv41_quantize_window_pack(x, out=outputs[3]),
        k.dsv41_quantize_fp4_pack(x, compressed=True, out=outputs[4]),
        k.dsv41_quantize_fp4_pack(idx, compressed=False, out=outputs[5]),
    )


@_CUDA
def test_empty(kernels):
    outputs = _run(kernels, _rand(0, 6, 512), _rand(512),
                   torch.empty(0, 6, device="cuda", dtype=torch.long), _rand(0, 6, 32, 128))
    assert [t.size(-1) for t in outputs] == [512, 512, 512, 528, 288, 68]
    assert all(t.numel() == 0 for t in outputs)


@_CUDA
def test_compiled_resources(kernels, monkeypatch):
    compiled = []

    def observe(kernel):
        run = kernel.run

        def launch(*args, **kwargs):
            binary = run(*args, **kwargs)
            compiled.append(binary)
            return binary

        monkeypatch.setattr(kernel, "run", launch)

    for name in ("dsv41_rms_norm_kernel", "dsv41_rotary_kernel",
                 "dsv41_fp8_kernel", "dsv41_quantize_fp4_pack_kernel"):
        observe(getattr(kernels, name))
    pos = torch.ones(1, 1, device="cuda", dtype=torch.long)
    _run(kernels, _rand(1, 1, 512), _rand(512), pos, _rand(1, 1, 32, 128))
    for d in (128, 1280, 5120, 8193):
        kernels.dsv41_rms_norm(_rand(1, d), _rand(d))
    kernels.dsv41_round_fp8_groups(_rand(1, 4096))
    kernels.dsv41_rotary(_rand(1, 1, 64, 512), pos, compressed=False, inverse=True)
    observe(kernels.dsv41_round_fp4_uncompressed_kernel)
    kernels.dsv41_round_fp4_uncompressed(_rand(1, 1, 32, 128))
    assert len(compiled) == 13
    spill_limits = {
        "dsv41_rotary_kernel": 16,
        "dsv41_quantize_fp4_pack_kernel": 4,
    }
    for binary in compiled:
        info = (torch.cuda.get_device_capability(), binary.name,
                binary.metadata.shared, binary.n_regs, binary.n_spills)
        assert binary.metadata.shared <= 48 * 1024, info
        assert binary.n_spills <= spill_limits.get(binary.name, 0), info


@_CUDA
def test_graph_replay(kernels):
    from batchgen.models.deepseek.deepseekv41_flash import csa2, serving_csa2
    from batchgen_kernels.ue8m0 import round_fp8_groups

    x, w, idx = _rand(2, 6, 512), _rand(512), _rand(2, 6, 32, 128)
    pos = torch.ones(2, 6, device="cuda", dtype=torch.long)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        outputs = _run(kernels, x, w, pos, idx)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _run(kernels, x, w, pos, idx, outputs)
    for start in (11, 65536, 900000):
        x.normal_()
        idx.normal_()
        w.normal_()
        pos.random_(start, start + 1024)
        graph.replay()
        expected = (
            _reference_rms(x, w),
            csa2.rotary(x, pos, csa2.BackboneConfig(), compressed=True),
            round_fp8_groups(x),
            serving_csa2.pack(csa2.QuantizedKV.window(x)),
            serving_csa2.pack(csa2.QuantizedKV.fp4(x, compressed=True)),
            serving_csa2.pack(csa2.QuantizedKV.fp4(idx, compressed=False)),
        )
        torch.testing.assert_close(outputs[0], expected[0], atol=1e-3, rtol=1e-2)
        torch.testing.assert_close(outputs[1], expected[1], atol=1e-3, rtol=1e-2)
        for actual, ref in zip(outputs[2:], expected[2:]):
            assert torch.equal(actual, ref)


@_CUDA
def test_round_fp4_uncompressed(kernels):
    from batchgen.models.deepseek.deepseekv41_flash.csa2 import QuantizedKV

    x = _rand(2, 6, 32, 128)
    ties = torch.tensor([0., -0., 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5., 6.])
    signed = torch.cat((ties, -ties))
    x[0, 0, 0].zero_()
    x[0, 0, 0, :20] = signed.bfloat16().to(x.device)
    expected = QuantizedKV.fp4(x, compressed=False).dequantize()
    # Construct the minimum-scale group without a device multiply that
    # may flush subnormal inputs to zero. Test the sign of rounded zero too.
    tiny = signed.mul(2. ** -126).bfloat16()
    x[0, 0, 0, 32:52] = tiny.to(x.device)
    levels = torch.tensor([0., -0., 0., 1., 1., 2., 2., 4., 4., 6.])
    rounded = torch.cat((levels, -levels)).mul(2. ** -126).bfloat16()
    expected[0, 0, 0, 32:52] = rounded.to(x.device)
    actual = kernels.dsv41_round_fp4_uncompressed(x)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@_CUDA
def test_window_commit_and_gather(kernels):
    pools = [torch.full((4, 528), 71, dtype=torch.uint8, device="cuda") for _ in range(40)]
    ptrs = torch.tensor([p.data_ptr() for p in pools], device="cuda")
    staged = torch.randint(256, (40, 2, 2, 528), dtype=torch.uint8, device="cuda")
    rows = ptrs.new_tensor([[0, 2], [3, 0]])
    live = rows.new_tensor([[True, True], [True, False]], dtype=torch.bool)
    kernels.dsv41_window_commit_all(ptrs, staged, rows, live)
    expected = torch.full_like(torch.stack(pools), 71)
    expected[:, 0], expected[:, 2], expected[:, 3] = staged[:, 0, 0], staged[:, 0, 1], staged[:, 1, 0]
    assert torch.equal(torch.stack(pools), expected)
    indices = ptrs.new_tensor([3, -1, 0])
    snapshot = kernels.dsv41_decode_window_gather(ptrs, indices, indices >= 0)
    assert torch.equal(snapshot[0], expected[:, 3])
    assert torch.equal(snapshot[2], expected[:, 0])
    assert not snapshot[1].any()

    active = indices >= 0
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        kernels.dsv41_window_commit_all(ptrs, staged, rows, live)
        replayed = kernels.dsv41_decode_window_gather(ptrs, indices, active)
    staged.random_(256)
    live[0, 1] = False
    indices[0] = 2
    graph.replay()
    assert torch.equal(replayed[0], expected[:, 2])
    assert torch.equal(replayed[2], staged[:, 0, 0])
