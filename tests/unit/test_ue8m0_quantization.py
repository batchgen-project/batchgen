"""Execute production Triton arithmetic with a small CPU pointer simulator.

This checks math, masks, strides and wrapper dispatch, not CUDA compilation or
instruction selection. No CUDA device or Triton runtime is initialized.
"""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]


class Value(np.ndarray):
    def __new__(cls, value):
        return np.asarray(value).view(cls)

    @property
    def dtype(self):
        # NumPy has no BF16 storage. Preserve a load's logical dtype so the
        # production norm kernel rounds registers back to BF16 before quant.
        return getattr(self, '_logical_dtype', super().dtype)

    def to(self, dtype=None, bitcast=False):
        if isinstance(dtype, torch.dtype):
            return Value(torch.tensor(np.asarray(self)).to(dtype).float().numpy())
        array = np.asarray(self)
        return Value(array.view(dtype) if bitcast else array.astype(dtype))


class Pointer:
    def __init__(self, tensor, offset=0):
        self.tensor, self.offset = tensor, offset
        self.dtype = SimpleNamespace(element_ty=tensor.dtype)

    def __add__(self, offset):
        return Pointer(self.tensor, self.offset + offset)

    def storage(self):
        return self.tensor.as_strided((self.tensor.untyped_storage().nbytes() // self.tensor.element_size(),), (1,), 0)


class Language:
    float32, int64, uint32, bfloat16 = np.float32, np.int64, np.uint32, torch.bfloat16
    constexpr = object

    def program_id(self, axis):
        return Value(np.int64(self.ids[axis]))

    def num_programs(self, axis):
        return self.grid[axis]

    @staticmethod
    def load(pointer, mask=True, other=0):
        index, mask = np.broadcast_arrays(pointer.offset, mask)
        source = pointer.storage()
        source = source.float() if source.is_floating_point() else source
        array = source.numpy()
        result = np.full(index.shape, other, dtype=array.dtype)
        result[mask] = array[index[mask]]
        loaded = Value(result)
        if pointer.tensor.dtype == torch.bfloat16:
            loaded._logical_dtype = torch.bfloat16
        return loaded

    @staticmethod
    def store(pointer, value, mask=True):
        index, value, mask = np.broadcast_arrays(pointer.offset, value, mask)
        indices = torch.tensor(np.asarray(index[mask]), dtype=torch.int64)
        values = torch.tensor(np.asarray(value[mask]).copy()).to(pointer.tensor.dtype)
        target = pointer.storage()
        if target.dtype == torch.float8_e4m3fn:
            target.view(torch.uint8)[indices] = values.view(torch.uint8)
        else:
            target[indices] = values

    @staticmethod
    def inline_asm_elementwise(asm, *, args, **kwargs):
        # The helper's PTX is an unconditional finite/range guard plus identity.
        scale = args[0]
        if not np.all(np.isfinite(scale) & (scale <= 2**127)):
            raise RuntimeError('UE8M0 scale trap')
        return scale

    arange = staticmethod(lambda a, b: Value(np.arange(a, b)))
    zeros = staticmethod(lambda shape, dtype: Value(np.zeros(shape, dtype=dtype)))
    cast = staticmethod(lambda x, dtype: Value(x).to(dtype))
    abs = staticmethod(lambda x: Value(np.abs(x)))
    # Triton uses maxnum/minnum (PropagateNan.NONE), unlike np.maximum.
    max = staticmethod(lambda x, axis=0: Value(np.fmax.reduce(x, axis=axis)))
    sum = staticmethod(lambda x, axis=0: Value(np.sum(x, axis=axis)))
    sqrt = staticmethod(lambda x: Value(np.sqrt(x)))
    reshape = staticmethod(lambda x, shape: Value(np.reshape(x, shape)))
    static_assert = staticmethod(lambda condition, message: condition or pytest.fail(message))
    maximum = staticmethod(lambda x, y: Value(np.fmax(x, y)))
    minimum = staticmethod(lambda x, y: Value(np.fmin(x, y)))
    where = staticmethod(lambda m, x, y: Value(np.where(m, x, y)))
    clamp = staticmethod(lambda x, lo, hi: Value(np.clip(x, lo, hi)))
    exp = staticmethod(lambda x: Value(np.exp(x)))
    div_rn = staticmethod(lambda x, y: Value(np.asarray(x, dtype=np.float32) / np.float32(y)))
    range = staticmethod(lambda *args, **kw: range(*map(int, args)))


def functions(path, names, ns):
    tree = ast.parse((ROOT / path).read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(nodes) == len(names)
    for node in nodes:
        node.decorator_list = []
        node.returns = None
        for arg in node.args.args + node.args.kwonlyargs:
            arg.annotation = None
    exec(compile(ast.Module(body=nodes, type_ignores=[]), path, 'exec'), ns)
    return SimpleNamespace(**{n: ns[n] for n in names})


class Kernel:
    def __init__(self, fn, language):
        self.fn, self.language, self.calls = fn, language, []

    def __getitem__(self, grid):
        def launch(*args, **kw):
            kw.pop('num_warps', None)
            kw.pop('num_stages', None)
            self.calls.append((args, kw))
            self.language.grid = grid
            for ids in np.ndindex(grid):
                self.language.ids = ids
                self.fn(*(Pointer(a) if isinstance(a, torch.Tensor) else a for a in args), **kw)
        return launch


@pytest.fixture
def quant(monkeypatch):
    def refuse(*a, **kw):
        raise AssertionError('CUDA must not initialize')
    monkeypatch.setattr(torch.cuda, '_lazy_init', refuse)
    tl = Language()
    tl.math = SimpleNamespace(div_rn=tl.div_rn)
    triton = SimpleNamespace(cdiv=lambda x, y: (x+y-1)//y,
                             next_power_of_2=lambda x: 1 << (x-1).bit_length())
    ns = dict(torch=torch, tl=tl, triton=triton,
              libdevice=SimpleNamespace(exp=tl.exp), uses_ue8m0=lambda d: True)
    functions('batchgen_kernels/triton/ue8m0.py', ['ue8m0_scale'], ns)
    names = ['_per_token_blocked_quantize_1d_kernel', '_silu_mul_per_token_blocked_quantize_1d_kernel',
             'per_token_blocked_quantize_bf16_to_fp8_1d', 'silu_mul_per_token_blocked_quantize_bf16_to_fp8_1d']
    funcs = functions('batchgen_kernels/triton/fp8_quantize.py', names, ns)
    for n in names[:2]:
        ns[n] = Kernel(ns[n], tl)
    return funcs, ns


def assert_ue8m0(scales):
    assert torch.isfinite(scales).all()
    assert (scales > 0).all()
    assert ((scales.contiguous().view(torch.int32).to(torch.int64) & 0x807fffff) == 0).all()


@pytest.mark.parametrize('blackwell', [False, True])
@pytest.mark.parametrize('aligned', [False, True])
def test_real_quant_math_zero_tiny_valid_and_padding_rows(quant, blackwell, aligned):
    funcs, ns = quant
    ns['uses_ue8m0'] = lambda d: blackwell
    x = torch.randn(5, 384, generator=torch.Generator().manual_seed(29)).bfloat16()
    x[0] = 0
    x[1] *= 2**-110
    q, scale = funcs.per_token_blocked_quantize_bf16_to_fp8_1d(
        x, num_valid_tokens=torch.tensor([4], dtype=torch.int32), scale_tma_aligned=aligned)
    amax = x[:4].float().reshape(4, 3, 128).abs().amax(2).clamp_min(1.52587890625e-5)
    old = (amax * (1 / 448)).clamp_min(1e-12)
    if blackwell:
        assert_ue8m0(scale)
        assert torch.equal(scale[0], torch.full((3,), 2**-24))
        assert torch.equal(scale[4], torch.ones(3))
        if aligned:
            backing = scale.as_strided((3, 8), (8, 1))
            assert torch.equal(backing[:, 5:], torch.ones(3, 3))
        reconstructed = q[:4].float().reshape(4, 3, 128) * scale[:4, :, None]
        error = (reconstructed - x[:4].float().reshape(4, 3, 128)).abs()
        assert torch.all(error <= x[:4].float().reshape(4, 3, 128).abs()/16 + scale[:4, :, None]*2**-10)
    else:
        assert torch.equal(scale[:4], old)
        assert torch.equal(scale[4], torch.full((3,), 1e-12))
        expected = (x[:4].float().reshape(4, 3, 128)/old[:, :, None]).clamp(-448,448).to(torch.float8_e4m3fn)
        assert torch.equal(q[:4].view(torch.uint8), expected.reshape(4,384).view(torch.uint8))
    assert torch.count_nonzero(q[4].float()) == 0


@pytest.mark.parametrize('blackwell', [False, True])
def test_fused_silu_uses_the_same_scale_and_payload_as_standalone(quant, blackwell):
    funcs, ns = quant
    ns['uses_ue8m0'] = lambda d: blackwell
    x = torch.randn(3, 512, generator=torch.Generator().manual_seed(31)).bfloat16()
    x[0] = 0
    q, s = funcs.silu_mul_per_token_blocked_quantize_bf16_to_fp8_1d(x, scale_tma_aligned=True)
    product = torch.nn.functional.silu(x[:,:256])*x[:,256:]
    q_ref, s_ref = funcs.per_token_blocked_quantize_bf16_to_fp8_1d(product.contiguous(), scale_tma_aligned=True)
    assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(s, s_ref)
    if blackwell:
        assert_ue8m0(s)


@pytest.mark.parametrize('blackwell', [False, True])
def test_fused_rmsnorm_quant_matches_standalone_and_masks_tail(quant, blackwell):
    funcs, ns = quant
    ns['uses_ue8m0'] = lambda device: blackwell
    functions('batchgen_kernels/triton/rmsnorm_fp8_quant_fused.py',
              ['_rmsnorm_fp8_quant_kernel'], ns)
    kernel = Kernel(ns['_rmsnorm_fp8_quant_kernel'], ns['tl'])
    x = torch.randn(5, 384, generator=torch.Generator().manual_seed(43)).bfloat16()
    x[0] = 0
    normed = torch.empty_like(x)
    weight = torch.linspace(0.7, 1.3, 384).bfloat16()
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scale = torch.ones(3, 8).t()[:5]
    valid = torch.tensor([4], dtype=torch.int32)
    kernel[(5,)](
        x, weight, normed, q, scale, valid,
        x.stride(0), normed.stride(0), *q.stride(), *scale.stride(), 384,
        eps=1e-5, BLOCK_SIZE=512, dim=384, QUANT_BLOCK=128,
        NUM_BLOCKS=3, NUM_BLOCKS_P2=4, HAS_VALID_TOKENS=True,
        USE_UE8M0=blackwell,
    )
    expected_norm = (x.float() * torch.rsqrt(x.float().square().mean(1, keepdim=True) + 1e-5)
                     * weight.float()).bfloat16()
    assert torch.equal(normed, expected_norm)
    expected_q, expected_scale = funcs.per_token_blocked_quantize_bf16_to_fp8_1d(
        normed, num_valid_tokens=valid, scale_tma_aligned=True)
    assert torch.equal(q.view(torch.uint8), expected_q.view(torch.uint8))
    assert torch.equal(scale, expected_scale)
    if blackwell:
        assert_ue8m0(scale)
        assert torch.all(scale[0] == 2**-24)
        assert torch.all(scale[4] == 1.0)


def test_ragged_real_kernel_resets_holes_and_tail_every_replay(quant):
    _, ns = quant
    names = ['_ragged_quant', 'act_quant_ragged_ue8m0']
    funcs = functions('batchgen_kernels/triton/moe_ue8m0.py', names, ns)
    ns['_ragged_quant'] = Kernel(ns['_ragged_quant'], ns['tl'])
    x = torch.randn(8, 256).bfloat16()
    x[0] = 0
    out = torch.empty_like(x, dtype=torch.uint8)
    scale = torch.full((2, 8), float('nan'))
    starts = torch.tensor([0,4,8], dtype=torch.int32)
    for counts in ([3, 2], [1, 0]):
        funcs.act_quant_ragged_ue8m0(x, torch.tensor(counts, dtype=torch.int32), starts, out, scale)
        assert_ue8m0(scale)
        for a,b in ((counts[0],4),(4+counts[1],8)):
            assert torch.equal(scale[:,a:b], torch.ones_like(scale[:,a:b]))
        assert torch.equal(scale[:,0], torch.full((2,), 2**-24))


def test_masked_and_ragged_silu_reset_unused_scale_rows(quant):
    _, ns = quant
    ns['_FP8_DTYPE'] = torch.float8_e4m3fn
    names = ['_silu_mul_masked_group_quant_kernel', '_silu_mul_ragged_group_quant_kernel',
             'silu_mul_masked_group_quant', 'silu_mul_ragged_group_quant']
    funcs = functions('batchgen_kernels/triton/moe_masked_act_quant.py', names, ns)
    for name in names[:2]:
        ns[name] = Kernel(ns[name], ns['tl'])
    gate = torch.zeros(2,4,256,dtype=torch.bfloat16)
    out = torch.empty_like(gate, dtype=torch.float8_e4m3fn)
    scale = torch.full((2,2,4), float('nan')).transpose(1,2)
    counts = torch.tensor([1,0], dtype=torch.int32)
    funcs.silu_mul_masked_group_quant(gate, gate, out, scale, counts)
    assert_ue8m0(scale)
    assert torch.equal(scale[0,1:], torch.ones_like(scale[0,1:]))
    assert torch.equal(scale[1], torch.ones_like(scale[1]))
    ragged_scale = torch.full((8,2), float('nan'))
    funcs.silu_mul_ragged_group_quant(gate.view(8,256), gate.view(8,256), out.view(8,256),
                                      ragged_scale, counts, torch.tensor([0,4,8],dtype=torch.int32))
    assert_ue8m0(ragged_scale)
    assert torch.equal(ragged_scale[1:], torch.ones_like(ragged_scale[1:]))


def test_deepep_packed_padding_preserves_live_exponents(quant):
    _, ns = quant
    funcs = functions('batchgen_kernels/triton/moe_ue8m0.py', ['_pad_packed_scales', 'pad_deepep_ue8m0_scales_'], ns)
    ns['_pad_packed_scales'] = Kernel(ns['_pad_packed_scales'], ns['tl'])
    scales = torch.full((2,2,8), 0x78797a7b, dtype=torch.int32).transpose(1,2)
    counts = torch.tensor([2,0], dtype=torch.int32)
    funcs.pad_deepep_ue8m0_scales_(scales, counts, 1024)
    assert torch.all(scales[0,:2] == 0x78797a7b)
    assert torch.all(scales[0,2:] == 0x7f7f7f7f)
    assert torch.all(scales[1] == 0x7f7f7f7f)
    with pytest.raises(ValueError, match='packed int32'):
        funcs.pad_deepep_ue8m0_scales_(scales.float(), counts, 1024)


@pytest.mark.parametrize('capability', [(9,0), (10,0), (10,3)])
def test_dense_and_one_group_gemm_receive_matching_quantized_pairs(quant, monkeypatch, capability):
    from batchgen_kernels.ue8m0 import uses_ue8m0
    from batchgen.models.glm.glm5.weight_ue8m0 import requantize_fp8_weights_
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device=None: capability)
    funcs, ns = quant
    blackwell = uses_ue8m0('cuda')
    ns['uses_ue8m0'] = lambda device: blackwell
    state = {'x.weight': torch.ones((128,128)).to(torch.float8_e4m3fn),
             'x.weight_scale_inv': torch.tensor([[0.7]])}
    requantize_fp8_weights_(state, arch_major=capability[0])
    calls = []
    def gemm(a, b, out, *args, **kw):
        if blackwell:
            assert_ue8m0(a[1]); assert_ue8m0(b[1])
        else:
            assert torch.all(b[1] == 0.7)
        calls.append((a,b,kw))
        out.zero_()
    ns.update(deep_gemm=SimpleNamespace(fp8_gemm_nt=gemm, m_grouped_fp8_gemm_nt_masked=gemm),
              W8A16_GEMM_BLOCK_SIZE=128,
              act_quant=funcs.per_token_blocked_quantize_bf16_to_fp8_1d)
    dense = functions('batchgen/ops/attention/mla/fa3_backend.py',
                      ['w8a16_gemm', 'w8a16_gemm_act_quant', '_w8a16_gemm_check_act_quant_pair', '_w8a16_gemm_as_2d'], ns)
    x = torch.zeros((4,128),dtype=torch.bfloat16)
    dense.w8a16_gemm(state['x.weight'],state['x.weight_scale_inv'],x)
    pair = dense.w8a16_gemm_act_quant(x)
    dense.w8a16_gemm(state['x.weight'],state['x.weight_scale_inv'],x,x_fp8=pair)
    assert torch.equal(calls[0][0][1], calls[1][0][1])
    w8a8 = functions('batchgen/ops/gemm/w8a8_deepgemm.py',
                     ['w8a8_deepgemm', '_tma_aligned_m', '_as_one_group_lhs_scale',
                      '_as_one_group_rhs_scale', '_masked_fp8_grouped_gemm'], ns)
    a, s = funcs.per_token_blocked_quantize_bf16_to_fp8_1d(x,scale_tma_aligned=True)
    w8a8.w8a8_deepgemm(a,s,state['x.weight'],state['x.weight_scale_inv'])
    assert calls[-1][2]['disable_ue8m0_cast'] is (not blackwell)
    w8a8.w8a8_deepgemm(a,s,state['x.weight'],state['x.weight_scale_inv'],num_valid_tokens=torch.tensor([1],dtype=torch.int32))
    if blackwell:
        with pytest.raises(ValueError, match='requires UE8M0 packing'):
            w8a8.w8a8_deepgemm(a,s,state['x.weight'],state['x.weight_scale_inv'],disable_ue8m0_cast=True)


def test_shared_act_quant_dispatch_and_mqa_override(quant, monkeypatch):
    import sys
    funcs, ns = quant
    monkeypatch.setitem(sys.modules, 'batchgen_kernels.triton.fp8_quantize', funcs)
    ns['Tuple'] = tuple
    wrapper = functions('batchgen/ops/quantization/act_quant.py',['act_quant'],ns)
    x = torch.zeros(3,256,dtype=torch.bfloat16)
    _, scales = wrapper.act_quant(x)
    assert_ue8m0(scales)
    _, score_scales = wrapper.act_quant(x, use_ue8m0=False)
    assert torch.all(score_scales != scales)


def test_blackwell_indexer_private_quant_is_ue8m0(quant, monkeypatch):
    import sys
    funcs, ns = quant
    fake = SimpleNamespace(_per_token_blocked_quantize_1d_kernel=ns['_per_token_blocked_quantize_1d_kernel'])
    monkeypatch.setitem(sys.modules,'batchgen_kernels.triton.fp8_quantize',fake)
    tree = ast.parse((ROOT/'batchgen_kernels/attention/dsa/indexer_projection.py').read_text())
    cls = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='DeepGemmIndexerBackend')
    exec(compile(ast.Module(body=[cls],type_ignores=[]),'<indexer>', 'exec'),ns)
    backend = ns['DeepGemmIndexerBackend'].__new__(ns['DeepGemmIndexerBackend'])
    seen = []
    def gemm(a,b,out):
        assert_ue8m0(a[1]); assert_ue8m0(b[1]); seen.append(a)
    backend.gemm = gemm
    weights = SimpleNamespace(N=128,K=256,w_fp8=torch.zeros((128,256)).to(torch.float8_e4m3fn),w_scale=torch.ones(1,2))
    x = torch.zeros((3,256),dtype=torch.bfloat16)
    scratch = backend.scratch(3,256,device='cpu')
    backend.project_out(x,weights,*scratch,torch.empty((3,128),dtype=torch.bfloat16),torch.tensor([1],dtype=torch.int32))
    assert len(seen)==1
    assert torch.equal(scratch[1][1:],torch.ones_like(scratch[1][1:]))


@pytest.mark.parametrize('blackwell', [False,True])
def test_fused_cuda_arch_dispatch_keeps_hopper_extension(quant, blackwell):
    _, ns = quant
    ns.update(Optional=__import__('typing').Optional,Tuple=tuple,uses_ue8m0=lambda device: blackwell)
    calls=[]
    def ext(name):
        return SimpleNamespace(add_rmsnorm_fp8_quant_forward=lambda *args: calls.append(name) or args[:3]+(args[0],))
    ns.update(_get_ext=lambda:ext('hopper'),_get_ue8m0_ext=lambda:ext('blackwell'))
    funcs=functions('batchgen_kernels/attention/add_rmsnorm_fp8_quant.py',['cuda_add_rmsnorm_fp8_quant'],ns)
    x=torch.zeros((1,6144),dtype=torch.bfloat16)
    funcs.cuda_add_rmsnorm_fp8_quant(x,x,x[0])
    assert calls==['blackwell' if blackwell else 'hopper']


def test_new_cuda_version_preserves_normalization_arithmetic():
    import re
    root=ROOT/'batchgen_kernels/src/attention/csrc'
    def norm(path):
        code=re.sub(r'//[^\n]*','',path.read_text())
        start=code.index('    const bool row_valid =')
        end=code.index('    if (quant_skip)',start)
        return ' '.join(code[start:end].split())
    assert norm(root/'add_rmsnorm_fp8_quant.cu')==norm(root/'add_rmsnorm_fp8_quant_ue8m0.cu')


@pytest.mark.parametrize('bad', [float('inf'),float('nan')])
def test_blackwell_nonfinite_activation_fails_fast(quant, bad):
    funcs, _ = quant
    x=torch.zeros((1,128),dtype=torch.bfloat16)
    x[0,0]=bad
    with pytest.raises(RuntimeError,match='trap'):
        funcs.per_token_blocked_quantize_bf16_to_fp8_1d(x)


def test_deepgemm_dense_prewarm_executes_the_blackwell_quantizer(quant):
    import batchgen.models.glm.glm5.deepgemm_prewarm as warm
    funcs, ns = quant
    def gemm(a,sfa,b,sfb):
        assert_ue8m0(sfa); assert_ue8m0(sfb)
        assert torch.count_nonzero(a.float())==0
        assert torch.all(sfa == 2**-24)
    site=warm.DenseSite('q_a',128,6144,warm.VIA_W8A8)
    warm._run_dense(site,5,'cpu',fns={'quant':funcs.per_token_blocked_quantize_bf16_to_fp8_1d,'gemm':gemm})


def test_grouped_masked_consumer_accepts_packed_scales_only_on_blackwell(monkeypatch):
    import batchgen.models.glm.glm5.moe_deepgemm_masked as masked
    scales=torch.full((2,3,8),0x7f7f7f7f,dtype=torch.int32).transpose(1,2)
    monkeypatch.setattr(masked,'uses_ue8m0',lambda device:True)
    assert masked.is_mn_major_tma_aligned(scales)
    masked.require_mn_major_tma_aligned(scales,'dispatch')
    monkeypatch.setattr(masked,'uses_ue8m0',lambda device:False)
    assert not masked.is_mn_major_tma_aligned(scales)
    with pytest.raises(RuntimeError,match='f32'):
        masked.require_mn_major_tma_aligned(scales,'dispatch')
