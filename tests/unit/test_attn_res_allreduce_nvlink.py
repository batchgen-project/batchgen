"""Host contract and eight-process peer/graph coverage for fused AttnRes."""

from __future__ import annotations

import ast
import inspect
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from batchgen_kernels.attention import attn_res_allreduce_nvlink as ar


def reference(partials, prefix, bank, cw, weight, *, res_eps=1e-5):
    """Rank-ordered FP32 sum and explicit BF16 arithmetic boundaries."""
    total = torch.zeros_like(partials[0], dtype=torch.float32)
    for x in partials:
        total.add_(x.float())
    updated = total.bfloat16()
    if prefix is not None:
        updated = (prefix.float() + updated.float()).bfloat16()
    rows = torch.cat((bank, updated.unsqueeze(1)), dim=1).float()
    inv = torch.rsqrt(rows.square().mean(-1) + res_eps)
    dots = (rows * cw).sum(-1)
    scores = torch.where(inv == 0, 0.0, dots * inv)
    probs = scores.softmax(dim=1)
    mix = (rows * probs.unsqueeze(-1)).sum(dim=1).bfloat16().float()
    norm = mix * torch.rsqrt(mix.square().mean(-1, keepdim=True) + 1e-5)
    return (norm * weight.float()).bfloat16(), updated


@pytest.fixture
def tensors():
    b, h = 2, 512
    ws = ar.AttnResAllReduceWorkspace.__new__(ar.AttnResAllReduceWorkspace)
    ws.device, ws.max_tokens, ws.hidden = torch.device("cpu"), b, h
    ws._slots = torch.empty((2, b, h), dtype=torch.bfloat16)
    ws._native = Mock()
    def bf(*shape):
        return torch.empty(shape, dtype=torch.bfloat16)
    return dict(workspace=ws, partial=bf(b, h), prefix_sum=bf(b, h), bank=bf(b, 4, h),
                cw=torch.empty(h), weight=bf(h), norm_out=bf(b, h), prefix_out=bf(b, h))


@pytest.mark.parametrize("world,tokens,hidden", [
    (4, 1, 512), (8, 0, 512), (8, 2**31, 512), (8, 1, 0), (8, 1, 768), (8, 1, 8704),
])
def test_workspace_limits(world, tokens, hidden):
    with pytest.raises(ValueError):
        ar._check_capacity(world, tokens, hidden)


def test_ipc_lifetime(tensors, monkeypatch):
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    with pytest.raises(RuntimeError, match="process group"):
        ar.AttnResAllReduceWorkspace(1)
    ws = tensors["workspace"]
    assert ws.input_buffer(1, 1).data_ptr() == ws._slots[1].data_ptr()
    for slot, tokens in ((-1, 1), (2, 1), (1, 0), (0, 3)):
        with pytest.raises(ValueError):
            ws.input_buffer(slot, tokens)
    ws._native = None
    ws.close()
    with pytest.raises(RuntimeError, match="closed"):
        ws.input_buffer(0, 1)
    with pytest.raises(RuntimeError, match="IPC"):
        ar.fused_nvlink_ar_attnres_rmsnorm(**tensors)


@pytest.mark.parametrize("failure", [None, "duplicate_device", "capacity", "peer_open"])
def test_collective_ipc_setup_and_release(monkeypatch, failure):
    native = Mock()
    native.handle.return_value = b"local"
    native.input_slots.return_value = torch.empty((2, 1, 512), dtype=torch.bfloat16)
    monkeypatch.setattr(ar, "load_extension", lambda: SimpleNamespace(Workspace=lambda *args: native))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(uuid="gpu-0"))
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda _: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda _: 8)
    sequence = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _: sequence.append("sync"))
    monkeypatch.setattr(dist, "barrier", lambda **kw: sequence.append("barrier"))
    native.disconnect.side_effect = lambda: sequence.append("unmap")

    def gather(records, payload, group):
        if isinstance(payload, tuple):
            err, node, uuid, b, h, handle = payload
            records[:] = [(err, node, uuid if failure == "duplicate_device" else f"gpu-{i}",
                           2 if i == 7 and failure == "capacity" else b, h, bytes([i]))
                          for i in range(8)]
        else:
            records[-1] = "peer mapping failed" if failure == "peer_open" else None

    monkeypatch.setattr(dist, "all_gather_object", gather)
    if failure in ("duplicate_device", "capacity"):
        with pytest.raises(ValueError, match="eight distinct devices"):
            ar.AttnResAllReduceWorkspace(1, 512, device="cuda:0")
        native.connect.assert_not_called()
    elif failure == "peer_open":
        with pytest.raises(RuntimeError, match="peer mapping failed"):
            ar.AttnResAllReduceWorkspace(1, 512, device="cuda:0")
        assert sequence == ["unmap", "barrier"]
    else:
        with ar.AttnResAllReduceWorkspace(1, 512, device="cuda:0") as ws:
            native.connect.assert_called_once_with([bytes([i]) for i in range(8)])
            assert ws.input_buffer(0, 1).shape == (1, 512)
        ws.close()
        assert sequence == ["sync", "barrier", "unmap", "barrier"]


@pytest.mark.parametrize("field", ["partial", "bank", "prefix_sum", "cw", "weight",
                                    "norm_out", "prefix_out"])
@pytest.mark.parametrize("defect", ["dtype", "shape", "strides", "alignment"])
def test_tensor_contract(tensors, field, defect):
    x = tensors[field]
    if defect == "dtype":
        t = x.double()
    elif defect == "shape":
        t = x[..., :-1]
    elif defect == "strides":
        t = torch.empty((*x.shape, 2), dtype=x.dtype)[..., 0]
    else:
        t = torch.empty(x.numel() + 1, dtype=x.dtype)[1:].view_as(x)
        assert t.is_contiguous() and t.data_ptr() % 16
    tensors[field] = t
    with pytest.raises(ValueError, match=field):
        ar.fused_nvlink_ar_attnres_rmsnorm(**tensors)


@pytest.mark.parametrize("b,nb", [(3, 1), (0, 4), (2, 0), (2, 9)])
def test_batch_and_nb(tensors, b, nb):
    tensors["partial"] = torch.empty(b, 512, dtype=torch.bfloat16)
    tensors["bank"] = torch.empty(b, nb, 512, dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        ar.fused_nvlink_ar_attnres_rmsnorm(**tensors)


def test_aliases(tensors):
    ws = tensors["workspace"]
    tensors["prefix_out"] = tensors["prefix_sum"]
    tensors["partial"] = ws.input_buffer(1, 2)
    ar.fused_nvlink_ar_attnres_rmsnorm(**tensors)
    tensors["partial"] = ws._slots.view(-1)[8:1032].view(2, 512)
    with pytest.raises(ValueError, match="slot"):
        ar.fused_nvlink_ar_attnres_rmsnorm(**tensors)
    tensors["partial"] = ws.input_buffer(0, 2)
    tensors["prefix_out"] = tensors["norm_out"]
    with pytest.raises(ValueError, match="disjoint"):
        ar.fused_nvlink_ar_attnres_rmsnorm(**tensors)


def test_missing_prefix_target(tensors):
    tensors["prefix_out"] = None
    with pytest.raises(ValueError, match="prefix_out"):
        ar.fused_nvlink_ar_attnres_rmsnorm(**tensors)
    _, target = ar.fused_nvlink_ar_attnres_rmsnorm(**tensors, write_prefix_out=False)
    assert target is None


@pytest.mark.parametrize("boundary", [False, True])
@pytest.mark.parametrize("write", [False, True])
def test_bf16_boundaries_and_output_contract(tensors, boundary, write):
    # Binary fractions force a tie at the AR boundary; the prefix perturbation
    # would move the tie if the two additions were contracted.
    g = torch.Generator().manual_seed(19)
    h = tensors["workspace"].hidden
    partials = [torch.zeros_like(tensors["partial"]) for _ in range(8)]
    partials[0].fill_(1)
    partials[1].fill_(2**-8)
    partials[2][:, 1::2] = 3
    tensors["partial"] = partials[0]
    prev = None if boundary else torch.full_like(partials[0], 2**-9)
    if prev is not None:
        prev[:, 1::2] = 0.75
    tensors["prefix_sum"] = prev
    bank = tensors["bank"].normal_(generator=g)
    cw = tensors["cw"].normal_(std=h**-0.5, generator=g)
    weight = tensors["weight"].uniform_(0.5, 1, generator=g)
    golden, updated = reference(partials, prev, bank, cw, weight)
    assert (updated[:, ::2] == 1).all()
    assert (updated[:, 1::2] == (4 if boundary else 4.75)).all()
    if prev is not None:
        assert not torch.equal(updated[:, ::2], (1 + 2**-8 + prev[:, ::2].float()).bfloat16())
    # Independent per-row score and depth mix, without the vectorized reference.
    rows = [r.float() for r in bank.unbind(1)] + [updated.float()]
    scores = [((r * torch.rsqrt(r.square().mean(-1, keepdim=True) + 1e-5)) * cw).sum(-1)
              for r in rows]
    probs = torch.stack(scores).softmax(0)
    mixed = sum(r * p[:, None] for r, p in zip(rows, probs))
    def normalize(x):
        return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * weight).bfloat16()
    expected = normalize(mixed.bfloat16().float())
    torch.testing.assert_close(golden, expected, rtol=0, atol=0)
    assert not torch.equal(golden, normalize(mixed))

    def simulate(partial, prefix, bank, cw, weight, norm_out, target, eps):
        norm, new = reference([partial, *partials[1:]], prefix, bank, cw, weight, res_eps=eps)
        norm_out.copy_(norm)
        if target is not None:
            target.copy_(new)

    tensors["workspace"]._native.attn_res_allreduce_rmsnorm_nvlink.side_effect = simulate
    tensors["prefix_out"].fill_(-17)
    norm, target = ar.fused_nvlink_ar_attnres_rmsnorm(**tensors, write_prefix_out=write)
    assert torch.equal(norm, expected)
    if write:
        assert torch.equal(target, updated)
    else:
        assert target is None and (tensors["prefix_out"] == -17).all()


def test_aot_registration(monkeypatch):
    source = inspect.getsource(ar)
    snippet = source.split("# CUDAExtension(", 1)[1].split("# ),", 1)[0]
    code = "CUDAExtension(\n" + "\n".join(line.removeprefix("# ") for line in
                                            snippet.strip("\n").splitlines()) + "\n)"
    call = ast.parse(code, mode="eval").body
    kwargs = {kw.arg: kw.value for kw in call.keywords}
    assert ast.literal_eval(kwargs["name"]) == ar._EXTENSION
    root = Path(ar.__file__).resolve().parents[1]
    src, = ast.literal_eval(kwargs["sources"])
    assert "PYBIND11_MODULE(TORCH_EXTENSION_NAME" in (root / src).read_text()
    def unavailable(name, *, allow_dev_jit):
        assert name == ar._EXTENSION and not allow_dev_jit
        raise ImportError(name)
    monkeypatch.setattr(ar, "_load_extension", unavailable)
    with pytest.raises(RuntimeError, match="_C_attn_res_allreduce_nvlink"):
        ar.load_extension()


def _gpu_worker(rank, store):
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", rank=rank, world_size=8, init_method=store, device_id=device)
    try:
        for h in (512, 7168, 8192):
            with ar.AttnResAllReduceWorkspace(65, h, device=device) as ws:
                for b, nb in ((1, 1), (64, 8), (65, 4)):
                    local = torch.Generator(device=device).manual_seed(rank + b)
                    shared = torch.Generator(device=device).manual_seed(b)
                    values = (torch.randn(b, h, device=device, generator=local) / 8).bfloat16()
                    partials = [torch.empty_like(values) for _ in range(8)]
                    dist.all_gather(partials, values)
                    x = ws.input_buffer(0, b) if b != 64 else torch.empty_like(values)
                    x.copy_(values)
                    prefix = values.clone() if b == 64 else None
                    bank = torch.randn(b, nb, h, device=device, generator=shared).bfloat16()
                    cw = torch.randn(h, device=device, generator=shared) / h**0.5
                    weight = torch.full_like(cw, 0.75, dtype=torch.bfloat16)
                    norm, updated = torch.empty_like(x), torch.full_like(x, -17)
                    write = b != 64
                    def call(x=x, prefix=prefix, bank=bank, cw=cw, weight=weight,
                             norm=norm, updated=updated, write=write):
                        ar.fused_nvlink_ar_attnres_rmsnorm(ws, x, prefix, bank, cw, weight,
                                                           norm_out=norm, prefix_out=updated,
                                                           write_prefix_out=write)
                    def verify(sign, partials=partials, prefix=prefix, bank=bank, cw=cw,
                               weight=weight, norm=norm, updated=updated, write=write):
                        ref, new = reference([p * sign for p in partials], prefix, bank, cw, weight)
                        errors = torch.stack(((ref.float() - norm).abs().amax(),
                                              (updated.float() - (new if write else -17)).abs().amax()))
                        dist.all_reduce(errors, op=dist.ReduceOp.MAX)
                        assert errors.max().item() < 0.02

                    call()
                    verify(1)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        for _ in range(185 if h == 512 and b == 1 else 1):
                            call()
                    for sign in (-1, 1, -1):
                        x.copy_(values * sign)
                        norm.fill_(float("nan"))
                        if write:
                            updated.fill_(float("nan"))
                        graph.replay()
                        verify(sign)
                    del graph
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 8,
                    reason="requires eight local CUDA GPUs with peer access")
def test_eight_rank_graph_replay(tmp_path):
    mp.spawn(_gpu_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=8, join=True)
