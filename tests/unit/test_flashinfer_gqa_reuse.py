"""CPU regressions for device-only decode metadata and pinned planning uploads."""

from types import SimpleNamespace

import pytest
import torch

from batchgen.ops.attention import flashinfer_plan as fi
from tests.unit.test_flashinfer_gqa_blackwell import (
    _forbid_host_reads,
    flashinfer_mock as flashinfer_mock,
)


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(fi, "_WORKSPACE_BYTES", 128)
    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)


def forbidden(*args, **kwargs):
    pytest.fail("unexpected host transfer, CPU planning, or GPU execution")


def forbid_device_to(monkeypatch):
    original = torch.Tensor.to

    def checked(value, *args, **kwargs):
        if "device" in kwargs or (args and isinstance(args[0], (str, torch.device, torch.Tensor))):
            forbidden()
        return original(value, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", checked)


def paged(*, rows=2, max_pages=3, lengths=None, **kwargs):
    options = dict(page_size=4, num_q_heads=4, num_kv_heads=2, head_dim=8,
                   dtype=torch.float32, device="cpu", fixed_schedule=True)
    options.update(kwargs)
    return fi.prepare_paged(
        torch.arange(rows + 1, dtype=torch.int32),
        torch.arange(rows * max_pages, dtype=torch.int32).reshape(rows, max_pages),
        torch.ones(rows, dtype=torch.int32) if lengths is None else lengths,
        **options,
    )


def test_fixed_reuse_leaves_all_metadata_untouched(monkeypatch, flashinfer_mock):
    plan = paged()
    saved = [(t.clone(), t.data_ptr(), t._version) for t in
             (plan.query_rows, plan.valid_queries, *plan.metadata)]
    with monkeypatch.context() as m:
        m.setattr(fi, "_paged_kv_metadata", forbidden)
        m.setattr(fi, "_upload", forbidden)
        m.setattr(torch, "repeat_interleave", forbidden)
        m.setattr(torch.Tensor, "copy_", forbidden)
        m.setattr(plan.wrapper, "plan", forbidden)
        forbid_device_to(m)
        assert paged(lengths=torch.tensor([0, 9]), previous=plan) is plan
    for tensor, (value, address, version) in zip(
            (plan.query_rows, plan.valid_queries, *plan.metadata), saved):
        torch.testing.assert_close(tensor, value, rtol=0, atol=0)
        assert tensor.data_ptr() == address and tensor._version == version
    plan.refresh_paged(torch.tensor([[-1, -1, -1], [1, 2, 3]]), torch.tensor([0, 9]))
    torch.testing.assert_close(plan.valid_queries, torch.tensor([False, True]))


@pytest.mark.parametrize("change", [dict(rows=3), dict(max_pages=4), dict(sliding_window=128),
    dict(page_size=8), dict(dtype=torch.bfloat16), dict(device="meta"),
    dict(query_shape=(1, 2)), dict(fixed_schedule=False), dict(softmax_scale=0.25)])
def test_fixed_plan_rebuilds_for_every_signature_change(flashinfer_mock, change):
    first = paged()
    second = paged(previous=first, **change)
    assert second is not first
    assert len(flashinfer_mock) == 2


@pytest.mark.parametrize("qo,table,lengths,page_size,match", [
    ([0, 0, 2], [[1, 2], [3, 4]], [1, 1], 4, "one query"),
    ([0, 1, 2], [[1, 2], [3, 4]], [-1, 1], 4, "capacity"),
    ([0, 1, 2], [[1, 2], [3, 4]], [9, 1], 4, "capacity"),
    ([0, 1, 2], [[1, 2]], [1, 1], 4, "row order"),
    ([0, 1, 2], [[], []], [0, 0], 4, "nonempty"),
    ([0, 1, 2], [[1], [2]], [0, 0], 0, "positive"),
])
def test_fixed_reuse_still_validates_inputs(flashinfer_mock, qo, table, lengths, page_size, match):
    plan = paged(max_pages=2)
    with pytest.raises(ValueError, match=match):
        fi.prepare_paged(torch.tensor(qo), torch.tensor(table, dtype=torch.int32), torch.tensor(lengths),
            page_size=page_size, num_q_heads=4, num_kv_heads=2, head_dim=8,
            dtype=torch.float32, device="cpu", fixed_schedule=True, previous=plan)


@pytest.mark.parametrize("kind", ["paged", "ragged"])
def test_variable_query_layout_uploads_only_changes(monkeypatch, flashinfer_mock, kind):
    qo = torch.tensor([0, 1, 4], dtype=torch.int32)

    def prepare(lengths, previous=None):
        common = dict(num_q_heads=4, num_kv_heads=2, dtype=torch.float32,
                      device="cpu", previous=previous)
        if kind == "ragged":
            return fi.prepare_ragged(qo, torch.cat((lengths.new_zeros(1), lengths.cumsum(0))),
                                     head_dim_qk=8, **common)
        return fi.prepare_paged(qo, torch.tensor([[1, 2], [3, 4]]), lengths,
                                page_size=4, head_dim=8, **common)

    plan = prepare(torch.tensor([5, 0]))
    addresses = (plan.query_rows.data_ptr(), plan.valid_queries.data_ptr())
    uploads = []
    original = fi._upload

    def upload(value, device):
        uploads.append(value.clone())
        return original(value, device)

    monkeypatch.setattr(fi, "_upload", upload)
    assert prepare(torch.tensor([6, 0]), plan) is plan
    assert uploads == []
    assert prepare(torch.tensor([0, 5]), plan) is plan
    assert len(uploads) == 1 and uploads[0].dtype == torch.bool
    # Mutate the caller's indptr in place: cached layout must own a snapshot.
    qo[1] = 3
    uploads.clear()
    assert prepare(torch.tensor([0, 5]), plan) is plan
    assert [x.dtype for x in uploads] == [torch.int64, torch.bool]
    torch.testing.assert_close(plan.query_rows, torch.tensor([0, 0, 0, 1]))
    torch.testing.assert_close(plan.valid_queries, torch.tensor([False, False, False, True]))
    assert addresses == (plan.query_rows.data_ptr(), plan.valid_queries.data_ptr())
    assert len(plan.wrapper.plans) == 4
    if kind == "paged":
        plan.refresh_paged(torch.tensor([[1, 2], [3, 4]]), torch.tensor([5, 0]))
        prepare(torch.tensor([0, 5]), plan)
        torch.testing.assert_close(plan.valid_queries, torch.tensor([False, False, False, True]))


def test_upload_pins_each_cpu_source_before_nonblocking_transfer(monkeypatch):
    sources, pinned = [], []

    def pin(value, *, device, pin_memory):
        assert device == "cpu" and pin_memory
        result = value.new_empty(value.shape)
        sources.append(value)
        pinned.append(result)
        return result

    def transfer(value, device, *, non_blocking):
        assert value is pinned[-1] and device == torch.device("cuda:0") and non_blocking
        return value

    monkeypatch.setattr(torch, "empty_like", pin)
    monkeypatch.setattr(torch.Tensor, "to", transfer)
    source = torch.tensor([1, 2], dtype=torch.int32)
    a, b = fi._upload(source, torch.device("cuda:0")), fi._upload(source, torch.device("cuda:0"))
    assert sources == [source, source] and a is not b


@pytest.fixture
def model_planning(flashinfer_mock):
    from batchgen.models import attention_plans

    manager = SimpleNamespace(config=SimpleNamespace(page_size_tokens=4))
    ps = SimpleNamespace(gpu_paged_kv_manager=manager, flashinfer_plans=None)

    class Attention:
        num_heads, num_kv_heads, head_dim, scale = 4, 2, 8, 0.25

        def __init__(self, window):
            self.sliding_window = window

        def current_phase_state(self):
            return ps

        def bind_step_state(self, *, flashinfer_plans):
            ps.flashinfer_plans = flashinfer_plans

    layers = [SimpleNamespace(self_attn=Attention(window)) for window in (None, 128)]
    return attention_plans, SimpleNamespace(layers=layers), ps, manager


def configure_decode(ps, manager, *, batch, width, max_pages, verify, device="cpu"):
    ps.phase = "decode"
    ps.cur_batch = tuple(range(batch - 1, -1, -1))
    table = torch.arange(batch * max_pages, dtype=torch.int32).reshape(batch, max_pages).flip(0)
    manager.export_cpu_page_table = lambda ids: table
    manager.get_active_page_table = lambda ids: table.to(device)
    ps.cache_seqlens_cpu = tuple(width + i for i in range(batch))
    ps.cache_seqlens = torch.tensor(ps.cache_seqlens_cpu, dtype=torch.int32, device=device)
    if not verify:
        return None, table
    view = SimpleNamespace(
        plan=SimpleNamespace(batch_key=ps.cur_batch, ctx_upper=tuple(range(batch)),
                             kv_token_budgets=(max_pages * 4,) * batch),
        state=SimpleNamespace(cache_seqlens=torch.arange(batch, dtype=torch.int32, device=device)),
        write_widths=torch.full((batch,), width, dtype=torch.int32, device=device),
    )
    return SimpleNamespace(primary=manager, view=view), table


@pytest.mark.parametrize("verify", [False, True])
@pytest.mark.parametrize("width", [1, 3, 7])
def test_decode_reuse_is_device_only_and_matches_old_metadata(model_planning, monkeypatch, verify, width):
    ap, model, ps, manager = model_planning
    context, table = configure_decode(ps, manager, batch=3, width=width, max_pages=4, verify=verify)
    args = dict(device="cpu", dtype=torch.float32, batch=3, query_length=width, verify_context=context)
    ap.prepare_gqa(model, **args)
    previous = ps.flashinfer_plans.copy()
    manager.get_active_page_table = lambda ids: table
    # Change IDs and exact lengths without changing geometry; include empty
    # rows, a full page, a partial page and speculative budget tails.
    table.add_(5)
    if verify:
        context.view.state.cache_seqlens.copy_(torch.tensor([4, 7, 0]))
        context.view.write_widths.copy_(torch.tensor([width, min(2, width), 0]))
        exact = context.view.state.cache_seqlens[:, None] + torch.arange(1, width + 1)
        exact = torch.minimum(exact, (context.view.state.cache_seqlens + context.view.write_widths)[:, None])
        exact = torch.where(context.view.write_widths[:, None] > 0, exact, 0)
    else:
        ps.cache_seqlens.copy_(torch.tensor([width + 4, width + 7, width - 1]))
        exact = ps.cache_seqlens[:, None] - width + torch.arange(1, width + 1)
    expected = fi._paged_kv_metadata(table.repeat_interleave(width, 0), exact.flatten(), 4)
    with monkeypatch.context() as m:
        _forbid_host_reads(m)
        forbid_device_to(m)
        m.setattr(manager, "export_cpu_page_table", forbidden)
        m.setattr(fi, "prepare_paged", forbidden)
        m.setattr(fi, "_cpu_indices", forbidden)
        m.setattr(fi, "_upload", forbidden)
        m.setattr(torch, "tensor", forbidden)
        ap.prepare_gqa(model, **args)
    for window, plan in ps.flashinfer_plans.items():
        assert plan is previous[window]
        for actual, wanted in zip(plan.metadata, expected):
            torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
        torch.testing.assert_close(plan.valid_queries, exact.flatten() > 0, rtol=0, atol=0)
        assert len(plan.wrapper.plans) == 1


@pytest.mark.parametrize("verify", [False, True])
@pytest.mark.parametrize("change", ["batch", "query_length", "same_product", "width", "dtype", "device", "windows"])
def test_decode_replans_on_geometry_changes(model_planning, verify, change):
    ap, model, ps, manager = model_planning
    context, _ = configure_decode(ps, manager, batch=2, width=3, max_pages=3, verify=verify)
    ap.prepare_gqa(model, device="cpu", dtype=torch.float32, batch=2, query_length=3, verify_context=context)
    old = ps.flashinfer_plans.copy()
    batch, width, max_pages, dtype, device = 2, 3, 3, torch.float32, "cpu"
    if change in ("batch", "same_product"):
        batch = 3
    if change in ("query_length", "same_product"):
        width = 2
    if change == "width":
        max_pages = 4
    if change == "dtype":
        dtype = torch.bfloat16
    if change == "device":
        device = "meta"
    if change == "windows":
        for layer in model.layers:
            layer.self_attn.sliding_window = 64
    context, _ = configure_decode(ps, manager, batch=batch, width=width, max_pages=max_pages, verify=verify, device=device)
    ap.prepare_gqa(model, device=device, dtype=dtype, batch=batch, query_length=width, verify_context=context)
    for window, plan in ps.flashinfer_plans.items():
        assert plan is not old.get(window)
        assert plan.signature[-2:] == (max_pages, 4)
        assert plan.signature[0] == batch * width
    assert set(ps.flashinfer_plans) == ({64} if change == "windows" else {None, 128})


@pytest.mark.parametrize("bad", ["length_shape", "length_device", "length_dtype", "table_device", "table_rows"])
def test_decode_rejects_incompatible_live_metadata(model_planning, bad):
    ap, model, ps, manager = model_planning
    configure_decode(ps, manager, batch=2, width=1, max_pages=3, verify=False)
    if bad.startswith("length"):
        ps.cache_seqlens = torch.empty(3 if bad == "length_shape" else 2,
            device="meta" if bad == "length_device" else "cpu",
            dtype=torch.float32 if bad == "length_dtype" else torch.int32)
    else:
        manager.get_active_page_table = lambda ids: torch.empty(
            (3 if bad == "table_rows" else 2, 3), dtype=torch.int32,
            device="meta" if bad == "table_device" else "cpu")
    with pytest.raises(ValueError, match="Blackwell decode"):
        ap.prepare_gqa(model, device="cpu", dtype=torch.float32, batch=2, query_length=1)


@pytest.mark.parametrize("verify", [False, True])
def test_decode_missing_gpu_table_fails_before_cpu_export(model_planning, monkeypatch, verify):
    from tests.test_gpu_page_table_stability import _make_manager

    ap, model, ps, manager = model_planning
    context, _ = configure_decode(ps, manager, batch=2, width=1, max_pages=3, verify=verify)
    manager.get_active_page_table = _make_manager().get_active_page_table
    monkeypatch.setattr(manager, "export_cpu_page_table", forbidden)
    with pytest.raises(RuntimeError, match="GPU page table is not initialized"):
        ap.prepare_gqa(model, device="cpu", dtype=torch.float32, batch=2, query_length=1,
                       verify_context=context)
