"""CPU execution of the verify graph's real segment and transaction boundaries."""
import builtins
import importlib.util
import json
import logging
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from queue import Queue
from textwrap import dedent
from threading import Barrier, Event, Thread, local
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.models.test_kimi_k31_spec_and_kda_rollback import (
    cpu_threads as cpu_threads,
)
from tests.models.test_kimi_k31_spec_and_kda_rollback import (
    fused_verify_fixture,
    pools,
    snapshot,
)

# The shared CPU fixture installs Triton/FLA import shims before model imports.
# isort: split
from batchgen.ops.attention.mla import sparse_dispatch
from batchgen.contracts.spec_algorithm import CaptureSpec
from batchgen.cuda_graph.graph_manager import CUDAGraphManager
from batchgen.eventlog import process as eventlog_process
from batchgen.models.moonshotai.kimi_linear import spec_target
from batchgen.models.moonshotai.kimi_linear import verify_cuda_graph as graph
from batchgen.models.moonshotai.kimi_linear import (
    verify_graph_segment as segment_module,
)
from batchgen.models.spec_verify_contexts import (
    BoundedVerifyWriter,
    bind_serving_spec_counts,
)

pytestmark = pytest.mark.usefixtures("cpu_threads")


@pytest.mark.parametrize("width,tp,ntp,expected", [(4, 8, 1, (2, 8, 1)),
                                                   (5, 8, 2, (4, 20, 3)),
                                                   (4, 2, 3, (2, 8, 4)),
                                                   (3, 2, 7, (8, 24, 12))])
def test_global_bucket_is_identical_for_empty_and_nonempty_groups(width, tp, ntp, expected):
    for batch in range(min(expected[0], ntp * tp // width) + 1):
        assert graph.verify_bucket(batch, width, tp, ntp, (1, 2, 4, 8, 16, 32)) == expected


def test_invalid_global_bucket_is_explicit():
    with pytest.raises(RuntimeError, match="synchronized") as missing:
        graph.verify_bucket(0, 4, 8, None, (1, 2))
    assert not isinstance(missing.value, graph.VerifyGraphUnavailable)
    with pytest.raises(graph.VerifyGraphUnavailable, match="max_bucket=2"):
        graph.verify_bucket(0, 4, 8, 8, (1, 2))
    with pytest.raises(ValueError, match="exceeds synchronized"):
        graph.verify_bucket(3, 4, 8, 1, (1, 2, 4))


def bind_counts(monkeypatch, model, group_rows, *, width, tp_size=8, **kwargs):
    """Use the production binder and its parallel-manager -> model boundary."""
    def set_count(count):
        monkeypatch.setattr(graph.ResidentEPMXFP4MoELayer, "num_tokens_per_rank", count)

    manager = SimpleNamespace(model=model, attn_tp_size=tp_size, set_num_tokens_per_rank=set_count)
    counts = tuple(rows * width for rows in group_rows for _ in range(tp_size))
    bind_serving_spec_counts(manager=manager,
                             counts=counts, device="cpu", **kwargs)
    return manager


@pytest.mark.parametrize("width", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("group_rows,expected", [((0, 32), 32), ((1, 7, 0, 2), 8),
                                                ((0, 1), 1), ((0, 0), 1)])
@pytest.mark.parametrize("binding", ["legacy", "width", "rows"])
def test_real_serving_counts_choose_exact_tp8_bucket(monkeypatch, width, group_rows, expected, binding):
    runner = graph.KimiVerifyGraphRunner.__new__(graph.KimiVerifyGraphRunner)
    runner.width, runner.tp_size, runner.buckets = 5, 8, (1, 2, 4, 8, 16, 32)
    runner.owner = SimpleNamespace(model=SimpleNamespace())
    kwargs = {"width": width} if binding == "width" else {}
    if binding == "rows":
        kwargs["max_group_rows"] = max(group_rows)
    # width here builds the raw counts; kwargs exercise the optional binder API.
    counts = tuple(rows * width for rows in group_rows for _ in range(8))
    manager = SimpleNamespace(model=runner.owner.model, attn_tp_size=8,
        set_num_tokens_per_rank=lambda n: monkeypatch.setattr(graph.ResidentEPMXFP4MoELayer,
                                                             "num_tokens_per_rank", n))
    bind_serving_spec_counts(manager=manager,
                             counts=counts, device="cpu", **kwargs)
    assert graph.ResidentEPMXFP4MoELayer.num_tokens_per_rank == (max(counts) + 7) // 8
    for batch in group_rows:
        assert runner.bucket_for_step(batch, active_width=width) == expected
        assert graph.verify_bucket(batch, 5, 8, graph.ResidentEPMXFP4MoELayer.num_tokens_per_rank,
            runner.buckets, active_width=width, max_group_rows=max(group_rows)) == (
                expected, expected * 5, (expected * 5 + 7) // 8)


def test_serving_count_binding_replaces_previous_width_and_overflow(monkeypatch):
    runner = graph.KimiVerifyGraphRunner.__new__(graph.KimiVerifyGraphRunner)
    runner.width, runner.tp_size, runner.buckets = 5, 8, (1, 2, 4, 8, 16, 32)
    runner.owner = SimpleNamespace(model=SimpleNamespace())
    for width, rows in ((5, 32), (1, 1), (3, 7), (2, 33)):
        bind_counts(monkeypatch, runner.owner.model, (0, rows), width=width)
        if rows == 33:
            for batch in (0, rows):
                with pytest.raises(graph.VerifyGraphUnavailable, match="bound 33 exceeds max_bucket=32"):
                    runner.bucket_for_step(batch, active_width=width)
        else:
            assert runner.bucket_for_step(0, active_width=width) == (32 if rows == 32 else 1 if rows == 1 else 8)


@pytest.mark.parametrize("rank", [0, 8])
def test_serving_control_binds_narrow_widths_without_tp_rounding_slack(monkeypatch, rank):
    from batchgen.worker.spec_serving_stepper import SpecServingControl

    runner = graph.KimiVerifyGraphRunner.__new__(graph.KimiVerifyGraphRunner)
    runner.width, runner.tp_size, runner.buckets = 5, 8, (1, 2, 4, 8, 16, 32)
    runner.owner = SimpleNamespace(model=SimpleNamespace())
    manager = SimpleNamespace(model=runner.owner.model, attn_tp_size=8,
        set_num_tokens_per_rank=lambda n: monkeypatch.setattr(graph.ResidentEPMXFP4MoELayer,
                                                             "num_tokens_per_rank", n))
    control = SpecServingControl(world_size=16, process_group=None, tp_size=8,
        bind_counts=lambda **kw: bind_serving_spec_counts(manager=manager, device="cpu", **kw),
        begin_forward=lambda: None, end_forward=lambda: None, max_draft_k=4,
        rank=rank, tp_group=object())
    for maximum in (32, 1):
        batch = maximum if rank else 0
        monkeypatch.setattr(control, "_gather", lambda n, m=maximum, **_: [0] * 8 + [m] * 8)
        control.bind_rows(batch)
        monkeypatch.setattr(control, "_gather", lambda n, **_: pytest.fail("per-forward host collective"))
        for width in (5, 1, 2, 3, 4):
            control.begin_step()
            control.bind_tokens(batch * width, width=width)
            assert runner.bucket_for_step(batch, active_width=width) == maximum
            control.end_step()


def test_serving_counts_publish_exact_rows_to_manager_hook():
    rows = []
    manager = SimpleNamespace(set_spec_verify_group_rows=rows.append)
    for kwargs in ({"width": 3}, {"width": 3, "max_group_rows": 9}, {"max_group_rows": 0}, {}):
        bind_serving_spec_counts(manager=manager,
                                 counts=(0, 21), device="cpu", **kwargs)
    assert rows == [7, 9, 0]


@pytest.mark.parametrize("width", [0, -1, 1.5, True])
def test_serving_counts_reject_invalid_width_before_binding(width):
    manager = SimpleNamespace(model=SimpleNamespace(),
        set_spec_verify_group_rows=lambda rows: pytest.fail("invalid counts were published"))
    with pytest.raises(ValueError, match="verify width must be a positive int"):
        bind_serving_spec_counts(manager=manager,
                                 counts=(0, 6), device="cpu", width=width)
    assert not hasattr(manager.model, "_spec_verify_counts")


@pytest.mark.parametrize("rows", [None, 3])
def test_serving_counts_reject_any_ragged_rank_before_binding(rows):
    manager = SimpleNamespace(model=SimpleNamespace(),
        set_spec_verify_group_rows=lambda rows: pytest.fail("ragged counts were published"))
    with pytest.raises(ValueError, match="rank token counts must be exact multiples"):
        bind_serving_spec_counts(manager=manager,
            counts=(0, 4, 9), device="cpu", width=3, max_group_rows=rows)
    assert not hasattr(manager.model, "_spec_verify_counts")


def test_legacy_ragged_counts_are_rejected_when_verify_width_is_known():
    model = SimpleNamespace(_spec_verify_counts=((0, 4, 9), None))
    with pytest.raises(ValueError, match="rank token counts must be exact multiples"):
        graph.synchronized_verify_rows(model, 3)


@pytest.mark.parametrize("capability", [None, False, True])
def test_rank_count_device_depends_on_manager_capability(capability):
    published = []
    manager = SimpleNamespace(set_rank_token_counts=published.append)
    if capability is not None:
        manager.rank_token_counts_on_cpu = capability
    host = torch.tensor([0, 6], dtype=torch.int64)
    bind_serving_spec_counts(manager=manager,
        counts=(0, 6), device="meta", host_counts=host, width=3)
    assert published[0].device.type == ("cpu" if capability else "meta")
    if capability:
        assert published[0] is host


@pytest.mark.parametrize("width", [1, 2, 3, 4, 5])
def test_legacy_tp_rounded_counts_use_active_width(width):
    assert graph.verify_bucket(32, 5, 8, (32 * width + 7) // 8, (1, 2, 4, 8, 16, 32),
                                active_width=width) == (32, 160, 20)


@pytest.mark.parametrize("active_width", [0, 6, -1, 1.5, True])
def test_invalid_active_width_is_refused(active_width):
    with pytest.raises(ValueError, match="active verify width"):
        graph.verify_bucket(0, 5, 8, 1, (1, 2), active_width=active_width)


@pytest.mark.parametrize("rows", [-1, 1.5, True])
def test_invalid_exact_group_rows_are_refused(rows):
    with pytest.raises(ValueError, match="nonnegative int"):
        graph.verify_bucket(0, 5, 8, 1, (1, 2), max_group_rows=rows)


def test_local_batch_cannot_exceed_exact_group_rows():
    with pytest.raises(ValueError, match="exceeds synchronized"):
        graph.verify_bucket(2, 5, 8, 1, (1, 2), active_width=1, max_group_rows=1)


class CpuGraphs:
    """Execute the captured segment at replay, retaining static buffer identities."""
    def __init__(self, bucketing, *, device):
        self._graphs, self._segments = {}, {}
        self._static_inputs, self._static_input_fill_values = {}, {}
        self.bucketing = bucketing
        self.device = device

    def register_segment(self, name, segment):
        self._graphs[name] = {}
        self._segments[name] = segment
        self._static_inputs[name] = {}
        self._static_input_fill_values[name] = {}

    prepare_static_inputs = CUDAGraphManager.prepare_static_inputs

    def warmup_and_capture_buckets(self, buckets):
        for b in buckets:
            segment = self._segments["kimi_verify"]
            segment.setup_static_buffers(b)
            inputs = self._static_inputs["kimi_verify"][b]
            for _ in range(3):
                segment.forward(**inputs)
            self._graphs["kimi_verify"][b] = SimpleNamespace(static_inputs=inputs)

    def replay(self, name, batch_size, **inputs):
        static = self._graphs[name][batch_size].static_inputs
        for k, v in inputs.items():
            static[k].zero_()
            static[k][:len(v)].copy_(v)
        return self._segments[name].forward(**static)

    def drop_bucket(self, bucket):
        for g in self._graphs.values():
            g.pop(bucket, None)
        for inputs in self._static_inputs.values():
            inputs.pop(bucket, None)
        for fill_values in self._static_input_fill_values.values():
            fill_values.pop(bucket, None)


def capture_graph(runner):
    runner.prepare_capture()
    runner.capture()
    runner.check_capture_budget()


def graph_fixture(monkeypatch, *, stream_kind="post_layer_partial_sum"):
    fixture = fused_verify_fixture(monkeypatch, batch=4, width=3)
    fixture.mgr.allocate_spec_checkpoint_workspace(4, 3)
    fixture.interface._ffn_ops = {l.layer_idx: l.mlp for l in fixture.model.model.layers}
    for layer in fixture.model.model.layers:
        layer._run_ffn = lambda x, layer=layer: layer.mlp(x)
        if not layer.is_linear_attn:
            layer.self_attn.indexer = SimpleNamespace(index_head_dim=4)
        resident = graph.ResidentEPMXFP4MoELayer.__new__(graph.ResidentEPMXFP4MoELayer)
        resident.world_size = 2
        resident.shard = SimpleNamespace(num_local=2, N=256, K_latent=256)
        resident.comm = SimpleNamespace(disabled=False)
        layer.block_sparse_moe = SimpleNamespace(
            _resident_ep_moe=resident, attn_tp_size=2, attn_tp_rank=0,
            top_k=16, layer=layer)
    pool_ids, calls = [], []

    class MoE:
        def __init__(self, moe, resident, pool, *, device):
            self.resident, self.moe = resident, moe
            self.pool = pool
            pool_ids.append(id(pool))

        def forward(self, *, padded, local, num_valid_tokens):
            calls.append((padded.clone(), local.clone(), num_valid_tokens.clone()))
            return {"moe_output": self.moe.layer._run_ffn(padded)}

    def decode(*args, **kwargs):
        states = (args[16], args[3], args[4], args[5])
        live = args[17] >= 0
        for delta, state in enumerate(states, 1):
            state.add_(live.reshape((-1,) + (1,) * (state.ndim - 1)) * delta)
        return torch.where(live[:, None], args[0][:, :8] + states[0].flatten(1)[:, :8], 0)

    def dsa(attn, hidden, *, layer_idx, **inputs):
        b, width = hidden.shape[:2]
        k = hidden[..., :6].unsqueeze(2).contiguous()
        index = hidden[..., :4].unsqueeze(2).to(torch.float8_e4m3fn)
        scales = hidden[..., 0].float().contiguous()
        writer = inputs.get("kv_writer")
        if writer is not None:
            writer(layer_idx, k)
            writer(layer_idx, index, scales=scales, auxiliary=True)
        else:
            for row in range(int(inputs["num_valid_sequences"][0])):
                for step in range(int(inputs["valid_token_widths"][row])):
                    pos = int(inputs["start_positions"][row]) + step
                    page = int(inputs["page_table"][row, pos // 8])
                    inputs["blocked_k"][page, pos % 8].copy_(k[row, step])
                    aux = int(inputs["aux_page_table"][row, pos // 8])
                    inputs["aux_blocked_k"][aux, pos % 8].copy_(index[row, step].float())
        return graph.KimiDsaGraphStep(hidden * .01, k, index, scales)

    monkeypatch.setattr(graph, "K3MoEGraphSegment", MoE)
    monkeypatch.setattr(graph, "CUDAGraphManager", CpuGraphs)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(fixture.fused, "coverage_gap", lambda *a: None)
    monkeypatch.setattr(fixture.fused, "kda_fused_decode", decode)
    monkeypatch.setattr(segment_module, "dsa_verify_multi_token", dsa)
    monkeypatch.setattr(graph.ResidentEPMXFP4MoELayer, "num_tokens_per_rank", 5)
    metadata = {l.layer_idx: dict(
        start_positions=torch.zeros(1, dtype=torch.int32), valid_token_widths=torch.zeros(1, dtype=torch.int32),
        num_valid_sequences=torch.zeros(1, dtype=torch.int32),
        page_table=torch.zeros(1, 2, dtype=torch.int32), aux_page_table=torch.zeros(1, 2, dtype=torch.int32),
        blocked_k=torch.full((8, 8, 1, 6), 13.), aux_blocked_k=torch.full((8, 8, 1, 4), 17.),
        page_size_tokens=8, aux_page_size=8, max_seqlen=16)
        for l in fixture.model.model.layers if not l.is_linear_attn}
    spec = CaptureSpec((0, 2), stream_kind=stream_kind)
    runner = graph.KimiVerifyGraphRunner(fixture.interface, width=3, buckets=(1, 2, 4), metadata=metadata,
                                        capture_spec=spec, context_factory=spec_target._VerifyContext)
    fixture.runner, fixture.capture_spec = runner, spec
    fixture.dsa, fixture.pool_ids, fixture.moe_calls = dsa, pool_ids, calls
    return fixture


def transaction(fixture, batch, width=None):
    r = fixture.runner
    w = r.width if width is None else width
    slots = torch.tensor([2, 5, 1][:batch], dtype=torch.int32)
    seen = []
    def capture(*args, **kw):
        seen.append((args, kw))
    def write(*args, **kw):
        pytest.fail("graph replay double-wrote paged KV")
    metadata = {}
    for idx, row in r.metadata.items():
        metadata[idx] = dict(row, start_positions=torch.tensor([2, 1, 4][:batch], dtype=torch.int32),
                             valid_token_widths=torch.full((batch,), w, dtype=torch.int32),
                             num_valid_sequences=torch.tensor([batch], dtype=torch.int32),
                             page_table=torch.tensor([[1, 2], [3, 4], [5, 6]][:batch], dtype=torch.int32).reshape(batch, 2),
                             aux_page_table=torch.tensor([[1, 2], [3, 4], [5, 6]][:batch], dtype=torch.int32).reshape(batch, 2),
                             kv_writer=write, writer_capture=capture)
    ctx = spec_target._VerifyContext(fixture.interface, fixture.mgr, slots, batch, w, "checkpoint",
                                    metadata, fixture.dsa, torch.full((batch,), r.width, dtype=torch.int32))
    fixture.interface._pending = ctx
    return ctx, seen


@pytest.mark.parametrize("batch", [0, 1, 3])
@pytest.mark.parametrize("stream_kind", ["post_layer_partial_sum", "attn_res"])
def test_capture_replay_padding_commit_and_offload(monkeypatch, batch, stream_kind):
    f = graph_fixture(monkeypatch, stream_kind=stream_kind)
    r = f.runner
    before = snapshot(f.mgr)
    kv_before = [(m["blocked_k"].clone(), m["aux_blocked_k"].clone()) for m in r.metadata.values()]
    with torch.no_grad():
        capture_graph(r)
        assert all(torch.equal(a, b) for a, b in zip(before, pools(f.mgr)))
        for row, (p, a) in zip(r.metadata.values(), kv_before):
            assert torch.equal(row["blocked_k"], p) and torch.equal(row["aux_blocked_k"], a)
        ctx, seen = transaction(f, batch)
        ids = torch.arange(batch * 3).reshape(batch, 3) % 24
        hidden, taps = r.replay(ctx, input_ids=ids, inputs_embeds=None,
                                capture_spec=f.capture_spec, capture_buffers=None)
        assert hidden.shape == (batch, 3, 8)
        assert f.interface.lm_head(hidden).shape == (batch, 3, 24)
        assert set(taps) == {0, 2}
        assert all(step.attn_output.shape == (batch, 3, 8) for step in ctx.mla_outputs.values())
        static = r.segment.contexts[4]
        assert static.slots[batch:].tolist() == [r.scratch_slot] * (4 - batch)
        assert static._work_slots.tolist() == list(range(batch)) + [-1] * (4 - batch)
        assert static.valid_token_widths[batch:].tolist() == [0] * (4 - batch)
        assert r.num_valid_sequences.tolist() == [batch]
        for row in static.mla_inputs.values():
            assert row["start_positions"][batch:].eq(0).all()
            assert row["valid_token_widths"][batch:].eq(0).all()
        assert all(torch.equal(a, b) for a, b in zip(before, pools(f.mgr)))
        for row, (p, a) in zip(r.metadata.values(), kv_before):
            # Page zero would be corrupted if even one padding token wrote.
            assert torch.equal(row["blocked_k"][0], p[0])
            assert torch.equal(row["aux_blocked_k"][0], a[0])
            assert torch.equal(row["blocked_k"][7], p[7])
        assert len(seen) == 2 * len(r.metadata)
        assert all(args[1].shape[:2] == (batch, 3) for args, _ in seen)
        for physical in range(f.mgr.config.num_kda_layers):
            for work, checkpoint in zip(r.work, ctx.workspace.layer(physical)):
                for step in range(3):
                    torch.testing.assert_close(checkpoint[batch:, step], work[batch:], rtol=0, atol=0)
        wanted = snapshot(f.mgr)
        counts = torch.tensor([0, 2, 3][:batch], dtype=torch.int32)
        for row, count in enumerate(counts.tolist()):
            if count:
                for target, checkpoint in zip(wanted, ctx.workspace.tensors()):
                    target[:, ctx.slots[row]].copy_(checkpoint[:, row, count - 1])
        ctx.commit(counts)
        for actual, expected in zip(pools(f.mgr), wanted):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(set(f.pool_ids)) == 1
    assert len({c._fused_work[0].untyped_storage()._cdata for c in r.segment.contexts.values()}) == 1
    assert 0 < r.allocated_bytes < graph.GRAPH_MEMORY_LIMIT_BYTES


@pytest.mark.parametrize("stream_kind", ["post_layer_partial_sum", "attn_res"])
def test_graph_body_matches_eager_hidden_taps_and_callable_lm_head(monkeypatch, stream_kind):
    f = graph_fixture(monkeypatch, stream_kind=stream_kind)
    r = f.runner
    with torch.no_grad():
        capture_graph(r)
        ctx, _ = transaction(f, 3)
        ids = torch.tensor([[1, 3, 4], [2, 5, 6], [8, 7, 1]])
        hidden, taps = r.replay(ctx, input_ids=ids, inputs_embeds=None,
                                capture_spec=f.capture_spec, capture_buffers=None)
        hidden, taps = hidden.clone(), {i: t.clone() for i, t in taps.items()}
        checkpoints = tuple(t[:, :3].clone() for t in ctx.workspace.tensors())
        ctx.close()
        metadata = {i: {k: v for k, v in row.items() if k not in ("kv_writer", "writer_capture")}
                    for i, row in ctx.mla_inputs.items()}
        eager = f.interface.verify_multi_token(
            input_ids=ids, slot_indices=ctx.slots, checkpoint_budget_bytes=10**9,
            mla_verify_inputs=metadata, mla_verify_fn=f.dsa, capture_spec=f.capture_spec,
            valid_token_widths=torch.full((3,), 3, dtype=torch.int32))
        torch.testing.assert_close(hidden, eager.hidden_states, rtol=0, atol=1e-5)
        for i in taps:
            torch.testing.assert_close(taps[i], eager.captured_hidden_states[i], rtol=0, atol=1e-5)
        for actual, expected in zip(eager._context.workspace.tensors(), checkpoints):
            torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)
        calls = []
        hook = f.model.lm_head.register_forward_pre_hook(lambda m, args: calls.append(args[0].shape))
        logits = f.interface.lm_head(hidden)
        hook.remove()
        assert calls == [torch.Size([9, 1, 8])]
        torch.testing.assert_close(logits, eager.logits, rtol=0, atol=1e-5)
        eager.abort()


def test_capture_only_writer_never_updates_device_pages():
    events = []
    manager = SimpleNamespace(update_layer_decode_tokens=lambda *a, **k: pytest.fail("duplicate KV write"))
    view = SimpleNamespace()
    writer = BoundedVerifyWriter(view, manager, manager, lambda *a, **kw: events.append((a, kw)))
    k = torch.ones(2, 3, 1, 4)
    writer.capture_only(4, k)
    writer.capture_only(4, k, scales=torch.ones(2, 3), auxiliary=True)
    assert len(events) == 2 and events[0][0] == (view,)
    assert events[1][1]["auxiliary"] is True


def test_capture_coverage_gap_is_fatal(monkeypatch, caplog):
    f = graph_fixture(monkeypatch)
    monkeypatch.setattr(f.fused, "coverage_gap", lambda *a: "test unsupported layout")
    with pytest.raises(graph.VerifyGraphUnavailable, match="fused KDA test unsupported layout"):
        capture_graph(f.runner)
    assert "using eager checkpoint verify" not in caplog.text


def test_interface_uses_prepared_graph_without_calling_eager_model(monkeypatch):
    f = graph_fixture(monkeypatch)
    with torch.no_grad():
        capture_graph(f.runner)
    ctx, seen = transaction(f, 3)
    slots, metadata = ctx.slots, ctx.mla_inputs
    ctx.close()
    ids = torch.tensor([[1, 3, 4], [2, 5, 6], [8, 7, 1]])
    previous = torch.Tensor.is_cuda
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: t is ids or previous.fget(t)))
    monkeypatch.setattr(f.model.model, "forward", lambda *a, **k: pytest.fail("eager model invoked"))
    f.interface.verify_graph = f.runner
    result = f.interface.verify_multi_token(
        input_ids=ids, slot_indices=slots, checkpoint_budget_bytes=10**9,
        mla_verify_inputs=metadata, capture_spec=f.capture_spec)
    assert result.logits.shape == (3, 3, 24)
    assert len(seen) == 2 * len(metadata)
    result.abort()


@pytest.mark.parametrize("failure", ["bucket", "capture_spec", "writer"])
def test_interface_replay_refusal_is_fatal_and_closes_transaction(monkeypatch, caplog, failure):
    f = graph_fixture(monkeypatch)
    with torch.no_grad():
        capture_graph(f.runner)
    ctx, seen = transaction(f, 1)
    slots, metadata = ctx.slots, ctx.mla_inputs
    ctx.close()
    spec = f.capture_spec
    if failure == "bucket":
        monkeypatch.setattr(graph.ResidentEPMXFP4MoELayer, "num_tokens_per_rank", 50)
    elif failure == "capture_spec":
        spec = CaptureSpec((1,))
    else:
        for row in metadata.values():
            row.pop("writer_capture")
    ids = torch.tensor([[1, 2, 3]])
    previous = torch.Tensor.is_cuda
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: t is ids or previous.fget(t)))
    monkeypatch.setattr(f.model.model, "forward", lambda *a, **k: pytest.fail("eager model invoked"))
    f.interface.verify_graph = f.runner
    before = snapshot(f.mgr)
    for _ in range(2):
        with pytest.raises(graph.VerifyGraphUnavailable):
            f.interface.verify_multi_token(input_ids=ids, slot_indices=slots,
                checkpoint_budget_bytes=10**9, mla_verify_inputs=metadata, capture_spec=spec)
        assert f.interface._pending is None
    assert not seen
    assert all(torch.equal(a, b) for a, b in zip(before, pools(f.mgr)))
    assert "using eager checkpoint verify" not in caplog.text


@pytest.mark.parametrize("reason", [None, "verify graph was not prepared before readiness",
                                    "coverage_gap: test unsupported layout"])
@pytest.mark.parametrize("input_kind", ["input_ids", "inputs_embeds"])
def test_interface_unprepared_graph_is_fatal_and_closes_transaction(
        monkeypatch, caplog, reason, input_kind):
    f = graph_fixture(monkeypatch)
    inputs = torch.tensor([[1, 2, 3]]) if input_kind == "input_ids" else torch.zeros(1, 3, 8)
    previous = torch.Tensor.is_cuda
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: t is inputs or previous.fget(t)))
    monkeypatch.setattr(f.model.model, "forward", lambda *a, **k: pytest.fail("eager model invoked"))
    f.interface._graph_unavailable_reason = reason
    expected = reason or "Kimi verify CUDA graphs were not prewarmed before checkpoint verify"
    before = snapshot(f.mgr)
    for _ in range(2):
        ctx, seen = transaction(f, 1)
        slots, metadata = ctx.slots, ctx.mla_inputs
        ctx.close()
        with pytest.raises(graph.VerifyGraphUnavailable) as caught:
            f.interface.verify_multi_token(**{input_kind: inputs}, slot_indices=slots,
                checkpoint_budget_bytes=10**9, mla_verify_inputs=metadata)
        assert str(caught.value) == expected
        assert f.interface._pending is None
        assert not seen
    assert all(torch.equal(a, b) for a, b in zip(before, pools(f.mgr)))
    assert not caplog.records


@pytest.mark.parametrize("failure", ["width", "bucket", "writer", "moved_pool", "capture_spec"])
def test_replay_refuses_before_mutating_state(monkeypatch, failure):
    f = graph_fixture(monkeypatch)
    with torch.no_grad():
        capture_graph(f.runner)
    ctx, seen = transaction(f, 1)
    before = snapshot(f.mgr)
    spec = f.capture_spec
    if failure == "width":
        ctx.width = 2
    elif failure == "bucket":
        monkeypatch.setattr(graph.ResidentEPMXFP4MoELayer, "num_tokens_per_rank", 50)
    elif failure == "writer":
        for row in ctx.mla_inputs.values():
            row.pop("writer_capture")
    elif failure == "moved_pool":
        next(iter(ctx.mla_inputs.values()))["blocked_k"] = next(iter(ctx.mla_inputs.values()))["blocked_k"].clone()
    else:
        spec = CaptureSpec((1,))
    with pytest.raises(RuntimeError):
        f.runner.replay(ctx, input_ids=torch.tensor([[1, 2, 3]]), inputs_embeds=None,
                        capture_spec=spec, capture_buffers=None)
    assert not seen
    assert all(torch.equal(a, b) for a, b in zip(before, pools(f.mgr)))
    ctx.close()


@pytest.mark.parametrize("defer", [False, True])
def test_capture_summary_keeps_capture_time_values(monkeypatch, caplog, defer):
    runner = graph_fixture(monkeypatch).runner
    runner.prepare_capture()
    runner.allocated_bytes, runner.cuda_reserved_bytes, runner.result_bytes = 101, 202, 303
    caplog.set_level(logging.INFO)
    with eventlog_process.defer_startup_logs() if defer else nullcontext():
        runner.log_capture_summary()
        if defer:
            assert not caplog.records
            runner.allocated_bytes = runner.cuda_reserved_bytes = runner.result_bytes = 0
        else:
            assert len(caplog.records) == 2
    eventlog_process.flush_deferred_startup_logs()
    pool, memory = caplog.messages
    assert pool.startswith("K3MoEGraphBufferPool: allocated")
    assert "static=101 bytes" in memory
    assert "reserved=202 bytes" in memory
    assert "one result=303 bytes" in memory


def test_static_memory_estimate_matches_cpu_allocations(monkeypatch):
    f = graph_fixture(monkeypatch)
    with torch.no_grad():
        capture_graph(f.runner)
    assert f.runner.estimated_static_bytes == f.runner.allocated_bytes


def test_startup_memory_budget_rejects_before_allocating(monkeypatch):
    f = graph_fixture(monkeypatch)
    monkeypatch.setattr(graph, "GRAPH_MEMORY_LIMIT_BYTES", 1)
    monkeypatch.setattr(graph, "K3MoEGraphBufferPool", lambda **kw: pytest.fail("over-budget allocation"))
    with pytest.raises(graph.VerifyGraphUnavailable, match="static buffers and one result require"):
        graph.KimiVerifyGraphRunner(f.interface, width=3, buckets=(1, 2, 4), metadata=f.runner.metadata,
                                    capture_spec=f.capture_spec, context_factory=spec_target._VerifyContext)


@pytest.mark.parametrize("reason", ["tp", "resident", "full_rank", "capture"])
def test_graph_eligibility_refuses_exact_reason(monkeypatch, reason):
    f = graph_fixture(monkeypatch)
    spec = f.capture_spec
    if reason == "tp":
        for layer in f.model.model.layers:
            layer.block_sparse_moe.attn_tp_size = 1
        match = "tp_size > 1"
    elif reason == "resident":
        f.model.model.layers[0].block_sparse_moe._resident_ep_moe = None
        match = "non-resident MXFP4 MoE at layer 0"
    elif reason == "full_rank":
        f.model.model.layers[0].self_attn.use_full_rank_gate = False
        match = "full-rank fused KDA unavailable at layer 0"
    else:
        f.model.model.use_attn_residuals = False
        spec, match = CaptureSpec((0,), stream_kind="attn_res"), "requires Block AttnRes"
    with pytest.raises(graph.VerifyGraphUnavailable, match=match):
        graph.KimiVerifyGraphRunner(f.interface, width=3, buckets=(1, 2, 4), metadata=f.runner.metadata,
                                    capture_spec=spec, context_factory=spec_target._VerifyContext)


@pytest.fixture
def startup_distributed(monkeypatch):
    state = SimpleNamespace(group=object(), created=[], gathered=[], peer=(None, None))
    monkeypatch.setattr(graph, "_startup_consensus_group", None)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "group", SimpleNamespace(WORLD=object()))

    def new_group(*, backend):
        assert backend == "gloo"
        state.created.append(state.group)
        return state.group

    def get_backend(group):
        assert group is state.group
        return "gloo"

    def gather(payloads, local, *, group):
        assert group is state.group
        assert group is not torch.distributed.group.WORLD
        state.gathered.append(local)
        payloads[:] = [local, state.peer]

    monkeypatch.setattr(torch.distributed, "new_group", new_group)
    monkeypatch.setattr(torch.distributed, "get_backend", get_backend)
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    return state


@pytest.mark.parametrize("device,initialized,world_size", [
    ("cpu", True, 2), ("cuda", False, 2), ("cuda", True, 1),
])
def test_startup_consensus_without_distributed_cuda(monkeypatch, device, initialized, world_size):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: initialized)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: world_size)
    def unexpected(*a, **k):
        pytest.fail("no process group or collective needed")
    monkeypatch.setattr(torch.distributed, "new_group", unexpected)
    monkeypatch.setattr(torch.distributed, "all_gather_object", unexpected)
    device = torch.device(device)
    assert graph.prepare_startup_consensus_group(device) is None
    for reason in (None, "local failure"):
        assert graph.startup_graph_consensus(reason, device, buckets=(1, 2)) == reason


def test_startup_group_cache_tracks_default_pg_lifecycle(monkeypatch, startup_distributed):
    state = startup_distributed
    device = torch.device("cuda")
    first = graph.prepare_startup_consensus_group(device)
    assert graph.prepare_startup_consensus_group(torch.device("cuda:1")) is first
    assert state.created == [first]
    # Reinitializing the default PG at the same size must create a new group.
    monkeypatch.setattr(torch.distributed.group, "WORLD", object())
    state.group = object()
    second = graph.prepare_startup_consensus_group(device)
    assert second is not first
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 3)
    state.group = object()
    third = graph.prepare_startup_consensus_group(device)
    assert third is not second
    assert state.created == [first, second, third]


def test_startup_consensus_propagates_other_rank_coverage_miss(startup_distributed):
    startup_distributed.peer = ("fused KDA extension missing", None)
    assert graph.startup_graph_consensus(None, torch.device("cuda")) == "rank 1: fused KDA extension missing"
    assert startup_distributed.created == [startup_distributed.group]
    assert startup_distributed.gathered == [(None, None)]


@pytest.mark.parametrize("explicit_group", [False, True])
@pytest.mark.parametrize("peer_ladder", [(1, 2, 4), (1, 2), (1, 4, 2), None])
def test_startup_consensus_compares_exact_ladders(startup_distributed, explicit_group, peer_ladder):
    state = startup_distributed
    state.peer = (None, peer_ladder)
    reason = graph.startup_graph_consensus(
        None, torch.device("cuda"), buckets=[1, 2, 4],
        group=state.group if explicit_group else None,
    )
    assert state.gathered == [(None, (1, 2, 4))]
    assert state.created == ([] if explicit_group else [state.group])
    if peer_ladder == (1, 2, 4):
        assert reason is None
    else:
        assert reason == f"divergent verify graph bucket ladders across ranks: {[(1, 2, 4), peer_ladder]}"


@pytest.mark.parametrize("local_reason,expected", [
    (None, "rank 1: peer OOM"), ("local OOM", "rank 0: local OOM"),
])
def test_startup_consensus_failures_precede_ladder_check(startup_distributed, local_reason, expected):
    startup_distributed.peer = ("peer OOM", None)
    assert graph.startup_graph_consensus(
        local_reason, torch.device("cuda"), buckets=(1, 2, 4),
    ) == expected


@pytest.mark.parametrize("backend", [None, "nccl"])
def test_startup_consensus_never_uses_default_nccl(monkeypatch, startup_distributed, backend):
    monkeypatch.setattr(graph, "prepare_startup_consensus_group", lambda device: None)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda group: backend)
    with pytest.raises(RuntimeError, match="requires a CPU/Gloo group"):
        graph.startup_graph_consensus(
            "local OOM", torch.device("cuda"),
            group=startup_distributed.group if backend else None,
        )
    assert not startup_distributed.gathered


def test_fresh_spec_target_import_precedes_prewarm_with_logging_lock_held(tmp_path):
    # Collection imports both modules for the CPU graph fixtures. Start a new
    # interpreter so an earlier test cannot hide a first-use logger lookup.
    script = dedent("""
        import logging
        import sys
        from concurrent.futures import ThreadPoolExecutor
        from pathlib import Path

        import pytest
        import torch
        from tests.triton_cpu_stub import install_triton_cpu_stub
        from tests.kimi_k31_dsa_refs import install_fla_shim
        install_triton_cpu_stub()
        install_fla_shim()

        from tests.integration.test_live_serving_worker_spec_wiring import checkpoint, startup
        package = "batchgen.models.moonshotai.kimi_linear"
        modules = [f"{package}.{name}" for name in ("spec_target", "verify_cuda_graph", "moe_cuda_graph_segments")]
        assert all(name not in sys.modules for name in modules)
        with pytest.MonkeyPatch.context() as patch:
            startup(patch, algorithm="eagle3", model="moonshotai/Kimi-K3.1-Pro",
                    path=checkpoint(Path(sys.argv[1]), "eagle3"))
        for name in modules:
            assert sys.modules[name].logger is logging.Logger.manager.loggerDict[name]

        from batchgen.eventlog import process
        from tests.models.test_kimi_verify_graph import prewarm_cpu_graph
        torch.set_num_threads(1)
        with pytest.MonkeyPatch.context() as patch, ThreadPoolExecutor(max_workers=1) as pool:
            fixture, args = prewarm_cpu_graph(patch)
            with process.defer_startup_logs():
                logging._acquireLock()
                try:
                    prewarm = pool.submit(fixture.interface.prewarm_verify_graphs, **args)
                    assert prewarm.result(timeout=5)
                finally:
                    logging._releaseLock()
            assert process.flush_deferred_startup_logs()
    """)
    subprocess.run([sys.executable, "-c", script, str(tmp_path)], check=True, timeout=45)


def prewarm_cpu_graph(monkeypatch):
    f = graph_fixture(monkeypatch)
    metadata = f.runner.metadata

    def kv_cache(key, table):
        return SimpleNamespace(
            config=SimpleNamespace(page_size_tokens=8),
            get_layer_kv_cache=lambda idx: (metadata[idx][key], None),
            get_cuda_graph_page_table_storage=lambda: next(iter(metadata.values()))[table],
        )

    # Enter the CUDA startup path with CPU-backed model, KV and scratch tensors.
    f.mgr.device = torch.device("cuda")
    f.interface.checkpoint_budget_bytes = 10**9
    zeros = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda *a, **kw: zeros(*a, **dict(kw, device="cpu")))
    args = dict(primary=kv_cache("blocked_k", "page_table"),
                auxiliary=kv_cache("aux_blocked_k", "aux_page_table"),
                width=3, max_batch=1, max_seqlen=16, capture_spec=f.capture_spec)
    return f, args


@pytest.mark.parametrize("over_budget", [False, True])
def test_prewarm_logs_only_after_both_ranks_pass_budget(
        monkeypatch, startup_distributed, caplog, over_budget):
    ranks = [prewarm_cpu_graph(monkeypatch) for _ in range(2)]
    # Exercise the production capture manager, including optional memory diagnostics.
    monkeypatch.setattr(graph, "CUDAGraphManager", CUDAGraphManager)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", object)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", object)
    monkeypatch.setattr(torch.cuda, "graph", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setenv("BATCHGEN_CUDA_GRAPH_MEMORY_DIAG", "1")
    snapshot = dict(free_bytes=1, total_bytes=2, used_bytes=1, allocated_bytes=1, reserved_bytes=1)
    monkeypatch.setattr(CUDAGraphManager, "_capture_memory_snapshot", lambda self: snapshot)

    rank = local()
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device:
                        graph.GRAPH_MEMORY_LIMIT_BYTES if over_budget and rank.index == 1 else 0)
    graph.prepare_startup_consensus_group(torch.device("cuda"))
    rendezvous = Barrier(2, timeout=10)
    votes, events = [[], []], [[], []]

    def gather(payloads, payload, *, group):
        current = votes[rank.index]
        current.append(payload)
        index = len(current) - 1
        rendezvous.wait()
        payloads[:] = [peer[index] for peer in votes]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    consensus = graph.startup_graph_consensus

    def agree(reason, device, **kwargs):
        result = consensus(reason, device, **kwargs)
        events[rank.index].append("preflight" if kwargs.get("buckets") else "budget")
        return result

    # Both simulated ranks share a process, including its once-per-phase announcement.
    monkeypatch.setattr(sparse_dispatch, "_ANNOUNCED", set())
    monkeypatch.setattr(sparse_dispatch, "_DEFERRED_ANNOUNCES", [])
    monkeypatch.setattr(sparse_dispatch, "_BACKEND", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    kernel = Mock(return_value=None)
    monkeypatch.setattr(sparse_dispatch, "_fa3_sparse", kernel)
    query = torch.zeros(1, 1, 2, 4)
    rows = torch.zeros(1, 3, dtype=torch.int32)
    lengths = torch.ones(1, dtype=torch.int32)

    def sparse_decode():
        sparse_dispatch.sparse_mla_decode(query, query, query, rows, lengths, 1.0)

    fixture_dsa = segment_module.dsa_verify_multi_token

    def dsa(*args, **kwargs):
        sparse_decode()
        return fixture_dsa(*args, **kwargs)

    monkeypatch.setattr(segment_module, "dsa_verify_multi_token", dsa)
    root = logging.getLogger()

    def record_root(record):
        events[rank.index].append(record.getMessage())
        return True

    def record_log(record):
        if record.name.startswith("batchgen."):
            events[rank.index].append(record.getMessage().partition(":")[0])
        return True

    monkeypatch.setattr(spec_target, "startup_graph_consensus", agree)
    caplog.set_level(logging.DEBUG)
    root.addFilter(record_root)
    caplog.handler.addFilter(record_log)

    def prewarm(index):
        rank.index = index
        f, args = ranks[index]
        with torch.no_grad():
            if over_budget:
                with pytest.raises(RuntimeError, match="rank 1: verify graph post-capture budget"):
                    f.interface.prewarm_verify_graphs(**args)
                assert f.interface.verify_graph is None
            else:
                assert f.interface.prewarm_verify_graphs(**args)
                assert f.interface.verify_graph.graphs.get_capture_stats()["capture_memory_stats"]

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(prewarm, (0, 1)))
    finally:
        root.removeFilter(record_root)
        caplog.handler.removeFilter(record_log)
    assert kernel.called
    announcement = "[sparse-mla] first sparse decode on backend fa3: rows=1 heads=2 topk=3"
    assert sum(trace.count(announcement) for trace in events) == (0 if over_budget else 1)
    for trace in events:
        if announcement in trace:
            assert trace.index(announcement) > trace.index("budget")
            trace.remove(announcement)
    if over_budget:
        assert "decode" not in sparse_dispatch._ANNOUNCED
        sparse_decode()
        assert caplog.messages.count(announcement) == 1
    expected = ["preflight", "budget"]
    if not over_budget:
        expected += ["K3MoEGraphBufferPool", "Kimi verify graph memory"]
    assert events == [expected, expected]
    assert votes[0] == [(None, (1,)), (None, None)]
    assert (votes[1][1][0] is not None) == over_budget


@pytest.mark.parametrize("stage,tag", [
    ("import", "fused KDA kda_fused_decode import failed"),
    ("bind", "fused KDA kda_fused_decode extension bind failed"),
    ("call", "fused KDA kda_fused_decode extension call failed"),
    ("resident", "resident MoE graph setup failed"),
])
@pytest.mark.parametrize("broken_str", [False, True])
def test_real_prewarm_formats_original_cause_after_consensus(monkeypatch, stage, tag, broken_str):
    f, args = prewarm_cpu_graph(monkeypatch)
    events = []

    class Cause(RuntimeError if stage == "resident" else ImportError):
        def __str__(self):
            events.append("format cause")
            if broken_str:
                raise ValueError("broken formatter")
            return "original detail"

    original = Cause()

    def fail(*args, **kwargs):
        raise original

    if stage == "import":
        original_import = builtins.__import__

        def import_module(name, *args, **kwargs):
            if name == "batchgen_kernels.attention.kda_fused_decode":
                raise original
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", import_module)
    elif stage == "bind":
        monkeypatch.setattr(spec_target, "bind_fused_verify_decode", fail)
    elif stage == "call":
        monkeypatch.setattr(f.fused, "kda_fused_decode", fail)
    else:
        monkeypatch.setattr(graph, "K3MoEGraphSegment", fail)

    consensus = graph.startup_graph_consensus

    def agree(reason, device, **kwargs):
        result = consensus(reason, device, **kwargs)
        events.append("consensus")
        return result

    monkeypatch.setattr(spec_target, "startup_graph_consensus", agree)
    with pytest.raises(RuntimeError) as caught:
        f.interface.prewarm_verify_graphs(**args)
    assert events == ["consensus", "format cause"]
    unavailable = caught.value.__cause__
    assert isinstance(unavailable, graph.VerifyGraphUnavailable)
    assert str(unavailable) == tag
    assert unavailable.__cause__ is original
    expected = "<unformattable>" if broken_str else "original detail"
    assert str(caught.value).endswith(f"local detail: VerifyGraphUnavailable: {tag}; cause: Cause: {expected}")


def test_kda_preflight_finishes_before_any_moe_collective(monkeypatch):
    f = graph_fixture(monkeypatch)
    before = snapshot(f.mgr)
    f.runner.validate_fused_kda()
    assert not f.moe_calls
    assert all(torch.equal(a, b) for a, b in zip(before, pools(f.mgr)))
    monkeypatch.setattr(f.fused, "coverage_gap", lambda *a: "unavailable geometry")
    for ctx in f.runner.segment.contexts.values():
        ctx._validation.coverage.clear()
    with pytest.raises(graph.VerifyGraphUnavailable, match="unavailable geometry"):
        f.runner.validate_fused_kda()
    assert not f.moe_calls


def test_prepare_allocates_every_bucket_before_collective_capture(monkeypatch):
    f = graph_fixture(monkeypatch)
    r = f.runner
    with torch.no_grad():
        r.prepare_capture()
        r.validate_fused_kda()
    assert not f.moe_calls
    assert set(r.segment.contexts) == set(r.buckets)
    assert set(r.segment.banks) == set(r.buckets)
    assert set(r.segment.maps) == set(r.buckets)
    assert set(r.segment.captures) == set(r.buckets)
    contexts = dict(r.segment.contexts)
    monkeypatch.setattr(r.pool, "setup", lambda: pytest.fail("late pool allocation"))
    with torch.no_grad():
        r.capture()
        r.check_capture_budget()
    assert r.segment.contexts == contexts
    with pytest.raises(RuntimeError, match="captured once"):
        r.capture()


def test_real_manager_prepares_inputs_and_capture_allocates_none(monkeypatch):
    f = graph_fixture(monkeypatch)
    monkeypatch.setattr(graph, "CUDAGraphManager", CUDAGraphManager)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: object())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: object())
    monkeypatch.setattr(torch.cuda, "graph", lambda *a, **k: nullcontext())
    r = f.runner
    with torch.no_grad():
        r.prepare_capture()
    inputs = r.graphs._static_inputs["kimi_verify"]
    assert set(inputs) == set(r.buckets)
    for bucket, values in inputs.items():
        assert values["inputs_embeds"].shape == (bucket, r.width, r.hidden_size)
    assert r.static_bytes() == r.estimated_static_bytes
    allocated_before = r.allocated_bytes
    assert not f.moe_calls
    monkeypatch.setattr(torch, "full", lambda *a, **k: pytest.fail("static allocation during capture"))
    with torch.no_grad():
        r.capture()
        r.check_capture_budget()
    assert r.allocated_bytes == allocated_before
    for bucket, captured in r.graphs._graphs["kimi_verify"].items():
        assert captured.static_inputs is inputs[bucket]


@pytest.mark.parametrize("stage", ["pool", "small_bucket", "registration", "static_inputs", "budget"])
def test_prepare_failures_remain_before_collectives_and_release(monkeypatch, stage):
    f = graph_fixture(monkeypatch)
    r = f.runner
    def fail(*args, **kwargs):
        raise torch.OutOfMemoryError("injected pre-collective allocation failure")

    if stage == "pool":
        monkeypatch.setattr(r.pool, "setup", fail)
    elif stage == "small_bucket":
        setup = r.segment.setup_static_buffers
        def setup_bucket(bucket):
            if bucket < max(r.buckets):
                fail()
            return setup(bucket)
        monkeypatch.setattr(r.segment, "setup_static_buffers", setup_bucket)
    elif stage == "registration":
        monkeypatch.setattr(CpuGraphs, "register_segment", fail)
    elif stage == "static_inputs":
        monkeypatch.setattr(CpuGraphs, "prepare_static_inputs", fail)
    else:
        monkeypatch.setattr(graph, "GRAPH_MEMORY_LIMIT_BYTES", 1)
    with pytest.raises((torch.OutOfMemoryError, graph.VerifyGraphUnavailable)):
        r.prepare_capture()
    assert not f.moe_calls
    r.release()
    assert not r.segment.contexts and not r.pool._base
    assert not f.mgr.has_sequence_state_item(graph.GRAPH_SCRATCH_SEQ_ID)


def test_capture_requires_preparation(monkeypatch):
    f = graph_fixture(monkeypatch)
    with pytest.raises(RuntimeError, match="prepare verify graph capture"):
        f.runner.capture()
    assert not f.moe_calls


def test_post_capture_reserved_budget_is_checked_separately(monkeypatch):
    f = graph_fixture(monkeypatch)
    r = f.runner
    r.prepare_capture()
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *args: graph.GRAPH_MEMORY_LIMIT_BYTES)
    with torch.no_grad():
        r.capture()
    with pytest.raises(graph.VerifyGraphUnavailable, match="additional CUDA reserved"):
        r.check_capture_budget()


def test_pending_offload_rows_survive_a_later_graph_replay(monkeypatch):
    f = graph_fixture(monkeypatch)
    with torch.no_grad():
        capture_graph(f.runner)
        first, seen = transaction(f, 3)
        hidden, taps = f.runner.replay(first, input_ids=torch.tensor([[1, 2, 3]] * 3), inputs_embeds=None,
                                      capture_spec=f.capture_spec, capture_buffers=None)
        retained = [hidden, *taps.values(), *(step.attn_output for step in first.mla_outputs.values())]
        originals = [t.clone() for t in retained]
        result_tensors = [hidden, *taps.values(), *(t for step in first.mla_outputs.values() for t in step)]
        result_bytes = sum({t.untyped_storage()._cdata: t.untyped_storage().nbytes()
                            for t in result_tensors}.values())
        assert result_bytes == f.runner.result_bytes * 3 // max(f.runner.buckets)
        saved = [(args[1].view(torch.uint8).clone(), kw.get("scales")) for args, kw in seen]
        first.close()
        second, _ = transaction(f, 3)
        f.runner.replay(second, input_ids=torch.tensor([[7, 8, 9]] * 3), inputs_embeds=None,
                        capture_spec=f.capture_spec, capture_buffers=None)
        for (args, _), (before, _) in zip(seen, saved):
            assert torch.equal(args[1].view(torch.uint8), before)
            assert all(args[1].untyped_storage()._cdata != t.untyped_storage()._cdata for t in f.runner.staging)
        for value, original in zip(retained, originals):
            torch.testing.assert_close(value, original, rtol=0, atol=0)
        second.close()


@pytest.mark.parametrize("cuda_available", [False, True])
@pytest.mark.parametrize("stage", ["metadata", "constructor", "prepare", "preflight", "budget"])
def test_startup_runtime_errors_reach_consensus(monkeypatch, caplog, stage, cuda_available):
    events, reasons = [], []
    consensus_group = object()
    manager = SimpleNamespace(device=torch.device("cuda"),
        get_spec_checkpoint_workspace=lambda: SimpleNamespace(capacity_tokens=16))
    owner = SimpleNamespace(_graph_prepare_attempted=False, kda_state_manager=manager,
        model=SimpleNamespace(model=SimpleNamespace(layers=[])),
        verify_graph=None, checkpoint_budget_bytes=16)
    zeros = torch.zeros

    def fail(where):
        if stage == where:
            raise torch.OutOfMemoryError(f"injected {where} allocation failure")

    def prepare_group(device):
        assert device == manager.device
        events.append("group")
        return consensus_group

    def allocate(*a, **k):
        assert events == ["group"]
        fail("metadata")
        return zeros(*a, **dict(k, device="cpu"))

    class Runner:
        def __init__(self, *a, **k):
            assert events == ["group"]
            fail("constructor")

        def prepare_capture(self):
            fail("prepare")

        def validate_fused_kda(self):
            fail("preflight")

        def capture(self):
            events.append("capture")

        def check_capture_budget(self):
            fail("budget")

        def release(self):
            events.append("release")

    def agree(reason, device, *, buckets=None, group=None):
        assert group is consensus_group
        assert buckets == ((1, 2, 4) if not reasons and reason is None else None)
        if reason is not None:
            assert "release" not in events and "empty_cache" not in events
        reasons.append(reason)
        events.append("consensus")
        return reason

    monkeypatch.setattr(torch, "zeros", allocate)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty_cache"))
    monkeypatch.setattr(spec_target, "prepare_startup_consensus_group", prepare_group)
    monkeypatch.setattr(spec_target, "KimiVerifyGraphRunner", Runner)
    monkeypatch.setattr(spec_target, "startup_graph_consensus", agree)
    with pytest.raises(RuntimeError, match=f"Kimi verify CUDA graph prewarm failed: .*injected {stage}"):
        spec_target.KimiSpecTargetInterface.prewarm_verify_graphs(owner,
            primary=object(), auxiliary=object(), width=4, max_batch=4,
            max_seqlen=16, capture_spec=CaptureSpec(()))
    assert "using eager checkpoint verify" not in caplog.text
    assert "OutOfMemoryError" in reasons[-1]
    assert events.count("release") == (stage not in ("metadata", "constructor"))
    assert events.count("empty_cache") == cuda_available
    assert len(reasons) == (2 if stage == "budget" else 1)
    assert (reasons[0] is None) == (stage == "budget")
    assert ("capture" in events) == (stage == "budget")
    assert owner.verify_graph is None


def test_refusal_type_name_skips_custom_metaclass_and_returns_plain_ascii():
    class Meta(type):
        @property
        def __name__(cls):
            raise ValueError("bad name")

    class Refusal(Exception, metaclass=Meta):
        pass

    assert spec_target._safe_exc_type_name(Refusal()) == "Exception"
    assert spec_target._safe_exc_type_name(RuntimeError("boom")) == "RuntimeError"
    assert spec_target._safe_exc_type_name(type("Réfus", (Exception,), {})()) == "Exception"


@pytest.mark.parametrize("stage,method", [
    ("preflight", "validate_fused_kda"), ("post-capture budget", "check_capture_budget"),
])
@pytest.mark.parametrize("failures", [
    ("release",), ("cache",), ("release", "cache", "peer release"),
    ("release", "broken log"), ("release", "peer release", "bad str", "bad cleanup str"),
])
def test_cleanup_failures_reach_both_ranks(monkeypatch, startup_distributed, stage, method, failures):
    manager = SimpleNamespace(device=torch.device("cuda"),
        get_spec_checkpoint_workspace=lambda: SimpleNamespace(capacity_tokens=16))
    expected_group = graph.prepare_startup_consensus_group(manager.device)
    rank = local()
    rounds = [[], []]
    events = [[], []]
    rendezvous = Barrier(2, timeout=5)

    def gather(payloads, payload, *, group):
        assert group is expected_group
        votes = rounds[rank.index]
        votes.append(payload)
        index = len(votes) - 1
        rendezvous.wait()
        payloads[:] = [peer[index] for peer in rounds]
        if payloads[0][0] is not None:
            events[rank.index].append("refusal consensus")

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    runners = [Mock(), Mock()]

    class OriginalError(ValueError):
        def __str__(self):
            events[rank.index].append("original str")
            if "bad str" in failures:
                raise ValueError("bad str")
            return super().__str__()

    class ReleaseError(RuntimeError):
        def __str__(self):
            events[rank.index].append("cleanup str")
            if "bad cleanup str" in failures:
                raise ValueError("bad cleanup str")
            return super().__str__()

    original = OriginalError("original refusal")
    getattr(runners[0], method).side_effect = original

    def release():
        events[rank.index].append("release")
        label = "peer release" if rank.index else "release"
        if label in failures:
            raise ReleaseError(f"{label} boom")

    def empty_cache():
        events[rank.index].append("empty_cache")
        if rank.index == 0 and "cache" in failures:
            raise RuntimeError("cache boom")

    def log_exception(*args):
        events[rank.index].append("log")
        if "broken log" in failures:
            raise OSError("broken log sink")

    for runner in runners:
        runner.release.side_effect = release
    monkeypatch.setattr(spec_target.logger, "exception", log_exception)
    monkeypatch.setattr(spec_target, "KimiVerifyGraphRunner", lambda *a, **k: runners[rank.index])
    zeros = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda *a, **k: zeros(*a, **dict(k, device="cpu")))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)

    def prewarm(index):
        rank.index = index
        owner = SimpleNamespace(_graph_prepare_attempted=False, kda_state_manager=manager,
            model=SimpleNamespace(model=SimpleNamespace(layers=[])),
            verify_graph=None, checkpoint_budget_bytes=16)
        with pytest.raises(RuntimeError) as caught:
            spec_target.KimiSpecTargetInterface.prewarm_verify_graphs(owner,
                primary=object(), auxiliary=object(), width=4, max_batch=4,
                max_seqlen=16, capture_spec=CaptureSpec(()))
        reason = owner._graph_unavailable_reason
        assert str(caught.value) == f"Kimi verify CUDA graph prewarm failed: {reason}"
        assert caught.value.__cause__ is (original if index == 0 else None)
        assert owner.verify_graph is None
        return reason

    with ThreadPoolExecutor(max_workers=2) as pool:
        reasons = list(pool.map(prewarm, (0, 1)))
    assert len(rounds[0]) == len(rounds[1]) == (1 if stage == "preflight" else 2)
    refusal, ladder = rounds[0][-1]
    assert ladder is None and rounds[1][-1][0] is None
    assert refusal == f"verify graph {stage} failed (OriginalError)"
    original_text = "<unformattable>" if "bad str" in failures else "original refusal"
    shared_reason = f"rank 0: {refusal}"
    assert reasons[0].startswith(f"{shared_reason}; local detail: OriginalError: {original_text}; cleanup errors: ")
    if "release" in failures:
        release_text = "<unformattable>" if "bad cleanup str" in failures else "release boom"
        assert f"graph.release() ReleaseError: {release_text}" in reasons[0]
    assert ("CUDA cache cleanup RuntimeError: cache boom" in reasons[0]) == ("cache" in failures)
    if "peer release" in failures:
        peer_text = "<unformattable>" if "bad cleanup str" in failures else "peer release boom"
        assert reasons[1] == f"{shared_reason}; cleanup errors: graph.release() ReleaseError: {peer_text}"
    else:
        assert reasons[1] == shared_reason
    for rank_events in events:
        assert rank_events[0] == "refusal consensus"
        assert rank_events.count("release") == rank_events.count("empty_cache") == 1
    assert "original str" in events[0] and "log" in events[0]
    assert ("cleanup str" in events[0]) == ("release" in failures)


@pytest.mark.parametrize("capacity_tokens,max_batch,width,expected", [
    (15, 8, 5, (1, 2, 3)),
    (165, 33, 5, (1, 2, 4, 8, 16, 32, 33)),
    (640, 48, 5, (1, 2, 4, 8, 16, 32, 48)),
    (320, 64, 5, (1, 2, 4, 8, 16, 32, 64)),
    (640, 128, 5, (1, 2, 4, 8, 16, 32, 64, 128)),
    (165, 64, 1, (1, 2, 4, 8, 16, 32, 64)),
])
def test_startup_default_ladder_covers_exact_admitted_capacity(
        monkeypatch, capacity_tokens, max_batch, width, expected):
    manager = SimpleNamespace(device=torch.device("cuda"),
        get_spec_checkpoint_workspace=lambda: SimpleNamespace(capacity_tokens=capacity_tokens))
    owner = spec_target.KimiSpecTargetInterface(
        SimpleNamespace(model=SimpleNamespace(layers=[])), kda_state_manager=manager)
    owner.checkpoint_budget_bytes = capacity_tokens
    zeros = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda *a, **k: zeros(*a, **dict(k, device="cpu")))
    monkeypatch.setattr(spec_target, "startup_graph_consensus", lambda reason, device, **kwargs: reason)
    def runner(owner, **kwargs):
        return SimpleNamespace(buckets=kwargs["buckets"], graphs=object(), prepare_capture=lambda: None,
            validate_fused_kda=lambda: None, capture=lambda: None, check_capture_budget=lambda: None,
            log_capture_summary=lambda: None)
    monkeypatch.setattr(spec_target, "KimiVerifyGraphRunner", runner)
    prewarm = spec_target.KimiSpecTargetInterface.prewarm_verify_graphs
    args = dict(primary=object(), auxiliary=object(), width=width,
                max_batch=max_batch, max_seqlen=16, capture_spec=CaptureSpec(()))
    assert prewarm(owner, **args) is True
    captured = owner.verify_graph
    assert prewarm(owner, **args) is True
    assert owner.verify_graph is captured
    assert owner.verify_graph.buckets == expected
    upper = min(max_batch, capacity_tokens // width)
    for batch in range(upper + 1):
        bucket, _, _ = graph.verify_bucket(batch, width, 8, None, expected, max_group_rows=batch)
        assert batch <= bucket <= upper
    owner._graph_prepare_attempted = False
    assert prewarm(owner, **args, buckets=(1, 2)) is True
    assert owner.verify_graph.buckets == (1, 2)


@pytest.mark.parametrize("device,budget", [("cpu", 16), ("cpu", 0), ("cuda", 0)])
def test_prewarm_skips_cpu_and_explicit_readonly_opt_in(monkeypatch, device, budget):
    owner = spec_target.KimiSpecTargetInterface(
        SimpleNamespace(model=SimpleNamespace(layers=[])),
        kda_state_manager=SimpleNamespace(device=torch.device(device)))
    owner.checkpoint_budget_bytes = budget
    monkeypatch.setattr(spec_target, "KimiVerifyGraphRunner", lambda *a, **k: pytest.fail("unexpected graph allocation"))
    monkeypatch.setattr(spec_target, "prepare_startup_consensus_group",
                        lambda *a: pytest.fail("unexpected group preparation"))
    monkeypatch.setattr(spec_target, "startup_graph_consensus", lambda *a, **k: pytest.fail("unexpected graph consensus"))
    for _ in range(2):
        assert owner.prewarm_verify_graphs(
            primary=None, auxiliary=None, width=5, max_batch=33,
            max_seqlen=16, capture_spec=CaptureSpec(())) is False


@pytest.mark.parametrize("captured", [False, True])
def test_release_resets_prewarm_guard_and_allows_recapture(monkeypatch, captured):
    manager = SimpleNamespace(device=torch.device("cuda"),
        get_spec_checkpoint_workspace=lambda: SimpleNamespace(capacity_tokens=16))
    owner = spec_target.KimiSpecTargetInterface(
        SimpleNamespace(model=SimpleNamespace(layers=[])), kda_state_manager=manager)
    owner.checkpoint_budget_bytes = 16
    events = []

    class Runner:
        def __init__(self, *a, **kw):
            self.graphs = None
            events.append("construct")

        def prepare_capture(self):
            events.append("prepare")

        def validate_fused_kda(self):
            events.append("validate")

        def capture(self):
            self.graphs = object()
            events.append("capture")

        def check_capture_budget(self):
            events.append("budget")

        def log_capture_summary(self):
            events.append("summary")

        def release(self):
            self.graphs = None
            events.append("release")

    zeros = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda *a, **k: zeros(*a, **dict(k, device="cpu")))
    monkeypatch.setattr(spec_target, "KimiVerifyGraphRunner", Runner)
    monkeypatch.setattr(spec_target, "startup_graph_consensus", lambda reason, device, **kwargs: reason)
    args = dict(primary=object(), auxiliary=object(), width=4, max_batch=4,
                max_seqlen=16, capture_spec=CaptureSpec(()))
    if captured:
        assert owner.prewarm_verify_graphs(**args) is True
    else:
        with pytest.raises(RuntimeError, match="DSA auxiliary KV manager is missing"):
            owner.prewarm_verify_graphs(**dict(args, auxiliary=None))
    original = owner.verify_graph
    assert owner._graph_prepare_attempted is True
    assert owner.prewarm_verify_graphs(**args) is captured
    events.clear()

    owner.release_verify_graphs()
    assert events == (["release"] if captured else [])
    assert owner.verify_graph is None
    assert owner._graph_prepare_attempted is False
    assert owner._graph_unavailable_reason is None
    owner.release_verify_graphs()
    events.clear()

    assert owner.prewarm_verify_graphs(**args) is True
    assert owner.verify_graph is not original
    assert owner.has_captured_verify_graphs is True
    assert owner._graph_prepare_attempted is True
    assert events == ["construct", "prepare", "validate", "capture", "budget", "summary"]


@pytest.mark.parametrize("rows,width,capacity_tokens,buckets,expected", [
    (4, 5, 15, (1, 2, 3), "readonly_recompute"),
    (3, 5, 15, (1, 2, 3), "checkpoint"),
    (33, 1, 160, (1, 2, 4, 8, 16, 32), "readonly_recompute"),
    (33, 2, 160, (1, 2, 4, 8, 16, 32), "readonly_recompute"),
    (33, 1, 320, (1, 2, 4, 8, 16, 32, 64), "checkpoint"),
])
@pytest.mark.parametrize("binding", ["rows", "legacy", "resident"])
def test_empty_and_busy_dp_groups_select_same_tier_and_execution_path(
        monkeypatch, rows, width, capacity_tokens, buckets, expected, binding):
    f = fused_verify_fixture(monkeypatch)
    seen_rows, executions = [], []
    select = f.mgr.select_speculative_kda_tier
    def select_tier(batch, width, **kwargs):
        seen_rows.append(batch)
        return select(batch, width, **kwargs)
    monkeypatch.setattr(f.mgr, "select_speculative_kda_tier", select_tier)
    if binding == "resident":
        monkeypatch.setattr(graph.ResidentEPMXFP4MoELayer, "max_group_rows", rows, raising=False)
    else:
        bind_counts(monkeypatch, f.model, (0, rows), width=width,
                    **({"max_group_rows": rows} if binding == "rows" else {}))
    class Context:
        def __init__(self, owner, manager, slots, batch, width, tier, *a):
            self.mla_outputs = {}
        def close(self):
            f.interface._pending = None
    monkeypatch.setattr(spec_target, "_VerifyContext", Context)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: True))
    def eager(**kwargs):
        executions.append("eager")
        return kwargs["inputs_embeds"]
    def replay(ctx, **kwargs):
        executions.append("graph")
        return kwargs["inputs_embeds"], {}
    monkeypatch.setattr(f.model.model, "forward", eager)
    f.interface.verify_graph = SimpleNamespace(buckets=buckets, replay=replay)
    tiers = []
    for batch in (0, rows):
        result = f.interface.verify_multi_token(
            inputs_embeds=torch.zeros(batch, width, 8), slot_indices=torch.zeros(batch, dtype=torch.int32),
            checkpoint_budget_bytes=capacity_tokens * f.mgr.per_sequence_state_bytes(), mla_verify_inputs={})
        tiers.append(result.tier)
        result.abort()
    assert seen_rows == [rows, rows]
    assert tiers == [expected, expected]
    assert executions == ["graph" if expected == "checkpoint" else "eager"] * 2


@pytest.mark.parametrize("failure", [None, "peer_prepare", "peer_budget", "collective", "coverage", "broken_log"])
def test_startup_consensus_phase_order_and_fatal_capture(monkeypatch, caplog, failure):
    events = []
    consensus_group = object()
    manager = SimpleNamespace(device=torch.device("cuda"),
        get_spec_checkpoint_workspace=lambda: SimpleNamespace(capacity_tokens=16))
    owner = SimpleNamespace(_graph_prepare_attempted=False, kda_state_manager=manager,
        model=SimpleNamespace(model=SimpleNamespace(layers=[])),
        verify_graph=None, checkpoint_budget_bytes=16)
    zeros = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda *a, **k: zeros(*a, **dict(k, device="cpu")))
    fatal = (graph.VerifyGraphUnavailable("coverage failure inside warmup") if failure == "coverage"
             else RuntimeError("injected EP collective failure"))
    if failure == "broken_log":
        monkeypatch.setattr(spec_target.logger, "exception", Mock(side_effect=OSError("broken log sink")))

    class Runner:
        def __init__(self, *a, **k):
            events.append("construct")

        def prepare_capture(self):
            events.append("prepare")

        def validate_fused_kda(self):
            events.append("validate")

        def capture(self):
            events.append("capture")
            if failure in ("collective", "coverage", "broken_log"):
                raise fatal

        def check_capture_budget(self):
            events.append("budget")

        def log_capture_summary(self):
            events.append("summary")

        def release(self):
            events.append("release")
            if failure == "broken_log":
                raise RuntimeError("release boom")

    def prepare_group(device):
        events.append("group")
        return consensus_group

    def agree(reason, device, *, buckets=None, group=None):
        assert reason is None
        assert group is consensus_group
        assert buckets == (None if "capture" in events else (1, 2, 4))
        events.append("consensus")
        if (failure == "peer_prepare" and "capture" not in events
                or failure == "peer_budget" and "capture" in events):
            return f"rank 1: {failure}"
        return None

    monkeypatch.setattr(spec_target, "KimiVerifyGraphRunner", Runner)
    monkeypatch.setattr(spec_target, "prepare_startup_consensus_group", prepare_group)
    monkeypatch.setattr(spec_target, "startup_graph_consensus", agree)
    def prewarm():
        return spec_target.KimiSpecTargetInterface.prewarm_verify_graphs(owner,
            primary=object(), auxiliary=object(), width=4, max_batch=4,
            max_seqlen=16, capture_spec=CaptureSpec(()))

    expected = ["group", "construct", "prepare", "validate", "consensus"]
    if failure in ("collective", "coverage", "broken_log"):
        with pytest.raises(RuntimeError, match="Kimi verify CUDA graph collective capture failed") as caught:
            prewarm()
        assert caught.value.__cause__ is fatal
        assert events == expected + ["capture"]
        assert not caplog.records
        if failure == "broken_log":
            spec_target.logger.exception.assert_not_called()
        assert owner.verify_graph is None
    elif failure == "peer_prepare":
        with pytest.raises(RuntimeError, match="Kimi verify CUDA graph prewarm failed: rank 1: peer_prepare"):
            prewarm()
        assert events == expected + ["release"]
        assert owner.verify_graph is None
    else:
        if failure == "peer_budget":
            with pytest.raises(RuntimeError, match="Kimi verify CUDA graph prewarm failed: rank 1: peer_budget"):
                prewarm()
        else:
            assert prewarm() is True
        assert events == expected + ["capture", "budget", "consensus"] + (
            ["release"] if failure else ["summary"])
        assert (owner.verify_graph is not None) is (failure is None)
    assert "using eager checkpoint verify" not in caplog.text


@pytest.mark.parametrize("local_ladder,peer_ladder", [((1, 2, 4), (1, 2)), ((1, 2), (1, 2, 4))])
def test_startup_divergent_ladders_release_before_capture(
        monkeypatch, startup_distributed, local_ladder, peer_ladder):
    state = startup_distributed
    state.peer = (None, peer_ladder)
    manager = SimpleNamespace(device=torch.device("cuda"),
        get_spec_checkpoint_workspace=lambda: SimpleNamespace(capacity_tokens=16))
    owner = spec_target.KimiSpecTargetInterface(
        SimpleNamespace(model=SimpleNamespace(layers=[])), kda_state_manager=manager)
    owner.checkpoint_budget_bytes = 16
    events = []
    zeros = torch.zeros

    def allocate(*a, **k):
        assert state.created == [state.group]
        return zeros(*a, **dict(k, device="cpu"))

    def runner(*a, **k):
        assert k["buckets"] == local_ladder
        assert state.created == [state.group]
        return SimpleNamespace(
            prepare_capture=lambda: events.append("prepare"),
            validate_fused_kda=lambda: events.append("validate"),
            capture=lambda: pytest.fail("divergent ladders must not enter capture"),
            release=lambda: events.append("release"),
        )

    monkeypatch.setattr(torch, "zeros", allocate)
    monkeypatch.setattr(spec_target, "KimiVerifyGraphRunner", runner)
    with pytest.raises(RuntimeError, match="divergent verify graph bucket ladders across ranks"):
        owner.prewarm_verify_graphs(
            primary=object(), auxiliary=object(), width=4, max_batch=4,
            max_seqlen=16, capture_spec=CaptureSpec(()), buckets=local_ladder,
        )
    assert events == ["prepare", "validate", "release"]
    assert state.gathered == [(None, local_ladder)]
    assert owner.verify_graph is None
    assert "divergent verify graph bucket ladders" in owner._graph_unavailable_reason


@pytest.mark.parametrize("borrowed", [False, True])
@pytest.mark.parametrize("teardown", ["direct", "retire", "shutdown"])
def test_release_frees_only_owned_scratch_slot(monkeypatch, borrowed, teardown):
    from batchgen.speculative.serving import ServingSpecRuntime
    from batchgen.worker.graph_runtime import CapturedGraphOwner, GraphRuntime

    f = graph_fixture(monkeypatch)
    runner = f.runner
    if borrowed:
        runner = graph.KimiVerifyGraphRunner(f.interface, width=3, buckets=(1, 2, 4),
            metadata=f.runner.metadata, capture_spec=f.capture_spec,
            context_factory=spec_target._VerifyContext)
    assert runner._owns_scratch_slot is not borrowed
    if teardown == "direct":
        runner.release()
        runner.release()
    else:
        with torch.no_grad():
            capture_graph(runner)
        runtime = ServingSpecRuntime.__new__(ServingSpecRuntime)
        runtime.interface = f.interface
        f.interface.verify_graph = runner
        graphs = GraphRuntime()
        graphs.record_capture(CapturedGraphOwner.verify("spec_runtime.verify", runtime))
        graphs.assert_state_kept("decode->prefill", rank=0)
        release = graphs.release_decode_instance if teardown == "retire" else graphs.drop_refs_for_shutdown
        release()
        release()
        assert runner.graphs is None
        assert f.interface.verify_graph is None
        graphs.assert_no_live_graphs(teardown, rank=0)
    assert f.mgr.has_sequence_state_item(graph.GRAPH_SCRATCH_SEQ_ID) is borrowed


def test_graph_rejects_hidden_and_state_dtype_mismatch(monkeypatch):
    f = graph_fixture(monkeypatch)
    f.model.model.embed_tokens.double()
    with pytest.raises(graph.VerifyGraphUnavailable, match="hidden dtype differs"):
        graph.KimiVerifyGraphRunner(f.interface, width=3, buckets=(1, 2, 4),
            metadata=f.runner.metadata, capture_spec=f.capture_spec,
            context_factory=spec_target._VerifyContext)


def test_serving_runtime_tracks_captured_spec_verify_graphs(monkeypatch):
    from batchgen.speculative.serving import ServingSpecRuntime
    from batchgen.worker.graph_runtime import CapturedGraphOwner, GraphRuntime

    f = graph_fixture(monkeypatch)
    runtime = ServingSpecRuntime.__new__(ServingSpecRuntime)
    runtime.interface = f.interface
    assert runtime.has_captured_verify_graphs is False
    with torch.no_grad():
        capture_graph(f.runner)
    f.interface.verify_graph = f.runner
    assert f.interface.has_captured_verify_graphs is True
    assert runtime.has_captured_verify_graphs is True
    graphs = GraphRuntime()
    graphs.record_capture(CapturedGraphOwner.verify("spec_runtime.verify", runtime))
    graphs.assert_state_kept("prefill->decode", rank=0)

    f.runner.release()
    assert f.interface.verify_graph is f.runner
    assert not graphs.state_present()
    with pytest.raises(RuntimeError, match="spec_runtime.verify"):
        graphs.assert_state_kept("decode->prefill", rank=0)
    runtime.release_verify_graphs()
    assert f.interface.has_captured_verify_graphs is False
    assert runtime.has_captured_verify_graphs is False


def test_phase_switch_guard_checks_worker_owned_graph_state():
    from batchgen.worker.graph_runtime import GraphRuntime

    graph = GraphRuntime()
    graph.decode_graph_captures = 1
    graph.cuda_graph_manager = object()
    assert graph.state_present() is True
    graph.assert_state_kept("prefill->decode", rank=0)

    graph.cuda_graph_manager = None
    assert graph.state_present() is False
    with pytest.raises(RuntimeError, match="tore down the captured decode graph state"):
        graph.assert_state_kept("prefill->decode", rank=0)


@pytest.mark.parametrize("width", [1, 2])
@pytest.mark.parametrize("batch", [0, 2])
def test_verify_graph_replays_narrower_width_without_eager_fallback(monkeypatch, width, batch):
    f = graph_fixture(monkeypatch)
    r = f.runner  # captured width=3
    with torch.no_grad():
        capture_graph(r)
        bind_counts(monkeypatch, f.interface.model, (0, 2), width=width, tp_size=r.tp_size)
        ctx, _ = transaction(f, batch, width=width)
        ids = torch.arange(batch * width).reshape(batch, width)
        hidden, taps = r.replay(ctx, input_ids=ids, inputs_embeds=None,
                                capture_spec=f.capture_spec, capture_buffers=None)
        assert hidden.shape == (batch, width, 8)
        assert all(t.shape == (batch, width, 8) for t in taps.values())
        bucket = r.bucket_for_step(batch, active_width=width)
        assert r.segment.contexts[bucket].valid_token_widths[:batch].tolist() == [width] * batch
        ctx.close()


@pytest.fixture
def fatal_worker_loop(monkeypatch):
    # Replace the native worker dependency at import. The entrypoint, payload
    # formatter, store publisher and local queue sender all run as shipped.
    monkeypatch.setitem(sys.modules, "batchgen.worker.engine.batchgen_worker", SimpleNamespace(
        BatchGenWorker=object, BatchGenWorkerArgs=object, release_process_phase_state=Mock(),
        runs_startup_before_readiness=Mock(),
    ))
    # Skip the HTTP package initializer, which also imports the native engine.
    if "batchgen.server" not in sys.modules:
        server = importlib.util.module_from_spec(importlib.util.find_spec("batchgen.server"))
        monkeypatch.setitem(sys.modules, "batchgen.server", server)
    spec = importlib.util.find_spec("batchgen.worker.engine.server_worker_main_loop")
    loop = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loop)
    return loop


@pytest.mark.parametrize("store_status", ["published", "failed", "blocked"])
def test_collective_capture_notifies_worker_supervisor_with_paused_handler(monkeypatch, fatal_worker_loop, store_status):
    import torch.distributed.distributed_c10d as c10d

    loop = fatal_worker_loop
    f, args = prewarm_cpu_graph(monkeypatch)
    entered, resume = Event(), Event()

    class PausedHandler(logging.Handler):
        def emit(self, record):
            entered.set()
            resume.wait()

    handler = PausedHandler()
    root = logging.getLogger()
    queue = Queue()
    queue.put = Mock(wraps=queue.put)
    store = Mock()
    store_entered, store_resume, store_done = Event(), Event(), Event()

    def block_publish(*args):
        store_entered.set()
        store_resume.wait()
        store_done.set()

    if store_status == "blocked":
        monkeypatch.setattr(loop, "_WORKER_FATAL_STORE_TIMEOUT_S", 0.05)
        store.compare_set.side_effect = block_publish
        log_bounded = loop.eventlog_process.log_bounded
        timeout_after_enqueue = []

        def log(level, message, *args, **kwargs):
            if message == "Timed out publishing worker fatal through TCPStore":
                timeout_after_enqueue.append(queue.put.called)
            return log_bounded(level, message, *args, **kwargs)

        monkeypatch.setattr(loop.eventlog_process, "log_bounded", log)
    elif store_status == "failed":
        store.compare_set.side_effect = OSError("store closed")
    release, exit_process = Mock(), Mock()
    monkeypatch.setattr(loop, "_server_worker_main_impl", lambda *a: f.interface.prewarm_verify_graphs(**args))
    monkeypatch.setattr(spec_target, "prepare_startup_consensus_group", lambda *a: None)
    monkeypatch.setattr(spec_target, "startup_graph_consensus", lambda reason, *a, **kw: reason)
    monkeypatch.setattr(CpuGraphs, "warmup_and_capture_buckets", Mock(side_effect=RuntimeError("EP failed")))
    monkeypatch.setattr(graph.KimiVerifyGraphRunner, "release", release)
    monkeypatch.setattr(c10d, "_get_default_store", lambda: store)
    monkeypatch.setattr(loop.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(loop.eventlog_process, "exit_process", exit_process)
    from batchgen.worker.engine import composition_root
    monkeypatch.setattr(composition_root, "ensure_kv_catalog_initialized", lambda: None)

    root.addHandler(handler)
    holder = Thread(target=root.error, args=("pause handler",), daemon=True)
    worker = Thread(target=loop.server_worker_main, args=(0, None, queue, SimpleNamespace(global_rank=1)),
                    daemon=True)
    try:
        holder.start()
        assert entered.wait(3)
        worker.start()
        notice = queue.get(timeout=5)
        assert notice["type"] == "pool_shutdown"
        payload = json.loads(notice["error"])
        assert payload["error"] == "Kimi verify CUDA graph collective capture failed"
        assert "EP failed" in payload["traceback"]
        if store_status == "blocked":
            assert store_entered.wait(3)
        worker.join(3)
        store.compare_set.assert_called_once_with(loop._WORKER_FATAL_STORE_KEY, "", notice["error"])
        if store_status == "blocked":
            assert timeout_after_enqueue == [True]
            assert not store_done.is_set()
        assert not worker.is_alive()
        exit_process.assert_called_once_with(1, "unhandled worker exception")
        release.assert_not_called()
    finally:
        store_resume.set()
        if store_entered.is_set():
            assert store_done.wait(3)
        resume.set()
        root.removeHandler(handler)
        holder.join(3)
        if worker.ident is not None:
            worker.join(3)


@pytest.mark.parametrize("blocked", [True, False])
def test_worker_fatal_falls_back_when_formatting_fails(fatal_worker_loop, blocked):
    resume = Event()

    class BrokenError(RuntimeError):
        def __str__(self):
            if blocked:
                resume.wait()
            raise ValueError("cannot format")

    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(fatal_worker_loop._bounded_worker_fatal, 1, 3, BrokenError())
        try:
            payload = json.loads(task.result(timeout=3))
        finally:
            resume.set()
    assert payload == dict(rank_idx=1, global_rank=3, error_type="BrokenError",
                           error="worker fatal (BrokenError)", traceback="")


def test_release_discards_only_sparse_dispatch_announcements(monkeypatch, caplog):
    runner = graph_fixture(monkeypatch).runner
    monkeypatch.setattr(sparse_dispatch, "_ANNOUNCED", set())
    monkeypatch.setattr(sparse_dispatch, "_DEFERRED_ANNOUNCES", [])
    monkeypatch.setattr(sparse_dispatch, "_BACKEND", "fa3")
    caplog.set_level(logging.INFO)
    with eventlog_process.defer_startup_logs():
        logging.info("unrelated startup record")
        sparse_dispatch._announce("decode", torch.empty(1, 1, 2, 4), torch.empty(1, 3))
        assert sparse_dispatch._ANNOUNCED == {"decode"}
        runner.release()
    assert eventlog_process.flush_deferred_startup_logs()
    assert not sparse_dispatch._ANNOUNCED and not sparse_dispatch._DEFERRED_ANNOUNCES
    assert caplog.messages == ["unrelated startup record"]


def test_situ_fallback_warning_can_retry_after_discard(monkeypatch, caplog):
    from batchgen.models.moonshotai.kimi_linear import situ_triton

    monkeypatch.setattr(situ_triton, "_FALLBACK_WARNED", False)
    with eventlog_process.defer_startup_logs():
        situ_triton.warn_situ_eager_fallback_once()
        assert situ_triton._FALLBACK_WARNED
        eventlog_process.discard_deferred_startup_logs()
        assert not situ_triton._FALLBACK_WARNED
    assert eventlog_process.flush_deferred_startup_logs()
    assert not caplog.messages
    situ_triton.warn_situ_eager_fallback_once()
    situ_triton.warn_situ_eager_fallback_once()
    assert len(caplog.messages) == 1 and "Triton situ_and_mul unavailable" in caplog.messages[0]


def test_readiness_passes_paused_root_handler(monkeypatch, fatal_worker_loop, caplog):
    from batchgen.server import watchdog as watchdog_module
    from tests.unit.test_startup_transient import _worker, _worker_probe

    loop = fatal_worker_loop
    root = logging.getLogger()
    paused, release, ready = Event(), Event(), Event()
    capacity = Queue()
    records = []
    order = []

    class PausedHandler(logging.Handler):
        def emit(self, record):
            if record.msg == "pause before readiness":
                paused.set()
                release.wait()
            else:
                records.append(record.getMessage())

    handler = PausedHandler()
    holder = Thread(target=root.info, args=("pause before readiness",))
    caplog.set_level(logging.INFO)

    def pause_before_deployment(_reporter):
        root.addHandler(handler)
        holder.start()
        assert paused.wait(2)

    probe = _worker_probe(cuda_available=False)
    worker = _worker(
        model_context_length=8192,
        _worker_lifecycle_engine=SimpleNamespace(server_config={"rank": 0}),
    )
    worker.set_startup_phase_reporter = pause_before_deployment
    worker.arm_late_compile_guard_at_readiness = lambda: order.append("armed")

    def prepare():
        logging.info("prepare deployment")
        probe(worker, seam="startup", capture=lambda: logging.info("capture"))
        worker.startup_transient = worker._startup_probe.deployment
        logging.info("deployment prepared")

    worker.prepare_deployment = prepare
    monkeypatch.setattr(loop, "BatchGenWorker", lambda args: worker)
    monkeypatch.setattr(loop, "runs_startup_before_readiness", lambda name: False)
    for name in ("die_with_parent", "hold_run_lock", "install_worker_signal_handlers",
                 "_setup_nccl_env", "_start_worker_fatal_monitor"):
        monkeypatch.setattr(loop, name, Mock())
    monkeypatch.setattr(loop.eventlog_process, "configure_process", Mock())
    monkeypatch.setattr(loop.flight_recorder, "install", Mock())
    monkeypatch.setattr(loop, "compute_code_identity", lambda: SimpleNamespace(as_dict=lambda: {}))
    monkeypatch.setattr(loop, "torch", SimpleNamespace(cuda=Mock(device_count=lambda: 1),
                                                       ones=lambda *a, **kw: torch.ones(1)))

    def barrier():
        if paused.is_set():
            assert not capacity.empty() and not ready.is_set()
            order.append("barrier")

    monkeypatch.setattr(loop, "dist", Mock(barrier=barrier))

    # Queue timeouts are caught as Exception. Exit on the first poll.
    class EnteredServing(BaseException):
        pass

    start_watchdog = loop._start_shutdown_abort_watchdog
    abort_watchdogs = []

    def install_watchdog(*args, **kwargs):
        abort_watchdogs.append(start_watchdog(*args, **kwargs))
        order.append("shutdown watchdog")

    def poll(*, timeout):
        assert len(abort_watchdogs) == 1 and abort_watchdogs[0].is_alive()
        order.append("poll")
        raise EnteredServing

    requests = SimpleNamespace(get=poll)
    monkeypatch.setattr(watchdog_module, "WatchdogRaw", SimpleNamespace)
    worker.set_watchdog = lambda watchdog: order.append("worker watchdog")
    worker.set_decode_watchdog = lambda watchdog: order.append("decode watchdog")
    worker.set_cohort_shutdown_probe = lambda probe: order.append("shutdown probe")
    worker._ensure_async_dma = lambda: SimpleNamespace(needs_shutdown_quiesce=lambda: False)
    monkeypatch.setattr(loop, "_start_shutdown_abort_watchdog", install_watchdog)
    args = SimpleNamespace(local_world_size=1, nnode_rank=0, world_size=1, log_cohort=0,
                           run_id="0" * 32, run_started_at=0, log_dir=None, log_level="INFO",
                           dist_init_addr="localhost:1234", runtime_dir=".", debug_state={},
                           model_name="test", watchdog_timeout=10, decode_step_timeout=7)
    try:
        with ThreadPoolExecutor(max_workers=1) as thread:
            task = thread.submit(loop._server_worker_main_impl, 0, requests, capacity, args, ready,
                                 shutdown_flag=SimpleNamespace(value=False))
            try:
                with pytest.raises(EnteredServing):
                    task.result(timeout=5)
                assert paused.is_set() and holder.is_alive() and ready.is_set()
                published = capacity.get_nowait()
                assert published["type"] == "deployment_capacity"
                assert published["server_config"] == {"rank": 0}
                assert published["startup_transient"] == worker.startup_transient
                assert order == ["barrier", "armed", "worker watchdog", "decode watchdog",
                                 "shutdown probe", "shutdown watchdog", "poll"]
                assert not records
            finally:
                release.set()
    finally:
        if holder.ident is not None:
            holder.join(2)
        assert eventlog_process.wait_deferred_startup_log_flushes()
        root.removeHandler(handler)

    prepare_log, capture, rank, deployment, prepared, waiting, all_ready, signaled, *serving = records
    assert (prepare_log, capture, prepared) == ("prepare deployment", "capture", "deployment prepared")
    assert rank.startswith("[STARTUP_TRANSIENT] rank=0 ")
    assert deployment.startswith("[STARTUP_TRANSIENT] deployment ")
    assert waiting == "Rank 0: Worker initialized, waiting for all ranks at barrier..."
    assert all_ready == "Rank 0: All ranks ready, entering main loop."
    assert signaled == "Rank 0: Signaled node-local ready event to WorkerManager"
    assert serving == [
        "Watchdog worker-0 initialized.",
        "Rank 0: Watchdog armed at readiness with timeout=10s",
        "Watchdog decode-0 initialized.",
        "Rank 0: Decode watchdog initialized with timeout=7s",
        "Entering main server loop on rank 0.",
    ]
