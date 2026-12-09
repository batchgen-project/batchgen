"""CPU execution of the verify graph's real segment and transaction boundaries."""
from types import SimpleNamespace

import pytest
import torch

from tests.models.test_kimi_k31_spec_and_kda_rollback import (
    fused_verify_fixture, pools, snapshot, cpu_threads as cpu_threads,
)
from batchgen.contracts.spec_algorithm import CaptureSpec
from batchgen.models.moonshotai.kimi_linear import spec_target, verify_cuda_graph as graph
from batchgen.models.moonshotai.kimi_linear import verify_graph_segment as segment_module
from batchgen.models.spec_verify_contexts import BoundedVerifyWriter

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


class CpuGraphs:
    """Execute the captured segment at replay, retaining static buffer identities."""
    def __init__(self, bucketing, *, device):
        self._graphs, self._segments = {}, {}
        self.device = device

    def register_segment(self, name, segment):
        self._graphs[name] = {}
        self._segments[name] = segment

    def warmup_and_capture_buckets(self, buckets):
        for b in buckets:
            segment = self._segments["kimi_verify"]
            segment.setup_static_buffers(b)
            specs = segment.get_static_input_specs(b)
            inputs = {k: torch.full(s.resolve_shape(b), s.fill_value, dtype=s.dtype) for k, s in specs.items()}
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
        r.capture()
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
        r.capture()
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


def test_coverage_gap_and_graph_fallback_are_warned_once(monkeypatch, caplog):
    f = graph_fixture(monkeypatch)
    monkeypatch.setattr(f.fused, "coverage_gap", lambda *a: "test unsupported layout")
    with pytest.raises(graph.VerifyGraphUnavailable, match="coverage_gap: test unsupported layout"):
        f.runner.capture()
    for _ in range(2):
        f.interface._warn_verify_graph("coverage_gap: test unsupported layout")
    assert sum("coverage_gap: test unsupported layout" in r.message for r in caplog.records) == 1


def test_interface_uses_prepared_graph_without_calling_eager_model(monkeypatch):
    f = graph_fixture(monkeypatch)
    with torch.no_grad():
        f.runner.capture()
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


def test_interface_logs_unprepared_graph_once_and_uses_eager(monkeypatch, caplog):
    from batchgen.models.moonshotai.kimi_linear import dsa_decode
    f = graph_fixture(monkeypatch)
    ids = torch.tensor([[1, 2, 3]])
    previous = torch.Tensor.is_cuda
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: t is ids or previous.fget(t)))
    monkeypatch.setattr(dsa_decode, "dsa_verify_multi_token", f.dsa)
    for _ in range(2):
        ctx, _ = transaction(f, 1)
        slots, metadata = ctx.slots, ctx.mla_inputs
        ctx.close()
        for row in metadata.values():
            row["kv_writer"] = None
        result = f.interface.verify_multi_token(input_ids=ids, slot_indices=slots,
            checkpoint_budget_bytes=10**9, mla_verify_inputs=metadata)
        assert result.logits.shape == (1, 3, 24)
        result.abort()
    warnings = [r.message for r in caplog.records if "Kimi verify CUDA graph unavailable" in r.message]
    assert len(warnings) == 1 and "before readiness" in warnings[0]


@pytest.mark.parametrize("failure", ["width", "bucket", "writer", "moved_pool", "capture_spec"])
def test_replay_refuses_before_mutating_state(monkeypatch, failure):
    f = graph_fixture(monkeypatch)
    with torch.no_grad():
        f.runner.capture()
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


def test_static_memory_estimate_matches_cpu_allocations(monkeypatch):
    f = graph_fixture(monkeypatch)
    with torch.no_grad():
        f.runner.capture()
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


def test_startup_consensus_propagates_other_rank_coverage_miss(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    def gather(reasons, local):
        reasons[:] = [local, "fused KDA extension missing"]
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    assert graph.startup_graph_consensus(None, torch.device("cuda")) == "rank 1: fused KDA extension missing"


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


def test_pending_offload_rows_survive_a_later_graph_replay(monkeypatch):
    f = graph_fixture(monkeypatch)
    with torch.no_grad():
        f.runner.capture()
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


@pytest.mark.parametrize("stage", ["constructor", "preflight", "capture"])
def test_startup_runtime_errors_reach_consensus(monkeypatch, stage):
    events, warnings = [], []
    manager = SimpleNamespace(device=torch.device("cuda"),
        get_spec_checkpoint_workspace=lambda: SimpleNamespace(capacity_tokens=16))
    owner = SimpleNamespace(_graph_prepare_attempted=False, kda_state_manager=manager,
        model=SimpleNamespace(model=SimpleNamespace(layers=[])), _warn_verify_graph=warnings.append)
    zeros = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda *a, **k: zeros(*a, **dict(k, device="cpu")))

    def fail(where):
        if stage == where:
            raise torch.OutOfMemoryError(f"injected {where} allocation failure")

    class Runner:
        def __init__(self, *a, **k):
            fail("constructor")

        def validate_fused_kda(self):
            fail("preflight")

        def capture(self):
            fail("capture")

        def release(self):
            events.append("release")

    def agree(reason, device):
        events.append(reason)
        return reason

    monkeypatch.setattr(graph, "KimiVerifyGraphRunner", Runner)
    monkeypatch.setattr(graph, "startup_graph_consensus", agree)
    assert spec_target.KimiSpecTargetInterface.prewarm_verify_graphs(owner,
        primary=object(), auxiliary=object(), width=4, max_batch=4,
        max_seqlen=16, capture_spec=CaptureSpec(())) is False
    assert len(warnings) == 1 and f"injected {stage}" in warnings[0]
    assert any(isinstance(event, str) and "OutOfMemoryError" in event for event in events)
    assert ("release" in events) == (stage != "constructor")
    assert (events[0] is None) == (stage == "capture")


@pytest.mark.parametrize("borrowed", [False, True])
def test_release_frees_only_owned_scratch_slot(monkeypatch, borrowed):
    f = graph_fixture(monkeypatch)
    runner = f.runner
    if borrowed:
        runner = graph.KimiVerifyGraphRunner(f.interface, width=3, buckets=(1, 2, 4),
            metadata=f.runner.metadata, capture_spec=f.capture_spec,
            context_factory=spec_target._VerifyContext)
    assert runner._owns_scratch_slot is not borrowed
    runner.release()
    runner.release()
    assert f.mgr.has_sequence_state_item(graph.GRAPH_SCRATCH_SEQ_ID) is borrowed


def test_graph_rejects_hidden_and_state_dtype_mismatch(monkeypatch):
    f = graph_fixture(monkeypatch)
    f.model.model.embed_tokens.double()
    with pytest.raises(graph.VerifyGraphUnavailable, match="hidden dtype differs"):
        graph.KimiVerifyGraphRunner(f.interface, width=3, buckets=(1, 2, 4),
            metadata=f.runner.metadata, capture_spec=f.capture_spec,
            context_factory=spec_target._VerifyContext)


def test_worker_phase_switch_guard_recognizes_captured_spec_verify_graphs(monkeypatch):
    from tests.worker_method_source import load_worker_methods

    f = graph_fixture(monkeypatch)
    with torch.no_grad():
        f.runner.capture()
    f.interface.verify_graph = f.runner
    assert f.interface.has_captured_verify_graphs is True

    methods = load_worker_methods([
        "_decode_graph_state_present",
        "_assert_decode_graph_state_kept",
    ], namespace={})
    worker = SimpleNamespace(
        rank=0,
        _graph=SimpleNamespace(cuda_graph_manager=None, whole_model_segment=None, decode_graph_captures=1),
        _spec_runtime=SimpleNamespace(has_captured_verify_graphs=f.interface.has_captured_verify_graphs),
        _manager_verify_graphs_persist=lambda: False,
    )
    worker._decode_graph_state_present = lambda: methods["_decode_graph_state_present"](worker)
    assert worker._decode_graph_state_present() is True
    methods["_assert_decode_graph_state_kept"](worker, "prefill->decode")

    f.interface.release_verify_graphs()
    assert f.interface.has_captured_verify_graphs is False
    worker._spec_runtime.has_captured_verify_graphs = False
    assert worker._decode_graph_state_present() is False
    with pytest.raises(RuntimeError, match="tore down the captured decode graph state"):
        methods["_assert_decode_graph_state_kept"](worker, "prefill->decode")


def test_verify_graph_replays_narrower_width_without_eager_fallback(monkeypatch):
    f = graph_fixture(monkeypatch)
    r = f.runner  # captured width=3
    with torch.no_grad():
        r.capture()
        ctx, _ = transaction(f, 2, width=1)
        ids = torch.tensor([[3], [5]])
        hidden, taps = r.replay(ctx, input_ids=ids, inputs_embeds=None,
                                capture_spec=f.capture_spec, capture_buffers=None)
        assert hidden.shape == (2, 1, 8)
        assert all(t.shape == (2, 1, 8) for t in taps.values())
        bucket = r.bucket_for_step(2)
        assert r.segment.contexts[bucket].valid_token_widths[:2].tolist() == [1, 1]
        ctx.close()
