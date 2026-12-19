"""CPU contract tests for native DSpark serving and transactional V4.1 verify."""

from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from batchgen.contracts.decode_step import DecodeStepPlan
from batchgen.contracts.spec_algorithm import CapturedHiddenStates, CaptureSpec
from batchgen.models.deepseek.deepseekv41_flash import (
    decode_cuda_graph,
    serving_draft,
    worker_runtime,
)
from batchgen.models.deepseek.deepseekv41_flash.serving_csa2 import CSA2Batch
from batchgen.models.deepseek.deepseekv41_flash.serving_model import (
    DeepSeekV41FlashServingModel,
)
from batchgen.models.spec_verify_contexts import (
    ServingVerifyContexts,
    bind_serving_spec_counts,
    capture_prefill_hidden,
)
from batchgen.speculative.algorithms.dspark import DSparkConfig, DSparkDraft
from batchgen.speculative.composition import (
    create_spec_algorithm,
    validate_target,
)
from batchgen.speculative.serving import (
    ServingSpecRuntime,
    dspark_host_append,
    resolve_serving_spec_settings,
)
from batchgen.worker.spec_serving_stepper import (
    AcceptedHostKVAppend,
    SpecServingControl,
    SpecServingStepper,
)
from batchgen.worker.spec_tap_store import SpecHiddenTapStore
from batchgen.worker.vanilla_stepper import DecodeForwardInputs

MODULE_CONTRACT = {
    "purpose": "Exercise native DSpark serving on CPU with simulated graph and TP peers.",
    "state_lifetime": "round",
    "owned_mutable_state": ("_Target.pages", "_Target.primary", "_Target._pending",
                            "_Manager.segments", "_Manager.recorded"),
    "allowed_collaborators": (
        "batchgen.contracts.decode_step",
        "batchgen.contracts.spec_algorithm",
        "batchgen.models.deepseek.deepseekv41_flash.decode_cuda_graph",
        "batchgen.models.deepseek.deepseekv41_flash.serving_draft",
        "batchgen.models.deepseek.deepseekv41_flash.serving_csa2",
        "batchgen.models.deepseek.deepseekv41_flash.serving_model",
        "batchgen.models.deepseek.deepseekv41_flash.worker_runtime",
        "batchgen.models.spec_verify_contexts",
        "batchgen.speculative.algorithms.dspark",
        "batchgen.speculative.composition",
        "batchgen.speculative.serving",
        "batchgen.worker.spec_serving_stepper",
        "batchgen.worker.spec_tap_store",
        "batchgen.worker.vanilla_stepper",
    ),
}

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
SPEC = CaptureSpec((37, 38, 39), "pre_layer_hc_mean", 5120, "deepseek-v41-dspark")


def settings(model=MODEL, k=5, path=None):
    return resolve_serving_spec_settings(
        model_name=model, algorithm="dspark", num_tokens=k, draft_path=path
    )


@pytest.mark.parametrize("name", [MODEL, "DeepSeek-V4.1-Flash-1214",
                                 "deepseek-v4.1-flash-1214", "deepseek-v4.1-flash", "deepseek_v41"])
def test_settings(name):
    spec = settings(name)
    assert spec.config == DSparkConfig()
    assert spec.draft_path is None and spec.num_tokens == 5
    assert spec.capture_layer_indices == (37, 38, 39)
    assert spec.capture_spec == SPEC
    assert spec.tap_retention == dict(retain_hidden_history=True, retain_selection_history=False)
    cap = create_spec_algorithm("dspark", cfg=spec.config).capability
    assert cap.capture_spec == SPEC and cap.retains_hidden_history and not cap.retains_selection_history
    assert settings(name, 1).num_tokens == 1


@pytest.mark.parametrize("options", [dict(k=0), dict(k=6), dict(path="other"), dict(model="unknown")])
def test_invalid_settings(options):
    with pytest.raises(ValueError):
        settings(**options)


class _Block(nn.Module):
    def forward(self, x):
        return x.mean(-2), x, None


def test_prefill_provider_keeps_head_until_decode_experts_are_resident(monkeypatch):
    config = NS(num_nextn_predict_layers=3)
    held = {}

    def phase(name):
        model = DeepSeekV41FlashServingModel.__new__(DeepSeekV41FlashServingModel)
        nn.Module.__init__(model)
        model.layout = NS(phase=name, attention=NS(group_size=8))
        model.config = config
        model.device = torch.device("cpu")
        return model

    prefill = phase("prefill")
    prefill.attach_decode_provider(lambda: held.get("decode"), {})
    interface = prefill.get_spec_target_interface()
    validate_target(interface, "dspark", MODEL)
    monkeypatch.setattr(serving_draft.DraftWeights, "_load_dense",
                        lambda self: NS(mtp=[NS() for _ in range(3)], parallel_width=self._unbound))
    head = interface.mtp_head(DSparkConfig(), DSparkDraft)
    with pytest.raises(RuntimeError, match="resident"):
        head.parallel_width()
    model = held["decode"] = phase("decode")
    model.draft = serving_draft.DraftWeights(config, {}, model.device)
    experts = model.draft.experts
    model.adopt_staged_draft(prefill)
    model.comm = object()
    model.expert_store = NS(bind=lambda module, weights: weights, arena=NS(is_mapped=True))
    model.draft_parallel_width = lambda: 4
    monkeypatch.setattr(serving_draft, "ServingMoE", lambda *a, tp_size, **kw: NS(tp_size=tp_size))
    monkeypatch.setattr(serving_draft, "DeepSeekV41FlashExpertWrapper",
                        lambda module, i, resident: NS(eval=lambda: (module.tp_size, resident)))
    model.bind_draft_experts()
    assert interface.mtp_head(DSparkConfig(), DSparkDraft) is head
    assert head.parallel_width() == 4
    for block, weights in zip(head.mtp, experts, strict=True):
        assert block.ffn[0] == 8 and block.ffn[1] is weights
    model.expert_store.arena.is_mapped = False
    with pytest.raises(RuntimeError, match="resident"):
        interface.embed_tokens(torch.tensor([7]))


class _Draft(nn.Module):
    matches = 5

    def condition(self, taps, positions):
        return torch.stack([taps[i][..., :512] for i in SPEC.target_layer_ids], 1)

    def forward(self, tokens, starts, rings, embed, lm_head, sample):
        lanes = torch.arange(6)
        proposed = tokens[:, None] + lanes + (lanes > self.matches)
        return proposed, None, None, None


class _Target(nn.Module):
    has_linear_attention_state = False
    layout = NS(attention=NS(group_size=8))
    embed_tokens = lm_head = nn.Identity()
    _pending = None

    def __init__(self, rank):
        super().__init__()
        self.rank = rank
        self.model = NS(layers=[_Block() for _ in range(40)])
        self.config = NS(compress_ratios=(2,))
        self.primary = [torch.zeros(64, 528, dtype=torch.uint8)]
        self.pages = NS(page_size=64, count=2, lengths=torch.tensor([7, 0]),
                        history=torch.tensor([[5, 6], [-1, -1]]),
                        compressed=[torch.zeros(2, 32, 1, dtype=torch.uint8)],
                        indexer=[torch.zeros(2, 32, 1, dtype=torch.uint8)])

    def mtp_head(self, cfg, cls):
        return _Draft()

    def get_spec_target_interface(self):
        return self

    def verify_forward(self, *, input_ids, capture_layer_indices, capture_spec,
                       sequence_ids, prefix_lengths, valid_token_widths, kv_capture):
        assert self._pending is None and sequence_ids == (0,)
        assert capture_layer_indices == SPEC.target_layer_ids and capture_spec == SPEC
        assert prefix_lengths.item() == self.pages.lengths[0].item()
        table = torch.zeros(1, 1, dtype=torch.long)
        batch = CSA2Batch(self.config, prefix_lengths, valid_token_widths, input_ids.size(1),
                          64, table, self.pages, self.primary, table, NS(page_size=64, count=1),
                          publish_host=False)
        batch.history = torch.cat([self.pages.history[:1], input_ids], 1)
        raw = input_ids.byte().unsqueeze(-1)
        batch.window[0] = raw.expand(-1, -1, 528)
        batch.compressed[0] = batch.keys[0] = raw
        logits = torch.zeros(*input_ids.shape, 64)
        logits.scatter_(-1, (input_ids + 1).unsqueeze(-1), 1)
        taps = CapturedHiddenStates(
            {i: (input_ids + i).bfloat16()[..., None].expand(-1, -1, 5120)
             for i in capture_layer_indices}, capture_spec=SPEC
        )
        self._pending = worker_runtime._Verification(self, batch, 1, logits, taps, kv_capture)
        return self._pending


def _run(rank):
    target = _Target(rank)
    assert validate_target(target, "dspark", MODEL) == (False, False, target.verify_forward)
    spec = settings()
    store = SpecHiddenTapStore(capture_spec=SPEC, **spec.tap_retention)
    seq = NS(uuid="row-0", global_idx=0, current_context_length=8, max_decode_length=64,
             decoded_length=1, ignore_eos=True, eos_reached=False, _rep_detected=False)
    with capture_prefill_hidden(target, SPEC) as taps:
        for layer in SPEC.target_layer_ids:
            x = (torch.arange(7) + layer).bfloat16()
            target.model.layers[layer](x[:, None, None].expand(-1, 4, 5120))
    assert not taps.selections and taps.capture_spec == SPEC
    assert all(t.shape == (7, 5120) for t in taps.values())
    store.capture(seq.uuid, taps, torch.arange(7), 7)
    runtime = ServingSpecRuntime(
        settings=replace(spec, config=replace(spec.config, vocab_size=64, noise_token_id=63)),
        model=target, store=store, device="cpu", max_cache_tokens=64, max_rows=1,
        contexts_factory=ServingVerifyContexts, native_resources_factory=lambda **kw: (None, 0)
    )
    records = []
    geometries = []
    runtime.control = SpecServingControl(
        world_size=8, process_group=None, tp_size=8, tp_group=object(), rank=rank,
        bind_counts=lambda **kw: geometries.append(kw["counts"]),
        begin_forward=lambda **kw: None, end_forward=lambda: None, max_draft_k=5,
    )
    runtime.control._gather = lambda value, **kw: [value] * 8
    runtime.bind_pools(primary=NS(config=NS(num_pages=2, page_size_tokens=64)), auxiliary=None,
                       append=lambda **kw: records.append(kw) or {}, record_events=lambda **kw: None,
                       max_seqlen=64)
    empty = runtime.bind_rows([], batch_key=(), row_epochs=(), model_context_length=64)
    assert all(t.shape == (0, 1, 5120) for t in empty.state.hidden_taps.values())
    stepper = SpecServingStepper(runtime=runtime, inputs=DecodeForwardInputs(), max_step_tokens=6)
    stepper.bind_rows([seq], batch_key=(0,), row_epochs=(1,), model_context_length=64)
    assert not runtime.contexts.committed_topk and not runtime.contexts.selection_history
    rings = runtime.algorithm._rings((0,), torch.tensor([7]))
    assert rings[0, :, :7, 0].tolist() == [list(range(i, i+7)) for i in SPEC.target_layer_ids]
    emitted = []
    for step, matches in enumerate((2, 5, 0)):
        start = 7 + len(emitted)
        runtime.algorithm.head.matches = matches
        plan = DecodeStepPlan(step, 5, 6, 6, (0,), (1,), (start,), (64,), (64,))
        outcome = stepper.launch_step(plan, stepper.prepare_step(plan))
        assert geometries[-2:] == [(5,) * 8, (6,) * 8]
        counts = tuple(outcome.device_token_counts.tolist())
        assert counts == (matches + 1,)
        tokens = outcome.device_tokens.tolist()
        emitted.extend(tokens[0][:counts[0]])
        stepper.retire_tokens(step, tokens, counts)
        seq.current_context_length += counts[0]
        seq.decoded_length += counts[0]
        stepper.harvest_retired_step(replace(outcome, retired_token_counts=counts, completion_flags=(False,)))
        end = start + counts[0]
        assert records[-1]["token_counts"] == counts
        assert records[-1]["raw_start_positions"] == (start,)
        entries = records[-1]["primary_entries"]
        if rank == 0:
            (layer, k, v), = entries
            assert layer == 0 and v is None and k.shape == (1, 6, 1, 528)
            assert k.view(torch.uint8)[0, :, 0, 0].tolist() == list(range(start, end)) + [0]*(6-counts[0])
        else:
            assert not entries
        assert target.pages.history[0].tolist() == [end-2, end-1]
        assert target.pages.lengths[0].item() == end
        assert target.primary[0][7:end, 0].tolist() == list(range(7, end))
        assert not target.primary[0][end:].any()
        assert target.pages.compressed[0][0, 3:end//2, 0].tolist() == list(range(7, end, 2))
        assert store.entries[seq.uuid].input_ids.tolist() == list(range(end))
        assert runtime.algorithm.cache.lengths((0,)).item() == end
    for abort in (True, False):
        tx = target.verify_forward(
            input_ids=torch.tensor([[end]]), sequence_ids=(0,),
            prefix_lengths=torch.tensor([end]), valid_token_widths=torch.tensor([1]),
            capture_layer_indices=SPEC.target_layer_ids, capture_spec=SPEC, kv_capture=None,
        )
        if abort:
            tx.abort()
        else:
            tx.commit(torch.zeros(1, dtype=torch.long))
        assert target._pending is None and not target.primary[0][end:].any()
        assert target.pages.lengths[0].item() == end
        assert target.pages.history[0].tolist() == [end-2, end-1]
    return emitted


def test_serving_tp8_replicas_commit_only_accepted_inputs():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for rank in range(8):
            assert _run(rank) == list(range(8, 18))
    finally:
        torch.set_num_threads(previous)


def test_tp8_shared_draws_and_synchronized_rows(monkeypatch):
    leader = []
    tp_group = object()

    def broadcast(samples, *, src, group):
        assert src == 0 and group is tp_group
        if not leader:
            leader.append(samples.clone())
        samples.copy_(leader[0])

    monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
    for rank in range(8):
        model = worker_runtime.WorkerRuntime()
        model._init_runtime()
        model.max_num_seq = 4
        model.graphs = NS(bucketing=decode_cuda_graph.BatchSizeBucketing([1, 2, 4]))
        manager = NS(model=model, attn_tp_size=8, set_num_tokens_per_rank=model.set_num_tokens_per_rank)
        control = SpecServingControl(
            world_size=8, process_group=None, tp_size=8, rank=rank, tp_group=tp_group,
            bind_counts=lambda _manager=manager, **kw: bind_serving_spec_counts(manager=_manager, device="cpu", **kw),
            begin_forward=lambda **kw: None, end_forward=lambda: None, max_draft_k=5,
        )
        control._gather = lambda value, **kw: [value] * 8
        control.bind_rows(3)
        control.begin_step()
        control.bind_tokens(15, width=5)
        assert model.draft_parallel_width() == 4
        control.bind_tokens(18, width=6)
        assert model.parallel_width() == 3
        draws = control.uniform((3, 6), device="cpu")
        assert torch.equal(draws, leader[0])
        control.end_step()
        model.on_decode_round_cleanup()
        with pytest.raises(RuntimeError, match="synchronized"):
            model.parallel_width()


def test_fp8_host_append_packs_only_live_prefixes_on_tp_leader():
    calls = []

    def append(**kwargs):
        calls.append(kwargs)
        return NS(done=lambda: True, result=lambda: None)

    worker = AcceptedHostKVAppend(NS(async_append_decode_kv_to_host_batched_kernel=append))
    raw = torch.arange(18, dtype=torch.uint8).reshape(3, 6, 1, 1).expand(-1, -1, -1, 528)
    entries = ((0, raw.contiguous().view(torch.float8_e4m3fn), None),)
    for rank in range(8):
        write = dspark_host_append(worker, NS(rank=rank, tp_size=8))
        event = write(primary_entries=entries if rank == 0 else (), auxiliary_entries=(),
                      sequence_ids=(2, 3, 4), raw_start_positions=(63, 7, 9), token_counts=(2, 0, 1))
        assert event["primary_event"].query()
        empty = write(primary_entries=(), auxiliary_entries=(), sequence_ids=(2,),
                      raw_start_positions=(63,), token_counts=(0,))
        assert empty["primary_event"].query()
    call, = calls
    assert list(call["sequence_ids"]) == [2, 2, 4]
    assert list(call["sequence_lengths"]) == [63, 64, 9]
    (layer, k, v), = call["entries"]
    assert layer == 0 and v is None and k.shape == (3, 1, 1, 528)
    assert k.view(torch.uint8)[:, 0, 0, 0].tolist() == [0, 1, 12]


class _Manager:
    """Run graph segments once at capture, serve recorded outputs on replay."""

    def __init__(self, bucketing, *, device):
        self.segments = {}
        self.recorded = {}
        self.bucketing = bucketing

    def register_segment(self, name, segment):
        self.segments[name] = segment

    def prepare_static_inputs(self, name, sizes):
        assert name in self.segments and sizes == self.bucketing.bucket_sizes

    def warmup_and_capture_all(self):
        for name, segment in self.segments.items():
            for n in self.bucketing.bucket_sizes:
                inputs = {key: torch.zeros(spec.resolve_shape(n), dtype=spec.dtype)
                          for key, spec in segment.get_static_input_specs(n).items()}
                self.recorded[name, n] = segment.forward(**inputs)

    def has_graph(self, name, n):
        return (name, n) in self.recorded

    def replay(self, name, n, **inputs):
        return self.recorded[name, n]


def test_verify_graph_ladder(monkeypatch):
    monkeypatch.setattr(decode_cuda_graph, "CUDAGraphManager", _Manager)
    ladder = decode_cuda_graph.DecodeGraphs("cuda", 64)
    ladder.capture((1, 4), lambda input_ids, **kw: {"logits": torch.zeros(len(input_ids), 64)})
    ladder.device = torch.device("cpu")

    def verify(input_ids, **kw):
        n = input_ids.numel()
        taps = CapturedHiddenStates(
            {i: torch.empty(n, 5120, dtype=torch.bfloat16) for i in SPEC.target_layer_ids},
            capture_spec=SPEC,
        )
        return NS(resolved=False), torch.empty(n, 64), taps

    with pytest.raises(ValueError, match="capture spec"):
        ladder.capture_verify(6, verify, replace(SPEC, hidden_width=32))
    worker = worker_runtime.WorkerRuntime()
    worker._init_runtime()
    worker.graphs = ladder
    worker.layout = NS(phase="decode", attention=NS(group_size=1))
    worker.pool, worker.primary = object(), object()
    worker.config = NS(dspark_block_size=5)
    worker.max_num_seq, worker.max_length = 4, 64
    worker._verify_graph_forward = verify
    worker.capture_spec = SPEC
    assert not worker.has_captured_verify_graphs
    options = dict(primary=worker.primary, auxiliary=None, max_seqlen=64, width=6,
                   max_batch=4, capture_spec=SPEC)
    assert worker.prewarm_verify_graphs(**options)
    assert worker.has_captured_verify_graphs
    ladder.seal()
    with pytest.raises(RuntimeError):
        ladder.capture_verify(6, verify, SPEC)
    inputs = {key: torch.ones(1, dtype=torch.long) for key in ("positions", "slots", "widths")}
    for q in range(1, 7):
        inputs["input_ids"] = torch.zeros(1, q, dtype=torch.long)
        batch, logits, taps = ladder.replay_verify(3, **inputs)
        assert logits.shape == (4*q, 64)
        assert taps.capture_spec == SPEC and taps[37].shape == (4*q, 5120)
        batch.resolved = True
        assert not ladder.replay_verify(3, **inputs)[0].resolved
    with pytest.raises(ValueError):
        ladder.replay_verify(3, **dict(inputs, widths=torch.ones(1)))
    with pytest.raises(RuntimeError):
        ladder.replay_verify(3, **dict(inputs, input_ids=torch.zeros(1, 7, dtype=torch.long)))
    worker.release_verify_graphs()
    assert not worker.has_captured_verify_graphs
    with pytest.raises(RuntimeError, match="unsealed"):
        worker.prewarm_verify_graphs(**options)
    with pytest.raises(RuntimeError):
        ladder.replay_verify(3, **inputs)
