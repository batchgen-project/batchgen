"""CPU integration of checkpoint dispatch, real Kimi verify and serving retirement."""
from dataclasses import asdict, replace
import json
from types import SimpleNamespace as NS

import pytest
import torch
from safetensors.torch import save_file

from tests.models import test_kimi_k31_spec_and_kda_rollback as seam
from tests.speculative.test_dflash2 import tiny, independent_state
from tests.integration.test_live_serving_worker_spec_wiring import (
    DevicePool, startup,
)
from tests.worker.test_stage3_per_step_decode_loop import sequence
from batchgen.contracts.decode_step import DecodeStepPlan
from batchgen.contracts.spec_algorithm import CapturedHiddenStates
from batchgen.speculative.serving import ServingSpecRuntime, resolve_serving_spec_settings
from batchgen.worker.spec_serving_stepper import SpecServingStepper
from batchgen.worker.spec_tap_store import SpecHiddenTapStore
from batchgen.worker.vanilla_stepper import DecodeForwardInputs


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('GPU execution forbidden')
    monkeypatch.setattr(torch.cuda, '_lazy_init', forbidden)
    monkeypatch.setattr(torch.cuda, 'synchronize', forbidden)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def setup(tmp_path, checkpoint_tokens, *, cli_budget=None, monkeypatch=None):
    cfg = replace(tiny(), hidden_size=8, hidden_state_layers=(7, 23, 51, 67, 83, 91))
    save_file(independent_state(cfg, torch.bfloat16), str(tmp_path / 'model.safetensors'))
    (tmp_path / 'config.json').write_text(json.dumps(asdict(cfg)))
    settings = resolve_serving_spec_settings(model_name='moonshotai/Kimi-K3.1-Pro', algorithm='dflash',
                                             draft_path=str(tmp_path), num_tokens=4)
    model = seam.tiny_model(93).bfloat16()
    model.model.embed_tokens = torch.nn.Embedding(40, 8, dtype=torch.bfloat16)
    model.lm_head = torch.nn.Linear(8, 40, bias=False, dtype=torch.bfloat16)
    model.config.vocab_size = 40
    kda = [i for i, layer in enumerate(model.model.layers) if layer.is_linear_attn]
    mapping = [-1 if i not in kda else kda.index(i) for i in range(93)]
    manager = seam.manager(layers=len(kda), slots=2, mapping=mapping)
    manager.allocate_state_items_for_sequences((0, 1))
    manager.prepare_decode_step((0, 1))
    for layer in model.model.layers:
        if layer.is_linear_attn:
            layer.self_attn.state_manager = manager
    settings = replace(settings, kda_checkpoint_budget_bytes=checkpoint_tokens * manager.per_sequence_state_bytes())
    if cli_budget is not None:
        from tests.test_server_args import server_args_module
        from tests.server.test_speculative_cli import capture_worker_args
        monkeypatch.setattr(server_args_module, '_ensure_local_port_free', lambda *a: None)
        args = server_args_module.prepare_server_args([
            '--model', 'moonshotai/Kimi-K3.1-Pro', '--world-size', '1',
            '--host-kv-cache-size', '1', '--storage-path', str(tmp_path / 'storage'),
            '--speculative-algorithm', 'dflash', '--speculative-draft-model', str(tmp_path),
            '--speculative-num-tokens', '4',
            '--speculative-kda-checkpoint-budget-bytes', str(cli_budget)])
        worker_args = capture_worker_args(args)
        worker_args.local_rank = worker_args.global_rank = worker_args.device = 0
        worker = startup(monkeypatch, worker_args=worker_args)
        settings = worker._spec_settings
        assert settings.kda_checkpoint_budget_bytes == cli_budget

    store = SpecHiddenTapStore(capture_spec=settings.capture_spec)
    seqs = [sequence(i, budget=20) for i in range(2)]
    for seq in seqs:
        seq.ignore_eos = True
        taps = CapturedHiddenStates({i: torch.randn(7, 8, dtype=torch.bfloat16) for i in cfg.hidden_state_layers}, capture_spec=settings.capture_spec)
        store.capture(seq.uuid, taps, torch.arange(7), 7)
    transactions = []

    class Contexts:
        def __init__(self, **kwargs):
            self.interface = kwargs['interface']
            self.last_topk, self.committed_topk = {}, {}
            original = self.interface.verify_multi_token
            def verify(**options):
                result = original(**options)
                transactions.append(result)
                return result
            self.interface.verify_multi_token = verify

        def bind_rows(self, entries, lengths, device, *, retain_selection_history):
            assert retain_selection_history

        def metadata(self, view, inputs):
            return dict(slot_indices=manager.get_prepared_state_slots(), checkpoint_budget_bytes=settings.kda_checkpoint_budget_bytes,
                        valid_token_widths=view.write_widths,
                        mla_verify_inputs={i: {} for i, layer in enumerate(model.model.layers) if not layer.is_linear_attn},
                        mla_verify_fn=lambda module, hidden, **kw: NS(attn_output=hidden * 0.01))

        def accepted_selections(self, view, counts, *, latest_only=False):
            return {}

    if cli_budget is None:
        runtime = ServingSpecRuntime(settings=settings, model=model, store=store, device='cpu',
            max_cache_tokens=131072, max_rows=2, contexts_factory=Contexts,
            native_resources_factory=lambda **kwargs: (None, 0))
    else:
        from batchgen.models import spec_verify_contexts
        from tests.integration.test_live_serving_worker_spec_wiring import worker_method
        monkeypatch.setattr(spec_verify_contexts, 'ServingVerifyContexts', Contexts)
        worker.model, worker.spec_tap_store = model, store
        worker.torch_device = torch.device('cpu')
        worker.model_context_length = 131072
        worker._max_decode_rank_bsz = lambda: 2
        worker.eos_token_ids = ()
        worker_method('_ensure_spec_runtime')(worker)
        runtime = worker._spec_runtime
    records = []
    runtime.bind_pools(primary=DevicePool(2), auxiliary=None, max_seqlen=131072,
        append=lambda **kw: records.append(kw) or {}, record_events=lambda **kw: None)
    # The runtime resolves verify before pool contexts exist, exactly as serving
    # does. Record at that bound callable rather than replacing the target seam.
    original = runtime.verify
    def verify(**kw):
        result = original(**kw); transactions.append(result); return result
    runtime.verify = verify
    return settings, model, manager, runtime, store, seqs, records, transactions


@pytest.mark.parametrize('checkpoint_tokens', [0, 10])
@pytest.mark.parametrize('k', [0, 4])
def test_live_dflash2_retirement_both_kda_tiers_and_fixed_memory(tmp_path, checkpoint_tokens, k):
    settings, model, manager, runtime, store, seqs, records, transactions = setup(tmp_path, checkpoint_tokens)
    assert runtime.algorithm.capability.prefill_history_mode == "hidden_history"
    assert runtime.linear and runtime.algorithm.capability.capture_spec == settings.capture_spec
    assert runtime.draft_bytes_per_token == 2 * (4 + 4) * 2
    assert runtime.draft_pool_bytes_per_token == runtime.draft_headroom_tokens == 0
    weight_bytes = sum(t.numel() * t.element_size() for t in runtime.algorithm.head.parameters())
    assert runtime.draft_allocation_bytes == runtime.resident_draft_allocation_bytes
    assert runtime.draft_allocation_bytes == weight_bytes + runtime.algorithm.cache.reserved_bytes + manager.get_spec_checkpoint_workspace().allocated_bytes
    stepper = SpecServingStepper(runtime=runtime, inputs=DecodeForwardInputs(), max_step_tokens=5)
    assert stepper.retire_before_launch is True
    stepper.bind_rows(seqs, batch_key=(0, 1), row_epochs=(1, 1), model_context_length=131072)
    # A finished row must change neither target KDA nor draft context nor host history.
    runtime.executor.state = replace(runtime.executor.state,
        row_finished_mask=torch.tensor([True, False]), remaining_budget=torch.tensor([0, 2], dtype=torch.int32))
    plan = DecodeStepPlan(0, k, k + 1, k + 1, (0, 1), (1, 1), (7, 7), (7, 9), (64, 64))
    before = seam.snapshot(manager)
    outcome = stepper.launch_step(plan, stepper.prepare_step(plan))
    counts = tuple(outcome.device_token_counts.tolist())
    assert counts[0] == 0 and 1 <= counts[1] <= min(2, k + 1)
    assert transactions[-1].tier == ('checkpoint' if checkpoint_tokens else 'readonly_recompute')
    assert transactions[-1].captured_hidden_states.capture_spec == settings.capture_spec
    assert runtime.interface._pending is None
    for old, new in zip(before, seam.pools(manager)):
        assert torch.equal(old[:, 0], new[:, 0])
    assert runtime.algorithm.cache.lengths((0, 1)).tolist() == [7, 7 + counts[1]]
    assert store.entries[seqs[1].uuid].input_ids.numel() == 7
    token_rows = outcome.device_tokens.tolist()
    stepper.retire_tokens(0, token_rows, counts)
    retired = stepper.harvest_retired_step(replace(outcome, retired_token_counts=counts, completion_flags=(True, False)))
    assert retired.retired_token_counts == counts
    assert records[-1]['token_counts'] == counts
    assert store.entries[seqs[1].uuid].input_ids.numel() == 7 + counts[1]
    assert store.entries[seqs[1].uuid].capture_spec == settings.capture_spec
    seqs[1].current_context_length += counts[1]
    seqs[1].decoded_length += counts[1]
    runtime.on_sequences_evicted((0, 1))
    runtime.on_sequences_resumed((0, 1))
    stepper.bind_rows(seqs, batch_key=(0, 1), row_epochs=(2, 2), model_context_length=131072)
    assert runtime.algorithm.cache.lengths((0, 1)).tolist() == [7, 7 + counts[1]]
    runtime.on_sequences_finished((0, 1))
    assert not store.entries and not runtime.algorithm._rows


def test_cli_worker_autodetects_dflash2_and_binds_capture_spec(tmp_path, monkeypatch):
    from tests.test_server_args import server_args_module
    from tests.server.test_speculative_cli import capture_worker_args
    cfg = replace(tiny(), hidden_size=8)
    save_file(independent_state(cfg, torch.bfloat16), str(tmp_path / 'model.safetensors'))
    (tmp_path / 'config.json').write_text(json.dumps(asdict(cfg)))
    monkeypatch.setattr(server_args_module, '_ensure_local_port_free', lambda *a: None)
    args = server_args_module.prepare_server_args([
        '--model', 'moonshotai/Kimi-K3.1-Pro', '--world-size', '1',
        '--host-kv-cache-size', '1', '--storage-path', str(tmp_path / 'storage'),
        '--speculative-algorithm', 'dflash', '--speculative-draft-model', str(tmp_path),
        '--speculative-num-tokens', '4'])
    worker_args = capture_worker_args(args)
    worker_args.local_rank = worker_args.global_rank = worker_args.device = 0
    worker = startup(monkeypatch, worker_args=worker_args)
    assert worker.max_step_tokens == 5
    assert worker._spec_settings.config.architecture == 'DFlash2DraftModel'
    assert worker.spec_tap_store.capture_spec == worker._spec_settings.capture_spec


def test_cli_positive_budget_activates_checkpoint_tier_through_worker_runtime(tmp_path, monkeypatch):
    settings, _, manager, runtime, _, seqs, _, transactions = setup(
        tmp_path, 0, cli_budget=2 * 1024**3, monkeypatch=monkeypatch)
    assert settings.kda_checkpoint_budget_bytes == 2 * 1024**3
    assert runtime.interface.checkpoint_budget_bytes == manager.get_spec_checkpoint_workspace().allocated_bytes
    assert runtime.target_state_allocation_bytes == 10 * manager.per_sequence_state_bytes()
    from batchgen.models.moonshotai.kimi_linear import spec_target
    def no_recompute(*args, **kwargs):
        raise AssertionError('checkpoint commit must not repeat the KDA recurrence')
    monkeypatch.setattr(spec_target, 'kda_advance_accepted_only', no_recompute)
    stepper = SpecServingStepper(runtime=runtime, inputs=DecodeForwardInputs(), max_step_tokens=5)
    stepper.bind_rows(seqs, batch_key=(0, 1), row_epochs=(1, 1), model_context_length=131072)
    plan = DecodeStepPlan(0, 4, 5, 5, (0, 1), (1, 1), (7, 7), (27, 27), (64, 64))
    outcome = stepper.launch_step(plan, stepper.prepare_step(plan))
    assert transactions[-1].tier == 'checkpoint'
    counts = tuple(outcome.device_token_counts.tolist())
    stepper.retire_tokens(0, outcome.device_tokens.tolist(), counts)
    stepper.harvest_retired_step(replace(outcome, retired_token_counts=counts, completion_flags=(False, False)))
    assert runtime.interface._pending is None
