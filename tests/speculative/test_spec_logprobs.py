"""Real speculative staging, worker retirement and Batch API logprob rendering."""
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from batchgen.worker.token_logprobs import TokenLogprobHistory
from tests.integration.test_live_serving_worker_spec_wiring import (
    live_runtime, no_cuda as no_cuda, worker_method,
)
from tests.unit.server.test_batch_logprobs import scheduler_module as scheduler_module
from tests.worker.test_stage3_per_step_decode_loop import ring_for


def enable_logprobs(worker, seqs, runtime):
    worker._batch_logprobs = {s.uuid: TokenLogprobHistory(3) for s in seqs}
    worker._owns_host_kv = lambda seq: True
    worker._commit_trajectory_logprobs = worker_method('_commit_trajectory_logprobs').__get__(worker)
    book = worker._traj.trajectory_book
    book.metadata = lambda slot: NS(decoded_length=len(book.tokens[slot]))
    expected = {}
    for seq in seqs:
        # The prefill sample already occupies generated position zero.
        history = worker._batch_logprobs[seq.uuid]
        token = book.tokens[seq.uuid][0]
        history.stage(0, torch.arange(32).float(), torch.tensor(token))
        history.commit(0, token)
        expected[seq.uuid] = [history.records[0]]

    stage = runtime.executor.commit_observer

    def observe(view, accepted, verify):
        stage(view, accepted, verify)
        # Oracle is independent of packet construction and position binding.
        rows = []
        for row, seq in enumerate(seqs):
            probs = torch.log_softmax(verify.logits[row].float(), -1)
            values, ids = torch.topk(probs, worker._batch_logprobs[seq.uuid].k)
            rows.append([(int(token), probs[col, token].item(), ids[col].tolist(), values[col].tolist())
                         for col, token in enumerate(accepted.tokens[row]) if token >= 0])
        staged[view.plan.step_id] = rows

    staged = {}
    runtime.executor.commit_observer = observe
    return expected, staged


def launch(worker, control, seqs, step_id):
    plan = control.plan(step_id)
    outcome = control.execute(plan)
    ring = ring_for(len(seqs), worker.max_step_tokens)
    slot = ring.launch(outcome.device_tokens, len(seqs), None, outcome.device_token_counts)
    control.launched(plan, ring.event(slot))
    control.offload(step_id)
    pending = worker._begin_deferred_decode_step(list(range(len(seqs))), seqs, slot, len(seqs), step_id)
    tokens, counts = ring.read_tokens_and_counts(slot, len(seqs))
    return pending, tokens, counts


def retire(worker, seqs, launched, expected, staged):
    pending, tokens, counts = launched
    worker._consume_deferred_decode_tokens(pending, tokens, counts)
    for row, seq in enumerate(seqs):
        expected[seq.uuid].extend(staged[pending.local_iteration][row][:pending.accepted_counts[row]])
    return pending.accepted_counts


def assert_rendered(worker, seqs, expected, scheduler_module):
    tokenizer = NS(decode=lambda ids, **kw: ''.join(chr(65 + i) for i in ids))
    for seq in seqs:
        history = worker._batch_logprobs[seq.uuid]
        entries = [history.records[i] for i in range(seq.decoded_length)]
        assert entries == expected[seq.uuid]
        assert all(entry is not None for entry in entries)
        assert not history.pending
        tokens = worker._trajectory_decoded_tokens(seq).tolist()
        assert [entry[0] for entry in entries] == tokens
        for chat in (False, True):
            rendered = scheduler_module._render_batch_logprobs(
                tokenizer, entries, seq.decoded_length, history.k,
                chat=chat, text=tokenizer.decode(tokens))
            if chat:
                assert [entry['logprob'] for entry in rendered['content']] == [e[1] for e in entries]
            else:
                assert rendered['token_logprobs'] == [e[1] for e in entries]


@pytest.mark.parametrize('replacement', [False, True])
def test_multitoken_acceptance_reaches_batch_api(tmp_path, monkeypatch, scheduler_module, replacement):
    worker, control, seqs, _, runtime, _, _, _ = live_runtime(tmp_path, monkeypatch)
    expected, staged = enable_logprobs(worker, seqs, runtime)
    if replacement:
        forward = runtime.executor.forward_fn

        def reject_second_draft(view, proposal):
            verified = forward(view, proposal)
            logits = verified.logits.clone()
            logits[:, 1] = -10
            other = (proposal.tokens[:, 1] + 1) % logits.shape[-1]
            logits[:, 1].scatter_(1, other[:, None], 10)
            return replace(verified, logits=logits)

        runtime.executor.forward_fn = reject_second_draft
    launched = launch(worker, control, seqs, 0)
    assert launched[2] == [2 if replacement else 4] * len(seqs)
    assert not any(h.pending for h in worker._batch_logprobs.values())
    retire(worker, seqs, launched, expected, staged)
    assert not runtime.pending_logprobs
    assert_rendered(worker, seqs, expected, scheduler_module)


@pytest.mark.parametrize('repetition', [False, True])
def test_depth_one_overlap_and_cpu_truncated_tail(tmp_path, monkeypatch, scheduler_module, repetition):
    worker, control, seqs, _, runtime, _, _, _ = live_runtime(tmp_path, monkeypatch, rows=1)
    expected, staged = enable_logprobs(worker, seqs, runtime)
    if repetition:
        seqs[0].ignore_eos = False
        seqs[0]._rep_last_token, seqs[0]._rep_count = 9, 30
        monkeypatch.setattr(runtime.algorithm.head, 'greedy_project',
                            lambda hidden, head: torch.full(hidden.shape[:-1], 9, dtype=torch.int64))
    previous = launch(worker, control, seqs, 0)
    following = launch(worker, control, seqs, 1)
    assert set(runtime.pending_logprobs) == {0, 1}
    assert seqs[0].decoded_length == 1
    assert not worker._batch_logprobs[seqs[0].uuid].pending
    assert retire(worker, seqs, previous, expected, staged) == ((2,) if repetition else (4,))
    assert set(runtime.pending_logprobs) == {1}
    assert not worker._batch_logprobs[seqs[0].uuid].pending
    assert retire(worker, seqs, following, expected, staged) == ((0,) if repetition else (4,))
    assert not runtime.pending_logprobs
    assert_rendered(worker, seqs, expected, scheduler_module)


@pytest.mark.parametrize('lookup', ['none', 'empty', 'nonowner'])
def test_no_logprob_tensor_work_without_owned_request(tmp_path, monkeypatch, lookup):
    worker, control, seqs, _, runtime, _, _, _ = live_runtime(tmp_path, monkeypatch, rows=1)
    if lookup == 'none':
        runtime.logprobs_lookup = None
    elif lookup == 'nonowner':
        worker._batch_logprobs = {seqs[0].uuid: TokenLogprobHistory(3)}
        worker._owns_host_kv = lambda seq: False
        worker._commit_trajectory_logprobs = worker_method('_commit_trajectory_logprobs').__get__(worker)
    packet = Mock(side_effect=AssertionError('unrequested logprob staging'))
    monkeypatch.setattr(TokenLogprobHistory, 'stage_packet', packet)
    pending, tokens, counts = launch(worker, control, seqs, 0)
    worker._consume_deferred_decode_tokens(pending, tokens, counts)
    packet.assert_not_called()
    assert not runtime.pending_logprobs


def test_sentinel_packet_preserves_raw_id_and_never_gathers_negative_index():
    history = TokenLogprobHistory(2)
    packet = history.stage_packet(2, torch.tensor([1., 2., 3.]), torch.tensor(-1))
    assert packet.dtype == torch.int32 and packet[0].item() == -1
    history.bind_pending(0, packet)
    history.commit(0, 0)
    assert history.records[0] is None


def test_packet_cuda_branch_only_queues_pinned_nonblocking_copy(monkeypatch):
    # Logical CUDA packet backed by CPU storage: inspect the transfer contract
    # without initializing CUDA or permitting any host scalar read.
    empty_like = torch.empty_like
    allocations, copies = [], []

    def pinned_host(packet, **kwargs):
        allocations.append(kwargs)
        host = empty_like(packet, device='cpu')
        host.copy_ = lambda source, **kw: copies.append((source, kw))
        return host

    monkeypatch.setattr(torch.Tensor, 'is_cuda', property(lambda self: True))
    monkeypatch.setattr(torch, 'empty_like', pinned_host)
    forbidden = Mock(side_effect=AssertionError('host synchronization during staging'))
    for name in ('item', 'tolist', 'cpu', 'numpy'):
        monkeypatch.setattr(torch.Tensor, name, forbidden)
    monkeypatch.setattr(torch.cuda, 'synchronize', forbidden)
    host = TokenLogprobHistory.stage_packet(2, torch.tensor([1., 2., 3.]), torch.tensor(-1))
    assert host.device.type == 'cpu'
    assert allocations == [dict(device='cpu', pin_memory=True)]
    assert len(copies) == 1 and copies[0][1] == dict(non_blocking=True)
    forbidden.assert_not_called()


def test_rebind_refuses_unretired_logprob_packets(tmp_path, monkeypatch):
    worker, control, seqs, _, runtime, _, _, _ = live_runtime(tmp_path, monkeypatch, rows=1)
    runtime.pending_logprobs[0] = {0: (seqs[0].uuid, ())}
    with pytest.raises(RuntimeError, match='before speculative retirement'):
        control.bind(seqs, model_context_length=128)
    assert 0 in runtime.pending_logprobs
