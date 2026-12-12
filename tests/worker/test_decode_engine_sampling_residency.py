"""Exercise vanilla decode sampling with the real resident sampling methods on CPU."""

import logging
from dataclasses import replace
from types import SimpleNamespace as NS
from typing import Optional
from unittest.mock import Mock

import pytest
import torch

from batchgen.worker.decode_engine import execute_decode_step_forward_and_sample
from batchgen.worker.sampling_residency import DecodeSamplingResidency
from tests.test_sampling_residency import FakeWorker
from tests.worker.test_decode_forward_sample_direct_params import _base_kwargs


def sampling_worker():
    worker = FakeWorker({}, global_batch=NS(composition_epoch=1))
    worker._bump_decode_row_epoch()
    return worker


@pytest.mark.parametrize("path", ["eager", "graph_replay", "graph_declined"])
@pytest.mark.parametrize("mixed", [False, True], ids=["stochastic", "mixed"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_vanilla_decode_reuses_sampling_residency(monkeypatch, path, mixed, dtype):
    import batchgen.sampling as sampling

    worker = sampling_worker()
    # Nonidentity rows catch a caller substituting range(batch_size) or a copy.
    rows = [9, 3, 12, 1]
    sequences = [
        NS(uuid=f"seq-{row}", sampling_params={
            "temperature": 0.0 if mixed and i % 2 == 0 else 0.7 + i * 0.2,
            "top_p": 0.8 if i % 2 else 1.0,
            "top_k": 3 if i % 2 else 0,
        }) for i, row in enumerate(rows)
    ]
    logits = torch.randn(4, 1, 16, generator=torch.Generator().manual_seed(91)).to(dtype)
    seeds = [13, 27, 41]
    expected = []
    for seed in seeds:
        torch.manual_seed(seed)
        expected.append(worker._select_tokens(logits[:, -1, :], sequences))

    rebuild = Mock(side_effect=AssertionError("decode rebuilt sampling tensors"))
    monkeypatch.setattr(worker, "_build_sampling_tensors", rebuild)
    select = Mock(wraps=worker._select_tokens)
    sample = Mock(wraps=sampling.sample_tokens)
    monkeypatch.setattr(sampling, "sample_tokens", sample)
    residency = DecodeSamplingResidency(len(rows), "cpu")
    forward = Mock(return_value=NS(logits=logits))
    step_graph = None if path == "eager" else NS(
        begin_decode_step=Mock(return_value=path == "graph_replay"),
        replay_whole_model_step=Mock(return_value=logits),
        end_decode_step=Mock(),
    )
    weights = NS(begin=Mock(), end=Mock())
    inputs = torch.ones(4, 1, dtype=torch.long)
    first_plan = None
    for iteration, (seed, reference) in enumerate(zip(seeds, expected)):
        torch.manual_seed(seed)
        kwargs = _base_kwargs(
            batch=rows, batch_sequences=sequences, new_tokens=inputs,
            max_bs=4, all_rank_counts=[4], local_iteration=iteration,
            nsys_forward_idx=None, gpu_manager=NS(), weight_passes=weights,
            decode_step_graph=step_graph, sampling_residency=residency,
            decode_model_forward=forward,
        )
        kwargs["deps"] = replace(kwargs["deps"], select_decode_tokens=select)
        outcome = execute_decode_step_forward_and_sample(**kwargs)
        assert outcome.new_tokens.shape == (4, 1)
        assert torch.equal(outcome.new_tokens, reference)
        args, kwargs = select.call_args
        assert args[0].shape == (4, 16)
        assert args[0].data_ptr() == logits.data_ptr()
        assert args[1] is sequences
        assert kwargs["residency"] is residency
        assert kwargs["batch_rows"] is rows
        plan = residency.plan(
            sequences, logits=logits[:, -1, :], membership_epoch=1,
            row_epoch=1, batch_rows=rows,
        )
        if first_plan is None:
            first_plan = plan
        assert plan is first_plan
        assert residency.rebuild_count == 1
        assert sample.call_args.kwargs["host_decisions"] is plan.decisions
        for name, tensor in (("temperature", plan.temps), ("top_p", plan.top_ps),
                             ("top_k", plan.top_ks)):
            assert sample.call_args.kwargs[name].data_ptr() == tensor.data_ptr()

    rebuild.assert_not_called()
    assert select.call_count == sample.call_count == len(seeds)
    assert weights.begin.call_count == weights.end.call_count == len(seeds)
    if step_graph is not None:
        assert step_graph.begin_decode_step.call_count == len(seeds)
        assert step_graph.end_decode_step.call_count == len(seeds)
        assert step_graph.replay_whole_model_step.call_count == (
            len(seeds) if path == "graph_replay" else 0
        )
    assert forward.call_count == (0 if path == "graph_replay" else len(seeds))
