# Copyright (c) 2025-2026 BatchGen Team
# Licensed under the Apache License, Version 2.0
"""CPU contract for deferred primary and auxiliary Kimi prefill writes."""

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from batchgen.models.moonshotai.kimi_linear import dsa_prefill as dsa
from batchgen.models.moonshotai.kimi_linear.wrappers import (
    AttnWrapperBase, KimiLinearAttnWrapper,
)


@pytest.fixture
def packed_layer(monkeypatch):
    state = AttnWrapperBase
    phase_state = AttnWrapperBase.current_phase_state()
    for name, value in dict(
        prefill_pool_batch=None, cur_batch=[17, 9, 42],
        prepack_num_sequences=3, prepack_seq_lengths=[2, 0, 3],
    ).items():
        monkeypatch.setattr(phase_state, name, value)
    for name, value in dict(
        pending_prefill_offload_tasks=[], pending_prefill_offload_tensors=[],
        pending_prefill_offload_layer_idx=None,
    ).items():
        monkeypatch.setattr(state, name, value)
    for name in ("pin_prefill_offload_tensor", "track_prefill_offload_task"):
        monkeypatch.setattr(state, name, Mock(wraps=getattr(state, name)))
    engine = SimpleNamespace(host_paged_kv_worker_view=Mock())
    return SimpleNamespace(layer_idx=7, core_engine=engine)


@pytest.mark.parametrize("width,dtype", [(656, torch.uint8), (576, torch.bfloat16)])
def test_packed_writes_defer_both_tasks(packed_layer, width, dtype):
    layer, state = packed_layer, AttnWrapperBase
    phase_state = AttnWrapperBase.current_phase_state()
    latent = torch.zeros(5, width, dtype=dtype)
    keys = torch.empty(5, 1, 128, dtype=torch.float8_e4m3fn)
    scales = torch.ones(5, 1)
    aux = Mock(is_page_split=True)
    KimiLinearAttnWrapper._offload_prepacked_kv(layer, latent, None)
    dsa.offload_packed_index_keys(
        aux_view=aux, layer_idx=7, keys_fp8=keys, scales=scales,
        sequence_ids=phase_state.cur_batch, sequence_lengths=phase_state.prepack_seq_lengths,
        pin=state.pin_prefill_offload_tensor, track=state.track_prefill_offload_task,
    )
    primary = layer.core_engine.host_paged_kv_worker_view
    submit = primary.async_offload_packed_layer_kv_to_host
    submit_aux = aux.async_offload_packed_layer_kv_to_host
    packed = submit.call_args.kwargs["k_tensor"]
    assert packed.shape == (5, 1, width)
    assert packed.is_contiguous() and packed.data_ptr() == latent.data_ptr()
    common = dict(layer_idx=7, sequence_ids=[17, 9, 42], sequence_lengths=[2, 0, 3],
                  v_tensor=None)
    submit.assert_called_once_with(k_tensor=packed, **common)
    submit_aux.assert_called_once_with(k_tensor=keys, scale_tensor=scales, **common)
    primary.async_offload_layer_kv_to_host.assert_not_called()
    assert state.pin_prefill_offload_tensor.call_args_list == [
        call(packed, 7), call(keys, 7), call(scales, 7),
    ]
    assert state.track_prefill_offload_task.call_args_list == [
        call(submit.return_value, 7), call(submit_aux.return_value, 7),
    ]
    submit.return_value.wait.assert_not_called()
    submit_aux.return_value.wait.assert_not_called()
    assert state.retire_pending_prefill_offloads_before_layer(7) == 0
    assert len(state.pending_prefill_offload_tensors) == 3
    assert state.retire_pending_prefill_offloads_before_layer(11) == 2
    submit.return_value.wait.assert_called_once_with()
    submit_aux.return_value.wait.assert_called_once_with()
    assert not state.pending_prefill_offload_tensors
    assert not state.pending_prefill_offload_tasks
